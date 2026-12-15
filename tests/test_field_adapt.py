"""Tests for AIO Universal APC global curriculum rebalancing, online-forgetting carryover,
zero-formula Field Online Self-Adaptation (`FieldLoRALinear` + `OnlineFieldLearner`),
and anti-forgetting Lab Sim-Flywheel (`flywheel_finetune`)."""
from __future__ import annotations

import copy

import torch

import hflash
from aio.field_adapt import (
    ExportedDeployController,
    FIELD_EPISODES_ARCHIVE_SCHEMA,
    FIELD_EPISODE_ARCHIVE_SCHEMA,
    FieldAdaptReport,
    FieldEpisode,
    FieldLoRALinear,
    FieldTelemetryRecorder,
    IdempotencyConflictError,
    OnlineFieldLearner,
    attach_field_lora,
    extract_field_lora_state,
    field_lora_parameters,
    flywheel_finetune,
    load_field_episode,
    load_field_episodes,
    load_field_lora_state,
    merge_field_lora,
    public_step_cost,
    save_field_episode,
    save_field_episodes,
)
from aio.m2_env import (
    UNIVERSAL_M2_MIXTURE,
    OmniPathologyEnvFactory,
    lookup_batch_by_size,
)
from aio.m2_net import AIOM2Controller, AIOM2Net, AuxWorldHeadsM2, CF_M2, MF_M2
from aio.m2_train import collect_base_and_tree_m2, train_base_step_m2
from hflash.bench.suites import build_suite_batches
from hflash.protocol.obs import PublicSpec
from tests.test_dense_v3 import _contains_forbidden_ref


def test_universal_balanced_factory_continuous_sizes_multimech_and_carryover():
    """Verify balanced universal mixture, continuous sizes (8x4/16x7), multi-size mech-dev (24x10/48x20),
    nearest-tier batch lookup, and bit-exact unit-switch carryover rollouts."""
    assert abs(sum(UNIVERSAL_M2_MIXTURE.values()) - 1.0) < 1e-6
    assert UNIVERSAL_M2_MIXTURE["standard_v2"] >= 0.25
    assert UNIVERSAL_M2_MIXTURE["long_delay_rhp"] <= 0.12

    tbl = {(4, 2): 96, (12, 5): 96, (24, 10): 48, (48, 20): 16}
    assert lookup_batch_by_size((8, 4), tbl) == 96
    assert lookup_batch_by_size((16, 7), tbl) == 48
    assert lookup_batch_by_size((32, 14), tbl) == 16

    fac = OmniPathologyEnvFactory(
        size_weights=((4, 2, 0.2), (8, 4, 0.2), (16, 7, 0.3), (24, 10, 0.3)),
        batch_by_size={(4, 2): 4, (12, 5): 4, (24, 10): 2, (48, 20): 2},
        mech_prob=0.25,
        mech_batch=4,
        mech_size_weights=((12, 5, 0.5), (24, 10, 0.3), (48, 20, 0.2)),
        base_seed=20_267_777,
    )
    r8 = fac.build_one(force_mech=False, force_dims=(8, 4), force_family="grade_transition")
    assert r8.batch.ncv == 8 and r8.batch.nmv == 4 and r8.batch.n == 4
    r16 = fac.build_one(force_mech=False, force_dims=(16, 7), force_family="step_load_shock")
    assert r16.batch.ncv == 16 and r16.batch.nmv == 7 and r16.batch.n == 2
    rm24 = fac.build_one(force_mech=True, force_dims=(24, 10))
    assert rm24.is_mech and rm24.batch.ncv == 24 and rm24.batch.nmv == 10 and rm24.batch.n == 2

    # Online-forgetting live plant switch carryover (`carry_switch_steps=24`) + base train step
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lags = (1, 2, 4, 8, 12)
    pol = AIOM2Net(d=64, n_layers=4, n_heads=4, d_pair=16, n_plan_iters=2, window=48, lags=lags, max_lag=12).to(dev)
    aux = AuxWorldHeadsM2(d=64, d_pair_in=16, d_pair=32).to(dev)
    opt = torch.optim.AdamW(list(pol.parameters()) + list(aux.parameters()), lr=5e-4)

    ep = collect_base_and_tree_m2(
        r8,
        pol,
        steps=112,
        device=dev,
        amp=False,
        mode="oracle_noisy",
        carry_switch_steps=24,
        do_tree=False,
        rng=torch.Generator().manual_seed(17),
    )
    assert ep["switch_k"] == 24
    pol_ema = copy.deepcopy(pol).to(dev)
    st = train_base_step_m2(
        pol, pol_ema, aux, opt, ep, chunk_len=64, micro_batch=2, oracle_coef=1.0, world_coef=0.5, tr_coef=0.0, amp=False, device=dev
    )
    assert torch.isfinite(torch.tensor(st["l_world"])) and torch.isfinite(torch.tensor(st["l_orc"]))


def test_field_lora_zero_init_lossless_merge_and_zero_formula_check():
    """Verify FieldLoRALinear bit-exact zero-init, parameter efficiency, lossless merge, and constitutional cleanliness."""
    torch.manual_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lags = (1, 2, 4, 8, 12)
    net = AIOM2Net(d=64, n_layers=4, n_heads=4, d_pair=16, n_plan_iters=2, window=32, lags=lags, max_lag=12).to(dev)
    net.eval()

    B, T, ncv, nmv = 2, 16, 6, 3
    cv_f = torch.randn(B, T, ncv, CF_M2, device=dev)
    mv_f = torch.randn(B, T, nmv, MF_M2, device=dev)
    pair = (torch.rand(B, T, ncv, nmv, device=dev) > 0.5).float()
    cm = torch.ones(B, T, ncv, device=dev)
    mm = torch.ones(B, T, nmv, device=dev)

    with torch.no_grad():
        mu_base = net.forward_seq(cv_f, mv_f, pair, cm, mm)[0]

    total_base = sum(p.numel() for p in net.parameters())
    attached = attach_field_lora(net, rank=4, alpha=8.0, scope="planner_and_memory")
    assert len(attached) > 10
    lora_params = field_lora_parameters(net)
    n_lora = sum(p.numel() for p in lora_params)
    assert 0 < n_lora < total_base

    # Bit-exact 0.0 delta at initialization!
    with torch.no_grad():
        mu_init = net.forward_seq(cv_f, mv_f, pair, cm, mm)[0]
    assert float((mu_base - mu_init).abs().max().item()) < 1e-6

    # Perturb LoRA weights -> verify non-zero change, portable extract/load, and lossless merge!
    with torch.no_grad():
        for p in lora_params:
            p.normal_(0.0, 0.05)
        mu_adapted = net.forward_seq(cv_f, mv_f, pair, cm, mm)[0]
    assert float((mu_adapted - mu_base).abs().max().item()) > 1e-4

    # Constitutional zero-formula check on BOTH LoRA-wrapped AND merged controllers!
    ctl_lora = AIOM2Controller(net, device=dev, amp=False)
    assert _contains_forbidden_ref(ctl_lora) is None

    state = extract_field_lora_state(net)
    assert len(state) == len(lora_params)

    merged = merge_field_lora(net, inplace=False)
    assert not any(isinstance(m, FieldLoRALinear) for m in merged.modules())
    with torch.no_grad():
        mu_merged = merged.forward_seq(cv_f, mv_f, pair, cm, mm)[0]
    assert float((mu_adapted - mu_merged).abs().max().item()) < 1e-5
    ctl_merged = AIOM2Controller(merged, device=dev, amp=False)
    assert _contains_forbidden_ref(ctl_merged) is None

    # Verify reload parity
    load_field_lora_state(net, state)
    with torch.no_grad():
        mu_reloaded = net.forward_seq(cv_f, mv_f, pair, cm, mm)[0]
    assert float((mu_adapted - mu_reloaded).abs().max().item()) < 1e-6


def test_zero_oracle_online_field_adaptation_on_unseen_mech_heldout_and_rollback():
    """Run 100% zero-Oracle `OnlineFieldLearner` directly on an unseen `mech-heldout` ODE plant,
    verifying: public dynamics TTT loss decreases, imagined control cost decreases, shadow safety
    gate & atomic rollback protect against regression, and exported deploy controller is 100% clean."""
    torch.manual_seed(123)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lags = (1, 2, 4, 8, 12)
    net = AIOM2Net(d=64, n_layers=4, n_heads=4, d_pair=16, n_plan_iters=2, window=48, lags=lags, max_lag=12).to(dev)
    with torch.no_grad():
        net.planner.mu_init[-1].weight.normal_(0.0, 0.08)

    # Real unseen mechanistic ODE plant (`mech-heldout` — NEVER seen in training!)
    batches = build_suite_batches("mech-heldout", n_units=2, n_windows=1, device="cpu")
    batch = batches[0]

    learner = OnlineFieldLearner(
        net,
        rank=4,
        alpha=8.0,
        lr_ttt=3e-3,
        lr_policy=1e-3,
        kl_coef=0.20,
        max_delta_a=0.45,
        device=dev,
        amp=False,
    )
    ctl = AIOM2Controller(net, device=dev, amp=False)
    ctl.reset(PublicSpec(ncv=batch.ncv, nmv=batch.nmv, dt=1.0))
    rec = FieldTelemetryRecorder()

    st = hflash.reset(batch)
    for k in range(80):
        obs = hflash.observe(batch, st, k, units="normalized", unpaired=False)
        a_pub = ctl.act(obs)
        c_step = rec.record(obs, a_pub)
        assert c_step >= 0.0
        st, _ = hflash.step(batch, st, a_pub.to(dtype=batch.dtype, device=batch.device), k)

    ep = rec.build_episode()
    assert ep.cv_obs.shape[:2] == (batch.n, 80)

    # Verify public_step_cost unit & offset invariance
    obs0 = hflash.observe(batch, st, 80, units="normalized", unpaired=False)
    a0 = torch.zeros(batch.n, batch.nmv)
    c0 = public_step_cost(obs0, a0)
    obs_shift = dict(obs0)
    obs_shift["cv_value"] = 500.0 + 12.5 * obs0["cv_value"]
    obs_shift["cv_target"] = 500.0 + 12.5 * obs0["cv_target"]
    obs_shift["cv_lo"] = 500.0 + 12.5 * obs0["cv_lo"]
    obs_shift["cv_hi"] = 500.0 + 12.5 * obs0["cv_hi"]
    obs_shift["cv_band"] = 12.5 * obs0["cv_band"]
    obs_shift["cv_tol"] = 12.5 * obs0["cv_tol"]
    c1 = public_step_cost(obs_shift, a0)
    assert float((c0 - c1).abs().max().item()) < 1e-4

    rep = learner.adapt_from_episodes([ep], ttt_steps=10, policy_steps=6, max_seq_len=80)
    assert rep.promoted, f"Expected shadow gate promotion, got {rep}"
    assert rep.ttt_loss_after < rep.ttt_loss_before
    assert rep.imag_cost_after <= rep.imag_cost_before + 1e-3
    assert rep.mean_delta_a <= 0.45

    # Verify live rollback restores previous safe weights if post-adapt cost regresses
    adapted_state = extract_field_lora_state(learner.net)
    assert any(float(v.abs().max().item()) > 0.0 for k, v in adapted_state.items() if k.endswith(".lora_b"))
    ok_bad = learner.verify_or_rollback(cost_before=1.0, cost_after=1.50, max_ratio=1.05)
    assert not ok_bad
    rolled_state = extract_field_lora_state(learner.net)
    assert all(float(v.abs().max().item()) == 0.0 for k, v in rolled_state.items() if k.endswith(".lora_b"))

    # Export clean merged standalone deploy controller
    deploy_ctl = learner.export_deploy_controller(merge=True, amp=False)
    assert _contains_forbidden_ref(deploy_ctl) is None


def test_lab_sim_flywheel_finetune_anti_forgetting():
    """Verify Tier-2 `flywheel_finetune` absorbs a tough scenario while anchoring to universal distribution."""
    torch.manual_seed(77)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lags = (1, 2, 4, 8, 12)
    pol = AIOM2Net(d=64, n_layers=4, n_heads=4, d_pair=16, n_plan_iters=2, window=48, lags=lags, max_lag=12).to(dev)
    aux = AuxWorldHeadsM2(d=64, d_pair_in=16, d_pair=32).to(dev)

    hard_fac = OmniPathologyEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 2},
        mixture={"long_delay_rhp": 0.5, "strong_nonlinear": 0.5},
        mech_prob=0.0,
        base_seed=20_268_888,
    )
    anchor_fac = OmniPathologyEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 2},
        mech_prob=0.0,
        base_seed=20_269_111,
    )
    res = flywheel_finetune(
        pol,
        aux,
        hard_factory=hard_fac,
        anchor_factory=anchor_fac,
        iters=2,
        steps=64,
        chunk_len=32,
        micro_batch=2,
        base_steps=2,
        lr=1e-4,
        anchor_kl_coef=0.30,
        opt_kind="adamw",
        device=dev,
        amp=False,
    )
    assert res["iters"] == 2
    assert torch.isfinite(torch.tensor(res["l_world"]))
    assert torch.isfinite(torch.tensor(res["l_anchor_kl"]))


def test_field_adapt_strict_train_val_isolation_and_unverifiable_short_episode():
    """Issue #162: validation tail perturbations must have ZERO effect on training losses or fitted candidate
    weights; a validation ramp must change val_ttt; insufficient holdout must report unverifiable & not promote."""
    import hashlib
    import math

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(855)
        dev = torch.device("cpu")
        lags = (1, 2, 4, 8, 12)
        net = AIOM2Net(d=64, n_layers=4, n_heads=4, d_pair=16, n_plan_iters=2, window=96, lags=lags, max_lag=12).to(dev)
        with torch.no_grad():
            net.planner.mu_init[-1].weight.normal_(0.0, 0.08)

        batches = build_suite_batches("synth-12x5", n_units=2, n_windows=1, device="cpu")
        batch = batches[0]
        ctl = AIOM2Controller(net, device=dev, amp=False)
        ctl.reset(PublicSpec(ncv=batch.ncv, nmv=batch.nmv, dt=1.0, units="normalized"))
        rec = FieldTelemetryRecorder(units="normalized")
        st = hflash.reset(batch)
        for k in range(96):
            obs = hflash.observe(batch, st, k, units="normalized", unpaired=False)
            a_pub = ctl.act(obs)
            rec.record(obs, a_pub)
            st, _ = hflash.step(batch, st, a_pub.to(dtype=batch.dtype, device=batch.device), k)
        ep_base = rec.build_episode()

        base_learner = OnlineFieldLearner(
            copy.deepcopy(net), rank=4, alpha=8.0, lr_ttt=2e-3, lr_policy=1e-3, kl_coef=0.25, max_delta_a=0.50, device=dev, amp=False
        )

        def _lora_digest(sd: dict[str, torch.Tensor]) -> str:
            h = hashlib.sha256()
            for k in sorted(sd.keys()):
                h.update(k.encode("utf-8"))
                h.update(sd[k].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            return h.hexdigest()

        def _run(ep_in):
            lrn = copy.deepcopy(base_learner)
            torch.manual_seed(855)
            rep = lrn.adapt_from_episodes([ep_in], ttt_steps=3, policy_steps=2, max_seq_len=96, val_frac=0.25)
            return rep, _lora_digest(lrn.last_candidate_lora)

        rep0, dig0 = _run(copy.deepcopy(ep_base))
        assert rep0.holdout_verified is True and rep0.val_steps == 24

        # 5 independent perturbations strictly inside the validation tail [72, 96): ZERO effect on train loss or candidate weights!
        perturbs = []
        e1 = copy.deepcopy(ep_base)
        e1.y_band[:, 72:] += 3.0 * e1.is_trk[:, 72:]
        perturbs.append(("val_y_band_const", e1))
        e2 = copy.deepcopy(ep_base)
        e2.step_cost[:, 72:] += 50.0
        perturbs.append(("val_step_cost", e2))
        e3 = copy.deepcopy(ep_base)
        e3.a_can[:, 72:] = -e3.a_can[:, 72:]
        perturbs.append(("val_a_can", e3))
        e4 = copy.deepcopy(ep_base)
        e4.cv_obs[:, 72:] += 2.5
        perturbs.append(("val_cv_obs", e4))
        e5 = copy.deepcopy(ep_base)
        e5.mv_obs[:, 72:] -= 1.5
        perturbs.append(("val_mv_obs", e5))

        for tag, ep_p in perturbs:
            rep_p, dig_p = _run(ep_p)
            assert rep_p.ttt_loss_before == rep0.ttt_loss_before, f"{tag} leaked into ttt_loss_before"
            assert rep_p.ttt_loss_after == rep0.ttt_loss_after, f"{tag} leaked into ttt_loss_after"
            assert rep_p.imag_cost_before == rep0.imag_cost_before, f"{tag} leaked into imag_cost_before"
            assert rep_p.imag_cost_after == rep0.imag_cost_after, f"{tag} leaked into imag_cost_after"
            assert dig_p == dig0, f"{tag} leaked into fitted candidate parameters"

        # Adding a time ramp to validation y_band leaves candidate weights unchanged AND changes val_ttt!
        e_ramp = copy.deepcopy(ep_base)
        ramp = torch.linspace(0.0, 6.0, 24).view(1, 24, 1)
        e_ramp.y_band[:, 72:] += ramp * e_ramp.cm[:, 72:]
        rep_ramp, dig_ramp = _run(e_ramp)
        assert dig_ramp == dig0
        assert rep_ramp.ttt_loss_before == rep0.ttt_loss_before
        assert rep_ramp.val_ttt_before != rep0.val_ttt_before or rep_ramp.val_ttt_after != rep0.val_ttt_after

        # Short episode (< 48 steps -> no valid holdout) MUST be flagged unverifiable and NEVER promoted!
        ep_short = ep_base.slice_time(0, 36)
        lrn_short = copy.deepcopy(base_learner)
        rep_short = lrn_short.adapt_from_episodes([ep_short], ttt_steps=2, policy_steps=1, max_seq_len=36, val_frac=0.25)
        assert rep_short.promoted is False
        assert rep_short.holdout_verified is False
        assert rep_short.val_steps == 0
        assert rep_short.reason.startswith("unverifiable:")
        assert math.isnan(rep_short.val_ttt_before) and math.isnan(rep_short.val_ttt_after)
    finally:
        torch.set_num_threads(prev_threads)


def test_field_telemetry_normalized_vs_physical_setpoint_step_parity_and_segments():
    """Issue #163: normalized telemetry must cancel setpoint steps (-Δr/s) to match physical process increments."""
    from hflash.protocol.obs import build_obs

    # 1. Exact 2-step counterexample: y=10 constant, band=2, setpoint jumps 10 -> 14 -> process dy == 0.0!
    one = torch.ones(1, 2)
    z = torch.zeros(1, 2)
    obs0_n = build_obs(
        y=torch.tensor([[10.0, 10.0]]), prev_y=torch.tensor([[10.0, 10.0]]),
        target=torch.tensor([[10.0, 10.0]]), prev_target=torch.tensor([[10.0, 10.0]]),
        lo=torch.tensor([[6.0, 6.0]]), hi=torch.tensor([[14.0, 14.0]]),
        scale=torch.tensor([[2.0, 2.0]]), cv_mask=one, cv_is_tracked=one, cv_is_zone=z, cv_is_dv=z,
        cv_known=one, cv_age=z, cv_priority=one,
        u=z, prev_u=z, u_lo=-one, u_hi=one, slew=0.1 * one, mv_mask=one,
        pairing=torch.eye(2)[None], gain_sign=one, dt=torch.ones(1), units="normalized",
    )
    obs1_n = build_obs(
        y=torch.tensor([[10.0, 10.0]]), prev_y=torch.tensor([[10.0, 10.0]]),
        target=torch.tensor([[14.0, 10.0]]), prev_target=torch.tensor([[10.0, 10.0]]),
        lo=torch.tensor([[6.0, 6.0]]), hi=torch.tensor([[14.0, 14.0]]),
        scale=torch.tensor([[2.0, 2.0]]), cv_mask=one, cv_is_tracked=one, cv_is_zone=z, cv_is_dv=z,
        cv_known=one, cv_age=z, cv_priority=one,
        u=z, prev_u=z, u_lo=-one, u_hi=one, slew=0.1 * one, mv_mask=one,
        pairing=torch.eye(2)[None], gain_sign=one, dt=torch.ones(1), units="normalized",
    )
    rec2 = FieldTelemetryRecorder(units="normalized")
    rec2.record(obs0_n, z)
    rec2.record(obs1_n, z)
    ep2 = rec2.build_episode()
    assert ep2.coord_offset is not None
    y_lvl = ep2.y_band + ep2.coord_offset
    assert float((y_lvl[:, 1] - y_lvl[:, 0]).abs().max().item()) < 1e-6

    # 2. Dual normalized vs physical replay of a real synth-12x5 trajectory with setpoint steps across h=(1, 4, 16)
    batch = build_suite_batches("synth-12x5", n_units=4, n_windows=1, device="cpu")[0]
    rec_n = FieldTelemetryRecorder(units="normalized")
    rec_p = FieldTelemetryRecorder(units="physical")
    st = hflash.reset(batch)
    gen = torch.Generator().manual_seed(404)
    for k in range(120):
        obs_n = hflash.observe(batch, st, k, units="normalized", unpaired=False)
        obs_p = hflash.observe(batch, st, k, units="physical", unpaired=False)
        act = (0.15 * torch.randn(batch.n, batch.nmv, generator=gen)).clamp(-1.0, 1.0)
        rec_n.record(obs_n, act)
        rec_p.record(obs_p, act)
        st, _ = hflash.step(batch, st, act.to(dtype=batch.dtype), k)
    ep_n = rec_n.build_episode()
    ep_p = rec_p.build_episode()
    assert ep_n.coord_offset is not None and ep_p.coord_offset is not None
    lvl_n = ep_n.y_band + ep_n.coord_offset
    lvl_p = ep_p.y_band + ep_p.coord_offset
    # Only compare channels whose physical cv_band remained constant (same-scale segments in physical episode)
    assert ep_p.seg_id is not None
    for h_off in (1, 4, 16):
        valid = (ep_n.cm[:, :-h_off] > 0.5) & (ep_n.known[:, :-h_off] > 0.5) & (ep_n.known[:, h_off:] > 0.5)
        same_seg = ep_p.seg_id[:, :-h_off] == ep_p.seg_id[:, h_off:]
        if same_seg.ndim == 2:
            same_seg = same_seg[..., None]
        mask = valid & same_seg
        assert bool(mask.any())
        dy_n = lvl_n[:, h_off:] - lvl_n[:, :-h_off]
        dy_p = lvl_p[:, h_off:] - lvl_p[:, :-h_off]
        max_diff = float((dy_n - dy_p).abs()[mask].max().item())
        assert max_diff < 1e-4, f"h={h_off} normalized vs physical dy mismatch: {max_diff}"

    # 3. Discontinuity / new_segment increments seg_id across all channels so cross-segment pairs are masked
    rec_seg = FieldTelemetryRecorder(units="normalized")
    rec_seg.record(obs0_n, z)
    rec_seg.record(obs1_n, z, discontinuity=True)
    ep_seg = rec_seg.build_episode()
    assert ep_seg.seg_id is not None
    assert bool(torch.all(ep_seg.seg_id[0, 0] == 0)) and bool(torch.all(ep_seg.seg_id[0, 1] == 1))


def test_field_telemetry_proposed_vs_executed_matches_online_controller_features():
    """Issue #173 (recorder side): passing `proposed_act` separately from overridden executed `act_pub` keeps
    recorded `mv_obs` (`pa_can`, `act_slip`) bit-exact with the live controller while logging executed `a_can`."""
    from aio.m2_net import encode_public_obs_m2

    torch.manual_seed(917264)
    dev = torch.device("cpu")
    b = hflash.build(2, seed=20_269_333, dims=(6, 3), family="standard_v2", device="cpu")
    net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=32, lags=(1, 2, 4, 8), max_lag=8).eval()
    with torch.no_grad():
        net.planner.mu_init[-1].weight.normal_(0.0, 0.25)

    ctl = AIOM2Controller(net, device=dev, amp=False)
    ctl.reset(PublicSpec(ncv=b.ncv, nmv=b.nmv, dt=1.0, units="normalized"))
    rec = FieldTelemetryRecorder(units="normalized")
    st = hflash.reset(b)
    online_mv_feats = []
    for k in range(12):
        obs = hflash.observe(b, st, k, units="normalized", unpaired=False)
        # Capture exact mv features seen by the live controller before act()
        _, mv_live, _, _, _, _ = encode_public_obs_m2(obs, ctl._prev_act, device=dev, dtype=torch.float32, units="normalized")
        online_mv_feats.append(mv_live)
        a_prop = ctl.act(obs)
        # Simulate external safety override to zero on step 5!
        a_exec = torch.zeros_like(a_prop) if k == 5 else a_prop.clone()
        rec.record(obs, a_exec, proposed_act=a_prop)
        st, _ = hflash.step(b, st, a_exec.to(dtype=b.dtype), k)

    ep = rec.build_episode()
    assert ep.a_prop_can is not None
    # Step 5 records zero executed action in a_can, non-zero proposal in a_prop_can
    assert float(ep.a_can[:, 5].abs().max().item()) == 0.0
    assert float(ep.a_prop_can[:, 5].abs().max().item()) > 1e-4
    # Every recorded step (including step 6 right after override!) matches live controller mv_obs bit-for-bit!
    live_mv = torch.stack(online_mv_feats, dim=1)
    assert float((ep.mv_obs - live_mv).abs().max().item()) < 1e-6


def test_field_telemetry_physical_per_channel_band_segmentation_unit_invariance():
    """Issue #180: per-(plant, channel) physical band segmentation against segment-start band must be
    invariant to another channel's or plant's engineering units (20 kPa vs 20000 Pa), preserve all
    unchanged channels/plants, detect slow cumulative drift, and honor global `discontinuity=True`."""
    from hflash.protocol.obs import build_obs

    torch.manual_seed(180)
    dev = torch.device("cpu")
    net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=1, window=64, lags=(1, 2, 4, 8), max_lag=8).to(dev)
    learner = OnlineFieldLearner(net, rank=4, alpha=8.0, device=dev, amp=False)

    def _run_case(scale_fn, *, disc_step: int | None = None):
        rec = FieldTelemetryRecorder(units="physical")
        one = torch.ones(2, 2)
        z = torch.zeros(2, 2)
        y = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        pair = torch.eye(2)[None].expand(2, 2, 2).clone()
        for k in range(64):
            sc = scale_fn(k)
            obs = build_obs(
                y=y, prev_y=y, target=y, prev_target=y,
                lo=y - 2.0 * sc, hi=y + 2.0 * sc, scale=sc,
                cv_mask=one, cv_is_tracked=one, cv_is_zone=z, cv_is_dv=z,
                cv_known=one, cv_age=z, cv_priority=one,
                u=z, prev_u=z, u_lo=-one, u_hi=one, slew=0.1 * one, mv_mask=one,
                pairing=pair, gain_sign=one, dt=torch.ones(2), units="physical",
            )
            rec.record(obs, z, discontinuity=(disc_step is not None and k == disc_step))
        ep = rec.build_episode()
        with torch.no_grad():
            out = learner.net.forward_seq(ep.cv_obs, ep.mv_obs, ep.pair, ep.cm, ep.mm)
            _, valid_pairs = learner._compute_ttt_loss_with_count(ep, out[2].float(), out[4].float(), ep.a_can, 0, 64)
        # Count per-plant valid pairs and any bogus cross-scale delta (|dy_true| > 1e-6 on constant y)
        y_lvl = ep.y_band + ep.coord_offset
        bogus = 0
        plant1_pairs = 0
        for h_off in learner.ttt_head.HORIZONS:
            same_seg = ep.seg_id[:, h_off:] == ep.seg_id[:, :-h_off]
            dy = (y_lvl[:, h_off:] - y_lvl[:, :-h_off]).abs()
            bogus += int((same_seg & (dy > 1e-6)).sum().item())
            plant1_pairs += int(same_seg[1].sum().item())
        return valid_pairs, bogus, plant1_pairs, ep

    # Case A: 20 kPa on Plant 0 Chan 1; Plant 0 Chan 0 changes 0.125 -> 0.25 at step 32
    vp_kpa, bog_kpa, p1_kpa, _ = _run_case(
        lambda k: torch.tensor([[0.125 if k < 32 else 0.25, 20.0], [1.0, 2.0]])
    )
    # Case B: exact same scenario with 20000 Pa on Plant 0 Chan 1 -> identical 663 pairs, 0 bogus!
    vp_pa, bog_pa, p1_pa, _ = _run_case(
        lambda k: torch.tensor([[0.125 if k < 32 else 0.25, 20000.0], [1.0, 2.0]])
    )
    # Case C: large 20000 Pa placed on Plant 1 -> zero interference with Plant 0!
    vp_p1_pa, bog_p1_pa, p1_big, _ = _run_case(
        lambda k: torch.tensor([[0.125 if k < 32 else 0.25, 20.0], [20000.0, 2.0]])
    )
    assert (vp_kpa, bog_kpa, p1_kpa) == (663, 0, 342)
    assert (vp_pa, bog_pa, p1_pa) == (663, 0, 342)
    assert (vp_p1_pa, bog_p1_pa, p1_big) == (663, 0, 342)

    # Case D: constant band control -> all 684 pairs preserved, 0 bogus
    vp_const, bog_const, p1_const, _ = _run_case(
        lambda k: torch.tensor([[0.125, 20000.0], [1.0, 2.0]])
    )
    assert (vp_const, bog_const, p1_const) == (684, 0, 342)

    # Case E: explicit global discontinuity=True at step 32 -> cuts all 4 channels (600 pairs)
    vp_disc, bog_disc, p1_disc, _ = _run_case(
        lambda k: torch.tensor([[0.125 if k < 32 else 0.25, 20000.0], [1.0, 2.0]]),
        disc_step=32,
    )
    assert (vp_disc, bog_disc, p1_disc) == (600, 0, 300)

    # Case F: slow cumulative band drift (each step 5e-6 < 1e-5, cumulative > 1e-5 vs segment start)
    _, _, _, ep_drift = _run_case(
        lambda k: torch.tensor([[0.125 * ((1.0 + 5e-6) ** k), 20000.0], [1.0, 2.0]])
    )
    assert int(ep_drift.seg_id[0, -1, 0].item()) > 0
    assert int(ep_drift.seg_id[0, -1, 1].item()) == 0
    assert int(ep_drift.seg_id[1, -1, 0].item()) == 0


def test_verify_or_rollback_finite_evidence_boundary_table_and_export_scope():
    """Issue #181: `verify_or_rollback` must reject NaN/Inf/non-positive inputs & non-finite thresholds,
    atomically roll back BOTH LoRA and TTT head, record distinct invalid_evidence vs regressed reasons,
    and leave previously exported standalone `merge=True` copies decoupled from the learner."""
    import hashlib

    torch.manual_seed(181)
    dev = torch.device("cpu")
    net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=1, window=96, lags=(1, 2, 4, 8, 12), max_lag=12).to(dev)
    with torch.no_grad():
        net.planner.mu_init[-1].weight.normal_(0.0, 0.08)

    batch = build_suite_batches("mech-heldout", n_units=2, n_windows=1, device="cpu")[0]
    learner = OnlineFieldLearner(
        net, rank=4, alpha=8.0, lr_ttt=3e-3, lr_policy=1e-3, kl_coef=0.15, max_delta_a=0.45, device=dev, amp=False
    )
    base_ctl = learner.export_deploy_controller(merge=True, amp=False)

    ctl_rec = AIOM2Controller(net, device=dev, amp=False)
    ctl_rec.reset(PublicSpec(ncv=batch.ncv, nmv=batch.nmv, dt=1.0, units="normalized"))
    rec = FieldTelemetryRecorder(units="normalized")
    st = hflash.reset(batch)
    replay_obs = []
    for k in range(96):
        obs = hflash.observe(batch, st, k, units="normalized", unpaired=False)
        if k < 16:
            replay_obs.append(obs)
        a_pub = ctl_rec.act(obs)
        rec.record(obs, a_pub)
        st, _ = hflash.step(batch, st, a_pub.to(dtype=batch.dtype, device=batch.device), k)
    ep = rec.build_episode()

    def _sd_digest(sd: dict[str, torch.Tensor]) -> str:
        h = hashlib.sha256()
        for k in sorted(sd.keys()):
            h.update(k.encode("utf-8"))
            h.update(sd[k].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def _replay_actions(ctl_in) -> torch.Tensor:
        ctl_in.reset(PublicSpec(ncv=batch.ncv, nmv=batch.nmv, dt=1.0, units="normalized"))
        return torch.stack([ctl_in.act(o).detach().cpu() for o in replay_obs], dim=0)

    base_lora_dig = _sd_digest(extract_field_lora_state(learner.net))
    base_ttt_dig = _sd_digest(learner.ttt_head.state_dict())
    base_acts = _replay_actions(base_ctl)

    rep = learner.adapt_from_episodes([ep], ttt_steps=2, policy_steps=1, max_seq_len=96, val_frac=0.25)
    assert rep.promoted is True
    cand_lora_dig = _sd_digest(extract_field_lora_state(learner.net))
    cand_ttt_dig = _sd_digest(learner.ttt_head.state_dict())
    assert cand_lora_dig != base_lora_dig and cand_ttt_dig != base_ttt_dig

    # Export a standalone merged controller BEFORE rollback to verify object-scope decoupling
    pre_rollback_merged_ctl = learner.export_deploy_controller(merge=True, amp=False)
    cand_acts = _replay_actions(pre_rollback_merged_ctl)
    assert float((cand_acts - base_acts).abs().max().item()) > 1e-6

    cases = [
        (1.0, 0.99, 1.05, True, "verified_ok"),
        (1.0, 1.50, 1.05, False, "regressed:"),
        (float("nan"), 1.50, 1.05, False, "invalid_evidence:"),
        (float("inf"), 1.50, 1.05, False, "invalid_evidence:"),
        (float("-inf"), 1.50, 1.05, False, "invalid_evidence:"),
        (1.0, float("nan"), 1.05, False, "invalid_evidence:"),
        (1.0, float("inf"), 1.05, False, "invalid_evidence:"),
        (1.0, 1.50, float("nan"), False, "invalid_evidence:"),
        (1.0, 1.50, float("inf"), False, "invalid_evidence:"),
        (1.0, 1.50, 0.0, False, "invalid_evidence:"),
        (1.0, 1.50, -1.0, False, "invalid_evidence:"),
        (1.75e308, 1.50, 1.05, False, "invalid_evidence:"),
    ]
    for cb, ca, mr, exp_ok, exp_prefix in cases:
        lrn = copy.deepcopy(learner)
        ok = lrn.verify_or_rollback(cb, ca, max_ratio=mr)
        assert ok is exp_ok, f"Case {(cb, ca, mr)}: got {ok}, expected {exp_ok}"
        assert lrn.last_verify_reason is not None and lrn.last_verify_reason.startswith(exp_prefix)
        lora_now = _sd_digest(extract_field_lora_state(lrn.net))
        ttt_now = _sd_digest(lrn.ttt_head.state_dict())
        re_exp_acts = _replay_actions(lrn.export_deploy_controller(merge=True, amp=False))
        diff_vs_base = float((re_exp_acts - base_acts).abs().max().item())
        if exp_ok:
            assert lora_now == cand_lora_dig and ttt_now == cand_ttt_dig
            assert diff_vs_base > 1e-6
        else:
            assert lora_now == base_lora_dig and ttt_now == base_ttt_dig
            assert diff_vs_base == 0.0

    # Object-scope verification: rolling back `learner` reverts newly exported controllers to base,
    # while the previously exported standalone `merge=True` copy remains unchanged (old candidate)!
    assert learner.verify_or_rollback(1.0, 1.50, max_ratio=1.05) is False
    fresh_merged_ctl = learner.export_deploy_controller(merge=True, amp=False)
    assert float((_replay_actions(fresh_merged_ctl) - base_acts).abs().max().item()) == 0.0
    assert float((_replay_actions(pre_rollback_merged_ctl) - cand_acts).abs().max().item()) == 0.0
    assert float((_replay_actions(pre_rollback_merged_ctl) - base_acts).abs().max().item()) > 1e-6


def test_field_adapt_rejects_stale_analyzer_holdout_and_preserves_fresh_samples():
    """Issue #183: holdout validation must require fresh post-action samples acquired inside the holdout
    window (never promoting on re-broadcast training-period analyzer readings), match across normalized
    and physical units, preserve zero-delay constant sensors, and handle extended/mixed batches."""
    import hashlib
    import math

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")

        def _sd_digest(sd: dict[str, torch.Tensor]) -> str:
            h = hashlib.sha256()
            for k in sorted(sd.keys()):
                h.update(k.encode("utf-8"))
                h.update(sd[k].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            return h.hexdigest()

        def _record_async(unit_indices: list[int], total_steps: int, units: str):
            b = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu").select_units(unit_indices)
            rec = FieldTelemetryRecorder(units=units)
            st = hflash.reset(b)
            for k in range(total_steps):
                obs = hflash.observe(b, st, k, units=units)
                val = 0.12 if (k % 26 < 13) else -0.12
                a = torch.full((b.n, 1), val, dtype=torch.float32)
                rec.record(obs, a)
                st, _ = hflash.step(b, st, a.to(dtype=b.dtype), k, calm=True)
            return rec.build_episode()

        def _fresh_learner():
            torch.manual_seed(929)
            net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12).to(dev)
            return OnlineFieldLearner(net, rank=4, device=dev, amp=False)

        # 1. Exact #183 slow-analyzer repro (unit 2, k=39..106, L=68, holdout k=90..106 repeats sample k=71):
        #    BOTH normalized and physical units MUST reject promotion as unverifiable and restore base weights!
        for u_mode in ("normalized", "physical"):
            ep_stale = _record_async([2], 107, u_mode).slice_time(39, 107)
            lrn = _fresh_learner()
            base_lora = _sd_digest(extract_field_lora_state(lrn.net))
            base_ttt = _sd_digest(lrn.ttt_head.state_dict())
            torch.manual_seed(855)
            rep = lrn.adapt_from_episodes([ep_stale], ttt_steps=2, policy_steps=1, max_seq_len=68, val_frac=0.25)
            assert rep.promoted is False, f"{u_mode}: stale holdout must NOT promote"
            assert rep.holdout_verified is False
            assert rep.val_steps == 17
            assert rep.val_response_pairs == 0
            assert rep.val_unique_samples == 0
            assert rep.val_covered_channels == 0
            assert rep.val_active_channels == 1
            assert rep.reason == "unverifiable:no_fresh_holdout_response"
            assert math.isnan(rep.val_ttt_before) and math.isnan(rep.val_ttt_after)
            assert _sd_digest(extract_field_lora_state(lrn.net)) == base_lora
            assert _sd_digest(lrn.ttt_head.state_dict()) == base_ttt

        # 2. Instantaneous sensor control (unit 11 from same seed): all 30 fresh pairs preserved in both units!
        for u_mode in ("normalized", "physical"):
            ep_fast = _record_async([11], 107, u_mode).slice_time(39, 107)
            lrn = _fresh_learner()
            torch.manual_seed(855)
            rep_fast = lrn.adapt_from_episodes([ep_fast], ttt_steps=2, policy_steps=1, max_seq_len=68, val_frac=0.25)
            assert rep_fast.holdout_verified is True
            assert rep_fast.val_response_pairs == 30
            assert rep_fast.val_unique_samples == 16
            assert rep_fast.val_covered_channels == 1
            assert rep_fast.val_active_channels == 1

        # 3a. Analyzer with lag >= max(HORIZONS)=16 (unit 2, an_T=18): even an extended 140-step window
        #     honestly has 0 post-action samples within 16 steps -> remains unverifiable!
        ep_long_18 = _record_async([2], 180, "normalized").slice_time(40, 180)
        lrn_long_18 = _fresh_learner()
        torch.manual_seed(855)
        rep_long_18 = lrn_long_18.adapt_from_episodes([ep_long_18], ttt_steps=2, policy_steps=1, max_seq_len=140, val_frac=0.35)
        assert rep_long_18.holdout_verified is False and rep_long_18.val_response_pairs == 0

        # 3b. Slow analyzer with 0 < an_T < 16 (lag inside prediction horizon): extended holdout window
        #     captures multiple fresh post-action deliveries -> verifiable (not dropping all age > 0 analyzers)!
        b_pool = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu")
        an_t_vals = b_pool.c["an_T"][:, 0].tolist()
        med_lag_idx = next(i for i, v in enumerate(an_t_vals) if 4 <= int(v) <= 12)
        ep_long_med = _record_async([med_lag_idx], 180, "normalized").slice_time(40, 180)
        lrn_long_med = _fresh_learner()
        torch.manual_seed(855)
        rep_long_med = lrn_long_med.adapt_from_episodes([ep_long_med], ttt_steps=2, policy_steps=1, max_seq_len=140, val_frac=0.35)
        assert rep_long_med.holdout_verified is True
        assert rep_long_med.val_response_pairs > 0 and rep_long_med.val_unique_samples > 0
        assert rep_long_med.val_covered_channels == 1

        # 4. Mixed batch (unit 2 stale + unit 11 instantaneous): default strict scope rejects unverified unit 2,
        #    while explicit opt-in `allow_partial_batch_coverage=True` counts only unit 11's 30 fresh pairs!
        ep_mix = _record_async([2, 11], 107, "normalized").slice_time(39, 107)
        lrn_mix = _fresh_learner()
        torch.manual_seed(855)
        rep_mix_strict = lrn_mix.adapt_from_episodes([ep_mix], ttt_steps=2, policy_steps=1, max_seq_len=68, val_frac=0.25)
        assert rep_mix_strict.promoted is False and rep_mix_strict.holdout_verified is False
        assert rep_mix_strict.reason == "unverifiable:partial_unit_holdout_coverage(1/2)"
        assert rep_mix_strict.val_response_pairs == 30
        assert rep_mix_strict.val_covered_channels == 1 and rep_mix_strict.val_active_channels == 2
        assert rep_mix_strict.val_covered_units == 1 and rep_mix_strict.val_active_units == 2
        assert [u["verified"] for u in rep_mix_strict.val_unit_coverage] == [False, True]

        lrn_mix_opt = _fresh_learner()
        torch.manual_seed(855)
        rep_mix_opt = lrn_mix_opt.adapt_from_episodes(
            [ep_mix], ttt_steps=2, policy_steps=1, max_seq_len=68, val_frac=0.25, allow_partial_batch_coverage=True
        )
        assert rep_mix_opt.holdout_verified is True
        assert rep_mix_opt.val_response_pairs == 30
        assert rep_mix_opt.val_covered_units == 1 and rep_mix_opt.val_active_units == 2

        # 5. Zero-delay sensor repeating the exact same numeric value: MUST keep all 30 pairs (no value-diff heuristic!)
        from hflash.protocol.obs import build_obs

        rec_const = FieldTelemetryRecorder(units="physical")
        one = torch.ones(1, 1)
        z = torch.zeros(1, 1)
        for _ in range(68):
            obs = build_obs(
                y=one, prev_y=one, target=one, prev_target=one,
                lo=z, hi=2.0 * one, scale=one,
                cv_mask=one, cv_is_tracked=one, cv_is_zone=z, cv_is_dv=z,
                cv_known=one, cv_age=z, cv_priority=one,
                u=z, prev_u=z, u_lo=-one, u_hi=one, slew=0.1 * one, mv_mask=one,
                pairing=one.unsqueeze(-1), gain_sign=one, dt=torch.tensor([5.0]), units="physical",
            )
            rec_const.record(obs, z)
        ep_const = rec_const.build_episode()
        lrn_const = _fresh_learner()
        torch.manual_seed(855)
        rep_const = lrn_const.adapt_from_episodes([ep_const], ttt_steps=2, policy_steps=1, max_seq_len=68, val_frac=0.25)
        assert rep_const.holdout_verified is True
        assert rep_const.val_response_pairs == 30
        assert rep_const.val_unique_samples == 16

        # 6. Cross-check 64-unit 12x5 mask counts on async_lab_fouling & standard_v2 (#183 + #232 exact norm==phys parity)
        for fam, exp_pairs, exp_uniq in (
            ("async_lab_fouling", 20440, 7948),
            ("standard_v2", 35145, 13843),
        ):
            b64 = hflash.build(64, seed=2030182, dims=(12, 5), family=fam, device="cpu")
            for u_mode_64 in ("normalized", "physical"):
                rec64 = FieldTelemetryRecorder(units=u_mode_64)
                st64 = hflash.reset(b64)
                z64 = torch.zeros(64, 5, dtype=torch.float32)
                for k in range(241):
                    obs64 = hflash.observe(b64, st64, k, units=u_mode_64)
                    rec64.record(obs64, z64)
                    st64, _ = hflash.step(b64, st64, z64.to(dtype=b64.dtype), k, calm=True)
                ep64_val = rec64.build_episode().slice_time(241 - 40, 241)
                lrn64 = _fresh_learner()
                with torch.no_grad():
                    out64 = lrn64.net.forward_seq(ep64_val.cv_obs, ep64_val.mv_obs, ep64_val.pair, ep64_val.cm, ep64_val.mm)
                    _, n_p, n_u, _, _ = lrn64._compute_ttt_loss_stats(
                        ep64_val, out64[2].float(), out64[4].float(), ep64_val.a_can, 0, 40, require_fresh_response=True
                    )
                assert (n_p, n_u) == (exp_pairs, exp_uniq), (
                    f"{fam} ({u_mode_64}): got {(n_p, n_u)}, expected {(exp_pairs, exp_uniq)}"
                )
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_legacy_episode_without_sample_age_is_unverifiable():
    """Issue #185: legacy `FieldEpisode` missing `cv_age_steps` (`None`) must NEVER be treated as zero-delay
    during holdout verification; training candidate digest stays identical while Stage C returns
    `unverifiable:missing_sample_age` and rolls back, whereas explicit zero-age migration succeeds."""
    from dataclasses import fields
    import hashlib
    from aio.field_adapt import FieldEpisode

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")

        def _sd_digest(sd: dict[str, torch.Tensor]) -> str:
            h = hashlib.sha256()
            for k in sorted(sd.keys()):
                h.update(k.encode("utf-8"))
                h.update(sd[k].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            return h.hexdigest()

        def _record_unit(unit_idx: int) -> FieldEpisode:
            b = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu").select_units([unit_idx])
            rec = FieldTelemetryRecorder(units="normalized")
            st = hflash.reset(b)
            for k in range(107):
                obs = hflash.observe(b, st, k, units="normalized")
                a = torch.full((1, 1), 0.12 if (k % 26 < 13) else -0.12, dtype=torch.float32)
                rec.record(obs, a)
                st, _ = hflash.step(b, st, a.to(dtype=b.dtype), k, calm=True)
            return rec.build_episode().slice_time(39, 107)

        def _run(ep_in: FieldEpisode):
            torch.manual_seed(929)
            net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12).to(dev)
            lrn = OnlineFieldLearner(net, rank=4, device=dev, amp=False)
            base_lora = _sd_digest(extract_field_lora_state(lrn.net))
            base_ttt = _sd_digest(lrn.ttt_head.state_dict())
            torch.manual_seed(855)
            rep = lrn.adapt_from_episodes([ep_in], ttt_steps=2, policy_steps=1, max_seq_len=68, val_frac=0.25)
            return rep, lrn, base_lora, base_ttt

        # 1. Exact #185 repro: stale unit 2 WITH cv_age_steps vs legacy reconstruction WITHOUT cv_age_steps
        ep_new = _record_unit(2)
        ep_legacy = FieldEpisode(**{
            f.name: getattr(ep_new, f.name) for f in fields(ep_new) if f.name != "cv_age_steps"
        })
        assert ep_legacy.cv_age_steps is None

        rep_new, lrn_new, base_l_new, base_t_new = _run(ep_new)
        rep_leg, lrn_leg, base_l_leg, base_t_leg = _run(ep_legacy)

        # Candidate training is identical; BOTH reject promotion and roll back to exact base weights!
        assert _sd_digest(lrn_new.last_candidate_lora) == _sd_digest(lrn_leg.last_candidate_lora)
        assert rep_new.promoted is False and rep_new.reason == "unverifiable:no_fresh_holdout_response"
        assert rep_leg.promoted is False and rep_leg.holdout_verified is False
        assert rep_leg.val_response_pairs == 0 and rep_leg.val_unique_samples == 0
        assert rep_leg.reason == "unverifiable:missing_sample_age"
        assert _sd_digest(extract_field_lora_state(lrn_leg.net)) == base_l_leg
        assert _sd_digest(lrn_leg.ttt_head.state_dict()) == base_t_leg
        assert _sd_digest(extract_field_lora_state(lrn_new.net)) == base_l_new
        assert _sd_digest(lrn_new.ttt_head.state_dict()) == base_t_new

        # 2. Explicit synchronous zero-age migration on instantaneous unit 11 restores verified 30 pairs / 16 samples
        ep_fast = _record_unit(11)
        ep_fast_legacy = FieldEpisode(**{
            f.name: getattr(ep_fast, f.name) for f in fields(ep_fast) if f.name != "cv_age_steps"
        })
        rep_fast_leg, _, _, _ = _run(ep_fast_legacy)
        assert rep_fast_leg.promoted is False and rep_fast_leg.reason == "unverifiable:missing_sample_age"

        rep_fast_mig, _, _, _ = _run(ep_fast_legacy.with_synchronous_zero_age())
        assert rep_fast_mig.holdout_verified is True
        assert rep_fast_mig.val_response_pairs == 30 and rep_fast_mig.val_unique_samples == 16
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_excludes_dv_rows_from_holdout_gate_and_tracks_per_unit_coverage():
    """Issue #186: measured disturbance (DV) rows must NEVER pass Stage-C shadow gate or dilute holdout
    loss when controlled CVs have zero fresh responses; mixed batches must verify per-unit coverage."""
    import hashlib
    import math

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        b_all = hflash.build(256, seed=2030182, dims=(2, 1), family="async_lab_fouling", device="cpu")

        def _sd_digest(sd: dict[str, torch.Tensor]) -> str:
            h = hashlib.sha256()
            for k in sorted(sd.keys()):
                h.update(k.encode("utf-8"))
                h.update(sd[k].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            return h.hexdigest()

        def _record_units(indices: list[int]):
            b = b_all.select_units(indices)
            rec = FieldTelemetryRecorder(units="normalized")
            st = hflash.reset(b)
            for k in range(107):
                obs = hflash.observe(b, st, k, units="normalized")
                a = torch.full((b.n, 1), 0.12 if (k % 26 < 13) else -0.12, dtype=torch.float32)
                rec.record(obs, a)
                st, _ = hflash.step(b, st, a.to(dtype=b.dtype), k, calm=True)
            return rec.build_episode().slice_time(39, 107)

        def _run(ep_in, **kw):
            torch.manual_seed(929)
            net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12).to(dev)
            lrn = OnlineFieldLearner(net, rank=4, device=dev, amp=False)
            base_lora = _sd_digest(extract_field_lora_state(lrn.net))
            base_ttt = _sd_digest(lrn.ttt_head.state_dict())
            torch.manual_seed(855)
            rep = lrn.adapt_from_episodes([ep_in], ttt_steps=2, policy_steps=1, max_seq_len=68, val_frac=0.25, **kw)
            return rep, lrn, base_lora, base_ttt

        # 1. Exact #186 repro: units 0 and 1 have 0 fresh pairs on controlled CV row 0 and 30 fresh pairs on DV row 1!
        for uid in (0, 1):
            ep_dv = _record_units([uid])
            # Confirm setup: row 0 is controlled, row 1 is DV (not tracked and not zone)
            assert float((ep_dv.is_trk[0, 0, 0] + ep_dv.is_zon[0, 0, 0]).item()) > 0.5
            assert float((ep_dv.is_trk[0, 0, 1] + ep_dv.is_zon[0, 0, 1]).item()) == 0.0

            rep, lrn, base_lora, base_ttt = _run(ep_dv)
            assert rep.promoted is False, f"unit {uid}: DV-only fresh rows must NOT promote"
            assert rep.holdout_verified is False
            assert rep.val_response_pairs == 0
            assert rep.val_unique_samples == 0
            assert rep.val_covered_channels == 0 and rep.val_active_channels == 1
            assert rep.val_covered_units == 0 and rep.val_active_units == 1
            assert rep.reason == "unverifiable:no_fresh_holdout_response"
            assert math.isnan(rep.val_ttt_before) and math.isnan(rep.val_ttt_after)
            assert _sd_digest(extract_field_lora_state(lrn.net)) == base_lora
            assert _sd_digest(lrn.ttt_head.state_dict()) == base_ttt

        # 2. Find a unit with BOTH fresh controlled CV (row 0, an_T==0) AND DV (row 1):
        #    perturbing DV y_band in the holdout tail MUST have ZERO effect on val_ttt_before / val_ttt_after!
        fresh_dv_uid = next(
            i for i in range(256)
            if int(b_all.c["an_T"][i, 0].item()) == 0
            and float((b_all.c["trk"][i, 0] + b_all.c["zon"][i, 0]).item()) > 0.5
            and float((b_all.c["trk"][i, 1] + b_all.c["zon"][i, 1]).item()) == 0.0
        )
        ep_ok = _record_units([fresh_dv_uid])
        ep_ok_dv_pert = copy.deepcopy(ep_ok)
        ep_ok_dv_pert.y_band[:, 51:, 1] += 15.0  # massive perturbation strictly on DV row in holdout tail
        rep_ok, _, _, _ = _run(ep_ok)
        rep_ok_p, _, _, _ = _run(ep_ok_dv_pert)
        assert rep_ok.holdout_verified is True and rep_ok.val_response_pairs == 30
        assert rep_ok.val_ttt_before == rep_ok_p.val_ttt_before
        assert rep_ok.val_ttt_after == rep_ok_p.val_ttt_after

        # 3. Mixed batch [unit 0 (stale CV + fresh DV), fresh_dv_uid (fresh CV + fresh DV)]:
        #    unit 0 MUST NOT be rubber-stamped by fresh_dv_uid under default strict scope!
        ep_mix = _record_units([0, fresh_dv_uid])
        rep_mix, lrn_mix, base_l_mix, base_t_mix = _run(ep_mix)
        assert rep_mix.promoted is False and rep_mix.holdout_verified is False
        assert rep_mix.reason == "unverifiable:partial_unit_holdout_coverage(1/2)"
        assert rep_mix.val_covered_units == 1 and rep_mix.val_active_units == 2
        assert [u["verified"] for u in rep_mix.val_unit_coverage] == [False, True]
        assert _sd_digest(extract_field_lora_state(lrn_mix.net)) == base_l_mix
        assert _sd_digest(lrn_mix.ttt_head.state_dict()) == base_t_mix
    finally:
        torch.set_num_threads(prev_threads)


def test_field_telemetry_recorder_clones_shared_input_buffers_across_tensor_numpy_and_units():
    """Issue #188: reusing a caller-owned Tensor or NumPy input buffer across devices/steps after
    `record()` returns must NEVER mutate already-recorded telemetry history or flip holdout decisions."""
    from dataclasses import fields
    import numpy as np

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        batch = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu").select_units([2, 11])

        for u_mode, use_numpy in (("normalized", False), ("normalized", True), ("physical", False)):
            indep_a = FieldTelemetryRecorder(units=u_mode)
            shared_a = FieldTelemetryRecorder(units=u_mode)
            shared_b = FieldTelemetryRecorder(units=u_mode)

            buf_age = np.empty((1, 1), dtype=np.float32) if use_numpy else torch.empty(1, 1, dtype=torch.float32)
            buf_cm = np.empty((1, 1), dtype=np.float32) if use_numpy else torch.empty(1, 1, dtype=torch.float32)
            buf_trk = np.empty((1, 1), dtype=np.float32) if use_numpy else torch.empty(1, 1, dtype=torch.float32)
            buf_zon = np.empty((1, 1), dtype=np.float32) if use_numpy else torch.empty(1, 1, dtype=torch.float32)
            buf_mm = np.empty((1, 1), dtype=np.float32) if use_numpy else torch.empty(1, 1, dtype=torch.float32)

            st = hflash.reset(batch)
            for t in range(107):
                obs = hflash.observe(batch, st, t, units=u_mode)
                req = torch.full((2, 1), 0.12 if (t % 26 < 13) else -0.12, dtype=torch.float32)
                for i, rec in enumerate((shared_a, shared_b)):
                    row = {
                        k: (v[i : i + 1].clone() if (isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == 2) else v.clone())
                        for k, v in obs.items()
                    }
                    if use_numpy:
                        row_in = {k: v.detach().cpu().numpy().copy() for k, v in row.items()}
                        np.copyto(buf_age, row_in["cv_age"])
                        np.copyto(buf_cm, row_in["cv_mask"])
                        np.copyto(buf_trk, row_in["cv_is_tracked"])
                        np.copyto(buf_zon, row_in["cv_is_zone"])
                        np.copyto(buf_mm, row_in["mv_mask"])
                    else:
                        row_in = dict(row)
                        buf_age.copy_(row["cv_age"])
                        buf_cm.copy_(row["cv_mask"])
                        buf_trk.copy_(row["cv_is_tracked"])
                        buf_zon.copy_(row["cv_is_zone"])
                        buf_mm.copy_(row["mv_mask"])
                    if i == 0:
                        indep_a.record(row, req[:1])
                    rec.record(
                        {
                            **row_in,
                            "cv_age": buf_age,
                            "cv_mask": buf_cm,
                            "cv_is_tracked": buf_trk,
                            "cv_is_zone": buf_zon,
                            "mv_mask": buf_mm,
                        },
                        req[i : i + 1],
                    )
                st, _ = hflash.step(batch, st, req.to(dtype=batch.dtype), t, calm=True)

            ep_indep = indep_a.build_episode().slice_time(39, 107)
            ep_shared = shared_a.build_episode().slice_time(39, 107)

            for f in fields(ep_indep):
                v0 = getattr(ep_indep, f.name)
                v1 = getattr(ep_shared, f.name)
                if isinstance(v0, torch.Tensor):
                    assert torch.equal(v0, v1), f"{u_mode}/np={use_numpy}: field {f.name} mutated via shared buffer"

            def _adapt(ep_in):
                torch.manual_seed(929)
                net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12).to(dev)
                lrn = OnlineFieldLearner(net, rank=4, device=dev, amp=False)
                torch.manual_seed(855)
                return lrn.adapt_from_episodes([ep_in], ttt_steps=2, policy_steps=1, max_seq_len=68, val_frac=0.25)

            r_indep = _adapt(ep_indep)
            r_shared = _adapt(ep_shared)
            assert r_indep.promoted is False and r_shared.promoted is False
            assert r_indep.reason == "unverifiable:no_fresh_holdout_response" == r_shared.reason
            assert r_shared.val_response_pairs == 0 and r_shared.val_unique_samples == 0
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_registers_short_episodes_in_unit_coverage_and_preserves_order():
    """Issue #189: short episodes lacking a full holdout tail (`L_val == 0`) must still be registered in
    active unit coverage with their original `episode_idx` so strict mode rejects `1/2` (both orders)."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        b_pool = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu")

        def _rec_unit(uid: int):
            b = b_pool.select_units([uid])
            rec = FieldTelemetryRecorder(units="normalized")
            st = hflash.reset(b)
            for k in range(107):
                obs = hflash.observe(b, st, k, units="normalized")
                a = torch.full((1, 1), 0.12 if (k % 26 < 13) else -0.12, dtype=torch.float32)
                rec.record(obs, a)
                st, _ = hflash.step(b, st, a.to(dtype=b.dtype), k, calm=True)
            return rec.build_episode()

        ep_a_full = _rec_unit(11)
        ep_b_full = _rec_unit(2)
        a = ep_a_full.slice_time(39, 107)         # 68 steps, instantaneous (verifiable)
        long_b = ep_b_full.slice_time(39, 107)    # 68 steps, stale (0 fresh pairs)
        short_b = ep_b_full.slice_time(43, 107)   # 64 steps, L_val=0 (insufficient holdout)

        def _run(eps, **kw):
            torch.manual_seed(929)
            net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12).to(dev)
            lrn = OnlineFieldLearner(net, rank=4, device=dev, amp=False)
            torch.manual_seed(855)
            return lrn.adapt_from_episodes(eps, ttt_steps=2, policy_steps=1, **kw)

        r_a = _run([a])
        assert r_a.promoted is True and r_a.val_covered_units == 1 and r_a.val_active_units == 1

        r_sb = _run([short_b])
        assert r_sb.promoted is False and r_sb.val_steps == 0
        assert r_sb.val_covered_units == 0 and r_sb.val_active_units == 1
        assert r_sb.val_unit_coverage[0]["episode_idx"] == 0
        assert r_sb.val_unit_coverage[0]["reason"] == "insufficient_holdout"

        r_ab_long = _run([a, long_b])
        assert r_ab_long.promoted is False and r_ab_long.val_covered_units == 1 and r_ab_long.val_active_units == 2
        assert r_ab_long.reason == "unverifiable:partial_unit_holdout_coverage(1/2)"

        # Exact #189 repro: shortening B from 68 -> 64 MUST stay 1/2 rejected (NOT flip to 1/1 passed!)
        r_ab_short = _run([a, short_b])
        assert r_ab_short.promoted is False and r_ab_short.holdout_verified is False
        assert r_ab_short.val_covered_units == 1 and r_ab_short.val_active_units == 2
        assert r_ab_short.reason == "unverifiable:partial_unit_holdout_coverage(1/2)"
        assert [(u["episode_idx"], u["verified"]) for u in r_ab_short.val_unit_coverage] == [(0, True), (1, False)]
        assert r_ab_short.val_unit_coverage[1]["reason"] == "insufficient_holdout"

        # Reversed order [short_b, a]: identical 1/2 rejection and accurate original episode indices!
        r_ba_short = _run([short_b, a])
        assert r_ba_short.promoted is False and r_ba_short.holdout_verified is False
        assert r_ba_short.val_covered_units == 1 and r_ba_short.val_active_units == 2
        assert r_ba_short.reason == "unverifiable:partial_unit_holdout_coverage(1/2)"
        assert [(u["episode_idx"], u["verified"]) for u in r_ba_short.val_unit_coverage] == [(0, False), (1, True)]
        assert r_ba_short.val_unit_coverage[0]["reason"] == "insufficient_holdout"

        # Explicit allow_partial_batch_coverage=True still reports honest 1/2 active coverage
        r_ab_opt = _run([a, short_b], allow_partial_batch_coverage=True)
        assert r_ab_opt.val_covered_units == 1 and r_ab_opt.val_active_units == 2
        assert r_ab_opt.holdout_verified is True
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_rolling_windows_unified_source_timeline_zero_leakage_and_reuse_tracking():
    """Issue #190: overlapping rolling windows from the same recorded stream must share ONE unified source
    train/val cutoff (zero holdout steps leaking into any window's gradients or AWR, zero double-counted
    coverage), flag unverified independence when provenance is absent, and track cross-call holdout reuse."""
    import hashlib
    from dataclasses import replace

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        b = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu").select_units([11])
        rec = FieldTelemetryRecorder(units="normalized")
        st = hflash.reset(b)
        for k in range(107):
            obs = hflash.observe(b, st, k, units="normalized")
            a = torch.full((1, 1), 0.12 if (k % 26 < 13) else -0.12, dtype=torch.float32)
            rec.record(obs, a)
            st, _ = hflash.step(b, st, a.to(dtype=b.dtype), k, calm=True)
        z = rec.build_episode()
        x = z.slice_time(0, 68)
        y = z.slice_time(39, 107)
        assert x.source_id == y.source_id == z.source_id
        assert x.time_index is not None and y.time_index is not None
        assert int(x.time_index[0].item()) == 0 and int(x.time_index[-1].item()) == 67
        assert int(y.time_index[0].item()) == 39 and int(y.time_index[-1].item()) == 106

        def _lora_digest(sd: dict[str, torch.Tensor]) -> str:
            h = hashlib.sha256()
            for k in sorted(sd.keys()):
                h.update(k.encode("utf-8"))
                h.update(sd[k].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            return h.hexdigest()

        def _make_learner():
            torch.manual_seed(929)
            net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=128, lags=(1, 2, 4, 8, 12), max_lag=12).to(dev)
            return OnlineFieldLearner(net, rank=4, device=dev, amp=False)

        # 1. Exact #190 rolling-window call: unified timeline [0, 107) cuts ONCE at t=80 (val=[80, 107), 27 steps),
        #    logical unit coverage is 1/1 (NOT double-counted 2/2!), matching single full [z] holdout length!
        lrn_xy = _make_learner()
        torch.manual_seed(855)
        rep_xy = lrn_xy.adapt_from_episodes([x, y], ttt_steps=2, policy_steps=1)
        dig_xy = _lora_digest(lrn_xy.last_candidate_lora)

        lrn_z = _make_learner()
        torch.manual_seed(855)
        rep_z = lrn_z.adapt_from_episodes([z], ttt_steps=2, policy_steps=1)

        assert rep_xy.cross_episode_independence_verified is True
        assert rep_xy.val_steps == rep_z.val_steps == 27
        assert rep_xy.val_covered_units == 1 and rep_xy.val_active_units == 1
        assert rep_xy.val_reused_samples == 0

        # 2. Zero-leakage perturbation proof: perturbing EVERY holdout step [80, 107) inside `y` (local [41, 68))
        #    MUST produce ZERO change in training losses or fitted candidate LoRA weights!
        y_pert = copy.deepcopy(y)
        y_pert.y_band[:, 41:] += 5.0
        y_pert.step_cost[:, 41:] += 80.0
        y_pert.a_can[:, 41:] = -y_pert.a_can[:, 41:]
        y_pert.cv_obs[:, 41:] += 3.0
        lrn_xy_p = _make_learner()
        torch.manual_seed(855)
        rep_xy_p = lrn_xy_p.adapt_from_episodes([x, y_pert], ttt_steps=2, policy_steps=1)
        assert _lora_digest(lrn_xy_p.last_candidate_lora) == dig_xy
        assert rep_xy_p.ttt_loss_before == rep_xy.ttt_loss_before
        assert rep_xy_p.ttt_loss_after == rep_xy.ttt_loss_after
        assert rep_xy_p.imag_cost_before == rep_xy.imag_cost_before
        assert rep_xy_p.imag_cost_after == rep_xy.imag_cost_after

        # 3. Cross-call holdout reuse tracking on the SAME learner distinguishes repeated validation use
        torch.manual_seed(855)
        rep_xy_2 = lrn_xy.adapt_from_episodes([x, y], ttt_steps=1, policy_steps=1)
        assert rep_xy_2.val_reused_samples > 0

        # 4. Unknown cross-episode provenance (source_id=None): allowed by default with explicit unverified flag,
        #    or rejected when require_provenance_for_multi_episode=True!
        x_anon = replace(x, source_id=None, time_index=None)
        y_anon = replace(y, source_id=None, time_index=None)
        lrn_anon = _make_learner()
        torch.manual_seed(855)
        rep_anon = lrn_anon.adapt_from_episodes([x_anon, y_anon], ttt_steps=2, policy_steps=1)
        assert rep_anon.cross_episode_independence_verified is False
        assert "cross_episode_independence_unverified" in rep_anon.reason

        lrn_anon_strict = _make_learner()
        torch.manual_seed(855)
        rep_anon_strict = lrn_anon_strict.adapt_from_episodes(
            [x_anon, y_anon], ttt_steps=2, policy_steps=1, require_provenance_for_multi_episode=True
        )
        assert rep_anon_strict.promoted is False and rep_anon_strict.holdout_verified is False
        assert rep_anon_strict.reason == "unverifiable:cross_episode_independence_unverified"
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_transactional_isolation_on_shape_error_and_mid_step_cancellation():
    """Issue #192: `adapt_from_episodes` must validate shapes upfront and work strictly on isolated
    candidate clones so neither mid-optimization readers nor callers after Exception / BaseException
    cancellation ever observe unverified weights or corrupted training/requires_grad state."""
    import dataclasses
    import hashlib

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        b_pool = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu")

        def _rec(uid: int):
            b = b_pool.select_units([uid])
            rec = FieldTelemetryRecorder(units="normalized")
            st = hflash.reset(b)
            obs_list = []
            for k in range(107):
                obs = hflash.observe(b, st, k, units="normalized")
                if k < 24:
                    obs_list.append(obs)
                a = torch.full((1, 1), 0.12 if (k % 26 < 13) else -0.12, dtype=torch.float32)
                rec.record(obs, a)
                st, _ = hflash.step(b, st, a.to(dtype=b.dtype), k, calm=True)
            return rec.build_episode(), obs_list

        ep_a, obs_a24 = _rec(11)
        ep_b, _ = _rec(2)
        a68 = ep_a.slice_time(39, 107)
        b68 = ep_b.slice_time(39, 107)

        def _sd_digest(sd: dict[str, torch.Tensor]) -> str:
            h = hashlib.sha256()
            for k in sorted(sd.keys()):
                h.update(k.encode("utf-8"))
                h.update(sd[k].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            return h.hexdigest()

        def _replay24(ctl_in) -> torch.Tensor:
            ctl_in.reset(PublicSpec(ncv=1, nmv=1, dt=1.0, units="normalized"))
            return torch.stack([ctl_in.act(o).detach().cpu() for o in obs_a24], dim=0)

        def _fresh_promoted_learner():
            torch.manual_seed(929)
            net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12).to(dev)
            lrn = OnlineFieldLearner(net, rank=4, device=dev, amp=False)
            torch.manual_seed(855)
            rep1 = lrn.adapt_from_episodes([a68], ttt_steps=2, policy_steps=1, require_provenance_for_multi_episode=True)
            assert rep1.promoted is True
            return lrn

        # Case A: malformed truncated `step_cost` raises ValueError upfront with ZERO mutation to approved state
        lrn_a = _fresh_promoted_learner()
        locked_a = lrn_a.export_deploy_controller(merge=True, amp=False)
        live_a = lrn_a.export_deploy_controller(merge=False, amp=False)
        acts_ref = _replay24(locked_a)
        live_acts_ref = _replay24(live_a)
        lora_ref = _sd_digest(extract_field_lora_state(lrn_a.net))
        ttt_ref = _sd_digest(lrn_a.ttt_head.state_dict())
        req_lora_ref = sum(1 for p in field_lora_parameters(lrn_a.net) if p.requires_grad)
        req_ttt_ref = sum(1 for p in lrn_a.ttt_head.parameters() if p.requires_grad)
        assert lrn_a.net.training is False

        bad_b68 = dataclasses.replace(b68, step_cost=b68.step_cost[:, :50].clone())
        try:
            lrn_a.adapt_from_episodes([bad_b68], ttt_steps=2, policy_steps=1)
            raise AssertionError("Expected ValueError on truncated step_cost")
        except ValueError as exc:
            assert "step_cost" in str(exc)

        assert lrn_a.net.training is False
        assert len(lrn_a.history) == 1
        assert _sd_digest(extract_field_lora_state(lrn_a.net)) == lora_ref
        assert _sd_digest(lrn_a.ttt_head.state_dict()) == ttt_ref
        assert sum(1 for p in field_lora_parameters(lrn_a.net) if p.requires_grad) == req_lora_ref
        assert sum(1 for p in lrn_a.ttt_head.parameters() if p.requires_grad) == req_ttt_ref
        assert float((_replay24(lrn_a.export_deploy_controller(merge=True, amp=False)) - acts_ref).abs().max().item()) == 0.0
        assert float((_replay24(live_a) - live_acts_ref).abs().max().item()) == 0.0

        # Case B: all fields valid + mid-Stage-B BaseException cancellation via global optimizer step post hook
        class _Cancelled(BaseException):
            pass

        lrn_c = _fresh_promoted_learner()
        live_c = lrn_c.export_deploy_controller(merge=False, amp=False)
        step_calls = [0]
        mid_export_diff = [None]
        mid_live_diff = [None]

        def _hook(_opt, _args, _kwargs):
            step_calls[0] += 1
            if step_calls[0] == 3:
                # Mid-optimization export & live reader MUST still see ONLY Call 1's approved weights!
                mid_export_diff[0] = float(
                    (_replay24(lrn_c.export_deploy_controller(merge=True, amp=False)) - acts_ref).abs().max().item()
                )
                mid_live_diff[0] = float((_replay24(live_c) - live_acts_ref).abs().max().item())
                raise _Cancelled("simulated caller cancellation after 3rd AdamW step")

        from torch.optim.optimizer import register_optimizer_step_post_hook

        handle = register_optimizer_step_post_hook(_hook)
        try:
            try:
                torch.manual_seed(855)
                lrn_c.adapt_from_episodes([b68], ttt_steps=2, policy_steps=1, require_provenance_for_multi_episode=True)
                raise AssertionError("Expected _Cancelled BaseException")
            except _Cancelled:
                pass
        finally:
            handle.remove()

        assert step_calls[0] == 3
        assert mid_export_diff[0] == 0.0 and mid_live_diff[0] == 0.0
        assert lrn_c.net.training is False
        assert len(lrn_c.history) == 1
        assert _sd_digest(extract_field_lora_state(lrn_c.net)) == lora_ref
        assert _sd_digest(lrn_c.ttt_head.state_dict()) == ttt_ref
        assert sum(1 for p in field_lora_parameters(lrn_c.net) if p.requires_grad) == req_lora_ref
        assert sum(1 for p in lrn_c.ttt_head.parameters() if p.requires_grad) == req_ttt_ref
        assert float((_replay24(lrn_c.export_deploy_controller(merge=True, amp=False)) - acts_ref).abs().max().item()) == 0.0
        assert float((_replay24(live_c) - live_acts_ref).abs().max().item()) == 0.0

        # Subsequent normal adaptation on `lrn_c` matches a fresh never-cancelled learner bit-for-bit!
        lrn_clean = _fresh_promoted_learner()
        torch.manual_seed(855)
        rep_after_cancel = lrn_c.adapt_from_episodes([b68], ttt_steps=2, policy_steps=1)
        torch.manual_seed(855)
        rep_clean = lrn_clean.adapt_from_episodes([b68], ttt_steps=2, policy_steps=1)
        assert rep_after_cancel.promoted == rep_clean.promoted is False
        assert rep_after_cancel.reason == rep_clean.reason
        assert _sd_digest(lrn_c.last_candidate_lora) == _sd_digest(lrn_clean.last_candidate_lora)
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_ancestor_training_provenance_blocks_retrospective_holdout_and_rolls_back():
    """Issue #193: holdout timestamps already trained on by the current approved ancestor adapter must be
    excluded from holdout verification (preventing retrospective backfill from passing as independent
    evidence), while monotonic forward streams proceed and rollback/serialization preserve provenance."""
    import hashlib

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        b = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu").select_units([11])
        rec = FieldTelemetryRecorder(units="normalized")
        st = hflash.reset(b)
        for k in range(140):
            obs = hflash.observe(b, st, k, units="normalized")
            a = torch.full((1, 1), 0.12 if (k % 26 < 13) else -0.12, dtype=torch.float32)
            rec.record(obs, a)
            st, _ = hflash.step(b, st, a.to(dtype=b.dtype), k, calm=True)
        z_full = rec.build_episode()
        z107 = z_full.slice_time(0, 107)
        z68 = z_full.slice_time(0, 68)

        def _sd_digest(sd: dict[str, torch.Tensor]) -> str:
            h = hashlib.sha256()
            for k in sorted(sd.keys()):
                h.update(k.encode("utf-8"))
                h.update(sd[k].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            return h.hexdigest()

        def _make_learner():
            torch.manual_seed(929)
            net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=160, lags=(1, 2, 4, 8, 12), max_lag=12).to(dev)
            return OnlineFieldLearner(net, rank=4, device=dev, amp=False)

        # 1. Exact #193 repro: Call 1 trains on [0, 80) and validates on [80, 107) -> promotes!
        lrn = _make_learner()
        torch.manual_seed(855)
        r1 = lrn.adapt_from_episodes([z107], ttt_steps=2, policy_steps=1, require_provenance_for_multi_episode=True)
        assert r1.promoted is True and r1.val_reused_samples == 0 and r1.val_ancestor_trained_samples == 0
        lora_after_r1 = _sd_digest(extract_field_lora_state(lrn.net))
        ttt_after_r1 = _sd_digest(lrn.ttt_head.state_dict())

        # 2. Call 2 submits earlier window [0, 68) whose ENTIRE holdout [51, 68) was already in Call 1's training [0, 80)!
        torch.manual_seed(855)
        r2 = lrn.adapt_from_episodes([z68], ttt_steps=2, policy_steps=1, require_provenance_for_multi_episode=True)
        assert r2.promoted is False and r2.holdout_verified is False
        assert r2.val_response_pairs == 0 and r2.val_unique_samples == 0
        assert r2.val_ancestor_trained_samples == 16 and r2.val_reused_samples == 0
        assert r2.reason == "unverifiable:holdout_seen_in_prior_training"
        assert _sd_digest(extract_field_lora_state(lrn.net)) == lora_after_r1
        assert _sd_digest(lrn.ttt_head.state_dict()) == ttt_after_r1

        # 3. Serialization roundtrip preserves ancestor-training provenance on a reloaded learner!
        prov_blob = lrn.extract_provenance_state()
        lrn_reloaded = _make_learner()
        load_field_lora_state(lrn_reloaded.net, extract_field_lora_state(lrn.net))
        lrn_reloaded.load_provenance_state(prov_blob)
        torch.manual_seed(855)
        r2_rel = lrn_reloaded.adapt_from_episodes([z68], ttt_steps=2, policy_steps=1)
        assert r2_rel.promoted is False and r2_rel.reason == "unverifiable:holdout_seen_in_prior_training"
        assert r2_rel.val_ancestor_trained_samples == 16

        # 4. Monotonic forward stream [0, 140) has genuinely unseen holdout [105, 140) -> verifies & promotes cleanly!
        torch.manual_seed(855)
        r3 = lrn.adapt_from_episodes([z_full], ttt_steps=2, policy_steps=1)
        assert r3.holdout_verified is True and r3.promoted is True
        assert r3.val_ancestor_trained_samples == 0 and r3.val_unique_samples > 0

        # 5. Atomic rollback via verify_or_rollback also rolls back `_safe_trained_keys`!
        lrn_rb = _make_learner()
        torch.manual_seed(855)
        assert lrn_rb.adapt_from_episodes([z107], ttt_steps=2, policy_steps=1).promoted is True
        assert lrn_rb.verify_or_rollback(1.0, 2.0, max_ratio=1.05) is False
        # Now the approved adapter is back at pre-Call-1 base weights, so z68's [51, 68) was NOT trained into it
        torch.manual_seed(855)
        r_post_rb = lrn_rb.adapt_from_episodes([z68], ttt_steps=2, policy_steps=1)
        assert r_post_rb.val_ancestor_trained_samples == 0 and r_post_rb.holdout_verified is True
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_atomic_snapshot_publish_no_hybrid_on_cancel_and_stale_rollback_rejection():
    """Issue #195: Stage-C publication and rollback must happen via ONE atomic snapshot reference swap
    (never mutating any published network layer-by-layer), so mid-commit exports and multi-point
    KeyboardInterrupt cancellations NEVER observe a hybrid model, commit_id lookup unambiguously reports
    whether publication happened, and stale rollback receipts are rejected without rolling back."""
    import inspect
    import sys

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        b = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu").select_units([11])
        rec = FieldTelemetryRecorder(units="normalized")
        st = hflash.reset(b)
        obs_24: list[dict[str, torch.Tensor]] = []
        for k in range(107):
            obs = hflash.observe(b, st, k, units="normalized")
            if k < 24:
                obs_24.append({kk: vv.detach().clone() if torch.is_tensor(vv) else vv for kk, vv in obs.items()})
            a = torch.full((1, 1), 0.12 if (k % 26 < 13) else -0.12, dtype=torch.float32)
            rec.record(obs, a)
            st, _ = hflash.step(b, st, a.to(dtype=b.dtype), k, calm=True)
        ep68 = rec.build_episode().slice_time(39, 107)

        def _replay24(ctl_in) -> torch.Tensor:
            ctl_in.reset(PublicSpec(ncv=1, nmv=1, dt=1.0, units="normalized"))
            return torch.stack([ctl_in.act(o).detach().cpu() for o in obs_24], dim=0)

        def _make_learner():
            torch.manual_seed(929)
            net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12).to(dev)
            return OnlineFieldLearner(net, rank=4, device=dev, amp=False)

        # Reference Version 0 and normal-commit Version 1 replays
        lrn_ref = _make_learner()
        v0_net_ref = lrn_ref.net
        v0_merged_acts = _replay24(lrn_ref.export_deploy_controller(merge=True, amp=False))
        v0_unmerged_acts = _replay24(lrn_ref.export_deploy_controller(merge=False, amp=False))
        assert lrn_ref.current_version == 0 and lrn_ref.current_publish_id.startswith("init:v0:")
        assert lrn_ref.current_commit_id == lrn_ref.current_publish_id
        v0_pub_ref = lrn_ref.current_publish_id

        # Verify normal commit NEVER calls load_field_lora_state on learner.net (zero in-place writes!)
        load_code = inspect.unwrap(load_field_lora_state).__code__
        pub_code = inspect.unwrap(OnlineFieldLearner._publish_snapshot).__code__
        live_writes = [0]

        def _audit_no_live_write(frame, event, arg):
            if event == "call" and frame.f_code is load_code:
                if frame.f_locals.get("net") is lrn_ref.net:
                    live_writes[0] += 1
            return _audit_no_live_write

        cid_ok = "commit-normal-v1"
        sys.settrace(_audit_no_live_write)
        try:
            torch.manual_seed(855)
            rep_ok = lrn_ref.adapt_from_episodes([ep68], ttt_steps=2, policy_steps=1, commit_id=cid_ok)
        finally:
            sys.settrace(None)

        assert live_writes[0] == 0
        assert rep_ok.promoted is True and rep_ok.adapter_version == 1 and rep_ok.request_key == cid_ok
        assert rep_ok.publish_id.startswith("pub:v1:") and rep_ok.publish_id == rep_ok.commit_id
        assert rep_ok.publish_id != cid_ok
        assert lrn_ref.current_version == 1 and lrn_ref.current_publish_id == rep_ok.publish_id
        assert lrn_ref.current_commit_id == rep_ok.publish_id
        assert lrn_ref.lookup_commit(cid_ok) == rep_ok
        assert lrn_ref.lookup_commit(rep_ok.publish_id) == rep_ok
        assert lrn_ref.lookup_request(cid_ok) == rep_ok
        assert len(lrn_ref.history) == 1
        n_trained_v1 = len(lrn_ref._safe_trained_keys)
        assert n_trained_v1 >= 51
        assert lrn_ref.net is not v0_net_ref
        v1_merged_acts = _replay24(lrn_ref.export_deploy_controller(merge=True, amp=False))
        v1_unmerged_acts = _replay24(lrn_ref.export_deploy_controller(merge=False, amp=False))
        assert float((v1_merged_acts - v0_merged_acts).abs().max().item()) > 1e-3
        # Original v0_net_ref remains immutable v0!
        assert float((_replay24(AIOM2Controller(v0_net_ref, device=dev, amp=False)) - v0_unmerged_acts).abs().max().item()) == 0.0

        # Identify exact line numbers inside load_field_lora_state & _publish_snapshot for 5 cancel points
        load_src, load_l0 = inspect.getsourcelines(inspect.unwrap(load_field_lora_state))
        load_copy_line = next(load_l0 + i for i, ln in enumerate(load_src) if "mod.lora_b.copy_" in ln)
        pub_src, pub_l0 = inspect.getsourcelines(inspect.unwrap(OnlineFieldLearner._publish_snapshot))
        pub_swap_line = next(pub_l0 + i for i, ln in enumerate(pub_src) if "self._current = new_snap" in ln)

        # Five multi-point KeyboardInterrupt cancellations:
        #   layer_1, layer_36, layer_72 (candidate copy), before_swap, after_swap
        cancel_cases = [
            ("layer_1", "load", 1, 0),
            ("layer_36", "load", 36, 0),
            ("layer_72", "load", 72, 0),
            ("before_swap", "before_swap", 1, 0),
            ("after_swap", "after_swap", 1, 1),
        ]
        post_swap_cancelled_lrn = None
        post_swap_cid = ""

        for tag, mode, target_hit, expected_ver in cancel_cases:
            lrn_c = _make_learner()
            cid_c = f"commit-{tag}"
            pre_v0_live = lrn_c.export_deploy_controller(merge=False, amp=False)
            hits = [0]
            mid_obs: list[tuple[torch.Tensor, torch.Tensor]] = []
            triggered = [False]

            def _tracer(frame, event, arg):
                if triggered[0]:
                    return None
                if mode == "load" and frame.f_code is load_code and event == "line" and frame.f_lineno == load_copy_line:
                    hits[0] += 1
                    if hits[0] == target_hit:
                        triggered[0] = True
                        sys.settrace(None)
                        mid_obs.append(
                            (
                                _replay24(lrn_c.export_deploy_controller(merge=True, amp=False)),
                                _replay24(lrn_c.export_deploy_controller(merge=False, amp=False)),
                            )
                        )
                        raise KeyboardInterrupt(f"cancel at {tag}")
                elif mode == "before_swap" and frame.f_code is pub_code and event == "line" and frame.f_lineno == pub_swap_line:
                    triggered[0] = True
                    sys.settrace(None)
                    mid_obs.append(
                        (
                            _replay24(lrn_c.export_deploy_controller(merge=True, amp=False)),
                            _replay24(lrn_c.export_deploy_controller(merge=False, amp=False)),
                        )
                    )
                    raise KeyboardInterrupt(f"cancel at {tag}")
                elif mode == "after_swap" and frame.f_code is pub_code and event == "return":
                    triggered[0] = True
                    sys.settrace(None)
                    mid_obs.append(
                        (
                            _replay24(lrn_c.export_deploy_controller(merge=True, amp=False)),
                            _replay24(lrn_c.export_deploy_controller(merge=False, amp=False)),
                        )
                    )
                    raise KeyboardInterrupt(f"cancel at {tag}")
                return _tracer

            sys.settrace(_tracer)
            try:
                try:
                    torch.manual_seed(855)
                    lrn_c.adapt_from_episodes([ep68], ttt_steps=2, policy_steps=1, commit_id=cid_c)
                    raise AssertionError(f"Expected KeyboardInterrupt for {tag}")
                except KeyboardInterrupt:
                    pass
            finally:
                sys.settrace(None)

            assert triggered[0] is True and len(mid_obs) == 1, f"Tracer did not fire for {tag}"
            exp_m = v0_merged_acts if expected_ver == 0 else v1_merged_acts
            exp_u = v0_unmerged_acts if expected_ver == 0 else v1_unmerged_acts
            # Mid-trace export AND post-cancel export MUST match exact v0 or exact v1 (ZERO hybrid states!)
            assert float((mid_obs[0][0] - exp_m).abs().max().item()) == 0.0, f"{tag}: mid merged hybrid!"
            assert float((mid_obs[0][1] - exp_u).abs().max().item()) == 0.0, f"{tag}: mid unmerged hybrid!"
            assert float((_replay24(lrn_c.export_deploy_controller(merge=True, amp=False)) - exp_m).abs().max().item()) == 0.0
            assert float((_replay24(lrn_c.export_deploy_controller(merge=False, amp=False)) - exp_u).abs().max().item()) == 0.0
            # Already-borrowed v0 controller ALWAYS stays v0
            assert float((_replay24(pre_v0_live) - v0_unmerged_acts).abs().max().item()) == 0.0
            assert lrn_c.current_version == expected_ver
            if expected_ver == 0:
                assert len(lrn_c.history) == 0
                assert len(lrn_c._safe_trained_keys) == 0
                assert lrn_c.lookup_commit(cid_c) is None
            else:
                assert len(lrn_c.history) == 1
                assert len(lrn_c._safe_trained_keys) == n_trained_v1
                looked = lrn_c.lookup_commit(cid_c)
                assert looked is not None and looked.promoted is True and looked.adapter_version == 1
                assert looked.request_key == cid_c and looked.publish_id == lrn_c.current_publish_id
                post_swap_cancelled_lrn = lrn_c
                post_swap_cid = looked.publish_id

        # Verify versioned rollback & stale receipt rejection on BOTH normal v1 and post-swap-cancelled v1
        assert post_swap_cancelled_lrn is not None
        for lrn_v1, pub_v1 in ((lrn_ref, rep_ok.publish_id), (post_swap_cancelled_lrn, post_swap_cid)):
            borrowed_v1_m = lrn_v1.export_deploy_controller(merge=True, amp=False)
            borrowed_v1_u = lrn_v1.export_deploy_controller(merge=False, amp=False)

            # Stale version 0 receipt MUST be rejected without rolling back version 1!
            assert lrn_v1.verify_or_rollback(1.0, 2.0, expected_version=0) is False
            assert (lrn_v1.last_verify_reason or "").startswith("stale_version:")
            assert lrn_v1.current_version == 1
            assert float((_replay24(lrn_v1.export_deploy_controller(merge=True, amp=False)) - v1_merged_acts).abs().max().item()) == 0.0

            # Stale publish_id / commit_id receipt MUST also be rejected without rolling back version 1!
            assert lrn_v1.verify_or_rollback(1.0, 2.0, expected_commit_id=v0_pub_ref) is False
            assert (lrn_v1.last_verify_reason or "").startswith("stale_commit_id:")
            assert lrn_v1.current_version == 1

            # Matching version 1 + server publish_id receipt atomically rolls back to v0 weights with monotonic version=2!
            assert lrn_v1.verify_or_rollback(1.0, 2.0, expected_version=1, expected_publish_id=pub_v1) is False
            assert (lrn_v1.last_verify_reason or "").startswith("regressed:")
            assert lrn_v1.current_version == 2
            assert lrn_v1.current_publish_id.startswith("rollback:1->0:")
            assert len(lrn_v1._safe_trained_keys) == 0
            assert float((_replay24(lrn_v1.export_deploy_controller(merge=True, amp=False)) - v0_merged_acts).abs().max().item()) == 0.0
            assert float((_replay24(lrn_v1.export_deploy_controller(merge=False, amp=False)) - v0_unmerged_acts).abs().max().item()) == 0.0
            # Already-borrowed v1 controllers (BOTH merge=True and merge=False) keep outputting exact v1!
            assert float((_replay24(borrowed_v1_m) - v1_merged_acts).abs().max().item()) == 0.0
            assert float((_replay24(borrowed_v1_u) - v1_unmerged_acts).abs().max().item()) == 0.0

            # Delayed duplicate rollback for superseded version 1 is rejected cleanly
            assert lrn_v1.verify_or_rollback(1.0, 2.0, expected_version=1) is False
            assert (lrn_v1.last_verify_reason or "").startswith("stale_version:")
            assert lrn_v1.current_version == 2

        # Verify concurrent-publish guard refuses stale base_snap without overwriting newer version
        lrn_race = _make_learner()
        snap_v0 = lrn_race._current
        torch.manual_seed(855)
        assert lrn_race.adapt_from_episodes([ep68], ttt_steps=2, policy_steps=1).promoted is True
        assert lrn_race.current_version == 1
        try:
            lrn_race._publish_snapshot(snap_v0, snap_v0)
            raise AssertionError("Expected RuntimeError on stale base_snap publish")
        except RuntimeError as exc:
            assert "Concurrent snapshot change" in str(exc)
        assert lrn_race.current_version == 1
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_idempotent_retry_conflict_concurrent_submit_and_atomic_export_bundle():
    """Issue #197: separate caller retry keys from server non-reusable publish tokens, commit the
    idempotency ledger atomically with the snapshot, serialize concurrent writers with conflict
    detection, and return controller + exact snapshot tags in one atomic borrow (`export_deploy_bundle`)."""
    import inspect
    import sys
    import threading
    import aio.field_adapt as fa_mod

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        b = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu").select_units([11])
        rec = FieldTelemetryRecorder(units="normalized")
        st = hflash.reset(b)
        obs_24: list[dict[str, torch.Tensor]] = []
        for k in range(140):
            obs = hflash.observe(b, st, k, units="normalized")
            if k < 24:
                obs_24.append({kk: vv.detach().clone() if torch.is_tensor(vv) else vv for kk, vv in obs.items()})
            a = torch.full((1, 1), 0.12 if (k % 26 < 13) else -0.12, dtype=torch.float32)
            rec.record(obs, a)
            st, _ = hflash.step(b, st, a.to(dtype=b.dtype), k, calm=True)
        z_full = rec.build_episode()
        z107 = z_full.slice_time(0, 107)
        z68 = z_full.slice_time(0, 68)

        def _replay24(ctl_in) -> torch.Tensor:
            ctl_in.reset(PublicSpec(ncv=1, nmv=1, dt=1.0, units="normalized"))
            return torch.stack([ctl_in.act(o).detach().cpu() for o in obs_24], dim=0)

        def _make_learner():
            torch.manual_seed(929)
            net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=160, lags=(1, 2, 4, 8, 12), max_lag=12).to(dev)
            return OnlineFieldLearner(net, rank=4, device=dev, amp=False)

        # Case 1: Exact #197 repro — same commit_id retry is idempotent, conflicts rejected before training,
        # and user key is never accepted as a server publish_id precondition!
        lrn = _make_learner()
        v0_acts = _replay24(lrn.export_deploy_controller(merge=True, amp=False))
        torch.manual_seed(855)
        rep1 = lrn.adapt_from_episodes([z107], ttt_steps=2, policy_steps=1, commit_id="campaign-01")
        assert rep1.promoted is True and rep1.adapter_version == 1 and rep1.val_reused_samples == 0
        assert rep1.request_key == "campaign-01"
        assert rep1.publish_id.startswith("pub:v1:") and rep1.publish_id == rep1.commit_id != "campaign-01"
        v1_acts = _replay24(lrn.export_deploy_controller(merge=True, amp=False))
        assert float((v1_acts - v0_acts).abs().max().item()) > 1e-3

        # Retrying identical request with same key returns stored decision (NO second promotion, NO val reuse!)
        torch.manual_seed(855)
        rep1_retry = lrn.adapt_from_episodes([z107], ttt_steps=2, policy_steps=1, commit_id="campaign-01")
        assert rep1_retry == rep1
        assert lrn.current_version == 1 and len(lrn.history) == 1
        assert lrn.lookup_request("campaign-01") == rep1
        assert lrn.lookup_commit(rep1.publish_id) == rep1

        # Same key with different data OR different config MUST raise IdempotencyConflictError before training!
        for bad_kwargs in (
            dict(episodes=[z_full], ttt_steps=2, policy_steps=1, commit_id="campaign-01"),
            dict(episodes=[z107], ttt_steps=3, policy_steps=1, commit_id="campaign-01"),
        ):
            try:
                lrn.adapt_from_episodes(**bad_kwargs)
                raise AssertionError(f"Expected IdempotencyConflictError for {bad_kwargs}")
            except IdempotencyConflictError:
                pass
        assert lrn.current_version == 1 and len(lrn.history) == 1

        # User retry key alone MUST NOT satisfy server publish_id / commit_id rollback precondition!
        assert lrn.verify_or_rollback(1.0, 2.0, expected_commit_id="campaign-01") is False
        assert (lrn.last_verify_reason or "").startswith("stale_commit_id:")
        assert lrn.current_version == 1

        # Case 2: Post-swap KeyboardInterrupt followed by identical retry & conflicting retries
        pub_code = inspect.unwrap(OnlineFieldLearner._publish_snapshot).__code__
        lrn_post = _make_learner()
        fired = [False]

        def _after_swap_cancel(frame, event, arg):
            if not fired[0] and frame.f_code is pub_code and event == "return":
                fired[0] = True
                sys.settrace(None)
                raise KeyboardInterrupt("post-swap cancel")
            return _after_swap_cancel

        sys.settrace(_after_swap_cancel)
        try:
            try:
                torch.manual_seed(855)
                lrn_post.adapt_from_episodes([z107], ttt_steps=2, policy_steps=1, idempotency_key="post-k1")
                raise AssertionError("Expected KeyboardInterrupt")
            except KeyboardInterrupt:
                pass
        finally:
            sys.settrace(None)

        assert fired[0] is True and lrn_post.current_version == 1 and len(lrn_post.history) == 1
        r_retry = lrn_post.adapt_from_episodes([z107], ttt_steps=2, policy_steps=1, idempotency_key="post-k1")
        assert r_retry.promoted is True and r_retry.adapter_version == 1 and r_retry.request_key == "post-k1"
        assert lrn_post.current_version == 1 and len(lrn_post.history) == 1
        for conflict_call in (
            lambda: lrn_post.adapt_from_episodes([z_full], ttt_steps=2, policy_steps=1, idempotency_key="post-k1"),
            lambda: lrn_post.adapt_from_episodes([z107], ttt_steps=3, policy_steps=1, idempotency_key="post-k1"),
        ):
            try:
                conflict_call()
                raise AssertionError("Expected IdempotencyConflictError after post-swap cancel")
            except IdempotencyConflictError:
                pass

        # Case 3: Two concurrent threads submitting same new key "campaign-02" on z_full -> 1 promotion + 1 replay;
        # stale v1 publish_id (even without expected_version!) rejected; valid v2 rollback succeeds;
        # retrying "campaign-02" after rollback does NOT reactivate v2; rejected candidate key replays once!
        barrier = threading.Barrier(2)
        results: list[Optional[FieldAdaptReport]] = [None, None]
        errors: list[BaseException] = []

        def _submit(slot: int) -> None:
            try:
                barrier.wait(timeout=5.0)
                torch.manual_seed(855)
                results[slot] = lrn.adapt_from_episodes([z_full], ttt_steps=2, policy_steps=1, idempotency_key="campaign-02")
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        t0 = threading.Thread(target=_submit, args=(0,))
        t1 = threading.Thread(target=_submit, args=(1,))
        t0.start()
        t1.start()
        t0.join(timeout=30.0)
        t1.join(timeout=30.0)
        assert not errors, f"Concurrent submit error: {errors}"
        assert results[0] is not None and results[0] == results[1]
        rep2 = results[0]
        assert rep2.promoted is True and rep2.adapter_version == 2 and rep2.request_key == "campaign-02"
        assert rep2.publish_id != rep1.publish_id
        assert lrn.current_version == 2 and len(lrn.history) == 2
        v2_acts = _replay24(lrn.export_deploy_controller(merge=True, amp=False))
        assert float((v2_acts - v1_acts).abs().max().item()) > 1e-4

        # Delayed v1 receipt (EVEN WITH expected_commit_id ONLY!) MUST be rejected and preserve v2!
        assert lrn.verify_or_rollback(1.0, 2.0, expected_commit_id=rep1.commit_id) is False
        assert (lrn.last_verify_reason or "").startswith("stale_commit_id:")
        assert lrn.current_version == 2
        assert lrn.verify_or_rollback(1.0, 2.0, expected_publish_id=rep1.publish_id) is False
        assert (lrn.last_verify_reason or "").startswith("stale_publish_id:")
        assert lrn.current_version == 2

        # Valid v2 rollback switches to v1 weights with monotonic version=3 & rollback:* publish_id
        assert lrn.verify_or_rollback(1.0, 2.0, expected_version=2, expected_publish_id=rep2.publish_id) is False
        assert (lrn.last_verify_reason or "").startswith("regressed:")
        assert lrn.current_version == 3 and lrn.current_publish_id.startswith("rollback:2->1:")
        assert float((_replay24(lrn.export_deploy_controller(merge=True, amp=False)) - v1_acts).abs().max().item()) == 0.0

        # Retrying "campaign-02" after rollback MUST NOT re-activate v2 (returns original rep2, active stays v3/v1!)
        rep2_after_rb = lrn.adapt_from_episodes([z_full], ttt_steps=2, policy_steps=1, idempotency_key="campaign-02")
        assert rep2_after_rb == rep2
        assert lrn.current_version == 3 and len(lrn.history) == 2
        assert float((_replay24(lrn.export_deploy_controller(merge=True, amp=False)) - v1_acts).abs().max().item()) == 0.0

        # Rejected candidate (z68, holdout seen in v1 training) with key "rej-k3" records ONCE and replays idempotently
        torch.manual_seed(855)
        rep_rej1 = lrn.adapt_from_episodes([z68], ttt_steps=2, policy_steps=1, idempotency_key="rej-k3")
        assert rep_rej1.promoted is False and rep_rej1.reason == "unverifiable:holdout_seen_in_prior_training"
        assert rep_rej1.publish_id.startswith("rej:v3:") and len(lrn.history) == 3 and lrn.current_version == 3
        rep_rej2 = lrn.adapt_from_episodes([z68], ttt_steps=2, policy_steps=1, idempotency_key="rej-k3")
        assert rep_rej2 == rep_rej1 and len(lrn.history) == 3 and lrn.current_version == 3
        assert lrn.verify_or_rollback(1.0, 2.0, expected_publish_id=rep_rej1.publish_id) is False
        assert (lrn.last_verify_reason or "").startswith("stale_publish_id:")

        # Case 4: Exact #197 Comment #1 concurrent export interleaving via `export_deploy_bundle`!
        lrn_exp = _make_learner()
        v0_pub_exp = lrn_exp.current_publish_id
        in_merge = threading.Event()
        resume_merge = threading.Event()
        orig_merge = fa_mod.merge_field_lora
        exp_holder: list[Optional[ExportedDeployController]] = [None]
        exp_errs: list[BaseException] = []

        def _paused_merge(net_in, inplace=False):
            in_merge.set()
            assert resume_merge.wait(timeout=15.0), "Timed out waiting for concurrent promotion"
            return orig_merge(net_in, inplace=inplace)

        def _reader() -> None:
            try:
                exp_holder[0] = lrn_exp.export_deploy_bundle(merge=True, amp=False)
            except BaseException as exc:  # pragma: no cover
                exp_errs.append(exc)

        fa_mod.merge_field_lora = _paused_merge
        try:
            rt = threading.Thread(target=_reader)
            rt.start()
            assert in_merge.wait(timeout=10.0), "Reader did not enter merge_field_lora"
            # While reader is paused inside merge_field_lora (lock-free!), writer promotes v0 -> v1!
            torch.manual_seed(855)
            rep_v1_exp = lrn_exp.adapt_from_episodes([z107], ttt_steps=2, policy_steps=1, idempotency_key="exp-v1")
            assert rep_v1_exp.promoted is True and lrn_exp.current_version == 1
            v1_exp_acts = _replay24(lrn_exp.export_deploy_controller(merge=False, amp=False))
            resume_merge.set()
            rt.join(timeout=15.0)
        finally:
            fa_mod.merge_field_lora = orig_merge

        assert not exp_errs and exp_holder[0] is not None
        bundle = exp_holder[0]
        # Bundle carries v0 controller AND v0 snapshot tags (NOT v1's!)
        assert bundle.adapter_version == 0 and bundle.publish_id == v0_pub_exp and bundle.commit_id == v0_pub_exp
        assert float((_replay24(bundle.controller) - v0_acts).abs().max().item()) == 0.0
        # Late verification using bundle's exact bound tags MUST be rejected as stale, leaving v1 untouched!
        assert (
            lrn_exp.verify_or_rollback(
                1.0,
                2.0,
                expected_version=bundle.adapter_version,
                expected_publish_id=bundle.publish_id,
            )
            is False
        )
        assert (lrn_exp.last_verify_reason or "").startswith("stale_version:")
        assert lrn_exp.current_version == 1
        assert float((_replay24(lrn_exp.export_deploy_controller(merge=False, amp=False)) - v1_exp_acts).abs().max().item()) == 0.0
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_ownership_isolation_frozen_input_report_and_unmerged_export():
    """Issue #199: (1) freeze/clone input episodes at call entry so caller-side buffer mutation after
    digest computation cannot make digest & Stage-C audit see different data; (2) deep-copy returned
    FieldAdaptReport objects (and nested val_unit_coverage) on every boundary; (3) deep-copy unmerged
    (`merge=False`) exported networks so caller `.half().float()` / `.train()` never mutates published weights."""
    import hashlib
    import threading

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        b = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu").select_units([11])
        rec = FieldTelemetryRecorder(units="normalized")
        st = hflash.reset(b)
        obs_24: list[dict[str, torch.Tensor]] = []
        for k in range(107):
            obs = hflash.observe(b, st, k, units="normalized")
            if k < 24:
                obs_24.append({kk: vv.detach().clone() if torch.is_tensor(vv) else vv for kk, vv in obs.items()})
            a = torch.full((1, 1), 0.12 if (k % 26 < 13) else -0.12, dtype=torch.float32)
            rec.record(obs, a)
            st, _ = hflash.step(b, st, a.to(dtype=b.dtype), k, calm=True)
        ep_b = rec.build_episode()
        ep_a = ep_b.clone()
        assert ep_a.cv_age_steps is not None
        ep_a.cv_age_steps.copy_(torch.arange(107, dtype=ep_a.cv_age_steps.dtype).view(1, 107, 1))

        def _replay24(ctl_in) -> torch.Tensor:
            ctl_in.reset(PublicSpec(ncv=1, nmv=1, dt=1.0, units="normalized"))
            return torch.stack([ctl_in.act(o).detach().cpu() for o in obs_24], dim=0)

        def _sd_digest(sd: dict[str, torch.Tensor]) -> str:
            h = hashlib.sha256()
            for k in sorted(sd.keys()):
                h.update(k.encode("utf-8"))
                h.update(sd[k].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            return h.hexdigest()

        def _make_learner():
            torch.manual_seed(929)
            net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=160, lags=(1, 2, 4, 8, 12), max_lag=12).to(dev)
            return OnlineFieldLearner(net, rank=4, device=dev, amp=False)

        # Baseline sanity: untouched A rejects (0 samples), untouched B promotes (26 samples)
        lrn_chk_a = _make_learner()
        torch.manual_seed(855)
        rep_a0 = lrn_chk_a.adapt_from_episodes([ep_a], ttt_steps=2, policy_steps=1)
        assert rep_a0.promoted is False and rep_a0.reason == "unverifiable:no_fresh_holdout_response"
        assert rep_a0.val_unique_samples == 0

        lrn_chk_b = _make_learner()
        torch.manual_seed(855)
        rep_b0 = lrn_chk_b.adapt_from_episodes([ep_b], ttt_steps=2, policy_steps=1)
        assert rep_b0.promoted is True and rep_b0.reason == "passed_shadow_gate"
        assert rep_b0.val_unique_samples == 26

        # 1. Exact #199 interleaving: caller mutates `ep_a_mut.cv_age_steps` into B right after digest returns!
        lrn = _make_learner()
        v0_acts = _replay24(lrn.export_deploy_controller(merge=True, amp=False))
        ep_a_mut = ep_a.clone()
        orig_digest = lrn._compute_adapt_request_digest
        digest_done = threading.Event()
        mutated_done = threading.Event()

        def _wrapped_digest(*args, **kwargs):
            d_out = orig_digest(*args, **kwargs)
            digest_done.set()
            assert mutated_done.wait(timeout=10.0)
            return d_out

        def _caller_mutator():
            assert digest_done.wait(timeout=10.0)
            assert ep_a_mut.cv_age_steps is not None and ep_b.cv_age_steps is not None
            ep_a_mut.cv_age_steps.copy_(ep_b.cv_age_steps)
            mutated_done.set()

        lrn._compute_adapt_request_digest = _wrapped_digest  # type: ignore[method-assign]
        mt = threading.Thread(target=_caller_mutator)
        mt.start()
        try:
            torch.manual_seed(855)
            rep_m = lrn.adapt_from_episodes([ep_a_mut], ttt_steps=2, policy_steps=1, idempotency_key="morning")
        finally:
            lrn._compute_adapt_request_digest = orig_digest  # type: ignore[method-assign]
            mt.join(timeout=10.0)

        # Frozen private copy kept digest & Stage-C audit consistent on A -> rejected with 0 samples, 0 action diff!
        assert rep_m.promoted is False and rep_m.reason == "unverifiable:no_fresh_holdout_response"
        assert rep_m.val_unique_samples == 0 and lrn.current_version == 0 and len(lrn.history) == 1
        assert float((_replay24(lrn.export_deploy_controller(merge=True, amp=False)) - v0_acts).abs().max().item()) == 0.0

        # Retrying untouched A with key "morning" replays exact A rejection; submitting B with "morning" conflicts!
        rep_m_retry = lrn.adapt_from_episodes([ep_a], ttt_steps=2, policy_steps=1, idempotency_key="morning")
        assert rep_m_retry == rep_m and rep_m_retry.promoted is False and rep_m_retry.val_unique_samples == 0
        try:
            lrn.adapt_from_episodes([ep_b], ttt_steps=2, policy_steps=1, idempotency_key="morning")
            raise AssertionError("Expected IdempotencyConflictError when reusing 'morning' with B")
        except IdempotencyConflictError:
            pass

        # 2. Report & nested val_unit_coverage boundary isolation (mutating caller outputs cannot corrupt learner state)
        orig_cov_len = len(rep_m.val_unit_coverage)
        rep_m.reason = "caller-tampered-reason"
        rep_m.val_unit_coverage[0]["note"] = "caller-tampered"
        rep_m.val_unit_coverage.append({"bogus": True})

        h0 = lrn.history[0]
        h0.reason = "history-tampered"
        h0.val_unit_coverage[0]["note"] = "history-tampered"
        lk_req = lrn.lookup_request("morning")
        assert lk_req is not None
        lk_req.reason = "lookup-tampered"
        lk_req.val_unit_coverage[0]["note"] = "lookup-tampered"

        for fresh_rep in (
            lrn.history[0],
            lrn.lookup_request("morning"),
            lrn.lookup_commit(rep_m_retry.publish_id),
            lrn.adapt_from_episodes([ep_a], ttt_steps=2, policy_steps=1, idempotency_key="morning"),
        ):
            assert fresh_rep is not None
            assert fresh_rep.reason == "unverifiable:no_fresh_holdout_response"
            assert len(fresh_rep.val_unit_coverage) == orig_cov_len
            assert "note" not in fresh_rep.val_unit_coverage[0]

        # 3. Unmerged (`merge=False`) export isolation: caller `.half().float()` & `.train()` MUST NOT mutate learner.net!
        lrn_u = _make_learner()
        torch.manual_seed(855)
        rep_u = lrn_u.adapt_from_episodes([ep_b], ttt_steps=2, policy_steps=1, idempotency_key="promo-b")
        assert rep_u.promoted is True and lrn_u.current_version == 1
        v1_merged_ref = _replay24(lrn_u.export_deploy_controller(merge=True, amp=False))
        v1_unmerged_ref = _replay24(lrn_u.export_deploy_controller(merge=False, amp=False))
        v1_lora_dig = _sd_digest(extract_field_lora_state(lrn_u.net))

        bundle_u = lrn_u.export_deploy_bundle(merge=False, amp=False)
        assert bundle_u.controller.net is not lrn_u.net
        bundle_u.controller.net.half().float()
        bundle_u.controller.net.train()

        assert lrn_u.net.training is False
        assert _sd_digest(extract_field_lora_state(lrn_u.net)) == v1_lora_dig
        assert float((_replay24(lrn_u.export_deploy_controller(merge=True, amp=False)) - v1_merged_ref).abs().max().item()) == 0.0
        assert float((_replay24(lrn_u.export_deploy_controller(merge=False, amp=False)) - v1_unmerged_ref).abs().max().item()) == 0.0
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_atomic_resumable_state_export_restore_and_torn_provenance_rejection(tmp_path):
    """Issue #201: (1) legacy extract_provenance_state/load_provenance_state must reject torn
    cross-generation (v0 provenance + v1 LoRA) pairs; (2) export_resumable_state/load_resumable_state
    must capture one atomic published snapshot (weights, TTT head, rollback parent, provenance,
    idempotency ledger, history, base-model & bundle digests) compatible with torch.load(weights_only=True),
    reject all 6 tampering/mismatch classes without mutating target state, and preserve bit-exact continuation."""
    import hashlib
    import threading
    import aio.field_adapt as fa_mod

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        b = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu").select_units([11])
        rec = FieldTelemetryRecorder(units="normalized")
        st = hflash.reset(b)
        obs_24: list[dict[str, torch.Tensor]] = []
        for k in range(140):
            obs = hflash.observe(b, st, k, units="normalized")
            if k < 24:
                obs_24.append({kk: vv.detach().clone() if torch.is_tensor(vv) else vv for kk, vv in obs.items()})
            a = torch.full((1, 1), 0.12 if (k % 26 < 13) else -0.12, dtype=torch.float32)
            rec.record(obs, a)
            st, _ = hflash.step(b, st, a.to(dtype=b.dtype), k, calm=True)
        z_full = rec.build_episode()
        z107 = z_full.slice_time(0, 107)
        z68 = z_full.slice_time(0, 68)

        def _replay24(ctl_in) -> torch.Tensor:
            ctl_in.reset(PublicSpec(ncv=1, nmv=1, dt=1.0, units="normalized"))
            return torch.stack([ctl_in.act(o).detach().cpu() for o in obs_24], dim=0)

        def _sd_digest(sd: dict[str, torch.Tensor]) -> str:
            h = hashlib.sha256()
            for k in sorted(sd.keys()):
                h.update(k.encode("utf-8"))
                h.update(sd[k].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            return h.hexdigest()

        def _make_net(seed: int = 929) -> AIOM2Net:
            torch.manual_seed(seed)
            return AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=160, lags=(1, 2, 4, 8, 12), max_lag=12).to(dev)

        def _make_learner(seed: int = 929, lr_ttt: float = 1.5e-3) -> OnlineFieldLearner:
            return OnlineFieldLearner(_make_net(seed), rank=4, lr_ttt=lr_ttt, device=dev, amp=False)

        # 1. Exact #201 legacy torn-pair repro: v0 provenance + v1 LoRA weights MUST be rejected!
        lrn = _make_learner()
        v0_acts = _replay24(lrn.export_deploy_controller(merge=True, amp=False))
        earlier = lrn.extract_provenance_state()
        torch.manual_seed(855)
        rep1 = lrn.adapt_from_episodes([z107], ttt_steps=2, policy_steps=1, idempotency_key="shift")
        assert rep1.promoted is True and lrn.current_version == 1
        v1_acts = _replay24(lrn.export_deploy_controller(merge=True, amp=False))
        weights = extract_field_lora_state(lrn.net)
        later = lrn.extract_provenance_state()

        p_w = tmp_path / "w.pt"
        p_later = tmp_path / "later.pt"
        p_earlier = tmp_path / "earlier.pt"
        torch.save(weights, p_w)
        torch.save(later, p_later)
        torch.save(earlier, p_earlier)
        weights_ld = torch.load(p_w, map_location="cpu", weights_only=True)
        later_ld = torch.load(p_later, map_location="cpu", weights_only=True)
        earlier_ld = torch.load(p_earlier, map_location="cpu", weights_only=True)

        # Same-generation pair (v1 weights + v1 provenance) loads and blocks retrospective z68!
        rest_same = _make_learner()
        load_field_lora_state(rest_same.net, weights_ld)
        rest_same.load_provenance_state(later_ld)
        torch.manual_seed(855)
        q_same = rest_same.adapt_from_episodes([z68], ttt_steps=2, policy_steps=1, idempotency_key="retry-late")
        assert q_same.promoted is False and q_same.val_ancestor_trained_samples == 16 and q_same.val_unique_samples == 0

        # Torn cross-generation pair (v1 weights + v0 provenance) MUST raise ValueError!
        rest_torn = _make_learner()
        load_field_lora_state(rest_torn.net, weights_ld)
        try:
            rest_torn.load_provenance_state(earlier_ld)
            raise AssertionError("Expected ValueError on torn v0-provenance + v1-LoRA pair")
        except ValueError as exc:
            assert "mismatch" in str(exc).lower()

        # 2. Concurrent export_resumable_state() interleavings (promotion AND rollback right after snapshot borrow)
        orig_base_dig = fa_mod._base_model_identity_digest

        def _capture_with_concurrent_mutation(target_lrn: OnlineFieldLearner, mutate_fn):
            borrowed = threading.Event()
            resume = threading.Event()
            holder: list[dict] = []
            errs: list[BaseException] = []

            def _paused_base_dig(net_in, layers_in):
                borrowed.set()
                assert resume.wait(timeout=10.0)
                return orig_base_dig(net_in, layers_in)

            def _exporter():
                try:
                    holder.append(target_lrn.export_resumable_state())
                except BaseException as exc:  # pragma: no cover
                    errs.append(exc)

            fa_mod._base_model_identity_digest = _paused_base_dig
            try:
                et = threading.Thread(target=_exporter)
                et.start()
                assert borrowed.wait(timeout=10.0)
                mutate_fn()
                resume.set()
                et.join(timeout=15.0)
            finally:
                fa_mod._base_model_identity_digest = orig_base_dig
            assert not errs and len(holder) == 1
            return holder[0]

        # 2a. Borrow v0, concurrently promote v0 -> v1 -> exported bundle restores pure v0!
        lrn_conc = _make_learner()
        v0_bundle = _capture_with_concurrent_mutation(
            lrn_conc,
            lambda: (
                torch.manual_seed(855),
                lrn_conc.adapt_from_episodes([z107], ttt_steps=2, policy_steps=1, idempotency_key="shift"),
            ),
        )
        assert lrn_conc.current_version == 1
        rest_v0 = OnlineFieldLearner.from_resumable_state(_make_net(), v0_bundle, rank=4, device=dev, amp=False)
        assert rest_v0.current_version == 0 and len(rest_v0._safe_trained_keys) == 0 and len(rest_v0.history) == 0
        assert float((_replay24(rest_v0.export_deploy_controller(merge=True, amp=False)) - v0_acts).abs().max().item()) == 0.0

        # 2b. Borrow v1, concurrently roll back v1 -> v2 -> exported bundle restores pure v1!
        v1_pub_conc = lrn_conc.current_publish_id
        v1_bundle = _capture_with_concurrent_mutation(
            lrn_conc,
            lambda: lrn_conc.verify_or_rollback(1.0, 2.0, expected_version=1, expected_publish_id=v1_pub_conc),
        )
        assert lrn_conc.current_version == 2
        p_v1 = tmp_path / "resumable_v1.pt"
        torch.save(v1_bundle, p_v1)
        v1_bundle_ld = torch.load(p_v1, map_location="cpu", weights_only=True)
        rest_v1 = OnlineFieldLearner.from_resumable_state(
            _make_net(),
            v1_bundle_ld,
            rank=4,
            device=dev,
            amp=False,
            expected_digest=v1_bundle["bundle_digest"],
            expected_publish_id=v1_pub_conc,
            expected_version=1,
        )
        assert rest_v1.current_version == 1 and rest_v1.current_publish_id == v1_pub_conc
        assert len(rest_v1._safe_trained_keys) == 80
        assert float((_replay24(rest_v1.export_deploy_controller(merge=True, amp=False)) - v1_acts).abs().max().item()) == 0.0

        # Restored v1 detects all 16 ancestor-trained samples on z68 & caches rejection idempotently!
        torch.manual_seed(855)
        rej_r1 = rest_v1.adapt_from_episodes([z68], ttt_steps=2, policy_steps=1, idempotency_key="rej-68")
        assert rej_r1.promoted is False and rej_r1.val_ancestor_trained_samples == 16 and rej_r1.val_unique_samples == 0
        assert len(rest_v1.history) == 2
        rej_r2 = rest_v1.adapt_from_episodes([z68], ttt_steps=2, policy_steps=1, idempotency_key="rej-68")
        assert rej_r2 == rej_r1 and len(rest_v1.history) == 2

        # 3. Rolled-back v2 restored from disk (weights_only=True): old key replays without re-activating & v1 receipt rejected!
        v2_bundle = lrn_conc.export_resumable_state()
        p_v2 = tmp_path / "resumable_v2.pt"
        torch.save(v2_bundle, p_v2)
        v2_bundle_ld = torch.load(p_v2, map_location="cpu", weights_only=True)
        rest_v2 = OnlineFieldLearner.from_resumable_state(_make_net(), v2_bundle_ld, rank=4, device=dev, amp=False)
        assert rest_v2.current_version == 2 and rest_v2.current_publish_id.startswith("rollback:1->0:")
        assert float((_replay24(rest_v2.export_deploy_controller(merge=True, amp=False)) - v0_acts).abs().max().item()) == 0.0
        # Retrying "shift" returns original v1 decision without re-activating v1!
        shift_replay = rest_v2.adapt_from_episodes([z107], ttt_steps=2, policy_steps=1, idempotency_key="shift")
        assert shift_replay.promoted is True and shift_replay.adapter_version == 1
        assert rest_v2.current_version == 2
        assert float((_replay24(rest_v2.export_deploy_controller(merge=True, amp=False)) - v0_acts).abs().max().item()) == 0.0
        # Stale v1 receipt rejected cleanly!
        assert rest_v2.verify_or_rollback(1.0, 2.0, expected_publish_id=v1_pub_conc) is False
        assert (rest_v2.last_verify_reason or "").startswith("stale_publish_id:")

        # 4. All 6 integrity / mismatch rejections leave target learner untouched!
        # (4a) Tampered provenance -> bundle_digest mismatch
        b_swapped = copy.deepcopy(v1_bundle_ld)
        b_swapped["trained_keys"] = []
        # (4b) Old bundle impersonating new bundle via caller pin
        # (4c) Missing tensor (even with recomputed bundle_digest!)
        b_missing = copy.deepcopy(v1_bundle_ld)
        first_k = next(iter(b_missing["lora_state"].keys()))
        del b_missing["lora_state"][first_k]
        b_missing["bundle_digest"] = fa_mod._resumable_bundle_digest(b_missing)

        for label, fn in (
            ("swapped_provenance", lambda: _make_learner().load_resumable_state(b_swapped)),
            (
                "stale_bundle_pin",
                lambda: _make_learner().load_resumable_state(v0_bundle, expected_publish_id=v1_pub_conc),
            ),
            ("missing_tensor", lambda: _make_learner().load_resumable_state(b_missing)),
            ("lr_mismatch", lambda: _make_learner(lr_ttt=9e-3).load_resumable_state(v1_bundle_ld)),
            ("base_weight_mismatch", lambda: _make_learner(seed=777).load_resumable_state(v1_bundle_ld)),
        ):
            try:
                fn()
                raise AssertionError(f"Expected ValueError for {label}")
            except ValueError:
                pass

        # (4f) Already-used learner rejected and left completely intact!
        used_lrn = _make_learner()
        torch.manual_seed(855)
        assert used_lrn.adapt_from_episodes([z107], ttt_steps=2, policy_steps=1, idempotency_key="u1").promoted is True
        used_pub_before = used_lrn.current_publish_id
        used_lora_before = _sd_digest(extract_field_lora_state(used_lrn.net))
        try:
            used_lrn.load_resumable_state(v0_bundle)
            raise AssertionError("Expected ValueError restoring into already-used learner")
        except ValueError:
            pass
        assert used_lrn.current_version == 1 and used_lrn.current_publish_id == used_pub_before
        assert _sd_digest(extract_field_lora_state(used_lrn.net)) == used_lora_before

        # 5. Bit-exact continuation parity: live v1 vs disk-reloaded v1 produce identical v2 weights, TTT head & 24-frame actions!
        live_v1 = _make_learner()
        torch.manual_seed(855)
        assert live_v1.adapt_from_episodes([z107], ttt_steps=2, policy_steps=1, idempotency_key="cont-1").promoted is True
        p_cont = tmp_path / "cont_v1.pt"
        torch.save(live_v1.export_resumable_state(), p_cont)
        reloaded_v1 = OnlineFieldLearner.from_resumable_state(
            _make_net(),
            torch.load(p_cont, map_location="cpu", weights_only=True),
            rank=4,
            device=dev,
            amp=False,
        )

        torch.manual_seed(855)
        r_live_2 = live_v1.adapt_from_episodes([z_full], ttt_steps=2, policy_steps=1, idempotency_key="cont-2")
        torch.manual_seed(855)
        r_reld_2 = reloaded_v1.adapt_from_episodes([z_full], ttt_steps=2, policy_steps=1, idempotency_key="cont-2")
        assert r_live_2.promoted is True and r_reld_2.promoted is True
        assert _sd_digest(extract_field_lora_state(live_v1.net)) == _sd_digest(extract_field_lora_state(reloaded_v1.net))
        assert _sd_digest(live_v1.ttt_head.state_dict()) == _sd_digest(reloaded_v1.ttt_head.state_dict())
        assert (
            float(
                (
                    _replay24(live_v1.export_deploy_controller(merge=True, amp=False))
                    - _replay24(reloaded_v1.export_deploy_controller(merge=True, amp=False))
                )
                .abs()
                .max()
                .item()
            )
            == 0.0
        )
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_resumable_state_rejects_window_lags_and_non_persistent_buffer_drift(tmp_path):
    """Issue #205: restoring a verified resumable bundle onto a target network with identical state_dict
    tensors but altered effective runtime config (window, lags, non-persistent buffers like _lag_t) or
    legacy schema without explicit base_model_spec must be rejected before publication, naming the
    differing field(s); only an exact config+weight match receives the approved identity."""
    import aio.field_adapt as fa_mod

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        b = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu").select_units([11])
        rec = FieldTelemetryRecorder(units="normalized")
        st = hflash.reset(b)
        obs_24: list[dict[str, torch.Tensor]] = []
        for k in range(107):
            obs = hflash.observe(b, st, k, units="normalized")
            if k < 24:
                obs_24.append({kk: vv.detach().clone() if torch.is_tensor(vv) else vv for kk, vv in obs.items()})
            a = torch.full((1, 1), 0.12 if (k % 26 < 13) else -0.12, dtype=torch.float32)
            rec.record(obs, a)
            st, _ = hflash.step(b, st, a.to(dtype=b.dtype), k, calm=True)
        z107 = rec.build_episode()

        def _replay24(ctl_in) -> torch.Tensor:
            ctl_in.reset(PublicSpec(ncv=1, nmv=1, dt=1.0, units="normalized"))
            return torch.stack([ctl_in.act(o).detach().cpu() for o in obs_24], dim=0)

        torch.manual_seed(929)
        base_orig = AIOM2Net(
            d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=160, lags=(1, 2, 4, 8, 12), max_lag=12
        ).to(dev)
        init_base_sd = {k: v.detach().cpu().clone() for k, v in base_orig.state_dict().items()}

        lrn = OnlineFieldLearner(base_orig, rank=4, device=dev, amp=False)
        torch.manual_seed(855)
        rep = lrn.adapt_from_episodes([z107], ttt_steps=2, policy_steps=1, commit_id="day")
        assert rep.promoted is True and lrn.current_version == 1
        ref_acts = _replay24(lrn.export_deploy_bundle(merge=True, amp=False).controller)

        p_state = tmp_path / "resumable_day.pt"
        torch.save(lrn.export_resumable_state(), p_state)
        state = torch.load(p_state, map_location="cpu", weights_only=True)
        assert state["schema_version"] == 2
        assert state["base_model_spec"]["policy_config"]["window"] == 160
        assert state["base_model_spec"]["policy_config"]["lags"] == [1, 2, 4, 8, 12]

        def _build_same_weight_net(*, window: int = 160, lags: tuple[int, ...] = (1, 2, 4, 8, 12)) -> AIOM2Net:
            n = AIOM2Net(
                d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=window, lags=lags, max_lag=12
            ).to(dev)
            n.load_state_dict(init_base_sd, strict=True)
            return n

        # 1. Exact matching config + weights restores cleanly and reproduces exact 0.0 action diff over 24 steps
        rest_ok = OnlineFieldLearner.from_resumable_state(
            _build_same_weight_net(window=160, lags=(1, 2, 4, 8, 12)),
            state,
            rank=4,
            device=dev,
            amp=False,
            expected_digest=state["bundle_digest"],
            expected_publish_id=state["publish_id"],
            expected_version=state["version"],
        )
        assert rest_ok.current_version == 1 and rest_ok.current_publish_id == state["publish_id"]
        assert float((_replay24(rest_ok.export_deploy_bundle(merge=True, amp=False).controller) - ref_acts).abs().max().item()) == 0.0

        # 2. Same state_dict weights with window=160 -> 16 MUST be rejected naming policy_config.window!
        net_win = _build_same_weight_net(window=16, lags=(1, 2, 4, 8, 12))
        try:
            OnlineFieldLearner.from_resumable_state(
                net_win,
                state,
                rank=4,
                device=dev,
                amp=False,
                expected_digest=state["bundle_digest"],
                expected_publish_id=state["publish_id"],
                expected_version=state["version"],
            )
            raise AssertionError("Expected ValueError on window=160 -> 16 mismatch")
        except ValueError as exc:
            assert "policy_config.window" in str(exc) and "160" in str(exc) and "16" in str(exc)

        # 3. Same state_dict weights with lags=(1,2,4,8,12) -> (1,3,6,9,12) MUST be rejected naming policy_config.lags!
        net_lags = _build_same_weight_net(window=160, lags=(1, 3, 6, 9, 12))
        try:
            OnlineFieldLearner.from_resumable_state(
                net_lags,
                state,
                rank=4,
                device=dev,
                amp=False,
                expected_digest=state["bundle_digest"],
                expected_publish_id=state["publish_id"],
                expected_version=state["version"],
            )
            raise AssertionError("Expected ValueError on lags mismatch")
        except ValueError as exc:
            assert "policy_config.lags" in str(exc)

        # 4. Non-persistent buffer drift (blocks.1._lag_t altered in memory with unchanged .config()) rejected by digest!
        net_buf = _build_same_weight_net(window=160, lags=(1, 2, 4, 8, 12))
        with torch.no_grad():
            net_buf.blocks[1]._lag_t.copy_(torch.tensor([1, 3, 6, 9, 12], dtype=net_buf.blocks[1]._lag_t.dtype))
        try:
            OnlineFieldLearner.from_resumable_state(
                net_buf,
                state,
                rank=4,
                device=dev,
                amp=False,
                expected_digest=state["bundle_digest"],
                expected_publish_id=state["publish_id"],
                expected_version=state["version"],
            )
            raise AssertionError("Expected ValueError on non-persistent buffer drift")
        except ValueError as exc:
            assert "base_model_digest" in str(exc)

        # 5. Legacy v1 bundle missing explicit base_model_spec MUST be rejected (never silently default to target args!)
        legacy_state = {k: v for k, v in state.items() if k != "base_model_spec"}
        legacy_state["schema_version"] = 1
        legacy_state["bundle_digest"] = fa_mod._resumable_bundle_digest(legacy_state)
        try:
            OnlineFieldLearner.from_resumable_state(
                _build_same_weight_net(window=160, lags=(1, 2, 4, 8, 12)),
                legacy_state,
                rank=4,
                device=dev,
                amp=False,
            )
            raise AssertionError("Expected ValueError on legacy schema_version=1 bundle")
        except ValueError as exc:
            assert "schema_version" in str(exc)
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_load_resumable_state_freezes_input_buffer_against_concurrent_reuse(tmp_path):
    """Issue #207: `load_resumable_state` / `from_resumable_state` must snapshot caller-owned state ONCE
    at entry so mutating caller tensor buffers in place right after `_resumable_bundle_digest` returns
    cannot install v1 weights under a v0 receipt/digest; re-exporting after success reproduces the exact
    verified digest and actions, and immutable `export_resumable_bytes`/`from_resumable_bytes` roundtrips."""
    import inspect
    import sys
    import threading
    import aio.field_adapt as fa_mod

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        b = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu").select_units([11])
        rec = FieldTelemetryRecorder(units="normalized")
        st = hflash.reset(b)
        obs_24: list[dict[str, torch.Tensor]] = []
        for k in range(107):
            obs = hflash.observe(b, st, k, units="normalized")
            if k < 24:
                obs_24.append({kk: vv.detach().clone() if torch.is_tensor(vv) else vv for kk, vv in obs.items()})
            a = torch.full((1, 1), 0.12 if (k % 26 < 13) else -0.12, dtype=torch.float32)
            rec.record(obs, a)
            st, _ = hflash.step(b, st, a.to(dtype=b.dtype), k, calm=True)
        z107 = rec.build_episode()

        def _replay24(ctl_in) -> torch.Tensor:
            ctl_in.reset(PublicSpec(ncv=1, nmv=1, dt=1.0, units="normalized"))
            return torch.stack([ctl_in.act(o).detach().cpu() for o in obs_24], dim=0)

        def _make_net() -> AIOM2Net:
            torch.manual_seed(929)
            return AIOM2Net(
                d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=160, lags=(1, 2, 4, 8, 12), max_lag=12
            ).to(dev)

        lrn_src = OnlineFieldLearner(_make_net(), rank=4, device=dev, amp=False)
        v0_acts = _replay24(lrn_src.export_deploy_bundle(merge=True, amp=False).controller)
        p0 = tmp_path / "v0.pt"
        torch.save(lrn_src.export_resumable_state(), p0)
        v0_bytes = lrn_src.export_resumable_bytes()

        torch.manual_seed(855)
        rep1 = lrn_src.adapt_from_episodes([z107], ttt_steps=2, policy_steps=1, idempotency_key="v1-src")
        assert rep1.promoted is True and lrn_src.current_version == 1
        v1_acts = _replay24(lrn_src.export_deploy_bundle(merge=True, amp=False).controller)
        assert float((v1_acts - v0_acts).abs().max().item()) > 1e-3
        p1 = tmp_path / "v1.pt"
        torch.save(lrn_src.export_resumable_state(), p1)
        v1_bytes = lrn_src.export_resumable_bytes()

        v0_work = torch.load(p0, map_location="cpu", weights_only=True)
        v1_disk = torch.load(p1, map_location="cpu", weights_only=True)
        v0_digest = str(v0_work["bundle_digest"])
        v0_pub = str(v0_work["publish_id"])
        v0_ver = int(v0_work["version"])

        # Exact #207 interleaving: pause inside load_resumable_state right as _resumable_bundle_digest returns
        # while a second thread overwrites v0_work["lora_state"] in place with v1 weights!
        dig_code = inspect.unwrap(fa_mod._resumable_bundle_digest).__code__
        digest_returned = threading.Event()
        overwrite_done = threading.Event()
        traced_once = [False]

        def _mutator() -> None:
            assert digest_returned.wait(timeout=10.0)
            for k, v1_t in v1_disk["lora_state"].items():
                v0_work["lora_state"][k].copy_(v1_t)
            overwrite_done.set()

        def _tracer(frame, event, arg):
            if not traced_once[0] and frame.f_code is dig_code and event == "return":
                traced_once[0] = True
                sys.settrace(None)
                digest_returned.set()
                assert overwrite_done.wait(timeout=10.0)
            return _tracer

        target = OnlineFieldLearner(_make_net(), rank=4, device=dev, amp=False)
        mt = threading.Thread(target=_mutator)
        mt.start()
        sys.settrace(_tracer)
        try:
            target.load_resumable_state(
                v0_work,
                expected_digest=v0_digest,
                expected_publish_id=v0_pub,
                expected_version=v0_ver,
            )
        finally:
            sys.settrace(None)
            mt.join(timeout=10.0)

        assert traced_once[0] is True
        # Target MUST hold pure v0 weights matching the verified v0 receipt & bundle_digest (ZERO v1 bleed!)
        assert target.current_version == 0 and target.current_publish_id == v0_pub
        assert target.export_resumable_state()["bundle_digest"] == v0_digest
        assert float((_replay24(target.export_deploy_bundle(merge=True, amp=False).controller) - v0_acts).abs().max().item()) == 0.0

        # If caller ALREADY overwrote v0_work before calling load_resumable_state, digest check rejects cleanly!
        target_bad = OnlineFieldLearner(_make_net(), rank=4, device=dev, amp=False)
        try:
            target_bad.load_resumable_state(v0_work, expected_digest=v0_digest)
            raise AssertionError("Expected ValueError on pre-overwritten v0_work buffer")
        except ValueError as exc:
            assert "bundle_digest" in str(exc)

        # Immutable serialized bytes entrypoints roundtrip both v0 and v1 cleanly with 0.0 action diff
        b_v0 = OnlineFieldLearner.from_resumable_bytes(
            _make_net(), v0_bytes, rank=4, device=dev, amp=False, expected_digest=v0_digest, expected_publish_id=v0_pub, expected_version=0
        )
        assert b_v0.export_resumable_state()["bundle_digest"] == v0_digest
        assert float((_replay24(b_v0.export_deploy_bundle(merge=True, amp=False).controller) - v0_acts).abs().max().item()) == 0.0

        b_v1 = OnlineFieldLearner.from_resumable_bytes(
            _make_net(), v1_bytes, rank=4, device=dev, amp=False, expected_digest=v1_disk["bundle_digest"], expected_publish_id=v1_disk["publish_id"], expected_version=1
        )
        assert b_v1.current_version == 1 and len(b_v1._safe_trained_keys) == 80
        assert float((_replay24(b_v1.export_deploy_bundle(merge=True, amp=False).controller) - v1_acts).abs().max().item()) == 0.0
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_cross_call_provenance_table_and_stream_identity(tmp_path):
    """Issue #217: separate acquisition stream ID from per-export batch ID and verify cross-call provenance
    across default re-ingestion, fixed unit_ids only, stable caller source_id, genuinely distinct streams
    with identical readings, same-session slices, and resumable restart."""
    import hashlib

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        b = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu").select_units([11])

        def _ingest(n_steps: int, *, source_id=None, unit_ids=None, time_offset: int = 0):
            rec = FieldTelemetryRecorder(
                units="normalized",
                source_id=source_id,
                unit_ids=unit_ids,
                time_offset=time_offset,
            )
            st = hflash.reset(b)
            obs_seq = []
            for k in range(n_steps):
                obs = hflash.observe(b, st, k, units="normalized")
                if k < 68:
                    obs_seq.append({kk: vv.detach().clone() if torch.is_tensor(vv) else vv for kk, vv in obs.items()})
                a = torch.full((1, 1), 0.12 if (k % 26 < 13) else -0.12, dtype=torch.float32)
                rec.record(obs, a)
                st, _ = hflash.step(b, st, a.to(dtype=b.dtype), k, calm=True)
            return rec, rec.build_episode(), obs_seq

        def _replay68(ctl_in, obs_68) -> torch.Tensor:
            ctl_in.reset(PublicSpec(ncv=1, nmv=1, dt=1.0, units="normalized"))
            return torch.stack([ctl_in.act(o).detach().cpu() for o in obs_68], dim=0)

        def _sd_digest(sd: dict[str, torch.Tensor]) -> str:
            h = hashlib.sha256()
            for k in sorted(sd.keys()):
                h.update(k.encode("utf-8"))
                h.update(sd[k].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            return h.hexdigest()

        def _make_net() -> AIOM2Net:
            torch.manual_seed(929)
            return AIOM2Net(
                d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12
            ).to(dev)

        def _make_learner() -> OnlineFieldLearner:
            return OnlineFieldLearner(_make_net(), rank=4, device=dev, amp=False)

        # Verify reset() provenance transitions: default/reset(source_id=None) -> ephemeral, explicit -> caller
        rec_chk = FieldTelemetryRecorder(units="normalized", source_id="shift-init")
        assert rec_chk.source_id == "shift-init" and rec_chk.source_id_origin == "caller"
        rec_chk.reset()
        assert rec_chk.source_id != "shift-init" and rec_chk.source_id_origin == "ephemeral"
        ephem_id_1 = rec_chk.source_id
        rec_chk.reset()
        assert rec_chk.source_id != ephem_id_1 and rec_chk.source_id_origin == "ephemeral"
        rec_chk.reset(source_id="shift-rebound")
        assert rec_chk.source_id == "shift-rebound" and rec_chk.source_id_origin == "caller"

        # 1. Exact Issue #217 table (2/1 steps) + default budget (12/8 steps) for unit_ids-only vs stable source_id
        _, ep1_def, obs68 = _ingest(107)
        _, ep2_def, _ = _ingest(68)
        assert ep1_def.source_id_origin == "ephemeral" and ep2_def.source_id_origin == "ephemeral"
        assert ep1_def.source_id != ep2_def.source_id
        assert ep1_def.export_batch_id != ep2_def.export_batch_id

        _, ep1_uid, _ = _ingest(107, unit_ids=["line11"])
        _, ep2_uid, _ = _ingest(68, unit_ids=["line11"])
        assert ep1_uid.source_id_origin == "ephemeral" and ep2_uid.source_id_origin == "ephemeral"

        _, ep1_src, _ = _ingest(107, source_id="shift-A", unit_ids=["line11"])
        _, ep2_src_same, _ = _ingest(68, source_id="shift-A", unit_ids=["line11"])
        _, ep2_src_diff, _ = _ingest(68, source_id="shift-B", unit_ids=["line11"])
        assert ep1_src.source_id_origin == "caller" and ep2_src_same.source_id_origin == "caller"
        assert ep1_src.source_id == ep2_src_same.source_id == "shift-A"
        assert ep1_src.export_batch_id != ep2_src_same.export_batch_id

        # Row A: default recorder x2 -> Call 2 blocked as cross_call_provenance_unverified (candidate still trained, 0 policy diff)
        lrn_def = _make_learner()
        torch.manual_seed(855)
        r1_def = lrn_def.adapt_from_episodes([ep1_def], ttt_steps=2, policy_steps=1, require_provenance_for_multi_episode=True)
        assert r1_def.promoted is True and r1_def.cross_call_provenance_verified is True
        assert r1_def.source_id_origins == ["ephemeral"]
        v1_def_acts = _replay68(lrn_def.export_deploy_bundle(merge=True, amp=False).controller, obs68)
        v1_def_lora = _sd_digest(extract_field_lora_state(lrn_def.net))

        torch.manual_seed(856)
        r2_def = lrn_def.adapt_from_episodes([ep2_def], ttt_steps=2, policy_steps=1, require_provenance_for_multi_episode=True)
        assert r2_def.promoted is False and r2_def.holdout_verified is False
        assert r2_def.cross_call_provenance_verified is False
        assert r2_def.reason == "unverifiable:cross_call_provenance_unverified"
        assert r2_def.source_id_origins == ["ephemeral"]
        assert _sd_digest(lrn_def.last_candidate_lora) != v1_def_lora  # candidate still trained!
        assert _sd_digest(extract_field_lora_state(lrn_def.net)) == v1_def_lora
        assert float((_replay68(lrn_def.export_deploy_bundle(merge=True, amp=False).controller, obs68) - v1_def_acts).abs().max().item()) == 0.0

        # Row B & Row C at BOTH (2, 1) and default (12, 8) steps:
        #   - unit_ids=["line11"] alone (ephemeral) -> blocked with cross_call_provenance_unverified, 0.0 diff
        #   - explicit source_id="shift-A" -> caught by #193 with 16 ancestor samples, 0 pairs, 0.0 diff
        for ttt_s, pol_s in ((2, 1), (12, 8)):
            lrn_uid = _make_learner()
            torch.manual_seed(855)
            ru1 = lrn_uid.adapt_from_episodes([ep1_uid], ttt_steps=ttt_s, policy_steps=pol_s, require_provenance_for_multi_episode=True)
            assert ru1.promoted is True
            acts_u1 = _replay68(lrn_uid.export_deploy_bundle(merge=True, amp=False).controller, obs68)
            torch.manual_seed(856)
            ru2 = lrn_uid.adapt_from_episodes([ep2_uid], ttt_steps=ttt_s, policy_steps=pol_s, require_provenance_for_multi_episode=True)
            assert ru2.promoted is False and ru2.holdout_verified is False and ru2.cross_call_provenance_verified is False
            assert ru2.reason == "unverifiable:cross_call_provenance_unverified"
            assert float((_replay68(lrn_uid.export_deploy_bundle(merge=True, amp=False).controller, obs68) - acts_u1).abs().max().item()) == 0.0

            lrn_src = _make_learner()
            torch.manual_seed(855)
            rs1 = lrn_src.adapt_from_episodes([ep1_src], ttt_steps=ttt_s, policy_steps=pol_s, require_provenance_for_multi_episode=True)
            assert rs1.promoted is True and rs1.source_id_origins == ["caller"]
            acts_s1 = _replay68(lrn_src.export_deploy_bundle(merge=True, amp=False).controller, obs68)
            torch.manual_seed(856)
            rs2 = lrn_src.adapt_from_episodes([ep2_src_same], ttt_steps=ttt_s, policy_steps=pol_s, require_provenance_for_multi_episode=True)
            assert rs2.promoted is False and rs2.holdout_verified is False and rs2.cross_call_provenance_verified is True
            assert rs2.val_ancestor_trained_samples == 16 and rs2.val_response_pairs == 0 and rs2.val_unique_samples == 0
            assert rs2.reason == "unverifiable:holdout_seen_in_prior_training"
            assert float((_replay68(lrn_src.export_deploy_bundle(merge=True, amp=False).controller, obs68) - acts_s1).abs().max().item()) == 0.0

        # Row D: genuinely distinct streams ("shift-A" -> "shift-B") even with IDENTICAL numeric readings -> ALLOWED!
        # (Explicitly proves zero content-based stream/unit guessing.)
        lrn_dist = _make_learner()
        torch.manual_seed(855)
        rd1 = lrn_dist.adapt_from_episodes([ep1_src], ttt_steps=2, policy_steps=1, require_provenance_for_multi_episode=True)
        assert rd1.promoted is True
        acts_d1 = _replay68(lrn_dist.export_deploy_bundle(merge=True, amp=False).controller, obs68)
        torch.manual_seed(856)
        rd2 = lrn_dist.adapt_from_episodes([ep2_src_diff], ttt_steps=2, policy_steps=1, require_provenance_for_multi_episode=True)
        assert rd2.cross_call_provenance_verified is True
        assert rd2.val_ancestor_trained_samples == 0 and rd2.val_response_pairs == 30 and rd2.val_unique_samples == 16
        assert rd2.holdout_verified is True and rd2.promoted is True and rd2.reason == "passed_shadow_gate"
        acts_d2 = _replay68(lrn_dist.export_deploy_bundle(merge=True, amp=False).controller, obs68)
        assert float((acts_d2 - acts_d1).abs().max().item()) > 1e-4

        # Row E: same session split into two slices from one recorder (and archive round-trip!)
        _, ep_sess_148, _ = _ingest(148, source_id="sess-live", unit_ids=["line11"])
        sl_a = ep_sess_148.slice_time(0, 107)
        sl_overlap = ep_sess_148.slice_time(0, 68)
        sl_forward = ep_sess_148.slice_time(80, 148)
        assert sl_a.source_id == sl_overlap.source_id == sl_forward.source_id == "sess-live"
        assert len({sl_a.export_batch_id, sl_overlap.export_batch_id, sl_forward.export_batch_id}) == 3
        assert int(sl_forward.time_index[0].item()) == 80 and int(sl_forward.time_index[-1].item()) == 147

        p_a = tmp_path / "sl_a.npz"
        p_ov = tmp_path / "sl_ov.npz"
        p_fw = tmp_path / "sl_fw.npz"
        save_field_episode(p_a, sl_a)
        save_field_episode(p_ov, sl_overlap)
        save_field_episode(p_fw, sl_forward)
        ld_a = load_field_episode(p_a)
        ld_ov = load_field_episode(p_ov)
        ld_fw = load_field_episode(p_fw)
        assert ld_a.source_id_origin == ld_ov.source_id_origin == ld_fw.source_id_origin == "archive"

        lrn_sess = _make_learner()
        torch.manual_seed(855)
        r_sa = lrn_sess.adapt_from_episodes([ld_a], ttt_steps=2, policy_steps=1)
        assert r_sa.promoted is True and r_sa.source_id_origins == ["archive"]
        # Save/restore via resumable bytes preserves trained_source_origins across restart!
        res_bytes = lrn_sess.export_resumable_bytes()
        lrn_re = OnlineFieldLearner.from_resumable_bytes(_make_net(), res_bytes, rank=4, device=dev, amp=False)

        # Restored learner rejects fresh ephemeral recorder, catches 16 ancestor samples on overlapping archive slice,
        # and promotes cleanly on non-overlapping forward archive slice [80, 148)!
        torch.manual_seed(856)
        r_re_ephem = lrn_re.adapt_from_episodes([ep2_def], ttt_steps=2, policy_steps=1)
        assert r_re_ephem.promoted is False and r_re_ephem.cross_call_provenance_verified is False
        assert r_re_ephem.reason == "unverifiable:cross_call_provenance_unverified"

        torch.manual_seed(856)
        r_re_ov = lrn_re.adapt_from_episodes([ld_ov], ttt_steps=2, policy_steps=1)
        assert r_re_ov.promoted is False and r_re_ov.cross_call_provenance_verified is True
        assert r_re_ov.val_ancestor_trained_samples == 16 and r_re_ov.reason == "unverifiable:holdout_seen_in_prior_training"

        torch.manual_seed(856)
        r_re_fw = lrn_re.adapt_from_episodes([ld_fw], ttt_steps=2, policy_steps=1)
        assert r_re_fw.cross_call_provenance_verified is True and r_re_fw.val_ancestor_trained_samples == 0
        assert r_re_fw.holdout_verified is True and r_re_fw.promoted is True

        # Row F: within-call multi-episode with two distinct ephemeral UUIDs flags unverified cross-episode independence
        lrn_me = _make_learner()
        torch.manual_seed(855)
        r_me = lrn_me.adapt_from_episodes([ep1_def, ep2_def], ttt_steps=2, policy_steps=1, require_provenance_for_multi_episode=True)
        assert r_me.promoted is False and r_me.cross_episode_independence_verified is False
        assert r_me.reason == "unverifiable:cross_episode_independence_unverified"
    finally:
        torch.set_num_threads(prev_threads)


def test_field_episode_versioned_npz_archive_io_integrity_and_action_sources(tmp_path):
    """Issue #217: versioned, checksummed, pickle-free `.npz` archive I/O must preserve all 24+ fields,
    fractional measurement age (0.3 steps for 600ms / 2s), original step indices >= 512 across multi-segment
    slices, distinct export batch IDs, explicit action_source gating (executed_only requires opt-in),
    non-launderable provenance trust tiers, and reject raw/legacy/tampered/missing-time archives."""
    import dataclasses
    import json
    import numpy as np

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        b = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu").select_units([11])

        # 1. Physical-units multi-segment recording with fractional age (600 ms at dt=2.0 s -> 0.3 steps),
        #    original step indices >= 512, gap-induced segment breaks, and explicit proposed vs executed actions.
        rec_prop = FieldTelemetryRecorder(
            units="physical",
            source_id="plant-unit11-campaign-7",
            unit_ids=["line11"],
            action_source="proposed_and_executed",
        )
        st = hflash.reset(b)
        step_numbers = list(range(500, 535)) + list(range(545, 585))  # 75 steps with gap [535..544] and steps >= 512
        for idx, orig_k in enumerate(step_numbers):
            obs = dict(hflash.observe(b, st, idx, units="physical"))
            obs["dt"] = torch.tensor([2.0], dtype=torch.float32)
            obs["cv_age"] = torch.full_like(obs["cv_age"], 0.6)  # 600 ms / 2.0 s = 0.3 steps
            a_prop = torch.full((1, 1), 0.14 if (idx % 20 < 10) else -0.14, dtype=torch.float32)
            a_exec = a_prop * 0.85
            rec_prop.record(obs, a_exec, proposed_act=a_prop, step_index=orig_k)
            st, _ = hflash.step(b, st, a_exec.to(dtype=b.dtype), idx, calm=True)

        ep_full = rec_prop.build_episode()
        assert ep_full.units == "physical"
        assert ep_full.source_id == "plant-unit11-campaign-7"
        assert ep_full.source_id_origin == "caller"
        assert ep_full.action_source == "proposed_and_executed"
        assert ep_full.a_prop_can is not None and not torch.equal(ep_full.a_prop_can, ep_full.a_can)
        assert ep_full.cv_age_steps is not None
        assert torch.allclose(ep_full.cv_age_steps, torch.full_like(ep_full.cv_age_steps, 0.3), atol=1e-6)
        assert ep_full.time_index is not None and ep_full.time_index.tolist() == step_numbers
        # Gap between 534 and 545 automatically incremented seg_id!
        assert ep_full.seg_id is not None
        assert int(ep_full.seg_id[0, 34, 0].item()) < int(ep_full.seg_id[0, 35, 0].item())

        # Single-episode save/load round-trip preserves EVERY tensor & metadata field bit-for-bit
        p_single = tmp_path / "ep_single.npz"
        meta_s = ep_full.save(p_single)
        assert meta_s["schema"] == FIELD_EPISODE_ARCHIVE_SCHEMA
        assert len(meta_s["payload_sha256"]) == 64
        ep_ld = FieldEpisode.load(p_single)
        assert ep_ld.source_id == ep_full.source_id
        assert ep_ld.source_id_origin == "archive"
        assert ep_ld.export_batch_id == meta_s["export_batch_id"] != ep_full.source_id
        assert ep_ld.unit_ids == ("line11",)
        assert ep_ld.units == "physical"
        assert ep_ld.action_source == "proposed_and_executed"
        assert ep_ld.time_index is not None and ep_ld.time_index.tolist() == step_numbers
        assert ep_ld.cv_age_steps is not None and torch.allclose(ep_ld.cv_age_steps, torch.full_like(ep_ld.cv_age_steps, 0.3), atol=1e-6)
        for f in dataclasses.fields(ep_full):
            v0, v1 = getattr(ep_full, f.name), getattr(ep_ld, f.name)
            if torch.is_tensor(v0):
                assert torch.is_tensor(v1) and torch.equal(v0, v1), f"Tensor field {f.name} drifted across NPZ round-trip"

        # 2. Multi-slice archive preserves source_id, unit_ids, and original step numbers >= 512 with independent export batch IDs
        segs = [ep_full.slice_time(0, 25), ep_full.slice_time(25, 50), ep_full.slice_time(50, 75)]
        p_multi = tmp_path / "ep_multi.npz"
        meta_m = save_field_episodes(p_multi, segs)
        assert meta_m["schema"] == FIELD_EPISODES_ARCHIVE_SCHEMA
        ld_segs = load_field_episodes(p_multi)
        assert len(ld_segs) == 3
        assert len({s.export_batch_id for s in ld_segs}) == 3
        for orig_s, ld_s in zip(segs, ld_segs):
            assert ld_s.source_id == "plant-unit11-campaign-7"
            assert ld_s.source_id_origin == "archive"
            assert ld_s.unit_ids == ("line11",)
            assert ld_s.time_index is not None and orig_s.time_index is not None
            assert torch.equal(ld_s.time_index, orig_s.time_index)
        assert int(ld_segs[2].time_index[0].item()) >= 512

        # 3. action_source='executed_only': forbids proposed_act, sets a_prop_can=None, requires explicit opt-in on load AND adapt
        rec_exec = FieldTelemetryRecorder(
            units="normalized",
            source_id="hist-measured-only",
            unit_ids=["line11"],
            action_source="executed_only",
        )
        st2 = hflash.reset(b)
        for k in range(68):
            obs = hflash.observe(b, st2, k, units="normalized")
            a = torch.full((1, 1), 0.12 if (k % 26 < 13) else -0.12, dtype=torch.float32)
            if k == 0:
                try:
                    rec_exec.record(obs, a, proposed_act=a)
                    raise AssertionError("Expected ValueError passing proposed_act to executed_only recorder")
                except ValueError:
                    pass
            rec_exec.record(obs, a)
            st2, _ = hflash.step(b, st2, a.to(dtype=b.dtype), k, calm=True)
        ep_exec = rec_exec.build_episode()
        assert ep_exec.action_source == "executed_only" and ep_exec.a_prop_can is None

        p_exec = tmp_path / "ep_exec.npz"
        save_field_episode(p_exec, ep_exec)
        try:
            load_field_episode(p_exec)
            raise AssertionError("Expected ValueError loading executed_only archive without opt-in")
        except ValueError as exc:
            assert "executed_only" in str(exc)
        ep_exec_ld = load_field_episode(p_exec, allow_executed_only=True)
        assert ep_exec_ld.action_source == "executed_only" and ep_exec_ld.a_prop_can is None

        torch.manual_seed(929)
        net_e = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12).to(dev)
        lrn_e = OnlineFieldLearner(net_e, rank=4, device=dev, amp=False)
        try:
            lrn_e.adapt_from_episodes([ep_exec_ld], ttt_steps=1, policy_steps=1)
            raise AssertionError("Expected ValueError adapting on executed_only without allow_executed_only=True")
        except ValueError as exc:
            assert "executed_only" in str(exc)
        rep_exec_opt = lrn_e.adapt_from_episodes([ep_exec_ld], ttt_steps=1, policy_steps=1, allow_executed_only=True)
        assert rep_exec_opt.n_steps == 68

        # 4. Non-laundering of ephemeral provenance: saving an ephemeral episode without certification stays 'ephemeral';
        #    certify_archive_source=True promotes original archive capture to 'archive'
        rec_ephem = FieldTelemetryRecorder(units="normalized")
        st3 = hflash.reset(b)
        for k in range(10):
            obs = hflash.observe(b, st3, k, units="normalized")
            a = torch.zeros(1, 1, dtype=torch.float32)
            rec_ephem.record(obs, a)
            st3, _ = hflash.step(b, st3, a.to(dtype=b.dtype), k, calm=True)
        ep_ephem = rec_ephem.build_episode()
        assert ep_ephem.source_id_origin == "ephemeral"

        p_ephem = tmp_path / "ep_ephem.npz"
        save_field_episode(p_ephem, ep_ephem)
        assert load_field_episode(p_ephem).source_id_origin == "ephemeral"

        p_cert = tmp_path / "ep_cert.npz"
        save_field_episode(p_cert, ep_ephem, certify_archive_source=True)
        assert load_field_episode(p_cert).source_id_origin == "archive"

        # 5. Legacy raw tensor NPZ (missing __meta_utf8__), tampered tensor/metadata, and missing time_index/age
        p_raw = tmp_path / "legacy_raw.npz"
        np.savez(p_raw, cv_obs=ep_full.cv_obs.numpy(), y_band=ep_full.y_band.numpy())
        try:
            load_field_episode(p_raw)
            raise AssertionError("Expected ValueError on legacy raw tensor NPZ missing __meta_utf8__")
        except ValueError as exc:
            assert "__meta_utf8__" in str(exc)

        # Tampered tensor byte fails payload_sha256 check
        p_tamp = tmp_path / "tampered.npz"
        with np.load(p_single, allow_pickle=False) as orig_npz:
            tamp_arrays = {k: orig_npz[k].copy() for k in orig_npz.files}
        tamp_arrays["t_y_band"][0, 0, 0] += 1.0
        np.savez(p_tamp, **tamp_arrays)
        try:
            load_field_episode(p_tamp)
            raise AssertionError("Expected ValueError on tampered NPZ tensor payload")
        except ValueError as exc:
            assert "payload_sha256" in str(exc)

        # Tampered metadata fails payload_sha256 check
        p_tamp_meta = tmp_path / "tampered_meta.npz"
        with np.load(p_single, allow_pickle=False) as orig_npz:
            tamp_m = {k: orig_npz[k].copy() for k in orig_npz.files}
        m_obj = json.loads(tamp_m["__meta_utf8__"].tobytes().decode("utf-8"))
        m_obj["episode"]["source_id"] = "forged-source"
        tamp_m["__meta_utf8__"] = np.frombuffer(json.dumps(m_obj).encode("utf-8"), dtype=np.uint8).copy()
        np.savez(p_tamp_meta, **tamp_m)
        try:
            load_field_episode(p_tamp_meta)
            raise AssertionError("Expected ValueError on tampered NPZ metadata")
        except ValueError as exc:
            assert "payload_sha256" in str(exc)

        # Missing time_index refused on save (never zero-filled!), missing cv_age_steps preserved as None (never zero-filled!)
        ep_no_time = dataclasses.replace(ep_full, time_index=None)
        try:
            save_field_episode(tmp_path / "no_time.npz", ep_no_time)
            raise AssertionError("Expected ValueError saving episode without time_index")
        except ValueError as exc:
            assert "time_index" in str(exc)

        ep_no_age = dataclasses.replace(ep_full, cv_age_steps=None)
        p_no_age = tmp_path / "no_age.npz"
        save_field_episode(p_no_age, ep_no_age)
        assert load_field_episode(p_no_age).cv_age_steps is None
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_untraceable_prior_training_blocks_cross_call_and_persists_across_restart(tmp_path):
    """Issue #222: once an adapter promotes training from an episode lacking source_id or time_index,
    its snapshot must record untraceable prior training (not an empty trained_keys set mistaken for an
    untrained base model), blocking subsequent cross-call promotions across in-process calls, resumable
    restarts, and legacy checkpoints lacking the explicit flag, while rollback back to base restores
    clean state."""
    import dataclasses
    import hashlib
    import aio.field_adapt as fa_mod

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        b = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu").select_units([11])
        rec = FieldTelemetryRecorder(units="normalized", source_id="origin-1", unit_ids=["line11"])
        st = hflash.reset(b)
        obs68 = []
        for k in range(107):
            obs = hflash.observe(b, st, k, units="normalized")
            if k < 68:
                obs68.append({kk: vv.detach().clone() if torch.is_tensor(vv) else vv for kk, vv in obs.items()})
            a = torch.full((1, 1), 0.12 if (k % 26 < 13) else -0.12, dtype=torch.float32)
            rec.record(obs, a)
            st, _ = hflash.step(b, st, a.to(dtype=b.dtype), k, calm=True)
        ep_a = rec.build_episode()
        ep_b = ep_a.slice_time(0, 68)

        def _strip_prov(ep: FieldEpisode, *, drop_source: bool = True, drop_time: bool = True) -> FieldEpisode:
            return dataclasses.replace(
                ep.clone(),
                source_id=None if drop_source else ep.source_id,
                source_id_origin="unspecified" if drop_source else ep.source_id_origin,
                time_index=None if drop_time else ep.time_index,
                unit_ids=None,
                unit_ids_origin="unspecified",
                export_batch_id=None,
            )

        ep_a_num = _strip_prov(ep_a, drop_source=True, drop_time=True)
        ep_b_num = _strip_prov(ep_b, drop_source=True, drop_time=True)
        ep_a_notime = _strip_prov(ep_a, drop_source=False, drop_time=True)

        def _replay68(ctl_in) -> torch.Tensor:
            ctl_in.reset(PublicSpec(ncv=1, nmv=1, dt=1.0, units="normalized"))
            return torch.stack([ctl_in.act(o).detach().cpu() for o in obs68], dim=0)

        def _sd_digest(sd: dict[str, torch.Tensor]) -> str:
            h = hashlib.sha256()
            for k in sorted(sd.keys()):
                h.update(k.encode("utf-8"))
                h.update(sd[k].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            return h.hexdigest()

        def _make_net() -> AIOM2Net:
            torch.manual_seed(929)
            return AIOM2Net(
                d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12
            ).to(dev)

        def _make_learner() -> OnlineFieldLearner:
            return OnlineFieldLearner(_make_net(), rank=4, device=dev, amp=False)

        # 1. Exact #222 matrix at BOTH (2, 1) and default (12, 8) budgets:
        #    (numeric(a), numeric(b)), (numeric(a), b), (notime(a), b), and control (a, b).
        for ttt_s, pol_s in ((2, 1), (12, 8)):
            for tag, first_ep, second_ep, expect_reason, expect_anc in (
                ("num_num", ep_a_num, ep_b_num, "unverifiable:cross_call_provenance_unverified", 0),
                ("num_prov", ep_a_num, ep_b, "unverifiable:cross_call_provenance_unverified", 0),
                ("notime_prov", ep_a_notime, ep_b, "unverifiable:cross_call_provenance_unverified", 0),
                ("prov_prov", ep_a, ep_b, "unverifiable:holdout_seen_in_prior_training", 16),
            ):
                lrn = _make_learner()
                torch.manual_seed(855)
                r1 = lrn.adapt_from_episodes([first_ep], ttt_steps=ttt_s, policy_steps=pol_s)
                assert r1.promoted is True, f"{tag} ({ttt_s},{pol_s}): Call 1 should promote"
                acts_v1 = _replay68(lrn.export_deploy_bundle(merge=True, amp=False).controller)
                lora_v1 = _sd_digest(extract_field_lora_state(lrn.net))

                torch.manual_seed(856)
                r2 = lrn.adapt_from_episodes([second_ep], ttt_steps=ttt_s, policy_steps=pol_s)
                assert r2.promoted is False and r2.holdout_verified is False, f"{tag}: Call 2 must not promote"
                assert r2.reason == expect_reason, f"{tag}: got {r2.reason}"
                assert r2.val_ancestor_trained_samples == expect_anc
                if tag != "prov_prov":
                    assert r2.cross_call_provenance_verified is False
                    assert lrn.extract_provenance_state()["has_untraceable_training"] is True
                else:
                    assert r2.cross_call_provenance_verified is True
                # Candidate still trained, live deployed policy untouched (0.0 diff)!
                assert _sd_digest(lrn.last_candidate_lora) != lora_v1
                assert _sd_digest(extract_field_lora_state(lrn.net)) == lora_v1
                assert float((_replay68(lrn.export_deploy_bundle(merge=True, amp=False).controller) - acts_v1).abs().max().item()) == 0.0

        # 2. Resumable bytes restart preserves has_untraceable_training; rollback back to v0 clears it!
        lrn_p = _make_learner()
        torch.manual_seed(855)
        r_p1 = lrn_p.adapt_from_episodes([ep_a_num], ttt_steps=2, policy_steps=1)
        assert r_p1.promoted is True
        blob = lrn_p.export_resumable_bytes()

        lrn_re = OnlineFieldLearner.from_resumable_bytes(_make_net(), blob, rank=4, device=dev, amp=False)
        torch.manual_seed(856)
        r_re2 = lrn_re.adapt_from_episodes([ep_b], ttt_steps=2, policy_steps=1)
        assert r_re2.promoted is False and r_re2.cross_call_provenance_verified is False
        assert r_re2.reason == "unverifiable:cross_call_provenance_unverified"

        # Rollback back to v0 base weights clears untraceable flag so clean ep_b can promote again
        assert lrn_re.verify_or_rollback(1.0, 2.0, expected_version=r_p1.adapter_version, expected_publish_id=r_p1.publish_id) is False
        assert lrn_re.extract_provenance_state()["has_untraceable_training"] is False
        torch.manual_seed(856)
        r_rb = lrn_re.adapt_from_episodes([ep_b], ttt_steps=2, policy_steps=1)
        assert r_rb.promoted is True and r_rb.cross_call_provenance_verified is True

        # 3. Simulated legacy checkpoints (missing `has_untraceable_training`, empty `trained_keys`, non-zero LoRA) fail safe!
        leg_prov = dict(lrn_p.extract_provenance_state())
        leg_prov.pop("has_untraceable_training", None)
        leg_prov.pop("prev_has_untraceable_training", None)
        assert len(leg_prov["safe_trained_keys"]) == 0
        lrn_leg_p = _make_learner()
        load_field_lora_state(lrn_leg_p.net, extract_field_lora_state(lrn_p.net))
        lrn_leg_p.load_provenance_state(leg_prov)
        assert lrn_leg_p.extract_provenance_state()["has_untraceable_training"] is True
        torch.manual_seed(856)
        r_leg_p = lrn_leg_p.adapt_from_episodes([ep_b], ttt_steps=2, policy_steps=1)
        assert r_leg_p.promoted is False and r_leg_p.cross_call_provenance_verified is False
        assert r_leg_p.reason == "unverifiable:cross_call_provenance_unverified"

        leg_res = dict(lrn_p.export_resumable_state())
        leg_res.pop("has_untraceable_training", None)
        if leg_res.get("parent") is not None:
            leg_res["parent"] = {k: v for k, v in leg_res["parent"].items() if k != "has_untraceable_training"}
        leg_res["bundle_digest"] = fa_mod._resumable_bundle_digest(leg_res)
        lrn_leg_r = _make_learner()
        lrn_leg_r.load_resumable_state(leg_res)
        assert lrn_leg_r.extract_provenance_state()["has_untraceable_training"] is True
        torch.manual_seed(856)
        r_leg_r = lrn_leg_r.adapt_from_episodes([ep_b], ttt_steps=2, policy_steps=1)
        assert r_leg_r.promoted is False and r_leg_r.cross_call_provenance_verified is False
        assert r_leg_r.reason == "unverifiable:cross_call_provenance_unverified"
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_unified_unit_id_resolution_across_recorder_direct_npz_and_legacy(tmp_path):
    """Issue #223: FieldTelemetryRecorder(unit_ids=None) and direct FieldEpisode(unit_ids=None) must
    resolve to the exact same canonical auto-slot unit key across direct calls, NPZ archive I/O, and
    resumable restarts; real caller unit names (including literal 'origin-1:u0' or 'u0') must never
    be stripped or collide with auto-slots; mixing auto-slots and explicit caller IDs or multi-unit
    auto-slots across calls must fail safe; legacy unprefixed provenance snapshots must fail safe."""
    import dataclasses
    import hashlib
    import aio.field_adapt as fa_mod

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        b1 = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu").select_units([11])
        rec = FieldTelemetryRecorder(units="normalized", source_id="origin-1")
        st = hflash.reset(b1)
        obs68 = []
        for k in range(107):
            obs = hflash.observe(b1, st, k, units="normalized")
            if k < 68:
                obs68.append({kk: vv.detach().clone() if torch.is_tensor(vv) else vv for kk, vv in obs.items()})
            a = torch.full((1, 1), 0.12 if (k % 26 < 13) else -0.12, dtype=torch.float32)
            rec.record(obs, a)
            st, _ = hflash.step(b1, st, a.to(dtype=b1.dtype), k, calm=True)
        ep_rec_a = rec.build_episode()
        ep_rec_b = ep_rec_a.slice_time(0, 68)
        assert ep_rec_a.unit_ids is None and ep_rec_a.unit_ids_origin == "auto"
        assert ep_rec_b.unit_ids is None and ep_rec_b.unit_ids_origin == "auto"

        def _direct_copy(ep: FieldEpisode, *, unit_ids=None) -> FieldEpisode:
            tensor_kwargs = {
                f_name: (getattr(ep, f_name).clone() if torch.is_tensor(getattr(ep, f_name)) else None)
                for f_name in fa_mod._FIELD_EPISODE_TENSOR_FIELDS
            }
            return FieldEpisode(
                **tensor_kwargs,
                units=ep.units,
                source_id=ep.source_id,
                source_id_origin="caller",
                unit_ids=unit_ids,
                scale_mode=ep.scale_mode,
                scale_verifiable=ep.scale_verifiable,
            )

        ep_dir_a = _direct_copy(ep_rec_a)
        ep_dir_b = _direct_copy(ep_rec_b)
        assert ep_dir_a.unit_ids is None and ep_dir_a.unit_ids_origin == "unspecified"

        # Archive round-trip versions for both recorder & direct episodes
        p_ra, p_rb = tmp_path / "rec_a.npz", tmp_path / "rec_b.npz"
        p_da, p_db = tmp_path / "dir_a.npz", tmp_path / "dir_b.npz"
        save_field_episode(p_ra, ep_rec_a)
        save_field_episode(p_rb, ep_rec_b)
        save_field_episode(p_da, ep_dir_a)
        save_field_episode(p_db, ep_dir_b)
        npz_ra, npz_rb = load_field_episode(p_ra), load_field_episode(p_rb)
        npz_da, npz_db = load_field_episode(p_da), load_field_episode(p_db)
        assert npz_ra.unit_ids is None and npz_da.unit_ids is None

        def _replay68(ctl_in) -> torch.Tensor:
            ctl_in.reset(PublicSpec(ncv=1, nmv=1, dt=1.0, units="normalized"))
            return torch.stack([ctl_in.act(o).detach().cpu() for o in obs68], dim=0)

        def _make_net() -> AIOM2Net:
            torch.manual_seed(929)
            return AIOM2Net(
                d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12
            ).to(dev)

        def _make_learner() -> OnlineFieldLearner:
            return OnlineFieldLearner(_make_net(), rank=4, device=dev, amp=False)

        # 1. Exact #223 4-way matrix (a->dir(b), dir(a)->b, dir(a)->dir(b), a->b) at (2, 1) and (12, 8) steps,
        #    plus NPZ archive round-trip AND resumable-bytes restart!
        combos = (
            ("rec->dir", ep_rec_a, ep_dir_b),
            ("dir->rec", ep_dir_a, ep_rec_b),
            ("dir->dir", ep_dir_a, ep_dir_b),
            ("rec->rec", ep_rec_a, ep_rec_b),
            ("npz_rec->npz_dir", npz_ra, npz_db),
            ("npz_dir->npz_rec", npz_da, npz_rb),
        )
        for ttt_s, pol_s in ((2, 1), (12, 8)):
            for tag, first_ep, second_ep in combos:
                if (ttt_s, pol_s) == (12, 8) and tag.startswith("npz_"):
                    continue
                lrn = _make_learner()
                torch.manual_seed(855)
                r1 = lrn.adapt_from_episodes([first_ep], ttt_steps=ttt_s, policy_steps=pol_s)
                assert r1.promoted is True, f"{tag}: Call 1 should promote"
                acts_v1 = _replay68(lrn.export_deploy_bundle(merge=True, amp=False).controller)

                # In-process Call 2
                torch.manual_seed(856)
                r2 = lrn.adapt_from_episodes([second_ep], ttt_steps=ttt_s, policy_steps=pol_s)
                assert r2.promoted is False and r2.holdout_verified is False, f"{tag}: Call 2 must block"
                assert r2.cross_call_provenance_verified is True
                assert r2.val_ancestor_trained_samples == 16 and r2.val_response_pairs == 0 and r2.val_unique_samples == 0
                assert r2.reason == "unverifiable:holdout_seen_in_prior_training"
                assert float((_replay68(lrn.export_deploy_bundle(merge=True, amp=False).controller) - acts_v1).abs().max().item()) == 0.0

        # Restart round-trip for rec->dir
        lrn_rst = _make_learner()
        torch.manual_seed(855)
        assert lrn_rst.adapt_from_episodes([ep_rec_a], ttt_steps=2, policy_steps=1).promoted is True
        lrn_rst2 = OnlineFieldLearner.from_resumable_bytes(
            _make_net(), lrn_rst.export_resumable_bytes(), rank=4, device=dev, amp=False
        )
        torch.manual_seed(856)
        r_rst2 = lrn_rst2.adapt_from_episodes([ep_dir_b], ttt_steps=2, policy_steps=1)
        assert r_rst2.promoted is False and r_rst2.val_ancestor_trained_samples == 16
        assert r_rst2.reason == "unverifiable:holdout_seen_in_prior_training"

        # 2. Real caller unit literally named "origin-1:u0" or "u0" is NEVER stripped or collided with auto-slot!
        ep_lit_colon_a = _direct_copy(ep_rec_a, unit_ids=("origin-1:u0",))
        ep_lit_u0_b = _direct_copy(ep_rec_b, unit_ids=("u0",))
        assert ep_lit_colon_a.unit_ids_origin == "caller" and ep_lit_u0_b.unit_ids_origin == "caller"
        assert fa_mod._resolve_canonical_unit_keys(ep_lit_colon_a) == ("__id__:origin-1:u0",)
        assert fa_mod._resolve_canonical_unit_keys(ep_lit_u0_b) == ("__id__:u0",)
        assert fa_mod._resolve_canonical_unit_keys(ep_rec_a) == ("__slot__:0",)

        # Distinct explicit caller units ("origin-1:u0" vs "u0") on same source stay distinct (zero stripping!)
        lrn_lit = _make_learner()
        torch.manual_seed(855)
        assert lrn_lit.adapt_from_episodes([ep_lit_colon_a], ttt_steps=2, policy_steps=1).promoted is True
        torch.manual_seed(856)
        r_lit2 = lrn_lit.adapt_from_episodes([ep_lit_u0_b], ttt_steps=2, policy_steps=1)
        assert r_lit2.cross_call_provenance_verified is True and r_lit2.val_ancestor_trained_samples == 0
        assert r_lit2.promoted is True

        # Mixing auto-slot (Call 1) and explicit caller ID (Call 2) on same source_id MUST fail safe!
        lrn_mix = _make_learner()
        torch.manual_seed(855)
        assert lrn_mix.adapt_from_episodes([ep_rec_a], ttt_steps=2, policy_steps=1).promoted is True
        torch.manual_seed(856)
        r_mix = lrn_mix.adapt_from_episodes([ep_lit_u0_b], ttt_steps=2, policy_steps=1)
        assert r_mix.promoted is False and r_mix.cross_call_provenance_verified is False
        assert r_mix.reason == "unverifiable:cross_call_provenance_unverified"

        # 3. Multi-unit (B=2) auto-slot cross-call on same source fails safe; explicit unit_ids works!
        b2 = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu").select_units([11, 14])
        rec2_auto = FieldTelemetryRecorder(units="normalized", source_id="origin-2u")
        rec2_named = FieldTelemetryRecorder(units="normalized", source_id="origin-2u-named", unit_ids=["uA", "uB"])
        st2 = hflash.reset(b2)
        for k in range(107):
            obs2 = hflash.observe(b2, st2, k, units="normalized")
            a2 = torch.full((2, 1), 0.12 if (k % 26 < 13) else -0.12, dtype=torch.float32)
            rec2_auto.record(obs2, a2)
            rec2_named.record(obs2, a2)
            st2, _ = hflash.step(b2, st2, a2.to(dtype=b2.dtype), k, calm=True)
        ep2_auto_a = rec2_auto.build_episode()
        ep2_auto_b = ep2_auto_a.slice_time(0, 68)
        ep2_named_a = rec2_named.build_episode()
        ep2_named_b = ep2_named_a.slice_time(0, 68)

        lrn_2a = _make_learner()
        torch.manual_seed(855)
        assert lrn_2a.adapt_from_episodes([ep2_auto_a], ttt_steps=2, policy_steps=1).promoted is True
        torch.manual_seed(856)
        r_2a2 = lrn_2a.adapt_from_episodes([ep2_auto_b], ttt_steps=2, policy_steps=1)
        assert r_2a2.promoted is False and r_2a2.cross_call_provenance_verified is False
        assert r_2a2.reason == "unverifiable:cross_call_provenance_unverified"

        lrn_2n = _make_learner()
        torch.manual_seed(855)
        assert lrn_2n.adapt_from_episodes([ep2_named_a], ttt_steps=2, policy_steps=1).promoted is True
        torch.manual_seed(856)
        r_2n2 = lrn_2n.adapt_from_episodes([ep2_named_b], ttt_steps=2, policy_steps=1)
        assert r_2n2.promoted is False and r_2n2.cross_call_provenance_verified is True
        assert r_2n2.val_ancestor_trained_samples == 32 and r_2n2.val_unique_samples == 0
        assert r_2n2.reason == "unverifiable:holdout_seen_in_prior_training"

        # 4. Legacy snapshot with unprefixed mixed keys ("origin-1:u0" / "u0") trains candidate but blocks promotion!
        lrn_leg = _make_learner()
        torch.manual_seed(855)
        assert lrn_leg.adapt_from_episodes([ep_rec_a], ttt_steps=2, policy_steps=1).promoted is True
        leg_state = dict(lrn_leg.export_resumable_state())
        leg_state["trained_keys"] = [(s, "origin-1:u0", t) for s, _, t in leg_state["trained_keys"]]
        leg_state["bundle_digest"] = fa_mod._resumable_bundle_digest(leg_state)

        lrn_leg_re = _make_learner()
        lrn_leg_re.load_resumable_state(leg_state)
        lora_before_leg = hashlib.sha256(
            b"".join(
                v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                for _, v in sorted(extract_field_lora_state(lrn_leg_re.net).items())
            )
        ).hexdigest()
        torch.manual_seed(856)
        r_leg2 = lrn_leg_re.adapt_from_episodes([ep_dir_b], ttt_steps=2, policy_steps=1)
        assert r_leg2.promoted is False and r_leg2.cross_call_provenance_verified is False
        assert r_leg2.reason == "unverifiable:cross_call_provenance_unverified"
        lora_after_leg = hashlib.sha256(
            b"".join(
                v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                for _, v in sorted(extract_field_lora_state(lrn_leg_re.net).items())
            )
        ).hexdigest()
        assert lora_after_leg == lora_before_leg
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_gap_sample_key_identity_fractional_age_and_legacy_reuse_flag(tmp_path):
    """Issue #224: recording gaps must never fabricate phantom `seen_val_sample_keys` via `t0 + rel_idx`;
    sample identity must derive directly from `time_index[tf] - age` (preserving fractional ages across
    restarts without pre-shift rounding), and legacy v1 `seen_val_sample_keys` without exact timestamp
    versioning must explicitly flag `val_reused_samples_verified=False`."""
    import aio.field_adapt as fa_mod

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        b = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu").select_units([11])

        def _make_net() -> AIOM2Net:
            torch.manual_seed(929)
            return AIOM2Net(
                d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12
            ).to(dev)

        def _make_learner() -> OnlineFieldLearner:
            return OnlineFieldLearner(_make_net(), rank=4, device=dev, amp=False)

        # 1. Exact #224 gap matrix: gap=100, gap=10, gap=0
        for gap in (100, 10, 0):
            rec_a = FieldTelemetryRecorder(units="normalized", source_id="source-7", unit_ids=["unit-11"])
            rec_z = FieldTelemetryRecorder(units="normalized", source_id="source-7", unit_ids=["unit-11"])
            st = hflash.reset(b)
            for t in range(107 + gap):
                obs = hflash.observe(b, st, t, units="normalized")
                u = torch.full((1, 1), 0.12 if (t % 26 < 13) else -0.12, dtype=torch.float32)
                if t < 84 or t >= 84 + gap:
                    rec_a.record(obs, u, step_index=t)
                if t >= gap + 39:
                    rec_z.record(obs, u, step_index=t)
                st, _ = hflash.step(b, st, u.to(dtype=b.dtype), t, calm=True)

            p_a = tmp_path / f"gap{gap}_a.npz"
            p_z = tmp_path / f"gap{gap}_z.npz"
            save_field_episode(p_a, rec_a.build_episode())
            save_field_episode(p_z, rec_z.build_episode())
            ep_a = load_field_episode(p_a)
            ep_z = load_field_episode(p_z)

            lrn = _make_learner()
            torch.manual_seed(855)
            r1 = lrn.adapt_from_episodes([ep_a], ttt_steps=2, policy_steps=1)
            keys1 = lrn.extract_provenance_state()["seen_val_sample_keys"]
            ts1 = sorted(k[-1] for k in keys1)
            assert r1.promoted is True and r1.val_reused_samples == 0 and r1.val_reused_samples_verified is True
            if gap > 0:
                expected_ts1 = [81, 82, 83] + list(range(85 + gap, 107 + gap))
                assert r1.val_unique_samples == 25 and ts1 == expected_ts1
                # No phantom gap timestamps were ever registered!
                assert all(not (84 <= ts < 84 + gap) for ts in ts1)
            else:
                assert r1.val_unique_samples == 26 and ts1 == list(range(81, 107))

            torch.manual_seed(856)
            r2 = lrn.adapt_from_episodes([ep_z], ttt_steps=2, policy_steps=1)
            keys2 = lrn.extract_provenance_state()["seen_val_sample_keys"]
            assert r2.val_unique_samples == 16
            assert r2.val_reused_samples == 16, f"gap={gap}: expected 16 reused samples, got {r2.val_reused_samples}"
            assert r2.val_reused_samples_verified is True
            assert len(keys2) == len(keys1), f"gap={gap}: union grew from {len(keys1)} to {len(keys2)}"

        # 2. Fractional sample age (0.3 steps = 600ms / 2.0s) across a gapped physical recording:
        #    preserves exact fractional timestamps (e.g. 583.7) across NPZ & resumable restarts without
        #    colliding with zero-age samples (584)!
        rec_f1 = FieldTelemetryRecorder(units="physical", source_id="frac-src", unit_ids=["unit-11"])
        rec_f0 = FieldTelemetryRecorder(units="physical", source_id="frac-src", unit_ids=["unit-11"])
        st_f = hflash.reset(b)
        step_nums = list(range(500, 560)) + list(range(600, 650))  # 110 steps with 40-step gap [560..599]
        for idx, orig_k in enumerate(step_nums):
            obs = dict(hflash.observe(b, st_f, idx, units="physical"))
            obs["dt"] = torch.tensor([2.0], dtype=torch.float32)
            obs_frac = dict(obs)
            obs_frac["cv_age"] = torch.full_like(obs["cv_age"], 0.6)  # 0.3 steps
            obs_zero = dict(obs)
            obs_zero["cv_age"] = torch.zeros_like(obs["cv_age"])
            u = torch.full((1, 1), 0.12 if (idx % 26 < 13) else -0.12, dtype=torch.float32)
            rec_f1.record(obs_frac, u, step_index=orig_k)
            rec_f0.record(obs_zero, u, step_index=orig_k)
            st_f, _ = hflash.step(b, st_f, u.to(dtype=b.dtype), idx, calm=True)

        p_f1 = tmp_path / "frac_03.npz"
        p_f0 = tmp_path / "frac_00.npz"
        save_field_episode(p_f1, rec_f1.build_episode())
        save_field_episode(p_f0, rec_f0.build_episode())
        ep_f1 = load_field_episode(p_f1)
        ep_f0 = load_field_episode(p_f0)

        lrn_f = _make_learner()
        torch.manual_seed(855)
        rf1 = lrn_f.adapt_from_episodes([ep_f1], ttt_steps=2, policy_steps=1)
        assert rf1.promoted is True and rf1.val_unique_samples > 0
        f_keys = lrn_f.extract_provenance_state()["seen_val_sample_keys"]
        assert all(isinstance(k[-1], float) and abs((k[-1] % 1.0) - 0.7) < 1e-4 for k in f_keys)

        # Round-trip fractional keys through resumable bytes AND verify zero collision with integer 0-age timestamps
        lrn_f_re = OnlineFieldLearner.from_resumable_bytes(
            _make_net(), lrn_f.export_resumable_bytes(), rank=4, device=dev, amp=False
        )
        assert lrn_f_re.extract_provenance_state()["seen_val_sample_keys"] == f_keys
        # Re-evaluating tail [600..649] with same 0.3 age detects all reused fractional keys;
        # zero-age timestamps (integers) remain distinct from fractional .7 timestamps!
        tail_f1 = ep_f1.slice_time(42, 110)
        tail_f0 = ep_f0.slice_time(42, 110)
        torch.manual_seed(856)
        rf_same = lrn_f_re.adapt_from_episodes([tail_f1], ttt_steps=2, policy_steps=1)
        assert rf_same.val_reused_samples == rf_same.val_unique_samples and rf_same.val_reused_samples > 0
        torch.manual_seed(856)
        rf_zero = lrn_f_re.adapt_from_episodes([tail_f0], ttt_steps=2, policy_steps=1)
        assert rf_zero.val_reused_samples == 0

        # 3. Legacy v1 seen_val_sample_keys (missing `seen_val_sample_keys_version: 2`) explicitly marks
        #    `val_reused_samples_verified=False` across both load_provenance_state & load_resumable_state!
        leg_prov = dict(lrn_f.extract_provenance_state())
        leg_prov.pop("seen_val_sample_keys_version", None)
        lrn_lp = _make_learner()
        load_field_lora_state(lrn_lp.net, extract_field_lora_state(lrn_f.net))
        lrn_lp.load_provenance_state(leg_prov)
        r_lp = lrn_lp.adapt_from_episodes([tail_f1], ttt_steps=1, policy_steps=1)
        assert r_lp.val_reused_samples_verified is False

        leg_res = dict(lrn_f.export_resumable_state())
        leg_res.pop("seen_val_sample_keys_version", None)
        leg_res["bundle_digest"] = fa_mod._resumable_bundle_digest(leg_res)
        lrn_lr = _make_learner()
        lrn_lr.load_resumable_state(leg_res)
        r_lr = lrn_lr.adapt_from_episodes([tail_f1], ttt_steps=1, policy_steps=1)
        assert r_lr.val_reused_samples_verified is False
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_per_unit_holdout_dedup_order_invariance_and_conflict_rejection(tmp_path):
    """Issue #225: holdout validation selection must deduplicate per `(source_id, canonical_unit_key)`
    regardless of batch ordering, reversal, or splitting across files; unit counts, response pairs,
    unique samples, and holdout TTT loss must stay invariant across all 7 grouping permutations,
    standalone batched vs split inputs must agree, and conflicting duplicate holdout records must be
    flagged and rejected."""
    import dataclasses

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        b = hflash.build(64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu").select_units([11, 14])
        st = hflash.reset(b)
        rec = FieldTelemetryRecorder(units="normalized", source_id="source-7", unit_ids=["unit11", "unit14"])
        for t in range(107):
            obs = hflash.observe(b, st, t, units="normalized")
            u = torch.full((2, 1), 0.12 if (t % 26 < 13) else -0.12, dtype=torch.float32)
            rec.record(obs, u)
            st, _ = hflash.step(b, st, u.to(dtype=b.dtype), t, calm=True)

        def _export(name: str, ep: FieldEpisode) -> FieldEpisode:
            p = tmp_path / f"{name}.npz"
            save_field_episode(p, ep)
            return load_field_episode(p)

        base = _export("base", rec.build_episode())

        def _tail(name: str, ids: list[int]) -> FieldEpisode:
            return _export(name, base.slice_time(80, 107).select_units(ids))

        ab = _tail("ab", [0, 1])
        ba = _tail("ba", [1, 0])
        a = _tail("a", [0])
        z = _tail("z", [1])

        def _make_learner() -> OnlineFieldLearner:
            torch.manual_seed(929)
            net = AIOM2Net(
                d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12
            ).to(dev)
            return OnlineFieldLearner(net, rank=4, device=dev, amp=False)

        # 1. Exact #225 7-case table + reversed input order [ba, base]: ALL 8 MUST be 100% invariant!
        ref_tuple = None
        cases = [
            ("base_only", [base]),
            ("base_ab", [base, ab]),
            ("base_ba", [base, ba]),
            ("base_a", [base, a]),
            ("base_z", [base, z]),
            ("base_a_z", [base, a, z]),
            ("base_all", [base, ab, ba, a, z]),
            ("ba_before_base", [ba, base]),
        ]
        for tag, eps_in in cases:
            m = _make_learner()
            torch.manual_seed(855)
            r = m.adapt_from_episodes(eps_in, ttt_steps=2, policy_steps=1)
            n_seen = len(m.extract_provenance_state()["seen_val_sample_keys"])
            cur = (
                r.promoted,
                r.val_active_units,
                r.val_covered_units,
                r.val_response_pairs,
                r.val_unique_samples,
                r.val_ttt_before,
                r.val_ttt_after,
                n_seen,
            )
            assert r.promoted is True, f"{tag}: expected promotion"
            assert r.val_active_units == 2 and r.val_covered_units == 2, f"{tag}: {cur}"
            assert r.val_response_pairs == 120 and r.val_unique_samples == 52 and n_seen == 52, f"{tag}: {cur}"
            assert len(r.val_conflicting_records) == 0
            if ref_tuple is None:
                ref_tuple = cur
            else:
                assert cur == ref_tuple, f"{tag}: drifted from baseline {ref_tuple} -> {cur}"

        # 2. Standalone full episodes: batched [full_ab] vs reversed [full_ba] vs split [full_a, full_z]
        full_ba = _export("full_ba", base.select_units([1, 0]))
        full_a = _export("full_a", base.select_units([0]))
        full_z = _export("full_z", base.select_units([1]))
        standalone_metrics = []
        for tag, eps_in in (("full_ab", [base]), ("full_ba", [full_ba]), ("full_a_z", [full_a, full_z])):
            m_s = _make_learner()
            torch.manual_seed(855)
            r_s = m_s.adapt_from_episodes(eps_in, ttt_steps=0, policy_steps=0)
            n_seen_s = len(m_s.extract_provenance_state()["seen_val_sample_keys"])
            assert r_s.val_active_units == 2 and r_s.val_covered_units == 2
            assert r_s.val_response_pairs == 120 and r_s.val_unique_samples == 52 and n_seen_s == 52
            standalone_metrics.append((tag, r_s.val_ttt_before, r_s.val_ttt_after))
        # Zero-step before/after loss matches across batched, reversed, and split single-unit inputs!
        assert abs(standalone_metrics[0][1] - standalone_metrics[1][1]) <= 1e-4
        assert abs(standalone_metrics[0][1] - standalone_metrics[2][1]) <= 1e-4

        # 3. Conflicting duplicate holdout record for same (source_id, unit_id, timestamp) MUST be rejected!
        a_conflict = a.clone()
        a_conflict.y_band[0, 5, 0] += 0.75
        m_conf = _make_learner()
        torch.manual_seed(855)
        r_conf = m_conf.adapt_from_episodes([base, a_conflict], ttt_steps=2, policy_steps=1)
        assert r_conf.promoted is False and r_conf.holdout_verified is False
        assert r_conf.reason == "unverifiable:conflicting_holdout_records"
        assert len(r_conf.val_conflicting_records) == 1
        assert r_conf.val_conflicting_records[0]["unit_key"] == "__id__:unit11"
        assert r_conf.val_conflicting_records[0]["timestamp"] == 85

        # 4. Duplicate explicit unit_ids inside a single episode with conflicting values MUST also be rejected!
        dup_single = dataclasses.replace(base.clone(), unit_ids=("unit11", "unit11"))
        m_dup = _make_learner()
        torch.manual_seed(855)
        r_dup = m_dup.adapt_from_episodes([dup_single], ttt_steps=2, policy_steps=1)
        assert r_dup.promoted is False and r_dup.holdout_verified is False
        assert r_dup.reason == "unverifiable:conflicting_holdout_records"
        assert len(r_dup.val_conflicting_records) >= 1
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_normalized_scale_jump_segmentation_conversion_and_unverifiable_scale(tmp_path):
    """Issue #232: normalized telemetry must detect per-channel scale changes from unclamped raw `cv_tol`
    (never relying on clamped `band_over_tol`), matching physical per-channel segmentation without breaking
    unchanged channels; opt-in `constant_physical_tol=True` must recover exact anchor-scaled deltas across
    scale jumps; pure target shifts must remain unbroken; slow cumulative scale drift & saturated `cv_tol`
    must break per-channel; and normalized streams with no observable scale/tol/version cue must be flagged
    `unverifiable:unverifiable_coordinate_scale`."""
    from hflash.bench.suites import build_suite_batches

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        (b,) = build_suite_batches("synth-12x5", n_units=32, n_windows=1, device="cpu")
        q = b.select_units([22])
        u = torch.zeros(1, q.nmv, dtype=torch.float32)
        st = hflash.reset(q)
        rec_n = FieldTelemetryRecorder(units="normalized", source_id="s-dual", unit_ids=["a"])
        rec_p = FieldTelemetryRecorder(units="physical", source_id="s-dual", unit_ids=["a"])
        rec_n_conv = FieldTelemetryRecorder(
            units="normalized", source_id="s-dual", unit_ids=["a"], constant_physical_tol=True
        )
        raw_y, raw_band = [], []
        for k in range(65):
            o_n = hflash.observe(q, st, k, units="normalized")
            o_p = hflash.observe(q, st, k, units="physical")
            raw_y.append(o_p["cv_value"].clone())
            raw_band.append(o_p["cv_band"].clone())
            rec_n.record(o_n, u, step_index=k)
            rec_p.record(o_p, u, step_index=k)
            rec_n_conv.record(o_n, u, step_index=k)
            st, out = hflash.step(q, st, u.to(dtype=q.dtype), k)
            assert not (out.trip | out.fail).any()

        ep_n = rec_n.build_episode()
        ep_p = rec_p.build_episode()
        ep_n_conv = rec_n_conv.build_episode()
        band = torch.stack(raw_band, dim=1)
        y_phys = torch.stack(raw_y, dim=1)
        c = int((band[0, 46] / band[0, 45].clamp_min(1e-9)).argmax().item())

        # 1. Exact #232 dual replay: normalized & physical segment identically per channel (no whole-plant cut!)
        assert ep_n.seg_id is not None and ep_p.seg_id is not None
        assert torch.equal(ep_n.seg_id, ep_p.seg_id)
        assert int(ep_n.seg_id[0, 45, c].item()) == 0 and int(ep_n.seg_id[0, 46, c].item()) == 1
        # Unchanged channels stay in segment 0 across the entire 65-step horizon
        unchanged_ch = [ci for ci in range(band.shape[2]) if ci != c and float((band[0, :, ci] - band[0, 0, ci]).abs().max().item()) < 1e-6]
        assert len(unchanged_ch) > 0
        for ci in unchanged_ch:
            assert int(ep_n.seg_id[0, -1, ci].item()) == 0

        class _Probe:
            HORIZONS = (1, 4, 16)

            def __init__(self, shape):
                self.x = torch.zeros((*shape, 3), requires_grad=True)

            def __call__(self, *args):
                return self.x

        h_n = _Probe(ep_n.cm.shape)
        h_p = _Probe(ep_p.cm.shape)
        v_n = OnlineFieldLearner._compute_ttt_loss_audit(
            None, ep_n, h_n.x, None, None, 0, 65, require_fresh_response=True, controlled_only=True, ttt_head=h_n
        )
        v_p = OnlineFieldLearner._compute_ttt_loss_audit(
            None, ep_p, h_p.x, None, None, 0, 65, require_fresh_response=True, controlled_only=True, ttt_head=h_p
        )
        g_n_45 = float(torch.autograd.grad(v_n["loss"], h_n.x)[0][0, 45, c, 0].item())
        g_p_45 = float(torch.autograd.grad(v_p["loss"], h_p.x)[0][0, 45, c, 0].item())
        assert g_n_45 == 0.0 and g_p_45 == 0.0
        assert v_n["horizon_valid_cnt"] == v_p["horizon_valid_cnt"]
        assert v_n["unique_samples"] == v_p["unique_samples"]
        assert abs(float(v_n["loss"].item()) - float(v_p["loss"].item())) < 1e-5

        # 2. Opt-in `constant_physical_tol=True` recovers exact step-45 & step-46 anchor-scaled deltas + NPZ round-trip!
        assert ep_n_conv.coord_scale is not None and ep_n_conv.coord_offset is not None and ep_n_conv.seg_id is not None
        assert int(ep_n_conv.seg_id[0, 46, c].item()) == 0
        y_lvl_conv = ep_n_conv.y_band * ep_n_conv.coord_scale + ep_n_conv.coord_offset
        dy_45_conv = float(((y_lvl_conv[0, 46, c] - y_lvl_conv[0, 45, c]) / ep_n_conv.coord_scale[0, 45, c]).item())
        dy_45_true = float(((y_phys[0, 46, c] - y_phys[0, 45, c]) / band[0, 45, c]).item())
        assert dy_45_true > 0.0 and abs(dy_45_conv - dy_45_true) < 1e-5
        dy_46_conv = float(((y_lvl_conv[0, 47, c] - y_lvl_conv[0, 46, c]) / ep_n_conv.coord_scale[0, 46, c]).item())
        dy_46_true = float(((y_phys[0, 47, c] - y_phys[0, 46, c]) / band[0, 46, c]).item())
        assert abs(dy_46_conv - dy_46_true) < 1e-5

        p_conv = tmp_path / "conv.npz"
        save_field_episode(p_conv, ep_n_conv)
        ep_n_conv_ld = load_field_episode(p_conv)
        assert ep_n_conv_ld.coord_scale is not None and torch.equal(ep_n_conv_ld.coord_scale, ep_n_conv.coord_scale)
        assert ep_n_conv_ld.scale_verifiable is True

        # 3. Synthetic checks: pure target shift (unbroken), slow cumulative scale drift + saturated band_over_tol > 200
        #    (per-channel break only), and missing cv_tol / scale / version (unverifiable_coordinate_scale)!
        st0 = hflash.reset(q)
        o_n0 = hflash.observe(q, st0, 0, units="normalized")
        o_p0 = hflash.observe(q, st0, 0, units="physical")
        ncv = int(o_p0["cv_value"].shape[-1])
        active_chs = [i for i in range(ncv) if float(o_n0["cv_mask"][0, i].item()) > 0.5]
        assert len(active_chs) >= 2
        ch_drift, ch_keep = active_chs[0], active_chs[1]

        rec_tgt_n = FieldTelemetryRecorder(units="normalized", source_id="s-tgt", unit_ids=["a"])
        rec_tgt_p = FieldTelemetryRecorder(units="physical", source_id="s-tgt", unit_ids=["a"])
        rec_drift_n = FieldTelemetryRecorder(units="normalized", band_rtol=1e-5, source_id="s-drf", unit_ids=["a"])
        rec_drift_p = FieldTelemetryRecorder(units="physical", band_rtol=1e-5, source_id="s-drf", unit_ids=["a"])
        rec_sat_n = FieldTelemetryRecorder(units="normalized", band_rtol=1e-5, source_id="s-sat", unit_ids=["a"])
        rec_ver_n = FieldTelemetryRecorder(units="normalized", source_id="s-ver", unit_ids=["a"])
        rec_unv_n = FieldTelemetryRecorder(units="normalized", source_id="s-unv", unit_ids=["a"])

        prev_tgt_val = 0.0
        for k in range(70):
            y_k = 0.5 + 0.01 * float(k)
            tgt_k = 0.4 if k < 35 else 1.2
            s_fixed = 0.5
            # Pure target shift (scale fixed)
            on_t = {kk: (vv.clone() if torch.is_tensor(vv) else vv) for kk, vv in o_n0.items()}
            op_t = {kk: (vv.clone() if torch.is_tensor(vv) else vv) for kk, vv in o_p0.items()}
            on_t["cv_value"][0, ch_drift] = (y_k - tgt_k) / s_fixed
            on_t["cv_prev_target"][0, ch_drift] = (prev_tgt_val - tgt_k) / s_fixed if k > 0 else 0.0
            on_t["cv_tol"][0, ch_drift] = 0.1 / s_fixed
            op_t["cv_value"][0, ch_drift] = y_k
            op_t["cv_target"][0, ch_drift] = tgt_k
            op_t["cv_prev_target"][0, ch_drift] = prev_tgt_val if k > 0 else tgt_k
            op_t["cv_band"][0, ch_drift] = s_fixed
            op_t["cv_tol"][0, ch_drift] = 0.1
            rec_tgt_n.record(on_t, u, step_index=k)
            rec_tgt_p.record(op_t, u, step_index=k)
            prev_tgt_val = tgt_k

            # Slow cumulative scale drift on ch_drift only (4e-6 per step < 1e-5 rtol, crosses 1e-5 at step 3)
            s_drf = 1.0 + 4e-6 * float(k)
            on_d = {kk: (vv.clone() if torch.is_tensor(vv) else vv) for kk, vv in o_n0.items()}
            op_d = {kk: (vv.clone() if torch.is_tensor(vv) else vv) for kk, vv in o_p0.items()}
            on_d["cv_tol"][0, ch_drift] = 0.5 / s_drf
            op_d["cv_band"][0, ch_drift] = s_drf
            rec_drift_n.record(on_d, u, step_index=k)
            rec_drift_p.record(op_d, u, step_index=k)

            # Saturated band_over_tol > 200 (cv_tol: 0.002 -> 0.001 at k=35, both saturate band_over_tol=200!)
            on_s = {kk: (vv.clone() if torch.is_tensor(vv) else vv) for kk, vv in o_n0.items()}
            on_s["cv_tol"][0, ch_drift] = 0.002 if k < 35 else 0.001
            rec_sat_n.record(on_s, u, step_index=k)

            # Explicit coord_version bump on ch_drift at k=35 without cv_tol
            on_v = {kk: (vv.clone() if torch.is_tensor(vv) else vv) for kk, vv in o_n0.items() if kk != "cv_tol"}
            cver = torch.zeros(1, ncv, dtype=torch.long)
            if k >= 35:
                cver[0, ch_drift] = 1
            rec_ver_n.record(on_v, u, step_index=k, coord_version=cver)

            # Normalized obs missing cv_tol AND no cv_scale / coord_version -> unverifiable!
            on_u = {kk: (vv.clone() if torch.is_tensor(vv) else vv) for kk, vv in o_n0.items() if kk != "cv_tol"}
            rec_unv_n.record(on_u, u, step_index=k)

        ep_tn, ep_tp = rec_tgt_n.build_episode(), rec_tgt_p.build_episode()
        assert ep_tn.seg_id is not None and int(ep_tn.seg_id.max().item()) == 0
        z_tn = ep_tn.y_band + ep_tn.coord_offset
        z_tp = ep_tp.y_band + ep_tp.coord_offset
        assert abs(float((z_tn[0, 36, ch_drift] - z_tn[0, 34, ch_drift]).item()) - float((z_tp[0, 36, ch_drift] - z_tp[0, 34, ch_drift]).item())) < 1e-5

        ep_dn, ep_dp = rec_drift_n.build_episode(), rec_drift_p.build_episode()
        assert ep_dn.seg_id is not None and ep_dp.seg_id is not None
        assert int(ep_dn.seg_id[0, -1, ch_drift].item()) > 0 and int(ep_dp.seg_id[0, -1, ch_drift].item()) > 0
        assert int(ep_dn.seg_id[0, -1, ch_keep].item()) == 0 and int(ep_dp.seg_id[0, -1, ch_keep].item()) == 0

        ep_sat = rec_sat_n.build_episode()
        assert ep_sat.seg_id is not None
        assert int(ep_sat.seg_id[0, 34, ch_drift].item()) == 0 and int(ep_sat.seg_id[0, 35, ch_drift].item()) == 1
        assert int(ep_sat.seg_id[0, -1, ch_keep].item()) == 0

        ep_ver = rec_ver_n.build_episode()
        assert ep_ver.scale_verifiable is True and ep_ver.seg_id is not None
        assert int(ep_ver.seg_id[0, 34, ch_drift].item()) == 0 and int(ep_ver.seg_id[0, 35, ch_drift].item()) == 1
        assert int(ep_ver.seg_id[0, -1, ch_keep].item()) == 0

        ep_unv = rec_unv_n.build_episode()
        assert ep_unv.scale_verifiable is False
        p_unv = tmp_path / "unv.npz"
        save_field_episode(p_unv, ep_unv)
        ep_unv_ld = load_field_episode(p_unv)
        assert ep_unv_ld.scale_verifiable is False

        torch.manual_seed(929)
        net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12).to(dev)
        lrn = OnlineFieldLearner(net, rank=4, device=dev, amp=False)
        r_unv = lrn.adapt_from_episodes([ep_unv_ld], ttt_steps=1, policy_steps=1)
        assert r_unv.promoted is False and r_unv.holdout_verified is False
        assert r_unv.reason == "unverifiable:unverifiable_coordinate_scale"
        assert r_unv.val_unique_samples == 0
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_legacy_normalized_archive_scale_modes_v2_gating_and_reconstruction(tmp_path):
    """Issue #236: legacy v1 normalized `.npz` archives (missing `scale_mode`/`scale_verifiable`) must remain
    readable for inspection but NEVER default to `scale_verifiable=True`; unverifiable scale must be filtered
    from BOTH Stage-A World-TTT training and Stage-C holdout verification; non-bool / missing-ratio metadata
    must fail safe; conversion archives (`coord_scale`) must bump `schema_version=2` + `required_capabilities`
    so v1 readers explicitly reject them; direct `FieldEpisode(units='normalized')` defaults to `unknown/False`;
    and historical episodes can be independently reconstructed with explicit per-step `cv_scale`."""
    import json
    import numpy as np
    import aio.field_adapt as fa_mod
    from hflash.bench.suites import build_suite_batches

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        (b,) = build_suite_batches("synth-12x5", n_units=32, n_windows=1, device="cpu")
        q = b.select_units([22])
        u = torch.zeros(1, q.nmv, dtype=torch.float32)
        st = hflash.reset(q)
        rec_n = FieldTelemetryRecorder(units="normalized", source_id="s-leg", unit_ids=["a"])
        rec_p = FieldTelemetryRecorder(units="physical", source_id="s-leg", unit_ids=["a"])
        rec_conv = FieldTelemetryRecorder(
            units="normalized", source_id="s-leg", unit_ids=["a"], constant_physical_tol=True
        )
        raw_band = []
        for k in range(65):
            o_n = hflash.observe(q, st, k, units="normalized")
            o_p = hflash.observe(q, st, k, units="physical")
            raw_band.append(o_p["cv_band"].clone())
            rec_n.record(o_n, u, step_index=k)
            rec_p.record(o_p, u, step_index=k)
            rec_conv.record(o_n, u, step_index=k)
            st, out = hflash.step(q, st, u.to(dtype=q.dtype), k)
            assert not (out.trip | out.fail).any()

        ep_n = rec_n.build_episode()
        ep_p = rec_p.build_episode()
        ep_conv = rec_conv.build_episode()
        band = torch.stack(raw_band, dim=1)
        c = int((band[0, 46] / band[0, 45].clamp_min(1e-9)).argmax().item())

        assert ep_n.scale_mode == "normalized_segmented" and ep_n.scale_verifiable is True
        assert ep_p.scale_mode == "physical" and ep_p.scale_verifiable is True
        assert ep_conv.scale_mode == "normalized_converted" and ep_conv.scale_verifiable is True

        def _rewrite_archive_meta(src_path, dst_path, mutate_fn):
            with np.load(src_path, allow_pickle=False) as orig:
                arrs = {k: orig[k].copy() for k in orig.files}
            meta = json.loads(arrs["__meta_utf8__"].tobytes().decode("utf-8"))
            meta.pop("payload_sha256", None)
            mutate_fn(meta, arrs)
            sha = fa_mod._archive_payload_sha256(meta, {k: v for k, v in arrs.items() if k != "__meta_utf8__"})
            meta_full = {**meta, "payload_sha256": sha}
            arrs["__meta_utf8__"] = np.frombuffer(
                json.dumps(meta_full, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
                dtype=np.uint8,
            ).copy()
            np.savez(dst_path, **arrs)

        # 1. Exact #236/#345 archive gating:
        #    - Unit 22 carries active zone CVs (`cv_zone_weight=1` with tracking-only `cv_priority=0`), so
        #      saving bumps `schema_version=3` + `required_capabilities=['zone_weight']` (protecting pre-#345 readers).
        #    - Stripping active zone CVs yields tracked-only `schema_version=1` (or `2` with `coord_scale`).
        p_n_new = tmp_path / "new_norm.npz"
        p_p_new = tmp_path / "new_phys.npz"
        meta_n_new = save_field_episode(p_n_new, ep_n)
        meta_p_new = save_field_episode(p_p_new, ep_p)
        assert meta_n_new["schema_version"] == 3 and meta_n_new.get("required_capabilities") == ["zone_weight"]
        assert meta_p_new["schema_version"] == 3 and meta_p_new.get("required_capabilities") == ["zone_weight"]

        ep_n_nozon = ep_n.clone()
        ep_n_nozon.is_zon.zero_()
        ep_n_nozon.zone_weight = None
        ep_n_nozon.zone_weight_source = "shared_priority"
        ep_p_nozon = ep_p.clone()
        ep_p_nozon.is_zon.zero_()
        ep_p_nozon.zone_weight = None
        ep_p_nozon.zone_weight_source = "shared_priority"
        ep_conv_nozon = ep_conv.clone()
        ep_conv_nozon.is_zon.zero_()
        ep_conv_nozon.zone_weight = None
        ep_conv_nozon.zone_weight_source = "shared_priority"
        meta_n_v1 = save_field_episode(tmp_path / "v1_norm.npz", ep_n_nozon)
        meta_p_v1 = save_field_episode(tmp_path / "v1_phys.npz", ep_p_nozon)
        assert meta_n_v1["schema_version"] == 1 and meta_p_v1["schema_version"] == 1
        meta_conv_v2 = save_field_episode(tmp_path / "v2_conv_nozon.npz", ep_conv_nozon)
        assert meta_conv_v2["schema_version"] == 2 and meta_conv_v2.get("required_capabilities") == ["coord_scale"]

        p_n_leg = tmp_path / "legacy_3d0d9bd6_norm.npz"
        p_p_leg = tmp_path / "legacy_3d0d9bd6_phys.npz"

        def _make_legacy_norm(m, arrs):
            m["episode"].pop("scale_mode", None)
            m["episode"].pop("scale_verifiable", None)
            # Pre-#232 normalized writer produced seg_id == 0 across the CV 3 scale jump at step 45->46
            arrs["t_seg_id"][...] = 0

        def _make_legacy_phys(m, arrs):
            m["episode"].pop("scale_mode", None)
            m["episode"].pop("scale_verifiable", None)

        _rewrite_archive_meta(p_n_new, p_n_leg, _make_legacy_norm)
        _rewrite_archive_meta(p_p_new, p_p_leg, _make_legacy_phys)

        ld_n_leg = load_field_episode(p_n_leg)
        ld_p_leg = load_field_episode(p_p_leg)
        ld_n_new = load_field_episode(p_n_new)
        assert ld_n_leg.scale_mode == "unknown" and ld_n_leg.scale_verifiable is False
        assert ld_p_leg.scale_mode == "physical" and ld_p_leg.scale_verifiable is True
        assert ld_n_new.scale_mode == "normalized_segmented" and ld_n_new.scale_verifiable is True

        class _Probe:
            HORIZONS = (1, 4, 16)

            def __init__(self, shape):
                self.x = torch.zeros((*shape, 3), requires_grad=True)

            def __call__(self, *args):
                return self.x

        # Legacy normalized archive is filtered from BOTH holdout (require_fresh_response=True) AND training (False)!
        for req_fresh in (True, False):
            h_leg = _Probe(ld_n_leg.cm.shape)
            v_leg = OnlineFieldLearner._compute_ttt_loss_audit(
                None, ld_n_leg, h_leg.x, None, None, 0, 65,
                require_fresh_response=req_fresh, controlled_only=True, ttt_head=h_leg,
            )
            g_leg = float(torch.autograd.grad(v_leg["loss"], h_leg.x)[0][0, 45, c, 0].item())
            assert v_leg["unverifiable_scale"] is True
            assert v_leg["horizon_valid_cnt"] == [0, 0, 0] and v_leg["valid_pairs"] == 0 and g_leg == 0.0

        # End-to-end adapt_from_episodes blocks legacy normalized archive cleanly
        torch.manual_seed(929)
        net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12).to(dev)
        lrn = OnlineFieldLearner(net, rank=4, device=dev, amp=False)
        torch.manual_seed(855)
        rep_leg = lrn.adapt_from_episodes([ld_n_leg], ttt_steps=2, policy_steps=1, val_frac=20 / 65)
        assert rep_leg.promoted is False and rep_leg.holdout_verified is False
        assert rep_leg.val_response_pairs == 0 and rep_leg.reason == "unverifiable:unverifiable_coordinate_scale"

        # 2. Combined v3 archive gating for `normalized_converted` + `zone_weight` (old v1/v2 readers reject schema_version=3!)
        p_conv = tmp_path / "conv_v3.npz"
        meta_conv = save_field_episode(p_conv, ep_conv)
        assert meta_conv["schema_version"] == 3
        assert meta_conv.get("required_capabilities") == ["coord_scale", "zone_weight"]
        ld_conv = load_field_episode(p_conv)
        assert ld_conv.scale_mode == "normalized_converted" and ld_conv.scale_verifiable is True
        assert ld_conv.coord_scale is not None and torch.equal(ld_conv.coord_scale, ep_conv.coord_scale)
        assert ld_conv.zone_weight is not None and torch.equal(ld_conv.zone_weight, ep_conv.zone_weight)

        # 3. Malformed / fail-safe archive metadata cases:
        #    (a) non-bool scale_verifiable ("true", 1) -> unknown/False
        #    (b) normalized_converted missing coord_scale -> unknown/False
        #    (c) v1 schema illegally carrying coord_scale -> unknown/False
        #    (d) unknown required_capabilities or schema_version=99 -> ValueError
        for tag, mut_fn in (
            ("nonbool_str", lambda m, a: m["episode"].__setitem__("scale_verifiable", "true")),
            ("nonbool_int", lambda m, a: m["episode"].__setitem__("scale_verifiable", 1)),
            ("conv_missing_cs", lambda m, a: (
                m.__setitem__("schema_version", 2),
                m["episode"].__setitem__("scale_mode", "normalized_converted"),
                m["episode"].__setitem__("scale_verifiable", True),
            )),
        ):
            p_bad = tmp_path / f"bad_{tag}.npz"
            _rewrite_archive_meta(p_n_new, p_bad, mut_fn)
            ld_bad = load_field_episode(p_bad)
            assert ld_bad.scale_mode == "unknown" and ld_bad.scale_verifiable is False, f"{tag} should fail safe"

        p_v1_cs = tmp_path / "bad_v1_with_cs.npz"
        _rewrite_archive_meta(p_conv, p_v1_cs, lambda m, a: (m.__setitem__("schema_version", 1), m.pop("required_capabilities", None)))
        ld_v1_cs = load_field_episode(p_v1_cs)
        assert ld_v1_cs.scale_mode == "unknown" and ld_v1_cs.scale_verifiable is False

        p_unk_cap = tmp_path / "bad_cap.npz"
        _rewrite_archive_meta(p_conv, p_unk_cap, lambda m, a: m.__setitem__("required_capabilities", ["coord_scale", "future_cap_v9"]))
        try:
            load_field_episode(p_unk_cap)
            raise AssertionError("Expected ValueError for unsupported required_capabilities")
        except ValueError as exc:
            assert "capabilities" in str(exc)

        # 4. Direct FieldEpisode construction defaults by units (#236)
        t_kw = {f: (getattr(ep_n, f).clone() if torch.is_tensor(getattr(ep_n, f)) else None) for f in fa_mod._FIELD_EPISODE_TENSOR_FIELDS}
        direct_norm = FieldEpisode(**t_kw, units="normalized")
        assert direct_norm.scale_mode == "unknown" and direct_norm.scale_verifiable is False
        direct_phys = FieldEpisode(**t_kw, units="physical")
        assert direct_phys.scale_mode == "physical" and direct_phys.scale_verifiable is True
        for bad_kw in (
            dict(units="normalized", scale_mode="unknown", scale_verifiable=True),
            dict(units="normalized", scale_mode="normalized_converted", scale_verifiable=True),
            dict(units="normalized", scale_mode="physical"),
        ):
            try:
                FieldEpisode(**t_kw, **bad_kw)
                raise AssertionError(f"Expected ValueError for {bad_kw}")
            except ValueError:
                pass

        # 5. Historical reconstruction with explicit per-step `cv_scale` restores exact per-channel segmentation!
        ep_rebuilt = fa_mod.reconstruct_normalized_episode_scale(ld_n_leg, cv_scale=band)
        assert ep_rebuilt.scale_mode == "normalized_segmented" and ep_rebuilt.scale_verifiable is True
        assert ep_rebuilt.seg_id is not None and ep_p.seg_id is not None
        assert torch.equal(ep_rebuilt.seg_id, ep_p.seg_id)
        h_reb = _Probe(ep_rebuilt.cm.shape)
        v_reb = OnlineFieldLearner._compute_ttt_loss_audit(
            None, ep_rebuilt, h_reb.x, None, None, 0, 65,
            require_fresh_response=True, controlled_only=True, ttt_head=h_reb,
        )
        h_new = _Probe(ld_n_new.cm.shape)
        v_new = OnlineFieldLearner._compute_ttt_loss_audit(
            None, ld_n_new, h_new.x, None, None, 0, 65,
            require_fresh_response=True, controlled_only=True, ttt_head=h_new,
        )
        assert v_reb["horizon_valid_cnt"] == v_new["horizon_valid_cnt"]
        assert float(torch.autograd.grad(v_reb["loss"], h_reb.x)[0][0, 45, c, 0].item()) == 0.0
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_large_time_index_shift_invariance_and_exact_gap_age_checks(tmp_path):
    """Issue #242: translating acquisition `time_index` by large integer origins (`2**23`, `2**24`, `1.8e9`)
    must preserve exact horizon-gap matching (both training and holdout), relative sample-age freshness
    (including fractional ages and 1e-4 boundaries), trained LoRA weights, post-restart provenance keys
    (shifted by exact `+origin`, never zero-based), and reject non-integer / non-increasing timestamps."""
    import dataclasses
    import hashlib
    import aio.field_adapt as fa_mod

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dev = torch.device("cpu")
        b = hflash.build(
            64, seed=2030182, dims=(1, 1), family="async_lab_fouling", device="cpu"
        ).select_units([11])

        def _lora_sha8(net):
            st = fa_mod.extract_field_lora_state(net)
            h = hashlib.sha256()
            for k in sorted(st.keys()):
                h.update(st[k].detach().cpu().contiguous().numpy().tobytes())
            return h.hexdigest()[:8]

        def _record_saved(origin: int, *, n_steps: int = 107, tag: str = "cont") -> FieldEpisode:
            rec = FieldTelemetryRecorder(units="normalized", source_id="source-7", unit_ids=["unit-11"])
            st = hflash.reset(b)
            for t in range(n_steps):
                obs = hflash.observe(b, st, t, units="normalized")
                u = torch.full((1, 1), 0.12 if t % 26 < 13 else -0.12, dtype=torch.float32)
                rec.record(obs, u, step_index=origin + t)
                st, _ = hflash.step(b, st, u.to(dtype=b.dtype), t, calm=True)
            p = tmp_path / f"{tag}_{origin}.npz"
            save_field_episode(p, rec.build_episode())
            ep = load_field_episode(p)
            assert ep.time_index is not None and ep.time_index.tolist() == list(range(origin, origin + n_steps))
            return ep

        # 1. Exact shift invariance on continuous 107-step stream across origins (0, 2^23, 2^24, 1.8e9)
        origins = (0, 2**23, 2**24, 1_800_000_000)
        eps_cont = {org: _record_saved(org) for org in origins}
        ref_sha = None
        ref_tk = None
        ref_vk = None
        lrn_18e9 = None
        for org in origins:
            torch.manual_seed(929)
            m = AIOM2Net(
                d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12
            ).to(dev)
            lrn = OnlineFieldLearner(m, rank=4, device=dev, amp=False)
            torch.manual_seed(855)
            rep = lrn.adapt_from_episodes([eps_cont[org]], ttt_steps=2, policy_steps=1)
            sha = _lora_sha8(lrn._current.net)
            assert rep.val_response_pairs == 60
            assert rep.val_unique_samples == 26
            assert rep.promoted is True and rep.reason == "passed_shadow_gate"
            if ref_sha is None:
                ref_sha = sha
                ref_tk = set(lrn._current.trained_keys)
                ref_vk = set(lrn._current.seen_val_sample_keys)
            else:
                assert sha == ref_sha, f"LoRA weights drifted at origin={org}: {sha} != {ref_sha}"
                assert set(lrn._current.trained_keys) == {(s, u, t + org) for (s, u, t) in ref_tk}
                assert set(lrn._current.seen_val_sample_keys) == {(s, u, c, t + org) for (s, u, c, t) in ref_vk}
            if org == 1_800_000_000:
                lrn_18e9 = lrn

        class _Probe:
            HORIZONS = (1, 4, 16)

            def __init__(self, shape):
                # Use non-zero constant prediction far from typical dy so every valid pair has nonzero grad
                self.x = torch.full((*shape, 3), 1.37, requires_grad=True)

            def __call__(self, *args):
                return self.x

        # 2. Unsegmented 1-step missing gap (5-step jump at `origin + 80 -> origin + 85` crossing h=4!)
        #    Must be rejected identically in BOTH training (`require_fresh_response=False`) and holdout (`True`),
        #    and end-to-end LoRA weights must remain bit-identical across origins.
        drop_idx = 84
        keep_idx = [i for i in range(107) if i != drop_idx]
        gap_shas = {}
        for org in (0, 2**24, 1_800_000_000):
            base_ep = eps_cont[org]
            # Construct episode with step `org + 84` omitted and flat seg_id=0 (no segment break to mask gap!)
            t_kw = {}
            for fname in fa_mod._FIELD_EPISODE_TENSOR_FIELDS:
                val = getattr(base_ep, fname)
                if val is None:
                    t_kw[fname] = None
                elif fname == "time_index":
                    t_kw[fname] = val[keep_idx].clone()
                elif fname == "seg_id":
                    t_kw[fname] = torch.zeros_like(val[:, keep_idx])
                else:
                    t_kw[fname] = val[:, keep_idx].clone()
            ep_gap = FieldEpisode(
                **t_kw,
                units=base_ep.units,
                source_id=base_ep.source_id,
                unit_ids=base_ep.unit_ids,
                source_id_origin=base_ep.source_id_origin,
                action_source=base_ep.action_source,
                unit_ids_origin=base_ep.unit_ids_origin,
                scale_mode=base_ep.scale_mode,
                scale_verifiable=base_ep.scale_verifiable,
            )
            assert int(ep_gap.time_index[84].item() - ep_gap.time_index[80].item()) == 5
            for req_fresh in (False, True):
                pr = _Probe(ep_gap.cm.shape)
                au = OnlineFieldLearner._compute_ttt_loss_audit(
                    None, ep_gap, pr.x, None, None, 0, len(keep_idx),
                    require_fresh_response=req_fresh, controlled_only=True, ttt_head=pr,
                )
                g_h4 = float(torch.autograd.grad(au["loss"], pr.x)[0][0, 80, 0, 1].item())
                assert g_h4 == 0.0, f"Gap crossing h=4 at pos 80 leaked into grad (origin={org}, fresh={req_fresh})"
                if org == 0:
                    gap_shas[("cnt", req_fresh)] = au["horizon_valid_cnt"]
                else:
                    assert au["horizon_valid_cnt"] == gap_shas[("cnt", req_fresh)]
            torch.manual_seed(929)
            m_g = AIOM2Net(
                d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12
            ).to(dev)
            lrn_g = OnlineFieldLearner(m_g, rank=4, device=dev, amp=False)
            torch.manual_seed(855)
            rep_g = lrn_g.adapt_from_episodes([ep_gap], ttt_steps=2, policy_steps=1)
            gap_shas[org] = (_lora_sha8(lrn_g._current.net), rep_g.val_response_pairs, rep_g.val_unique_samples)
        assert gap_shas[0] == gap_shas[2**24] == gap_shas[1_800_000_000]

        # 3. Fractional ages (`0.25` at t0 = 2^23 + 80; `0.375` / `3.75` inside holdout) & 1e-4 near-boundary checks
        t_slice_ep = eps_cont[0].slice_time(80, 100)
        frac_ref = None
        for org in (0, 2**23, 2**24, 1_800_000_000):
            ep_f = dataclasses.replace(
                t_slice_ep,
                time_index=torch.arange(org + 80, org + 100, dtype=torch.int64),
                known=torch.ones_like(t_slice_ep.known),
                seg_id=torch.zeros_like(t_slice_ep.seg_id),
            )
            ages = torch.zeros_like(ep_f.cv_age_steps)
            # At t0 (pos 0, d=0): age_t = 0.25 -> sample predates t0, MUST be excluded (even at 2^23 + 80!)
            ages[0, 0, 0] = 0.25
            # Near-boundary age_t at pos 2 (d=2): 2 + 5e-5 passes, at pos 3 (d=3): 3 + 2e-4 fails
            ages[0, 2, 0] = 2.0 + 5e-5
            ages[0, 3, 0] = 3.0 + 2e-4
            # Near-boundary negative age at pos 5: -5e-5 passes, at pos 6: -2e-4 fails
            ages[0, 5, 0] = -5e-5
            ages[0, 6, 0] = -2e-4
            # Fractional fresh targets & near-boundary age_tf for h=4 at pos 10->14 and 11->15
            ages[0, 14, 0] = 4.0 - 2e-4  # passes h=4 (3.9998 < 3.9999)
            ages[0, 15, 0] = 4.0 - 5e-5  # fails h=4 (3.99995 >= 3.9999)
            ages[0, 16, 0] = 0.375       # fractional sample key -> (org + 96) - 0.375
            ep_f = dataclasses.replace(ep_f, cv_age_steps=ages)
            pr = _Probe(ep_f.cm.shape)
            au = OnlineFieldLearner._compute_ttt_loss_audit(
                None, ep_f, pr.x, None, None, 0, 20,
                require_fresh_response=True, controlled_only=True, ttt_head=pr,
            )
            g = torch.autograd.grad(au["loss"], pr.x)[0][0, :, 0, :]
            # pos 0 (age_t=0.25 > d=0): zero grad across all horizons!
            assert float(g[0].abs().sum().item()) == 0.0, f"Stale t0 reading (age=0.25) leaked at origin={org}"
            # pos 2 (d+5e-5) passes h=1 (pos 3 has bad age_t, wait check h=4 to pos 6? pos 6 has age=-2e-4, check h=16 to pos 18!)
            assert float(g[2, 2].abs().item()) > 0.0   # 2->18 (h=16, age_t=2+5e-5, age_tf=0) passes
            assert float(g[3].abs().sum().item()) == 0.0  # pos 3 (age_t=3+2e-4) rejected across all horizons
            assert float(g[5, 1].abs().item()) > 0.0   # 5->9 (h=4, age_t=-5e-5, age_tf=0) passes
            assert float(g[6].abs().sum().item()) == 0.0  # pos 6 (age_t=-2e-4) rejected
            assert float(g[10, 1].abs().item()) > 0.0  # 10->14 (h=4, age_tf=4-2e-4) passes
            assert float(g[11, 1].abs().item()) == 0.0  # 11->15 (h=4, age_tf=4-5e-5) rejected
            # Check exact shifted fractional sample key `(0, 0, org + 95.625)` is recorded
            assert (0, 0, round(org + 96 - 0.375, 4)) in au["sample_keys"]
            if frac_ref is None:
                frac_ref = (au["horizon_valid_cnt"], au["valid_pairs"], au["unique_samples"])
            else:
                assert (au["horizon_valid_cnt"], au["valid_pairs"], au["unique_samples"]) == frac_ref

        # 4. Post-recording restart via resumable_bytes at origin=1.8e9: shifted keys persist & never collapse to 0-based
        assert lrn_18e9 is not None
        res_bytes = lrn_18e9.export_resumable_bytes()
        torch.manual_seed(929)
        m_res = AIOM2Net(
            d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12
        ).to(dev)
        lrn_res = OnlineFieldLearner.from_resumable_bytes(m_res, res_bytes, rank=4, device=dev, amp=False)
        # Replaying the exact same 1.8e9 trace is flagged as reused/ancestor-trained
        rep_replay = lrn_res.adapt_from_episodes([eps_cont[1_800_000_000]], ttt_steps=1, policy_steps=1)
        assert rep_replay.val_reused_samples == 26
        # Non-overlapping episode at origin=0 on the same source_id does NOT collide with 1.8e9 keys
        rep_zero = lrn_res.adapt_from_episodes([eps_cont[0]], ttt_steps=1, policy_steps=1)
        assert rep_zero.val_reused_samples == 0 and rep_zero.val_ancestor_trained_samples == 0
        # Fresh continuation at 1.8e9 + 107 verifies cleanly with zero reused / ancestor-trained samples
        ep_next = _record_saved(1_800_000_000 + 107, tag="cont_next")
        rep_next = lrn_res.adapt_from_episodes([ep_next], ttt_steps=1, policy_steps=1)
        assert rep_next.val_reused_samples == 0 and rep_next.val_ancestor_trained_samples == 0
        assert rep_next.val_response_pairs == 60 and rep_next.val_unique_samples == 26

        # 5. Strict validation of non-integer / non-increasing time_index & overflow-safe extreme int64 span
        for bad_ti in (
            torch.arange(20, dtype=torch.float32),
            torch.zeros(20, dtype=torch.bool),
            torch.tensor([0, 1, 1, 3] + list(range(4, 20)), dtype=torch.int64),
            torch.tensor([10, 9] + list(range(11, 29)), dtype=torch.int64),
        ):
            try:
                dataclasses.replace(t_slice_ep, time_index=bad_ti)
                raise AssertionError(f"Expected ValueError for bad time_index {bad_ti.dtype}")
            except ValueError:
                pass
        # Extreme int64 span [-2^62, +2^62] must not overflow signed int64 subtraction
        extreme_ti = torch.tensor([-(2**62) + i for i in range(10)] + [(2**62) + i for i in range(10)], dtype=torch.int64)
        ep_ext = dataclasses.replace(
            t_slice_ep,
            time_index=extreme_ti,
            known=torch.ones_like(t_slice_ep.known),
            seg_id=torch.zeros_like(t_slice_ep.seg_id),
            cv_age_steps=torch.zeros_like(t_slice_ep.cv_age_steps),
        )
        pr_ext = _Probe(ep_ext.cm.shape)
        au_ext = OnlineFieldLearner._compute_ttt_loss_audit(
            None, ep_ext, pr_ext.x, None, None, 0, 20,
            require_fresh_response=True, controlled_only=True, ttt_head=pr_ext,
        )
        # h=1 valid inside [0..8] (9 pairs) and [10..18] (9 pairs) = 18; crossing 9->10 rejected cleanly without overflow!
        assert au_ext["horizon_valid_cnt"][0] == 18
    finally:
        torch.set_num_threads(prev_threads)


def test_field_adapt_separates_action_evidence_and_blocks_zero_action_promotion():
    """Issue #244: zero-action-variation recordings must separate predictive holdout from action support,
    never promote altered deploy actions under default `require_action_evidence=True`, report holdout
    action shift metrics, and keep explicit shadow-only opt-in honestly flagged."""
    from types import SimpleNamespace

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        x = torch.ones(1, 1)
        z = torch.zeros_like(x)

        def _make_resting_ep(u_const: float = 0.0, hi_drop: float = 0.0):
            u_t = torch.full((1, 1), float(u_const))
            rec = FieldTelemetryRecorder(
                units="physical",
                source_id="commissioning",
                unit_ids=["rest"],
                action_source="confirmed_command",
            )
            for k in range(107):
                fr = dict(
                    cv_value=z,
                    cv_prev=z,
                    cv_target=x * (3.0 if k >= 80 else 0.0),
                    cv_prev_target=x * (3.0 if k > 80 else 0.0),
                    cv_lo=-10.0 * x,
                    cv_hi=10.0 * x,
                    cv_band=x,
                    cv_tol=x,
                    cv_mask=x,
                    cv_is_tracked=x,
                    cv_is_zone=z,
                    cv_is_dv=z,
                    cv_known=x,
                    cv_age=z,
                    cv_priority=x,
                    dt=torch.ones(1),
                    mv_pos=u_t,
                    mv_prev_pos=u_t,
                    mv_lo=-x,
                    mv_hi=x * (1.0 - hi_drop * (k >= 35)),
                    mv_slew=0.1 * x,
                    mv_mask=x,
                    pairing=x[..., None],
                    gain_sign=x,
                )
                rec.record(fr, z, step_index=k)
            return rec.build_episode(), fr

        # Fixed limits (u=0, u=0.45) AND MV upper-limit change (1.0 -> 0.9 / 0.5 / 0.99 at k=35, #257)
        # must ALL report action_excitation_max == 0.0 and block promotion!
        for u_c, hd in ((0.0, 0.0), (0.45, 0.0), (0.0, 0.1), (0.0, 0.5), (0.0, 0.01)):
            ep, fr80 = _make_resting_ep(u_c, hi_drop=hd)
            torch.manual_seed(929)
            net = AIOM2Net(
                d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12
            )
            lrn = OnlineFieldLearner(net, rank=4, device=torch.device("cpu"), amp=False)
            before = lrn.export_deploy_controller(merge=False, amp=False)
            torch.manual_seed(855)
            rep = lrn.adapt_from_episodes([ep])
            after = lrn.export_deploy_controller(merge=False, amp=False)

            # Predictive holdout is verified, but action evidence is strictly absent -> MUST NOT promote!
            assert rep.holdout_verified is True
            assert rep.action_evidence_verified is False
            assert rep.action_excitation_max == 0.0
            assert rep.policy_value_verified is False
            assert rep.promoted is False
            assert rep.reason == "unverifiable:zero_action_evidence"
            assert rep.val_response_pairs == 60 and rep.val_unique_samples == 26
            assert rep.val_max_delta_a >= rep.val_mean_delta_a > 0.0

            # Exported deploy controller actions must remain bit-for-bit identical before & after!
            with torch.no_grad():
                a_b = before.net.forward_seq(ep.cv_obs, ep.mv_obs, ep.pair, ep.cm, ep.mm)[0].tanh()
                a_a = after.net.forward_seq(ep.cv_obs, ep.mv_obs, ep.pair, ep.cm, ep.mm)[0].tanh()
            assert float((a_b - a_a).abs().max().item()) == 0.0
            for ctl in (before, after):
                ctl.reset(SimpleNamespace(units="physical"))
            assert before.act(fr80).item() == after.act(fr80).item()

        # Explicit shadow/offline opt-in (`require_action_evidence=False`) allows predictive promotion
        # while transparently keeping `action_evidence_verified=False` & `policy_value_verified=False`,
        # and idempotency key conflict detection guards flipping `require_action_evidence`.
        ep0, _ = _make_resting_ep(0.0)
        torch.manual_seed(929)
        net2 = AIOM2Net(
            d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12
        )
        lrn2 = OnlineFieldLearner(net2, rank=4, device=torch.device("cpu"), amp=False)
        torch.manual_seed(855)
        rep_opt = lrn2.adapt_from_episodes(
            [ep0], require_action_evidence=False, idempotency_key="shadow-rest-1"
        )
        assert rep_opt.holdout_verified is True
        assert rep_opt.action_evidence_verified is False
        assert rep_opt.policy_value_verified is False
        assert rep_opt.promoted is True
        assert "action_evidence_unverified" in rep_opt.reason
        try:
            lrn2.adapt_from_episodes([ep0], require_action_evidence=True, idempotency_key="shadow-rest-1")
            raise AssertionError("Expected IdempotencyConflictError when flipping require_action_evidence")
        except IdempotencyConflictError:
            pass

        # Legacy report dict missing action_evidence_verified must deserialize as False (unverified, #257)
        from aio.field_adapt import _report_from_dict, _report_to_dict

        leg_d = _report_to_dict(rep_opt)
        leg_d.pop("action_evidence_verified", None)
        assert _report_from_dict(leg_d).action_evidence_verified is False
    finally:
        torch.set_num_threads(prev_threads)

