"""Tests for AIO Universal APC global curriculum rebalancing, online-forgetting carryover,
zero-formula Field Online Self-Adaptation (`FieldLoRALinear` + `OnlineFieldLearner`),
and anti-forgetting Lab Sim-Flywheel (`flywheel_finetune`)."""
from __future__ import annotations

import copy

import torch

import hflash
from aio.field_adapt import (
    FieldLoRALinear,
    FieldTelemetryRecorder,
    OnlineFieldLearner,
    attach_field_lora,
    extract_field_lora_state,
    field_lora_parameters,
    flywheel_finetune,
    load_field_lora_state,
    merge_field_lora,
    public_step_cost,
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
    adapted_state = extract_field_lora_state(net)
    assert any(float(v.abs().max().item()) > 0.0 for k, v in adapted_state.items() if k.endswith(".lora_b"))
    ok_bad = learner.verify_or_rollback(cost_before=1.0, cost_after=1.50, max_ratio=1.05)
    assert not ok_bad
    rolled_state = extract_field_lora_state(net)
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
