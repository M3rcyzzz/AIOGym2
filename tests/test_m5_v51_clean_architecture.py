"""Comprehensive verification suite for AIO M.5 V5.1 Clean Architecture,
Trustworthy Supervision & Stage 3 Readiness:

  1. `RunningStandardize` mask-aware stats, `freeze_stats=True`, `forward_sequence` vs `step_act`
     `< 1e-6` FP32 parity in `.eval()`, `ema_policy` buffer sync in `M5SearchTrainWrapper.update_ema`,
     PPO epoch-0 exact `ratio == 1.000000` with `clean_readout=True`, `apply_safe_near_zero_action_init`,
     and pure-neural `export_deploy_actor_checkpoint` + `AIOM5PublicController.from_checkpoint`
     round-trip (zero forbidden keys + exact permutation equivariance).
  2. Real learning smoke test: `clean_readout=True` (`tiny`) on real Hflash trajectories cleanly
     reaches `pi_over_zero < 0.70` and `sign_agree_big > 80%` with healthy action amplitude
     (ZERO collapse!), plus offline teacher demo cache (`save` -> `load`) round-trip.
  3. Untrusted `ROLE_OUTER_PI_SP` mask (`compute_outer_pi_sp_mask`): OmniPlan holds writes at 0
     and excludes from `loss_mask` / `ks_mask` (NEVER teaching 0, NEVER touching `built_in_sp`
     or `direct_actuator`, NEVER masking non-OmniPlan teachers).
  4. Teacher-vs-Hold unit quality filter (`filter_teacher_vs_hold=True`) + anti-shortcut noisy
     execution (`prev_exec_seq` differs from clean `target_actions`, `pi_over_copy` exact,
     all-failed batch skips update safely).
  5. Memory-safe chunked `relabel_sequence` & micro-batched `update_on_trajectory` exact
     gradient parity (`< 1e-5` FP32 across policy, value_head, and aux_heads).
  6. Smooth Stage 3a ceiling (`0.25 -> ~0.00`), late-horizon warmup across all 4 domains
     (`hflash_linear`, `hflash_mech`, `hflash_comp`, `hflash_mother`), and Stage 1 -> Stage 3
     readiness gate (`min_stage1_full720_score`).

Runs 100% on CPU (`CUDA_VISIBLE_DEVICES=""`).
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional

import pytest
import torch

from aio.m2_net import AIOM2Net, SLEW_COORD_CAPPED_V1
from aio.m4.core_v5 import (
    M5Config,
    M5Policy,
    M5TrainWrapper,
    RunningStandardize,
    m5_model_name,
    m5_model_size,
)
from aio.m4.m5_controller import (
    AIOM5PublicController,
    build_prior_v2_from_public_obs,
    load_m5_deploy_checkpoint,
)
from aio.m4.m5_trainer import (
    M5_COMP_COMBOS,
    M5_TRAIN_MECH_PLANTS,
    M5Ticket,
    M5TrainConfig,
    _build_training_prior,
    ppo_update_m5,
    rollout_m5_batch,
)
from aio.m4.obs_v2 import (
    build_obs_v2_from_public_obs,
    init_obs_v2_state,
    stack_obs_v2_steps,
)
from aio.m4.rl_v5 import gaussian_logp
from aio.m5_search import stage1_dagger as s1_mod
from aio.m5_search import v5_stage3_engine as s3_mod
from aio.m5_search.engine import (
    TRAIN_MOTHER_TOPOLOGIES,
    SearchDistillConfig,
    SearchTicket,
    build_batch_for_search_ticket,
)
from aio.m5_search.policy_init import (
    FORBIDDEN_DEPLOY_KEY_SUBSTRINGS,
    apply_safe_near_zero_action_init,
    export_deploy_actor_checkpoint,
)
from aio.m5_search.stage1_dagger import (
    M5Stage1DaggerTrainer,
    Stage1DaggerConfig,
)
from aio.m5_search.teacher_bank import (
    CausalTeacherBank,
    FrozenOmniPlanTeacher,
    compute_outer_pi_sp_mask,
)
from aio.m5_search.twohot_critic import M5SearchTrainWrapper
from aio.m5_search.v5_stage3_engine import (
    V5Stage3Config,
    V5Stage3Engine,
    run_v5_unified_pipeline,
)
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.plants import prior as PR
from hflash.wiring import (
    ROLE_BUILT_IN_SP,
    ROLE_DIRECT_ACTUATOR,
    ROLE_OUTER_PI_SP,
)
from hflash.work_order import WorkOrderRecipe, compile_work_order


def _make_tiny_omniplan_bank(seed: int = 8101, *, oracle_prob: float = 0.0) -> CausalTeacherBank:
    torch.manual_seed(seed)
    net = AIOM2Net(
        d=32,
        n_layers=2,
        n_heads=4,
        d_pair=8,
        n_plan_iters=2,
        window=32,
        lags=(1, 2, 4, 8),
        lag_bins=((1, 1), (2, 2), (3, 4), (5, 8)),
        max_lag=8,
        slew_coord_version=SLEW_COORD_CAPPED_V1,
    )
    net.eval()
    omni = FrozenOmniPlanTeacher.from_net(net, device="cpu", use_bf16=False)
    return CausalTeacherBank(
        omniplan=omni,
        device="cpu",
        use_bf16=False,
        seed=seed,
        oracle_prob=oracle_prob,
        allow_partial_oracle=False,
        allow_download=False,
    )


def _fixed_linear_ticket(
    iter_idx: int = 0,
    *,
    batch_size: int = 4,
    prehistory_steps: int = 0,
    prior_mode: str = "full",
    use_work_order: bool = False,
    quiet: bool = False,
    seed_base: int = 10_700_000,
) -> SearchTicket:
    return SearchTicket(
        iter_idx=int(iter_idx),
        domain="hflash_linear",
        domain_draw_idx=int(iter_idx),
        family="standard_v2",
        shape="12x5",
        dims=(12, 5, 2, 2),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode=prior_mode,  # type: ignore[arg-type]
        prehistory_steps=int(prehistory_steps),
        prehistory_mode=("prbs" if prehistory_steps > 0 else "cold_start"),
        quiet=bool(quiet),
        use_work_order=bool(use_work_order),
        batch_size=int(batch_size),
        env_seed=seed_base + int(iter_idx) * 19,
        wo_seed=seed_base + 1_000_000 + int(iter_idx) * 23,
        search_seed=seed_base + 2_000_000 + int(iter_idx) * 29,
    )


def _collect_obs_v2_seq(batch, state, steps: int = 12):
    b, c, m = batch.n, batch.ncv, batch.nmv
    obs_st = init_obs_v2_state(b, c, m, device=torch.device("cpu"))
    prev = torch.zeros((b, m), dtype=torch.float32)
    st = state.clone()
    obs0 = hflash_observe(batch, st, 0, units="normalized")
    prior = build_prior_v2_from_public_obs(obs0, is_paired=True, device="cpu")
    dt = obs0["dt"].float().reshape(b)
    seq = []
    for k in range(steps):
        o = hflash_observe(batch, st, k, units="normalized")
        ov2, obs_st = build_obs_v2_from_public_obs(o, mv_req=prev, state=obs_st, units="normalized", device="cpu")
        seq.append(ov2)
        a = torch.zeros((b, m), dtype=torch.float32)
        st, _ = hflash_step(batch, st, a, k, guard_mode="adaptive_fast", calm=True, unpermute=True)
        prev = a
    return stack_obs_v2_steps(seq, dim=1), seq, prior, dt


# ==============================================================================
# TEST 1: RunningStandardize, Clean Readout Parity, EMA Buffer Sync, PPO Ratio & Deploy
# ==============================================================================
def test_running_standardize_clean_readout_parity_ema_ppo_and_deploy(tmp_path: Path) -> None:
    """Verify:
      (a) RunningStandardize mask-aware stats, step-1 init before normalize, post-normalize EMA,
          `scale_inv_sqrt=True`, and `freeze_stats=True` / `.eval()` freeze.
      (b) M5Config backward compatibility (`clean_readout=False` default, `n_refine_steps=0`
          allowed ONLY when `clean_readout=True` and default 0 when `clean_readout=True`).
      (c) `forward_sequence` vs `step_act` `< 1e-6` FP32 parity in `.eval()`.
      (d) `M5SearchTrainWrapper.update_ema` syncs ALL RunningStandardize buffers to `ema_policy`.
      (e) `ppo_update_m5` freezes running stats -> exact epoch-0 `ratio == 1.000000` (`replay_error < 1e-6`)
          and restores `freeze_stats` afterwards.
      (f) `export_deploy_actor_checkpoint` + `AIOM5PublicController.from_checkpoint` round-trip
          with zero forbidden keys and exact permutation equivariance.
    """
    # (a) RunningStandardize unit invariants
    rs = RunningStandardize(8, scale_inv_sqrt=True, momentum=0.1, eps=1e-4)
    rs.train()
    assert bool(rs.inited.item()) is False

    torch.manual_seed(8100)
    x = torch.randn(4, 6, 8) * 3.0 + 5.0
    mask = torch.ones(4, 6)
    mask[:, -2:] = 0.0
    # Inject massive garbage in masked-out slots: MUST NOT affect running stats!
    x_corrupt = x.clone()
    x_corrupt[:, -2:, :] = 1e6

    y1 = rs(x_corrupt, mask=mask)
    assert bool(rs.inited.item()) is True
    valid_x = x[:, :-2, :].reshape(-1, 8)
    expected_m = valid_x.mean(dim=0)
    expected_v = (valid_x - expected_m).pow(2).mean(dim=0).clamp_min(1e-4)
    assert torch.allclose(rs.running_mean, expected_m, atol=1e-5)
    assert torch.allclose(rs.running_var, expected_v, atol=1e-4)
    # Valid outputs have zero mean and variance ~ 1 / dim!
    valid_y = y1[:, :-2, :].reshape(-1, 8)
    assert float(valid_y.mean(dim=0).abs().max().item()) < 1e-5
    assert float((valid_y.pow(2).sum(dim=-1).mean() - 1.0).abs().item()) < 0.05

    # All-zero mask MUST NOT corrupt buffers
    m_before = rs.running_mean.clone()
    v_before = rs.running_var.clone()
    _ = rs(x_corrupt * 10.0, mask=torch.zeros_like(mask))
    assert torch.equal(rs.running_mean, m_before)
    assert torch.equal(rs.running_var, v_before)

    # freeze_stats=True MUST freeze buffers even in .train() mode
    rs.freeze_stats = True
    _ = rs(x * 5.0 + 20.0, mask=mask)
    assert torch.equal(rs.running_mean, m_before)
    assert torch.equal(rs.running_var, v_before)

    # Second call with freeze_stats=False normalizes BEFORE EMA update (exact match with frozen output!)
    x2 = torch.randn(4, 6, 8) * 2.0 - 7.0
    y2_frozen = rs(x2, mask=mask)
    rs.freeze_stats = False
    y2_live = rs(x2, mask=mask)
    assert float((y2_frozen - y2_live).abs().max().item()) < 1e-6
    assert not torch.equal(rs.running_mean, m_before)

    # .eval() freezes buffers completely
    m_eval = rs.running_mean.clone()
    rs.eval()
    _ = rs(x2 * 100.0, mask=mask)
    assert torch.equal(rs.running_mean, m_eval)

    # (b) M5Config backward compatibility & clean_readout subtraction
    cfg_leg = M5Config(size="tiny")
    assert cfg_leg.clean_readout is False
    assert cfg_leg.dims[-1] == 2
    with pytest.raises(ValueError, match="n_refine_steps"):
        M5Config(size="tiny", clean_readout=False, n_refine_steps=0)

    cfg_clean = M5Config(
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        use_intent_memory=False,
        clean_readout=True,
    )
    assert cfg_clean.dims[-1] == 0
    assert M5Config.from_dict(cfg_clean.to_dict()) == cfg_clean

    pol = M5Policy(cfg_clean)
    assert pol.act_init_head is None
    assert pol.amp_brake is None
    assert len(pol.refine_steps) == 0
    assert isinstance(pol.cv_in_norm, RunningStandardize)
    assert isinstance(pol.mv_in_norm, RunningStandardize)
    assert isinstance(pol.mu_center, RunningStandardize)
    assert m5_model_size(cfg_clean) < m5_model_size(
        M5Config(size="tiny", window=32, patch=8, refresh=4, temporal_mode="gated_linear", pair_mem_mode="learned_gated")
    )

    # apply_safe_near_zero_action_init does NOT crash and does NOT crush mu_head to 3e-6!
    init_stats = apply_safe_near_zero_action_init(pol, gain=3e-6)
    assert init_stats["weight_std"] >= 0.01
    assert init_stats["mu_head_weight_rms"] > 1e-3

    # (c) Warm stats in .train(), then verify < 1e-6 FP32 forward_sequence vs step_act parity in .eval()
    batch = PR.build(2, seed=10_701_001, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", quiet=True)
    st_sim = hflash_reset(batch, calm=True)
    obs_seq, obs_list, prior, dt = _collect_obs_v2_seq(batch, st_sim, steps=12)

    pol.train()
    _ = pol.forward_sequence(obs_seq, prior, dt)
    assert bool(pol.cv_in_norm.inited.item()) is True
    assert bool(pol.mv_in_norm.inited.item()) is True
    assert bool(pol.mu_center.inited.item()) is True

    pol.eval()
    with torch.no_grad():
        mu_seq, ls_seq, st_seq = pol.forward_sequence(obs_seq, prior, dt)
        m5_st = pol.init_state(batch.n, batch.ncv, batch.nmv, device="cpu")
        mu_steps, ls_steps = [], []
        for ov2 in obs_list:
            m_k, l_k, m5_st = pol.step_act(ov2, prior, dt, m5_st)
            mu_steps.append(m_k)
            ls_steps.append(l_k)
        mu_step_cat = torch.stack(mu_steps, dim=1)
        ls_step_cat = torch.stack(ls_steps, dim=1)
    assert float((mu_seq - mu_step_cat).abs().max().item()) < 1e-6
    assert float((ls_seq - ls_step_cat).abs().max().item()) < 1e-6

    # (d) M5SearchTrainWrapper.update_ema syncs RunningStandardize buffers!
    sw = M5SearchTrainWrapper(cfg_clean, safe_init_gain=0.02)
    assert bool(sw.ema_policy.cv_in_norm.inited.item()) is False
    sw.policy.train()
    _ = sw.policy.forward_sequence(obs_seq, prior, dt)
    assert bool(sw.policy.cv_in_norm.inited.item()) is True
    assert bool(sw.ema_policy.cv_in_norm.inited.item()) is False
    sw.update_ema(tau=0.05)
    assert bool(sw.ema_policy.cv_in_norm.inited.item()) is True
    assert torch.allclose(sw.ema_policy.cv_in_norm.running_mean, sw.policy.cv_in_norm.running_mean)
    assert torch.allclose(sw.ema_policy.mu_center.running_var, sw.policy.mu_center.running_var)

    # (e) ppo_update_m5 freezes RunningStandardize -> exact epoch-0 ratio == 1.000000 & restores freeze_stats
    tcfg = M5TrainConfig(
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        use_intent_memory=False,
        clean_readout=True,
        steps=12,
        groups=2,
        batch=2,
        micro_batch=4,
        time_chunk=12,
        max_prehistory=0,
        ppo_epochs=2,
        seed=8102,
    )
    tw = M5TrainWrapper(tcfg.to_m5_config(), use_critic=True)
    tw.policy.train()
    _ = tw.policy.forward_sequence(obs_seq, prior, dt)
    ema_pol = copy.deepcopy(tw.policy).eval()
    opt = torch.optim.AdamW(tw.parameters(), lr=1e-4)

    mean_before_ppo = tw.policy.cv_in_norm.running_mean.clone()
    mu_mean_before_ppo = tw.policy.mu_center.running_mean.clone()
    assert tw.policy.cv_in_norm.freeze_stats is False

    m5_tkt = M5Ticket(
        step_idx=0,
        domain="hflash_linear",
        domain_draw_idx=0,
        family="standard_v2",
        shape="12x5",
        dims=(12, 5, 2, 2),
        comp_z=None,
        comp_topology=None,
        prior_mode="full",
        prehistory_steps=0,
        prehistory_mode="cold_start",
        quiet=False,
        use_work_order=False,
        batch_size=2,
        env_seed=10_701_001,
        wo_seed=20_701_001,
        action_seed=30_701_001,
    )
    tw.eval()
    buf = rollout_m5_batch(tw, batch, st_sim.clone(), m5_tkt, tcfg, device=torch.device("cpu"), use_bf16=False)

    # Verify epoch-0 ratio == 1.000000 directly BEFORE optimizer step, and running stats stay frozen!
    tw.train()
    upd_nostep = ppo_update_m5(
        tw, ema_pol, opt, buf, tcfg, device=torch.device("cpu"), use_bf16=False, step_optimizer=False
    )
    assert upd_nostep["replay_error"] < 1e-6
    assert torch.equal(tw.policy.cv_in_norm.running_mean, mean_before_ppo)
    assert torch.equal(tw.policy.mu_center.running_mean, mu_mean_before_ppo)
    assert tw.policy.cv_in_norm.freeze_stats is False  # restored!

    # Explicitly check exact ratio == 1.000000 with frozen stats
    tw.policy.set_running_stats_frozen(True)
    with torch.no_grad():
        mu_re, ls_re, _ = tw.policy.forward_sequence(buf.obs_seq, buf.prior, buf.dt, init_state=buf.init_m5_state)
        std_re = torch.exp(ls_re.float()).clamp(tcfg.sigma_min, tcfg.sigma_max)
        lp_new = gaussian_logp(buf.raw_act, mu_re.float(), std_re, mask=buf.act_mask)
        ratio = torch.exp((lp_new - buf.logp_old) * buf.act_mask)
        active = buf.act_mask > 0.5
        assert float((ratio[active] - 1.0).abs().max().item()) < 1e-6
    tw.policy.set_running_stats_frozen(False)

    # (f) Pure-neural deploy export + AIOM5PublicController.from_checkpoint round-trip + permutation equivariance
    ckpt_path = tmp_path / "clean_actor.pt"
    export_deploy_actor_checkpoint(pol, ckpt_path, meta={"test": "v51_clean"})
    raw_ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    for k in raw_ck["policy_state_dict"].keys():
        lk = str(k).lower()
        for frag in FORBIDDEN_DEPLOY_KEY_SUBSTRINGS:
            assert frag not in lk, f"Forbidden key {k!r} matched {frag!r}"

    pol_reloaded, _meta = load_m5_deploy_checkpoint(ckpt_path, device="cpu")
    with torch.no_grad():
        mu_re2, _, _ = pol_reloaded.forward_sequence(obs_seq, prior, dt)
    assert float((mu_seq - mu_re2).abs().max().item()) == 0.0

    ctl = AIOM5PublicController.from_checkpoint(ckpt_path, device="cpu", units="normalized")
    assert ctl.PRIVILEGED is False
    obs0 = hflash_observe(batch, st_sim, 0, units="normalized")
    a0 = ctl.act(obs0)
    assert a0.shape == (batch.n, batch.nmv) and torch.isfinite(a0).all()

    # Exact S_C x S_M permutation equivariance in .eval() with frozen RunningStandardize buffers!
    c_perm = torch.tensor([3, 0, 5, 1, 2, 4, 7, 6, 9, 8, 11, 10], dtype=torch.long)
    m_perm = torch.tensor([2, 0, 4, 1, 3], dtype=torch.long)
    obs_perm = type(obs_seq)(
        cv_feat=obs_seq.cv_feat[:, :, c_perm, :],
        mv_feat=obs_seq.mv_feat[:, :, m_perm, :],
        dy_innov=obs_seq.dy_innov[:, :, c_perm],
        d2y_innov=obs_seq.d2y_innov[:, :, c_perm],
        du_innov=obs_seq.du_innov[:, :, m_perm],
        cv_mask=obs_seq.cv_mask[:, :, c_perm],
        mv_mask=obs_seq.mv_mask[:, :, m_perm],
        is_dv=obs_seq.is_dv[:, :, c_perm],
        is_flat=obs_seq.is_flat[:, :, c_perm],
        err_eff=obs_seq.err_eff[:, :, c_perm],
        viol_lo=obs_seq.viol_lo[:, :, c_perm],
        viol_hi=obs_seq.viol_hi[:, :, c_perm],
        log_stiff=obs_seq.log_stiff[:, :, c_perm],
        cv_weight=obs_seq.cv_weight[:, :, c_perm],
        mv_auth=obs_seq.mv_auth[:, :, m_perm],
    )
    prior_perm = prior[:, c_perm][:, :, m_perm]
    with torch.no_grad():
        mu_perm, _, _ = pol_reloaded.forward_sequence(obs_perm, prior_perm, dt)
    assert float((mu_perm - mu_seq[:, :, m_perm]).abs().max().item()) < 1e-5


# ==============================================================================
# TEST 2: Real Learning Smoke Test (clean_readout=True) + Demo Cache Save/Load
# ==============================================================================
def test_clean_readout_real_learning_smoke_and_demo_cache(tmp_path: Path) -> None:
    """Verify `clean_readout=True` (`tiny`) genuinely learns on real Hflash OracleM2 trajectories
    (pi_over_zero < 0.70, sign_agree_big > 80%, healthy amp_ratio, ZERO collapse!) AND
    `demo_cache_mode='save' -> 'load'` caches & reloads trajectories cleanly."""
    cache_dir = tmp_path / "demo_cache"
    cfg_save = Stage1DaggerConfig(
        out_dir=str(tmp_path / "s1_learn_smoke"),
        size="tiny",
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        use_intent_memory=False,
        clean_readout=True,
        window=32,
        patch=8,
        refresh=4,
        stage1a_iters=2,
        stage1b_iters=0,
        batch_size=6,
        episode_steps=24,
        max_prehistory=0,
        use_work_order=False,
        use_mother_graph=False,
        filter_teacher_vs_hold=True,
        teacher_exec_noise_std=0.10,
        teacher_exec_noise_prob=0.50,
        updates_per_iter=1,
        seq_chunk_len=24,
        use_aux_sysid=False,
        w_val=0.0,
        lr=5e-4,
        eval_every=0,
        full_eval_every=0,
        save_every=2,
        demo_cache_dir=str(cache_dir),
        demo_cache_mode="save",
        device="cpu",
        seed=8201,
    )
    # Use OracleM2 (oracle_prob=1.0) on unwired full-prior 12x5 plants -> high-SNR real optimal targets!
    bank_orc = _make_tiny_omniplan_bank(seed=8201, oracle_prob=1.0)
    trainer = M5Stage1DaggerTrainer(
        cfg_save,
        teacher_bank=bank_orc,
        ticket_sampler=lambda idx, _tc: _fixed_linear_ticket(
            idx, batch_size=6, prehistory_steps=0, prior_mode="full", use_work_order=False, seed_base=10_720_000
        ),
    )
    res_save = trainer.train()
    assert res_save["completed_step"] == 2
    assert (cache_dir / "traj_0000.pt").is_file()
    assert (cache_dir / "traj_0001.pt").is_file()

    # Load from demo cache in a fresh trainer and run clean gradient steps to prove genuine learning!
    cfg_load = Stage1DaggerConfig(
        **{
            **cfg_save.to_dict(),
            "out_dir": str(tmp_path / "s1_learn_load"),
            "eval_suites": tuple(cfg_save.eval_suites),
            "full_eval_milestones": (),
            "demo_cache_mode": "load",
            "updates_per_iter": 80,
            "lr": 5e-4,
            "lr_min_ratio": 1.0,
            "warmup_frac": 0.0,
        }
    )
    trainer_load = M5Stage1DaggerTrainer(
        cfg_load,
        teacher_bank=_make_tiny_omniplan_bank(seed=8201, oracle_prob=0.0),
        ticket_sampler=lambda idx, _tc: _fixed_linear_ticket(
            idx, batch_size=6, prehistory_steps=0, prior_mode="full", use_work_order=False, seed_base=10_720_000
        ),
    )
    res_load = trainer_load.train()
    rows = [json.loads(l) for l in (Path(cfg_load.out_dir) / "metrics.jsonl").read_text().splitlines() if l.strip()]
    assert len(rows) == 2
    assert all(r.get("demo_cache_hit") is True for r in rows)

    # Evaluate final honest anti-delusion metrics across cached trajectories (zero collapse!)
    cached_trajs = [
        torch.load(cache_dir / f"traj_{i:04d}.pt", map_location="cpu", weights_only=False)["traj"]
        for i in range(2)
    ]
    trainer_load.policy.set_running_stats_frozen(True)
    eval_ms = [trainer_load.update_on_trajectory(ct, lr_now=5e-4, step_optimizer=False) for ct in cached_trajs]
    trainer_load.policy.set_running_stats_frozen(False)
    final_m = {
        k: sum(float(m[k]) for m in eval_ms) / float(len(eval_ms))
        for k in ("pi_over_zero", "pi_over_copy", "sign_agree_big", "amp_ratio")
    }
    print(
        f"[real-learning-proof] pi_over_zero={final_m['pi_over_zero']:.3f} "
        f"pi_over_copy={final_m['pi_over_copy']:.3f} "
        f"sign_agree_big={final_m['sign_agree_big']:.1%} "
        f"amp_ratio={final_m['amp_ratio']:.1%}",
        flush=True,
    )
    assert final_m["pi_over_zero"] < 0.70, f"Expected pi_over_zero < 0.70, got {final_m}"
    assert final_m["sign_agree_big"] > 0.80, f"Expected sign_agree_big > 80%, got {final_m}"
    assert final_m["amp_ratio"] > 0.35, f"Expected healthy amp_ratio > 0.35 (no collapse!), got {final_m}"


# ==============================================================================
# TEST 3: Untrusted `ROLE_OUTER_PI_SP` Mask (Stage 1a, Stage 1b, Stage 3a)
# ==============================================================================
def test_outer_pi_sp_mask_stage1a_stage1b_and_stage3a(tmp_path: Path) -> None:
    """Verify:
      (a) `compute_outer_pi_sp_mask` marks ONLY `ROLE_OUTER_PI_SP` in public slot order
          (respecting `mv_perm`, NEVER touching `ROLE_BUILT_IN_SP` or `ROLE_DIRECT_ACTUATOR`).
      (b) Stage 1a with OmniPlan holds `outer_pi_sp` writes at 0 AND excludes them from `loss_mask`.
      (c) Stage 1b DAgger & Stage 3a `_query_teacher_on_student_rollout` exclude `outer_pi_sp`
          from `loss_mask` / `ks_mask` for OmniPlan, while keeping `built_in_sp` & `direct_actuator`.
    """
    # Build a wired 12x5 batch with ALL 3 roles present + non-identity mv_perm!
    base = PR.build(2, seed=10_730_001, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", permute_slots=True)
    # Ensure at least one built_in_sp port per unit so mixed_direct_sp creates 3-way mixed roles
    builtin_reg = {(0, 0): "explicit_inner_pi", (1, 0): "explicit_inner_pi"}
    recipe = WorkOrderRecipe(
        partition_family="standard_v2",
        split="train",
        wiring_modes=("mixed_direct_sp",),
        period_ticks_choices=(1,),
        delay_ticks_choices=(0,),
        in_flight_policies=("ordered_pipelined",),
        auth_event_prob=0.0,
        slow_sensor_prob=0.0,
        plan_steps=16,
        handover_tick=0,
        fixed_nseg=1,
        expose_role_to_policy=True,
    )
    wo = compile_work_order(base, recipe, seed=20_730_001, builtin_regulators=builtin_reg, calm_reset=True)
    w_batch = wo.batch
    w_state = wo.initial_state
    assert w_batch.wiring_spec is not None

    # Force explicit deterministic mix in canonical slots:
    #   slot 0 = ROLE_BUILT_IN_SP, slot 1 = ROLE_DIRECT_ACTUATOR, slot 2 = ROLE_OUTER_PI_SP
    w_batch.wiring_spec.role_id[:, 0] = ROLE_BUILT_IN_SP
    w_batch.wiring_spec.role_id[:, 1] = ROLE_DIRECT_ACTUATOR
    w_batch.wiring_spec.role_id[:, 2] = ROLE_OUTER_PI_SP
    w_batch.wiring_spec.role_id[:, 3] = ROLE_DIRECT_ACTUATOR
    w_batch.wiring_spec.role_id[:, 4] = ROLE_OUTER_PI_SP

    outer_mask = compute_outer_pi_sp_mask(w_batch, device="cpu")
    assert outer_mask.shape == (2, 5) and outer_mask.dtype == torch.bool
    # Verify exact correspondence with canonical role_id gathered by mv_perm!
    for u in range(2):
        for pub_j in range(5):
            canon_j = int(w_batch.mv_perm[u, pub_j].item()) if w_batch.mv_perm is not None else pub_j
            r_id = int(w_batch.wiring_spec.role_id[u, canon_j].item())
            assert bool(outer_mask[u, pub_j].item()) == (r_id == ROLE_OUTER_PI_SP)
            if r_id in (ROLE_BUILT_IN_SP, ROLE_DIRECT_ACTUATOR):
                assert bool(outer_mask[u, pub_j].item()) is False

    # Unwired batch -> all False
    assert not bool(compute_outer_pi_sp_mask(base, device="cpu").any().item())

    # (b) Stage 1a + Stage 1b with OmniPlan on this exact wired batch!
    def _custom_builder(_tkt, *, steps: int, device="cpu"):
        return w_batch, w_state.clone(), {"wired": True, "roles": {"outer_pi_sp": 4, "built_in_sp": 2, "direct_actuator": 4}}

    s1_cfg = Stage1DaggerConfig(
        out_dir=str(tmp_path / "s1_outer_pi"),
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        stage1a_iters=1,
        stage1b_iters=1,
        batch_size=2,
        episode_steps=10,
        max_prehistory=0,
        filter_teacher_vs_hold=False,
        teacher_exec_noise_std=0.12,
        teacher_exec_noise_prob=0.50,
        eval_every=0,
        full_eval_every=0,
        device="cpu",
        seed=8301,
    )
    trainer = M5Stage1DaggerTrainer(
        s1_cfg,
        teacher_bank=_make_tiny_omniplan_bank(seed=8301, oracle_prob=0.0),
        ticket_sampler=lambda idx, _tc: _fixed_linear_ticket(idx, batch_size=2, use_work_order=True),
        batch_builder=_custom_builder,
    )
    traj_1a, info_1a = trainer.collect_trajectory(0, phase="1a")
    assert info_1a["teacher_kind"] == "omniplan"
    # On outer_pi_sp ports: executed moves AND target_actions are held at 0, AND loss_mask is strictly False!
    for u in range(2):
        for pub_j in range(5):
            if bool(outer_mask[u, pub_j].item()):
                assert float(traj_1a.target_actions[u, :, pub_j].abs().max().item()) == 0.0
                assert float(traj_1a.prev_exec_seq[u, :, pub_j].abs().max().item()) == 0.0
                assert not bool(traj_1a.loss_mask[u, :, pub_j].any().item())
    # Non-outer_pi writable ports (built_in_sp + direct_actuator) MUST still be supervised!
    non_outer_mask = ~outer_mask
    assert bool(traj_1a.loss_mask[:, :, :][non_outer_mask[:, None, :].expand_as(traj_1a.loss_mask)].any().item())

    # Stage 1b DAgger with OmniPlan also excludes outer_pi_sp from loss_mask
    traj_1b, info_1b = trainer.collect_trajectory(1, phase="1b")
    assert info_1b["teacher_kind"] == "omniplan"
    assert not bool(traj_1b.loss_mask[outer_mask[:, None, :].expand_as(traj_1b.loss_mask)].any().item())
    assert bool(traj_1b.loss_mask[non_outer_mask[:, None, :].expand_as(traj_1b.loss_mask)].any().item())

    # (c) Stage 3a _query_teacher_on_student_rollout excludes outer_pi_sp from ks_mask for OmniPlan
    s3_cfg = V5Stage3Config(
        out_dir=str(tmp_path / "s3_outer_pi"),
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        stage3a_iters=1,
        stage3b_iters=0,
        batch_size=2,
        micro_batch=4,
        time_chunk=10,
        episode_steps=10,
        max_prehistory=0,
        groups=2,
        late_warmup_choices=(0,),
        eval_every=0,
        full_eval_every=0,
        device="cpu",
        seed=8302,
    )
    eng = V5Stage3Engine(
        s3_cfg,
        teacher_bank=_make_tiny_omniplan_bank(seed=8302, oracle_prob=0.0),
        ticket_sampler=lambda idx, _tc: _fixed_linear_ticket(idx, batch_size=2, use_work_order=True),
        batch_builder=_custom_builder,
    )
    tkt = _fixed_linear_ticket(0, batch_size=2, use_work_order=True)
    m5_tkt = s3_mod._search_ticket_to_m5_ticket(tkt)
    eng.wrapper.eval()
    buf = rollout_m5_batch(
        eng.wrapper, w_batch, w_state.clone(), m5_tkt, eng.m5_train_cfg, device=torch.device("cpu"), use_bf16=False
    )
    pre_info = eng._replay_prehistory_base(
        w_batch, w_state, m5_tkt, prior_b=buf.prior[::2], dt_b=buf.dt[::2], warm_ema_policy=False
    )
    _ks_act, ks_mask, _oc, asgn = eng._query_teacher_on_student_rollout(
        tkt=tkt,
        batch=w_batch,
        wo_meta={"wired": True},
        buf=buf,
        pre_info=pre_info,
        step_timers={},
    )
    assert asgn.teacher_kind == "omniplan"
    outer_mask_g = outer_mask.repeat_interleave(2, dim=0)
    assert float(ks_mask[outer_mask_g[:, None, :].expand_as(ks_mask)].abs().max().item()) == 0.0
    assert float(ks_mask[(~outer_mask_g)[:, None, :].expand_as(ks_mask)].sum().item()) > 0.0


# ==============================================================================
# TEST 4: Teacher-vs-Hold Filter & Anti-Shortcut Noisy Execution
# ==============================================================================
def test_stage1a_teacher_vs_hold_filter_and_noisy_execution(tmp_path: Path) -> None:
    """Verify:
      (a) Teacher-vs-Hold unit filter keeps units where teacher beats Hold and drops units where
          teacher is worse than Hold (or trips), logging accurate `teacher_beats_hold_frac`.
      (b) All-failed batch skips `update_on_trajectory` safely without changing weights.
      (c) Noisy execution perturbs real executed actions (`prev_exec_seq` differs from clean
          `target_actions`) while keeping clean `target_actions`, and `pi_over_copy` is exact.
    """
    tkt = _fixed_linear_ticket(
        0, batch_size=2, prehistory_steps=0, prior_mode="full", use_work_order=False, seed_base=10_701_001
    )
    batch, st_init, wo_meta = build_batch_for_search_ticket(tkt, steps=32, device="cpu")

    # Build a synthetic teacher that plays real StaticMPC on unit 0 (beats Hold!) and destabilizing +1.0 on unit 1 (loses to Hold!)
    base_bank = _make_tiny_omniplan_bank(seed=8401, oracle_prob=0.0)
    mpc_adapter = base_bank.make_static_mpc_adapter(batch)

    class _MixedQualityOmniTeacher(FrozenOmniPlanTeacher):
        def __init__(self, net, mpc, bad_both: bool = False):
            super().__init__(net, device="cpu")
            self.mpc = mpc
            self.bad_both = bad_both

        @torch.no_grad()
        def step(self, obs, *, prev_act=None, state=None, prior=None, prior_mode="full", units="normalized", use_fp64_clip=None, return_raw=False):
            b_sz, nmv = int(obs["mv_pos"].shape[0]), int(obs["mv_pos"].shape[1])
            auth = torch.as_tensor(obs["mv_mask"], dtype=torch.float32) > 0.5
            if self.bad_both:
                a_raw = torch.ones((b_sz, nmv), dtype=torch.float32)
            else:
                a_mpc, _ = self.mpc.step(obs, device="cpu")
                a_bad = torch.ones((nmv,), dtype=torch.float32)
                a_raw = torch.stack((a_mpc[0], a_bad), dim=0)
            a_exec = a_raw * auth.float()
            return a_exec, auth, None

    # (a) Mixed quality: unit 0 beats Hold, unit 1 loses to Hold -> teacher_beats_hold_frac == 0.5!
    mixed_tea = _MixedQualityOmniTeacher(base_bank.omniplan.net, mpc_adapter, bad_both=False)
    mixed_bank = CausalTeacherBank(omniplan=mixed_tea, device="cpu", seed=8401, oracle_prob=0.0, allow_download=False)
    cfg = Stage1DaggerConfig(
        out_dir=str(tmp_path / "s1_tbh_mixed"),
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        stage1a_iters=1,
        stage1b_iters=0,
        batch_size=2,
        episode_steps=32,
        max_prehistory=0,
        filter_teacher_vs_hold=True,
        teacher_exec_noise_std=0.12,
        teacher_exec_noise_prob=0.50,
        use_aux_sysid=False,
        w_val=0.0,
        eval_every=0,
        full_eval_every=0,
        device="cpu",
        seed=8401,
    )
    trainer = M5Stage1DaggerTrainer(
        cfg,
        teacher_bank=mixed_bank,
        ticket_sampler=lambda _idx, _tc: tkt,
        batch_builder=lambda _tkt, steps=32, device="cpu": (batch, st_init.clone(), wo_meta),
    )
    traj, info = trainer.collect_trajectory(0, phase="1a")
    assert info["teacher_beats_hold_frac"] == pytest.approx(0.5)
    assert bool(traj.loss_mask[0].any().item()) is True
    assert bool(traj.loss_mask[1].any().item()) is False

    # (c) Verify noisy execution perturbed real executed actions (`prev_exec_seq[:, 1:] != target_actions[:, :-1]`)
    assert traj.prev_exec_seq is not None
    exec_diff = (traj.prev_exec_seq[:, 1:] - traj.target_actions[:, :-1]).abs()
    assert float(exec_diff.max().item()) > 1e-2, "Expected noisy execution to diverge from clean targets!"
    upd = trainer.update_on_trajectory(traj, lr_now=1e-4, step_optimizer=False)
    assert math.isfinite(upd["pi_over_copy"]) and upd["loss_copy"] > 0.0
    assert math.isfinite(upd["pi_over_zero"]) and upd["loss_zero"] > 0.0

    # (b) All-bad teacher -> teacher_beats_hold_frac == 0.0 -> update skipped safely, weights untouched!
    bad_tea = _MixedQualityOmniTeacher(base_bank.omniplan.net, mpc_adapter, bad_both=True)
    bad_bank = CausalTeacherBank(omniplan=bad_tea, device="cpu", seed=8402, oracle_prob=0.0, allow_download=False)
    trainer_bad = M5Stage1DaggerTrainer(
        cfg,
        teacher_bank=bad_bank,
        ticket_sampler=lambda _idx, _tc: tkt,
        batch_builder=lambda _tkt, steps=32, device="cpu": (batch, st_init.clone(), wo_meta),
    )
    traj_bad, info_bad = trainer_bad.collect_trajectory(0, phase="1a")
    assert info_bad["teacher_beats_hold_frac"] == 0.0
    assert not bool(traj_bad.loss_mask.any().item())
    sd_before = {k: v.detach().clone() for k, v in trainer_bad.policy.state_dict().items()}
    upd_bad = trainer_bad.update_on_trajectory(traj_bad, lr_now=1e-3, step_optimizer=True)
    assert upd_bad["grad_norm"] == 0.0 and upd_bad["loss_total"] == 0.0
    for k, v0 in sd_before.items():
        assert torch.equal(trainer_bad.policy.state_dict()[k], v0)


# ==============================================================================
# TEST 5: Chunked `relabel_sequence` & Micro-Batched `update_on_trajectory` Parity
# ==============================================================================
def test_chunked_relabel_and_microbatched_update_gradient_parity(tmp_path: Path) -> None:
    """Verify:
      (a) Chunked Stage 1b `relabel_sequence` (`relabel_chunk_units=2`) matches unchunked (`=6`)
          to `< 1e-6` FP32.
      (b) Micro-batched `update_on_trajectory` (`update_micro_batch=2`) matches unchunked (`=6`)
          to `< 1e-5` FP32 across ALL parameters (policy + value_head + aux_heads) for BOTH
          `clean_readout=False` AND `clean_readout=True` (with warmed frozen running stats).
    """
    tkt = _fixed_linear_ticket(0, batch_size=6, prehistory_steps=4, prior_mode="full", use_work_order=False)
    batch, st_init, wo_meta = build_batch_for_search_ticket(tkt, steps=12, device="cpu")

    # (a) Chunked vs unchunked Stage 1b relabel_sequence parity
    def _run_1b_collect(chunk_u: int):
        cfg = Stage1DaggerConfig(
            out_dir=str(tmp_path / f"relabel_c{chunk_u}"),
            size="tiny",
            window=32,
            patch=8,
            refresh=4,
            stage1a_iters=0,
            stage1b_iters=1,
            batch_size=6,
            episode_steps=12,
            max_prehistory=4,
            relabel_chunk_units=chunk_u,
            eval_every=0,
            full_eval_every=0,
            device="cpu",
            seed=8501,
        )
        tr = M5Stage1DaggerTrainer(
            cfg,
            teacher_bank=_make_tiny_omniplan_bank(seed=8501, oracle_prob=0.0),
            ticket_sampler=lambda _idx, _tc: tkt,
            batch_builder=lambda _tkt, steps=12, device="cpu": (batch, st_init.clone(), wo_meta),
        )
        return tr.collect_trajectory(0, phase="1b")

    traj_full, _ = _run_1b_collect(6)
    traj_chunk, _ = _run_1b_collect(2)
    assert float((traj_full.target_actions - traj_chunk.target_actions).abs().max().item()) < 1e-6
    assert torch.equal(traj_full.loss_mask, traj_chunk.loss_mask)

    # (b) Exact gradient parity (< 1e-5 FP32) between update_micro_batch=2 and update_micro_batch=6!
    for clean_ro in (False, True):
        cfg_ref = Stage1DaggerConfig(
            out_dir=str(tmp_path / f"grad_ref_{int(clean_ro)}"),
            size="tiny",
            window=32,
            patch=8,
            refresh=4,
            clean_readout=clean_ro,
            use_intent_memory=False,
            batch_size=6,
            episode_steps=12,
            max_prehistory=4,
            seq_chunk_len=6,
            update_micro_batch=6,
            use_aux_sysid=True,
            w_aux=0.05,
            w_val=0.25,
            eval_every=0,
            full_eval_every=0,
            device="cpu",
            seed=8502,
        )
        cfg_mb = Stage1DaggerConfig(
            **{
                **cfg_ref.to_dict(),
                "out_dir": str(tmp_path / f"grad_mb_{int(clean_ro)}"),
                "eval_suites": tuple(cfg_ref.eval_suites),
                "full_eval_milestones": (),
                "update_micro_batch": 2,
            }
        )
        tr_ref = M5Stage1DaggerTrainer(cfg_ref, teacher_bank=_make_tiny_omniplan_bank(seed=8502))
        tr_mb = M5Stage1DaggerTrainer(cfg_mb, teacher_bank=_make_tiny_omniplan_bank(seed=8502))

        if clean_ro:
            # Warm RunningStandardize buffers once identically, then freeze for exact mathematical parity check
            tr_ref.policy.train()
            _ = tr_ref.policy.forward_sequence(traj_full.obs_ctrl_seq, traj_full.prior, traj_full.dt)
            tr_ref.policy.set_running_stats_frozen(True)
        tr_mb.wrapper.load_state_dict(tr_ref.wrapper.state_dict(), strict=True)
        assert tr_ref.aux_heads is not None and tr_mb.aux_heads is not None
        tr_mb.aux_heads.load_state_dict(tr_ref.aux_heads.state_dict(), strict=True)
        if clean_ro:
            tr_mb.policy.set_running_stats_frozen(True)

        m_ref = tr_ref.update_on_trajectory(traj_full, lr_now=1e-4, step_optimizer=False)
        m_mb = tr_mb.update_on_trajectory(traj_full, lr_now=1e-4, step_optimizer=False)
        assert abs(m_ref["loss_total"] - m_mb["loss_total"]) < 1e-5
        assert abs(m_ref["loss_pi"] - m_mb["loss_pi"]) < 1e-5
        assert abs(m_ref["loss_val"] - m_mb["loss_val"]) < 1e-5
        assert abs(m_ref["loss_aux"] - m_mb["loss_aux"]) < 1e-5

        max_grad_diff = 0.0
        for p_a, p_b in zip(tr_ref._trainable_params(), tr_mb._trainable_params()):
            if p_a.grad is None and p_b.grad is None:
                continue
            assert p_a.grad is not None and p_b.grad is not None
            d = float((p_a.grad - p_b.grad).abs().max().item())
            if d > max_grad_diff:
                max_grad_diff = d
        assert max_grad_diff < 1e-5, f"Micro-batch gradient parity failed (clean_ro={clean_ro}): max_diff={max_grad_diff:.3e}"


# ==============================================================================
# TEST 6: Smooth Stage 3a Ceiling, Late-Horizon Warmup (All 4 Domains) & Readiness Gate
# ==============================================================================
def test_stage3_smooth_ceiling_late_warmup_all_4_domains_and_readiness_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify:
      (a) Smooth Stage 3a ceiling linearly decays effective alpha (`0.25 -> 0.1875 -> 0.125 -> 0.0625`).
      (b) Late-horizon warmup (`late_warmup_choices=(24,)`) runs cleanly across ALL 4 domains
          (`hflash_linear`, `hflash_mech`, `hflash_comp`, `hflash_mother`) with finite PPO updates
          and exact `replay_error < 1e-5`, and `late_warmup_choices=(0,)` preserves legacy path.
      (c) Stage 1 -> Stage 3 readiness gate skips Stage 3 cleanly when `best_full720_score < gate`
          and proceeds into Stage 3 when `best_full720_score >= gate`.
    """
    # (a) Smooth Stage 3a withdrawal ceiling across 4 Stage 3a steps
    out_ceil = tmp_path / "s3_smooth_ceiling"
    cfg_ceil = V5Stage3Config(
        out_dir=str(out_ceil),
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        stage3a_iters=4,
        stage3b_iters=0,
        alpha_max=0.25,
        smooth_alpha_ceiling=True,
        late_warmup_choices=(0,),
        batch_size=2,
        micro_batch=4,
        time_chunk=12,
        episode_steps=12,
        max_prehistory=0,
        groups=2,
        ppo_epochs=1,
        probe_every=0,
        eval_every=0,
        full_eval_every=0,
        save_every=4,
        device="cpu",
        seed=8601,
    )
    eng_ceil = V5Stage3Engine(
        cfg_ceil,
        teacher_bank=_make_tiny_omniplan_bank(seed=8601, oracle_prob=0.0),
        ticket_sampler=lambda idx, _tc: _fixed_linear_ticket(idx, batch_size=2),
    )
    eng_ceil.train()
    rows_c = [json.loads(l) for l in (out_ceil / "metrics.jsonl").read_text().splitlines() if l.strip()]
    alphas = [float(r["kickstart_alpha"]) for r in rows_c]
    assert alphas == pytest.approx([0.25, 0.1875, 0.125, 0.0625], abs=1e-6)

    # (b) Late-horizon warmup across ALL 4 domains (`linear`, `mech`, `comp`, `mother`)!
    c_fam, c_z, c_topo = M5_COMP_COMBOS[0]
    m_topo = str(TRAIN_MOTHER_TOPOLOGIES[0])
    four_domain_tickets = [
        _fixed_linear_ticket(0, batch_size=2, prehistory_steps=4, prior_mode="full", use_work_order=True),
        SearchTicket(
            iter_idx=1,
            domain="hflash_mech",
            domain_draw_idx=0,
            family=str(M5_TRAIN_MECH_PLANTS[0]),
            shape="mech",
            dims=None,
            comp_z=None,
            comp_topology=None,
            mother_topology=None,
            prior_mode="full",
            prehistory_steps=4,
            prehistory_mode="prbs",
            quiet=False,
            use_work_order=False,
            batch_size=2,
            env_seed=10_760_101,
            wo_seed=20_760_101,
            search_seed=30_760_101,
        ),
        SearchTicket(
            iter_idx=2,
            domain="hflash_comp",
            domain_draw_idx=0,
            family=f"{c_fam}:{c_z}z:{c_topo}",
            shape=f"comp_{c_z}z",
            dims=None,
            comp_z=int(c_z),
            comp_topology=str(c_topo),
            mother_topology=None,
            prior_mode="full",
            prehistory_steps=4,
            prehistory_mode="prbs",
            quiet=False,
            use_work_order=False,
            batch_size=2,
            env_seed=10_760_102,
            wo_seed=20_760_102,
            search_seed=30_760_102,
        ),
        SearchTicket(
            iter_idx=3,
            domain="hflash_mother",
            domain_draw_idx=0,
            family=f"mother:{m_topo}",
            shape="mother",
            dims=None,
            comp_z=None,
            comp_topology=None,
            mother_topology=m_topo,
            prior_mode="full",
            prehistory_steps=4,
            prehistory_mode="prbs",
            quiet=False,
            use_work_order=False,
            batch_size=2,
            env_seed=10_760_103,
            wo_seed=20_760_103,
            search_seed=30_760_103,
        ),
    ]
    out_lw = tmp_path / "s3_late_warmup_4dom"
    cfg_lw = V5Stage3Config(
        out_dir=str(out_lw),
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        stage3a_iters=4,
        stage3b_iters=0,
        late_warmup_choices=(24,),
        batch_size=2,
        micro_batch=4,
        time_chunk=12,
        episode_steps=12,
        max_prehistory=4,
        groups=2,
        ppo_epochs=1,
        probe_every=2,
        probe_max_units=2,
        probe_max_steps=12,
        eval_every=0,
        full_eval_every=0,
        save_every=4,
        device="cpu",
        seed=8602,
    )
    eng_lw = V5Stage3Engine(
        cfg_lw,
        teacher_bank=_make_tiny_omniplan_bank(seed=8602, oracle_prob=0.0),
        ticket_sampler=lambda idx, _tc: four_domain_tickets[int(idx) % len(four_domain_tickets)],
    )
    res_lw = eng_lw.train()
    assert res_lw["completed_step"] == 4
    rows_lw = [json.loads(l) for l in (out_lw / "metrics.jsonl").read_text().splitlines() if l.strip()]
    assert [r["domain"] for r in rows_lw] == ["hflash_linear", "hflash_mech", "hflash_comp", "hflash_mother"]
    for r in rows_lw:
        assert int(r["late_warmup_steps"]) == 24
        assert float(r["replay_error"]) < 1e-5
        assert math.isfinite(float(r["loss_total"]))

    # (c) Stage 1 -> Stage 3 Readiness Gate (fail -> skip; pass -> proceed!)
    score_box = {"score": 45.0}

    def _mock_eval(*_args, **kw):
        sc = float(score_box["score"])
        return {
            "bench_score": sc,
            "dev_score": sc,
            "safe_pct": 100.0,
            "mean_loss": 0.5,
            "mean_in_band_pct": 90.0,
            "steps": int(kw.get("steps", 720)),
            "n_scale": float(kw.get("n_scale", 1.0)),
            "full_report": None,
        }

    monkeypatch.setattr(s1_mod, "run_m5_dev_eval", _mock_eval)
    monkeypatch.setattr(s3_mod, "run_m5_dev_eval", _mock_eval)

    def _run_gate(out_name: str, mock_score: float, gate: float) -> dict[str, Any]:
        score_box["score"] = mock_score
        out_g = tmp_path / out_name
        s1_c = Stage1DaggerConfig(
            out_dir=str(out_g),
            size="tiny",
            window=32,
            patch=8,
            refresh=4,
            stage1a_iters=1,
            stage1b_iters=0,
            batch_size=2,
            episode_steps=10,
            max_prehistory=0,
            updates_per_iter=1,
            use_mother_graph=False,
            eval_every=0,
            full_eval_every=0,
            full_eval_milestones=(1,),
            save_every=1,
            device="cpu",
            seed=8603,
        )
        s3_c = V5Stage3Config(
            out_dir=str(out_g),
            size="tiny",
            window=32,
            patch=8,
            refresh=4,
            stage3a_iters=1,
            stage3b_iters=0,
            late_warmup_choices=(0,),
            min_stage1_full720_score=gate,
            batch_size=2,
            micro_batch=4,
            time_chunk=10,
            episode_steps=10,
            max_prehistory=0,
            groups=2,
            ppo_epochs=1,
            probe_every=0,
            use_mother_graph=False,
            eval_every=0,
            full_eval_every=0,
            save_every=1,
            device="cpu",
            seed=8603,
        )
        return run_v5_unified_pipeline(
            stage="all",
            stage1_cfg=s1_c,
            stage3_cfg=s3_c,
            teacher_bank=_make_tiny_omniplan_bank(seed=8603, oracle_prob=0.0),
        )

    res_blocked = _run_gate("gate_blocked", mock_score=45.0, gate=60.0)
    assert res_blocked["stage"] == "1"
    assert res_blocked["completed_step"] == 1
    assert res_blocked["stage3_skipped_reason"] == "stage1_below_readiness_gate"
    assert res_blocked["best_full720_score"] == pytest.approx(45.0)

    res_passed = _run_gate("gate_passed", mock_score=72.0, gate=60.0)
    assert res_passed["stage"] == "3a"
    assert res_passed["completed_step"] == 2
    assert "stage3_skipped_reason" not in res_passed


# ==============================================================================
# TEST 7: RunningStandardize Stability (Sparse-Channel Floor, Isotropic mu_center,
#         Slow-EMA Anti-Whiplash & Non-Skipped Update Metric Averaging)
# ==============================================================================
def test_running_standardize_sparse_floor_isotropic_mu_center_and_slow_ema() -> None:
    """Verify the Blackwell G4 Step 50 forensic fixes on `RunningStandardize`:
      (a) `cv_in_norm` / `mv_in_norm` NEVER amplify sparse/quiet channels (`var = 1e-6` -> scale <= 1.0,
          NOT 70.7x!), while still compressing large-variance channels (`var > 1.0`).
      (b) `mu_center` uses isotropic scalar RMS (`min_var=0.05`, `isotropic=True`, `scale_inv_sqrt=True`):
          - zero DC component after centering,
          - identical scalar scaling across quiet (`var=1e-6`) and active channels (NO 70.7x blowup!),
          - exact `1 / (sqrt(mean_var.clamp_min(0.05)) * sqrt(d_ch))` scaling.
      (c) Slow EMA (`momentum=0.002`) resists single-domain whiplash: 30 consecutive chunks of a
          shifted batch move `running_mean` by `< 10%` (NOT `85%`!).
    """
    cfg_clean = M5Config(
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        use_intent_memory=False,
        clean_readout=True,
    )
    pol = M5Policy(cfg_clean)
    assert pol.cv_in_norm is not None and pol.mv_in_norm is not None and pol.mu_center is not None

    # Config contract check
    for norm in (pol.cv_in_norm, pol.mv_in_norm):
        assert norm.momentum == pytest.approx(0.002)
        assert norm.min_var == pytest.approx(1.0)
        assert norm.isotropic is False
    assert pol.mu_center.momentum == pytest.approx(0.002)
    assert pol.mu_center.min_var == pytest.approx(0.05)
    assert pol.mu_center.isotropic is True
    assert pol.mu_center.scale_inv_sqrt is True

    # (a) Sparse channels (var = 1e-6) MUST NEVER be amplified > 1.0x in cv_in_norm / mv_in_norm!
    for norm in (pol.cv_in_norm, pol.mv_in_norm):
        d = norm.dim
        norm.eval()
        with torch.no_grad():
            norm.running_mean.zero_()
            norm.running_var.fill_(1e-6)
            norm.running_var[0] = 9.0  # large-variance channel MUST still be compressed by 3.0x
            norm.inited.fill_(True)

            # Rare event fires (+1.0) on sparse channel -1 and active channel 0
            x_event = torch.zeros((2, 4, d), dtype=torch.float32)
            x_event[..., -1] = 1.0
            x_event[..., 0] = 3.0
            y_event = norm(x_event)

            # Sparse channel scale factor MUST be <= 1.0 (exact 1.0, NEVER 70.7x!)
            sparse_scale = float(y_event[..., -1].abs().max().item())
            assert sparse_scale <= 1.0 + 1e-6, f"Sparse channel amplified by {sparse_scale:.2f}x!"
            assert sparse_scale == pytest.approx(1.0, abs=1e-6)
            # Large-variance channel (var=9.0 -> std=3.0) compresses 3.0 -> 1.0
            assert float(y_event[..., 0].mean().item()) == pytest.approx(1.0, abs=1e-6)

    # (b) mu_center isotropic scalar RMS (min_var=0.05), zero DC, zero 70x quiet-channel amplification
    mc = pol.mu_center
    d_ch = pol.d_ch
    torch.manual_seed(8701)
    mc.train()
    mc.inited.fill_(False)
    # Build latent batch with huge DC offset (+4.0), active channels, and near-dead quiet channels
    base_z = torch.randn((4, 8, d_ch), dtype=torch.float32) * 0.5 + 4.0
    base_z[..., : d_ch // 2] = 4.0 + torch.randn((4, 8, d_ch // 2), dtype=torch.float32) * 1e-3  # var ~ 1e-6
    y_mc = mc(base_z)
    # Exact zero DC component after centering!
    assert float(y_mc.mean(dim=(0, 1)).abs().max().item()) < 1e-5

    # Verify exact isotropic scalar RMS formula on both above-floor and below-floor mean_var!
    mc.eval()
    with torch.no_grad():
        # Case 1: tiny mean_var (0.00032, Blackwell Step 50 regime) -> floored at min_var=0.05
        mc.running_mean.zero_()
        mc.running_var.fill_(0.00032)
        mc.running_var[0] = 1e-6
        unit_in = torch.eye(d_ch, dtype=torch.float32)
        y_tiny = mc(unit_in)
        expected_tiny_scale = 1.0 / (math.sqrt(0.05) * math.sqrt(float(d_ch)))
        scales_tiny = y_tiny.diagonal()
        assert torch.allclose(scales_tiny, torch.full_like(scales_tiny, expected_tiny_scale), atol=1e-6)
        assert float(scales_tiny.max().item()) * math.sqrt(float(d_ch)) <= (1.0 / math.sqrt(0.05)) + 1e-5

        # Case 2: healthy mean_var (0.25 > 0.05) with dead channel (var=1e-6) -> scalar 1/(0.5*sqrt(d_ch))
        mc.running_var.fill_(0.25)
        mc.running_var[0] = 1e-6
        mean_v = float(mc.running_var.mean().item())
        expected_hi_scale = 1.0 / (math.sqrt(mean_v) * math.sqrt(float(d_ch)))
        y_hi = mc(unit_in)
        scales_hi = y_hi.diagonal()
        assert torch.allclose(scales_hi, torch.full_like(scales_hi, expected_hi_scale), atol=1e-6)
        # Quiet channel 0 gets exact same isotropic scale as active channel 1 (ratio == 1.0!)
        assert float(scales_hi[0].item()) == pytest.approx(float(scales_hi[1].item()), rel=1e-6)

    # (c) Slow-EMA anti-whiplash: 30 consecutive chunks of a shifted single-domain batch move
    # running_mean by < 10% (exact 1 - 0.998^30 = 5.83%, NOT 85%!)
    mc_ema = RunningStandardize(d_ch, scale_inv_sqrt=True, momentum=0.002, min_var=0.05, isotropic=True)
    mc_ema.train()
    z_base = torch.zeros((2, 4, d_ch), dtype=torch.float32)
    _ = mc_ema(z_base)  # Step 1 initializes running_mean = 0.0
    assert float(mc_ema.running_mean.abs().max().item()) == 0.0

    z_shifted = torch.full((2, 4, d_ch), 10.0, dtype=torch.float32)
    for _ in range(30):
        _ = mc_ema(z_shifted)
    shift_frac = float(mc_ema.running_mean.mean().item()) / 10.0
    expected_frac = 1.0 - (1.0 - 0.002) ** 30
    assert shift_frac == pytest.approx(expected_frac, abs=1e-4)
    assert shift_frac < 0.10, f"Single-domain whiplash too high: {shift_frac:.1%}"


def test_stage1_skipped_tbh_zero_update_excluded_from_logged_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Stage 1 averages `sign_agree_big`, `amp_ratio`, `pi_over_zero`, `pi_over_copy`
    strictly over non-skipped updates when `u_i == 0` has `tbh == 0%` (all-False `loss_mask`)."""
    tkt = _fixed_linear_ticket(0, batch_size=2, prehistory_steps=0, prior_mode="full", use_work_order=False)
    batch, st_init, wo_meta = build_batch_for_search_ticket(tkt, steps=8, device="cpu")
    cfg = Stage1DaggerConfig(
        out_dir=str(tmp_path / "s1_skip_metric"),
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        stage1a_iters=2,
        stage1b_iters=0,
        batch_size=2,
        episode_steps=8,
        max_prehistory=0,
        filter_teacher_vs_hold=False,
        updates_per_iter=4,
        use_aux_sysid=False,
        w_val=0.0,
        eval_every=0,
        full_eval_every=0,
        save_every=2,
        device="cpu",
        seed=8702,
    )
    trainer = M5Stage1DaggerTrainer(
        cfg,
        teacher_bank=_make_tiny_omniplan_bank(seed=8702, oracle_prob=0.0),
        ticket_sampler=lambda _idx, _tc: tkt,
        batch_builder=lambda _tkt, steps=8, device="cpu": (batch, st_init.clone(), wo_meta),
    )

    # Collect one real valid trajectory, then make iter 1 have all-False loss_mask (tbh == 0%)
    valid_traj, valid_info = trainer.collect_trajectory(0, phase="1a")
    assert bool(valid_traj.loss_mask.any().item())
    empty_traj = copy.deepcopy(valid_traj)
    empty_traj.loss_mask = torch.zeros_like(empty_traj.loss_mask)
    empty_info = dict(valid_info, teacher_beats_hold_frac=0.0, loss_mask_frac=0.0)

    def _fake_collect(iter_idx: int, **_kw):
        return (valid_traj, valid_info) if iter_idx == 0 else (empty_traj, empty_info)

    # Force replay.sample to always pick valid_traj on iter 1 (so u_i=0 is skipped, u_i=1..3 are valid!)
    monkeypatch.setattr(trainer, "collect_trajectory", _fake_collect)
    monkeypatch.setattr(trainer.replay, "sample", lambda **_kw: valid_traj)

    valid_ret = {
        "loss_total": 0.12,
        "loss_pi": 0.12,
        "loss_val": 0.0,
        "loss_aux": 0.0,
        "grad_norm": 0.5,
        "loss_zero": 0.24,
        "loss_copy": 0.20,
        "pi_over_zero": 0.50,
        "pi_over_copy": 0.60,
        "sign_agree_big": 0.88,
        "amp_ratio": 0.92,
    }
    orig_upd = trainer.update_on_trajectory

    def _mock_upd(tr, **kw):
        if not bool(tr.loss_mask.any().item()):
            return orig_upd(tr, **kw)  # real skipped path returning sign=0.0, amp=0.0, pi/z=1.0
        return dict(valid_ret)

    monkeypatch.setattr(trainer, "update_on_trajectory", _mock_upd)
    trainer.train()

    rows = [json.loads(l) for l in (Path(cfg.out_dir) / "metrics.jsonl").read_text().splitlines() if l.strip()]
    assert len(rows) == 2
    row_skip = rows[1]
    assert row_skip["teacher_beats_hold_frac"] == 0.0
    # Must match valid_ret EXACTLY (NOT diluted by 0.0 / 1.0 from skipped u_i=0!)
    assert row_skip["sign_agree_big"] == pytest.approx(0.88, abs=1e-6)
    assert row_skip["amp_ratio"] == pytest.approx(0.92, abs=1e-6)
    assert row_skip["pi_over_zero"] == pytest.approx(0.50, abs=1e-6)
    assert row_skip["pi_over_copy"] == pytest.approx(0.60, abs=1e-6)
    assert row_skip["loss_pi"] == pytest.approx(0.12, abs=1e-6)
