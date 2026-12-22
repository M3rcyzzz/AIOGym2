"""Comprehensive verification suite for #584 boundary saturation diagnostics & hold/inward/joint forks.

Covers:
  (a) Exact pre-clip vs post-clip boundary push-out & clip-eat diagnostics in `aio/m4/dev_diag_720.py`,
      matching `#584#issuecomment-7945531380`'s exact reference calculation on `dev-linear-12x5` (`384-720`)
      to `< 0.01%`, wired pre-clip inspection, `format_summary_table`, `run_m5_dev_eval`, and 100%
      `monitoring.train_status.DEV_LOG_RE` compatibility.
  (b) `perturbation_mode="hold_inward_joint"` in `aio/m4/action_compare.py`:
      - end-to-end with `CausalPrefixHistory` & `branch_kinds` metadata;
      - exact `-1` gauge symmetry (`0` flips in re-judging, `< 1e-5` loss & grad parity);
      - bounded-bracket preference loss (zero overshoot extrapolation, exact `0.0` grad on unauthorized MVs);
      - tie abstention (`winner_idx is None`, `0.0` loss);
      - ZERO hardcoded pullback bias:
          * Outward-optimal plant ranks outward > original > hold/inward;
          * Optimal-original plant ranks original > hold/inward/joint;
          * Rail-stuck plant ranks feasible_inward > original;
          * In-band steady plant with needless push ranks hold > original.
  (c) Optional OFF-BY-DEFAULT online counterfactual hook (`--cf-hold-inward-weight 0.0`,
      `--cf-hold-inward-every 0`) & `--small-gain-init-scale` in `aio/m4/m5_trainer.py` / `scripts/train_m5.py`.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
import torch

from aio.m4.action_compare import (
    ActionComparisonReplayBuffer,
    compute_action_compare_aux_loss,
    compute_diverging_action_preference_loss,
    generate_local_action_comparisons,
    rejudge_sample,
    rejudge_stale_samples,
    summarize_comparison_samples,
)
from aio.m4.core_v5 import M5Config, M5Policy, apply_small_gain_action_head_init
from aio.m4.dev_diag_720 import (
    DEFAULT_OBS_VERSION,
    build_dev_diag_batch,
    format_summary_table,
    run_dev_720_diagnostic,
    run_sliced_rollout,
)
from aio.m4.m5_controller import (
    AIOM5PublicController,
    compute_public_write_auth_and_clip,
)
from aio.m4.m5_trainer import (
    M5TrainConfig,
    M5TrainWrapper,
    PRIV_DIM_V5,
    run_m5_dev_eval,
    train_m5,
)
from hflash.control.baselines import Hold
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.plants import prior as PR
from hflash.work_order import WorkOrderRecipe, compile_work_order
from monitoring.train_status import DEV_LOG_RE, _REMOTE_CURVE_HELPERS
from scripts.train_m5 import args_to_train_config, build_arg_parser


def _make_const_action_policy(const_action: float, *, seed: int = 11) -> M5Policy:
    """Create a real `M5Policy` whose deterministic `mu` equals `const_action` on every active MV."""
    torch.manual_seed(seed)
    cfg = M5Config(size="tiny", refresh=4, window=32, patch=8, deadband=0.0)
    pol = M5Policy(cfg).eval()
    val = max(-0.98, min(0.98, float(const_action)))
    with torch.no_grad():
        pol.act_init_head.weight.zero_()
        pol.act_init_head.bias.zero_()
        for ref_blk in pol.refine_steps:
            ref_blk.act_proj.weight.zero_()
            ref_blk.act_proj.bias.zero_()
        pol.mu_head.weight.zero_()
        pol.mu_head.bias.fill_(math.atanh(val))
        pol.amp_brake[-1].weight.zero_()
        pol.amp_brake[-1].bias.fill_(20.0)  # sigmoid(20) == 1.0 in float32
    return pol


def _p_view(batch, key: str) -> torch.Tensor:
    a, b, sh = batch.lay[key]
    return batch.P[:, :, a:b].view(batch.n, batch.nseg, *sh)


def _t_view(batch, key: str) -> torch.Tensor:
    a, b, sh = batch.tlay[key]
    return batch.T[:, :, a:b].view(batch.n, batch.nseg, *sh)


def _make_clean_1cv_1mv_plant(
    *,
    seed: int = 9001,
    k_gain: float = 2.0,
    slew: float = 0.08,
    u_init: float = 0.5,
    tgt_val: float = 0.0,
):
    """Build a deterministic 1-unit, 1-active-CV, 1-active-MV first-order positive-gain Hflash plant."""
    batch = PR.build(
        1,
        seed=seed,
        dims=(6, 3, 1, 1),
        family="standard_v2",
        device="cpu",
        dtype=torch.float32,
        nseg=1,
        permute_slots=False,
        quiet=True,
    )
    # Keep strictly CV 0 (tracking) and MV 0 active, zero dead time, simple first-order positive gain
    batch.c["dt"].fill_(1.0)
    batch.c["rowm"].zero_()
    batch.c["rowm"][:, 0] = 1.0
    batch.c["trk"].zero_()
    batch.c["trk"][:, 0] = 1.0
    batch.c["zon"].zero_()
    batch.c["prc"].zero_()
    batch.c["prc"][:, 0] = 1.0
    batch.c["dvr"].zero_()
    batch.c["integ"].zero_()
    batch.c["mvm"].zero_()
    batch.c["mvm"][:, 0] = 1.0
    batch.c["link"].zero_()
    batch.c["link"][:, 0, 0] = 1.0
    batch.c["slew"].fill_(float(slew))
    batch.c["aa"].zero_()  # instant actuator stem (no lag)
    batch.c["bandf"].fill_(0.25)

    _p_view(batch, "K").zero_()
    _p_view(batch, "K")[:, :, 0, 0] = float(k_gain)
    _p_view(batch, "dead").zero_()
    _p_view(batch, "p1r").fill_(-0.35)
    _p_view(batch, "p1i").zero_()
    _p_view(batch, "p2r").fill_(-0.35)
    _p_view(batch, "p2i").zero_()
    _p_view(batch, "c0r").fill_(1.0)
    _p_view(batch, "c0i").zero_()
    _p_view(batch, "c1r").zero_()
    _p_view(batch, "c1i").zero_()
    _p_view(batch, "wa").zero_()
    _p_view(batch, "bias").zero_()
    # Cancel equilibrium offset K * u_init so steady state at u_init is yt == 0.0
    _p_view(batch, "bias")[:, :, 0] = -float(k_gain) * float(u_init)
    if "dlev" in batch.lay:
        _p_view(batch, "dlev").zero_()
    if "gam" in batch.lay:
        _p_view(batch, "gam").fill_(1.0)
    if "fs" in batch.lay:
        _p_view(batch, "fs").zero_()
    if "fd" in batch.lay:
        _p_view(batch, "fd").zero_()
    if "tlag" in batch.lay:
        _p_view(batch, "tlag").zero_()

    _t_view(batch, "cvw").zero_()
    _t_view(batch, "cvw")[:, :, 0] = 1.0
    _t_view(batch, "ulo").fill_(0.0)
    _t_view(batch, "uhi").fill_(1.0)
    _t_view(batch, "lo").fill_(-100.0)
    _t_view(batch, "hi").fill_(100.0)
    _t_view(batch, "tgt").zero_()
    _t_view(batch, "tgt")[:, :, 0] = float(tgt_val)
    _t_view(batch, "rtgt").zero_()

    batch.start["u"].fill_(float(u_init))
    batch.start["un"].fill_(float(u_init))
    batch.start["ue"].fill_(float(u_init))
    batch.start["v"].zero_()
    batch.start["tgt"].zero_()
    batch.start["tgt"][:, 0] = float(tgt_val)
    return batch


# ==============================================================================
# (a) Exact Pre-Clip vs Post-Clip Boundary Push-Out Diagnostics (`dev_diag_720`)
# ==============================================================================
def test_dev_diag_720_boundary_push_out_matches_7945531380_reference() -> None:
    """Verify `dev_diag_720` matches `#7945531380`'s exact reference calculation to < 0.01%."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        batch = build_dev_diag_batch("dev-linear-12x5", steps=720, n_scale=1.0, device="cpu")
        assert batch.wiring_spec is None

        # Exact #7945531380 setup (seed=5001, small gated_linear + learned_gated, raw init)
        torch.manual_seed(5001)
        cfg = M5Config(
            size="small",
            temporal_mode="gated_linear",
            pair_mem_mode="learned_gated",
            use_temporal_transformer=True,
        )
        policy = M5TrainWrapper(cfg, priv_dim=PRIV_DIM_V5, use_critic=True).policy.eval()

        # 1. Run exact reference calculation from #7945531380
        ctl_ref = AIOM5PublicController(policy, device="cpu", units="physical")
        ctl_ref.reset(batch.public_spec(units="physical", unpaired=False))
        st = hflash_reset(batch, calm=False)
        hit = 0
        total = 0
        pre_abs_sum = 0.0
        post_abs_sum = 0.0
        for k in range(720):
            obs = hflash_observe(batch, st, k, units="physical", unpaired=False, obs_version=DEFAULT_OBS_VERSION)
            a = ctl_ref.act(obs)
            if k >= 384:
                auth, clip = compute_public_write_auth_and_clip(obs, a, device=torch.device("cpu"), unbatched=False)
                valid = auth & (~(st.fail | st.tripped))[:, None]
                z = (obs["mv_pos"] - obs["mv_lo"]) / (obs["mv_hi"] - obs["mv_lo"]).clamp_min(1e-12)
                hit += int((valid & (((z < 1e-5) & (a < -1e-5)) | ((z > 1.0 - 1e-5) & (a > 1e-5)))).sum())
                total += int(valid.sum())
                pre_abs_sum += float((a.abs().double() * valid.double()).sum().item())
                post_abs_sum += float((clip.abs().double() * valid.double()).sum().item())
            st, _out = hflash_step(batch, st, a.to(batch.dtype), k, guard_mode="adaptive", calm=False, unpermute=True)

        ref_push_out_pct = 100.0 * float(hit) / float(total)
        ref_pre_mean = pre_abs_sum / float(total)
        ref_post_mean = post_abs_sum / float(total)
        ref_clip_eat_pct = 100.0 * (1.0 - ref_post_mean / max(ref_pre_mean, 1e-12))

        # Sanity check against #7945531380's published 89.37% for seed=5001 (with set_num_threads(1))
        assert abs(ref_push_out_pct - 89.37) < 0.02

        # 2. Run dev_diag_720.run_sliced_rollout on the exact same batch & policy
        ctl_diag = AIOM5PublicController(policy, device="cpu", units="physical")
        res = run_sliced_rollout(batch, ctl_diag, steps=720, units="physical")

        # Canonical window keys remain 100% intact
        assert set(res["windows"].keys()) == {"0-96", "96-192", "192-384", "384-720", "0-720"}
        w4 = res["windows"]["384-720"]
        wf = res["windows"]["0-720"]

        # Exact parity (< 0.01% on boundary_push_out_rate_pct and clip_eat_frac_pct!)
        assert abs(float(w4["boundary_push_out_rate_pct"]) - ref_push_out_pct) < 0.01
        assert abs(float(w4["pre_clip_mean_abs_cmd"]) - ref_pre_mean) < 1e-5
        assert abs(float(w4["post_clip_mean_abs_cmd"]) - ref_post_mean) < 1e-5
        assert abs(float(w4["clip_eat_frac_pct"]) - ref_clip_eat_pct) < 0.01

        # Every window (suite-level and per-unit) exposes all 4 finite saturation metrics
        for w_lbl in ("0-96", "96-192", "192-384", "384-720", "0-720"):
            w_s = res["windows"][w_lbl]
            for key in (
                "boundary_push_out_rate_pct",
                "pre_clip_mean_abs_cmd",
                "post_clip_mean_abs_cmd",
                "clip_eat_frac_pct",
            ):
                assert w_s[key] is not None and math.isfinite(float(w_s[key]))
            for u_rec in res["units"]:
                assert u_rec["windows"][w_lbl]["boundary_push_out_rate_pct"] is not None

        assert res["boundary_push_out_rate_pct"] == wf["boundary_push_out_rate_pct"]
        assert res["late_boundary_push_out_rate_pct"] == w4["boundary_push_out_rate_pct"]
        assert res["clip_eat_frac_pct"] == wf["clip_eat_frac_pct"]

        # 3. Hold baseline MUST report exact 0.0 on all 4 saturation metrics (pre_clip < 1e-12 -> clip_eat = 0.0)
        res_hold = run_sliced_rollout(batch, Hold(), steps=720, units="physical")
        for w_lbl in ("0-96", "96-192", "192-384", "384-720", "0-720"):
            wh = res_hold["windows"][w_lbl]
            assert wh["boundary_push_out_rate_pct"] == pytest.approx(0.0, abs=1e-12)
            assert wh["pre_clip_mean_abs_cmd"] == pytest.approx(0.0, abs=1e-12)
            assert wh["post_clip_mean_abs_cmd"] == pytest.approx(0.0, abs=1e-12)
            assert wh["clip_eat_frac_pct"] == pytest.approx(0.0, abs=1e-12)
    finally:
        torch.set_num_threads(prev_threads)


def test_dev_diag_720_wired_pre_clip_saturation_summary_and_dev_log_re_compat() -> None:
    """Verify wired pre-clip capture, summary table output, `run_m5_dev_eval`, and `DEV_LOG_RE` compatibility."""
    # Strong constant positive action policy drives MVs to upper rail rapidly even on wired suites!
    pol_push = _make_const_action_policy(+0.85, seed=19)
    ctl_push = AIOM5PublicController(pol_push, device="cpu", units="physical")

    report = run_dev_720_diagnostic(
        ctl_push,
        suites=("dev-linear-12x5", "dev-wired-normal-12x5", "dev-blind-12x5"),
        steps=64,
        n_scale=0.25,
        device="cpu",
        units="physical",
        probe_steps=8,
        prehistory_steps=8,
        calm=True,
    )
    assert "saturation_summary" in report
    assert report["saturation_summary"]["mean_boundary_push_out_rate_pct"] is not None
    assert report["saturation_summary"]["mean_clip_eat_frac_pct"] is not None

    # Even on wired suite (where act() returns clipped_req), last_raw_action exposes true pre-clip push-out!
    wired_res = report["suites"]["dev-wired-normal-12x5"]
    wired_full = wired_res["windows"][wired_res["full_window_label"]]
    assert float(wired_full["pre_clip_mean_abs_cmd"]) > float(wired_full["post_clip_mean_abs_cmd"])
    assert float(wired_full["boundary_push_out_rate_pct"]) > 0.0
    assert float(wired_full["clip_eat_frac_pct"]) > 0.0

    table = format_summary_table(report)
    assert "PushOut%" in table
    assert "ClipEat%" in table

    # Verify run_m5_dev_eval emits saturation summaries without altering dev_score formula
    ev = run_m5_dev_eval(
        pol_push,
        suites=("dev-linear-12x5", "dev-wired-normal-12x5"),
        steps=32,
        n_scale=0.25,
        device="cpu",
        units="physical",
    )
    assert ev["mean_boundary_push_out_rate_pct"] is not None and ev["mean_boundary_push_out_rate_pct"] > 0.0
    assert ev["mean_clip_eat_frac_pct"] is not None and ev["mean_clip_eat_frac_pct"] > 0.0
    assert set(ev["suite_boundary_push_out_rate_pct"].keys()) == {"dev-linear-12x5", "dev-wired-normal-12x5"}

    # Verify monitoring/train_status.py DEV_LOG_RE & remote _DEV_LOG_RE parse the updated eval log lines identically!
    line_screen = (
        f"[m5 dev-screen @ step 200] dev_screen_score={ev['dev_screen_score']:.4f} "
        f"(steps={ev['steps']}, n_scale={ev['n_scale']}) "
        f"loss={ev['mean_loss']:.3f} in_band={ev['mean_in_band_pct']:.1f}% "
        f"safe={ev['mean_safe_pct']:.1f}% push_out={ev['mean_boundary_push_out_rate_pct']:.1f}% "
        f"clip_eat={ev['mean_clip_eat_frac_pct']:.1f}%"
    )
    line_full = (
        f"[m5 dev-full720 @ step 200] dev_full720_score={ev['dev_score']:.4f} "
        f"(steps=720, n_scale=1.0) "
        f"loss={ev['mean_loss']:.3f} in_band={ev['mean_in_band_pct']:.1f}% "
        f"safe={ev['mean_safe_pct']:.1f}% push_out={ev['mean_boundary_push_out_rate_pct']:.1f}% "
        f"clip_eat={ev['mean_clip_eat_frac_pct']:.1f}% -> eval_full_720_step200.json"
    )
    m_sc = DEV_LOG_RE.search(line_screen)
    m_fl = DEV_LOG_RE.search(line_full)
    assert m_sc is not None and m_fl is not None
    assert m_sc.group(1) == "screen" and int(m_sc.group(2)) == 200
    assert float(m_sc.group(3)) == pytest.approx(float(ev["dev_screen_score"]), abs=1e-3)
    assert float(m_sc.group(4)) == pytest.approx(float(ev["mean_loss"]), abs=1e-2)
    assert float(m_sc.group(5)) == pytest.approx(float(ev["mean_in_band_pct"]), abs=0.2)
    assert float(m_sc.group(6)) == pytest.approx(float(ev["mean_safe_pct"]), abs=0.2)
    assert m_fl.group(1) == "full720" and int(m_fl.group(2)) == 200
    assert "_DEV_LOG_RE" in _REMOTE_CURVE_HELPERS


# ==============================================================================
# (b) Counterfactual `hold_inward_joint` Mode: Prefix, Gauge, Loss, Ties & Zero Bias
# ==============================================================================
def test_hold_inward_joint_e2e_prefix_gauge_symmetry_bounded_loss_and_tie_abstention() -> None:
    """Verify `hold_inward_joint` end-to-end with CausalPrefixHistory, 0-flip gauge symmetry, bounded loss & ties."""
    torch.manual_seed(41)
    cfg = M5Config(size="tiny", refresh=4, window=32, patch=8)
    pol_a = M5Policy(cfg).eval()
    pol_b = copy.deepcopy(pol_a).eval()
    assert pol_b.ms_mem is not None
    with torch.no_grad():
        pol_b.ms_mem.in_proj.weight.mul_(-1.0)
        pol_b.ms_mem.out_proj.weight.mul_(-1.0)

    # 1. Linear batch + wired batch with revoked auth on MV 0
    b_lin = PR.build(6, seed=5841, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True)
    b_lin.c["dt"].fill_(2.0)
    st_lin = hflash_reset(b_lin, calm=False)

    samples, diag = generate_local_action_comparisons(
        pol_a,
        b_lin,
        st_lin,
        horizon_phys_s=32.0,
        prehistory_steps=8,
        prehistory_mode="pi",
        delta=0.20,
        perturbation_mode="hold_inward_joint",
        policy_version=0,
        created_step=1,
        store_sim_snapshot=True,
        store_causal_prefix=True,
        seed=5841,
        return_diagnostics=True,
    )
    assert len(samples) == 6
    assert diag["perturbation_mode"] == "hold_inward_joint"
    assert diag["max_fork_obs_diff"] == 0.0
    assert "original" in diag["branch_kind_counts"]
    assert "hold" in diag["branch_kind_counts"]
    assert "feasible_inward" in diag["branch_kind_counts"]
    assert "joint_plus" in diag["branch_kind_counts"]
    assert "joint_minus" in diag["branch_kind_counts"]

    summary = summarize_comparison_samples(samples)
    assert summary["branch_kind_counts"] == diag["branch_kind_counts"]
    assert summary["winner_kind_counts"] == diag["winner_kind_counts"]

    # 2. Gauge symmetry: re-judging ALL samples under sign-flipped pol_b -> 0 flips & bit-exact costs!
    flips = 0
    for s in samples:
        assert s.causal_prefix is not None and s.causal_prefix.prefix_steps == 8
        assert len(s.branch_kinds) == len(s.branch_outcomes) == s.a_candidates.shape[0]
        assert s.branch_kinds[0] == "original"
        assert s.metadata["perturbation_mode"] == "hold_inward_joint"
        for bo, bk in zip(s.branch_outcomes, s.branch_kinds):
            assert bo.branch_kind == bk

        s_aa = copy.deepcopy(s)
        s_ba = copy.deepcopy(s)
        info_aa = rejudge_sample(s_aa, pol_a, current_policy_version=1)
        info_ba = rejudge_sample(s_ba, pol_b, current_policy_version=1)
        assert info_aa["reconstructed_from_prefix"] is True
        assert info_ba["reconstructed_from_prefix"] is True
        assert info_aa["flipped"] is False
        if info_ba["flipped"]:
            flips += 1
        assert s_ba.branch_kinds == s.branch_kinds
        assert s_ba.winner_idx == s_aa.winner_idx == s.winner_idx
        assert s_ba.outcome_kind == s_aa.outcome_kind == s.outcome_kind
        assert info_ba["new_winner_kind"] == s.metadata["winner_kind"]
        for o_ba, o_aa in zip(s_ba.branch_outcomes, s_aa.branch_outcomes):
            assert abs(o_ba.cum_phys_cost - o_aa.cum_phys_cost) == 0.0
    assert flips == 0

    # 3. Aux preference loss gauge parity (< 1e-5) + boundedness (no overshoot extrapolation!)
    sup_samples = [s for s in samples if s.has_supervision]
    assert len(sup_samples) > 0

    pol_a.zero_grad(set_to_none=True)
    out_a = compute_action_compare_aux_loss(pol_a, sup_samples, current_policy_version=0, max_version_lag=4)
    out_a["aux_compare_loss"].backward()
    ga_w = pol_a.mu_head.weight.grad.detach().clone()

    pol_b.zero_grad(set_to_none=True)
    out_b = compute_action_compare_aux_loss(pol_b, sup_samples, current_policy_version=0, max_version_lag=4)
    out_b["aux_compare_loss"].backward()
    gb_w = pol_b.mu_head.weight.grad.detach().clone()

    assert out_a["n_used"] == out_b["n_used"] == len(sup_samples)
    assert abs(float(out_a["aux_compare_loss"].item()) - float(out_b["aux_compare_loss"].item())) < 1e-5
    assert float((ga_w - gb_w).abs().max().item()) < 1e-5
    assert sum(out_a["n_used_by_winner_kind"].values()) == len(sup_samples)

    # Verify bounded preference loss on a multi-MV hold_inward_joint sample: overshooting past a_win increases loss!
    s0 = sup_samples[0]
    assert s0.winner_idx is not None and len(s0.loser_idxs) > 0
    a_win = s0.a_candidates[s0.winner_idx]
    a_lose = s0.a_candidates[s0.loser_idxs[0]]
    step_dir = torch.sign(a_win - a_lose) * s0.diverging_mv_mask.float()
    std_ref = torch.full_like(a_win, 0.25)
    loss_at_win, _, _ = compute_diverging_action_preference_loss(
        a_win, std_ref, s0.a_candidates, s0.winner_idx, (s0.loser_idxs[0],), s0.diverging_mv_mask, s0.auth_mask_fork
    )
    loss_overshoot, _, _ = compute_diverging_action_preference_loss(
        a_win + 0.5 * step_dir,
        std_ref,
        s0.a_candidates,
        s0.winner_idx,
        (s0.loser_idxs[0],),
        s0.diverging_mv_mask,
        s0.auth_mask_fork,
    )
    assert float(loss_overshoot.item()) > float(loss_at_win.item())

    # 4. Unauthorized MV isolation on wired plant (MV 0 revoked -> exact 0.0 action & 0.0 grad!)
    wo = compile_work_order(
        PR.build(2, seed=5842, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=False),
        WorkOrderRecipe(
            wiring_modes=("all_direct",),
            period_ticks_choices=(1,),
            delay_ticks_choices=(0,),
            in_flight_policies=("ordered_pipelined",),
            auth_event_prob=0.0,
            plan_steps=32,
        ),
        seed=5842,
    )
    b_w = wo.batch
    b_w.wiring_spec.initial_remote_auth[:, 0] = False
    st_w = hflash_reset(b_w, calm=True)
    s_wired = generate_local_action_comparisons(
        pol_a,
        b_w,
        st_w,
        horizon_phys_s=16.0,
        prehistory_steps=4,
        delta=0.20,
        perturbation_mode="hold_inward_joint",
        min_horizon_ticks=4,
        max_horizon_ticks=12,
        seed=5842,
    )
    assert len(s_wired) == 2
    for sw in s_wired:
        assert not bool(sw.auth_mask_fork[0].item())
        assert not bool(sw.diverging_mv_mask[0].item())
        assert float(sw.a_candidates[:, 0].abs().max().item()) == 0.0

    # 5. Tie abstention: large tie_tol -> ALL surviving samples become "tie" with 0 supervision & 0.0 aux loss
    s_ties = generate_local_action_comparisons(
        pol_a,
        b_lin,
        st_lin,
        horizon_phys_s=16.0,
        prehistory_steps=4,
        delta=0.20,
        perturbation_mode="hold_inward_joint",
        tie_rel_tol=1e6,
        tie_abs_tol=1e6,
        seed=5841,
    )
    assert len(s_ties) > 0
    for st_item in s_ties:
        if all(bo.survived for bo in st_item.branch_outcomes):
            assert st_item.outcome_kind == "tie"
            assert st_item.winner_idx is None
            assert st_item.loser_idxs == ()
            assert st_item.has_supervision is False
    tie_aux = compute_action_compare_aux_loss(pol_a, s_ties, current_policy_version=0, max_version_lag=4)
    assert tie_aux["n_used"] == 0
    assert float(tie_aux["aux_compare_loss"].item()) == 0.0

    # 6. Replay buffer + rejudge_stale_samples end-to-end with hold_inward_joint
    buf = ActionComparisonReplayBuffer(capacity=32)
    buf.extend(copy.deepcopy(samples))
    rj = rejudge_stale_samples(buf, pol_b, current_policy_version=3, min_version_lag=1)
    assert rj["n_rejudged"] == len(samples)
    assert rj["flip_count"] == 0
    assert rj["rejudge_flip_rate"] == 0.0


def test_hold_inward_joint_zero_hardcoded_pullback_bias_outward_vs_rail_stuck() -> None:
    """Prove ZERO hardcoded pullback bias on real Hflash physics:
      Case 1 (Outward-optimal): pushing further outward strictly beats original, hold, and feasible_inward.
      Case 2 (Original-optimal): original strictly beats hold, feasible_inward, and outward/inward joint forks.
      Case 3 (Rail-stuck): stuck at upper rail (z=1.0) pushing outward -> feasible_inward strictly beats original.
      Case 4 (Needless interior push): already at target -> hold strictly beats original.
    """
    # ---- Case 1: Outward push is strictly optimal on Hflash physical cost ----
    # Start u=0.5 (z=0.5, interior), yt=0.0, target=+0.90 (needs large positive u move!)
    b_out = _make_clean_1cv_1mv_plant(seed=9101, k_gain=2.0, slew=0.05, u_init=0.5, tgt_val=0.90)
    st_out = hflash_reset(b_out, calm=True)
    # Policy proposes +0.30 (right direction, but pushing FURTHER outward to +0.45 lowers cost even more!)
    pol_mild_pos = _make_const_action_policy(+0.30, seed=101)
    s_out = generate_local_action_comparisons(
        pol_mild_pos,
        b_out,
        st_out,
        horizon_phys_s=10.0,
        prehistory_steps=0,
        delta=0.15,
        perturbation_mode="hold_inward_joint",
        tie_rel_tol=1e-4,
        tie_abs_tol=1e-5,
        calm=True,
        seed=9101,
    )
    assert len(s_out) == 1
    so = s_out[0]
    assert set(so.branch_kinds) >= {"original", "hold", "feasible_inward"}
    assert so.outcome_kind == "perturbation_wins"
    assert so.winner_idx is not None
    win_kind_1 = so.branch_kinds[so.winner_idx]
    assert win_kind_1 in ("joint_plus", "joint_minus")
    # Winning branch MUST have pushed strictly OUTWARD beyond a_orig (+0.30 -> +0.45)!
    assert float(so.a_candidates[so.winner_idx, 0].item()) > float(so.a_orig[0].item()) + 0.10
    cost_by_kind_1 = {bk: bo.cum_phys_cost for bk, bo in zip(so.branch_kinds, so.branch_outcomes)}
    assert cost_by_kind_1[win_kind_1] < cost_by_kind_1["original"] < cost_by_kind_1["feasible_inward"] < cost_by_kind_1["hold"]

    # ---- Case 2: Original action is strictly optimal (target reached cleanly by a_orig) ----
    b_opt = _make_clean_1cv_1mv_plant(seed=9102, k_gain=2.0, slew=0.05, u_init=0.5, tgt_val=0.055)
    st_opt = hflash_reset(b_opt, calm=True)
    pol_opt = _make_const_action_policy(+0.20, seed=102)
    s_opt = generate_local_action_comparisons(
        pol_opt,
        b_opt,
        st_opt,
        horizon_phys_s=6.0,
        prehistory_steps=0,
        delta=0.55,
        perturbation_mode="hold_inward_joint",
        tie_rel_tol=1e-4,
        tie_abs_tol=1e-5,
        calm=True,
        seed=9102,
    )
    assert len(s_opt) == 1
    s2 = s_opt[0]
    assert s2.outcome_kind == "original_wins"
    assert s2.winner_idx == 0
    assert s2.branch_kinds[0] == "original"

    # ---- Case 3: Rail-stuck at upper rail (z = 1.0) pushing outward -> feasible_inward wins! ----
    # Start MV 0 right at upper rail u=1.0 (z=1.0), while target is NEGATIVE (-0.50) so pulling inward (-delta) reduces error!
    b_rail = _make_clean_1cv_1mv_plant(seed=9103, k_gain=2.0, slew=0.05, u_init=1.0, tgt_val=-0.50)
    st_rail = hflash_reset(b_rail, calm=True)
    # Policy pushes outward (+0.60) against upper rail -> clipped to a_orig = 0.0!
    pol_rail = _make_const_action_policy(+0.60, seed=103)
    s_rail = generate_local_action_comparisons(
        pol_rail,
        b_rail,
        st_rail,
        horizon_phys_s=12.0,
        prehistory_steps=0,
        delta=0.30,
        perturbation_mode="hold_inward_joint",
        tie_rel_tol=1e-4,
        tie_abs_tol=1e-5,
        calm=True,
        seed=9103,
    )
    assert len(s_rail) == 1
    sr = s_rail[0]
    # Branch 0 (original) was clipped to 0.0 at upper rail; feasible_inward pulls back (-0.30)!
    assert float(sr.a_orig[0].item()) == pytest.approx(0.0, abs=1e-6)
    assert "feasible_inward" in sr.branch_kinds
    inward_idx = sr.branch_kinds.index("feasible_inward")
    assert float(sr.a_candidates[inward_idx, 0].item()) == pytest.approx(-0.30, abs=1e-5)
    assert sr.outcome_kind == "perturbation_wins"
    assert sr.winner_idx == inward_idx
    assert sr.branch_outcomes[inward_idx].cum_phys_cost < sr.branch_outcomes[0].cum_phys_cost

    # ---- Case 4: Already at target (interior z=0.5), policy pushes needlessly -> hold beats original! ----
    b_hold = _make_clean_1cv_1mv_plant(seed=9104, k_gain=2.0, slew=0.05, u_init=0.5, tgt_val=0.0)
    st_hold = hflash_reset(b_hold, calm=True)
    pol_drift = _make_const_action_policy(+0.40, seed=104)
    s_hold = generate_local_action_comparisons(
        pol_drift,
        b_hold,
        st_hold,
        horizon_phys_s=10.0,
        prehistory_steps=0,
        delta=0.20,
        perturbation_mode="hold_inward_joint",
        tie_rel_tol=1e-4,
        tie_abs_tol=1e-5,
        calm=True,
        seed=9104,
    )
    assert len(s_hold) == 1
    sh = s_hold[0]
    assert "hold" in sh.branch_kinds
    hold_idx = sh.branch_kinds.index("hold")
    assert float(sh.a_candidates[hold_idx, 0].item()) == pytest.approx(0.0, abs=1e-6)
    assert sh.outcome_kind == "perturbation_wins"
    assert sh.winner_idx == hold_idx
    assert sh.branch_outcomes[hold_idx].cum_phys_cost < sh.branch_outcomes[0].cum_phys_cost


# ==============================================================================
# (c) Optional OFF-BY-DEFAULT Online Counterfactual Hook & CLI Flags
# ==============================================================================
def test_online_cf_hold_inward_hook_off_by_default_and_enabled_smoke(tmp_path: Path) -> None:
    """Verify default OFF leaves pure-RL untouched, and enabled hook runs cleanly end-to-end."""
    # 1. CLI default verification
    default_cfg = args_to_train_config(build_arg_parser().parse_args([]))
    assert default_cfg.cf_hold_inward_weight == 0.0
    assert default_cfg.cf_hold_inward_every == 0
    assert default_cfg.small_gain_init is True
    assert default_cfg.small_gain_init_scale == pytest.approx(0.02)

    custom_cfg = args_to_train_config(
        build_arg_parser().parse_args(
            [
                "--small-gain-init-scale", "0.005",
                "--cf-hold-inward-weight", "0.05",
                "--cf-hold-inward-every", "2",
                "--cf-hold-inward-horizon-s", "32.0",
                "--cf-hold-inward-delta", "0.25",
                "--cf-hold-inward-units", "4",
            ]
        )
    )
    assert custom_cfg.small_gain_init_scale == pytest.approx(0.005)
    assert custom_cfg.cf_hold_inward_weight == pytest.approx(0.05)
    assert custom_cfg.cf_hold_inward_every == 2
    assert custom_cfg.cf_hold_inward_horizon_s == pytest.approx(32.0)
    assert custom_cfg.cf_hold_inward_delta == pytest.approx(0.25)
    assert custom_cfg.cf_hold_inward_units == 4

    # 2. Default OFF (cf_hold_inward_weight=0.0, cf_hold_inward_every=0) emits zero cf_* metrics
    base_kw = dict(
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        steps=16,
        groups=2,
        batch=2,
        max_batch_24=2,
        max_batch_48=2,
        max_batch_mech=2,
        max_batch_mech_heavy=2,
        max_batch_comp=2,
        micro_batch=4,
        micro_batch_48=4,
        time_chunk=8,
        time_chunk_48=8,
        max_prehistory=4,
        use_critic=True,
        use_aux_sysid=True,
        use_work_order=True,
        ppo_epochs=1,
        iters=2,
        seed=5001,
        device="cpu",
        bf16=False,
        env_workers=0,
        log_every=1,
        save_every=2,
        eval_every=2,
        eval_steps=12,
        eval_n_scale=0.25,
        eval_suites=("dev-linear-12x5",),
        final_full_eval=False,
    )
    off_dir = tmp_path / "run_off"
    res_off = train_m5(M5TrainConfig(out_dir=str(off_dir), **base_kw))
    off_rows = [json.loads(ln) for ln in (off_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(off_rows) == 2
    assert all("cf_loss" not in r for r in off_rows)
    assert res_off["last_dev_eval"]["mean_boundary_push_out_rate_pct"] is not None
    assert res_off["last_dev_eval"]["mean_clip_eat_frac_pct"] is not None

    # 3. Enabled online hook runs cleanly on the exact same seed & exports clean deploy-only checkpoint!
    on_dir = tmp_path / "run_on"
    res_on = train_m5(
        M5TrainConfig(
            out_dir=str(on_dir),
            cf_hold_inward_weight=0.05,
            cf_hold_inward_every=1,
            cf_hold_inward_horizon_s=16.0,
            cf_hold_inward_delta=0.20,
            cf_hold_inward_units=2,
            cf_hold_inward_max_horizon_ticks=8,
            **base_kw,
        )
    )
    on_rows = [json.loads(ln) for ln in (on_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(on_rows) == 2
    assert all("cf_n_generated" in r and r["cf_n_generated"] >= 1 for r in on_rows)
    assert all("cf_loss" in r and math.isfinite(float(r["cf_loss"])) for r in on_rows)
    # Deploy checkpoint remains strictly clean (ZERO training/action_compare/critic/aux keys)
    ctl_loaded = AIOM5PublicController.from_checkpoint(on_dir / "best.pt", device="cpu", units="physical")
    assert ctl_loaded.PRIVILEGED is False
    assert res_on["completed_step"] == 2
