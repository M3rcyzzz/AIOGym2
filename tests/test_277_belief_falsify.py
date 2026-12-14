"""Verification & falsification tests for #277 (OnlineBeliefModuleM3 & 5-way counterfactual harness)."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import hflash
from aio.belief_falsify import (
    build_collinear_actuator_pair,
    build_counterfactual_plant_pair,
    run_five_way_belief_falsification,
    verify_toy_ab_bounds,
)
from aio.m2_net import CF_M2, MF_M3
from aio.m3_net import (
    AIOM3Controller,
    AIOM3Net,
    load_aio_m3_policy,
    resolve_aio_m3_policy_cfg,
    save_aio_m3_ckpt,
)
from hflash.bench.audit import _contains_forbidden_ref
from hflash.protocol.obs import PublicSpec, build_obs


def test_277_toy_ab_exact_rational_bounds() -> None:
    res = verify_toy_ab_bounds()
    assert abs(res["plant_ab"]["informed"] - 0.5125) < 1e-12
    assert abs(res["plant_ab"]["uninformed"] - 1.0) < 1e-12
    assert abs(res["plant_ab"]["swapped"] - 4.8875) < 1e-12
    assert abs(res["probes"]["0.25"]["total"] - 0.7125) < 1e-12
    assert abs(res["probes"]["0.50"]["total"] - 1.3125) < 1e-12
    assert abs(res["continuation_ab"]["informed"] - 4.41875) < 1e-12
    assert abs(res["continuation_ab"]["uninformed"] - 5.0) < 1e-12


def test_277_belief_seq_step_parity_gating_and_controls() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(2771)
    B, T, ncv, nmv = 2, 24, 6, 3
    net = AIOM3Net(
        d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2,
        window=32, lags=(1, 2, 4, 8), max_lag=8, use_belief=True,
        d_belief_node=32, d_belief_edge=12,
    ).eval()

    # Build synthetic sequence with fresh steps, held slow-analyzer steps (age>0),
    # out-of-window ancient lab arrival (age=20 -> 0), unconfirmed MV steps, and saturated MV steps.
    cv_f = torch.randn(B, T, ncv, CF_M2) * 0.4
    mv_f = torch.randn(B, T, nmv, MF_M3) * 0.4
    pair = torch.zeros(B, T, ncv, nmv)
    for j in range(nmv):
        pair[:, :, j, j] = 1.0
    cm = torch.ones(B, T, ncv)
    mm = torch.ones(B, T, nmv)

    # Set valid known / age / confirmed / sat channels explicitly
    cv_f[..., 16] = 1.0  # cv_known
    cv_f[..., 17] = 0.0  # log1p(age=0) -> fresh
    # Hold CV 0 for steps 5..8 (age=1..4), then fresh arrival at step 9 (delayed in-window!)
    for idx_k, age_v in enumerate((1.0, 2.0, 3.0, 4.0), start=5):
        cv_f[:, idx_k, 0, 17] = float(torch.log1p(torch.tensor(age_v)))
    # Hold CV 1 with age=20 at step 14, then fresh at step 15 (out-of-window!)
    cv_f[:, 14, 1, 17] = float(torch.log1p(torch.tensor(20.0)))
    cv_f[:, 15, 1, 17] = 0.0

    mv_f[..., 14] = 0.0  # mv_sat_can
    mv_f[..., 15] = 1.0  # mv_confirmed
    mv_f[:, 10, 0, 15] = 0.0   # unconfirmed MV 0 at t=10
    mv_f[:, 11, 1, 14] = 1.0   # saturated MV 1 at t=11

    # 1. Exact forward_seq == forward_step parity (1x AND 2x dual slots!)
    for dual_flag in (False, True):
        dual_mv = torch.full((B, T, nmv), dual_flag, dtype=torch.bool)
        s_sign = torch.ones(B, T, nmv)
        s_sign[1, :, 0] = -1.0
        with torch.no_grad():
            mu_seq, lstd_seq, *_ = net.forward_seq(
                cv_f, mv_f, pair, cm, mm, dual_mv=dual_mv, canonical_sign=s_sign, force_dual=dual_flag
            )
            st = None
            mu_steps = []
            for t in range(T):
                mt, _, _, _, _, st = net.forward_step(
                    cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], st,
                    dual_mv=dual_mv[:, t], canonical_sign=s_sign[:, t], force_dual=dual_flag,
                )
                mu_steps.append(mt)
            mu_step = torch.stack(mu_steps, dim=1)
        max_diff = float((mu_seq - mu_step).abs().max().item())
        assert max_diff < 1e-4, f"forward_seq vs forward_step diff={max_diff} (dual={dual_flag})"

    # 2. Verify held CV does NOT update slow CV or slow edge belief; out-of-window does NOT update slow CV;
    #    unconfirmed/saturated MV does NOT update slow edge belief; freeze_belief keeps state bit-identical!
    assert net.belief_mod is not None
    with torch.no_grad():
        st = None
        for t in range(5):
            _, _, _, _, _, st = net.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], st)
        assert st is not None and st.belief is not None
        z_cv_s_before_hold = st.belief.z_cv_slow[:, 0].clone()
        z_ed_s_before_hold = st.belief.z_edge_slow[:, 0].clone()
        # Step 5 has CV 0 held (age=1): slow CV 0 & slow edge row 0 MUST NOT move!
        _, _, _, _, _, st5 = net.forward_step(cv_f[:, 5], mv_f[:, 5], pair[:, 5], cm[:, 5], mm[:, 5], st)
        assert st5.belief is not None
        assert torch.equal(st5.belief.z_cv_slow[:, 0], z_cv_s_before_hold)
        assert torch.equal(st5.belief.z_edge_slow[:, 0], z_ed_s_before_hold)

        # Advance to step 14 (CV 1 has age=20), then step 15 (fresh arrival with lag=21 > 16 -> out-of-window!)
        st_cur = st5
        for t in range(6, 15):
            _, _, _, _, _, st_cur = net.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], st_cur)
        assert st_cur.belief is not None
        z_cv1_before_oow = st_cur.belief.z_cv_slow[:, 1].clone()
        _, _, _, _, _, st15 = net.forward_step(cv_f[:, 15], mv_f[:, 15], pair[:, 15], cm[:, 15], mm[:, 15], st_cur)
        assert st15.belief is not None
        assert torch.equal(st15.belief.z_cv_slow[:, 1], z_cv1_before_oow)

        # Step 10 (MV 0 unconfirmed) & Step 11 (MV 1 saturated) must NOT update slow edge column!
        st_u = st5
        for t in range(6, 10):
            _, _, _, _, _, st_u = net.forward_step(cv_f[:, t], mv_f[:, t], pair[:, t], cm[:, t], mm[:, t], st_u)
        assert st_u.belief is not None
        z_ed_col0_pre = st_u.belief.z_edge_slow[:, :, 0].clone()
        z_mv0_pre = st_u.belief.z_mv_slow[:, 0].clone()
        _, _, _, _, _, st10 = net.forward_step(cv_f[:, 10], mv_f[:, 10], pair[:, 10], cm[:, 10], mm[:, 10], st_u)
        assert st10.belief is not None
        assert torch.equal(st10.belief.z_edge_slow[:, :, 0], z_ed_col0_pre)
        assert torch.equal(st10.belief.z_mv_slow[:, 0], z_mv0_pre)

        z_ed_col1_pre = st10.belief.z_edge_slow[:, :, 1].clone()
        _, _, _, _, _, st11 = net.forward_step(cv_f[:, 11], mv_f[:, 11], pair[:, 11], cm[:, 11], mm[:, 11], st10)
        assert st11.belief is not None
        assert torch.equal(st11.belief.z_edge_slow[:, :, 1], z_ed_col1_pre)

        # freeze_belief=True must leave ALL belief tensors bit-identical while changing output vs cleared belief
        mu_f, _, _, _, _, st_fr = net.forward_step(
            cv_f[:, 12], mv_f[:, 12], pair[:, 12], cm[:, 12], mm[:, 12], st11, freeze_belief=True
        )
        assert st_fr.belief is not None
        assert torch.equal(st_fr.belief.z_cv_fast, st11.belief.z_cv_fast)
        assert torch.equal(st_fr.belief.z_cv_slow, st11.belief.z_cv_slow)
        assert torch.equal(st_fr.belief.z_edge_slow, st11.belief.z_edge_slow)
        st11_cleared = copy.deepcopy(st11)
        st11_cleared.belief = st11.belief.zeros_like()
        mu_cl, *_ = net.forward_step(
            cv_f[:, 12], mv_f[:, 12], pair[:, 12], cm[:, 12], mm[:, 12], st11_cleared, freeze_belief=True
        )
        assert float((mu_f - mu_cl).abs().max().item()) > 1e-5


def test_277_collinear_actuator_indep_excitation_and_dual_invariance() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(2772)
    ba, bb = build_collinear_actuator_pair(n_units=2, dims=(4, 2, 1, 0), seed=27702)
    net = AIOM3Net(
        d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2,
        window=32, lags=(1, 2, 4, 8), max_lag=8, use_belief=True,
    ).eval()

    # 1. Purely co-moving commands (du0 == du1) produce IDENTICAL obs on Twin A & Twin B
    #    and OnlineBeliefModuleM3 reports collinear indep_exc (~0.5, strictly < 0.55)
    sa, sb = hflash.reset(ba), hflash.reset(bb)
    ctl_a = AIOM3Controller(net, device=torch.device("cpu"), amp=False, physical_slots=False)
    ctl_a_dual = AIOM3Controller(net, device=torch.device("cpu"), amp=False, physical_slots=True)
    ctl_a.reset(ba.public_spec())
    ctl_a_dual.reset(ba.public_spec())
    max_y_diff_comove = 0.0
    max_act_1x_2x = 0.0
    for k in range(20):
        oa = hflash.observe(ba, sa, k)
        ob = hflash.observe(bb, sb, k)
        max_y_diff_comove = max(max_y_diff_comove, float((oa["cv_value"] - ob["cv_value"]).abs().max().item()))
        a1 = ctl_a.act(oa)
        indep_comove = net._last_belief_indep_exc.clone()
        a2 = ctl_a_dual.act(oa)
        max_act_1x_2x = max(max_act_1x_2x, float((a1 - a2).abs().max().item()))
        amp = 0.35 if (k % 4 < 2) else -0.35
        u_cmd = torch.full((ba.n, ba.dims[1]), amp)
        sa, _ = hflash.step(ba, sa, u_cmd, k)
        sb, _ = hflash.step(bb, sb, u_cmd, k)
    assert max_y_diff_comove < 1e-4, f"Co-moving twin pair diverged: {max_y_diff_comove}"
    assert max_act_1x_2x < 1e-5, f"1x vs 2x belief parity broken: {max_act_1x_2x}"
    assert float(indep_comove.max().item()) < 0.55, f"Expected collinear indep_exc ~0.5, got {indep_comove}"

    # 2. Orthogonal excitation (MV0 active, MV1 zero) separates Twin A vs Twin B cleanly
    #    and raises MV0 indep_exc > 0.85!
    sa, sb = hflash.reset(ba), hflash.reset(bb)
    ctl_o = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
    ctl_o.reset(ba.public_spec())
    max_y_diff_ortho = 0.0
    for k in range(20):
        oa = hflash.observe(ba, sa, k)
        ob = hflash.observe(bb, sb, k)
        max_y_diff_ortho = max(max_y_diff_ortho, float((oa["cv_value"] - ob["cv_value"]).abs().max().item()))
        _ = ctl_o.act(oa)
        indep_ortho = net._last_belief_indep_exc.clone()
        amp = 0.35 if (k % 4 < 2) else -0.35
        u_cmd = torch.zeros((ba.n, ba.dims[1]))
        u_cmd[:, 0] = amp
        sa, _ = hflash.step(ba, sa, u_cmd, k)
        sb, _ = hflash.step(bb, sb, u_cmd, k)
    assert max_y_diff_ortho > 0.05, f"Orthogonal excitation failed to separate twins: {max_y_diff_ortho}"
    assert float(indep_ortho[:, 0].min().item()) > 0.85, f"Expected high independent excitation on MV0, got {indep_ortho}"


def test_277_five_way_counterfactual_falsification_and_learning() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(2773)
    ba, bb = build_counterfactual_plant_pair(n_units=2, dims=(4, 2, 1, 0), seed=27701)
    net = AIOM3Net(
        d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2,
        window=32, lags=(1, 2, 4, 8), max_lag=8, use_belief=True,
    ).eval()

    ctl_probe = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
    assert _contains_forbidden_ref(ctl_probe) is None, "AIOM3Controller with belief violated zero-formula deploy contract!"

    report = run_five_way_belief_falsification(
        lambda: AIOM3Controller(net, device=torch.device("cpu"), amp=False),
        ba,
        bb,
        probe_steps=8,
        settle_steps=44,
        eval_steps=32,
        probe_amp=0.25,
        swap_scope="belief",
    )
    assert report["takeover_u_max_diff"] < 1e-5
    assert report["takeover_y_max_diff"] < 0.05
    assert set(report["modes"].keys()) == {"real", "swapped", "cleared", "static", "frozen"}
    assert report["max_takeover_action_delta_swap"] > 1e-6
    assert report["max_takeover_action_delta_clear"] > 1e-6
    assert report["modes"]["real"]["belief_bytes_per_unit"] > 0.0

    # Mini end-to-end Toy A/B learning test: prove a tiny AIOM3Net(..., use_belief=True)
    # trained strictly from public Toy A/B sequences PASSES the falsification gate
    # J_real < min(J_swapped, J_cleared) when ONLY BeliefCacheM3 is swapped/cleared!
    torch.manual_seed(2774)
    tiny = AIOM3Net(
        d=32, n_layers=1, n_heads=4, d_pair=8, n_plan_iters=1,
        window=16, lags=(1, 2, 4), max_lag=4, use_belief=True,
        d_belief_node=16, d_belief_edge=8,
    )
    # Freeze encoder trunk to isolate OnlineBeliefModuleM3 + planner learning on Toy A/B!
    for p in tiny.parameters():
        p.requires_grad_(False)
    assert tiny.belief_mod is not None
    for p in tiny.belief_mod.parameters():
        p.requires_grad_(True)
    for p in tiny.planner.parameters():
        p.requires_grad_(True)

    # Construct exact Toy A (y(t+1)=u(t)) vs Toy B (y(t+1)=-u(t)+2u(t-1)) public sequences:
    # Probe u = [0, +0.25, 0, 0, 0, 0] -> y_A = [0, 0.25, 0, 0, 0, 0], y_B = [0, -0.25, +0.5, 0, 0, 0]
    # Final 2 steps (t=4,5) have IDENTICAL y, prev_y, dy, u, prev_u, du; takeover step t=5 asks for target=1!
    T_toy = 6
    cv_toy = torch.zeros(2, T_toy, 1, CF_M2)
    mv_toy = torch.zeros(2, T_toy, 1, MF_M3)
    pair_toy = torch.ones(2, T_toy, 1, 1)
    cm_toy = torch.ones(2, T_toy, 1)
    mm_toy = torch.ones(2, T_toy, 1)

    y_seq = torch.tensor([[0.0, 0.25, 0.0, 0.0, 0.0, 0.0], [0.0, -0.25, 0.50, 0.0, 0.0, 0.0]])
    u_seq = torch.tensor([[0.0, 0.25, 0.0, 0.0, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0, 0.0, 0.0]])
    for t in range(T_toy):
        prev_y = y_seq[:, t - 1] if t > 0 else torch.zeros(2)
        prev_u = u_seq[:, t - 1] if t > 0 else torch.zeros(2)
        tgt = 1.0 if t == T_toy - 1 else 0.0
        cv_toy[:, t, 0, 0] = y_seq[:, t] - tgt
        cv_toy[:, t, 0, 1] = y_seq[:, t] - prev_y
        cv_toy[:, t, 0, 12] = 1.0  # is_trk
        cv_toy[:, t, 0, 16] = 1.0  # known
        cv_toy[:, t, 0, 19] = 1.0  # mask
        mv_toy[:, t, 0, 0] = u_seq[:, t]
        mv_toy[:, t, 0, 7] = 1.0   # mask
        mv_toy[:, t, 0, 8] = u_seq[:, t] - prev_u
        mv_toy[:, t, 0, 15] = 1.0  # confirmed
    # Verify final 2 steps have IDENTICAL public inputs between A and B!
    assert torch.equal(cv_toy[0, -2:], cv_toy[1, -2:])
    assert torch.equal(mv_toy[0, -2:], mv_toy[1, -2:])

    # Train directly on exact Toy A/B cost J(kind, u) at takeover step t=5!
    opt = torch.optim.AdamW([p for p in tiny.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(160):
        opt.zero_grad()
        mu_seq, *_ = tiny.forward_seq(cv_toy, mv_toy, pair_toy, cm_toy, mm_toy)
        tiny.pop_belief_aux()
        u_pred = torch.tanh(mu_seq[:, -1, 0])  # [u_A, u_B]
        y1_a, y2_a = u_pred[0], torch.zeros_like(u_pred[0])
        y1_b, y2_b = -u_pred[1], 2.0 * u_pred[1]
        j_a = (y1_a - 1.0) ** 2 + y2_a ** 2 + 0.1 * (2.0 * u_pred[0] ** 2)
        j_b = (y1_b - 1.0) ** 2 + y2_b ** 2 + 0.1 * (2.0 * u_pred[1] ** 2)
        loss = 0.5 * (j_a + j_b)
        loss.backward()
        opt.step()

    # Evaluate exact Toy A/B counterfactuals (real vs swapped belief vs cleared belief) at takeover step t=5!
    tiny.eval()
    with torch.no_grad():
        st = None
        for t in range(T_toy - 1):
            _, _, _, _, _, st = tiny.forward_step(cv_toy[:, t], mv_toy[:, t], pair_toy[:, t], cm_toy[:, t], mm_toy[:, t], st)
        assert st is not None and st.belief is not None

        def _eval_toy_j(u_pair: torch.Tensor) -> float:
            ja = float((u_pair[0] - 1.0) ** 2 + 0.2 * u_pair[0] ** 2)
            jb = float((-u_pair[1] - 1.0) ** 2 + (2.0 * u_pair[1]) ** 2 + 0.2 * u_pair[1] ** 2)
            return 0.5 * (ja + jb)

        # Real belief
        mu_real, *_ = tiny.forward_step(cv_toy[:, -1], mv_toy[:, -1], pair_toy[:, -1], cm_toy[:, -1], mm_toy[:, -1], st)
        j_real = _eval_toy_j(torch.tanh(mu_real[:, 0]))

        # Swapped belief ONLY (keep encoder state identical, swap batch indices 0<->1 inside BeliefCacheM3!)
        st_swap = copy.deepcopy(st)
        idx_swap = torch.tensor([1, 0], dtype=torch.long)
        for fname in (
            "z_cv_fast", "z_cv_slow", "z_mv_fast", "z_mv_slow", "z_edge_fast", "z_edge_slow",
            "pred_ring", "pred_valid_ring", "dy_ring", "mv_act_ring", "prev_age",
            "mv_coact_ema", "mv_e_ema", "mv_sat_ema", "mv_conf_ema",
        ):
            setattr(st_swap.belief, fname, getattr(st.belief, fname)[idx_swap].clone())
        mu_swap, *_ = tiny.forward_step(cv_toy[:, -1], mv_toy[:, -1], pair_toy[:, -1], cm_toy[:, -1], mm_toy[:, -1], st_swap)
        j_swap = _eval_toy_j(torch.tanh(mu_swap[:, 0]))

        # Cleared belief ONLY
        st_clear = copy.deepcopy(st)
        st_clear.belief = st.belief.zeros_like()
        mu_clear, *_ = tiny.forward_step(cv_toy[:, -1], mv_toy[:, -1], pair_toy[:, -1], cm_toy[:, -1], mm_toy[:, -1], st_clear)
        j_clear = _eval_toy_j(torch.tanh(mu_clear[:, 0]))

    # Strict #277 falsification gate: real belief hits continuous optimum (~0.4872) and strictly beats swapped & cleared!
    assert j_real < 0.52, f"Expected near-optimal informed Toy A/B cost (~0.4872), got {j_real:.4f}"
    assert j_real < min(j_swap, j_clear), f"Falsification gate failed: real={j_real:.4f}, swap={j_swap:.4f}, clear={j_clear:.4f}"
    assert j_swap > j_real + 0.20, f"Expected significant wrong-belief penalty on swap: real={j_real:.4f}, swap={j_swap:.4f}"


def test_277_legacy_m3_ckpt_backward_compat(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    # Fresh M.3 defaults to use_belief=True
    fresh = AIOM3Net(d=32, n_layers=1, n_heads=4, d_pair=8, n_plan_iters=1)
    assert fresh.use_belief is True and fresh.belief_mod is not None
    assert fresh.config()["use_belief"] is True

    # Legacy checkpoint without 'use_belief' resolves to use_belief=False and loads strictly
    legacy = AIOM3Net(d=32, n_layers=1, n_heads=4, d_pair=8, n_plan_iters=1, use_belief=False)
    p = tmp_path / "legacy_m3.pt"
    save_aio_m3_ckpt(str(p), legacy, meta={"iter": 1})
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    ck["policy_cfg"].pop("use_belief", None)
    torch.save(ck, str(p))
    resolved = resolve_aio_m3_policy_cfg(ck["policy_cfg"], from_checkpoint=True, ckpt_arch="aio_m3_omnifound")
    assert resolved["use_belief"] is False
    loaded, _ = load_aio_m3_policy(str(p), device="cpu")
    assert loaded.use_belief is False and loaded.belief_mod is None
