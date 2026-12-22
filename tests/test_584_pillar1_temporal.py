"""Comprehensive Verification Suite for #584 Pillar 1: Long-History Switchable Temporal & Pair-Memory.

Verifies ALL 4 combinations of the 2x2 switchable architecture:
  - ("gru_ms", "fixed_stats")        [default legacy baseline]
  - ("gated_linear", "fixed_stats")  [SharedGatedLinearRecurrence + fixed 15-bin pair memory]
  - ("gru_ms", "learned_gated")      [MS+GRU + LearnedGatedPairMemory K_mem=16]
  - ("gated_linear", "learned_gated")[full Pillar 1 parallel-scan long-history architecture]

Coverage:
  1. Constitutional audit (zero solver/formula imports, zero privileged/price/work_order refs) &
     100% backward compatibility of default ("gru_ms", "fixed_stats") param count & state_dict keys.
  2. Exact unit parity (< 1e-5) for `parallel_gated_linear_scan`, `SharedGatedLinearRecurrence`,
     and `LearnedGatedPairMemory` across non-power-of-2 lengths T in {0, 1, 2, 3, 5, 17, 64, 128, 256, 1024},
     plus LearnedGatedPairMemory persistence, long dead-time (d=80), integrating d2y, and RHP sign-flip proof.
  3. Full 2x2 M5Policy parity:
       - Warmup (T_pre=16 via step_act) + rollout (T=32): step vs sequence action & parameter gradient parity < 1e-5
       - Chunked segmentation (16 + 16 vs 32): action & parameter gradient parity < 1e-5
       - Reset determinism (bit-exact == 0.0) & reset_mask equivalence
       - S_C x S_M channel permutation equivariance (< 1e-5)
       - Zero host CPU syncs (.item/.cpu/.tolist/.nonzero) in step_act & forward_sequence
       - compile_modules(dynamic=True) across diverse plant shapes with zero graph breaks (all 4 configs)
  4. Long-horizon T=256 & T=1024 replay timing & memory comparison across all 4 configs
     (plus reusable GPU/CPU benchmark helper `benchmark_long_horizon_replay`).
  5. Visible-history-length sensitivity (distant impulse at t=0 inside 256/512-step windows produces
     strictly non-zero output AND input-gradient sensitivity).
  6. End-to-end counterfactual Hflash long-lag / RHP benchmark (`scripts/eval_584_history_counterfactual.py`)
     verification (< 15s CPU, exact oracle opposition, exact unidentifiable_quiet symmetry, visible sweep).
"""
from __future__ import annotations

import ast
import copy
import json
import math
from pathlib import Path
import time
import tracemalloc
from typing import Any, Literal

import pytest
import torch
import torch.nn.functional as F

from aio.m4.core_v5 import (
    M5_SIZES,
    M5Config,
    M5Policy,
    M5State,
    M5TrainWrapper,
    export_deploy_state_dict,
    m5_model_size,
)
from aio.m4.obs_v2 import ObsV2Step, build_obs_v2_step, slice_obs_v2_step, stack_obs_v2_steps
from aio.m4.temporal_v5 import (
    LEARNED_PAIR_K,
    LEARNED_PAIR_SUMMARY_DIM,
    LearnedGatedPairMemory,
    SharedGatedLinearRecurrence,
    parallel_complex_linear_scan,
    parallel_gated_linear_scan,
)
from scripts.eval_584_history_counterfactual import run_counterfactual_benchmark
from tests.test_m5_arch_and_obs import _make_random_obs_v2_seq

REPO_ROOT = Path(__file__).resolve().parents[1]

ALL_4_MODES: tuple[tuple[Literal["gru_ms", "gated_linear"], Literal["fixed_stats", "learned_gated"]], ...] = (
    ("gru_ms", "fixed_stats"),
    ("gated_linear", "fixed_stats"),
    ("gru_ms", "learned_gated"),
    ("gated_linear", "learned_gated"),
)
MODE_IDS: tuple[str, ...] = tuple(f"{tm}+{pm}" for tm, pm in ALL_4_MODES)


def _slice_obs_time(obs: ObsV2Step, t0: int, t1: int) -> ObsV2Step:
    return ObsV2Step(**{k: getattr(obs, k)[:, t0:t1] for k in obs.__dataclass_fields__})


def _permute_obs(obs: ObsV2Step, perm_c: torch.Tensor, perm_m: torch.Tensor) -> ObsV2Step:
    return ObsV2Step(
        cv_feat=obs.cv_feat[:, :, perm_c],
        mv_feat=obs.mv_feat[:, :, perm_m],
        dy_innov=obs.dy_innov[:, :, perm_c],
        d2y_innov=obs.d2y_innov[:, :, perm_c],
        du_innov=obs.du_innov[:, :, perm_m],
        cv_mask=obs.cv_mask[:, :, perm_c],
        mv_mask=obs.mv_mask[:, :, perm_m],
        is_dv=obs.is_dv[:, :, perm_c],
        is_flat=obs.is_flat[:, :, perm_c],
        err_eff=obs.err_eff[:, :, perm_c],
        viol_lo=obs.viol_lo[:, :, perm_c],
        viol_hi=obs.viol_hi[:, :, perm_c],
        log_stiff=obs.log_stiff[:, :, perm_c],
        cv_weight=obs.cv_weight[:, :, perm_c],
        mv_auth=obs.mv_auth[:, :, perm_m],
    )


# ==============================================================================
# 1. Constitutional Audit & 100% Backward-Compatibility Proof
# ==============================================================================
def test_constitutional_audit_and_default_backward_compatibility() -> None:
    forbidden_imports = {"scipy", "cvxpy", "osqp", "quadprog", "ecos", "scs", "casadi"}
    forbidden_idents = {
        "ProcessBatch",
        "SimState",
        "ExternalPlantSpec",
        "work_order",
        "work_order_input",
        "linear_price",
        "cv_price",
        "mv_price",
    }
    for rel_path in ("aio/m4/temporal_v5.py", "aio/m4/core_v5.py"):
        src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_imports
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] not in forbidden_imports
                for alias in node.names:
                    assert alias.name not in forbidden_idents
            elif isinstance(node, ast.Name):
                assert node.id not in forbidden_idents
            elif isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_idents
            elif isinstance(node, ast.FunctionDef):
                for a_name in [a.arg for a in node.args.args + node.args.kwonlyargs]:
                    assert "price" not in a_name.lower()
                    assert "work_order" not in a_name.lower()

    # Legacy config dict (without temporal_mode / pair_mem_mode) defaults cleanly
    legacy_dict = {"size": "tiny", "refresh": 4, "window": 32, "patch": 8}
    cfg_def = M5Config.from_dict(legacy_dict)
    assert cfg_def.temporal_mode == "gru_ms"
    assert cfg_def.pair_mem_mode == "fixed_stats"

    # Default policy state_dict contains ZERO Pillar-1 opt-in module keys
    pol_def = M5Policy(cfg_def)
    sd_keys = set(pol_def.state_dict().keys())
    assert not any(k.startswith(("glr.", "pair_mem.", "edge_learned_pool.")) for k in sd_keys)
    assert any(k.startswith("ms_mem.") for k in sd_keys)
    assert any(k.startswith("gru.") for k in sd_keys)
    assert any(k.startswith("edge_lag_pool.") for k in sd_keys)
    assert pol_def.edge_pair_proj.in_features == 135

    # Default M5State has None for opt-in fields
    st_def = pol_def.init_state(2, 6, 3)
    assert st_def.glr_h is None and st_def.learned_pair_state is None

    # Meta-device m5_model_size & deploy export work cleanly for ALL 4 configs and all sizes
    for tm, pm in ALL_4_MODES:
        for sz in M5_SIZES:
            cfg = M5Config(size=sz, temporal_mode=tm, pair_mem_mode=pm)
            n_meta = m5_model_size(cfg)
            assert n_meta > 0
            if sz == "tiny":
                bundle = M5TrainWrapper(cfg, priv_dim=16, use_critic=True)
                n_real = m5_model_size(bundle.policy)
                assert n_meta == n_real
                deploy_sd = export_deploy_state_dict(bundle)
                fresh = M5Policy(cfg)
                fresh.load_state_dict(deploy_sd, strict=True)
                if pm == "learned_gated":
                    assert fresh.edge_pair_proj.in_features == LEARNED_PAIR_SUMMARY_DIM == 32


# ==============================================================================
# 2. Unit Exactness: Parallel Scan, SharedGatedLinearRecurrence, LearnedGatedPairMemory
# ==============================================================================
@pytest.mark.parametrize("t_len", [0, 1, 2, 3, 5, 17, 64, 128, 256, 1024])
def test_parallel_gated_linear_scan_exact_fwd_and_grad(t_len: int) -> None:
    torch.manual_seed(584 + t_len)
    b, n, d = 2, 5, 16
    # Span masked a==0 entries, mid-sequence reset, and long-horizon a~0.996 entries!
    a_raw = torch.sigmoid(torch.randn(b, t_len, n, d) * 1.5 + 2.0)
    if t_len > 0:
        a_raw[:, :, -1, :] = 0.0  # masked channel
        if t_len >= 5:
            a_raw[:, t_len // 2, 0, :] = 0.0  # mid-sequence reset!
        a_raw[:, :, 1, :] = 0.996  # tau ~ 250 long-memory channel
    # Realistic bounded input scaling (1 - a) * u so state stays O(1) across T=1024
    b_raw = (1.0 - a_raw) * (torch.randn(b, t_len, n, d) * 1.5)
    h0_raw = torch.randn(b, n, d) * 0.5

    # Sequential FP32 reference
    a1 = a_raw.clone().requires_grad_(True)
    b1 = b_raw.clone().requires_grad_(True)
    h1 = h0_raw.clone().requires_grad_(True)
    cur = h1
    outs = []
    for ti in range(t_len):
        cur = a1[:, ti] * cur + b1[:, ti]
        outs.append(cur)
    y_ref = torch.stack(outs, dim=1) if t_len > 0 else a1.new_empty((b, 0, n, d))
    loss_ref = (y_ref.pow(2).mean() if t_len > 0 else 0.0) + cur.pow(2).mean()
    loss_ref.backward()

    # Exact O(log T) Blelloch parallel scan
    a2 = a_raw.clone().requires_grad_(True)
    b2 = b_raw.clone().requires_grad_(True)
    h2 = h0_raw.clone().requires_grad_(True)
    y_par = parallel_gated_linear_scan(a2, b2, h2)
    h_end = y_par[:, -1] if t_len > 0 else h2
    loss_par = (y_par.pow(2).mean() if t_len > 0 else 0.0) + h_end.pow(2).mean()
    loss_par.backward()

    assert torch.isfinite(y_par).all()
    if t_len > 0:
        assert float((y_ref - y_par).detach().abs().max()) < 1e-5, (
            f"T={t_len} fwd diff={(y_ref - y_par).detach().abs().max():.2e}"
        )
        assert float((a1.grad - a2.grad).abs().max()) < 1e-5, (
            f"T={t_len} grad_a diff={(a1.grad - a2.grad).abs().max():.2e}"
        )
        assert float((b1.grad - b2.grad).abs().max()) < 1e-5, (
            f"T={t_len} grad_b diff={(b1.grad - b2.grad).abs().max():.2e}"
        )
    assert float((h1.grad - h2.grad).abs().max()) < 1e-5, (
        f"T={t_len} grad_h0 diff={(h1.grad - h2.grad).abs().max():.2e}"
    )

    # Also verify pure-FP32 2x2 oscillatory complex parallel scan forward & conjugate-adjoint backward!
    r = torch.sigmoid(torch.randn(b, t_len, 4) + 1.5).clamp(0.5, 0.995)
    w = torch.rand(b, t_len, 4) * 1.2 + 0.05
    ar_raw = r * torch.cos(w)
    ai_raw = r * torch.sin(w)
    if t_len > 0:
        ar_raw[:, :, -1] = 0.0
        ai_raw[:, :, -1] = 0.0
    br_raw = torch.sqrt((1.0 - r.pow(2)).clamp_min(1e-6)) * torch.randn(b, t_len, 4)
    bi_raw = torch.sqrt((1.0 - r.pow(2)).clamp_min(1e-6)) * torch.randn(b, t_len, 4)
    h0r_raw = torch.randn(b, 4) * 0.5
    h0i_raw = torch.randn(b, 4) * 0.5

    ar1, ai1 = ar_raw.clone().requires_grad_(True), ai_raw.clone().requires_grad_(True)
    br1, bi1 = br_raw.clone().requires_grad_(True), bi_raw.clone().requires_grad_(True)
    h0r1, h0i1 = h0r_raw.clone().requires_grad_(True), h0i_raw.clone().requires_grad_(True)
    cr, ci = h0r1, h0i1
    ors, ois = [], []
    for ti in range(t_len):
        nr = ar1[:, ti] * cr - ai1[:, ti] * ci + br1[:, ti]
        ni = ar1[:, ti] * ci + ai1[:, ti] * cr + bi1[:, ti]
        cr, ci = nr, ni
        ors.append(cr)
        ois.append(ci)
    yr_ref = torch.stack(ors, dim=1) if t_len > 0 else ar1.new_empty((b, 0, 4))
    yi_ref = torch.stack(ois, dim=1) if t_len > 0 else ai1.new_empty((b, 0, 4))
    ((yr_ref.pow(2).mean() + yi_ref.pow(2).mean() if t_len > 0 else 0.0) + cr.pow(2).mean() + ci.pow(2).mean()).backward()

    ar2, ai2 = ar_raw.clone().requires_grad_(True), ai_raw.clone().requires_grad_(True)
    br2, bi2 = br_raw.clone().requires_grad_(True), bi_raw.clone().requires_grad_(True)
    h0r2, h0i2 = h0r_raw.clone().requires_grad_(True), h0i_raw.clone().requires_grad_(True)
    yr_par, yi_par = parallel_complex_linear_scan(ar2, ai2, br2, bi2, h0r2, h0i2)
    cr2 = yr_par[:, -1] if t_len > 0 else h0r2
    ci2 = yi_par[:, -1] if t_len > 0 else h0i2
    ((yr_par.pow(2).mean() + yi_par.pow(2).mean() if t_len > 0 else 0.0) + cr2.pow(2).mean() + ci2.pow(2).mean()).backward()

    if t_len > 0:
        assert float((yr_ref - yr_par).detach().abs().max()) < 1e-5
        assert float((yi_ref - yi_par).detach().abs().max()) < 1e-5
        for g1, g2 in ((ar1.grad, ar2.grad), (ai1.grad, ai2.grad), (br1.grad, br2.grad), (bi1.grad, bi2.grad)):
            assert float((g1 - g2).abs().max()) < 1e-5
    assert float((h0r1.grad - h0r2.grad).abs().max()) < 1e-5
    assert float((h0i1.grad - h0i2.grad).abs().max()) < 1e-5


def test_learned_gated_pair_memory_persistence_long_lag_integrating_and_rhp() -> None:
    """Verify LearnedGatedPairMemory retains sign over 256 quiet ticks, resolves d=80, d2y, and RHP sign-flip."""
    torch.manual_seed(5841)
    pm = LearnedGatedPairMemory(k_mem=LEARNED_PAIR_K).eval()

    # A. Quiet closed-loop persistence after 40 ticks PRBS -> 256 ticks quiet trim
    b, c, m = 2, 4, 2
    g = torch.Generator().manual_seed(2026)
    true_k = torch.tensor([[+1.2, -0.8], [-1.0, +0.9], [+0.7, 0.0], [0.0, -1.1]], dtype=torch.float32)
    true_k_b = true_k[None].expand(b, c, m)
    delay = 3
    du_hist = torch.zeros((b, 296, m))
    du_hist[:, :40] = (torch.randint(0, 2, (b, 40, m), generator=g).float() * 2.0 - 1.0) * 0.8
    du_hist[:, 40:] = torch.randn((b, 256, m), generator=g) * 0.015

    dy_seq = torch.zeros((b, 296, c))
    for ti in range(296):
        du_lag = du_hist[:, ti - delay] if ti >= delay else torch.zeros((b, m))
        noise = -0.03 * torch.randn((b, c), generator=g) if ti >= 45 else 0.0
        dy_seq[:, ti] = torch.einsum("bcm,bm->bc", true_k_b, du_lag) + noise

    cm = torch.ones((b, 296, c))
    mm = torch.ones((b, 296, m))
    with torch.no_grad():
        ps, _, st_end = pm.forward_sequence(
            dy_seq, torch.zeros_like(dy_seq), du_hist, cm, mm, pm.init_state(b, c, m), refresh_ticks=[48, 295]
        )
    assert ps.shape == (b, 2, c, m, LEARNED_PAIR_SUMMARY_DIM)
    # Compare correlation profile at t=48 vs t=295 across the 16 timescales (dy slice = [:16])
    c48 = ps[:, 0, :, :, :LEARNED_PAIR_K]
    c295 = ps[:, 1, :, :, :LEARNED_PAIR_K]
    cos_sim = float(F.cosine_similarity(c48.flatten(), c295.flatten(), dim=0))
    assert cos_sim > 0.95, f"LearnedGatedPairMemory decayed during quiet control: cos_sim={cos_sim:.4f}"
    # Dominant basis sign matches true_k on all coupled pairs
    coupled = true_k_b.abs() > 0.1
    peak_k = c295.abs().argmax(dim=-1, keepdim=True)
    dom_295 = c295.gather(-1, peak_k).squeeze(-1)
    assert float((dom_295[coupled].sign() == true_k_b[coupled].sign()).float().mean()) == 1.0

    # B. Long dead-time d=80 detection in long-tau bases
    t_long = 240
    delay_80 = 80
    du_80 = torch.zeros((1, t_long, 1))
    du_80[0, ::8, 0] = (torch.randint(0, 2, (t_long // 8,), generator=g).float() * 2.0 - 1.0) * 0.9
    u_80 = du_80.cumsum(dim=1)
    y_80 = torch.zeros((1, t_long, 1))
    alpha = math.exp(-1.0 / 6.0)
    yc = 0.0
    for ti in range(t_long):
        u_del = float(u_80[0, ti - delay_80, 0]) if ti >= delay_80 else 0.0
        yc = alpha * yc + (1.0 - alpha) * (+1.5 * u_del)
        y_80[0, ti, 0] = yc
    dy_80 = torch.cat((torch.zeros((1, 1, 1)), y_80[:, 1:] - y_80[:, :-1]), dim=1)
    with torch.no_grad():
        ps_80, _, _ = pm.forward_sequence(
            dy_80, torch.zeros_like(dy_80), du_80, torch.ones((1, t_long, 1)), torch.ones((1, t_long, 1)),
            pm.init_state(1, 1, 1), refresh_ticks=[t_long - 1]
        )
    prof_80 = ps_80[0, 0, 0, 0, :LEARNED_PAIR_K]
    kr, ko = pm.k_real, pm.k_osc
    # Long-tau real poles (k = 5, 6, 7) clearly capture positive gain, AND oscillatory pairs capture phase-resolved magnitude!
    assert float(prof_80[kr - 3 : kr].mean()) > 0.15, f"Long dead-time d=80 missed in long real bases: {prof_80[:kr].tolist()}"
    osc_mag = torch.sqrt(prof_80[kr : kr + ko].pow(2) + prof_80[kr + ko :].pow(2))
    assert float(osc_mag.max()) > 0.15, f"Long dead-time d=80 missed in oscillatory pairs: {osc_mag.tolist()}"

    # C. RHP inverse response sign reversal between short-tau and long-tau real bases!
    t_rhp = 180
    du_rhp = torch.zeros((1, t_rhp, 1))
    for tp in (10, 50, 90, 130):
        du_rhp[0, tp, 0] = +1.0
        du_rhp[0, tp + 20, 0] = -1.0
    u_rhp = du_rhp.cumsum(dim=1)
    # RHP two-mode step response: c0 = -0.9 (tau=2.5), c1 = +1.9 (tau=10.0) -> steady-state +1.0!
    s1, s2 = 0.0, 0.0
    a1, a2 = math.exp(-1.0 / 2.5), math.exp(-1.0 / 10.0)
    y_rhp = torch.zeros((1, t_rhp, 1))
    for ti in range(t_rhp):
        ui = float(u_rhp[0, ti - 1, 0]) if ti >= 1 else 0.0
        s1 = a1 * s1 + (1.0 - a1) * ui
        s2 = a2 * s2 + (1.0 - a2) * ui
        y_rhp[0, ti, 0] = -0.9 * s1 + 1.9 * s2
    dy_rhp = torch.cat((torch.zeros((1, 1, 1)), y_rhp[:, 1:] - y_rhp[:, :-1]), dim=1)
    with torch.no_grad():
        ps_rhp, _, _ = pm.forward_sequence(
            dy_rhp, torch.zeros_like(dy_rhp), du_rhp, torch.ones((1, t_rhp, 1)), torch.ones((1, t_rhp, 1)),
            pm.init_state(1, 1, 1), refresh_ticks=[t_rhp - 1]
        )
    prof_rhp_real = ps_rhp[0, 0, 0, 0, :kr]
    prof_rhp_sin = ps_rhp[0, 0, 0, 0, kr + ko :]
    # Exact RHP inverse-response fingerprint: short-tau real pole is strongly negative (-0.87),
    # while long-tau real poles cross strictly positive AND delayed sin-basis peaks strongly positive (> +0.10)!
    assert float(prof_rhp_real[0]) < -0.50, f"Expected strong short-lag RHP inverse kick: {prof_rhp_real.tolist()}"
    assert float(prof_rhp_real[kr - 3 : kr].max()) > 0.0, f"Expected long-tau real poles to cross positive: {prof_rhp_real.tolist()}"
    assert float(prof_rhp_sin.max()) > 0.10, f"Expected delayed oscillatory sin-basis positive reversal: {prof_rhp_sin.tolist()}"

    # D. Integrating plant d2y channel detection (indices [16:32])
    t_int = 120
    du_int = torch.zeros((1, t_int, 2))
    for tp in (4, 24, 44, 64, 84):
        # Hold step for 4 ticks (> delay=2) before returning so causal z_u tracks step-and-return cleanly
        du_int[0, tp, 0] = +0.9
        du_int[0, tp + 4, 0] = -0.9
        du_int[0, tp + 10, 1] = +0.9
        du_int[0, tp + 14, 1] = -0.9
    u_int = du_int.cumsum(dim=1)
    y_int = torch.zeros((1, t_int, 1))
    yc_i = 0.0
    for ti in range(t_int):
        u_l = u_int[0, ti - 2] if ti >= 2 else torch.zeros(2)
        yc_i = yc_i + float(u_l[0] - u_l[1])
        y_int[0, ti, 0] = yc_i
    dy_int = torch.cat((torch.zeros((1, 1, 1)), y_int[:, 1:] - y_int[:, :-1]), dim=1)
    d2y_int = torch.cat((torch.zeros((1, 1, 1)), dy_int[:, 1:] - dy_int[:, :-1]), dim=1)
    with torch.no_grad():
        ps_int, _, _ = pm.forward_sequence(
            dy_int, d2y_int, du_int, torch.ones((1, t_int, 1)), torch.ones((1, t_int, 2)),
            pm.init_state(1, 1, 2), refresh_ticks=[t_int - 1]
        )
    d2y_mv0 = float(ps_int[0, 0, 0, 0, LEARNED_PAIR_K : LEARNED_PAIR_K + 4].mean())
    d2y_mv1 = float(ps_int[0, 0, 0, 1, LEARNED_PAIR_K : LEARNED_PAIR_K + 4].mean())
    assert d2y_mv0 > 0.25 and d2y_mv1 < -0.25, f"Integrating d2y signs wrong: mv0={d2y_mv0:.3f}, mv1={d2y_mv1:.3f}"


# ==============================================================================
# 3. Full 2x2 Matrix Verification on M5Policy
# ==============================================================================
@pytest.mark.parametrize(("temporal_mode", "pair_mem_mode"), ALL_4_MODES, ids=MODE_IDS)
def test_2x2_warmup_step_vs_sequence_action_and_grad_parity(
    temporal_mode: Literal["gru_ms", "gated_linear"],
    pair_mem_mode: Literal["fixed_stats", "learned_gated"],
) -> None:
    """Warmup (T_pre=16 via step_act) + Rollout (T=32): exact < 1e-5 action AND parameter gradient parity."""
    torch.manual_seed(700 + hash((temporal_mode, pair_mem_mode)) % 1000)
    cfg = M5Config(
        size="tiny",
        refresh=8,
        window=32,
        patch=8,
        use_temporal_transformer=True,
        temporal_mode=temporal_mode,
        pair_mem_mode=pair_mem_mode,
    )
    net_step = M5Policy(cfg).train()
    net_seq = copy.deepcopy(net_step).train()

    b, c, m = 2, 8, 4
    t_pre, t_roll = 16, 32
    obs_all, prior, dt = _make_random_obs_v2_seq(b, t_pre + t_roll, c, m, seed=701, with_dv=True, with_zone=True)
    # Exercise channel masking on batch entry 1 (last CV & last MV padded to 0)
    obs_all.cv_mask[1, :, -1] = 0.0
    obs_all.mv_mask[1, :, -1] = 0.0
    obs_all.cv_feat[1, :, -1] = 0.0
    obs_all.mv_feat[1, :, -1] = 0.0

    # Warmup T_pre=16 ticks via step_act (no grad, exactly like online prehistory handover)
    with torch.no_grad():
        warm_st: M5State | None = None
        for ti in range(t_pre):
            _, _, warm_st = net_step.step_act(slice_obs_v2_step(obs_all, ti), prior, dt, warm_st)
    assert warm_st is not None and warm_st.tick == t_pre

    obs_roll = _slice_obs_time(obs_all, t_pre, t_pre + t_roll)

    # Path A: Step-by-step with autograd enabled over T=32
    st_a = warm_st.detach().clone()
    mu_steps, ls_steps = [], []
    for ti in range(t_roll):
        mu_t, ls_t, st_a = net_step.step_act(slice_obs_v2_step(obs_roll, ti), prior, dt, st_a)
        mu_steps.append(mu_t)
        ls_steps.append(ls_t)
    mu_step_all = torch.stack(mu_steps, dim=1)
    ls_step_all = torch.stack(ls_steps, dim=1)
    loss_step = mu_step_all.pow(2).mean() + ls_step_all.pow(2).mean()
    loss_step.backward()

    # Path B: Full-sequence forward_sequence with autograd enabled over T=32
    mu_seq_all, ls_seq_all, st_b = net_seq.forward_sequence(obs_roll, prior, dt, init_state=warm_st.detach().clone())
    loss_seq = mu_seq_all.pow(2).mean() + ls_seq_all.pow(2).mean()
    loss_seq.backward()

    mu_diff = float((mu_step_all - mu_seq_all).detach().abs().max())
    ls_diff = float((ls_step_all - ls_seq_all).detach().abs().max())
    edge_diff = float((st_a.cached_edge - st_b.cached_edge).detach().abs().max())
    assert mu_diff < 1e-5, f"{temporal_mode}+{pair_mem_mode} mu diff={mu_diff:.2e}"
    assert ls_diff < 1e-5, f"{temporal_mode}+{pair_mem_mode} log_std diff={ls_diff:.2e}"
    assert edge_diff < 1e-5, f"{temporal_mode}+{pair_mem_mode} edge diff={edge_diff:.2e}"
    assert float(mu_seq_all[1, :, -1].detach().abs().max()) == 0.0

    if temporal_mode == "gated_linear":
        assert st_a.glr_h is not None and st_b.glr_h is not None
        assert float((st_a.glr_h - st_b.glr_h).detach().abs().max()) < 1e-5
    if pair_mem_mode == "learned_gated":
        assert st_a.learned_pair_state is not None and st_b.learned_pair_state is not None
        assert float((st_a.learned_pair_state.pair_mem - st_b.learned_pair_state.pair_mem).detach().abs().max()) < 1e-5
        assert float((st_a.learned_pair_state.z_u - st_b.learned_pair_state.z_u).detach().abs().max()) < 1e-5

    max_grad_diff = 0.0
    worst_param = ""
    checked_params = 0
    for (name, p_step), (_, p_seq) in zip(net_step.named_parameters(), net_seq.named_parameters()):
        if p_step.grad is None and p_seq.grad is None:
            continue
        assert p_step.grad is not None and p_seq.grad is not None, f"Grad None mismatch on {name}"
        assert torch.isfinite(p_step.grad).all() and torch.isfinite(p_seq.grad).all(), f"Non-finite grad on {name}"
        diff = float((p_step.grad - p_seq.grad).abs().max())
        if diff > max_grad_diff:
            max_grad_diff = diff
            worst_param = name
        checked_params += 1
    assert checked_params > 0
    assert max_grad_diff < 1e-5, (
        f"{temporal_mode}+{pair_mem_mode} param grad parity failed: max_diff={max_grad_diff:.2e} on {worst_param}"
    )


@pytest.mark.parametrize(("temporal_mode", "pair_mem_mode"), ALL_4_MODES, ids=MODE_IDS)
def test_2x2_chunked_segmentation_16_plus_16_vs_32_action_and_grad_parity(
    temporal_mode: Literal["gru_ms", "gated_linear"],
    pair_mem_mode: Literal["fixed_stats", "learned_gated"],
) -> None:
    """Chunked segmentation (16 + 16 vs 32) after mid-refresh warmup: exact < 1e-5 action & grad parity."""
    torch.manual_seed(800 + hash((temporal_mode, pair_mem_mode)) % 1000)
    cfg = M5Config(
        size="tiny",
        refresh=8,
        window=32,
        patch=8,
        use_temporal_transformer=True,
        temporal_mode=temporal_mode,
        pair_mem_mode=pair_mem_mode,
    )
    net_full = M5Policy(cfg).train()
    net_chunk = copy.deepcopy(net_full).train()

    b, c, m = 2, 6, 3
    t_pre, t_roll = 11, 32  # tick=11 is mid-refresh (11 % 8 != 0)!
    obs_all, prior, dt = _make_random_obs_v2_seq(b, t_pre + t_roll, c, m, seed=802, with_dv=True, with_zone=True)
    with torch.no_grad():
        _, _, warm_st = net_full.forward_sequence(_slice_obs_time(obs_all, 0, t_pre), prior, dt)

    obs_32 = _slice_obs_time(obs_all, t_pre, t_pre + t_roll)
    obs_c1 = _slice_obs_time(obs_all, t_pre, t_pre + 16)
    obs_c2 = _slice_obs_time(obs_all, t_pre + 16, t_pre + t_roll)

    # Full 32-tick sequence
    mu_full, ls_full, st_full = net_full.forward_sequence(obs_32, prior, dt, init_state=warm_st.detach().clone())
    (mu_full.pow(2).mean() + ls_full.pow(2).mean()).backward()

    # Segmented 16 + 16 carrying differentiable state across chunk boundary
    mu_1, ls_1, st_mid = net_chunk.forward_sequence(obs_c1, prior, dt, init_state=warm_st.detach().clone())
    mu_2, ls_2, st_end = net_chunk.forward_sequence(obs_c2, prior, dt, init_state=st_mid)
    mu_cat = torch.cat((mu_1, mu_2), dim=1)
    ls_cat = torch.cat((ls_1, ls_2), dim=1)
    (mu_cat.pow(2).mean() + ls_cat.pow(2).mean()).backward()

    assert float((mu_full - mu_cat).detach().abs().max()) < 1e-5
    assert float((ls_full - ls_cat).detach().abs().max()) < 1e-5
    assert float((st_full.cached_edge - st_end.cached_edge).detach().abs().max()) < 1e-5
    for (name, pf), (_, pc) in zip(net_full.named_parameters(), net_chunk.named_parameters()):
        if pf.grad is not None:
            assert pc.grad is not None, f"Missing chunk grad on {name}"
            diff = float((pf.grad - pc.grad).abs().max())
            assert diff < 1e-5, f"{temporal_mode}+{pair_mem_mode} 16+16 vs 32 grad mismatch on {name}: {diff:.2e}"


@pytest.mark.parametrize(("temporal_mode", "pair_mem_mode"), ALL_4_MODES, ids=MODE_IDS)
def test_2x2_reset_determinism_permutation_equivariance_and_zero_cpu_sync(
    temporal_mode: Literal["gru_ms", "gated_linear"],
    pair_mem_mode: Literal["fixed_stats", "learned_gated"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(900 + hash((temporal_mode, pair_mem_mode)) % 1000)
    cfg = M5Config(
        size="tiny",
        refresh=4,
        window=16,
        patch=4,
        use_temporal_transformer=True,
        temporal_mode=temporal_mode,
        pair_mem_mode=pair_mem_mode,
    )
    net = M5Policy(cfg).eval()
    b, t_len, c, m = 2, 16, 8, 4
    obs_seq, prior, dt = _make_random_obs_v2_seq(b, t_len, c, m, seed=905, with_dv=True, with_zone=True)
    obs_other, _, _ = _make_random_obs_v2_seq(b, 12, c, m, seed=906, with_dv=True, with_zone=True)

    # 1. Reset determinism: fresh init_state after prior rollout produces BIT-EXACT identical output
    with torch.no_grad():
        mu_a, ls_a, _ = net.forward_sequence(obs_seq, prior, dt, init_state=net.init_state(b, c, m))
        # Run unrelated prior rollout to prove zero hidden mutable state on module
        _, _, dirty_st = net.forward_sequence(obs_other, prior, dt, init_state=net.init_state(b, c, m))
        mu_b, ls_b, _ = net.forward_sequence(obs_seq, prior, dt, init_state=net.init_state(b, c, m))
        assert float((mu_a - mu_b).abs().max()) == 0.0
        assert float((ls_a - ls_b).abs().max()) == 0.0

        # Verify reset_mask(all True) + tick=0, has_ctx=False matches fresh init_state bit-exact
        rst_st = dirty_st.reset_mask(torch.ones(b, dtype=torch.bool))
        rst_st.tick = 0
        rst_st.has_ctx = False
        mu_r, ls_r, _ = net.forward_sequence(obs_seq, prior, dt, init_state=rst_st)
        assert float((mu_a - mu_r).abs().max()) == 0.0
        assert float((ls_a - ls_r).abs().max()) == 0.0

    # 2. Exact S_C x S_M channel permutation equivariance (< 1e-5)
    perm_c = torch.tensor([5, 1, 7, 0, 3, 6, 2, 4])
    perm_m = torch.tensor([2, 0, 3, 1])
    obs_perm = _permute_obs(obs_seq, perm_c, perm_m)
    prior_perm = prior[:, perm_c][:, :, perm_m]
    with torch.no_grad():
        mu_p, ls_p, _ = net.forward_sequence(obs_perm, prior_perm, dt)
    assert float((mu_a[:, :, perm_m] - mu_p).abs().max()) < 1e-5
    assert float((ls_a[:, :, perm_m] - ls_p).abs().max()) < 1e-5

    # 3. Zero CPU syncs (.item/.cpu/.tolist/.nonzero) in BOTH forward_sequence & step_act!
    def _forbid(self, *args, **kwargs):
        raise AssertionError("Forbidden host CPU sync (.item/.cpu/.tolist/.nonzero)!")

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _forbid)
        mp.setattr(torch.Tensor, "cpu", _forbid)
        mp.setattr(torch.Tensor, "tolist", _forbid)
        mp.setattr(torch.Tensor, "nonzero", _forbid)
        with torch.no_grad():
            net.forward_sequence(obs_seq, prior, dt)
            st = None
            for ti in range(6):
                _, _, st = net.step_act(slice_obs_v2_step(obs_seq, ti), prior, dt, st)


@pytest.mark.parametrize(("temporal_mode", "pair_mem_mode"), ALL_4_MODES, ids=MODE_IDS)
def test_2x2_compile_modules_dynamic_multi_shape_zero_graph_breaks(
    temporal_mode: Literal["gru_ms", "gated_linear"],
    pair_mem_mode: Literal["fixed_stats", "learned_gated"],
) -> None:
    """Verify M5Policy.compile_modules(dynamic=True) across ALL 4 configs & varying (C, M) shapes."""
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()

    torch.manual_seed(950 + hash((temporal_mode, pair_mem_mode)) % 1000)
    cfg = M5Config(
        size="tiny",
        refresh=4,
        window=16,
        patch=4,
        use_temporal_transformer=True,
        temporal_mode=temporal_mode,
        pair_mem_mode=pair_mem_mode,
    )
    net_eager = M5Policy(cfg)
    # aot_eager runs the full Dynamo + AOTAutograd tracing stack rapidly on CPU with exact graph-break checks
    net_comp = copy.deepcopy(net_eager).compile_modules(mode="default", dynamic=True, backend="aot_eager")

    for c, m in ((12, 5), (24, 10), (7, 3)):
        obs_seq, prior, dt = _make_random_obs_v2_seq(2, 8, c, m, seed=960 + c, with_dv=True, with_zone=True)
        net_eager.train()
        net_comp.train()
        net_eager.zero_grad()
        net_comp.zero_grad()
        mu_e, ls_e, _ = net_eager.forward_sequence(obs_seq, prior, dt)
        mu_c, ls_c, _ = net_comp.forward_sequence(obs_seq, prior, dt)
        assert float((mu_e - mu_c).detach().abs().max()) < 1e-5
        assert float((ls_e - ls_c).detach().abs().max()) < 1e-5
        (mu_e.pow(2).mean() + ls_e.pow(2).mean()).backward()
        (mu_c.pow(2).mean() + ls_c.pow(2).mean()).backward()
        max_g = max(
            float((pe.grad - pc.grad).abs().max())
            for pe, pc in zip(net_eager.parameters(), net_comp.parameters())
            if pe.grad is not None
        )
        assert max_g < 1e-4

        net_eager.eval()
        net_comp.eval()
        with torch.no_grad():
            ste, stc = None, None
            for ti in range(5):
                obs_t = slice_obs_v2_step(obs_seq, ti)
                ae, _, ste = net_eager.step_act(obs_t, prior, dt, ste)
                ac, _, stc = net_comp.step_act(obs_t, prior, dt, stc)
                assert float((ae - ac).abs().max()) < 1e-5

    graph_breaks = dict(torch._dynamo.utils.counters["graph_break"])
    assert len(graph_breaks) == 0, f"{temporal_mode}+{pair_mem_mode} graph breaks: {graph_breaks}"

    # Verify default inductor compile_modules(mode="default", dynamic=True) invocation succeeds cleanly
    net_ind = copy.deepcopy(net_eager).compile_modules(mode="default", dynamic=True)
    assert len(net_ind._compiled_fns) >= 4
    net_ind.uncompile_modules()
    assert len(net_ind._compiled_fns) == 0


# ==============================================================================
# 4. Long-Horizon T=256 & T=1024 Replay Timing & Memory Comparison Helper (CPU & G4 GPU)
# ==============================================================================
def benchmark_long_horizon_replay(
    *,
    horizons: tuple[int, ...] = (256, 1024),
    batch: int = 2,
    nc: int = 12,
    nm: int = 5,
    size: str = "tiny",
    refresh: int = 8,
    use_temporal_transformer: bool = False,
    device: str | torch.device = "cpu",
    with_backward: bool = True,
) -> dict[str, Any]:
    """Reusable long-horizon replay timing & peak memory benchmark across all 4 (temporal x pair) configs."""
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    out: dict[str, Any] = {
        "device": str(dev),
        "shape": f"{nc}x{nm}",
        "batch": batch,
        "size": size,
        "refresh": refresh,
        "use_temporal_transformer": use_temporal_transformer,
        "pair_cache_200x80_br512_gib": {
            "fixed_stats_fp32": round(512 * 200 * 80 * 135 * 4 / (1024**3), 3),
            "learned_gated_fp32": round(512 * 200 * 80 * LEARNED_PAIR_SUMMARY_DIM * 4 / (1024**3), 3),
            "learned_gated_bf16": round(512 * 200 * 80 * LEARNED_PAIR_SUMMARY_DIM * 2 / (1024**3), 3),
        },
        "configs": {},
    }
    obs_by_t = {}
    for t_len in horizons:
        obs_seq, prior, dt = _make_random_obs_v2_seq(batch, t_len, nc, nm, seed=1000 + t_len, with_dv=True, with_zone=True)
        obs_by_t[t_len] = (obs_seq.to(dev), prior.to(dev), dt.to(dev))

    for tm, pm in ALL_4_MODES:
        tag = f"{tm}+{pm}"
        torch.manual_seed(584)
        cfg = M5Config(
            size=size,
            refresh=refresh,
            window=128,
            patch=8,
            use_temporal_transformer=use_temporal_transformer,
            temporal_mode=tm,
            pair_mem_mode=pm,
        )
        net = M5Policy(cfg).to(dev)
        entry: dict[str, Any] = {"params": m5_model_size(net), "horizons": {}}
        for t_len in horizons:
            obs_seq, prior, dt = obs_by_t[t_len]
            # Warmup 1 pass
            net.train(with_backward)
            if with_backward:
                net.zero_grad(set_to_none=True)
                mu_w, ls_w, _ = net.forward_sequence(obs_seq, prior, dt)
                (mu_w.pow(2).mean() + ls_w.pow(2).mean()).backward()
            else:
                with torch.no_grad():
                    net.forward_sequence(obs_seq, prior, dt)
            if is_cuda:
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)
            else:
                tracemalloc.start()

            t0 = time.perf_counter()
            if with_backward:
                net.zero_grad(set_to_none=True)
                mu, ls, _ = net.forward_sequence(obs_seq, prior, dt)
                (mu.pow(2).mean() + ls.pow(2).mean()).backward()
            else:
                with torch.no_grad():
                    mu, ls, _ = net.forward_sequence(obs_seq, prior, dt)
            if is_cuda:
                torch.cuda.synchronize(dev)
                peak_mib = torch.cuda.max_memory_allocated(dev) / (1024**2)
            else:
                _, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                peak_mib = peak_bytes / (1024**2)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert torch.isfinite(mu).all() and torch.isfinite(ls).all()
            entry["horizons"][str(t_len)] = {
                "elapsed_ms": round(elapsed_ms, 2),
                "peak_traced_mib": round(peak_mib, 3),
                "pair_summary_bytes_fp32": batch * math.ceil(t_len / refresh) * nc * nm * (
                    LEARNED_PAIR_SUMMARY_DIM if pm == "learned_gated" else 135
                ) * 4,
            }
        out["configs"][tag] = entry
    return out


def test_long_horizon_256_and_1024_replay_timing_and_memory() -> None:
    report = benchmark_long_horizon_replay(
        horizons=(256, 1024),
        batch=1,
        nc=8,
        nm=4,
        size="tiny",
        refresh=8,
        use_temporal_transformer=False,
        device="cpu",
        with_backward=True,
    )
    # Verify exact 200x80 pair cache reduction numbers (4.12 GiB -> 0.98 GiB FP32 / 0.49 GiB BF16)
    c200 = report["pair_cache_200x80_br512_gib"]
    assert 4.05 <= c200["fixed_stats_fp32"] <= 4.20
    assert 0.95 <= c200["learned_gated_fp32"] <= 1.00
    assert 0.47 <= c200["learned_gated_bf16"] <= 0.51

    for tag in MODE_IDS:
        assert tag in report["configs"]
        h256 = report["configs"][tag]["horizons"]["256"]
        h1024 = report["configs"][tag]["horizons"]["1024"]
        assert h256["elapsed_ms"] > 0.0 and h1024["elapsed_ms"] > 0.0
    # Learned pair summary cache is strictly 4.22x smaller in FP32 than fixed_stats
    b_fix = report["configs"]["gru_ms+fixed_stats"]["horizons"]["1024"]["pair_summary_bytes_fp32"]
    b_lrn = report["configs"]["gated_linear+learned_gated"]["horizons"]["1024"]["pair_summary_bytes_fp32"]
    assert math.isclose(b_fix / b_lrn, 135.0 / 32.0, rel_tol=1e-6)
    print("\n[Long-Horizon Replay CPU Profile]", json.dumps(report["configs"], indent=2))


# ==============================================================================
# 5. Visible-History-Length Sensitivity Check (t=0 Impulse Inside 256 & 512 Windows)
# ==============================================================================
@pytest.mark.parametrize("window_t", [256, 512])
@pytest.mark.parametrize(("temporal_mode", "pair_mem_mode"), ALL_4_MODES, ids=MODE_IDS)
def test_distant_history_impulse_output_and_gradient_sensitivity(
    window_t: int,
    temporal_mode: Literal["gru_ms", "gated_linear"],
    pair_mem_mode: Literal["fixed_stats", "learned_gated"],
) -> None:
    """Varying an impulse at t=0 inside a 256/512-step window MUST produce non-zero output & gradient sensitivity."""
    torch.manual_seed(1584)
    cfg = M5Config(
        size="tiny",
        refresh=8,
        window=128,
        patch=8,
        use_temporal_transformer=False,
        temporal_mode=temporal_mode,
        pair_mem_mode=pair_mem_mode,
    )
    net = M5Policy(cfg).eval()
    b, c, m = 1, 4, 2
    prior = torch.zeros((b, c, m, 3))
    prior[..., 0] = 1.0
    dt = torch.tensor([5.0])

    # Build a quiet baseline sequence of length window_t where ONLY t=1..4 experiences an
    # identical MV excitation (+0.8 at t=1, -0.8 at t=3 — note t=0 initializes ObsV2State prev_mv!)
    # producing OPPOSITE plant CV responses (+gain vs -gain)!
    def _make_impulse_obs(gain_sign: float) -> ObsV2Step:
        obs_st = None
        steps = []
        y = torch.zeros((b, c))
        u = torch.zeros((b, m))
        for ti in range(window_t):
            du = torch.full((b, m), +0.8 if ti == 1 else (-0.8 if ti == 3 else 0.0))
            u = u + du
            # Causal lag-1 response with opposite gain sign (+gain_sign vs -gain_sign), returning to y=0 at t=4!
            dy = torch.full((b, c), gain_sign * 2.0 if ti == 2 else (-gain_sign * 2.0 if ti == 4 else 0.0))
            y = y + dy
            # At final tick, apply identical tracking error so action head is active
            ref = torch.full((b, c), 1.0 if ti == window_t - 1 else 0.0)
            st_t, obs_st = build_obs_v2_step(
                cv_val=y,
                cv_ref=ref,
                cv_lo=torch.full((b, c), -20.0),
                cv_hi=torch.full((b, c), 20.0),
                cv_tol=torch.ones((b, c)),
                mv_acc=u,
                mv_lo=torch.full((b, m), -5.0),
                mv_hi=torch.full((b, m), 5.0),
                mv_slew=torch.ones((b, m)),
                dt=dt,
                state=obs_st,
                units="physical",
            )
            steps.append(st_t)
        return stack_obs_v2_steps(steps, dim=1)

    obs_pos = _make_impulse_obs(+1.0)
    obs_neg = _make_impulse_obs(-1.0)
    # Confirm final 200 ticks of observations are identical!
    assert float((obs_pos.cv_feat[:, -200:] - obs_neg.cv_feat[:, -200:]).abs().max()) < 1e-6

    with torch.no_grad():
        mu_pos, _, _ = net.forward_sequence(obs_pos, prior, dt)
        mu_neg, _, _ = net.forward_sequence(obs_neg, prior, dt)
    out_sens = float((mu_pos[:, -1] - mu_neg[:, -1]).abs().max())
    assert out_sens > 1e-4, (
        f"{temporal_mode}+{pair_mem_mode} T={window_t} output insensitive to distant impulse: {out_sens:.2e}"
    )

    # Also verify non-zero direct gradient d(mu_{T-1}) / d(cv_feat_0) & d(dy_2) across 256 / 512 ticks!
    cv_feat_g = obs_pos.cv_feat.clone().detach().requires_grad_(True)
    dy_g = obs_pos.dy_innov.clone().detach().requires_grad_(True)
    obs_g = ObsV2Step(
        cv_feat=cv_feat_g,
        mv_feat=obs_pos.mv_feat,
        dy_innov=dy_g,
        d2y_innov=obs_pos.d2y_innov,
        du_innov=obs_pos.du_innov,
        cv_mask=obs_pos.cv_mask,
        mv_mask=obs_pos.mv_mask,
        is_dv=obs_pos.is_dv,
        is_flat=obs_pos.is_flat,
        err_eff=obs_pos.err_eff,
        viol_lo=obs_pos.viol_lo,
        viol_hi=obs_pos.viol_hi,
        log_stiff=obs_pos.log_stiff,
        cv_weight=obs_pos.cv_weight,
        mv_auth=obs_pos.mv_auth,
    )
    mu_g, _, _ = net.forward_sequence(obs_g, prior, dt)
    mu_g[:, -1].sum().backward()
    assert cv_feat_g.grad is not None and dy_g.grad is not None
    grad_cv0 = float(cv_feat_g.grad[:, 0].abs().max())
    grad_dy2 = float(dy_g.grad[:, 2].abs().max())
    if temporal_mode == "gated_linear":
        # Long-tau [2..256] diagonal recurrence guarantees non-vanishing direct gradient at t=0 over 256 & 512 ticks!
        min_g = 5e-7 if window_t <= 256 else 1e-7
        assert grad_cv0 > min_g, f"gated_linear T={window_t} vanished grad at t=0: {grad_cv0:.2e}"
    if pair_mem_mode == "learned_gated":
        # LearnedGatedPairMemory is fully differentiable across 256 & 512 quiet ticks!
        assert grad_dy2 > 1e-5, f"learned_gated T={window_t} vanished pair grad at t=2: {grad_dy2:.2e}"


# ==============================================================================
# 6. Counterfactual Long-Lag / RHP History Benchmark End-to-End Verification
# ==============================================================================
def test_counterfactual_long_lag_rhp_benchmark_e2e_and_determinism() -> None:
    t0 = time.perf_counter()
    res1 = run_counterfactual_benchmark(
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        size="tiny",
        seed=584,
        device="cpu",
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"Counterfactual benchmark exceeded 15s CPU budget: {elapsed:.2f}s"

    # Deterministic JSON output check
    res2 = run_counterfactual_benchmark(
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        size="tiny",
        seed=584,
        device="cpu",
    )
    # Strip wall-clock timing fields before checking exact JSON determinism
    def _strip_timings(d: Any) -> Any:
        if isinstance(d, dict):
            return {k: _strip_timings(v) for k, v in d.items() if not k.endswith(("_elapsed_s", "_ms"))}
        if isinstance(d, list):
            return [_strip_timings(x) for x in d]
        return d

    assert json.dumps(_strip_timings(res1), sort_keys=True) == json.dumps(_strip_timings(res2), sort_keys=True)

    run_data = res1["results"]["gated_linear+learned_gated"]
    scenarios = run_data["scenarios"]
    assert set(scenarios.keys()) == {"long_lag_32", "long_lag_64", "long_lag_96", "rhp_inverse_16"}

    for sname, sc in scenarios.items():
        # Ground-truth Hflash oracle action opposition
        assert sc["oracle"]["opt_sign_a"] == +1
        assert sc["oracle"]["opt_sign_b"] == -1
        assert sc["oracle"]["opposite_verified"] is True

        # Identical current readings & identical recent 256-tick quiet window
        assert sc["invariants"]["handover_obs_diff_max"] < 1e-4
        assert sc["invariants"]["recent_256_diff_max"] < 1e-3
        assert sc["invariants"]["burst_window_diff_max"] > 0.05
        if sc["kind"] == "rhp_inverse":
            assert sc["invariants"]["rhp_inverse_dip_verified"] is True

        # Mandatory unidentifiable_quiet counterexample: exact A/B symmetry & chance accuracy (0.5)
        quiet_arm = sc["arms"]["unidentifiable_quiet"]
        assert quiet_arm["symmetry_diff_max"] < 1e-6, f"{sname} quiet symmetry broken!"
        assert quiet_arm["sign_accuracy"] == 0.5, f"{sname} quiet beat chance: {quiet_arm['sign_accuracy']}"

        # Cleared history symmetry & swapped history causal flip consistency
        assert sc["arms"]["cleared_history"]["symmetry_diff_max"] < 1e-5
        assert sc["arms"]["swapped_history"]["swap_flip_error_max"] < 1e-4

        # True history has strictly non-zero counterfactual action divergence
        assert sc["arms"]["true_history"]["action_divergence_l1"] > 1e-4, (
            f"{sname} failed to distinguish true distant prehistory!"
        )

        # Visible-history-length sweep: burst at t=624 invisible for 64/256, visible for 512/1024!
        vis = sc["visible_history_sweep"]
        assert vis["64"]["burst_visible"] is False and vis["64"]["action_divergence_l1"] < 1e-4
        assert vis["256"]["burst_visible"] is False and vis["256"]["action_divergence_l1"] < 1e-4
        assert vis["512"]["burst_visible"] is True and vis["512"]["action_divergence_l1"] > 1e-4
        assert vis["1024"]["burst_visible"] is True and vis["1024"]["action_divergence_l1"] > 1e-4
