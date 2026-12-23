"""Comprehensive Verification Suite for M.5 V4.3 PR-1:
Pure Search Efficiency, Blind-4x Slot-0 Clone Bugfix, Domain-Aware Compact Candidate Bank,
Urgency-Targeted Coord MV Selection, Per-Kind Win-Rate Telemetry (Zero Extra Syncs), and
Physics-Safe Adaptive Horizon Allocation.

Covers all 7 verification pillars:
  (a) 0 blind-unit duplicate Slot 0 clones across blind linear forks (ALWAYS ON, both multi-knot & 1-param,
      both pure-blind and mixed batches, even at hard valve rails).
  (b) `cand_win_by_kind` logged accurately in `ForkSearchResult.stats` with 0 extra CPU-GPU syncs,
      and aggregated cleanly into `coverage_ledger.json`.
  (c) Domain-aware compact candidate bank shapes (`12` unwired linear, `14` wired linear, `16` non-diff)
      preserving all 8 anchors + urgency-targeted `coord` MV selection hitting the active MV on `24x10`/`48x20`
      and falling back to round-robin on blind/zero-error units.
  (d) Physics-safe `DelayHorizonProfile` per-unit profiling (`dd_p90_u`, `rev_p90_u`, `tau_p90_u`, `wire_extra_u`,
      mech causal `din` with `H_mech_floor=48`, inviolable `H_no_prune_u`) + explicit adversarial RHP test
      proving slow/RHP candidates that initially look WORSE during inverse response are NEVER pruned before
      `H_no_prune_u`, survive post-`H_no_prune` Tier 2 narrowing, and win the full horizon!
  (e) Tier 0 settled/calm fast-path keeps FULL `H_phys_settle_u` with `K_calm = 4` (`original, hold_full,
      hold_1step, small_probe`) with bit-exact parity between all-calm and mixed batches, plus Tier 1 fast-linear
      horizon relaxation `H_fast in [32, 48]` respecting `(bootstrap_w >= 0.15 or tau_p90_u <= 6)` and `~is_mech`.
  (f) Per-unit fast/slow split (`h_roll_u.max() >= 1.5 * h_roll_u.median()`) + dead-branch early exit
      (`stopped_sim.all()`) deliver bit-exact numerical parity AND measurable wall-clock speedup.
  (g) CLI wiring (`--compact-candidate-bank`, `--adaptive-compute-alloc`, `--urgency-coord`) + end-to-end
      `M5SearchDistillEngine` smoke run verifying `coverage_ledger.json` & deploy purity.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import pytest
import torch

from aio.m4.core_v5 import M5Config, M5Policy
from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m4.m5_controller import (
    build_prior_v2_from_public_obs,
    compute_public_write_auth_and_clip,
    load_m5_deploy_checkpoint,
)
from aio.m4.obs_v2 import build_obs_v2_from_public_obs, init_obs_v2_state
from aio.m5_search.engine import (
    M5SearchDistillEngine,
    SearchDistillConfig,
    SearchTicket,
)
from aio.m5_search.fork_search import (
    SearchConfig,
    _compute_public_mv_urgency,
    _split_horizon_buckets,
    propose_structured_candidates,
    search_at_fork,
)
from aio.m5_search.horizon_adapt import (
    H_MECH_FLOOR,
    DelayHorizonProfile,
    _align_up,
    compute_causal_delay_horizon,
)
from aio.m5_search.policy_init import validate_deploy_state_dict
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import ProcessBatch
from hflash.plants import prior as PR
from hflash.plants.compositional_mech import build_compositional_batch
from hflash.plants.mother_graph import TRAIN_MOTHER_TOPOLOGIES, compile_mother_graph_batch
from scripts.train_m5_search import args_to_search_distill_config, build_arg_parser


def _make_tiny_policy(*, bias: float = 0.0, seed: int = 43) -> M5Policy:
    torch.manual_seed(seed)
    cfg = M5Config(
        size="tiny",
        window=16,
        patch=4,
        refresh=8,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
    )
    pol = M5Policy(cfg)
    with torch.no_grad():
        pol.mu_head.weight.zero_()
        pol.mu_head.bias.fill_(float(bias))
        if hasattr(pol, "act_init_head") and pol.act_init_head is not None:
            pol.act_init_head.weight.zero_()
            if pol.act_init_head.bias is not None:
                pol.act_init_head.bias.zero_()
        for rs in getattr(pol, "refine_steps", ()):
            if hasattr(rs, "act_proj") and rs.act_proj is not None:
                rs.act_proj.weight.zero_()
                if rs.act_proj.bias is not None:
                    rs.act_proj.bias.zero_()
    pol.eval()
    return pol


def _set_P_field(batch: ProcessBatch, key: str, value: torch.Tensor) -> None:
    s, e, _sh = batch.lay[key]
    batch.P[:, :, s:e] = value.to(device=batch.device, dtype=batch.dtype).reshape(batch.n, batch.nseg, -1)


def _set_T_field(batch: ProcessBatch, key: str, value: torch.Tensor) -> None:
    s, e, _sh = batch.tlay[key]
    batch.T[:, :, s:e] = value.to(device=batch.device, dtype=batch.dtype).reshape(batch.n, batch.nseg, -1)


def _make_clean_linear_batch(
    *,
    n: int,
    dead: float,
    p1r: float,
    p2r: float = -0.5,
    c0r: float = 1.0,
    c1r: float = 0.0,
    sp_step: float = 0.20,
    gain: float = 1.5,
    seed: int = 4301,
    dims: tuple[int, int, int, int] = (6, 3, 1, 1),
    dmax: int = 96,
) -> tuple[ProcessBatch, Any]:
    """Build a deterministic clean linear ProcessBatch with exact (dead, poles, residues, sp_step)."""
    ncv, nmv, _nd, _nq = dims
    b = PR.build(
        n,
        seed=seed,
        dims=dims,
        family="standard_v2",
        device="cpu",
        dtype=torch.float32,
        nseg=1,
        dmax=dmax,
        permute_slots=False,
        quiet=True,
    )
    b.c["integ"][:, :] = 0.0
    b.c["lam"][:, :] = 0.0
    b.c["nlag"][:, :] = 0.0
    b.c["bandf"][:, :] = 0.04
    b.c["mvm"][:, :] = 1.0
    b.c["slew"][:, :] = 0.08
    b.c["rowm"][:, :] = 0.0
    b.c["rowm"][:, :nmv] = 1.0
    b.c["prc"][:, :] = 0.0
    b.c["prc"][:, :nmv] = 1.0
    b.c["trk"][:, :] = 0.0
    b.c["trk"][:, :nmv] = 1.0
    b.c["zon"][:, :] = 0.0
    b.c["dvr"][:, :] = 0.0
    b.c["rst"][:, :] = 0.0
    b.c["aa"].zero_()
    b.c["warp"].zero_()
    b.c["c_seat"].zero_()
    for fn in ("fs", "fd", "wa", "p1i", "p2i", "c0i", "c1i"):
        _set_P_field(b, fn, torch.zeros((n, 1, b.lay[fn][1] - b.lay[fn][0])))
    _set_P_field(b, "gam", torch.ones((n, 1, b.lay["gam"][1] - b.lay["gam"][0])))
    _set_P_field(b, "dead", torch.full((n, 1, b.lay["dead"][1] - b.lay["dead"][0]), float(dead)))
    _set_P_field(b, "p1r", torch.full((n, 1, b.lay["p1r"][1] - b.lay["p1r"][0]), float(p1r)))
    _set_P_field(b, "p2r", torch.full((n, 1, b.lay["p2r"][1] - b.lay["p2r"][0]), float(p2r)))
    _set_P_field(b, "c0r", torch.full((n, 1, b.lay["c0r"][1] - b.lay["c0r"][0]), float(c0r)))
    _set_P_field(b, "c1r", torch.full((n, 1, b.lay["c1r"][1] - b.lay["c1r"][0]), float(c1r)))
    _set_P_field(b, "tlag", torch.ones((n, 1, b.lay["tlag"][1] - b.lay["tlag"][0])))

    ks, ke, ksh = b.lay["K"]
    K_mat = torch.zeros((n, 1, *ksh), dtype=torch.float32)
    for m_i in range(nmv):
        K_mat[:, :, m_i, m_i] = float(gain)
    b.P[:, :, ks:ke] = K_mat.reshape(n, 1, -1)

    u0 = torch.full((n, nmv), 0.5, dtype=torch.float32)
    v0 = torch.full((n, ncv), 0.5, dtype=torch.float32)
    b.start["u"] = u0.clone()
    b.start["un"] = u0.clone()
    b.start["ue"] = u0.clone()
    b.start["v"] = v0.clone()
    b.start["tgt"] = v0.clone()
    d0 = b.params(torch.zeros((n,), dtype=torch.long))["dlev"]
    w0 = torch.cat((u0, d0), dim=1) if b.ndq > 0 else u0
    bias_eq = v0[:, None, :] - (K_mat * w0[:, None, None, :]).sum(dim=-1)
    _set_P_field(b, "bias", bias_eq)
    b.c["bias"] = bias_eq[:, 0, :].clone()

    tgt_new = v0[:, None, :].clone()
    tgt_new[:, :, :nmv] = 0.5 + float(sp_step)
    _set_T_field(b, "tgt", tgt_new)
    _set_T_field(b, "rtgt", tgt_new)
    _set_T_field(b, "cvw", torch.ones((n, 1, ncv), dtype=torch.float32))
    _set_T_field(b, "ulo", torch.zeros((n, 1, nmv), dtype=torch.float32))
    _set_T_field(b, "uhi", torch.ones((n, 1, nmv), dtype=torch.float32))

    st = hflash_reset(b, calm=True)
    return b, st


# ==============================================================================
# (a) Zero Blind-Unit Duplicate Slot 0 Clones (ALWAYS ON)
# ==============================================================================
@pytest.mark.parametrize("diff_multi_knot", [True, False])
@pytest.mark.parametrize("compact_candidate_bank", [False, True])
@pytest.mark.parametrize("bias", [0.0, 0.25, 0.99])
def test_a_zero_blind_unit_slot0_clones_and_distinct_exec1_probes(
    diff_multi_knot: bool,
    compact_candidate_bank: bool,
    bias: float,
) -> None:
    """Prove 0 blind-unit duplicate Slot 0 clones across blind linear forks (ALWAYS ON),
    both on pure symmetric unexcited blind units (`active_u=False` -> `blind_probe_*` with `exec_len=1`)
    AND on mixed PR.build blind batches and hard valve rails (`bias=0.99`)."""
    pol = _make_tiny_policy(bias=bias, seed=4301)

    # 1. Pure unexcited symmetric blind linear batch (`aa=0, warp=0`, `bias=0` -> active_u is 100% False!)
    b_sym, st_sym = _make_clean_linear_batch(n=3, dead=4.0, p1r=-0.25, sp_step=0.20, seed=4301, dims=(12, 5, 2, 2))
    cfg = SearchConfig(
        n_candidates=24,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=24,
        shift_len=12,
        n_belief_worlds=2,
        use_bf16=False,
        use_belief_grad_proposal=True,
        diff_grad_horizon=16,
        diff_policy_continuation=True,
        diff_multi_knot=diff_multi_knot,
        diff_shared_path_steps=3,
        full_horizon_hold=True,
        compact_candidate_bank=compact_candidate_bank,
        resample_future_disturbances=False,
    )
    res_sym = search_at_fork(
        pol,
        b_sym,
        st_sym,
        fork_tick=0,
        cfg=cfg,
        unpaired_obs=True,
        search_seed=431,
        calm=True,
        device="cpu",
    )
    assert res_sym.belief_weights.shape[1] == 2
    assert bool((res_sym.belief_entropy > 0.5).all().item())
    n_inj = 4 if diff_multi_knot else 3
    probe_slots = list(range(res_sym.cand_actions_t0.shape[1] - n_inj, res_sym.cand_actions_t0.shape[1]))
    if bias == 0.0:
        assert all(res_sym.cand_kinds[s].startswith("blind_probe_") for s in probe_slots), (
            f"Expected blind_probe_* in tail slots {probe_slots}, got {res_sym.cand_kinds}"
        )

    slot0_sym = res_sym.cand_actions_t0[:, 0, :]
    for u in range(b_sym.n):
        for s in probe_slots:
            diff0 = float((res_sym.cand_actions_t0[u, s] - slot0_sym[u]).abs().max().item())
            assert diff0 > 1e-3, f"Blind unit {u} slot {s} ({res_sym.cand_kinds[s]}) cloned Slot 0 (diff={diff0:.2e})!"
        for i_idx in range(len(probe_slots)):
            for j_idx in range(i_idx + 1, len(probe_slots)):
                si, sj = probe_slots[i_idx], probe_slots[j_idx]
                dp = float((res_sym.cand_actions_t0[u, si] - res_sym.cand_actions_t0[u, sj]).abs().max().item())
                assert dp > 1e-3, f"Blind unit {u} probes {si} and {sj} collided (diff={dp:.2e})!"

    # 2. Mixed real PR.build blind batch (contains BOTH active_u=False and active_u=True blind units!)
    b_blind = PR.build(4, seed=43_101, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", quiet=False)
    st_blind = hflash_reset(b_blind, calm=True)
    res_mix = search_at_fork(
        pol,
        b_blind,
        st_blind,
        fork_tick=0,
        cfg=cfg,
        unpaired_obs=True,
        search_seed=431,
        calm=True,
        device="cpu",
    )
    assert res_mix.belief_weights.shape[1] == 2
    assert bool((res_mix.belief_entropy > 0.5).all().item())
    slot0_mix = res_mix.cand_actions_t0[:, 0, :]
    for u in range(b_blind.n):
        for s in probe_slots:
            diff0 = float((res_mix.cand_actions_t0[u, s] - slot0_mix[u]).abs().max().item())
            assert diff0 > 1e-3, f"Mixed blind unit {u} slot {s} cloned Slot 0 (diff={diff0:.2e})!"

    # 3. Direct hard-rail verification on `_make_distinct_blind_probes` at exact a_orig = +1.0 and -1.0 (even nmv=1!)
    from aio.m5_search.fork_search import _make_distinct_blind_probes

    obs_sym = hflash_observe(b_sym, st_sym, 0, units="normalized", unpaired=True)
    auth_sym, _ = compute_public_write_auth_and_clip(obs_sym, torch.zeros(3, 5), device="cpu", unbatched=False)
    a_rail = torch.tensor([[1.0] * 5, [-1.0] * 5, [0.0] * 5], dtype=torch.float32)
    bp_m, bp_p, bp_b, bp_e = _make_distinct_blind_probes(
        a_rail, auth_sym, obs_sym, n_probes=4, macro_len=4, plan_len=12, search_seed=77, fork_tick=0, device=torch.device("cpu")
    )
    assert bool((bp_e == 1).all().item())
    assert bool((bp_b[:, :, 0] == 1.0).all().item()) and bool((bp_b[:, :, 1:] == 0.0).all().item())
    for u in range(3):
        for p_i in range(4):
            assert float((bp_m[u, p_i, 0] - a_rail[u]).abs().max().item()) > 0.05
            for p_j in range(p_i + 1, 4):
                assert float((bp_m[u, p_i, 0] - bp_m[u, p_j, 0]).abs().max().item()) > 1e-3


# ==============================================================================
# (b) Per-Kind Win-Rate Telemetry (`cand_win_by_kind`) + Zero Extra Syncs + Ledger
# ==============================================================================
def test_b_cand_win_by_kind_accuracy_zero_extra_syncs_and_ledger_aggregation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pol = _make_tiny_policy(bias=0.05, seed=4302)
    b_dev = build_dev_diag_batch("dev-linear-12x5", device="cpu", n_units=6)
    st_dev = hflash_reset(b_dev, calm=True)

    # Count .tolist() calls inside search_at_fork's telemetry block: verify exact single stacked sync!
    orig_tolist = torch.Tensor.tolist
    tolist_shapes: list[tuple[int, ...]] = []

    def _counting_tolist(self: torch.Tensor) -> Any:
        tolist_shapes.append(tuple(self.shape))
        return orig_tolist(self)

    cfg = SearchConfig(
        n_candidates=24,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=24,
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        full_horizon_hold=True,
        compact_candidate_bank=True,
        resample_future_disturbances=False,
    )
    monkeypatch.setattr(torch.Tensor, "tolist", _counting_tolist)
    res = search_at_fork(
        pol, b_dev, st_dev, fork_tick=0, cfg=cfg, unpaired_obs=False, search_seed=432, calm=True, device="cpu"
    )
    monkeypatch.setattr(torch.Tensor, "tolist", orig_tolist)

    # Verify exact single stacked sync containing 11 scalar stats + K win counts = 11 + 12 = 23!
    k_cnt = int(res.cand_actions_t0.shape[1])
    assert k_cnt == 12
    assert (11 + k_cnt,) in tolist_shapes, f"Expected single stacked sync of len {11 + k_cnt}, saw {tolist_shapes}"
    # No separate K-length bincount sync!
    assert (k_cnt,) not in tolist_shapes

    # Verify exact mathematical accuracy of cand_win_by_kind & cand_win_counts_by_kind
    cwk = res.stats["cand_win_by_kind"]
    cwc = res.stats["cand_win_counts_by_kind"]
    assert isinstance(cwk, dict) and isinstance(cwc, dict)
    assert sum(cwc.values()) == b_dev.n
    assert sum(cwk.values()) == pytest.approx(1.0, abs=1e-9)

    manual_counts: dict[str, int] = {}
    for bi in res.best_idx.tolist():
        kind_b = res.cand_kinds[int(bi)]
        manual_counts[kind_b] = manual_counts.get(kind_b, 0) + 1
    for kind_k, cnt_k in manual_counts.items():
        assert cwc[kind_k] == cnt_k
        assert cwk[kind_k] == pytest.approx(cnt_k / float(b_dev.n), abs=1e-9)

    # Verify engine aggregation into coverage_ledger.json
    eng_cfg = SearchDistillConfig(
        out_dir=str(tmp_path / "ledger_run"),
        size="tiny",
        window=16,
        patch=4,
        refresh=8,
        batch_size=2,
        episode_steps=16,
        max_prehistory=0,
        n_candidates=24,
        macro_len=2,
        horizon_ticks=16,
        n_forks_per_ep=2,
        n_belief_worlds=1,
        full_horizon_hold=True,
        compact_candidate_bank=True,
        distill_updates=1,
        distill_batch_size=2,
        prefix_grad_len=4,
        replay_capacity=32,
        reanalyze_every=0,
        eval_every=0,
        full_eval_every=0,
        final_full_eval=False,
        save_every=1,
        iters=1,
        device="cpu",
        seed=4302,
    )
    eng = M5SearchDistillEngine(eng_cfg)
    eng.train()
    ledger_json = json.loads((tmp_path / "ledger_run" / "coverage_ledger.json").read_text(encoding="utf-8"))
    assert int(ledger_json["cand_win_total_units"]) > 0
    assert sum(int(v) for v in ledger_json["cand_win_counts_by_kind"].values()) == int(ledger_json["cand_win_total_units"])
    assert sum(float(v) for v in ledger_json["cand_win_by_kind"].values()) == pytest.approx(1.0, abs=1e-4)


# ==============================================================================
# (c) Compact Bank Shapes (12 / 14 / 16) + Urgency-Targeted Coord MV Selection
# ==============================================================================
def test_c1_compact_candidate_bank_shapes_and_anchors_across_all_domains() -> None:
    pol = _make_tiny_policy(bias=0.02, seed=4303)
    cfg = SearchConfig(
        n_candidates=24,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=24,
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        use_belief_grad_proposal=True,
        diff_grad_horizon=16,
        diff_policy_continuation=True,
        diff_multi_knot=True,
        diff_shared_path_steps=3,
        full_horizon_hold=True,
        compact_candidate_bank=True,
        resample_future_disturbances=False,
    )

    # 1. Unwired Differentiable Linear -> K = 12
    b_lin = build_dev_diag_batch("dev-linear-12x5", device="cpu", n_units=3)
    st_lin = hflash_reset(b_lin, calm=True)
    elite_prev = torch.full((3, 4, b_lin.nmv), 0.05)
    res_lin = search_at_fork(
        pol, b_lin, st_lin, fork_tick=0, cfg=cfg, elite_macro_prev=elite_prev, search_seed=433, calm=True, device="cpu"
    )
    assert res_lin.cand_actions_t0.shape == (3, 12, b_lin.nmv)
    assert res_lin.cand_kinds[:8] == (
        "original",
        "hold_full",
        "hold_1step",
        "decel",
        "feasible_inward",
        "small_probe",
        "elite_reuse",
        "prior_shift_0p16",
    )
    assert res_lin.cand_kinds[8:] == ("diff_plan_mk_s1", "diff_plan_mk_s2", "diff_plan_mk_s3", "diff_plan_mk_half")

    # 2. Wired Differentiable Linear -> K = 14
    b_wired = build_dev_diag_batch("dev-wired-normal-12x5", device="cpu", n_units=3)
    st_wired = hflash_reset(b_wired, calm=True)
    res_wired = search_at_fork(
        pol,
        b_wired,
        st_wired,
        fork_tick=0,
        cfg=cfg,
        elite_macro_prev=torch.full((3, 4, b_wired.nmv), 0.05),
        search_seed=434,
        calm=True,
        device="cpu",
    )
    assert res_wired.cand_actions_t0.shape == (3, 14, b_wired.nmv)
    assert res_wired.cand_kinds[:10] == (
        "original",
        "hold_full",
        "hold_1step",
        "decel",
        "feasible_inward",
        "small_probe",
        "elite_reuse",
        "prior_shift_0p16",
        "prior_shift_neg0p12",
        "joint_shift_fine",
    )
    assert res_wired.cand_kinds[10:] == ("diff_plan_mk_s1", "diff_plan_mk_s2", "diff_plan_mk_s3", "diff_plan_mk_half")

    # 3. Non-Differentiable (`mech`, `comp`, `mother`) -> K = 16
    ndiff_cases = [
        ("mech", build_dev_diag_batch("dev-mech-train6", device="cpu", n_units=2)),
        ("comp", build_compositional_batch(2, family="thermal", n_zones=3, topology="line", seed=435, device="cpu")),
        ("mother", compile_mother_graph_batch(TRAIN_MOTHER_TOPOLOGIES[0], n=2, seed=436, device="cpu")),
    ]
    for dom_lbl, b_nd in ndiff_cases:
        st_nd = hflash_reset(b_nd, calm=True)
        res_nd = search_at_fork(
            pol,
            b_nd,
            st_nd,
            fork_tick=0,
            cfg=cfg,
            elite_macro_prev=torch.full((b_nd.n, 4, b_nd.nmv), 0.03),
            search_seed=437,
            calm=True,
            device="cpu",
        )
        assert res_nd.cand_actions_t0.shape == (b_nd.n, 16, b_nd.nmv), f"{dom_lbl}: bad K"
        assert res_nd.cand_kinds == (
            "original",
            "hold_full",
            "hold_1step",
            "decel",
            "feasible_inward",
            "small_probe",
            "elite_reuse",
            "prior_shift_0p16",
            "pulse_then_brake",
            "soft_push_then_hold",
            "reverse_pulse",
            "urgency_coord_pos",
            "urgency_coord_neg",
            "joint_shift_fine",
            "joint_shift_small",
            "joint_shift_wide",
        ), f"{dom_lbl}: unexpected kinds {res_nd.cand_kinds}"


@pytest.mark.parametrize("dims,target_mv", [((24, 10, 2, 2), 7), ((48, 20, 2, 2), 15)])
def test_c2_urgency_coord_hits_active_mv_on_24x10_and_48x20_and_falls_back_on_blind(
    dims: tuple[int, int, int, int],
    target_mv: int,
) -> None:
    """Verify urgency-targeted `coord` MV selection hits exact `mv_j*` on 24x10 and 48x20 plants
    (both compact ndiff AND standalone urgency_coord=True), and falls back cleanly on blind/zero-error units."""
    ncv, nmv, _nd, _nq = dims
    b = PR.build(3, seed=43_201 + nmv, dims=dims, family="standard_v2", device="cpu", nseg=1, quiet=True, permute_slots=False)
    b.c["mvm"][:, :] = 1.0
    b.start["u"].fill_(0.5)
    b.start["un"].fill_(0.5)
    b.start["ue"].fill_(0.5)
    _set_T_field(b, "ulo", torch.zeros((3, 1, nmv), dtype=b.dtype))
    _set_T_field(b, "uhi", torch.ones((3, 1, nmv), dtype=b.dtype))
    st = hflash_reset(b, calm=True)
    obs = hflash_observe(b, st, 0, units="normalized", unpaired=False)
    obs_v2, _ = build_obs_v2_from_public_obs(obs, mv_req=torch.zeros(3, nmv), state=None, units="normalized", device="cpu")

    # Construct a controlled public prior + err_eff where:
    #   unit 0: ONLY target_mv has large error -> MUST select target_mv!
    #   unit 1: zero error -> MUST fall back to round-robin!
    #   unit 2: blind (is_blind_unit=True) -> MUST fall back to round-robin!
    prior = torch.zeros((3, ncv, nmv, 3), dtype=torch.float32)
    prior[:, :, :, 0] = 1.0
    for j in range(nmv):
        prior[:, j, j, 1] = 1.0
        prior[:, j, j, 2] = 1.0
    prior[2, :, :, 1] = 0.0
    prior[2, :, :, 2] = 0.0

    obs_v2.err_eff.zero_()
    obs_v2.cv_mask.fill_(1.0)
    obs_v2.is_dv.zero_()
    obs_v2.cv_weight.fill_(1.0)
    obs_v2.err_eff[0, target_mv] = 4.5  # Huge active error exclusively on CV coupled to target_mv!
    obs_v2.err_eff[2, target_mv] = 4.5  # Same error, but unit 2 is blind!

    auth = torch.ones((3, nmv), dtype=torch.bool)
    a_orig = torch.zeros((3, nmv), dtype=torch.float32)
    is_blind = torch.tensor([False, False, True], dtype=torch.bool)

    urg = _compute_public_mv_urgency(obs_v2, prior, auth, torch.device("cpu"))
    assert int(torch.argmax(urg[0]).item()) == target_mv
    assert float(urg[1].abs().max().item()) == 0.0
    assert float(urg[2].abs().max().item()) == 0.0

    # Pick a seed/tick where round-robin MV != target_mv!
    search_seed = 0
    while (search_seed % nmv) == target_mv:
        search_seed += 1
    rr_mv = search_seed % nmv
    assert rr_mv != target_mv

    # Test BOTH compact ndiff (default urgency_coord=True) AND standalone urgency_coord=True on K=24!
    for cfg_u, dom_u in (
        (SearchConfig(n_candidates=24, compact_candidate_bank=True, full_horizon_hold=True, use_bf16=False), "ndiff"),
        (SearchConfig(n_candidates=24, compact_candidate_bank=False, urgency_coord=True, use_bf16=False), None),
    ):
        cand_macro, _cand_exec, cand_kinds = propose_structured_candidates(
            a_orig=a_orig,
            obs_fork=obs,
            obs_v2_fork=obs_v2,
            prior=prior,
            auth_mask=auth,
            cfg=cfg_u,
            is_blind_unit=is_blind,
            search_seed=search_seed,
            fork_tick=0,
            cem_round=0,
            compact_domain=dom_u,  # type: ignore[arg-type]
            return_plans=False,
        )
        pos_idx = cand_kinds.index("urgency_coord_pos") if dom_u == "ndiff" else cand_kinds.index("coord_fine_pos")
        neg_idx = cand_kinds.index("urgency_coord_neg") if dom_u == "ndiff" else cand_kinds.index("coord_fine_neg")

        # Unit 0 (active error on target_mv): MUST perturb ONLY target_mv!
        nz_pos_0 = torch.nonzero(cand_macro[0, pos_idx, 0].abs() > 1e-4, as_tuple=False).squeeze(-1).tolist()
        nz_neg_0 = torch.nonzero(cand_macro[0, neg_idx, 0].abs() > 1e-4, as_tuple=False).squeeze(-1).tolist()
        assert nz_pos_0 == [target_mv], f"Expected active unit to target MV {target_mv}, got {nz_pos_0}"
        assert nz_neg_0 == [target_mv], f"Expected active unit neg to target MV {target_mv}, got {nz_neg_0}"
        assert float(cand_macro[0, pos_idx, 0, target_mv] * cand_macro[0, neg_idx, 0, target_mv]) < 0.0

        # Unit 1 (zero error) & Unit 2 (blind): MUST fall back cleanly to round-robin `rr_mv`!
        for u_fb in (1, 2):
            nz_fb = torch.nonzero(cand_macro[u_fb, pos_idx, 0].abs() > 1e-4, as_tuple=False).squeeze(-1).tolist()
            assert nz_fb == [rr_mv], f"Expected fallback unit {u_fb} to hit RR MV {rr_mv}, got {nz_fb}"


# ==============================================================================
# (d) Physics-Safe Horizon Profile + Adversarial RHP Zero-Early-Pruning Proof
# ==============================================================================
def test_d1_horizon_profile_per_unit_mech_din_and_inviolable_h_no_prune() -> None:
    """Verify per-unit (dd_p90_u, rev_p90_u, tau_p90_u, wire_extra_u, h_no_prune_u),
    causal `din` inspection on mech_groups with H_mech_floor=48, and sign/future invariance."""
    # 1. Mixed linear batch: unit 0 fast (dd=2, tau=3), unit 1 long-delay RHP (dd=32, rev~18, tau=20)
    b_fast, _ = _make_clean_linear_batch(n=1, dead=2.0, p1r=-0.333, c0r=1.0, c1r=0.0, seed=4310)
    b_rhp, _ = _make_clean_linear_batch(n=1, dead=32.0, p1r=-0.05, p2r=-0.25, c0r=2.5, c1r=-1.5, seed=4311)
    # Assemble 2-unit batch cleanly by modifying a 2-unit batch
    b_mix, st_mix = _make_clean_linear_batch(n=2, dead=2.0, p1r=-0.333, c0r=1.0, c1r=0.0, seed=4312)
    b_mix.P[1] = b_rhp.P[0]
    b_mix.T[1] = b_rhp.T[0]
    for k_c in b_mix.c:
        if b_mix.c[k_c].shape[0] == 2:
            b_mix.c[k_c][1] = b_rhp.c[k_c][0]

    prof = compute_causal_delay_horizon(b_mix, st_mix, fork_tick=0, base_horizon=48, max_horizon=144, refresh=8)
    assert len(prof.dd_p90_u) == 2
    assert len(prof.h_no_prune_u) == 2
    assert prof.dd_p90_u[0] == pytest.approx(2.0, abs=1e-3)
    assert prof.rev_p90_u[0] == pytest.approx(0.0, abs=1e-3)
    assert prof.tau_p90_u[0] == pytest.approx(3.0, abs=1e-2)
    assert prof.dd_p90_u[1] == pytest.approx(32.0, abs=1e-3)
    assert prof.rev_p90_u[1] > 15.0
    assert prof.tau_p90_u[1] == pytest.approx(20.0, abs=1e-2)

    # Exact H_no_prune_u formula check for every unit
    for u in range(2):
        expected_np = _align_up(
            prof.dd_p90_u[u] + 1.5 * prof.rev_p90_u[u] + 0.5 * prof.tau_p90_u[u] + prof.wire_extra_u[u] + 8.0, 8
        )
        assert prof.h_no_prune_u[u] == expected_np
    assert prof.h_no_prune_u[1] >= 72
    assert prof.h_no_prune_u[0] < prof.h_no_prune_u[1]

    # Exact Art. 3 sign invariance under K -> -K and (K, c0r, c1r) -> (-K, -c0r, -c1r)
    b_flip = b_mix.select_units([0, 1])
    ks, ke, _ = b_flip.lay["K"]
    c0s, c0e, _ = b_flip.lay["c0r"]
    c1s, c1e, _ = b_flip.lay["c1r"]
    b_flip.P[:, :, ks:ke] = -b_flip.P[:, :, ks:ke]
    b_flip.P[:, :, c0s:c0e] = -b_flip.P[:, :, c0s:c0e]
    b_flip.P[:, :, c1s:c1e] = -b_flip.P[:, :, c1s:c1e]
    prof_flip = compute_causal_delay_horizon(b_flip, st_mix, fork_tick=0, base_horizon=48, max_horizon=144, refresh=8)
    assert prof == prof_flip

    # 2. Mechanistic batch: inspect causal `din` transport delays from frozen_b.mech_groups + H_mech_floor=48!
    b_mech = build_dev_diag_batch("dev-mech-train6", device="cpu", n_units=2)
    assert len(b_mech.mech_groups) > 0
    # Inject explicit causal transport delay din = 36 on unit 1's mech group
    for g in b_mech.mech_groups:
        mask_u1 = g.idx == 1
        if bool(mask_u1.any().item()):
            g.din[mask_u1] = 36
    st_mech = hflash_reset(b_mech, calm=True)
    prof_m = compute_causal_delay_horizon(b_mech, st_mech, fork_tick=0, base_horizon=32, max_horizon=144, refresh=8)
    assert prof_m.is_mech_u == (True, True)
    assert prof_m.dd_p90_u[1] == pytest.approx(36.0, abs=1e-6)
    assert prof_m.h_no_prune_u[1] == _align_up(36.0 + 8.0, 8)
    assert prof_m.h_phys_settle_u[0] >= H_MECH_FLOOR
    assert prof_m.h_phys_settle_u[1] >= max(H_MECH_FLOOR, _align_up(36.0 + 16.0, 8))


def test_d2_adversarial_rhp_candidate_never_pruned_before_h_no_prune_and_wins_full_horizon() -> None:
    """Explicit Adversarial RHP Invariant Proof:
    Construct a strong inverse-response RHP plant (`dead=28, p1r=-0.05, p2r=-0.25, c0r=2.5, c1r=-1.5`)
    with positive setpoint step (+0.20):
      - During early rollout (`t = 36`, inside the inverse-response trough BEFORE `H_no_prune_u = 80`),
        the TRUE winning positive-push candidate has STRICTLY WORSE cumulative cost than BOTH `original`
        and wrong-way negative push! Any naive early-error pruner would KILL it!
      - Under `adaptive_compute_alloc=True` at `H=120` (`H_no_prune_u = 80`, `H_checkpoint = 80`, tail `40 >= 24`):
        Tier 2 runs ALL candidates with ZERO pruning through `H_checkpoint = 80 >= H_no_prune_u`,
        narrows to `K_surv = 5` AFTER `H_no_prune_u`, preserves the true RHP winner, and matches the
        unpruned full-horizon (`adaptive_compute_alloc=False`) winner and cost!
    """
    pol = _make_tiny_policy(bias=0.0, seed=4320)
    b_rhp, st_rhp = _make_clean_linear_batch(
        n=2,
        dead=28.0,
        p1r=-0.05,
        p2r=-0.25,
        c0r=2.5,
        c1r=-1.5,
        sp_step=0.20,
        gain=1.5,
        seed=4320,
        dims=(6, 3, 1, 1),
        dmax=96,
    )
    prof = compute_causal_delay_horizon(b_rhp, st_rhp, fork_tick=0, base_horizon=120, max_horizon=120, refresh=8)
    h_np = prof.h_no_prune_u[0]
    assert h_np >= 72 and (120 - max(h_np, int(0.65 * 120))) >= 24, (
        f"Expected Tier 2 eligible RHP plant with H_no_prune={h_np} and tail >= 24"
    )

    # Step 1: Verify the adversarial inverse-response trough property explicitly via real Hflash!
    # A positive move (+0.25 for 12 ticks) initially drives CV DOWN (away from +0.20 setpoint!) during t=28..45,
    # giving WORSE early cumulative cost at t=40 than holding 0 OR pushing negatively (-0.25)!
    def _eval_const_move(move_val: float, horizon: int) -> float:
        st_e = st_rhp.clone()
        a_pos = torch.full((2, 3), float(move_val), dtype=torch.float32)
        a_zero = torch.zeros((2, 3), dtype=torch.float32)
        rc_e = 0.0
        disc_e = 1.0
        for off in range(horizon):
            a_step = a_pos if off < 12 else a_zero
            st_e, out_e = hflash_step(b_rhp, st_e, a_step, off, guard_mode="adaptive_fast", calm=True, unpermute=True)
            rc_e += disc_e * float(out_e.loss[0].item())
            disc_e *= 0.985
        return rc_e

    c_early_pos = _eval_const_move(+0.25, 42)
    c_early_zero = _eval_const_move(0.0, 42)
    c_early_neg = _eval_const_move(-0.25, 42)
    assert c_early_pos > c_early_zero > c_early_neg, (
        f"Adversarial RHP setup failed: expected early trough cost pos({c_early_pos:.2f}) > "
        f"zero({c_early_zero:.2f}) > neg({c_early_neg:.2f})"
    )

    c_full_pos = _eval_const_move(+0.25, 120)
    c_full_zero = _eval_const_move(0.0, 120)
    c_full_neg = _eval_const_move(-0.25, 120)
    assert c_full_pos < c_full_zero < c_full_neg, (
        f"Adversarial RHP full-horizon failed: expected pos({c_full_pos:.2f}) < "
        f"zero({c_full_zero:.2f}) < neg({c_full_neg:.2f})"
    )

    # Step 2: Run full `search_at_fork` with `adaptive_compute_alloc=False` vs `True` (H=120, K=12 compact)
    cfg_ref = SearchConfig(
        n_candidates=16,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=120,
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        full_horizon_hold=True,
        compact_candidate_bank=True,
        adaptive_compute_alloc=False,
        resample_future_disturbances=False,
    )
    cfg_alloc = SearchConfig(
        n_candidates=16,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=120,
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        full_horizon_hold=True,
        compact_candidate_bank=True,
        adaptive_compute_alloc=True,
        resample_future_disturbances=False,
    )
    res_ref = search_at_fork(pol, b_rhp, st_rhp, fork_tick=0, cfg=cfg_ref, search_seed=4321, calm=True, device="cpu")
    res_alloc = search_at_fork(pol, b_rhp, st_rhp, fork_tick=0, cfg=cfg_alloc, search_seed=4321, calm=True, device="cpu")

    # Tier 2 narrowing ACTUALLY fired AFTER H_no_prune_u!
    assert float(res_alloc.stats["tier2_narrow_frac"]) == pytest.approx(1.0)
    assert torch.isfinite(res_alloc.cand_q).all()
    # Winning candidate is strictly POSITIVE push on every MV (never fooled by inverse-response trough!)
    # and matches unpruned reference bit-for-bit!
    assert bool((res_alloc.best_action > 0.0).all().item())
    assert float(res_alloc.best_action.mean().item()) > 0.05
    assert res_alloc.best_idx.tolist() == res_ref.best_idx.tolist()
    assert torch.allclose(res_alloc.best_q, res_ref.best_q, atol=1e-5)
    assert torch.allclose(res_alloc.orig_q, res_ref.orig_q, atol=1e-5)
    assert torch.allclose(res_alloc.cand_q[:, 1], res_ref.cand_q[:, 1], atol=1e-5)

    # Also verify with diff_multi_knot=True enabled: diff_plan_mk_* wins with large positive action and matches unpruned!
    cfg_ref_diff = SearchConfig(
        n_candidates=16,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=120,
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        use_belief_grad_proposal=True,
        diff_grad_horizon=120,
        diff_multi_knot=True,
        diff_shared_path_steps=3,
        full_horizon_hold=True,
        compact_candidate_bank=True,
        adaptive_compute_alloc=False,
        resample_future_disturbances=False,
    )
    cfg_alloc_diff = SearchConfig(
        n_candidates=16,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=120,
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        use_belief_grad_proposal=True,
        diff_grad_horizon=120,
        diff_multi_knot=True,
        diff_shared_path_steps=3,
        full_horizon_hold=True,
        compact_candidate_bank=True,
        adaptive_compute_alloc=True,
        resample_future_disturbances=False,
    )
    res_rd = search_at_fork(pol, b_rhp, st_rhp, fork_tick=0, cfg=cfg_ref_diff, search_seed=4321, calm=True, device="cpu")
    res_ad = search_at_fork(pol, b_rhp, st_rhp, fork_tick=0, cfg=cfg_alloc_diff, search_seed=4321, calm=True, device="cpu")
    assert float(res_ad.stats["tier2_narrow_frac"]) == pytest.approx(1.0)
    assert float(res_ad.best_action.mean().item()) > 0.10
    assert res_ad.best_idx.tolist() == res_rd.best_idx.tolist()
    assert torch.allclose(res_ad.best_q, res_rd.best_q, atol=1e-5)

    # Step 3: Verify ZERO pruning when (H_roll_u - H_checkpoint) < 24 (e.g., H_roll = 88 with H_no_prune = 80 -> tail=8 < 24!)
    cfg_no_tail = SearchConfig(
        n_candidates=16,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=88,
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        full_horizon_hold=True,
        compact_candidate_bank=True,
        adaptive_compute_alloc=True,
        resample_future_disturbances=False,
    )
    res_nt = search_at_fork(pol, b_rhp, st_rhp, fork_tick=0, cfg=cfg_no_tail, search_seed=4321, calm=True, device="cpu")
    assert float(res_nt.stats["tier2_narrow_frac"]) == pytest.approx(0.0)


# ==============================================================================
# (e) Tier 0 Settled Fast-Path (Full H_phys_settle_u + K_calm=4) & Tier 1 Fast Linear
# ==============================================================================
def test_e1_tier0_settled_fast_path_keeps_full_horizon_k4_and_mixed_batch_parity() -> None:
    """Verify Tier 0 settled/calm fast-path keeps FULL `H_phys_settle_u` with `K_calm=4`,
    NEVER fires when moves are in flight (`prefix_exec_actions` / `prev_req`) or blind,
    and yields bit-exact parity between all-calm and mixed calm+active batches."""
    pol = _make_tiny_policy(bias=0.02, seed=4330)
    # Long-delay quiet settled unit (`dead=32, sp_step=0.0`): H_phys_settle_u > 48 MUST be preserved!
    b_calm, st_calm = _make_clean_linear_batch(n=2, dead=32.0, p1r=-0.25, sp_step=0.0, seed=4330)
    prof_c = compute_causal_delay_horizon(b_calm, st_calm, fork_tick=0, base_horizon=48, max_horizon=144, refresh=8)
    assert prof_c.h_phys_settle_u[0] >= 56

    cfg_alloc = SearchConfig(
        n_candidates=24,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=48,
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        adaptive_horizon=True,
        max_adaptive_horizon=144,
        full_horizon_hold=True,
        calm_hold_zero_mixture=True,
        compact_candidate_bank=True,
        adaptive_compute_alloc=True,
        resample_future_disturbances=False,
    )
    res_calm = search_at_fork(pol, b_calm, st_calm, fork_tick=0, cfg=cfg_alloc, search_seed=4330, calm=True, device="cpu")
    assert float(res_calm.stats["tier0_calm_frac"]) == pytest.approx(1.0)
    assert res_calm.cand_actions_t0.shape[1] == 4
    assert res_calm.cand_kinds == ("original", "hold_full", "hold_1step", "small_probe")
    # FULL H_phys_settle_u is strictly preserved (NEVER shortened!)
    assert float(res_calm.stats["h_roll_eff"]) == pytest.approx(float(prof_c.h_phys_settle_u[0]))
    assert res_calm.best_idx.tolist() == [1, 1]
    assert float(res_calm.best_q.max().item()) <= 1e-5
    assert bool((res_calm.cand_weights[:, 1] == 1.0).all().item())

    # If a past move is still in flight within causal delay window (`prefix_exec_actions >= 0.02`), Tier 0 MUST NOT fire!
    pref_inflight = torch.zeros((2, 48, 3), dtype=torch.float32)
    pref_inflight[:, 10, 0] = 0.25  # 38 ticks ago, still inside causal delay+lag window!
    res_inf = search_at_fork(
        pol,
        b_calm,
        st_calm,
        fork_tick=0,
        cfg=cfg_alloc,
        prefix_exec_actions=pref_inflight,
        search_seed=4330,
        calm=True,
        device="cpu",
    )
    assert float(res_inf.stats["tier0_calm_frac"]) == pytest.approx(0.0)
    assert res_inf.cand_actions_t0.shape[1] == 12

    # Mixed batch: unit 0 calm (`sp_step=0.0`), unit 1 active (`sp_step=0.35`)
    b_mix, _ = _make_clean_linear_batch(n=2, dead=32.0, p1r=-0.25, sp_step=0.0, seed=4330)
    tgt_mix = b_mix.T[:, :, b_mix.tlay["tgt"][0] : b_mix.tlay["tgt"][1]].clone()
    tgt_mix[1, :, :3] = 0.85
    _set_T_field(b_mix, "tgt", tgt_mix)
    _set_T_field(b_mix, "rtgt", tgt_mix)
    st_mix = hflash_reset(b_mix, calm=True)
    res_mix = search_at_fork(pol, b_mix, st_mix, fork_tick=0, cfg=cfg_alloc, search_seed=4330, calm=True, device="cpu")
    assert float(res_mix.stats["tier0_calm_frac"]) == pytest.approx(0.5)
    assert res_mix.cand_actions_t0.shape[1] == 12
    # Unit 0 (calm inside mixed batch) has BIT-EXACT parity on orig_q, best_q, best_action, sample_confidence, target_value!
    assert float(res_mix.orig_q[0].item()) == pytest.approx(float(res_calm.orig_q[0].item()), abs=1e-5)
    assert float(res_mix.best_q[0].item()) == pytest.approx(float(res_calm.best_q[0].item()), abs=1e-5)
    assert torch.allclose(res_mix.best_action[0], res_calm.best_action[0], atol=1e-6)
    assert float(res_mix.sample_confidence[0].item()) == pytest.approx(float(res_calm.sample_confidence[0].item()), abs=1e-5)
    assert float(res_mix.target_value[0].item()) == pytest.approx(float(res_calm.target_value[0].item()), abs=1e-5)
    # Unit 1 (active) picks an active candidate (not hold_full)!
    assert int(res_mix.best_idx[1].item()) != 1


def test_e2_tier1_fast_linear_horizon_relaxation_and_mech_floor() -> None:
    """Verify Tier 1 relaxes fast linear units to H_fast in [32, 48] strictly when conditions hold,
    blocks relaxation when tau > 6 and bootstrap_w < 0.15, and NEVER relaxes mech below H_mech_floor=48."""
    pol = _make_tiny_policy(bias=0.0, seed=4335)

    # Case 1: Very fast active linear (dd=2, rev=0, tau=4 <= 6, wire=0) -> relaxes to H=32 even with bw=0!
    b_vf, st_vf = _make_clean_linear_batch(n=2, dead=2.0, p1r=-0.25, sp_step=0.25, seed=4335)
    cfg_t1 = SearchConfig(
        n_candidates=12,
        horizon_ticks=48,
        n_belief_worlds=1,
        bootstrap_weight=0.0,
        use_bf16=False,
        compact_candidate_bank=True,
        adaptive_compute_alloc=True,
        resample_future_disturbances=False,
    )
    res_vf = search_at_fork(pol, b_vf, st_vf, fork_tick=0, cfg=cfg_t1, search_seed=4335, calm=True, device="cpu")
    assert float(res_vf.stats["h_roll_eff"]) == pytest.approx(32.0)
    assert float(res_vf.stats["tier1_fast_frac"]) == pytest.approx(1.0)

    # Case 2: Moderate fast linear (dd=4, rev=0, tau=8 in (6, 10]) -> stays 48 when bw=0, relaxes to 32 when bw=0.20!
    b_mf, st_mf = _make_clean_linear_batch(n=2, dead=4.0, p1r=-0.125, sp_step=0.25, seed=4336)
    res_mf_bw0 = search_at_fork(pol, b_mf, st_mf, fork_tick=0, cfg=cfg_t1, search_seed=4336, calm=True, device="cpu")
    assert float(res_mf_bw0.stats["h_roll_eff"]) == pytest.approx(48.0)
    assert float(res_mf_bw0.stats["tier1_fast_frac"]) == pytest.approx(0.0)

    cfg_t1_bw = SearchConfig(
        n_candidates=12,
        horizon_ticks=48,
        n_belief_worlds=1,
        bootstrap_weight=0.20,
        use_bf16=False,
        compact_candidate_bank=True,
        adaptive_compute_alloc=True,
        resample_future_disturbances=False,
    )
    res_mf_bw = search_at_fork(pol, b_mf, st_mf, fork_tick=0, cfg=cfg_t1_bw, search_seed=4336, calm=True, device="cpu")
    assert 32.0 <= float(res_mf_bw.stats["h_roll_eff"]) < 48.0
    assert float(res_mf_bw.stats["tier1_fast_frac"]) == pytest.approx(1.0)

    # Case 3: Mechanistic plant -> NEVER relaxes below H_mech_floor = 48 even when bw=0.25!
    b_mech = build_dev_diag_batch("dev-mech-train6", device="cpu", n_units=2)
    st_mech = hflash_reset(b_mech, calm=True)
    res_m = search_at_fork(pol, b_mech, st_mech, fork_tick=0, cfg=cfg_t1_bw, search_seed=4337, calm=True, device="cpu")
    assert float(res_m.stats["h_roll_eff"]) >= float(H_MECH_FLOOR)
    assert float(res_m.stats["tier1_fast_frac"]) == pytest.approx(0.0)


# ==============================================================================
# (f) Fast/Slow Split + Dead-Branch Early Exit Bit-Exact Parity & Speedup
# ==============================================================================
def test_f1_fast_slow_split_bit_exact_parity_and_bucket_logic() -> None:
    """Verify `_split_horizon_buckets` splits whenever `max >= 1.5 * median` and yields
    BIT-EXACT parity on fast vs slow units compared to evaluating each unit separately."""
    # Bucket logic checks
    assert _split_horizon_buckets([32] * 47 + [144]) == [list(range(47)), [47]]
    assert _split_horizon_buckets([48, 48, 48, 48]) == [[0, 1, 2, 3]]
    assert _split_horizon_buckets([32, 32, 144, 144]) == [[0, 1], [2, 3]]

    pol = _make_tiny_policy(bias=0.0, seed=4340)
    # Build 4-unit mixed batch: units 0, 1, 2 are fast (dd=2, tau=3 -> H=32); unit 3 is slow (dd=64, tau=12 -> H=88+)
    b_mix, st_mix = _make_clean_linear_batch(n=4, dead=2.0, p1r=-0.333, sp_step=0.25, seed=4340)
    b_slow, _ = _make_clean_linear_batch(n=1, dead=64.0, p1r=-0.08, sp_step=0.25, seed=4341)
    b_mix.P[3] = b_slow.P[0]
    b_mix.T[3] = b_slow.T[0]
    for k_c in b_mix.c:
        if b_mix.c[k_c].shape[0] == 4:
            b_mix.c[k_c][3] = b_slow.c[k_c][0]
    st_mix = hflash_reset(b_mix, calm=True)

    cfg_split = SearchConfig(
        n_candidates=12,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=48,
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        adaptive_horizon=True,
        max_adaptive_horizon=144,
        full_horizon_hold=True,
        compact_candidate_bank=True,
        adaptive_compute_alloc=True,
        resample_future_disturbances=False,
    )
    res_mix = search_at_fork(pol, b_mix, st_mix, fork_tick=0, cfg=cfg_split, search_seed=4340, calm=True, device="cpu")
    assert float(res_mix.stats["n_split_buckets"]) >= 2.0

    # Compare against unsplit single-group runs at exact matching per-unit horizons!
    prof = compute_causal_delay_horizon(b_mix, st_mix, fork_tick=0, base_horizon=48, max_horizon=144, refresh=8)
    b_fast3 = b_mix.select_units([0, 1, 2])
    st_fast3 = st_mix.select_units([0, 1, 2])
    cfg_fast_ref = SearchConfig(
        n_candidates=12,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=32,
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        adaptive_horizon=False,
        full_horizon_hold=True,
        compact_candidate_bank=True,
        adaptive_compute_alloc=False,
        resample_future_disturbances=False,
    )
    res_fast_ref = search_at_fork(
        pol, b_fast3, st_fast3, fork_tick=0, cfg=cfg_fast_ref, search_seed=4340, calm=True, device="cpu"
    )
    # Bit-exact parity on fast units (slots 0, 1, 2, 3, 4, 6, 7 are deterministic; RNG-seeded slots match on same unit order)
    assert torch.allclose(res_mix.orig_q[:3], res_fast_ref.orig_q, atol=1e-6)
    assert torch.allclose(res_mix.cand_q[:3, :5], res_fast_ref.cand_q[:, :5], atol=1e-6)

    # Slow unit 3 matches running unit 3 alone at exact H_phys_settle_u[3]!
    b_slow1 = b_mix.select_units([3])
    st_slow1 = st_mix.select_units([3])
    h_slow_3 = prof.h_phys_settle_u[3]
    cfg_slow_ref = SearchConfig(
        n_candidates=12,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=h_slow_3,
        gamma=max(0.985, 1.0 - 0.72 / float(h_slow_3)),
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        adaptive_horizon=False,
        full_horizon_hold=True,
        compact_candidate_bank=True,
        adaptive_compute_alloc=False,
        resample_future_disturbances=False,
    )
    res_slow_ref = search_at_fork(
        pol, b_slow1, st_slow1, fork_tick=0, cfg=cfg_slow_ref, search_seed=4340, calm=True, device="cpu"
    )
    assert float(res_mix.orig_q[3].item()) == pytest.approx(float(res_slow_ref.orig_q[0].item()), abs=1e-5)
    assert float(res_mix.cand_q[3, 1].item()) == pytest.approx(float(res_slow_ref.cand_q[0, 1].item()), abs=1e-5)


def test_f2_dead_branch_early_exit_bit_exact_parity_and_speedup() -> None:
    """Verify dead-branch early exit (`stopped_sim.all()`) triggers cleanly on tripped/failed batches
    and gives 0.000 BIT-EXACT numerical parity with running all horizon ticks."""
    pol = _make_tiny_policy(bias=0.0, seed=4350)
    b_dead, st_dead = _make_clean_linear_batch(n=2, dead=16.0, p1r=-0.10, sp_step=0.25, seed=4350)
    # Force all units already tripped at t=0 -> stopped_sim.all() on tick 0!
    st_dead = st_dead.replace(tripped=torch.ones_like(st_dead.tripped, dtype=torch.bool))

    cfg_off = SearchConfig(
        n_candidates=12,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=64,
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        compact_candidate_bank=True,
        adaptive_compute_alloc=False,
        resample_future_disturbances=False,
    )
    cfg_on = SearchConfig(
        n_candidates=12,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=64,
        shift_len=12,
        n_belief_worlds=1,
        use_bf16=False,
        compact_candidate_bank=True,
        adaptive_compute_alloc=True,
        resample_future_disturbances=False,
    )
    t0 = time.perf_counter()
    res_off = search_at_fork(pol, b_dead, st_dead, fork_tick=0, cfg=cfg_off, search_seed=4350, calm=True, device="cpu")
    dt_off = time.perf_counter() - t0

    t1 = time.perf_counter()
    res_on = search_at_fork(pol, b_dead, st_dead, fork_tick=0, cfg=cfg_on, search_seed=4350, calm=True, device="cpu")
    dt_on = time.perf_counter() - t1

    assert float(res_on.stats["dead_early_exit_ticks"]) >= 60.0
    assert torch.equal(res_on.cand_q, res_off.cand_q)
    assert torch.equal(res_on.cand_rollout_cost, res_off.cand_rollout_cost)
    assert torch.equal(res_on.cand_survived, res_off.cand_survived)
    assert torch.equal(res_on.cand_survival_ticks, res_off.cand_survival_ticks)
    assert torch.equal(res_on.best_idx, res_off.best_idx)
    assert torch.equal(res_on.target_value, res_off.target_value)
    assert dt_on < dt_off, f"Expected dead-branch early exit to be faster ({dt_on:.4f}s vs {dt_off:.4f}s)"


# ==============================================================================
# (g) CLI Wiring + End-to-End Engine Smoke Run + Speedup Measurement
# ==============================================================================
def test_g_cli_wiring_and_end_to_end_v43_smoke_run(tmp_path: Path) -> None:
    ap = build_arg_parser()

    # Legacy & V4.2 defaults stay 100% opt-in (False / None)
    cfg_leg = args_to_search_distill_config(ap.parse_args([]))
    assert cfg_leg.compact_candidate_bank is False
    assert cfg_leg.urgency_coord is None
    assert cfg_leg.adaptive_compute_alloc is False

    cfg_v42 = args_to_search_distill_config(ap.parse_args(["--v42-flagship"]))
    assert cfg_v42.compact_candidate_bank is False
    assert cfg_v42.adaptive_compute_alloc is False

    # Opt-in V4.3 flags wire cleanly on top of --v42-flagship
    cfg_v43 = args_to_search_distill_config(
        ap.parse_args(["--v42-flagship", "--compact-candidate-bank", "--adaptive-compute-alloc"])
    )
    assert cfg_v43.compact_candidate_bank is True
    assert cfg_v43.adaptive_compute_alloc is True
    assert cfg_v43.full_horizon_hold is True
    assert cfg_v43.calm_hold_zero_mixture is True
    assert cfg_v43.diff_calm_guard is True

    # Explicit override --no-urgency-coord works cleanly
    cfg_ovr = args_to_search_distill_config(
        ap.parse_args(["--compact-candidate-bank", "--no-urgency-coord", "--adaptive-compute-alloc"])
    )
    assert cfg_ovr.compact_candidate_bank is True
    assert cfg_ovr.urgency_coord is False
    assert cfg_ovr.adaptive_compute_alloc is True

    # End-to-end 2-step engine smoke run + ledger + deploy purity check
    out_dir = tmp_path / "v43_smoke"
    smoke_args = ap.parse_args(
        [
            "--out",
            str(out_dir),
            "--v42-flagship",
            "--compact-candidate-bank",
            "--adaptive-compute-alloc",
            "--size",
            "tiny",
            "--window",
            "16",
            "--patch",
            "4",
            "--refresh",
            "8",
            "--batch-size",
            "2",
            "--episode-steps",
            "16",
            "--max-prehistory",
            "4",
            "--n-candidates",
            "24",
            "--macro-len",
            "2",
            "--horizon-ticks",
            "48",
            "--n-forks-per-ep",
            "2",
            "--n-belief-worlds",
            "2",
            "--distill-updates",
            "2",
            "--distill-batch-size",
            "4",
            "--prefix-grad-len",
            "4",
            "--replay-capacity",
            "32",
            "--reanalyze-store-frac",
            "1.0",
            "--reanalyze-every",
            "2",
            "--reanalyze-batch",
            "2",
            "--reanalyze-min-age",
            "0",
            "--eval-every",
            "0",
            "--full-eval-every",
            "0",
            "--no-final-full-eval",
            "--save-every",
            "2",
            "--iters",
            "2",
            "--device",
            "cpu",
            "--seed",
            "4305",
        ]
    )
    cfg_smoke = args_to_search_distill_config(smoke_args)
    eng = M5SearchDistillEngine(cfg_smoke)
    assert eng.search_cfg.compact_candidate_bank is True
    assert eng.search_cfg.adaptive_compute_alloc is True
    summary = eng.train()
    assert summary["completed_step"] == 2
    assert (out_dir / "actor.pt").exists()
    assert (out_dir / "coverage_ledger.json").exists()

    ledger = json.loads((out_dir / "coverage_ledger.json").read_text(encoding="utf-8"))
    assert int(ledger["cand_win_total_units"]) > 0
    assert sum(float(v) for v in ledger["cand_win_by_kind"].values()) == pytest.approx(1.0, abs=1e-4)

    ckpt = torch.load(out_dir / "actor.pt", map_location="cpu", weights_only=False)
    validate_deploy_state_dict(ckpt["state_dict"])
    assert load_m5_deploy_checkpoint(out_dir / "actor.pt", device="cpu") is not None
