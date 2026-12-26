"""Comprehensive tests for Hflash Multi-Loop Block-Diagonal Stitching & Shared-Resource Contention (#591)."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from aio.dense_apc import extract_privileged_snapshot
from aio.m2_env import AdaptiveCausalOracleM2
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m5_search.engine import (
    SearchBatchPrefetcher,
    SearchDistillConfig,
    SearchTicket,
    _init_search_coverage_ledger,
    _update_search_coverage_ledger,
    build_batch_for_search_ticket,
    build_stitch_batch_for_search_ticket,
    sample_search_ticket,
)
from aio.m5_search.teacher_bank import compute_outer_pi_sp_mask
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step


def _make_stitch_ticket(
    idx: int,
    *,
    mode: str,
    n_loops: int,
    comp_topology: str | None = None,
    prior_mode: str = "full",
    wired: bool = False,
    quiet: bool = False,
    prehistory_steps: int = 0,
    batch_size: int = 4,
) -> SearchTicket:
    if mode == "independent_stitch":
        c_tot, m_tot, n_blk = n_loops, n_loops, n_loops
        shape = f"stitch_indep_{n_loops}x{n_loops}"
        topo = None
    else:
        if comp_topology is not None and "x" in comp_topology:
            cs, ms = (int(x) for x in comp_topology.split("x", 1))
        else:
            cs, ms = (2, 2)
        n_indep = max(1, n_loops - cs)
        c_tot = cs + n_indep
        m_tot = ms + n_indep
        n_blk = 1 + n_indep
        shape = f"stitch_shared_{c_tot}x{m_tot}_c{cs}x{ms}"
        topo = f"{cs}x{ms}"
    return SearchTicket(
        iter_idx=9000 + int(idx),
        domain="hflash_stitch",
        domain_draw_idx=int(idx),
        family=mode,
        shape=shape,
        dims=(c_tot, m_tot, 0, n_blk),
        comp_z=None,
        comp_topology=topo,
        mother_topology=None,
        prior_mode=prior_mode,  # type: ignore[arg-type]
        prehistory_steps=int(prehistory_steps),
        prehistory_mode=("cold_start" if prehistory_steps == 0 else ("prbs" if prior_mode == "none" else "pi")),
        quiet=bool(quiet),
        use_work_order=bool(wired),
        batch_size=int(batch_size),
        env_seed=22_000_000 + int(idx) * 37,
        wo_seed=33_000_000 + int(idx) * 41,
        search_seed=44_000_000 + int(idx) * 43,
    )


def test_include_siso_false_bit_exact_regression_and_no_stitch() -> None:
    """When `include_siso=False`, ticket sampling stays 100% bit-exact untouched and emits zero stitch tickets."""
    assert SearchDistillConfig().include_siso is False

    for prio in (False, True):
        for use_mo in (True, False):
            cfg = SearchDistillConfig(
                seed=6001,
                include_siso=False,
                prioritize_long_cross=prio,
                use_mother_graph=use_mo,
                batch_size=48,
                max_batch_24=32,
                max_batch_48=16,
            )
            tkts = [sample_search_ticket(i, cfg) for i in range(500)]
            assert all(t.domain != "hflash_stitch" for t in tkts)
            dom_cnt = {}
            for t in tkts:
                dom_cnt[t.domain] = dom_cnt.get(t.domain, 0) + 1
            assert dom_cnt["hflash_linear"] == 300
            assert dom_cnt["hflash_comp"] == 35
            if use_mo:
                assert dom_cnt["hflash_mech"] == 140
                assert dom_cnt.get("hflash_mother", 0) == 25
            else:
                assert dom_cnt["hflash_mech"] == 165
                assert dom_cnt.get("hflash_mother", 0) == 0

            # Exact repeatability
            assert [sample_search_ticket(i, cfg) for i in range(40)] == tkts[:40]

    # Exact legacy_8b cross-count anchor unchanged when include_siso=False (matching M6 phase1 ticket config)
    cfg_leg = SearchDistillConfig(
        seed=6001,
        include_siso=False,
        prioritize_long_cross=True,
        ticket_hash_mode="legacy_8b",
    )
    tkts_leg = [sample_search_ticket(i, cfg_leg) for i in range(120)]
    assert all(t.domain != "hflash_stitch" for t in tkts_leg)
    assert sum(1 for t in tkts_leg if t.prehistory_steps == 0) == 34
    assert sum(1 for t in tkts_leg if t.prehistory_steps == 0 and not t.use_work_order) == 0
    assert sum(1 for t in tkts_leg if t.quiet) == 6


def test_include_siso_true_stitch_curriculum_balance_and_batch_caps() -> None:
    """When `include_siso=True`, both stitch modes appear cleanly at ~8% each across N in {4,8,12,24}."""
    n_draws = 500
    cfg = SearchDistillConfig(
        seed=6501,
        include_siso=True,
        batch_size=48,
        max_batch_24=32,
        max_batch_48=16,
    )
    tkts = [sample_search_ticket(i, cfg) for i in range(n_draws)]

    dom_cnt: dict[str, int] = {}
    stitch_by_mode_n: dict[tuple[str, int], int] = {}
    for t in tkts:
        dom_cnt[t.domain] = dom_cnt.get(t.domain, 0) + 1
        if t.domain == "hflash_stitch":
            assert t.dims is not None
            key = (t.family, int(t.dims[0]))
            stitch_by_mode_n[key] = stitch_by_mode_n.get(key, 0) + 1

    # Exact 8% independent_stitch + 8% shared_resource_stitch = 16% hflash_stitch
    assert dom_cnt["hflash_stitch"] == 80
    assert dom_cnt["hflash_linear"] == 260
    assert dom_cnt["hflash_mech"] == 105
    assert dom_cnt["hflash_comp"] == 30
    assert dom_cnt["hflash_mother"] == 25

    for mode in ("independent_stitch", "shared_resource_stitch"):
        for n_loops in (4, 8, 12, 24):
            assert stitch_by_mode_n[(mode, n_loops)] == 10

    stitch_tkts = [t for t in tkts if t.domain == "hflash_stitch"]
    # Batch size caps respected cleanly
    assert all(t.batch_size == 32 for t in stitch_tkts if t.dims is not None and t.dims[0] == 24)
    assert all(t.batch_size == 48 for t in stitch_tkts if t.dims is not None and t.dims[0] in (4, 8, 12))
    # Full coverage of prior modes, wired/unwired, quiet/non-quiet, cold/prehistory
    assert {"full", "primary_only", "mixed", "none"} == {t.prior_mode for t in stitch_tkts}
    assert any(t.use_work_order for t in stitch_tkts) and any(not t.use_work_order for t in stitch_tkts)
    assert any(t.quiet for t in stitch_tkts) and any(not t.quiet for t in stitch_tkts)
    assert any(t.prehistory_steps == 0 for t in stitch_tkts) and any(t.prehistory_steps > 0 for t in stitch_tkts)

    # Mother-disabled fallback keeps exact 16% hflash_stitch
    cfg_no_mo = SearchDistillConfig(seed=6501, include_siso=True, use_mother_graph=False)
    tkts_no_mo = [sample_search_ticket(i, cfg_no_mo) for i in range(100)]
    assert sum(1 for t in tkts_no_mo if t.domain == "hflash_stitch") == 16
    assert sum(1 for t in tkts_no_mo if t.domain == "hflash_mother") == 0


@pytest.mark.parametrize("n_loops", [4, 8, 12, 24])
def test_independent_stitch_strict_block_diagonal_and_dynamical_non_interference(n_loops: int) -> None:
    """`independent_stitch` has exact zero off-diagonal K_mv, phi==1, and exact zero cross-loop sensitivity."""
    tkt = _make_stitch_ticket(
        10 + n_loops,
        mode="independent_stitch",
        n_loops=n_loops,
        prior_mode="full",
        wired=False,
        quiet=False,
        batch_size=4,
    )
    batch, st0, meta = build_batch_for_search_ticket(tkt, steps=48, device="cpu")
    assert batch.ncv == n_loops and batch.nmv == n_loops
    assert meta["stitch_mode"] == "independent_stitch"
    assert meta["stitch_coupled_dims"] == (0, 0)
    assert bool((batch.c["warp"] == 0.0).all().item())
    assert bool((batch.c["mech"] == 0.0).all().item())

    # 1. Exact zero off-diagonal K_mv and off-block K_d/K_q across ALL segments!
    eye_cm = torch.eye(n_loops, n_loops, dtype=torch.bool)[None]
    for s_i in range(batch.nseg):
        P_s = batch.params(torch.full((batch.n,), s_i, dtype=torch.long))
        K_mv = P_s["K"][:, :, :n_loops]
        assert float(K_mv[~eye_cm.expand_as(K_mv)].abs().max().item()) == 0.0
        assert float(K_mv[eye_cm.expand_as(K_mv)].abs().min().item()) > 0.0
        K_d = P_s["K"][:, :, n_loops : n_loops + batch.nd]
        K_q = P_s["K"][:, :, n_loops + batch.nd :]
        assert float(K_d[~eye_cm.expand_as(K_d)].abs().max().item()) == 0.0
        assert float(K_q[~eye_cm.expand_as(K_q)].abs().max().item()) == 0.0

    # 2. Exact dynamical non-interference through 28 steps of hflash_step (unpermute=False -> canonical slots)!
    # Perturbing MVs 1..N-1 by +/-1.0 MUST produce EXACT 0.0 change on Loop 0!
    st_a = st0.clone()
    st_b = st0.clone()
    gen = torch.Generator(device="cpu").manual_seed(777 + n_loops)
    for k in range(28):
        a0 = torch.zeros((batch.n, n_loops), dtype=torch.float32)
        a0[:, 0] = 0.45 if (k % 6 < 3) else -0.35
        a_pert = a0.clone()
        a_pert[:, 1:] = torch.where(torch.rand((batch.n, n_loops - 1), generator=gen) > 0.5, 1.0, -1.0)
        st_a, _ = hflash_step(batch, st_a, a0, k, calm=False, unpermute=False)
        st_b, _ = hflash_step(batch, st_b, a_pert, k, calm=False, unpermute=False)
        assert bool((st_a.phi == 1.0).all().item()) and bool((st_b.phi == 1.0).all().item())
        assert float((st_a.yt[:, 0] - st_b.yt[:, 0]).abs().max().item()) == 0.0
        assert float((st_a.v[:, 0] - st_b.v[:, 0]).abs().max().item()) == 0.0
        assert float((st_a.xv[:, 0] - st_b.xv[:, 0]).abs().max().item()) == 0.0
        assert float((st_a.y[:, 0] - st_b.y[:, 0]).abs().max().item()) == 0.0


def test_independent_stitch_mixed_prior_unpaired_and_zone_cvs() -> None:
    """`independent_stitch` produces both mixed-prior unpaired loops (pairing=0) and zone CVs alongside paired loops."""
    seen_zone = False
    seen_mixed_unpaired = False
    seen_all_paired = False
    for idx in range(24):
        pm = "mixed" if (idx % 3 == 0) else ("full" if idx % 3 == 1 else "primary_only")
        wired = bool(idx % 2 == 1)
        tkt = _make_stitch_ticket(
            200 + idx,
            mode="independent_stitch",
            n_loops=8,
            prior_mode=pm,
            wired=wired,
            batch_size=2,
        )
        batch, st, _meta = build_batch_for_search_ticket(tkt, steps=32, device="cpu")
        obs = hflash_observe(batch, st, 0, units="normalized", unpaired=False)
        n_zon = int((obs["cv_is_zone"][0] > 0.5).sum().item())
        n_trk = int((obs["cv_is_tracked"][0] > 0.5).sum().item())
        assert n_zon + n_trk == 8
        if n_zon >= 1:
            seen_zone = True
            z_mask = obs["cv_is_zone"][0] > 0.5
            assert torch.allclose(obs["cv_lo"][0][z_mask], torch.full((n_zon,), -1.0), atol=1e-5)
            assert torch.allclose(obs["cv_hi"][0][z_mask], torch.full((n_zon,), 1.0), atol=1e-5)
            assert bool((obs["cv_lo_active"][0][z_mask] > 0.5).all().item())
            assert bool((obs["cv_hi_active"][0][z_mask] > 0.5).all().item())

        row_paired = obs["pairing"][0].sum(dim=-1) > 0.5  # (8,)
        col_paired = obs["pairing"][0].sum(dim=-2) > 0.5  # (8,)
        n_paired_rows = int(row_paired.sum().item())
        assert n_paired_rows == int(col_paired.sum().item())
        if 1 <= (8 - n_paired_rows) <= 2:
            seen_mixed_unpaired = True
            # Unpaired MVs must have zero gain_sign
            unp_cols = ~col_paired
            assert float(obs["gain_sign"][0][unp_cols].abs().max().item()) == 0.0
        elif n_paired_rows == 8:
            seen_all_paired = True
        if seen_zone and seen_mixed_unpaired and seen_all_paired:
            break

    assert seen_zone, "Expected independent_stitch packets with 1-2 zone CVs"
    assert seen_mixed_unpaired, "Expected independent_stitch mixed-prior packets with 1-2 unpaired loops"
    assert seen_all_paired, "Expected independent_stitch fully-paired packets"


@pytest.mark.parametrize(
    ("n_loops", "cpl_topo"),
    [(4, "2x2"), (4, "3x2"), (8, "2x2"), (8, "3x2"), (8, "4x3"), (12, "4x4"), (24, "3x2"), (24, "4x3")],
)
def test_shared_resource_stitch_coupled_subblock_and_isolated_companions(
    n_loops: int, cpl_topo: str
) -> None:
    """`shared_resource_stitch` enforces strong coupled sub-block (0.5-2.0x diag), exact zero off-block, and dynamical boundary."""
    cs, ms = (int(x) for x in cpl_topo.split("x", 1))
    n_indep = n_loops - cs
    tkt = _make_stitch_ticket(
        300 + n_loops * 7 + cs * 3 + ms,
        mode="shared_resource_stitch",
        n_loops=n_loops,
        comp_topology=cpl_topo,
        prior_mode="full",
        wired=False,
        quiet=False,
        batch_size=4,
    )
    batch, st0, meta = build_batch_for_search_ticket(tkt, steps=48, device="cpu")
    assert batch.ncv == n_loops
    assert batch.nmv == ms + n_indep
    assert meta["stitch_mode"] == "shared_resource_stitch"
    assert meta["stitch_coupled_dims"] == (cs, ms)
    assert bool((batch.c["warp"] == 0.0).all().item())
    assert bool((batch.c["mech"] == 0.0).all().item())

    # 1. Static K_mv block structure across ALL segments
    for s_i in range(batch.nseg):
        P_s = batch.params(torch.full((batch.n,), s_i, dtype=torch.long))
        K_mv = P_s["K"][:, :, : batch.nmv]
        # Exact zero cross-block between coupled subsystem and independent companions
        assert float(K_mv[:, :cs, ms:].abs().max().item()) == 0.0
        assert float(K_mv[:, cs:, :ms].abs().max().item()) == 0.0
        # Independent companion sub-block strictly diagonal
        K_ind = K_mv[:, cs:, ms:]
        eye_ind = torch.eye(n_indep, n_indep, dtype=torch.bool)[None]
        if (~eye_ind).any():
            assert float(K_ind[~eye_ind.expand_as(K_ind)].abs().max().item()) == 0.0
        assert float(K_ind[eye_ind.expand_as(K_ind)].abs().min().item()) > 0.0
        # Coupled sub-block has non-zero off-diagonal entries on EVERY unit
        K_cpl = K_mv[:, :cs, :ms]
        assert bool((K_cpl.abs() > 0.15).all().item())

    # Verify segment-0 conditioning & off-diagonal gain ratio bounds (0.5..2.0x primary gain)
    P0 = batch.params(torch.zeros(batch.n, dtype=torch.long))
    K0_cpl = P0["K"][:, :cs, :ms]
    link0 = batch.c["link"][:, :cs, :ms] > 0.5
    for u in range(batch.n):
        p_rows = []
        used = set()
        for j in range(ms):
            linked = [i for i in range(cs) if bool(link0[u, i, j].item()) and i not in used]
            r_j = linked[0] if linked else j
            p_rows.append(r_j)
            used.add(r_j)
        A_sq = torch.stack([K0_cpl[u, r] for r in p_rows], dim=0)
        sv = torch.linalg.svdvals(A_sq.float())
        assert float(sv[-1].item()) >= 0.10, f"Near-singular coupled block sv={sv.tolist()}"
        for r_idx, row_i in enumerate(p_rows):
            d_i = abs(float(K0_cpl[u, row_i, r_idx].item()))
            for j in range(ms):
                if j == r_idx:
                    continue
                ratio = abs(float(K0_cpl[u, row_i, j].item())) / max(d_i, 1e-6)
                assert 0.45 <= ratio <= 2.10, f"Unexpected off-diag ratio {ratio:.3f}"

    # Verify CapSpec (if active) NEVER touches independent companion MVs [ms:]
    if batch.cap is not None:
        assert not bool(batch.cap.active[:, ms:].any().item())

    # 2. Exact dynamical boundary test:
    # (a) Perturbing coupled MV 0 affects coupled CVs (including off-diagonal rows) AND causes EXACT 0.0 change on independent CVs [cs:]!
    # (b) Perturbing independent companion MVs [ms:] causes EXACT 0.0 change on coupled CVs [:cs]!
    st_base = hflash_reset(batch, calm=True)
    st_cpl_pert = st_base.clone()
    st_ind_pert = st_base.clone()
    for k in range(25):
        a_zero = torch.zeros((batch.n, batch.nmv), dtype=torch.float32)
        a_cpl = a_zero.clone()
        a_cpl[:, 0] = 0.85
        a_ind = a_zero.clone()
        a_ind[:, ms:] = 0.85
        st_base, _ = hflash_step(batch, st_base, a_zero, k, calm=True, unpermute=False)
        st_cpl_pert, _ = hflash_step(batch, st_cpl_pert, a_cpl, k, calm=True, unpermute=False)
        st_ind_pert, _ = hflash_step(batch, st_ind_pert, a_ind, k, calm=True, unpermute=False)

    # Coupled MV 0 moves MULTIPLE CVs in [:cs] (strong cross-coupling!), while leaving [cs:] bit-exact 0.0!
    dy_cpl = (st_cpl_pert.yt[:, :cs] - st_base.yt[:, :cs]).abs()
    assert int((dy_cpl.max(dim=0).values > 1e-3).sum().item()) >= 2, f"Expected >=2 coupled CVs moved, got {dy_cpl.max(dim=0).values}"
    assert float((st_cpl_pert.yt[:, cs:] - st_base.yt[:, cs:]).abs().max().item()) == 0.0
    # Independent companion MVs leave coupled CVs [:cs] bit-exact 0.0!
    assert float((st_ind_pert.yt[:, :cs] - st_base.yt[:, :cs]).abs().max().item()) == 0.0


@pytest.mark.parametrize("mode", ["independent_stitch", "shared_resource_stitch"])
@pytest.mark.parametrize("wired", [False, True])
def test_stitch_oracle_privileged_snapshot_freeze_select_and_prefetch(
    mode: str, wired: bool
) -> None:
    """Both stitch modes pass observe/step, AdaptiveCausalOracleM2, extract_privileged_snapshot, freeze_at, select_units, and prefetcher."""
    tkt = _make_stitch_ticket(
        500 + (10 if mode == "shared_resource_stitch" else 0) + int(wired),
        mode=mode,
        n_loops=8,
        comp_topology=("3x2" if mode == "shared_resource_stitch" else None),
        prior_mode="mixed",
        wired=wired,
        quiet=False,
        prehistory_steps=4,
        batch_size=3,
    )
    batch, st, wo_meta = build_batch_for_search_ticket(tkt, steps=32, device="cpu")
    assert wo_meta["wired"] is wired

    # freeze_at & select_units compatibility
    b_sub = batch.select_units([0, 2])
    assert b_sub.n == 2 and b_sub.ncv == batch.ncv and b_sub.nmv == batch.nmv
    b_fz = batch.freeze_at(4)
    assert b_fz.n == batch.n and b_fz.nseg == 1

    ora = AdaptiveCausalOracleM2(horizon=40, replan_every=2, fast_linear_kernels=True)
    ora.reset(batch)
    outer_pi = compute_outer_pi_sp_mask(batch, device=torch.device("cpu"))
    s_sign = torch.ones((batch.n, batch.nmv), dtype=torch.float32)
    told = torch.ones((batch.n,), dtype=torch.bool)
    prev_yt = st.yt.clone()

    for k in range(20):
        obs = hflash_observe(batch, st, k, units="normalized", unpaired=False)
        mv_conf = (obs["mv_confirmed"] > 0.5) if "mv_confirmed" in obs else torch.ones((batch.n, batch.nmv), dtype=torch.bool)
        mm_ora = (obs["mv_mask"] > 0.5).float() * mv_conf.float() * (~outer_pi).float()
        ora.ensure_linearized(batch, st, k)
        a_can, a_plan = ora.query(batch, st, k, s_sign, mm_ora)
        sr_out = ora.extract_step_response_targets(batch, s_sign, mm_ora, k)
        assert sr_out is not None
        keff, sprof, is_rhp = sr_out
        priv = extract_privileged_snapshot(batch, st, prev_yt, k, told_mask=told, s_sign=s_sign, device=torch.device("cpu"))

        assert bool((priv["has_linear"] == 1.0).all().item())
        assert torch.isfinite(a_can).all() and torch.isfinite(a_plan).all()
        assert torch.isfinite(keff).all() and torch.isfinite(sprof).all() and torch.isfinite(is_rhp).all()
        assert torch.isfinite(priv["p_cv"]).all() and torch.isfinite(priv["p_edge"]).all()

        # Check exact per-row sparsity of step response on unwired batches (public permuted frame!):
        # Note: a long_delay_rhp loop with dead > horizon or gain-reversal fold vertex can have local keff == 0,
        # so the strict non-interference invariant is `<= 1` active MV per independent CV row (ZERO cross-loop leakage!)
        # and multiple active MVs ONLY on the coupled subsystem rows in shared_resource_stitch!
        if not wired and k == 0:
            nz_per_row = (keff.abs() > 1e-4).sum(dim=-1)  # (B, C)
            if mode == "independent_stitch":
                assert bool((nz_per_row <= 1).all().item()), f"Expected <=1 non-zero MV per CV, got {nz_per_row}"
                assert int((nz_per_row == 1).sum().item()) >= batch.n * (batch.ncv - 2)
            else:
                # 3 coupled CVs have up to 2 active MVs; 5 independent CVs have at most 1 active MV (ZERO leakage)
                for u in range(batch.n):
                    cnts = sorted(nz_per_row[u].tolist())
                    assert max(cnts) == 2, f"Expected coupled CVs with 2 active MVs, got {cnts}"
                    assert sum(1 for x in cnts if x == 2) <= 3 and sum(1 for x in cnts if x == 2) >= 2
                    assert sum(1 for x in cnts if x <= 1) >= 5

        a_pub = a_can.masked_fill(outer_pi, 0.0)
        _, a_clip = compute_public_write_auth_and_clip(obs, a_pub, device=torch.device("cpu"), unbatched=False)
        a_clip = a_clip.masked_fill(outer_pi, 0.0)
        prev_yt = st.yt.clone()
        st, out = hflash_step(batch, st, a_clip, k, calm=False, unpermute=True)
        assert torch.isfinite(out.cost).all()
        assert not bool(st.fail.any().item())

    # Prefetcher BytesIO round-trip check
    pf = SearchBatchPrefetcher(workers=1, max_prefetch=2, steps=16)
    try:
        pf.submit(tkt, steps=16)
        b_pf, st_pf, meta_pf = pf.get(tkt, device="cpu", steps=16)
        assert b_pf.ncv == batch.ncv and b_pf.nmv == batch.nmv and meta_pf["stitch_mode"] == mode
        assert torch.allclose(st_pf.yt, build_stitch_batch_for_search_ticket(tkt, steps=16, device="cpu")[1].yt)
    finally:
        pf.close()


def test_stitch_m6_phase1_e2e_collect_and_update(tmp_path: Path) -> None:
    """M6Trainer Phase 1 collect + update runs cleanly end-to-end on both stitch modes (paired, wired, and blind)."""
    from aio.m6.trainer import M6TrainConfig, M6Trainer

    cases = [
        _make_stitch_ticket(701, mode="independent_stitch", n_loops=4, prior_mode="mixed", wired=True, prehistory_steps=4, batch_size=4),
        _make_stitch_ticket(702, mode="shared_resource_stitch", n_loops=4, comp_topology="3x2", prior_mode="full", wired=False, prehistory_steps=4, batch_size=4),
        _make_stitch_ticket(703, mode="shared_resource_stitch", n_loops=4, comp_topology="2x2", prior_mode="none", wired=False, prehistory_steps=36, batch_size=4),
    ]
    cfg = M6TrainConfig(
        size="small",
        out_dir=str(tmp_path / "m6_stitch_p1"),
        seed=6601,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        stage="phase1",
        phase1_iters=3,
        phase1_batch_size=2,
        episode_steps=10,
        max_prehistory=40,
        updates_per_iter=1,
        update_micro_batch=2,
        oracle_horizon=24,
        oracle_replan_every=4,
        eval_every=0,
        full_eval_steps=(),
        save_every=0,
        env_workers=0,
        resume="",
    )
    tr = M6Trainer(cfg, ticket_sampler=lambda i, _c: cases[i % len(cases)])
    for step_idx in (1, 2, 3):
        traj, cs = tr.phase1_collect(step_idx, p_student=0.0)
        assert cs["domain"] == "hflash_stitch"
        assert bool((traj["has_linear"] == 1.0).all().item())
        assert bool(traj["action_mask"].any().item())
        tr.recent_ring.append(traj)
        up = tr.phase1_update(lr_now=3e-4)
        assert torch.isfinite(torch.tensor(up["loss_total"]))
        assert torch.isfinite(torch.tensor(up["loss_pi"]))
        assert torch.isfinite(torch.tensor(up["loss_aux"]))
        assert up["grad_norm"] > 0.0


def test_stitch_coverage_ledger_accounting() -> None:
    """Coverage ledger records `hflash_stitch` & `stitch_family_counts` when `include_siso=True`, leaving legacy untouched."""
    cfg_off = SearchDistillConfig(seed=6501, include_siso=False)
    led_off = _init_search_coverage_ledger(cfg_off)
    assert "hflash_stitch" not in led_off["domain_counts"]
    assert "stitch_family_counts" not in led_off

    cfg_on = SearchDistillConfig(seed=6501, include_siso=True)
    led_on = _init_search_coverage_ledger(cfg_on)
    assert led_on["domain_counts"]["hflash_stitch"] == 0
    assert led_on["stitch_family_counts"] == {"independent_stitch": 0, "shared_resource_stitch": 0}

    t_ind = _make_stitch_ticket(801, mode="independent_stitch", n_loops=8, batch_size=2)
    t_shr = _make_stitch_ticket(802, mode="shared_resource_stitch", n_loops=8, comp_topology="2x2", batch_size=2)
    _update_search_coverage_ledger(led_on, t_ind, {"wired": False})
    _update_search_coverage_ledger(led_on, t_shr, {"wired": True})
    assert led_on["domain_counts"]["hflash_stitch"] == 2
    assert led_on["stitch_family_counts"]["independent_stitch"] == 1
    assert led_on["stitch_family_counts"]["shared_resource_stitch"] == 1
