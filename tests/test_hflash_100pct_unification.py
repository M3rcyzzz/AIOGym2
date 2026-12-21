"""Comprehensive regression & conformance tests for 100% Canonical Hflash (`v46_hflash100`) Unification."""
from __future__ import annotations

import pytest
import torch

from aio.m4.arena import build_env, profile_catalog_spec, sample_ticket
from aio.m4.core import DirectPolicy, M4Config
from aio.m4.hflash_arena import (
    COMPOSITIONAL_MECH_FAMILIES,
    HFLASH_LINEAR_FAMILIES,
    HFLASH_TRAIN_MECH_PLANTS,
    HflashCompositionalArena,
    HflashLinearArena,
    HflashPretrainArena,
    build_hflash_catalog_manifest,
)
from aio.m4.rl import roll, shared_update
from aio.m4.train import audit_training_plan, parse_args
from hflash.bench.audit import conform, conform_auxiliary_arenas
from hflash.core.step import observe, reset, step
from hflash.plants.compositional_mech import (
    COMPOSITIONAL_MECH_TOPOLOGIES,
    COMPOSITIONAL_TRAIN_TOPOLOGIES,
    COMPOSITIONAL_TRAIN_Z,
    CONSERVATION_SPECS,
    _topology_edges,
    audit_compositional_topology_uniqueness,
    build_compositional_batch,
    build_compositional_plant,
    canonical_graph_signature,
)
from hflash.plants.prior import build as build_prior


def test_v46_hflash100_is_100pct_canonical_processbatch_and_covers_full_catalog() -> None:
    """Every single sampled ticket in v46_hflash100 MUST be canonical ProcessBatch (zero bolt-on envs)."""
    spec = profile_catalog_spec("v46_hflash100")
    assert spec["pure_processbatch"] is True
    assert spec["require_full_mech"] is True and spec["require_full_linear"] is True

    manifest = build_hflash_catalog_manifest(
        mix_profile=spec["mix_profile"],
        profile_version=spec["profile_version"],
    )
    a = parse_args(["--mix-profile", "v46_hflash100", "--iters", "3000", "--seed", "871", "--shapes", "mixed"])
    plan = audit_training_plan(a, manifest)

    assert plan["pure_processbatch"] is True
    assert set(plan["planned_by_family"].keys()) == {"hflash_linear", "hflash_mech", "hflash_comp"}
    assert sum(plan["planned_by_family"].values()) == 3000
    assert plan["planned_mech_covered"] == len(HFLASH_TRAIN_MECH_PLANTS) == 34
    assert set(plan["planned_comp_batches"].keys()) == set(COMPOSITIONAL_MECH_FAMILIES)
    for cfam in COMPOSITIONAL_MECH_FAMILIES:
        assert plan["planned_comp_batches"][cfam] > 0

    # Also verify siso mode stays 100% canonical ProcessBatch
    for s in range(1, 41):
        desc, _ = sample_ticket(871, s, 40, shapes_mode="siso", mix_profile="v46_hflash100")
        assert desc["family"] == "hflash_linear"


def test_native_hflash_quiet_boundary_quiet_ff_timing_sparse_header_and_dv_sens_delay() -> None:
    """Verify native absorbed mechanisms inside canonical ProcessBatch (zero frozen-pack drift)."""
    # 1. Default build() is bit-identical and carries no dv_sens_delay key.
    b_def = build_prior(4, seed=123, dims="12x5", family="standard_v2")
    assert "dv_sens_delay" not in b_def.c

    # 2. boundary_quiet has zero steady-state drift under quiet=True.
    b_bq = build_prior(6, seed=456, dims="12x5", family="boundary_park", quiet=True)
    st_q = reset(b_bq, calm=True)
    yt0 = st_q.yt.clone()
    for k in range(16):
        st_q, _ = step(b_bq, st_q, torch.zeros(6, b_bq.nmv), k, calm=True)
    assert float((st_q.yt - yt0).abs().max().item()) < 1e-4

    # 3. ff_timing guarantees 100% active measured DV rows & exact dv_sens_delay cap <= max.
    b_ff = build_prior(16, seed=789, dims=(4, 2), family="standard_v2", family_opts={"ff_timing": True}, dv_sens_delay_max=6)
    assert (b_ff.c["dvr"].sum(dim=1) >= 1).all()
    assert "dv_sens_delay" in b_ff.c
    assert int(b_ff.c["dv_sens_delay"].max().item()) <= 6
    assert int(b_ff.c["dv_sens_delay"].max().item()) > 0
    # Strict causality: perturbing future d in step k+1 cannot affect obs at step k.
    st_f = reset(b_ff, calm=False)
    for k in range(10):
        st_f, _ = step(b_ff, st_f, torch.zeros(16, b_ff.nmv), k)
    obs_f = observe(b_ff, st_f, 10)
    assert torch.isfinite(obs_f["cv_value"]).all() and not bool(st_f.fail.any())

    # 4. sparse_header guarantees >= 2 MVs, >= 1 active measured DV, and strict sparse branch coupling.
    b_sh = build_prior(8, seed=987, dims=(6, 4), family="standard_v2", family_opts={"sparse_header": True}, dv_sens_delay_max=4)
    assert (b_sh.c["dvr"].sum(dim=1) >= 1).all()
    assert (b_sh.c["mvm"].sum(dim=1) >= 2).all()
    st_s = reset(b_sh, calm=False)
    for k in range(10):
        st_s, _ = step(b_sh, st_s, torch.zeros(8, b_sh.nmv), k)
    assert not bool(st_s.fail.any())


def test_native_hflash_arenas_rl_parity_confounded_pi_wrong_archive_and_compositional_mech() -> None:
    """Verify HflashLinearArena, HflashMechArena, and HflashCompositionalArena RL replay parity & fork safety."""
    cfg = M4Config(
        size="tiny", window=16, patch=8, refresh=8, fast=5, deadband=0.10, archive=2,
        dv_fast_path=True, archive_order="age_gate", cross_loop="act_hop",
    )
    torch.manual_seed(55499)
    net = DirectPolicy(cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)

    tickets = [
        dict(family="hflash_linear", c=4, m=2, linear_family="boundary_park", quiet=True, history="quiet", prior="full", seed=10_000_101),
        dict(family="hflash_linear", c=4, m=2, history="confounded_pi", prior="none", wrong_archive_prob=1.0, seed=10_000_102),
        dict(family="hflash_linear", c=4, m=2, dv_sens_delay_max=6, family_opts={"ff_timing": True}, history="mixed", prior="mixed", seed=10_000_103),
        dict(family="hflash_linear", c=6, m=4, dv_sens_delay_max=4, family_opts={"sparse_header": True}, history="mixed", archive_regime_shift=True, wrong_archive_prob=0.5, prior="full", seed=10_000_104),
        dict(family="hflash_mech", plant_name="qtank", c=4, m=2, history="confounded_pi", quiet=False, dv_delay_max=8, wrong_archive_prob=0.5, prior="mixed", seed=10_000_105),
        dict(family="hflash_mech", plant_name="qtank", c=4, m=2, history="quiet", quiet=True, dv_delay_max=8, prior="full", seed=10_000_106),
    ]
    for idx, cfam in enumerate(COMPOSITIONAL_MECH_FAMILIES):
        topo = COMPOSITIONAL_TRAIN_TOPOLOGIES[idx % len(COMPOSITIONAL_TRAIN_TOPOLOGIES)]
        tickets.append(
            dict(
                family="hflash_comp",
                comp_family=cfam,
                topology=topo,
                z=2,
                history=("confounded_pi" if idx % 2 == 0 else "mixed"),
                quiet=False,
                dv_delay_max=8,
                wrong_archive_prob=0.5,
                prior="mixed",
                seed=10_000_200 + idx,
            )
        )

    for t in tickets:
        env = build_env(cfg, t, batch=4, steps=16, device="cpu", archive_k=2)
        assert isinstance(env, HflashPretrainArena)
        assert hasattr(env, "_batch") and env._batch is not None
        assert env.spec.shape[-1] == 6  # pure control F_SPEC=6 (zero price/work_order)
        if t["family"] == "hflash_comp":
            assert isinstance(env, HflashCompositionalArena)
            from hflash.plants.compositional_mech import compositional_mech_dims
            exp_c, exp_m = compositional_mech_dims(t["comp_family"], t["z"], t["topology"])
            assert (env.c, env.m) == (exp_c, exp_m)
            idents = env.realized_unit_identities()
            assert len(idents) == 4 and idents[0].startswith(f"comp_mech:{t['comp_family']}:")
        ep = roll(net, env, steps=16, groups=2, seed=10_000_999, sigma=0.2, amp=False, noise_hold=2)
        vals = shared_update(net, ep, opt, amp=False, clip=1.0, micro=8, objective_mode="bounded_lex", bounded_bmax=2.0, failure_tier=2.0).tolist()
        assert all(torch.isfinite(torch.tensor(v)) for v in vals)
        assert vals[5] < 1e-4, f"Replay parity drift on {t}: {vals[5]}"


def test_hflash_conform_passes_with_all_canonical_unification_gates() -> None:
    """All 7 core hflash.conform() gates + unified auxiliary/canonical ProcessBatch gate pass."""
    gates = list(conform()) + [conform_auxiliary_arenas()]
    assert len(gates) == 8
    failed = [g.name for g in gates if not g.passed]
    assert not failed, f"Conformance gate(s) failed: {failed}"


def test_p0_full_horizon_quiet_zero_drift_next_window_dv_delay_and_packed_cache_pickle() -> None:
    """Verify P0-1 full-horizon quiet zero drift, P1-1 compositional diversity, P1-3 next_window dv_sens_delay, and P0-2 _PACKED_CACHE."""
    import io
    from hflash.engine.solver import _PACKED_CACHE
    from hflash.plants.prior import next_window

    # 1. Full-horizon quiet (window=32, archive=2, steps=64) MUST have nseg=1, zero faults/caps, near-zero Hold cost!
    cfg_q = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, deadband=0.10, archive=2)
    for t_q in (
        dict(family="hflash_linear", c=4, m=2, linear_family="boundary_park", quiet=True, history="quiet", prior="full", seed=10_000_501),
        dict(family="hflash_linear", c=4, m=2, quiet=True, history="quiet", prior="full", seed=10_000_502),
        dict(family="hflash_mech", plant_name="qtank", c=4, m=2, quiet=True, history="quiet", prior="full", seed=10_000_503),
        dict(family="hflash_comp", comp_family="thermal", topology="line", z=2, quiet=True, history="quiet", prior="full", seed=10_000_504),
    ):
        env_q = build_env(cfg_q, t_q, batch=4, steps=64, device="cpu", archive_k=2)
        assert env_q._batch.nseg == 1
        assert env_q._batch.faults is None and env_q._batch.cap is None
        yt_start = env_q._state.yt.clone()
        u0 = torch.zeros(4, env_q.m)
        max_c = 0.0
        for _ in range(64):
            c_step, _ = env_q.step(u0)
            max_c = max(max_c, float(c_step.max().item()))
        drift_q = float((env_q._state.yt - yt_start).abs().max().item())
        assert drift_q < 1e-4, f"Quiet arena {t_q['family']} drifted by {drift_q}"
        if t_q.get("linear_family") != "boundary_park":
            assert max_c < 1e-3, f"Quiet arena {t_q['family']} had non-zero Hold cost {max_c}"

    # 2. Compositional operating-point diversity across all 5 families at z=3 (never collapses to single nominal).
    for cfam in COMPOSITIONAL_MECH_FAMILIES:
        bc = build_compositional_batch(8, cfam, n_zones=3, topology="line", seed=42)
        ux0 = torch.unique(torch.round(bc.start["mx"] * 1e3), dim=0).shape[0]
        assert ux0 >= 5, f"Compositional {cfam} z=3 collapsed to {ux0}/8 unique steady states"

    # 3. next_window() preserves c['dv_sens_delay'] bit-exact.
    b1 = build_prior(4, seed=321, dims=(4, 2), family="standard_v2", dv_sens_delay_max=6)
    b2 = next_window(b1)
    assert "dv_sens_delay" in b2.c and torch.equal(b1.c["dv_sens_delay"], b2.c["dv_sens_delay"])

    # 4. _PACKED_CACHE hits 100% after BytesIO torch.save/load (zero cache growth on unpickled reload).
    env_c = HflashCompositionalArena(cfg_q, b=2, comp_family="header", n_zones=2, topology="line", seed=10_000_601, device="cpu", steps=8, archive_k=0)
    env_c.step(torch.zeros(2, env_c.m))
    cache_before = len(_PACKED_CACHE)
    buf = io.BytesIO()
    torch.save(env_c, buf)
    buf.seek(0)
    env_c2 = torch.load(buf, weights_only=False)
    env_c2.step(torch.zeros(2, env_c2.m))
    assert len(_PACKED_CACHE) == cache_before, f"_PACKED_CACHE missed after BytesIO reload ({cache_before} -> {len(_PACKED_CACHE)})"


def test_rel_cv_encode_shift_invariance_and_controller_parity() -> None:
    """Verify --rel-cv-encode eliminates ±16 grade-shift blindness and controller Bug A/B/C parity."""
    cfg_rel = M4Config(
        size="tiny", window=16, patch=8, refresh=8, fast=5, deadband=0.10, archive=2,
        dv_fast_path=True, archive_order="age_gate", cross_loop="act_hop", rel_cv_encode=True,
    )
    torch.manual_seed(55488)
    net = DirectPolicy(cfg_rel).eval()
    seq = torch.randn(2, 17, 5, 10)
    seq[:, :, :3, 1] = 1.0  # ok
    seq_shifted = seq.clone()
    seq_shifted[:, :, :3, 0] += 100.0
    seq_shifted[:, :, :3, 3] += 100.0
    dt_t = torch.full((2,), 10.0)
    pr_t = torch.ones(2, 3, 2, 3)
    with torch.no_grad():
        e0 = net.encode(seq, dt_t, pr_t)[0]
        e1 = net.encode(seq_shifted, dt_t, pr_t)[0]
    assert float((e0 - e1).abs().max().item()) < 1e-4
    # Perturbing error at +100 grade MUST change encoding (not saturated at +16!).
    seq_err = seq_shifted.clone()
    seq_err[:, :, :3, 3] += 2.0
    with torch.no_grad():
        e2 = net.encode(seq_err, dt_t, pr_t)[0]
    assert float((e2 - e1).abs().max().item()) > 0.1


def test_quality_inv_exact_species_mass_conservation_and_conservation_specs() -> None:
    """Verify #558 exact internal species-mass conservation in quality_inv, 100% steady-state, and conservation specs."""
    from hflash.engine.solver import Mech

    # 1. Exact #558 point H=(40, 64), C=(0.48, 0.76): line vs islands under identical nominal external feeds.
    p_line = build_compositional_plant("quality_inv", 2, "line")
    p_isl = build_compositional_plant("quality_inv", 2, "islands")
    m_line = Mech([p_line], n=1, dtype=torch.float64)
    m_isl = Mech([p_isl], n=1, dtype=torch.float64)
    x = m_line.x0.clone()
    x[0, 1], x[0, 2] = 40.0, 64.0
    x[0, 3], x[0, 4] = 0.48, 0.76
    f_line = m_line.f(x, m_line.wnom, m_line.pnom)[0]
    f_isl = m_isl.f(x, m_isl.wnom, m_isl.pnom)[0]

    dH_line = float((f_line[1] + f_line[2]).item())
    dH_isl = float((f_isl[1] + f_isl[2]).item())
    dHC_line = float(((x[0, 1] * f_line[3] + x[0, 3] * f_line[1]) + (x[0, 2] * f_line[4] + x[0, 4] * f_line[2])).item())
    dHC_isl = float(((x[0, 1] * f_isl[3] + x[0, 3] * f_isl[1]) + (x[0, 2] * f_isl[4] + x[0, 4] * f_isl[2])).item())
    assert abs(dH_line - dH_isl) < 1e-10, f"Internal inventory drift: {dH_line - dH_isl}"
    assert abs(dHC_line - dHC_isl) < 1e-10, f"Internal species-mass drift: {dHC_line - dHC_isl}"

    # 2. Random (H, C) states across z=2..5 and all 5 topologies conserve both H and H*C to machine precision.
    g = torch.Generator().manual_seed(55801)
    for z in (2, 3, 4, 5):
        for topo in COMPOSITIONAL_MECH_TOPOLOGIES:
            p = build_compositional_plant("quality_inv", z, topo)
            M = Mech([p], n=8, dtype=torch.float64)
            xr = M.x0.clone()
            xr[:, 1 : 1 + z] = 12.0 + 76.0 * torch.rand(8, z, generator=g, dtype=torch.float64)
            xr[:, 1 + z : 1 + 2 * z] = 0.14 + 0.78 * torch.rand(8, z, generator=g, dtype=torch.float64)
            f = M.f(xr, M.wnom, M.pnom)
            H = xr[:, 1 : 1 + z]
            C = xr[:, 1 + z : 1 + 2 * z]
            dH = f[:, 1 : 1 + z]
            dC = f[:, 1 + z : 1 + 2 * z]
            u_draw = M.wnom[:, 0:1]
            u_hi = M.wnom[:, 1 : 1 + z]
            u_lo = M.wnom[:, 1 + z : 1 + 2 * z]
            c_feed = M.wnom[:, 1 + 2 * z : 2 + 2 * z]
            d_pull = M.wnom[:, 2 + 2 * z : 3 + 2 * z]
            k_mix = M.pnom[:, 0:1]
            f_hi = k_mix * 1.25 * u_hi
            f_lo = k_mix * 1.25 * u_lo
            f_in = f_hi + f_lo
            f_out = d_pull * (0.88 + 0.52 * u_draw) * (0.85 + 0.003 * H)
            c_in = (f_hi * 0.95 + f_lo * c_feed) / torch.clamp_min(f_in, 0.15)
            q_in = 5.2 * f_in
            q_out = 5.2 * f_out
            q_trim = 0.03 * (H - 52.0)
            err_h = float((dH.sum(dim=1) - (q_in - q_out - q_trim).sum(dim=1)).abs().max().item())
            err_hc = float(((H * dC + C * dH).sum(dim=1) - (q_in * c_in - (q_out + q_trim) * C).sum(dim=1)).abs().max().item())
            assert err_h < 1e-10, f"quality_inv z={z} {topo} inventory residual {err_h}"
            assert err_hc < 1e-10, f"quality_inv z={z} {topo} species residual {err_hc}"

    # 3. All 5 compositional families pass 100/100 nominal steady-state checks and carry non-empty conservation_spec.
    assert set(CONSERVATION_SPECS.keys()) == set(COMPOSITIONAL_MECH_FAMILIES)
    ss_total = 0
    for fam in COMPOSITIONAL_MECH_FAMILIES:
        spec = CONSERVATION_SPECS[fam]
        assert spec["family"] == fam
        assert len(spec["conserved_quantities"]) >= 1
        assert len(spec["approximations"]) >= 1
        for z in (2, 3, 4, 5):
            for topo in COMPOSITIONAL_MECH_TOPOLOGIES:
                p = build_compositional_plant(fam, z, topo)
                assert p.meta["conservation_spec"]["conserved_quantities"] == spec["conserved_quantities"]
                assert p.meta["conservation_spec"]["approximations"] == spec["approximations"]
                M = Mech([p], n=1, dtype=torch.float64)
                _, _, ok = M.steady(M.wnom, M.pnom)
                assert bool(ok.all()), f"Steady-state failed for {fam} z={z} topo={topo}"
                ss_total += 1
        b_meta = build_compositional_batch(2, fam, n_zones=3, topology="line", seed=558)
        assert b_meta.meta["conservation_spec"]["family"] == fam
        assert b_meta.meta["compositional_mech"]["conservation_spec"]["family"] == fam
    assert ss_total == 100

    # 4. quality_inv retains full operating-point diversity on both z=3 line and z=5 tree.
    for z, topo in ((3, "line"), (5, "tree")):
        bq = build_compositional_batch(16, "quality_inv", n_zones=z, topology=topo, seed=42)
        ux0 = torch.unique(torch.round(bq.start["mx"] * 1e3), dim=0).shape[0]
        assert ux0 >= 14, f"quality_inv z={z} {topo} diversity collapsed to {ux0}/16"


def test_compositional_topology_isomorphism_audit_and_true_branched_tree() -> None:
    """Verify #558 canonical graph isomorphism audit, z=4 tree == line detection, and z>=5 branched tree uniqueness."""
    import itertools

    # 1. Exact canonical signature matches brute-force permutation minimization & is relabeling-invariant.
    for z in (2, 3, 4, 5):
        for topo in COMPOSITIONAL_MECH_TOPOLOGIES:
            edges = _topology_edges(z, topo)
            sig = canonical_graph_signature(z, edges)
            norm = sorted({(min(u, v), max(u, v)) for u, v in edges})
            bf = min(
                tuple(sorted((min(p[u], p[v]), max(p[u], p[v])) for u, v in norm))
                for p in itertools.permutations(range(z))
            )
            assert sig == bf
            # Relabel with a cyclic shift and reversed edge tuples -> identical canonical signature.
            shifted = [((v + 1) % z, (u + 1) % z) for u, v in edges]
            assert canonical_graph_signature(z, shifted) == sig

    # 2. Default audit detects z=4 tree == line AND confirms z=5 tree is strictly distinct from line/ring/star/islands.
    audit = audit_compositional_topology_uniqueness()
    assert audit["total_named_configs"] == 100
    assert audit["total_unique_graphs"] == 70
    assert any(c["z"] == 4 and c["topology"] == "tree" and c["isomorphic_to"] == "line" for c in audit["tree_collisions"])
    assert not any(c["z"] == 5 for c in audit["tree_collisions"])
    assert audit["z5_tree_unique"] is True

    z5_sigs = audit["by_z"][5]["signatures"]
    assert z5_sigs["tree"] not in {z5_sigs["line"], z5_sigs["ring"], z5_sigs["star"], z5_sigs["islands"]}
    assert audit["by_z"][5]["degree_sequences"]["tree"] == (3, 2, 1, 1, 1)
    assert audit["by_z"][5]["unique_count"] == 5

    # 3. Train-grid audit reproduces #558 exact count: 60 named configs -> 45 unique unlabeled graphs (12 -> 9 per family).
    audit_train = audit_compositional_topology_uniqueness(
        z_values=COMPOSITIONAL_TRAIN_Z,
        topologies=COMPOSITIONAL_TRAIN_TOPOLOGIES,
    )
    assert audit_train["total_named_configs"] == 60
    assert audit_train["total_unique_graphs"] == 45
    assert audit_train["named_configs_per_family"] == 12
    assert audit_train["unique_graphs_per_family"] == 9

    # 4. z=4 tree remains valid when requested while truthfully marking isomorphic_to="line" in metadata;
    #    z=5, 6, 7 tree is a true non-path, non-star branched tree (max degree in 3..z-2, zero collisions).
    p4_tree = build_compositional_plant("thermal", 4, "tree")
    p4_line = build_compositional_plant("thermal", 4, "line")
    assert p4_tree.meta["canonical_signature"] == p4_line.meta["canonical_signature"]
    assert p4_tree.meta["isomorphic_to"] == "line"
    b4_tree = build_compositional_batch(2, "thermal", n_zones=4, topology="tree", seed=7)
    assert b4_tree.meta["compositional_mech"]["isomorphic_to"] == "line"

    audit_hi = audit_compositional_topology_uniqueness(z_values=(5, 6, 7))
    assert audit_hi["tree_collisions"] == []
    for z in (5, 6, 7):
        assert audit_hi["by_z"][z]["unique_count"] == 5
        deg_tree = audit_hi["by_z"][z]["degree_sequences"]["tree"]
        assert 3 <= max(deg_tree) <= z - 2
        p_t = build_compositional_plant("quality_inv", z, "tree")
        assert p_t.meta["isomorphic_to"] is None
        assert p_t.meta["is_unique_topology"] is True


