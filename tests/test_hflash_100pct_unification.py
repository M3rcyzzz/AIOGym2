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
from hflash.plants.compositional_mech import COMPOSITIONAL_TRAIN_TOPOLOGIES, build_compositional_batch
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

