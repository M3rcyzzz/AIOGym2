"""Regression tests for #291, #292 (blind + release), #294, and #295."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

import hflash
import aio.m2_train as tr
from aio import dev_val as dv
from aio.m3_net import AIOM3Net
from aio.nodiff_env import ReadyBatch
from hflash.bench.pack import freeze_pack, thaw_pack
from hflash.control.dmc import step_responses
from hflash.control.oracle import compute_batch_sha256
from hflash.engine.solver import Mech
from hflash.plants.mech_builder import build_mech
from hflash.plants.registry import pool


def test_291_and_292_blind_cap_permuted_mv_supervision() -> None:
    """Exact #291 & #292 reproducer:
      - #291: Permuting public MV columns aligns `cap_unobs`, `w_o`, and `w_pl` onto the true physical MV.
      - #292 (blind): Without readback (`narrow_lim=False, expose_obs=False`), k=58,59,60 have 0.0
        target/plan contradiction across opposite hidden cap directions while prefix_diff == 0.
    """
    torch.set_num_threads(1)
    torch.manual_seed(7)
    cpu = torch.device("cpu")
    raw = hflash.build(n=8, dims=(12, 5, 2, 2), family="constraint_conflict_cascade", seed=4242, device="cpu", faults=0.0)
    b = raw.select_units([0] * 8)
    # Identical physical unit & disturbance, swapped public MV cols 0 <-> 1 on units 4..7
    b.mv_perm[4:] = b.mv_perm[4:][:, [1, 0, 2, 3, 4]]
    b = b.to(cpu)
    assert b.cap is not None
    b.cap.expose_obs[[2, 3, 6, 7]] = False
    cap = b.cap
    t = int(cap.k0[0, 0])
    assert t == 58 and not bool(cap.narrow_lim.any()) and bool(cap.expose_obs[0])
    u = float(hflash.reset(b).u[0, 0].item())
    d = u - float(cap.cap_hi[0, 0].item())
    assert 0.18 <= d <= 0.34
    cap.cap_hi[1::2, 0] = 1.0
    cap.cap_lo[1::2, 0] = u + d

    ready = ReadyBatch(
        batch=b, teacher=None, dims=(12, 5), is_mech=False, seed=4242,
        stay_windows=1, unpaired=torch.zeros(8, dtype=torch.bool),
    )
    pol = AIOM3Net(d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12)
    with torch.no_grad():
        for p in pol.parameters():
            p.zero_()

    ep = tr.collect_base_and_tree_m2(
        ready, pol, steps=64, device=cpu, amp=False, mode="policy", base_noise_scale=0.0,
        pair_drop_prob=0.0, pair_sign_prob=0.0, do_tree=False,
        rng=torch.Generator().manual_seed(11), sim_device="cpu",
    )
    wt = tr._world_masks_and_targets_m2(ep, slice(None), 0, 64, cpu, plan_coef=0.8)
    tw = tr._tail_weights_m2(ep, slice(None), 4.0, cpu)
    w, o = tr._oracle_weights_and_target_m2(
        ep, slice(None), 0, 64, wt["cm"], wt["mm"], tw, blind_dag_start=40, blind_dag_mult=0.5, device=cpu
    )

    # #291: Check sample 0 (phys MV0 -> pub slot 0) vs sample 4 (phys MV0 -> pub slot 1)!
    slot0 = int((b.mv_perm[0] == 0).nonzero().item())
    slot4 = int((b.mv_perm[4] == 0).nonzero().item())
    assert slot0 == 0 and slot4 == 1
    # At onset k=58: cap_unobs MUST mask public slot 0 on sample 0, and public slot 1 on sample 4!
    assert bool(ep["cap_unobs"][0, t, slot0].item()) and not bool(ep["cap_unobs"][0, t, 1].item())
    assert bool(ep["cap_unobs"][4, t, slot4].item()) and not bool(ep["cap_unobs"][4, t, 0].item())
    assert float(w[0, t, slot0].item()) == 0.0 and float(wt["w_pl"][0, t, slot0].abs().max().item()) == 0.0
    assert float(w[4, t, slot4].item()) == 0.0 and float(wt["w_pl"][4, t, slot4].abs().max().item()) == 0.0
    # Uncapped physical MV2 (at public slot 1 on sample 0, public slot 0 on sample 4) MUST keep IDENTICAL positive weight!
    assert float(w[0, t, 1].item()) == pytest.approx(float(w[4, t, 0].item()), rel=1e-5, abs=1e-5)
    assert float(w[4, t, 0].item()) > 0.0
    assert float(wt["w_pl"][4, t, 0].min().item()) > 0.0
    # At k=59 (readback arrived): weights recover on the exact SAME physical channel (slot0 on 0, slot4 on 4)
    assert not bool(ep["cap_unobs"][0, t + 1, slot0].item())
    assert not bool(ep["cap_unobs"][4, t + 1, slot4].item())
    assert float(w[0, t + 1, slot0].item()) == pytest.approx(float(w[4, t + 1, slot4].item()), rel=1e-5, abs=1e-5)
    assert float(w[4, t + 1, slot4].item()) > 0.0

    # #292 (blind): sample 2 vs sample 3 (and 6 vs 7): narrow_lim=False, expose_obs=False
    # At k=58, 59, 60 (where public history is identical), ZERO target/plan contradiction across ALL MVs!
    for j in (2, 6):
        f_slot = int((b.mv_perm[j] == 0).nonzero().item())
        for k_chk in (t, t + 1, t + 2):
            assert torch.equal(o[j, k_chk], o[j + 1, k_chk]), f"Blind cap target contradiction at j={j}, k={k_chk}"
            assert torch.equal(wt["p_tgt"][j, k_chk], wt["p_tgt"][j + 1, k_chk]), f"Blind cap plan contradiction at j={j}, k={k_chk}"
            assert bool(ep["cap_unobs"][j, k_chk, f_slot].item()) and float(w[j, k_chk, f_slot].item()) == 0.0


def test_292_cap_release_zero_early_leak() -> None:
    """Exact #292 comment reproducer: unannounced cap release (dur=60 vs dur=72, k0=40, expose_obs=True)
    MUST NOT leak at k=100 while public inputs 0..100 are identical; divergence begins only at k=101."""
    torch.set_num_threads(1)
    torch.manual_seed(7)
    cpu = torch.device("cpu")
    raw = hflash.build(n=12, dims=(12, 5, 2, 2), family="constraint_conflict_cascade", seed=4242, device="cpu", faults=0.0)
    b = raw.select_units([j for j in range(12) for _ in (0, 1)]).to(cpu)
    assert b.cap is not None
    b.cap.expose_obs[:] = True
    b.cap.narrow_lim[:] = False
    b.cap.k0[:, 0] = 40
    b.cap.dur[::2, 0] = 60
    b.cap.dur[1::2, 0] = 72
    t_rel = 100

    ready = ReadyBatch(
        batch=b, teacher=None, dims=(12, 5), is_mech=False, seed=4242,
        stay_windows=1, unpaired=torch.zeros(24, dtype=torch.bool),
    )
    pol = AIOM3Net(d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12)
    with torch.no_grad():
        for p in pol.parameters():
            p.zero_()

    ep = tr.collect_base_and_tree_m2(
        ready, pol, steps=106, device=cpu, amp=False, mode="policy", base_noise_scale=0.0,
        pair_drop_prob=0.0, pair_sign_prob=0.0, do_tree=False,
        rng=torch.Generator().manual_seed(11), sim_device="cpu",
    )
    wt = tr._world_masks_and_targets_m2(ep, slice(None), 0, 106, cpu, plan_coef=0.8)
    tw = tr._tail_weights_m2(ep, slice(None), 4.0, cpu)
    w, o = tr._oracle_weights_and_target_m2(
        ep, slice(None), 0, 106, wt["cm"], wt["mm"], tw, blind_dag_start=40, blind_dag_mult=0.5, device=cpu
    )

    checked_pairs = 0
    for j in range(0, 24, 2):
        if not bool(b.cap.active[j, 0].item()):
            continue
        # Public inputs through t_rel=100 are identical
        pref_diff = max(
            float((ep[k][j, : t_rel + 1].float() - ep[k][j + 1, : t_rel + 1].float()).abs().max().item())
            for k in ("cv_obs", "mv_obs", "pair", "cm", "mm", "dual_mv", "s_sign")
        )
        assert pref_diff == 0.0
        # Therefore at t_rel=100: ZERO oracle action contradiction AND ZERO 5-step plan contradiction across ALL MVs!
        assert float((o[j, t_rel] - o[j + 1, t_rel]).abs().max().item()) == 0.0, f"Early cap-release action leak on pair {j//2}"
        assert float((wt["p_tgt"][j, t_rel] - wt["p_tgt"][j + 1, t_rel]).abs().max().item()) == 0.0, f"Early cap-release plan leak on pair {j//2}"
        checked_pairs += 1
    assert checked_pairs >= 6


def test_294_load_dev_tracks_rejects_mismatch_and_pins_fixed_packs(tmp_path: Path) -> None:
    """Exact #294 reproducer: mismatched unit count raises ValueError (no silent rebuild to 6 units!),
    atomic across multi-track loads, while explicit override binds the exact 3-unit digest & ID."""
    torch.set_num_threads(1)
    device = torch.device("cpu")
    spec = dv.DEV_VAL_SPECS[:1]
    name = spec[0]["name"]
    cfg = dict(steps=60, specs=spec, sim_device="cpu", unit_scale=0.25, amp=False)

    cache0 = dv.DevValCache(steps=60)
    base_bound = dv.bind_dev_val_cache(cache0, device, **cfg)
    b6 = cache0.tracks[name].batch_cpu
    assert b6.n == 6

    fp = tmp_path / "bound.npz"
    info = freeze_pack(b6, fp)
    (back,), _ = thaw_pack(fp, expected_sha256=info["sha256"])

    # 1. Passing 3 units when spec*unit_scale expects 6 MUST raise ValueError & leave cache empty!
    b3 = back.select_units([1, 0, 2])
    h3 = compute_batch_sha256([b3])
    c_err = dv.DevValCache(steps=60)
    with pytest.raises(ValueError, match="unit count mismatch"):
        dv.load_dev_tracks_into_cache(c_err, {name: b3}, device, **cfg)
    assert len(c_err.tracks) == 0, "Failed load_dev_tracks_into_cache must not mutate cache"

    # 2. Explicit allow_unit_count_override=True binds the ACTUAL 3 units (exact digest h3, distinct bound_id!)
    c_ov = dv.DevValCache(steps=60)
    ov_res = dv.load_dev_tracks_into_cache(c_ov, {name: b3}, device, **cfg, allow_unit_count_override=True)
    assert c_ov.tracks[name].batch_cpu.n == 3
    assert c_ov.tracks[name].pinned is True
    assert ov_res[1][name] == h3
    assert ov_res[0] != base_bound[0]
    # Calling bind_dev_val_cache later with mismatched unit_scale=0.25 (6 != 3) MUST fail loudly, never silently rebuild!
    with pytest.raises(ValueError, match="Pinned dev track"):
        dv.bind_dev_val_cache(c_ov, device, **cfg)

    # 3. Atomic multi-track validation: if track 2 fails dims/count check, track 1 is NOT committed
    specs2 = dv.DEV_VAL_SPECS[:2]
    c_atom = dv.DevValCache(steps=60)
    with pytest.raises(ValueError, match="dims mismatch"):
        dv.load_dev_tracks_into_cache(
            c_atom,
            {specs2[0]["name"]: back, specs2[1]["name"]: b3},
            device,
            steps=60,
            specs=specs2,
            unit_scale=0.25,
            sim_device="cpu",
            amp=False,
        )
    assert len(c_atom.tracks) == 0

    # 4. Exact-size variants (roundtrip, no_cap, reverse) still work cleanly and hit cache on subsequent bind!
    for mode, x, exp_same in (("roundtrip", back, True), ("no_cap", back.with_cap(None), False), ("reverse", back.select_units(list(reversed(range(6)))), False)):
        c_v = dv.DevValCache(steps=60)
        val = dv.load_dev_tracks_into_cache(c_v, {name: x}, device, **cfg)
        assert c_v.tracks[name].batch_cpu.n == 6
        assert val[1][name] == compute_batch_sha256([x])
        assert (val[0] == base_bound[0]) is exp_same
        assert val == dv.bind_dev_val_cache(c_v, device, **cfg)


def test_295_unstable_mech_gains_continuity_and_operational_psign() -> None:
    """Exact #295 reproducer:
      1. `Mech.gains` on `exothermic_cstr_direct` returns exact finite equilibrium sensitivity
         `D - C A^{-1} B` (`+2.267872` on T_r vs F_cw) continuously across ALL `pace in [0.50, 1.00]`
         and ALL `doublings in (13, 14, 15)` — zero 1e306 overflow or sign jump at 0.610 -> 0.612!
      2. Operational `psign` emitted by `build_mech` for `exothermic_cstr_direct` matches the real
         16-step causal linear response `S16` (negative for coolant -> temperature), NOT the inverted
         unstable equilibrium branch!
    """
    torch.set_num_threads(1)
    q = pool(["exothermic_cstr_direct"])[0]
    x, w, p = q.nominal()
    paces = torch.tensor([0.50, 0.55, 0.60, 0.610, 0.612, 0.625, 0.75, 1.00], dtype=torch.float64)
    n = len(paces)
    sim = Mech([q], n=n, dtype=torch.float64, pace=paces)
    xn, wn, pn = (z.repeat(n, 1) for z in (x, w, p))
    xn, _, ok = sim.steady(wn, pn)
    assert bool(ok.all())
    _, _, A, B, C, D = sim.linearise(xn, wn, pn)
    g_exact = D - C @ torch.linalg.solve(A, B)

    for rounds in (13, 14, 15):
        _, _, Phi, _, Gv, Gr = sim.gains(xn, wn, pn, doublings=rounds)
        assert bool(torch.isfinite(Gv.float()).all()), f"Non-finite f32 Gv at doublings={rounds}"
        assert bool(torch.isfinite(Gr.float()).all()), f"Non-finite f32 Gr at doublings={rounds}"
        # Exact equilibrium sensitivity matches D - C A^{-1} B across EVERY pace and doublings!
        max_err = float((Gv - g_exact).abs().max().item())
        assert max_err < 1e-6, f"Gv diverged from exact D - C A^-1 B at doublings={rounds}: max_err={max_err}"
        assert torch.allclose(Gv[:, 2, 0], torch.full((n,), 2.267872, dtype=torch.float64), atol=1e-4)

    # Operational psign on build_mech matches real 16-step causal response S[:, 16] across pace values!
    for h in (0.50, 0.625):
        bm = build_mech(
            n=4, plants=["exothermic_cstr_direct"], seed=4242, dims=(12, 5, 2, 2),
            canonical_order=True, permute_slots=False, quiet=True, add_delay=False,
            stratified=True, fast_train=True, pace_range=(h, h),
        )
        for k_c, v_c in bm.c.items():
            if torch.is_floating_point(v_c):
                assert bool(torch.isfinite(v_c).all()), f"Non-finite bm.c[{k_c}] at pace={h}"
        st0 = hflash.reset(bm)
        sr = step_responses(bm, k=0, horizon=16, state=st0, apply_public_perm=False)
        assert bool(torch.isfinite(sr.S).all())
        paired_s16 = (bm.c["link"] * sr.S[:, 16]).sum(dim=1)  # (n, nmv)
        # For every active MV with nonzero psign, psign MUST agree in sign with real 16-step causal response!
        mvm = bm.c["mvm"] > 0.5
        psign = bm.c["psign"]
        check = mvm & (psign.abs() > 0.5) & (paired_s16.abs() > 1e-3)
        assert bool(check.any())
        assert bool(((psign * paired_s16)[check] > 0.0).all()), (
            f"psign contradicted real S16 at pace={h}: psign={psign[check].tolist()}, S16={paired_s16[check].tolist()}"
        )
