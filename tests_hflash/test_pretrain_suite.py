"""Automated physics, Radau ODE parity, safety interlock, and zero-leakage tests for hflash.plants.pretrain_suite."""
from __future__ import annotations

import ast
import pathlib
import re

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from hflash.bench.suites import MECH_DEV_FAMILIES, MECH_HELDOUT_FAMILIES, MECH_INDUSTRIAL_FAMILIES
from hflash.control.baselines import StaticMPC
from hflash.control.oracle import ExactLinearNow
from hflash.core.step import observe, reset, step
from hflash.engine.solver import Mech
from hflash.plants.mech_builder import build_mech
from hflash.plants.pretrain_suite import MECH_PRETRAIN_FAMILIES, PRETRAIN_META, PRETRAIN_PLANTS
from hflash.plants.registry import REGISTRY

F64 = torch.float64
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SUITE_DIR = REPO_ROOT / "hflash" / "plants" / "pretrain_suite"
ALL_NAMES = tuple(PRETRAIN_PLANTS.keys())

EXTREME_RUNAWAY = {
    "plantwide_rxn_col": {"F_A": 3.2, "F_B": 3.2, "F_cw_r": 0.4, "u_purge": 0.04, "u_rec": 0.2},
    "plantwide_rxn_utility": {"F_A": 3.2, "F_B": 3.2, "F_cw_r": 0.4, "F_fuel_u": 3.8, "F_fan_cw": 0.4},
    "plantwide_dual_train": {"F_A1": 2.8, "F_B1": 2.8, "F_cw1": 0.35, "F_fuel_s": 4.0, "F_ct_air": 0.45},
    "semicon_rtp": {"u_lamp1": 1.0, "u_lamp2": 1.0, "u_lamp3": 1.0, "u_lamp4": 1.0, "u_lamp5": 0.05, "F_gas": 0.15},
    "hrsg_steam_net": {"F_fw_hp": 40.0, "F_spray": 0.0, "u_hp": 0.20, "Q_gt": 130.0},
    "cryo_heatpump": {"u_comp": 0.15, "u_eev": 1.0, "u_cond": 0.15, "Q_load": 185.0},
    "petlyuk_dwcol": {"L_ref": 4.5, "V_reb": 4.9},
    "polymer_extruder": {"N_screw": 160.0, "F_feed": 5.4, "Q_z1": -12.0, "Q_z2": -12.0, "visc_in": 1.32},
    "rotary_kiln": {"F_fuel": 15.0, "F_air": 55.0, "F_raw": 35.0},
    "microgrid_bess_hx": {"P_bess": 220.0, "u_cool": 0.15, "P_grid": 360.0, "P_load": 180.0},
    "exothermic_cstr_direct": {"F_cw": 1.2, "F_trim": 0.12, "F_in": 9.0, "F_out": 9.0},
    "mixing_tank_cascade": {"F_hot_sp": 1.5, "F_cold_sp": 1.5, "F_out_sp": 32.0, "P_hdr": 0.25},
    "district_cooling_2z": {"u_pump": 1.0, "u_chw_1": 1.0, "u_chw_2": 1.0, "T_amb": 41.0},
    "district_cooling_4z": {"u_pump": 1.0, "u_chw_1": 1.0, "u_chw_2": 1.0, "u_chw_3": 1.0, "u_chw_4": 1.0, "T_amb": 41.0},
    "district_cooling_6z": {"u_pump": 1.0, "u_chw_1": 1.0, "u_chw_2": 1.0, "u_chw_3": 1.0, "u_chw_4": 1.0, "u_chw_5": 1.0, "u_chw_6": 1.0, "T_amb": 41.0},
    "transport_inventory_net": {"F_in1": 1.0, "F_in2": 1.0, "u_bst": 0.25, "P_feed": 1.35},
}
OPEN_LOOP_UNSTABLE_PLANTS = {"exothermic_cstr_direct"}


def test_pretrain_suite_clean_mit_hygiene_and_zero_eval_overlap():
    py_files = sorted(SUITE_DIR.glob("*.py"))
    assert len(py_files) == 15, f"Expected __init__.py + 14 plant modules, found {len(py_files)}"
    bad_word = "a" + "p" + "c"

    for path in py_files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("aio"), f"{path.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("aio"), f"{path.name} imports from {mod}"
        assert "aio." not in src and "'aio'" not in src and '"aio"' not in src
        assert re.search(bad_word, src, flags=re.IGNORECASE) is None, f"Forbidden substring in {path.name}"

    # Strictly disjoint from ALL 20 eval plants and all 18 original mech-dev plants
    pre_set = set(MECH_PRETRAIN_FAMILIES)
    assert len(pre_set) == 16
    assert pre_set.isdisjoint(set(MECH_HELDOUT_FAMILIES))
    assert pre_set.isdisjoint(set(MECH_INDUSTRIAL_FAMILIES))
    assert pre_set.isdisjoint(set(MECH_DEV_FAMILIES))

    bib_text = (REPO_ROOT / "CITATIONS.bib").read_text(encoding="utf-8")
    keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_text))
    for name in MECH_PRETRAIN_FAMILIES:
        info = REGISTRY[name]
        assert info.split == "train" and info.heldout is False and info.license == "MIT"
        assert info.suite == "pretrain_suite" and info.has_trip is True
        assert info.nx <= 20 and info.nmv >= 4
        meta = PRETRAIN_META[name]
        assert meta["license"] == "MIT" and meta["heldout_recommended"] is False
        for ck in meta["citations"]:
            assert ck in keys, f"{name}: missing BibTeX key {ck!r}"


@pytest.mark.parametrize("name", ALL_NAMES)
def test_pretrain_plant_steady_stability_radau_parity_and_trip(name: str):
    P = PRETRAIN_PLANTS[name]()
    M = Mech([P], n=1, dtype=F64)

    # 1. Exact steady-state convergence & stability
    xn, _, ok = M.steady(M.wnom, M.pnom)
    assert bool(ok[0]), f"{name}: nominal steady state failed to converge"
    f_res = float(M.f(xn, M.wnom, M.pnom).abs().max())
    assert f_res < 1e-6, f"{name}: steady residual {f_res:.2e} >= 1e-6"

    _, _, Jx, Jw, Cx, Cw = M.linearise(xn, M.wnom, M.pnom)
    max_re = float(np.max(np.real(np.linalg.eigvals(Jx[0].numpy()))))
    if name in OPEN_LOOP_UNSTABLE_PLANTS:
        assert max_re > 0.0, f"{name}: expected genuine open-loop unstable pole, got maxRe={max_re}"
    else:
        assert max_re < 0.0, f"{name}: nominal Jacobian unstable (maxRe={max_re})"

    # Full-rank steady-state controllability on tracked outputs
    mv_idx = [i for i, w in enumerate(P.ws) if w["kind"] == "mv"]
    trk_idx = [i for i, o in enumerate(P.ys) if o.get("track")]
    G = (-Cx[0].numpy() @ np.linalg.pinv(Jx[0].numpy()) @ Jw[0].numpy()) + Cw[0].numpy()
    G_tm = G[np.ix_(trk_idx, mv_idx)]
    mv_span = np.array([P.ws[i]["hi"] - P.ws[i]["lo"] for i in mv_idx], dtype=np.float64)
    cv_band = np.array([P.ys[i]["band"] for i in trk_idx], dtype=np.float64)
    svals = np.linalg.svd(G_tm * (mv_span[None, :] / cv_band[:, None]), compute_uv=False)
    assert float(svals[-1]) > 0.01, f"{name}: rank-deficient gain matrix (smin={svals[-1]})"

    # Nominal output placement inside target/lo/hi/trip
    yn = M.y(xn, M.wnom, M.pnom)[0].numpy()
    for j, o in enumerate(P.ys):
        yv = float(yn[j])
        assert o["range"][0] <= yv <= o["range"][1], f"{name}.{o['name']} outside range"
        if "target" in o:
            assert o["target"][0] <= yv <= o["target"][1], f"{name}.{o['name']} outside target"
        if "lo" in o:
            assert yv > o["lo"], f"{name}.{o['name']} <= lo"
        if "hi" in o:
            assert yv < o["hi"], f"{name}.{o['name']} >= hi"
        if "trip" in o:
            assert o["trip"][0] < yv < o["trip"][1], f"{name}.{o['name']} trips at nominal"

    # 2. Independent SciPy Radau ODE cross-validation over 10 decision steps
    w_step = M.wnom.clone()
    for idx in mv_idx:
        lo_w, hi_w = P.ws[idx]["lo"], P.ws[idx]["hi"]
        w_step[0, idx] = min(hi_w, float(w_step[0, idx]) + 0.05 * (hi_w - lo_w))
    h = P.dt / P.time_unit
    n_steps = 10
    x_hf = xn.clone()
    ys_hf = []
    for _ in range(n_steps):
        x_hf = M.advance(x_hf, w_step, M.pnom, guard_mode="adaptive")
        ys_hf.append(M.y(x_hf, w_step, M.pnom)[0].numpy())
    ys_hf = np.stack(ys_hf)

    def rhs(_t, x_np):
        return M.f(torch.tensor(x_np[None, :], dtype=F64), w_step, M.pnom)[0].numpy()

    def jac(_t, x_np):
        return M.fj(torch.tensor(x_np[None, :], dtype=F64), w_step, M.pnom)[1][0].numpy()

    sol = solve_ivp(
        rhs,
        (0.0, n_steps * h),
        xn[0].numpy(),
        method="Radau",
        t_eval=np.arange(1, n_steps + 1, dtype=np.float64) * h,
        jac=jac,
        rtol=1e-8,
        atol=1e-10,
    )
    assert sol.success, f"{name}: solve_ivp failed"
    ys_ivp = np.stack(
        [M.y(torch.tensor(sol.y[:, k : k + 1].T, dtype=F64), w_step, M.pnom)[0].numpy() for k in range(n_steps)]
    )
    bands = np.array([o["band"] for o in P.ys], dtype=np.float64)
    err_bands = float(np.max(np.abs(ys_hf - ys_ivp) / bands[None, :]))
    assert err_bands < 0.25, f"{name}: Radau parity err {err_bands:.4f} bands >= 0.25"

    # 3. Safety interlock activation under sustained extreme push
    w_ex = M.wnom.clone()
    wmap = {w["name"]: i for i, w in enumerate(P.ws)}
    for k, v in EXTREME_RUNAWAY[name].items():
        w_ex[0, wmap[k]] = float(v)
    x_tr = xn.clone()
    tripped = False
    for _ in range(50):
        x_tr = M.advance(x_tr, w_ex, M.pnom, guard_mode="adaptive")
        y_tr = M.y(x_tr, w_ex, M.pnom)[0].numpy()
        for j, o in enumerate(P.ys):
            if "trip" in o and (y_tr[j] <= o["trip"][0] or y_tr[j] >= o["trip"][1]):
                tripped = True
                break
        if tripped:
            break
    assert tripped, f"{name}: safety trip did not activate under sustained extreme push"


def test_pretrain_suite_build_mech_and_controllers():
    # Build mixed 10-plant batch across 48x20 (accommodates 12-MV & 16-MV coupled plantwide complexes!)
    b = build_mech(
        10,
        seed=404,
        plants=MECH_PRETRAIN_FAMILIES,
        dims="48x20",
        nseg=4,
        stratified=True,
        fast_train=True,
        dtype=torch.float32,
    )
    assert b.n == 10 and b.nmv == 20 and b.ncv == 48
    for ctl_kind in ("static", "exact"):
        st = reset(b)
        if ctl_kind == "static":
            ctl = StaticMPC.from_batch(b, horizon=24)
            ctl.reset(b.public_spec())
        else:
            ctl = ExactLinearNow(horizon=24)
            ctl.reset(b)
        for kk in range(6):
            obs = observe(b, st, kk)
            a = ctl.act(obs) if ctl_kind == "static" else ctl.act(b, st, kk, obs)
            assert torch.isfinite(a).all(), f"{ctl_kind} returned non-finite action at k={kk}"
            st, out = step(b, st, a, kk, guard_mode="adaptive_fast")
            assert torch.isfinite(out.loss).all(), f"{ctl_kind} produced non-finite loss at k={kk}"


@pytest.mark.parametrize(
    "name,expected_nmv,cross_cvs",
    [
        ("plantwide_rxn_utility", 12, ("T_cw_hdr", "L_b1", "x_bot1", "x_bot2")),
        ("plantwide_dual_train", 16, ("T_r2", "P_r2", "P_hdr", "x_bot_c", "P_stm", "T_cw")),
    ],
)
def test_large_mv_pretrain_plants_cross_unit_physical_coupling(name: str, expected_nmv: int, cross_cvs: tuple[str, ...]):
    """#240: 12-MV and 16-MV pretrain plants must couple mass/energy/utility balances across units (not side-by-side copies)."""
    P = PRETRAIN_PLANTS[name]()
    M = Mech([P], n=1, dtype=F64)
    xn, _, ok = M.steady(M.wnom, M.pnom)
    assert bool(ok[0])
    _, _, Jx, Jw, Cx, Cw = M.linearise(xn, M.wnom, M.pnom)
    mv_idx = [i for i, w in enumerate(P.ws) if w["kind"] == "mv"]
    trk_idx = [i for i, o in enumerate(P.ys) if o.get("track")]
    assert len(mv_idx) == expected_nmv
    G = (-Cx[0].numpy() @ np.linalg.pinv(Jx[0].numpy()) @ Jw[0].numpy()) + Cw[0].numpy()
    G_tm = G[np.ix_(trk_idx, mv_idx)]
    mv_span = np.array([P.ws[i]["hi"] - P.ws[i]["lo"] for i in mv_idx], dtype=np.float64)
    cv_band = np.array([P.ys[i]["band"] for i in trk_idx], dtype=np.float64)
    G_norm = G_tm * (mv_span[None, :] / cv_band[:, None])
    svals = np.linalg.svd(G_norm, compute_uv=False)
    assert len(svals) == expected_nmv and float(svals[-1]) > 0.5
    # Unit-1 MV 0 must materially perturb downstream & shared-utility CVs
    trk_names = {P.ys[idx]["name"]: row for row, idx in enumerate(trk_idx)}
    for cv_name in cross_cvs:
        assert abs(float(G_norm[trk_names[cv_name], 0])) > 0.5, f"{name}: weak cross-unit coupling to {cv_name}"

