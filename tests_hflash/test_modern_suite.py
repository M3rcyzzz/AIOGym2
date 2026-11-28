"""Automated physics, solver, and safety verification for hflash.plants.modern_suite.

Verifies all 8 clean-room MIT modern industrial mechanistic plants against:
  1. Zero `aio` imports in `hflash/plants/modern_suite/` & verified BibTeX citations.
  2. Exact nominal steady-state convergence via `Mech.steady()` (residual < 1e-6).
  3. Independent numerical ODE cross-validation via `scipy.integrate.solve_ivp`
     (Radau, rtol=1e-8, atol=1e-10) over 20 decision steps vs `Mech.advance(..., guard=True)`.
  4. Finite, stable, full-rank controllable linearisation (`Mech.linearise()` / `gains()`).
  5. Safety interlocks (`trip=`): zero false triggers under nominal perturbations,
     guaranteed trip activation under sustained extreme runaway pushes.
  6. Domain-specific conservation laws and nonlinear dynamic signatures for every plant.

Note on parallel Wave-1 development: if `hflash.engine.solver` is not yet present on
`sys.path`, this test module temporarily aliases `aio.sim.{expr,engine,props,flow}` into
`sys.modules['hflash.engine.*']`. Once merged with `hflash.engine`, it runs natively on
`hflash.engine` with zero aliasing.
"""
import ast
import importlib.util
import pathlib
import re
import sys
import types

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp


def _ensure_hflash_engine():
    """Fallback engine alias only when hflash.engine is not yet present in this worktree."""
    try:
        has_engine = importlib.util.find_spec('hflash.engine.solver') is not None
    except ModuleNotFoundError:
        has_engine = False
    if has_engine:
        return
    import hflash
    from aio.sim import engine, expr, flow, props

    eng = types.ModuleType('hflash.engine')
    eng.expr = expr
    eng.solver = engine
    eng.props = props
    eng.flow = flow
    hflash.engine = eng
    sys.modules['hflash.engine'] = eng
    sys.modules['hflash.engine.expr'] = expr
    sys.modules['hflash.engine.solver'] = engine
    sys.modules['hflash.engine.props'] = props
    sys.modules['hflash.engine.flow'] = flow


_ensure_hflash_engine()

from hflash.engine.solver import Mech  # noqa: E402
from hflash.plants.modern_suite import MODERN_META, MODERN_PLANTS  # noqa: E402

F64 = torch.float64
SUITE_DIR = pathlib.Path(__file__).resolve().parents[1] / 'hflash' / 'plants' / 'modern_suite'
ALL_NAMES = tuple(MODERN_PLANTS.keys())

# Extreme sustained push overrides (MV and/or load values) verifying trip= safety interlocks
EXTREME_RUNAWAY = {
    'fccu': {'u_sv': 0.15, 'F_air': 65.0, 'u_fg': 0.15},
    'multidelay_col': {'reflux': 0.04, 'side_draw': 0.11, 'steam': 34.0},
    'fedbatch_bio': {'F_feed': 140.0, 'Q_air': 25.0, 'F_cw': 25.0},
    'dc_chiller': {'u_comp': 0.0, 'u_sec': 0.15, 'u_pri': 0.15, 'Q_it': 1050.0, 'T_wb': 30.0},
    'pem_elec': {'I_stack': 600.0, 'F_cool': 0.05, 'u_cat': 0.08, 'u_an': 1.00},
    'heat_rxn': {'u_byp': 0.0, 'Q_pre': 260000.0, 'F_cw': 0.15},
    'headbox': {'u_pump': 1.00, 'u_air': 0.05, 'u_dil': 0.95},
    'interacting_tanks': {'u1_in': 1.00, 'u2_in': 1.00, 'u3_xfer': 0.05, 'u4_del': 0.05, 'P_sup': 225.0},
}


def _mv_indices(P):
    return [i for i, w in enumerate(P.ws) if w['kind'] == 'mv']


def _load_indices(P):
    return [i for i, w in enumerate(P.ws) if w['kind'] == 'load']


def _track_indices(P):
    return [i for i, o in enumerate(P.ys) if o.get('track')]


def _solve_ivp_trajectory(M, P, x0, w_const, p_const, n_steps):
    """Integrate the Plant ODE system independently using SciPy's Radau solver."""
    h = P.dt / P.time_unit
    t_eval = np.arange(1, n_steps + 1, dtype=np.float64) * h

    def rhs(_t, x_np):
        xt = torch.tensor(x_np[None, :], dtype=F64)
        return M.f(xt, w_const, p_const)[0].numpy()

    def jac(_t, x_np):
        xt = torch.tensor(x_np[None, :], dtype=F64)
        return M.fj(xt, w_const, p_const)[1][0].numpy()

    sol = solve_ivp(
        rhs,
        (0.0, n_steps * h),
        x0[0].numpy(),
        method='Radau',
        t_eval=t_eval,
        jac=jac,
        rtol=1e-8,
        atol=1e-10,
    )
    assert sol.success, f'{P.name}: solve_ivp failed: {sol.message}'
    xs_ivp = sol.y.T  # (n_steps, nx)
    ys_ivp = np.stack([
        M.y(torch.tensor(xs_ivp[k : k + 1], dtype=F64), w_const, p_const)[0].numpy()
        for k in range(n_steps)
    ])
    return xs_ivp, ys_ivp


# ------------------------------------------------------------------ 1. Clean MIT & BibTeX checks
def test_zero_aio_imports_and_clean_mit():
    """All modules in hflash/plants/modern_suite must have zero `aio` imports and MIT metadata."""
    py_files = sorted(SUITE_DIR.glob('*.py'))
    assert len(py_files) == 9, f'Expected __init__.py + 8 plant modules, found {len(py_files)}'

    for path in py_files:
        src = path.read_text(encoding='utf-8')
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith('aio'), f'{path.name} imports {alias.name}'
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ''
                assert not mod.startswith('aio'), f'{path.name} imports from {mod}'
        # Also guard against dynamic string smuggling of aio.*
        assert 'aio.' not in src and "'aio'" not in src and '"aio"' not in src, (
            f'{path.name} contains forbidden aio reference'
        )
        # Keep terminology clean (no legacy acronym)
        assert not re.search(r'\bapc\b', src, flags=re.IGNORECASE), (
            f'{path.name} contains forbidden legacy acronym'
        )


def test_registry_meta_and_bibtex():
    """MODERN_PLANTS, MODERN_META, and CITATIONS_MODERN.bib must be complete and consistent."""
    expected = {
        'fccu',
        'multidelay_col',
        'fedbatch_bio',
        'dc_chiller',
        'pem_elec',
        'heat_rxn',
        'headbox',
        'interacting_tanks',
    }
    assert set(MODERN_PLANTS.keys()) == expected
    assert set(MODERN_META.keys()) == expected

    bib_path = SUITE_DIR / 'CITATIONS_MODERN.bib'
    assert bib_path.exists()
    bib_text = bib_path.read_text(encoding='utf-8')

    # Balanced braces check
    depth = 0
    for ch in bib_text:
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            assert depth >= 0, 'Unbalanced closing brace in CITATIONS_MODERN.bib'
    assert depth == 0, 'Unbalanced opening brace in CITATIONS_MODERN.bib'

    # Extract cite keys and check uniqueness
    keys = re.findall(r'@\w+\{([^,\s]+),', bib_text)
    assert len(keys) == len(set(keys)), f'Duplicate BibTeX keys: {keys}'
    key_set = set(keys)

    for name, meta in MODERN_META.items():
        assert meta['license'] == 'MIT'
        assert isinstance(meta['domain'], str) and meta['domain']
        assert isinstance(meta['regime_tags'], list) and len(meta['regime_tags']) >= 3
        assert isinstance(meta['heldout_recommended'], bool)
        assert isinstance(meta['description'], str) and len(meta['description']) > 20
        assert isinstance(meta['citations'], list) and len(meta['citations']) >= 1
        for cite_key in meta['citations']:
            assert cite_key in key_set, f'{name}: citation {cite_key!r} missing from CITATIONS_MODERN.bib'


# ------------------------------------------------------------------ 2. Nominal steady state
@pytest.mark.parametrize('name', ALL_NAMES)
def test_nominal_steady_state_converges(name):
    """Mech.steady() converges cleanly at nominal inputs with residual < 1e-6 and outputs in spec."""
    P = MODERN_PLANTS[name]()
    M = Mech([P], n=1, dtype=F64)
    xs, ws, ok = M.steady(M.wnom, M.pnom)
    assert bool(ok.all()), f'{name}: Mech.steady() did not converge'

    res = float((M.f(xs, ws, M.pnom).abs() / M.xscale).max())
    assert res < 1e-6, f'{name}: steady-state scaled residual {res:.2e} >= 1e-6'

    y0 = M.y(xs, ws, M.pnom)
    assert bool(torch.isfinite(y0).all())
    assert not bool(M.tripped(y0)[0]), f'{name}: tripped at nominal steady state'

    # Every tracked output lies inside its declared target and range; constraints hold at nominal
    for i, o in enumerate(P.ys):
        v = float(y0[0, i])
        rlo, rhi = o['range']
        assert rlo <= v <= rhi, f'{name}.{o["name"]}={v:.4f} outside range ({rlo}, {rhi})'
        if o.get('track'):
            tlo, thi = o['target']
            assert tlo <= v <= thi, f'{name}.{o["name"]}={v:.4f} outside target ({tlo}, {thi})'
        if 'lo' in o:
            assert v >= o['lo'], f'{name}.{o["name"]}={v:.4f} < lo {o["lo"]}'
        if 'hi' in o:
            assert v <= o['hi'], f'{name}.{o["name"]}={v:.4f} > hi {o["hi"]}'


# ------------------------------------------------------------------ 3. Independent solve_ivp check
@pytest.mark.parametrize('name', ALL_NAMES)
def test_solve_ivp_radau_matches_mech_advance(name):
    """20-step response from nominal matches scipy.integrate.solve_ivp (Radau, 1e-8/1e-10)."""
    P = MODERN_PLANTS[name]()
    M = Mech([P], n=1, dtype=F64)
    xs, ws, ok = M.steady(M.wnom, M.pnom)
    assert bool(ok.all())

    mv_idx = _mv_indices(P)
    w_step = ws.clone()
    for j in mv_idx:
        span = P.ws[j]['hi'] - P.ws[j]['lo']
        w_step[0, j] = min(P.ws[j]['hi'], float(ws[0, j]) + 0.05 * span)

    n_steps = 20
    x_mech = xs.clone()
    ys_mech = []
    for _ in range(n_steps):
        x_mech = M.advance(x_mech, w_step, M.pnom, guard=True)
        ys_mech.append(M.y(x_mech, w_step, M.pnom)[0].numpy())
    ys_mech = np.stack(ys_mech)

    xs_ivp, ys_ivp = _solve_ivp_trajectory(M, P, xs, w_step, M.pnom, n_steps)

    bands = np.array([o['band'] for o in P.ys], dtype=np.float64)
    max_band_err = float(np.max(np.abs(ys_mech - ys_ivp) / bands[None, :]))
    max_state_err = float(np.max(np.abs(x_mech[0].numpy() - xs_ivp[-1]) / M.xscale[0].numpy()))

    # Verify non-trivial movement and tight ODE integrator agreement
    y0_np = M.y(xs, ws, M.pnom)[0].numpy()
    excursion_bands = float(np.max(np.abs(ys_ivp - y0_np[None, :]) / bands[None, :]))
    assert excursion_bands > 0.2, f'{name}: step response barely moved ({excursion_bands:.3f} bands)'
    assert max_band_err < 0.25, f'{name}: solve_ivp output error {max_band_err:.4f} bands >= 0.25'
    assert max_state_err < 5e-3, f'{name}: solve_ivp final state error {max_state_err:.2e} >= 5e-3'


# ------------------------------------------------------------------ 4. Linearisation & controllability
@pytest.mark.parametrize('name', ALL_NAMES)
def test_linearise_finite_and_controllable(name):
    """Mech.linearise() is finite, locally stable, and has full-rank nonzero MV->CV gain."""
    P = MODERN_PLANTS[name]()
    M = Mech([P], n=1, dtype=F64)
    xs, ws, ok = M.steady(M.wnom, M.pnom)
    assert bool(ok.all())

    f, y, A, B, C, D = M.linearise(xs, ws, M.pnom)
    for mat, label in ((f, 'f'), (y, 'y'), (A, 'A'), (B, 'B'), (C, 'C'), (D, 'D')):
        assert bool(torch.isfinite(mat).all()), f'{name}: non-finite {label}'

    Phi, Gam = M.discrete(A, B)
    assert bool(torch.isfinite(Phi).all()) and bool(torch.isfinite(Gam).all())
    rho = float(torch.linalg.eigvals(Phi[0]).abs().max())
    assert rho <= 1.0 + 1e-6, f'{name}: nominal steady state unstable (rho={rho:.4f})'

    mv_idx = _mv_indices(P)
    trk_idx = _track_indices(P)
    assert len(mv_idx) >= 3
    assert len(trk_idx) >= len(mv_idx), f'{name}: need at least one tracked output per MV'

    _, _, _, _, Gv, _ = M.gains(xs, ws, M.pnom)
    assert bool(torch.isfinite(Gv).all())
    G_trk = Gv[0][trk_idx][:, mv_idx]
    mv_span = torch.tensor([P.ws[j]['hi'] - P.ws[j]['lo'] for j in mv_idx], dtype=F64)
    cv_band = torch.tensor([P.ys[i]['band'] for i in trk_idx], dtype=F64)
    G_norm = G_trk * mv_span[None, :] / cv_band[:, None]
    sv = torch.linalg.svdvals(G_norm)

    assert float(sv[-1]) > 1.0, f'{name}: near-singular / degenerate gain matrix (sv={sv.tolist()})'
    # Every MV affects at least one tracked CV; every tracked CV responds to at least one MV
    assert float(G_norm.abs().amax(0).min()) > 1.0
    assert float(G_norm.abs().amax(1).min()) > 1.0


# ------------------------------------------------------------------ 5. Safety interlocks (trip=)
@pytest.mark.parametrize('name', ALL_NAMES)
def test_trips_quiet_at_nominal_and_fire_on_runaway(name):
    """Safety interlocks never false-trip under nominal perturbations and always fire on runaway."""
    P = MODERN_PLANTS[name]()
    M = Mech([P], n=1, dtype=F64)
    assert M.trips, f'{name}: must declare at least one trip= safety interlock'

    xs, ws, ok = M.steady(M.wnom, M.pnom)
    assert bool(ok.all())

    # Mild +/-5% MV and +/-10% load perturbation -> zero false trips over 20 steps
    w_mild = ws.clone()
    for idx, j in enumerate(_mv_indices(P)):
        span = P.ws[j]['hi'] - P.ws[j]['lo']
        sgn = 1.0 if idx % 2 == 0 else -1.0
        w_mild[0, j] = max(P.ws[j]['lo'], min(P.ws[j]['hi'], float(ws[0, j]) + sgn * 0.05 * span))
    for idx, j in enumerate(_load_indices(P)):
        span = P.ws[j]['hi'] - P.ws[j]['lo']
        sgn = -1.0 if idx % 2 == 0 else 1.0
        w_mild[0, j] = max(P.ws[j]['lo'], min(P.ws[j]['hi'], float(ws[0, j]) + sgn * 0.10 * span))

    x = xs.clone()
    for step_k in range(20):
        x = M.advance(x, w_mild, M.pnom, guard=True)
        yk = M.y(x, w_mild, M.pnom)
        assert not bool(M.tripped(yk)[0]), f'{name}: false trip at nominal perturbation step {step_k + 1}'

    # Sustained extreme push -> interlock MUST trigger
    w_ext = ws.clone()
    wnames = [w['name'] for w in P.ws]
    for k_name, val in EXTREME_RUNAWAY[name].items():
        w_ext[0, wnames.index(k_name)] = val

    x = xs.clone()
    tripped = False
    for _ in range(120):
        x = M.advance(x, w_ext, M.pnom, guard=True)
        if bool(M.tripped(M.y(x, w_ext, M.pnom))[0]):
            tripped = True
            break
    assert tripped, f'{name}: trip= safety interlock failed to trigger under sustained runaway push'


# ------------------------------------------------------------------ 6. Domain-specific physics checks
def test_interacting_tanks_exact_mass_conservation_and_supply_sag():
    """Verify exact sum_i A_i dh_i/dt == Q_in1 + Q_in2 - Q_del and header pressure sag coupling."""
    from hflash.plants.modern_suite.interacting_tanks import AREAS, CV_1, CV_2, P_ATM, RHO_G_KPA

    P = MODERN_PLANTS['interacting_tanks']()
    M = Mech([P], n=1, dtype=F64)
    xs, ws, ok = M.steady(M.wnom, M.pnom)
    assert bool(ok.all())

    # Evaluate at an off-equilibrium state with unequal levels and non-nominal valves
    x_test = torch.tensor([[2.6, 1.3, 2.4, 1.5, 165.0]], dtype=F64)
    w_test = ws.clone()
    w_test[0, 0], w_test[0, 1], w_test[0, 2], w_test[0, 3] = 0.72, 0.41, 0.65, 0.48
    f_val = M.f(x_test, w_test, M.pnom)[0]
    y_val = M.y(x_test, w_test, M.pnom)[0]

    # Total inventory rate sum_i A_i * dh_i/dt
    dV_dt = sum(AREAS[i] * float(f_val[i]) for i in range(4))
    P1 = P_ATM + RHO_G_KPA * float(x_test[0, 0])
    P2 = P_ATM + RHO_G_KPA * float(x_test[0, 1])
    P_hdr = float(x_test[0, 4])
    q_in1 = CV_1 * float(w_test[0, 0]) * (P_hdr - P1) / np.sqrt((P_hdr - P1) + 0.5)
    q_in2 = CV_2 * float(w_test[0, 1]) * (P_hdr - P2) / np.sqrt((P_hdr - P2) + 0.5)
    q_del = float(y_val[3])
    assert abs(dV_dt - (q_in1 + q_in2 - q_del)) < 1e-12

    # Supply pressure sag drops header pressure and forces level drawdown
    w_sag = ws.clone()
    w_sag[0, [w['name'] for w in P.ws].index('P_sup')] = 135.0
    x = xs.clone()
    for _ in range(15):
        x = M.advance(x, w_sag, M.pnom, guard=True)
    assert float(x[0, 4]) < float(xs[0, 4]) - 35.0
    assert float(x[0, 0]) < float(xs[0, 0]) - 0.3


def test_multidelay_col_long_unequal_delays():
    """Verify Ogunnaike-Ray unequal delays: side_draw -> T19 (~47 steps) >> steam -> T19 (~5 steps)."""
    P = MODERN_PLANTS['multidelay_col']()
    M = Mech([P], n=1, dtype=F64)
    xs, ws, ok = M.steady(M.wnom, M.pnom)
    assert bool(ok.all())

    # Step responses over 160 steps (= 32 min at dt=12 s)
    S = M.responses(xs, ws, M.pnom, 160)[0]  # (161, ny, nw)
    t19_idx = [o['name'] for o in P.ys].index('T19')
    side_idx = [w['name'] for w in P.ws].index('side_draw')
    stm_idx = [w['name'] for w in P.ws].index('steam')

    resp_side = S[:, t19_idx, side_idx].numpy()
    resp_stm = S[:, t19_idx, stm_idx].numpy()

    # Apparent dead time (time to reach 10% of 160-step value) and 50% rise time
    t10_side = int(np.argmax(np.abs(resp_side) >= 0.10 * abs(resp_side[-1])))
    t50_side = int(np.argmax(np.abs(resp_side) >= 0.50 * abs(resp_side[-1])))
    t10_stm = int(np.argmax(np.abs(resp_stm) >= 0.10 * abs(resp_stm[-1])))

    assert t10_side >= 32, f'Expected long dead time on side_draw->T19, got t10={t10_side} steps'
    assert t50_side >= 55, f'Expected slow delayed rise on side_draw->T19, got t50={t50_side} steps'
    assert t10_stm <= 12, f'Expected short dead time on steam->T19, got t10={t10_stm} steps'
    assert t10_side >= 3.5 * max(t10_stm, 1)


def test_fedbatch_bio_time_varying_volume_and_haldane_inhibition():
    """Verify fed-batch volume accumulation/depletion and Haldane substrate inhibition turnover."""
    P = MODERN_PLANTS['fedbatch_bio']()
    M = Mech([P], n=1, dtype=F64)
    xs, ws, ok = M.steady(M.wnom, M.pnom)
    assert bool(ok.all())

    # Sustained feed pulse accumulates significant broth volume V(t)
    w_hi = ws.clone()
    w_hi[0, 0] = 115.0  # F_feed = 115 L/h vs 60 L/h harvest
    x = xs.clone()
    for _ in range(24):  # 2 hours
        x = M.advance(x, w_hi, M.pnom, guard=True)
    assert float(x[0, 0]) - float(xs[0, 0]) > 95.0, 'Volume should accumulate > 95 L under high feed'

    # Haldane inhibition: specific growth rate dX/dt/X peaks near S* ~ 2.45 g/L and falls at S = 12 g/L
    x_opt = xs.clone()
    x_opt[0, 2] = 2.45
    x_inh = xs.clone()
    x_inh[0, 2] = 12.0
    dX_opt = float(M.f(x_opt, ws, M.pnom)[0, 1])
    dX_inh = float(M.f(x_inh, ws, M.pnom)[0, 1])
    assert dX_opt > dX_inh, 'Haldane inhibition must reduce biomass growth rate at high substrate S'


def test_dc_chiller_boundary_parking_and_cop_nonlinearity():
    """Verify 0% compressor free-cooling boundary parking at low load and lift-dependent COP."""
    P = MODERN_PLANTS['dc_chiller']()
    M = Mech([P], n=1, dtype=F64)
    xs, ws, ok = M.steady(M.wnom, M.pnom)
    assert bool(ok.all())

    # Low IT load + cool wet-bulb -> compressor parks cleanly at u_comp = 0.0 via economizer
    wnames = [w['name'] for w in P.ws]
    w_free = ws.clone()
    w_free[0, wnames.index('u_comp')] = 0.0
    w_free[0, wnames.index('Q_it')] = 180.0
    w_free[0, wnames.index('T_wb')] = 10.0
    x_free, _, ok_free = M.steady(w_free, M.pnom, x0=xs, homotopy=4)
    assert bool(ok_free.all())
    y_free = M.y(x_free, w_free, M.pnom)
    assert not bool(M.tripped(y_free)[0])
    # Total power at u_comp = 0 is purely pump power (< 15 kW vs ~122 kW at nominal)
    ynames = [o['name'] for o in P.ys]
    assert float(y_free[0, ynames.index('P_tot')]) < 15.0

    # At fixed chilled-water supply setpoint T_pri_s, hotter wet-bulb raises lift and degrades COP
    w_hot = ws.clone()
    w_hot[0, wnames.index('T_wb')] = 28.0
    t_pri_idx = ynames.index('T_pri_s')
    t_pri_nom = M.y(xs, ws, M.pnom)[:, t_pri_idx : t_pri_idx + 1]
    x_hot, w_hot_s, ok_hot = M.steady(
        w_hot,
        M.pnom,
        free=[wnames.index('u_comp')],
        rows=[t_pri_idx],
        targets=t_pri_nom,
        band=torch.tensor([[P.ys[t_pri_idx]['band']]], dtype=F64),
        start=(xs, ws, M.pnom),
    )
    assert bool(ok_hot.all())
    cop_nom = float(M.y(xs, ws, M.pnom)[0, ynames.index('COP')])
    cop_hot = float(M.y(x_hot, w_hot_s, M.pnom)[0, ynames.index('COP')])
    assert cop_hot < cop_nom - 0.8, f'Expected COP degradation under higher lift: {cop_nom:.2f} -> {cop_hot:.2f}'


def test_pem_elec_multitimescale_and_membrane_dp_trip():
    """Verify >20x fast-pressure / slow-thermal timescale separation and dP_mem interlock."""
    P = MODERN_PLANTS['pem_elec']()
    M = Mech([P], n=1, dtype=F64)
    xs, ws, ok = M.steady(M.wnom, M.pnom)
    assert bool(ok.all())

    _, _, A, _, _, _ = M.linearise(xs, ws, M.pnom)
    reigs = np.sort(np.abs(torch.linalg.eigvals(A[0]).real.numpy()))
    ratio = float(reigs[-1] / reigs[0])
    assert ratio > 25.0, f'Expected strong fast-pressure / slow-thermal separation, got {ratio:.1f}x'

    # Closing cathode valve while opening anode valve trips dP_mem rapidly
    w_dp = ws.clone()
    w_dp[0, 2] = 0.08  # u_cat closed
    w_dp[0, 3] = 1.00  # u_an wide open
    x = xs.clone()
    dp_idx = [o['name'] for o in P.ys].index('dP_mem')
    tripped_dp = False
    for _ in range(30):
        x = M.advance(x, w_dp, M.pnom, guard=True)
        y = M.y(x, w_dp, M.pnom)
        if float(y[0, dp_idx]) > 4.5 and bool(M.tripped(y)[0]):
            tripped_dp = True
            break
    assert tripped_dp, 'Trans-membrane dP_mem interlock should trip under asymmetric valve push'


def test_heat_rxn_gain_reversal_and_dual_trips():
    """Verify FEHE CSTR steady-state gain sign reversal on C_B and both runaway/extinction trips."""
    P = MODERN_PLANTS['heat_rxn']()
    M = Mech([P], n=1, dtype=F64)
    xs, ws, ok = M.steady(M.wnom, M.pnom)
    assert bool(ok.all())

    cb_idx = [o['name'] for o in P.ys].index('C_B')
    # Gain dC_B / dQ_pre is positive at nominal (~370 K)
    _, _, _, _, G_nom, _ = M.gains(xs, ws, M.pnom)
    g_nom = float(G_nom[0, cb_idx, 1])
    assert g_nom > 0.0

    # At higher preheat + lower bypass (hot branch), gain dC_B / dQ_pre reverses sign to negative
    w_hi = ws.clone()
    w_hi[0, 0] = 0.08
    w_hi[0, 1] = 185000.0
    x = xs.clone()
    for _ in range(120):
        x = M.advance(x, w_hi, M.pnom, guard=True)
    x_hi, _, ok_hi = M.steady(w_hi, M.pnom, x0=x)
    assert bool(ok_hi.all())
    _, _, _, _, G_hi, _ = M.gains(x_hi, w_hi, M.pnom)
    g_hi = float(G_hi[0, cb_idx, 1])
    assert g_hi < 0.0, f'Expected gain sign reversal on C_B, got g_nom={g_nom:.2e}, g_hi={g_hi:.2e}'

    # Extinction trip under full bypass + zero preheat + max cooling
    w_ext_lo = ws.clone()
    w_ext_lo[0, 0], w_ext_lo[0, 1], w_ext_lo[0, 2] = 0.85, 0.0, 3.50
    x = xs.clone()
    quenched = False
    for _ in range(80):
        x = M.advance(x, w_ext_lo, M.pnom, guard=True)
        if bool(M.tripped(M.y(x, w_ext_lo, M.pnom))[0]) and float(x[0, 2]) < 334.0:
            quenched = True
            break
    assert quenched, 'Expected low-temperature extinction trip'


def test_headbox_fast_pressure_and_wire_transport_delay():
    """Verify fast air-pad pressure vs slow level and ~21-step wire-to-reel basis-weight delay."""
    P = MODERN_PLANTS['headbox']()
    M = Mech([P], n=1, dtype=F64)
    xs, ws, ok = M.steady(M.wnom, M.pnom)
    assert bool(ok.all())

    S = M.responses(xs, ws, M.pnom, 60)[0]  # (61, ny, nw) at dt=2 s -> 120 s
    p_idx = [o['name'] for o in P.ys].index('P_tot')
    bw_idx = [o['name'] for o in P.ys].index('BW')
    pump_idx = [w['name'] for w in P.ws].index('u_pump')

    p_resp = S[:, p_idx, pump_idx].numpy()
    bw_resp = S[:, bw_idx, pump_idx].numpy()

    # Air-pad pressure responds within 3 steps, while dry-end basis weight lags >= 18 steps
    t25_p = int(np.argmax(np.abs(p_resp) >= 0.25 * abs(p_resp[-1])))
    t50_bw = int(np.argmax(np.abs(bw_resp) >= 0.50 * abs(bw_resp[-1])))
    assert t25_p <= 3, f'Expected fast pressure jump, got t25={t25_p} steps'
    assert t50_bw >= 18, f'Expected long wire delay on BW, got t50={t50_bw} steps'


def test_fccu_strong_mimo_coupling_and_afterburn():
    """Verify FCCU strong multivariable coupling (off-diagonal RGA) and thermal/dP interplay."""
    P = MODERN_PLANTS['fccu']()
    M = Mech([P], n=1, dtype=F64)
    xs, ws, ok = M.steady(M.wnom, M.pnom)
    assert bool(ok.all())

    _, _, _, _, Gv, _ = M.gains(xs, ws, M.pnom)
    G = Gv[0][:3, :3].numpy()
    rga = G * np.linalg.inv(G).T
    # Strong thermal/hydraulic MIMO coupling: diagonal RGA > 1.2 and off-diagonal |RGA| > 0.3
    assert rga[0, 0] > 1.2 and rga[1, 1] > 1.2
    assert float(np.max(np.abs(rga - np.diag(np.diag(rga))))) > 0.3


def test_heterogeneous_batched_mech_all_eight_plants():
    """All 8 modern plants pack and step cleanly together in a single heterogeneous Mech batch."""
    plants = [MODERN_PLANTS[name]() for name in ALL_NAMES]
    pid = torch.arange(len(plants), dtype=torch.long)
    M = Mech(plants, pid=pid, dtype=F64)
    xs, ws, ok = M.steady(M.wnom, M.pnom)
    assert bool(ok.all()), f'Batched steady failed for {[ALL_NAMES[i] for i, v in enumerate(ok) if not v]}'
    x1 = M.advance(xs, ws, M.pnom, guard=True)
    y1 = M.y(x1, ws, M.pnom)
    assert bool(torch.isfinite(x1).all()) and bool(torch.isfinite(y1).all())
    assert not bool(M.tripped(y1).any())

