"""Regression tests for W41: GitHub Issues #869 (DEV blind active-slot remap) & #870 (wired closed-loop Volterra scatter_add_, StaticMPC write-point alignment, and wired oracle anchor recovery)."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from aio.m4.dev_diag_720 import (
    DEV_PACKS_DIR,
    _build_orthogonal_probe_schedule,
    _generate_blind_prehistory,
    build_dev_diag_batch,
)
from aio.wired_linear import linearize_wired_closed_loop_volterra as aio_lin_volterra
from hflash.bench.pack import thaw_pack
from hflash.control.baselines import Hold, StaticMPC
from hflash.control.dmc import step_responses
from hflash.control.wired_linear import linearize_wired_closed_loop_volterra as hf_lin_volterra
from hflash.core.step import observe, reset, step
from hflash.plants import prior as PR
from hflash.wiring import ChannelWiringSpec, compile_wiring_recipe
import scripts.build_dev_bench_refs as ref_builder

REPO_ROOT = Path(__file__).resolve().parents[1]


# ==============================================================================
# 1. Issue #869 — DEV Blind Prehistory Active-Slot Cyclic Remap (All 16 Units)
# ==============================================================================
@pytest.mark.parametrize("units", ("physical", "normalized"))
def test_issue_869_permuted_prehistory_remaps_all_active_slots_and_preserves_continuity(units: str) -> None:
    """Every active MV & CV slot on all 16 units of dev-blind-12x5 receives genuine donor excitation with 0 handover jump."""
    torch.set_num_threads(1)
    b = build_dev_diag_batch("dev-blind-12x5", device="cpu", n_scale=1.0)
    pre = _generate_blind_prehistory(b, prehistory_steps=64, probe_amp=0.25, units=units, calm=False)  # type: ignore[arg-type]
    end_obs = pre["handover_obs"]

    # Exact zero-discontinuity adjacent handover continuity
    assert float((pre["permuted_seq"][-1][0]["cv_value"] - end_obs["cv_prev"]).abs().max().item()) < 1e-5
    assert float((pre["permuted_seq"][-1][0]["mv_pos"] - end_obs["mv_prev_pos"]).abs().max().item()) < 1e-5

    mv_mask0 = pre["real_seq"][0][0]["mv_mask"]
    for u in range(b.n):
        active_mvs = [j for j in range(b.nmv) if float(mv_mask0[u, j].item()) > 0.5]
        assert len(active_mvs) >= 1
        du_perm_unit = sum(float((o["mv_pos"][u] - o["mv_prev_pos"][u]).abs().sum().item()) for o, _ in pre["permuted_seq"])
        da_perm_unit = sum(float(a[u].abs().sum().item()) for _, a in pre["permuted_seq"])
        dy_perm_unit = sum(float((o["cv_value"][u] - o["cv_prev"][u]).abs().sum().item()) for o, _ in pre["permuted_seq"])
        assert du_perm_unit > 0.1, f"unit {u} received near-zero permuted MV excitation: {du_perm_unit}"
        assert da_perm_unit > 0.1, f"unit {u} received near-zero permuted action excitation: {da_perm_unit}"
        assert dy_perm_unit > 0.01, f"unit {u} received near-zero permuted CV excitation: {dy_perm_unit}"
        for j in active_mvs:
            du_j = sum(float((o["mv_pos"][u, j] - o["mv_prev_pos"][u, j]).abs().item()) for o, _ in pre["permuted_seq"])
            da_j = sum(float(a[u, j].abs().item()) for _, a in pre["permuted_seq"])
            assert du_j > 1e-3, f"unit {u} active MV slot {j} lost excitation in permuted_seq: {du_j}"
            assert da_j > 1e-3, f"unit {u} active MV slot {j} lost action excitation in permuted_seq: {da_j}"

    # Sibling arm probe schedule (`allow_probe` / `equal_budget_uninformative`) excites every active MV slot on all 16 units
    probe = _build_orthogonal_probe_schedule(b, probe_steps=16, amp=0.25)
    for u in range(b.n):
        for j in range(b.nmv):
            if float(mv_mask0[u, j].item()) > 0.5:
                assert float(probe[:, u, j].abs().sum().item()) > 0.5, f"probe missed active MV slot ({u}, {j})"


def test_issue_869_wired_permuted_prehistory_remaps_write_point_slots() -> None:
    """On wired batches with disjoint active MV slot masks, permuted_seq remaps mv_write_point_pos cleanly too."""
    torch.set_num_threads(1)
    b = PR.build(2, seed=920_720_869, dims=(6, 4, 0, 0), family="standard_v2", faults=0.0, permute_slots=False)
    # Disjoint active MV masks: unit 0 uses MV [0], unit 1 uses MV [2, 3]
    b.c["mvm"][:] = 0.0
    b.c["mvm"][0, 0] = 1.0
    b.c["mvm"][1, 2] = 1.0
    b.c["mvm"][1, 3] = 1.0
    specs = [
        [ChannelWiringSpec(mv_idx=0, physical_device_id="u0:m0", write_tag="m0", write_unit="u", role="direct_actuator")],
        [
            ChannelWiringSpec(mv_idx=2, physical_device_id="u1:m2", write_tag="m2", write_unit="u", role="direct_actuator"),
            ChannelWiringSpec(mv_idx=3, physical_device_id="u1:m3", write_tag="m3", write_unit="u", role="direct_actuator"),
        ],
    ]
    wb = compile_wiring_recipe(b, specs)
    pre = _generate_blind_prehistory(wb, prehistory_steps=16, probe_amp=0.25, units="physical", calm=True)
    end_obs = pre["handover_obs"]
    assert float((pre["permuted_seq"][-1][0]["mv_write_point_pos"] - end_obs["mv_write_point_prev_pos"]).abs().max().item()) < 1e-5
    for u, active_mvs in ((0, [0]), (1, [2, 3])):
        for j in active_mvs:
            dwp_j = sum(
                float((o["mv_write_point_pos"][u, j] - o["mv_write_point_prev_pos"][u, j]).abs().item())
                for o, _ in pre["permuted_seq"]
            )
            assert dwp_j > 1e-3, f"wired unit {u} active slot {j} lost write-point excitation in permuted_seq"


# ==============================================================================
# 2. Issue #870 — hflash Import Purity & Duplicate-Index scatter_add_ Fix
# ==============================================================================
def test_hflash_import_purity_zero_aio_imports() -> None:
    """No module under `hflash/` may import from `aio` (prevents circular dependency & protects standalone wheel)."""
    offenders: list[tuple[str, str]] = []
    for py_path in sorted((REPO_ROOT / "hflash").rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "aio" or alias.name.startswith("aio."):
                        offenders.append((str(py_path.relative_to(REPO_ROOT)), alias.name))
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "aio" or node.module.startswith("aio."):
                    offenders.append((str(py_path.relative_to(REPO_ROOT)), node.module))
    assert not offenders, f"Forbidden aio imports inside hflash/: {offenders}"
    assert aio_lin_volterra is hf_lin_volterra


def test_issue_870_scatter_add_duplicate_inner_pv_idx_and_dev_fault_u5_reproducer() -> None:
    """Duplicate clamped `inner_pv_idx` (`[0, -1, -1, -1, -1]`) must NOT overwrite closed integrator flag to True."""
    torch.set_num_threads(1)
    bs, _ = thaw_pack(DEV_PACKS_DIR / "full_720/dev-fault-12x5.npz", device="cpu", include_contrib=False)
    b = bs[0].select_units([5])
    assert b.wiring_spec is not None
    i = int(b.wiring_spec.inner_pv_idx[0, 0].item())
    r = int((b.row_perm[0] == i).nonzero().item())
    scale = float(b.task(b.seg_at(0), 0)["scale"][0, i].item())
    assert b.wiring_spec.inner_pv_idx[0].tolist() == [0, -1, -1, -1, -1]

    # Exact #870 comment finite-difference ground truth at k=0..59
    def _run_fd(a0: float) -> float:
        st = reset(b, calm=False)
        a = torch.zeros_like(st.u)
        for k in range(60):
            a[0, 0] = a0 if k == 0 else 0.0
            st, out = step(b, st, a, k, guard_mode="adaptive", calm=False, unpermute=True)
            assert not bool((out.fail | out.trip).any().item())
        return float(st.yt[0, i].item())

    fd_05 = (_run_fd(0.05) - _run_fd(-0.05)) / (2.0 * 0.05 * scale)
    fd_25 = (_run_fd(0.25) - _run_fd(-0.25)) / (2.0 * 0.25 * scale)
    assert fd_05 == pytest.approx(1.92466, abs=1e-2)
    assert fd_25 == pytest.approx(1.92471, abs=1e-2)

    # 1. Closed-loop Volterra matches FD (+1.921) and clears closed integrator (`integ_pub[0, r] == False`)
    ol = step_responses(b, k=0, seg=0, horizon=60, per_unit_integrator=True)
    assert bool(ol.integ_pub[0, r].item()) is True
    cl, trusted, pi = hf_lin_volterra(b, reset(b, calm=False), 0, ol, apply_public_perm=True)
    assert pi[0].tolist() == [True, False, False, False, False]
    assert bool(trusted[0, 0].item()) is True
    assert bool(cl.integ[0, i].item()) is False
    assert bool(cl.integ_pub[0, r].item()) is False
    assert float(cl.S_pub[0, 60, r, 0].item()) == pytest.approx(1.92107, abs=5e-3)
    assert abs(float(cl.S_pub[0, 60, r, 0].item()) - fd_05) < 0.01

    # 2. StaticMPC commissioning model matches closed-loop write-point sign/magnitude & clears integ
    ctl = StaticMPC.from_batch(
        b, horizon=60, horizon_mode="per_unit", steady_retry_iters=42, qp_retry_iters=40, on_unconverged="approx"
    )
    assert bool(ctl._integ[0, r].item()) is False
    assert float(ctl._S_pub[0, 60, r, 0].item()) == pytest.approx(1.92107, abs=5e-3)
    assert float(ctl._S_pub[0, 60, r, 0].item()) > 0.0  # Fixed opposite-sign -1.93215 bug!


# ==============================================================================
# 3. Issue #870 — StaticMPC Write-Point Observer, Invariance & Performance
# ==============================================================================
def test_issue_870_static_mpc_wired_dev_fault_u5_recovery_and_unit_invariance() -> None:
    """Wired StaticMPC beats Hold cleanly on dev-fault-12x5 u5 (down from 115.78 -> ~7.76), preserves
    physical/normalized invariance, and maintains strict zero-leakage commissioning freeze."""
    torch.set_num_threads(1)
    bs, _ = thaw_pack(DEV_PACKS_DIR / "full_720/dev-fault-12x5.npz", device="cpu", include_contrib=False)
    b5 = bs[0].select_units([5])

    # Full 720-step recovery on dev-fault-12x5 u5
    r_hold = ref_builder._rollout_exact(b5, Hold(), steps=720, privileged=False)
    ctl_5 = StaticMPC.from_batch(
        b5, horizon=60, horizon_mode="per_unit", steady_retry_iters=42, qp_retry_iters=40, on_unconverged="approx"
    )
    r_mpc = ref_builder._rollout_exact(b5, ctl_5, steps=720, privileged=False)
    assert not r_mpc["failed"][0] and not r_mpc["tripped"][0]
    assert r_hold["scored_losses"][0] == pytest.approx(15.3005, abs=0.05)
    assert r_mpc["scored_losses"][0] < 10.0, f"Expected StaticMPC < 10.0 on dev-fault-12x5 u5 (was 115.78), got {r_mpc['scored_losses'][0]:.4f}"
    assert r_mpc["scored_losses"][0] < r_hold["scored_losses"][0] * 0.65

    # Physical vs normalized unit invariance on wired StaticMPC (over 120 ticks covering k_first=80!)
    ctl_p = StaticMPC.from_batch(b5, horizon=60, horizon_mode="per_unit")
    ctl_n = StaticMPC.from_batch(b5, horizon=60, horizon_mode="per_unit")
    res_p = ref_builder._rollout_exact(b5, ctl_p, steps=120, privileged=False, units="physical")
    res_n = ref_builder._rollout_exact(b5, ctl_n, steps=120, privileged=False, units="normalized")
    assert res_p["scored_losses"][0] == pytest.approx(res_n["scored_losses"][0], rel=1e-4, abs=1e-4)

    # Strict commissioning freeze / zero leakage: perturbing post-k=0 plant parameters leaves act(obs) bit-exact identical
    b5_pert = b5.select_units([0])
    b5_pert.P[:, 1:, :] = b5_pert.P[:, 1:, :] * 1.5
    ctl_a = StaticMPC.from_batch(b5, horizon=60, horizon_mode="per_unit")
    ctl_b = StaticMPC.from_batch(b5_pert, horizon=60, horizon_mode="per_unit")
    spec = b5.public_spec(units="physical")
    ctl_a.reset(spec)
    ctl_b.reset(spec)
    st = reset(b5, calm=False)
    for k in range(20):
        obs = observe(b5, st, k, units="physical")
        a_a = ctl_a.act(obs)
        a_b = ctl_b.act(obs)
        assert torch.equal(a_a, a_b), f"StaticMPC leaked post-commissioning segment params at k={k}"
        st, _ = step(b5, st, a_a, k, guard_mode="adaptive", calm=False, unpermute=True)


# ==============================================================================
# 4. Issue #870 — Wired Oracle Recovery on dev-fault u5 & dev-wired-normal u=[2,3,6,10]
# ==============================================================================
def test_issue_870_wired_oracle_and_wired_exact_dmc_recover_degraded_units() -> None:
    """Wired Volterra Oracle beats Hold cleanly on dev-fault-12x5 u5 (J <= 6.80) and all 4 degraded
    dev-wired-normal-12x5 units (u=2, 3, 6, 10), and WiredExactDMC clears closed inner-PI integ."""
    torch.set_num_threads(1)

    # A. dev-fault-12x5 u5: WiredExactDMC clears closed-loop integ, and _WiredVolterraOracleM2 gets J <= 6.80!
    bs_f, _ = thaw_pack(DEV_PACKS_DIR / "full_720/dev-fault-12x5.npz", device="cpu", include_contrib=False)
    bf5 = bs_f[0].select_units([5])
    st0 = reset(bf5, calm=False)
    obs0 = observe(bf5, st0, 0, units="physical")
    wed = ref_builder.WiredExactDMC(horizon=60, move_suppression=6.0)
    wed.reset(bf5)
    _ = wed.act(bf5, st0, 0, obs0)
    assert wed._solver is not None
    assert not bool(wed._solver.integ[0, 0].item()), "WiredExactDMC MUST clear integ on CV closed by active inner PI"

    r_hold_f5 = ref_builder._rollout_exact(bf5, Hold(), steps=720, privileged=False)["scored_losses"][0]
    ctl_wcl_f5, _ = ref_builder._build_candidate_ctl("wired_volterra_m20", bf5)
    r_ora_f5 = ref_builder._rollout_exact(bf5, ctl_wcl_f5, steps=720, privileged=True)
    assert not r_ora_f5["failed"][0] and not r_ora_f5["tripped"][0]
    assert r_ora_f5["scored_losses"][0] <= 6.80, (
        f"dev-fault-12x5 u5 oracle ({r_ora_f5['scored_losses'][0]:.4f}) expected <= 6.80 (hold={r_hold_f5:.4f})"
    )

    # B. dev-wired-normal-12x5 u=[2, 3, 6, 10]: every formerly Hold-degraded unit strictly beats Hold!
    bs_wn, _ = thaw_pack(DEV_PACKS_DIR / "full_720/dev-wired-normal-12x5.npz", device="cpu", include_contrib=False)
    b_wn = bs_wn[0]
    checks: list[tuple[int, str, float]] = [
        (2, "wired_volterra_heavy", 22.0),   # hold=29.4778 -> ~18.44
        (3, "wired_volterra_m20", 50.0),     # hold=73.5278 -> ~44.58
        (6, "wired_volterra_heavy", 0.85),   # hold=0.9620  -> ~0.75
    ]
    for u, cand_name, upper_bound in checks:
        bu = b_wn.select_units([u])
        r_h = ref_builder._rollout_exact(bu, Hold(), steps=720, privileged=False)["scored_losses"][0]
        ctl_u, _ = ref_builder._build_candidate_ctl(cand_name, bu)
        r_o = ref_builder._rollout_exact(bu, ctl_u, steps=720, privileged=True)
        assert not r_o["failed"][0] and not r_o["tripped"][0]
        assert r_o["scored_losses"][0] < r_h, f"dev-wired-normal u={u}: oracle {r_o['scored_losses'][0]:.4f} >= hold {r_h:.4f}"
        assert r_o["scored_losses"][0] < upper_bound, f"dev-wired-normal u={u}: oracle {r_o['scored_losses'][0]:.4f} >= {upper_bound}"

    # u=10 (2/3 MVs IN_FLIGHT_UNCONFIRMED, sole writable MV has dead=87 & ti=576): strictly beats Hold under ultra damping
    bu10 = b_wn.select_units([10])
    r_h10 = ref_builder._rollout_exact(bu10, Hold(), steps=720, privileged=False)["scored_losses"][0]
    ctl_10, _ = ref_builder._build_candidate_ctl("wired_volterra_ultra", bu10)
    r_o10 = ref_builder._rollout_exact(bu10, ctl_10, steps=720, privileged=True)
    assert not r_o10["failed"][0] and not r_o10["tripped"][0]
    assert r_o10["scored_losses"][0] < r_h10, f"dev-wired-normal u=10: oracle {r_o10['scored_losses'][0]:.4f} >= hold {r_h10:.4f}"
