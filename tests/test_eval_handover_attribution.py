"""Fast CPU verification suite for `#591` Handover Attribution & Partial-Prior Sweep CLI.

Verifies:
  1. Bit-identical post-probe `SimState` tensors and identical exogenous disturbance sequences
     between Arm B (`wipe_memory`) and Arm C (`keep_memory`) under both `prbs` and `incumbent`
     prehistory windows (and exact `Delta_mem == 0.0` for any memoryless controller).
  2. Exact causal decomposition arithmetic (`Score(keep_memory) - Score(cold) == Delta_state + Delta_mem`)
     across `Hold`, memory-capable public ID controllers (`Delta_mem > 0`), and `AIOM6PublicController`.
  3. Protocol 2 (`handover-sweep`) across all 5 prior modes (`full`, `sign_only`, `pair_only`,
     `partial_mixed`, `none`) + continuous scales with strict RFC-8259 JSON (`allow_nan=False`),
     zero prior-disclosure leakage, and zero forbidden simulator object leaks (`ProcessBatch` /
     `SimState`) into `AIOM6PublicController`.
  4. End-to-end CLI execution on saved `M.6` and `M.7` checkpoints, `--hold`, `--mode both`,
     multi-scale Protocol 1 (`plant_scale > 1`), `PRIVILEGED=True` rejection, and Pure-DEV seed guard.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pytest
import torch

from aio.m6.controller import AIOM6PublicController
from aio.m6.handover_curriculum import GENERALIZED_PRIOR_MODES
from aio.m6.model import M6Config, M6Policy, save_deploy_checkpoint
from aio.m7.model import M7Config, M7Policy, save_m7_checkpoint
from hflash.bench.audit import _contains_forbidden_ref
from hflash.control.baselines import Hold
from hflash.core.types import SimState
from hflash.protocol.obs import Obs, PublicSpec
from scripts.eval_handover_attribution import (
    ATTRIBUTION_ARMS,
    HANDOVER_BUNDLE_SCHEMA,
    HANDOVER_SWEEP_SCHEMA,
    MEMORY_ATTRIBUTION_SCHEMA,
    SWEEP_PRIOR_MODES,
    compare_sim_states_exact,
    dumps_strict_json,
    evaluate_handover_sweep,
    evaluate_memory_attribution,
    format_report_markdown,
    hash_sim_state,
    main as cli_main,
)


def _tiny_m6_policy(seed: int = 5910) -> M6Policy:
    torch.manual_seed(seed)
    cfg = M6Config(
        size="custom",
        d_ch=32,
        d_edge=16,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        max_lag=8,
        temp_window=8,
        use_temporal=True,
        selective_graph=True,
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        phys_log_n=True,
    )
    return M6Policy(cfg).eval()


def _tiny_m7_policy(seed: int = 5911) -> M7Policy:
    torch.manual_seed(seed)
    cfg = M7Config(
        size="tiny",
        temp_window=16,
        max_lag=8,
        base_cfg={
            "d": 32,
            "n_layers": 1,
            "n_heads": 2,
            "d_pair": 16,
            "n_plan_iters": 1,
            "window": 32,
            "lags": [1, 2, 4, 8],
            "max_lag": 8,
            "slew_coord_version": "nominal_v2",
        },
    )
    return M7Policy(cfg).eval()


def _strict_json_loads(raw: str) -> Any:
    def _forbid_nonfinite(token: str) -> Any:
        raise ValueError(f"Non-RFC-8259 JSON constant encountered: {token!r}")

    return json.loads(raw, parse_constant=_forbid_nonfinite)


class _MemorylessProportionalSpy:
    """Stateless public controller that records every `obs` seen and ignores `observe_external_step`."""

    PRIVILEGED: bool = False

    def __init__(self) -> None:
        self.reset_calls: int = 0
        self.ext_calls: int = 0
        self.traces: list[list[dict[str, torch.Tensor]]] = []
        self._cur_trace: list[dict[str, torch.Tensor]] = []

    def reset(self, spec: Optional[PublicSpec] = None) -> None:
        assert _contains_forbidden_ref(spec) is None
        self.reset_calls += 1
        self._cur_trace = []
        self.traces.append(self._cur_trace)

    def observe_external_step(self, obs: Obs, issued_action: torch.Tensor) -> None:
        assert _contains_forbidden_ref(obs) is None
        assert _contains_forbidden_ref(issued_action) is None
        self.ext_calls += 1

    def act(self, obs: Obs) -> torch.Tensor:
        assert _contains_forbidden_ref(obs) is None
        self._cur_trace.append({
            "cv_value": obs["cv_value"].detach().cpu().clone(),
            "cv_target": obs["cv_target"].detach().cpu().clone(),
            "mv_pos": obs["mv_pos"].detach().cpu().clone(),
            "mv_prev_pos": obs["mv_prev_pos"].detach().cpu().clone(),
        })
        err = (obs["cv_target"] - obs["cv_value"]) / obs["cv_tol"].clamp_min(1e-6)
        b, m = obs["mv_pos"].shape
        c = err.shape[-1]
        # Deterministic memoryless action strictly depending on current obs only
        u = 0.05 * torch.tanh(err[:, : min(c, m)])
        if m > c:
            u = torch.cat((u, torch.zeros((b, m - c), device=u.device, dtype=u.dtype)), dim=-1)
        return u * obs["mv_mask"]


class _PublicInContextSignIDController:
    """Pure-public 1x1 SISO controller using ONLY `observe_external_step` history to identify gain sign.

    When memory is cold or wiped (`_corr == 0`), outputs `0.0`; when `observe_external_step` has
    observed pre-handover `(dy, du)` transitions, uses the inferred sign for closed-loop P control.
    """

    PRIVILEGED: bool = False

    def __init__(self, gain: float = 0.12) -> None:
        self.gain = float(gain)
        self._corr: float = 0.0
        self._prev_y: Optional[float] = None
        self._prev_u: Optional[float] = None
        self._du_hist: list[float] = []

    def reset(self, spec: Optional[PublicSpec] = None) -> None:
        assert _contains_forbidden_ref(spec) is None
        self._corr = 0.0
        self._prev_y = None
        self._prev_u = None
        self._du_hist = []

    def observe_external_step(self, obs: Obs, issued_action: torch.Tensor) -> None:
        assert _contains_forbidden_ref(obs) is None
        assert _contains_forbidden_ref(issued_action) is None
        y = float(obs["cv_value"][0, 0].item())
        u = float(obs["mv_pos"][0, 0].item())
        if self._prev_y is not None and self._prev_u is not None:
            dy = y - self._prev_y
            du = u - self._prev_u
            self._du_hist.append(du)
            # Multi-lag causal correlation (handles transport dead-time cleanly)
            for lag_du in self._du_hist[-12:]:
                self._corr += dy * lag_du
        self._prev_y = y
        self._prev_u = u

    def act(self, obs: Obs) -> torch.Tensor:
        assert _contains_forbidden_ref(obs) is None
        dev, dt = obs["mv_pos"].device, obs["mv_pos"].dtype
        if abs(self._corr) < 1e-12:
            return torch.zeros_like(obs["mv_pos"])
        sign_k = 1.0 if self._corr > 0.0 else -1.0
        tol = obs["cv_tol"].clamp_min(1e-6)
        err = (obs["cv_target"][0, 0] - obs["cv_value"][0, 0]) / tol[0, 0]
        a_val = float(torch.clamp(self.gain * sign_k * err, -0.8, 0.8).item())
        return torch.full_like(obs["mv_pos"], a_val, device=dev, dtype=dt) * obs["mv_mask"]


class _LeakAuditProxy:
    """Wraps an `AIOM6PublicController` to verify zero forbidden refs and zero prior leakage on every call."""

    PRIVILEGED: bool = False

    FORBIDDEN_OBS_KEYS: frozenset[str] = frozenset({
        "P", "T", "K", "batch", "state", "sim_state", "oracle", "wiring_spec", "params",
    })

    def __init__(self, inner: AIOM6PublicController) -> None:
        self.inner = inner
        self.act_calls: int = 0
        self.ext_calls: int = 0
        self.observed_obs_snapshots: list[dict[str, Any]] = []
        self.observed_specs: list[Optional[PublicSpec]] = []

    def _audit_obs(self, obs: Obs) -> None:
        assert _contains_forbidden_ref(obs) is None, "Forbidden simulator object leaked in obs"
        bad_keys = set(obs.keys()) & self.FORBIDDEN_OBS_KEYS
        assert not bad_keys, f"Forbidden internal keys leaked in obs: {bad_keys}"

    def reset(self, spec: Optional[PublicSpec] = None) -> None:
        assert _contains_forbidden_ref(spec) is None, "Forbidden simulator object leaked in spec"
        self.observed_specs.append(spec)
        self.inner.reset(spec)

    def observe_external_step(self, obs: Obs, issued_action: torch.Tensor) -> None:
        self._audit_obs(obs)
        assert _contains_forbidden_ref(issued_action) is None
        self.ext_calls += 1
        self.inner.observe_external_step(obs, issued_action)

    def act(self, obs: Obs) -> torch.Tensor:
        self._audit_obs(obs)
        self.act_calls += 1
        self.observed_obs_snapshots.append({
            "pairing": obs["pairing"].detach().cpu().clone(),
            "gain_sign": obs["gain_sign"].detach().cpu().clone(),
            "has_pair_sign": ("pair_sign" in obs and obs["pair_sign"] is not None),
            "pair_sign": (
                obs["pair_sign"].detach().cpu().clone()
                if ("pair_sign" in obs and obs["pair_sign"] is not None)
                else None
            ),
        })
        return self.inner.act(obs)


# ==============================================================================
# Test 1: Bit-Identical Post-Probe SimState & Identical Exogenous Disturbances
# ==============================================================================
@pytest.mark.parametrize("prehistory_kind", ("prbs", "incumbent"))
def test_memory_attribution_bit_identical_simstate_and_exogenous_disturbances(
    prehistory_kind: str,
) -> None:
    spy = _MemorylessProportionalSpy()
    captured_states: dict[tuple[int, str], tuple[SimState, int, int]] = {}

    def _observer(unit_idx: int, arm_name: str, st: SimState, k0: int, k1: int) -> None:
        captured_states[(unit_idx, arm_name)] = (st, k0, k1)

    rep = evaluate_memory_attribution(
        spy,
        k_probe=12,
        probe_amp=0.15,
        prehistory_kind=prehistory_kind,  # type: ignore[arg-type]
        prior_mode="none",
        steps=48,
        n_units=2,
        seeds=[991_014, 991_015],
        device="cpu",
        _arm_state_observer=_observer,
    )

    assert rep["schema"] == MEMORY_ATTRIBUTION_SCHEMA
    assert rep["pure_dev_only"] is True
    assert rep["frozen_eval_touched"] is False
    assert rep["same_state_verification"]["all_units_bit_identical"] is True
    assert rep["same_state_verification"]["max_abs_state_diff"] == 0.0
    assert rep["same_state_verification"]["identical_exogenous_ticks"] == [12, 47]
    assert spy.ext_calls == 2 * 12  # Only Arm C (`keep_memory`) calls observe_external_step

    for ui in range(2):
        st_w, k0_w, k1_w = captured_states[(ui, "wipe_memory")]
        st_k, k0_k, k1_k = captured_states[(ui, "keep_memory")]
        assert (k0_w, k1_w) == (12, 48)
        assert (k0_k, k1_k) == (12, 48)
        assert st_w is not st_k
        assert st_w.u.data_ptr() != st_k.u.data_ptr()
        bit_eq, max_diff = compare_sim_states_exact(st_w, st_k)
        assert bit_eq is True
        assert max_diff == 0.0
        assert hash_sim_state(st_w) == hash_sim_state(st_k)
        assert rep["units"][ui]["post_probe_state_bit_identical"] is True
        assert rep["units"][ui]["post_probe_max_abs_diff"] == 0.0

        # Verify bit-identical observations across EVERY remaining tick (identical exogenous disturbances!)
        # For each unit: trace index 3*ui = cold, 3*ui+1 = wipe_memory, 3*ui+2 = keep_memory
        tr_wipe = spy.traces[3 * ui + 1]
        tr_keep = spy.traces[3 * ui + 2]
        assert len(tr_wipe) == len(tr_keep) == 36
        for tick_i, (ow, ok) in enumerate(zip(tr_wipe, tr_keep)):
            for key in ("cv_value", "cv_target", "mv_pos", "mv_prev_pos"):
                assert torch.equal(ow[key], ok[key]), (
                    f"Exogenous divergence at unit={ui}, tick={tick_i}, key={key}"
                )

        # Memoryless controller MUST have exact Delta_mem == 0.0!
        assert rep["units"][ui]["delta_mem"] == pytest.approx(0.0, abs=1e-12)

    assert rep["decomposition"]["delta_mem"] == pytest.approx(0.0, abs=1e-12)
    assert rep["decomposition"]["arithmetic_residual"] < 1e-12


# ==============================================================================
# Test 2: Exact Causal Decomposition Arithmetic & Positive Delta_mem Attribution
# ==============================================================================
def test_memory_attribution_arithmetic_exactness_and_positive_delta_mem() -> None:
    # A. Hold baseline: exact 0.00/100 across all 3 arms, Delta_state=0, Delta_mem=0
    rep_hold = evaluate_memory_attribution(
        Hold(),
        k_probe=8,
        steps=48,
        n_units=2,
        seeds=[991_014, 991_015],
        device="cpu",
    )
    for arm in ATTRIBUTION_ARMS:
        assert rep_hold["arms"][arm]["bench_score"] == pytest.approx(0.0, abs=1e-9)
        assert rep_hold["arms"][arm]["tv_mv"] == pytest.approx(0.0, abs=1e-12)
        assert rep_hold["arms"][arm]["first_tick_sign_acc"] == pytest.approx(0.0, abs=1e-12)
    assert rep_hold["decomposition"]["delta_state"] == pytest.approx(0.0, abs=1e-9)
    assert rep_hold["decomposition"]["delta_mem"] == pytest.approx(0.0, abs=1e-9)
    assert rep_hold["decomposition"]["delta_total"] == pytest.approx(0.0, abs=1e-9)

    # B. Pure-public in-context sign-ID controller: strictly positive Delta_mem on blind 991014!
    id_ctl = _PublicInContextSignIDController(gain=0.10)
    rep_id = evaluate_memory_attribution(
        id_ctl,
        k_probe=16,
        probe_amp=0.15,
        prehistory_kind="prbs",
        prior_mode="none",
        steps=96,
        n_units=1,
        seeds=[991_014],
        device="cpu",
    )
    dec = rep_id["decomposition"]
    assert (dec["score_keep_memory"] - dec["score_cold"]) == pytest.approx(
        dec["delta_state"] + dec["delta_mem"], abs=1e-12
    )
    assert dec["arithmetic_residual"] < 1e-12
    assert dec["delta_mem"] > 10.0, f"Expected strong positive Delta_mem from sign ID, got {dec['delta_mem']}"
    assert rep_id["arms"]["keep_memory"]["first_tick_sign_acc"] == pytest.approx(1.0, abs=1e-9)
    assert rep_id["arms"]["wipe_memory"]["first_tick_sign_acc"] == pytest.approx(0.0, abs=1e-9)

    # C. Real AIOM6PublicController: exact arithmetic identity + valid strict JSON & Markdown
    m6_ctl = AIOM6PublicController(_tiny_m6_policy(), device="cpu")
    rep_m6 = evaluate_memory_attribution(
        m6_ctl,
        k_probe=8,
        steps=48,
        n_units=2,
        seeds=[991_014, 991_015],
        device="cpu",
    )
    d6 = rep_m6["decomposition"]
    assert (d6["score_keep_memory"] - d6["score_cold"]) == pytest.approx(
        d6["delta_state"] + d6["delta_mem"], abs=1e-12
    )
    for u in rep_m6["units"]:
        sc_c = u["arms"]["cold"]["bench_score"]
        sc_w = u["arms"]["wipe_memory"]["bench_score"]
        sc_k = u["arms"]["keep_memory"]["bench_score"]
        assert (sc_k - sc_c) == pytest.approx(u["delta_state"] + u["delta_mem"], abs=1e-12)
        assert u["delta_state"] == pytest.approx(sc_w - sc_c, abs=1e-12)
        assert u["delta_mem"] == pytest.approx(sc_k - sc_w, abs=1e-12)
    assert _contains_forbidden_ref(m6_ctl) is None

    parsed = _strict_json_loads(dumps_strict_json(rep_m6))
    assert parsed["schema"] == MEMORY_ATTRIBUTION_SCHEMA
    md = format_report_markdown(rep_m6)
    assert "Delta_state" in md and "Delta_mem" in md and "tv_mv" in md and "quiet_" in md


# ==============================================================================
# Test 3: Protocol 2 Handover Sweep — All 5 Prior Modes, Strict JSON, Zero Leaks
# ==============================================================================
def test_handover_sweep_all_5_prior_modes_strict_json_and_zero_leakage() -> None:
    m6_ctl = AIOM6PublicController(_tiny_m6_policy(seed=5920), device="cpu")
    proxy = _LeakAuditProxy(m6_ctl)

    steps = 24
    scales = (1, 4, 12)
    rep = evaluate_handover_sweep(
        proxy,
        scales=scales,
        prior_modes=SWEEP_PRIOR_MODES,
        steps=steps,
        units_per_scale=1,
        prehistory_steps=4,
        device="cpu",
    )

    assert rep["schema"] == HANDOVER_SWEEP_SCHEMA
    assert rep["pure_dev_only"] is True
    assert rep["frozen_eval_touched"] is False
    assert rep["config"]["scales"] == list(scales)
    assert rep["config"]["prior_modes"] == list(SWEEP_PRIOR_MODES)
    assert rep["config"]["curriculum_modes"] == list(GENERALIZED_PRIOR_MODES)
    assert set(rep["summary"]["by_prior_mode"].keys()) == set(SWEEP_PRIOR_MODES)
    assert set(rep["grid"].keys()) == {"1", "4", "12"}

    # Zero forbidden simulator object references inside controller after full sweep
    assert _contains_forbidden_ref(m6_ctl) is None
    assert _contains_forbidden_ref(proxy) is None
    assert proxy.act_calls == len(scales) * len(SWEEP_PRIOR_MODES) * steps
    assert proxy.ext_calls == len(scales) * len(SWEEP_PRIOR_MODES) * 4

    # Verify per-mode prior disclosure invariants directly on the snapshots seen by AIOM6PublicController
    idx = 0
    for _sc in scales:
        for mode_lbl in SWEEP_PRIOR_MODES:
            mode_snaps = proxy.observed_obs_snapshots[idx : idx + steps]
            idx += steps
            for sn in mode_snaps:
                p_abs = float(sn["pairing"].abs().max().item())
                gs_abs = float(sn["gain_sign"].abs().max().item())
                if mode_lbl == "none":
                    assert p_abs == 0.0
                    assert gs_abs == 0.0
                    assert not sn["has_pair_sign"]
                elif mode_lbl == "sign_only":
                    assert p_abs == 0.0
                    assert not sn["has_pair_sign"]
                elif mode_lbl == "pair_only":
                    assert gs_abs == 0.0
                    assert not sn["has_pair_sign"]
                elif mode_lbl == "partial_mixed":
                    if sn["has_pair_sign"] and sn["pair_sign"] is not None:
                        allowed = (sn["pairing"].abs() > 0.5) & (sn["gain_sign"].abs()[:, None, :] > 0.5)
                        assert bool(((sn["pair_sign"].abs() > 0.5) & (~allowed)).any().item()) is False

    # Verify exact disclosure summary semantics
    bm = rep["summary"]["by_prior_mode"]
    assert bm["full"]["sign_disclosure_frac"] == pytest.approx(1.0, abs=1e-9)
    assert bm["full"]["pair_disclosure_frac"] == pytest.approx(1.0, abs=1e-9)
    assert bm["sign_only"]["pair_disclosure_frac"] == pytest.approx(0.0, abs=1e-9)
    assert bm["pair_only"]["sign_disclosure_frac"] == pytest.approx(0.0, abs=1e-9)
    assert bm["none"]["sign_disclosure_frac"] == pytest.approx(0.0, abs=1e-9)
    assert bm["none"]["pair_disclosure_frac"] == pytest.approx(0.0, abs=1e-9)
    assert bm["partial_mixed"]["curriculum_mode"] == "partial_both"

    # Strict RFC-8259 JSON round-trip (rejects NaN/Infinity!)
    raw_json = dumps_strict_json(rep, indent=2)
    parsed = _strict_json_loads(raw_json)
    assert parsed["schema"] == HANDOVER_SWEEP_SCHEMA
    md = format_report_markdown(rep)
    for m in SWEEP_PRIOR_MODES:
        assert f"`{m}`" in md
    assert "N=12" in md and "Safety %" in md and "tv_mv" in md


# ==============================================================================
# Test 4: CLI End-to-End on Saved M.6 & M.7 Checkpoints + Security Guards
# ==============================================================================
def test_cli_end_to_end_m6_and_m7_checkpoints_and_guards(tmp_path: Path) -> None:
    m6_path = tmp_path / "tiny_m6_actor.pt"
    m7_path = tmp_path / "tiny_m7_actor.pt"
    save_deploy_checkpoint(_tiny_m6_policy(seed=5930), m6_path, checkpoint_step=10)
    save_m7_checkpoint(_tiny_m7_policy(seed=5931), m7_path, checkpoint_step=5)

    # 1. Protocol 1 on saved M.6 checkpoint (writes strict JSON + Markdown)
    out_m6_json = tmp_path / "m6_attr.json"
    out_m6_md = tmp_path / "m6_attr.md"
    rc1 = cli_main([
        "--mode", "memory-attribution",
        "--ckpt", str(m6_path),
        "--k-probe", "6",
        "--steps", "36",
        "--n-units", "1",
        "--seeds", "991014",
        "--device", "cpu",
        "--json-out", str(out_m6_json),
        "--md-out", str(out_m6_md),
        "--quiet",
    ])
    assert rc1 == 0
    j1 = _strict_json_loads(out_m6_json.read_text(encoding="utf-8"))
    assert j1["schema"] == MEMORY_ATTRIBUTION_SCHEMA
    assert j1["controller"]["type"] == "m6"
    assert j1["same_state_verification"]["all_units_bit_identical"] is True
    assert out_m6_md.read_text(encoding="utf-8").startswith("## #591 Same-`SimState`")

    # 2. Protocol 2 on saved M.7 checkpoint (accepts `partial_both` alias as well!)
    out_m7_json = tmp_path / "m7_sweep.json"
    rc2 = cli_main([
        "--mode", "handover-sweep",
        "--ckpt", str(m7_path),
        "--scales", "1,4",
        "--prior-modes", "full,sign_only,pair_only,partial_both,none",
        "--sweep-steps", "20",
        "--units-per-scale", "1",
        "--device", "cpu",
        "--format", "json",
        "--json-out", str(out_m7_json),
        "--quiet",
    ])
    assert rc2 == 0
    j2 = _strict_json_loads(out_m7_json.read_text(encoding="utf-8"))
    assert j2["schema"] == HANDOVER_SWEEP_SCHEMA
    assert j2["controller"]["type"] == "m7"
    assert set(j2["summary"]["by_prior_mode"].keys()) == set(GENERALIZED_PRIOR_MODES)

    # 3. Combined `--mode both` on Hold baseline
    out_both_json = tmp_path / "hold_both.json"
    rc3 = cli_main([
        "--mode", "both",
        "--hold",
        "--k-probe", "1",  # Edge case: k_probe == 1 (non-power-of-2 single tick)
        "--steps", "20",
        "--n-units", "1",
        "--seeds", "991014",
        "--scales", "1,4",
        "--sweep-steps", "16",
        "--units-per-scale", "1",
        "--device", "cpu",
        "--json-out", str(out_both_json),
        "--quiet",
    ])
    assert rc3 == 0
    j3 = _strict_json_loads(out_both_json.read_text(encoding="utf-8"))
    assert j3["schema"] == HANDOVER_BUNDLE_SCHEMA
    assert j3["memory_attribution"]["decomposition"]["delta_mem"] == pytest.approx(0.0, abs=1e-9)
    assert j3["handover_sweep"]["summary"]["overall_bench_score"] == pytest.approx(0.0, abs=1e-9)

    # 4. Multi-scale Protocol 1 (`plant_scale=4`, U1 `sign_only` attribution)
    rep_u1 = evaluate_memory_attribution(
        Hold(),
        k_probe=6,
        steps=24,
        n_units=1,
        seeds=[993_010],
        plant_scale=4,
        prior_mode="sign_only",
        device="cpu",
    )
    assert rep_u1["units"][0]["ncv"] == 4
    assert rep_u1["same_state_verification"]["all_units_bit_identical"] is True

    # 5. Security guards: reject PRIVILEGED=True controller and frozen Bench v2 / H5 seeds!
    class _PrivilegedDummy:
        PRIVILEGED = True

        def reset(self, spec: Any = None) -> None:
            pass

        def act(self, obs: Any) -> torch.Tensor:
            return torch.zeros_like(obs["mv_pos"])

    with pytest.raises(PermissionError, match="PRIVILEGED"):
        evaluate_memory_attribution(_PrivilegedDummy(), k_probe=4, steps=16, n_units=1, seeds=[991_014])

    with pytest.raises(PermissionError, match="PRIVILEGED"):
        evaluate_handover_sweep(_PrivilegedDummy(), scales=(1,), steps=16, units_per_scale=1)

    with pytest.raises(ValueError, match="ZERO-LEAKAGE"):
        evaluate_memory_attribution(Hold(), k_probe=4, steps=16, n_units=1, seeds=[880_101])


# ==============================================================================
# Test 5: Continuous-Scale N=48 Smoke & Input Validation Guards
# ==============================================================================
def test_handover_sweep_n48_smoke_and_input_validation() -> None:
    m6_ctl = AIOM6PublicController(_tiny_m6_policy(seed=5940), device="cpu")
    rep = evaluate_handover_sweep(
        m6_ctl,
        scales=(48,),
        prior_modes=("full", "sign_only", "none"),
        steps=10,
        units_per_scale=1,
        device="cpu",
    )
    assert rep["grid"]["48"]["scale"] == 48
    assert rep["grid"]["48"]["total_cv"] == 48
    assert _contains_forbidden_ref(m6_ctl) is None
    _strict_json_loads(dumps_strict_json(rep))

    with pytest.raises(ValueError, match="k_probe"):
        evaluate_memory_attribution(Hold(), k_probe=0, steps=16, n_units=1, seeds=[991_014])
    with pytest.raises(ValueError, match="strictly greater"):
        evaluate_memory_attribution(Hold(), k_probe=16, steps=16, n_units=1, seeds=[991_014])
    with pytest.raises(ValueError, match="Unsupported prior mode"):
        evaluate_handover_sweep(Hold(), scales=(1,), prior_modes=("invalid_mode",), steps=12, units_per_scale=1)

