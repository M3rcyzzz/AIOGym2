"""Unit and end-to-end tests for the Pure-DEV 720-Step Time-Sliced & Equal-Budget Blind Diagnostic Suite."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest
import torch

from aio.m4.arena import M4_DEV_SEED_BASE, M4_EVAL_SEED_BASE, M4_TRAIN_SEED_MAX, M4_TRAIN_SEED_MIN
from aio.m4.core import DirectPolicy, M4Config
from aio.m4.dev_diag_720 import (
    DEFAULT_SUITE_ORDER,
    DEV_DIAG_SUITES,
    DEV_MECH_TRAIN6_PLANTS,
    HFLASH_EVAL_MECH_PLANTS,
    SCHEMA_VERSION,
    _build_orthogonal_probe_schedule,
    build_dev_diag_batch,
    dumps_strict_json,
    format_summary_table,
    resolve_time_windows,
    run_blind_counterfactual_suite,
    run_dev_720_diagnostic,
    run_sliced_rollout,
    verify_dev_diag_disjointness,
)
from aio.m4.eval_envs import DEV_CASES, EVAL_CASES, classify_seed_band
from aio.m4.hflash_arena import FROZEN_EVAL_PLANTS
from aio.m4.hflash_controller import AIOM4PublicController
from aio.m4.obs_contract import build_obs_contract
from aio.nodiff_env import DEV_VAL_SEED_RANGE, EVAL_SEED_RANGES
from hflash.bench.runner import PublicRunner
from hflash.bench.suites import MECH_HELDOUT_FAMILIES, MECH_INDUSTRIAL_FAMILIES, SUITES as HFLASH_BENCH_SUITES
from hflash.control.baselines import Hold
from hflash.core.types import FaultSpec
from hflash.plants import prior as PR
from hflash.plants.mech_builder import build_mech
from hflash.plants.registry import get_plant, list_plants
from hflash.protocol.obs import Obs, PublicSpec
from hflash.wiring import ChannelWiringSpec, compile_wiring_recipe, inspect_batch_port_capabilities


# ------------------------------------------------------------------------------
# Helper controllers (100% pure public interface, for deterministic unit testing)
# ------------------------------------------------------------------------------
class _OscillatingPublicController:
    """Deterministic alternating +/- amplitude controller using ONLY public `obs`."""

    PRIVILEGED: bool = False

    def __init__(self, amp: float = 0.6) -> None:
        self.amp = float(amp)
        self._k = 0

    def reset(self, spec: PublicSpec) -> None:
        _ = spec
        self._k = 0

    def act(self, obs: Obs) -> torch.Tensor:
        mv_mask = obs["mv_mask"]
        sgn = 1.0 if (self._k % 2 == 0) else -1.0
        self._k += 1
        return torch.full_like(mv_mask, sgn * self.amp) * mv_mask


class _HistorySensitivePublicController:
    """Simple stateless-reset public controller whose post-handover action reflects observed prehistory sign."""

    PRIVILEGED: bool = False

    def __init__(self) -> None:
        self._corr: torch.Tensor | None = None
        self._prev_y: torch.Tensor | None = None
        self._prev_a: torch.Tensor | None = None

    def reset(self, spec: PublicSpec) -> None:
        _ = spec
        self._corr = None
        self._prev_y = None
        self._prev_a = None

    def observe_external_step(self, obs: Obs, issued_action: torch.Tensor) -> None:
        y = obs["cv_value"].to(torch.float64)
        a = issued_action.to(device=y.device, dtype=torch.float64)
        if self._corr is None:
            self._corr = torch.zeros((y.shape[0], y.shape[1], a.shape[1]), dtype=torch.float64, device=y.device)
        if self._prev_y is not None and self._prev_a is not None:
            dy = y - self._prev_y
            self._corr = self._corr + dy[:, :, None] * self._prev_a[:, None, :]
        self._prev_y = y.clone()
        self._prev_a = a.clone()

    def act(self, obs: Obs) -> torch.Tensor:
        mv_mask = obs["mv_mask"]
        if self._corr is None:
            return torch.zeros_like(mv_mask)
        err = (obs["cv_target"] - obs["cv_value"]).to(torch.float64) * obs["cv_mask"].to(torch.float64)
        # Drive proportional to estimated sign from prehistory correlation
        sign_mat = torch.sign(self._corr)
        raw = torch.einsum("bc,bcm->bm", err, sign_mat).clamp(-0.3, 0.3)
        return (raw.to(mv_mask.dtype) * mv_mask)


class _DelayedNaNPublicController:
    """Public controller that outputs zero until `fail_tick`, then emits NaN on unit 0 to test stop latching."""

    PRIVILEGED: bool = False

    def __init__(self, fail_tick: int = 110) -> None:
        self.fail_tick = int(fail_tick)
        self._k = 0

    def reset(self, spec: PublicSpec) -> None:
        _ = spec
        self._k = 0

    def act(self, obs: Obs) -> torch.Tensor:
        out = torch.zeros_like(obs["mv_pos"])
        if self._k == self.fail_tick:
            out[0, :] = float("nan")
        self._k += 1
        return out


class _FakePrivilegedController:
    PRIVILEGED: bool = True

    def reset(self, spec: Any) -> None:
        _ = spec

    def act(self, obs: Any) -> torch.Tensor:
        return torch.zeros_like(obs["mv_pos"])


def _strict_json_loads(raw: str) -> Any:
    def _forbid_const(token: str) -> Any:
        raise ValueError(f"Non-RFC-8259 JSON constant encountered: {token!r}")

    return json.loads(raw, parse_constant=_forbid_const)


# ==============================================================================
# 1. Strict Anti-Overfit: 100% Seed & Plant Disjointness
# ==============================================================================
def test_seed_and_plant_disjointness_from_frozen_eval() -> None:
    audit = verify_dev_diag_disjointness()
    assert audit["disjoint_from_frozen_h5_suites"] is True
    assert audit["disjoint_from_frozen_eval_mech_20"] is True
    assert audit["disjoint_from_m4_eval_band"] is True
    assert audit["disjoint_from_m4_train_band"] is True

    # Frozen eval mechanistic set must be exact 14 heldout + 6 industrial = 20 plants
    eval_20 = frozenset(MECH_HELDOUT_FAMILIES) | frozenset(MECH_INDUSTRIAL_FAMILIES)
    assert len(eval_20) == 20
    assert HFLASH_EVAL_MECH_PLANTS == eval_20
    assert HFLASH_EVAL_MECH_PLANTS == FROZEN_EVAL_PLANTS

    # All 6 DEV mechanistic plants must be train-split MIT plants with 0 overlap with the 20 eval plants
    train_pool = {p.name for p in list_plants(split="train", heldout=False, include_contrib=False)}
    assert len(DEV_MECH_TRAIN6_PLANTS) == 6
    assert len(set(DEV_MECH_TRAIN6_PLANTS)) == 6
    assert set(DEV_MECH_TRAIN6_PLANTS).isdisjoint(HFLASH_EVAL_MECH_PLANTS)
    assert set(DEV_MECH_TRAIN6_PLANTS).isdisjoint(FROZEN_EVAL_PLANTS)
    for pname in DEV_MECH_TRAIN6_PLANTS:
        assert pname in train_pool
        info = get_plant(pname, include_contrib=False)
        assert info.split == "train" and (not info.heldout) and info.suite != "contrib_suite"

    # All DEV diagnostic seeds (and sub-seeds) must have 0 overlap with frozen H5, M4 eval, M4 train, & existing dev cases
    frozen_h5_seeds = {int(s.seed) for s in HFLASH_BENCH_SUITES.values()}
    eval_case_seeds = {int(c.seed) for c in EVAL_CASES}
    dev_case_seeds = {int(c.seed) for c in DEV_CASES}

    all_diag_seeds: set[int] = set()
    for spec in DEV_DIAG_SUITES.values():
        for s in spec.sub_seeds():
            assert s not in all_diag_seeds, f"Duplicate seed {s}"
            all_diag_seeds.add(s)
            assert s not in frozen_h5_seeds
            assert s not in eval_case_seeds
            assert s not in dev_case_seeds
            assert not (M4_TRAIN_SEED_MIN <= s <= M4_TRAIN_SEED_MAX)
            assert s < M4_EVAL_SEED_BASE
            assert M4_DEV_SEED_BASE <= s < M4_EVAL_SEED_BASE
            assert classify_seed_band(s) == "dev"
            assert not (DEV_VAL_SEED_RANGE[0] <= s <= DEV_VAL_SEED_RANGE[1])
            for lo, hi in EVAL_SEED_RANGES:
                assert not (lo <= s <= hi)

    # Anti-leakage guard rejects attempting to override with a frozen eval seed
    with pytest.raises(ValueError, match="ZERO-LEAKAGE"):
        build_dev_diag_batch("dev-linear-12x5", n_units=2, seed=501_001)
    with pytest.raises(ValueError, match="ZERO-LEAKAGE"):
        build_dev_diag_batch("dev-linear-12x5", n_units=2, seed=M4_EVAL_SEED_BASE + 123)

    # Privileged controllers are strictly forbidden
    b_small = build_dev_diag_batch("dev-linear-12x5", n_units=2, steps=16, device="cpu")
    with pytest.raises(PermissionError, match="PRIVILEGED"):
        run_sliced_rollout(b_small, _FakePrivilegedController(), steps=16)


# ==============================================================================
# 2. Exact 4-Window Split (0-96 / 96-192 / 192-384 / 384-720), Parity & Motion Separation
# ==============================================================================
def test_exact_720_four_window_split_and_public_runner_parity() -> None:
    four, full = resolve_time_windows(720)
    assert [(lbl, a, b) for _, lbl, a, b in four] == [
        ("0-96", 0, 96),
        ("96-192", 96, 192),
        ("192-384", 192, 384),
        ("384-720", 384, 720),
    ]
    assert full == ("full", "0-720", 0, 720)

    batch = build_dev_diag_batch("dev-linear-12x5", n_units=4, steps=720, device="cpu")
    res = run_sliced_rollout(batch, Hold(), steps=720)

    assert res["window_mode"] == "canonical_720"
    assert res["window_labels"] == ["0-96", "96-192", "192-384", "384-720"]
    assert res["full_window_label"] == "0-720"
    assert set(res["windows"].keys()) == {"0-96", "96-192", "192-384", "384-720", "0-720"}

    # Exact weighted-average additivity across all 4 windows for every identical tracked unit
    for u_rec in res["units"]:
        ws = u_rec["windows"]
        weighted_loss = (
            96.0 * ws["0-96"]["loss"]
            + 96.0 * ws["96-192"]["loss"]
            + 192.0 * ws["192-384"]["loss"]
            + 336.0 * ws["384-720"]["loss"]
        ) / 720.0
        assert math.isclose(weighted_loss, ws["0-720"]["loss"], rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(ws["0-720"]["loss"] * 720.0, u_rec["cumulative_cost"], rel_tol=1e-9, abs_tol=1e-9)

    # Exact parity with official H5 PublicRunner on scored_loss (`k >= k_first`)
    pub_res = PublicRunner().run([batch], Hold(), steps=720)
    for u_idx, u_rec in enumerate(res["units"]):
        expected = float(pub_res.unit_losses[u_idx].item())
        actual = float(u_rec["windows"]["0-720"]["scored_loss"])
        assert math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-6)

    # Event alignment: first_disturbance and first_visible_response must trigger on standard linear units
    ev_sum = res["event_summary"]
    assert ev_sum["first_disturbance"]["n_detected"] >= 1
    assert ev_sum["first_visible_response"]["n_detected"] >= 1
    for u_rec in res["units"]:
        fd = u_rec["events"]["first_disturbance"]
        fv = u_rec["events"]["first_visible_response"]
        if fd["detected"] and fv["detected"]:
            assert fv["event_tick"] >= fd["event_tick"]
            assert fv["lag_from_disturbance_ticks"] == fv["event_tick"] - fd["event_tick"]
            assert fd["post_32"] is not None and fd["post_96"] is not None
            assert fd["post_32"]["n_ticks"] == min(32, 720 - fd["event_tick"])
            assert fd["post_96"]["n_ticks"] == min(96, 720 - fd["event_tick"])


def test_cmd_tv_vs_actuator_tv_separation_under_lag_and_stiction() -> None:
    # 1) Strong positioner lag (`aa = 0.85`): oscillating command moves u rapidly while stem xv lags strongly
    b_lag = PR.build(2, seed=M4_DEV_SEED_BASE + 70_721_001, dims=(12, 5, 2, 2), family="standard_v2", device="cpu")
    b_lag.c["aa"] = torch.full_like(b_lag.c["aa"], 0.85)
    res_lag = run_sliced_rollout(b_lag, _OscillatingPublicController(amp=0.6), steps=48, calm=True)
    fw_lag = res_lag["windows"][res_lag["full_window_label"]]
    assert fw_lag["cmd_tv"] > 0.30
    assert fw_lag["actuator_tv"] is not None
    assert fw_lag["actuator_tv"] < 0.50 * fw_lag["cmd_tv"]

    # 2) Full valve stick (`FAULT_STICK` active across all MVs for entire horizon): cmd_tv > 0 while actuator_tv == 0!
    b_stick = PR.build(2, seed=M4_DEV_SEED_BASE + 70_721_002, dims=(12, 5, 2, 2), family="standard_v2", device="cpu")
    # Align initial ua/xv with u so stick freezes stem completely at tick 0
    b_stick.start["un"] = b_stick.start["u"].clone()
    stick_fs = FaultSpec(
        active=torch.ones((2, 1), dtype=torch.bool),
        kind=torch.full((2, 1), 3, dtype=torch.long),  # FAULT_STICK = 3
        row_mask=torch.zeros((2, 1, b_stick.ncv), dtype=torch.bool),
        mv_mask=torch.ones((2, 1, b_stick.nmv), dtype=torch.bool),
        k0=torch.zeros((2, 1), dtype=torch.long),
        dur=torch.full((2, 1), 100, dtype=torch.long),
        param=torch.zeros((2, 1), dtype=b_stick.dtype),
        flagged=torch.zeros((2, 1), dtype=torch.bool),
    )
    b_stick = b_stick.with_faults(stick_fs)
    res_stick = run_sliced_rollout(b_stick, _OscillatingPublicController(amp=0.5), steps=32, calm=True)
    fw_stick = res_stick["windows"][res_stick["full_window_label"]]
    assert fw_stick["cmd_tv"] > 0.25
    assert fw_stick["actuator_tv"] == pytest.approx(0.0, abs=1e-9)


def test_wired_motion_layers_unmodeled_none_and_auth_events() -> None:
    # 1) dev-fault-12x5 has mixed outer_pi_sp + direct_actuator wiring AND AuthScheduleSpec revoke/recovery
    b_fault = build_dev_diag_batch("dev-fault-12x5", n_units=4, steps=64, device="cpu")
    res_fault = run_sliced_rollout(b_fault, _OscillatingPublicController(amp=0.25), steps=64)
    assert res_fault["wired"] is True

    full_lbl = res_fault["full_window_label"]
    total_outer = 0
    total_direct = 0
    for u_rec in res_fault["units"]:
        w_full = u_rec["windows"][full_lbl]
        assert "wired_ports" in w_full
        ports = w_full["wired_ports"]
        outer_ports = [p for p in ports if p["active"] and p["role"] == "outer_pi_sp"]
        direct_ports = [p for p in ports if p["active"] and p["role"] == "direct_actuator"]
        total_outer += len(outer_ports)
        total_direct += len(direct_ports)
        if u_rec["active_mvs"] >= 2:
            assert len(outer_ports) >= 1
            assert len(direct_ports) >= 1
        for op in outer_ports:
            assert op["sp_tv"] is not None
            assert op["drive_cmd_tv"] is not None
            assert op["actual_actuator_tv"] is not None
        for dp in direct_ports:
            # Direct actuator ports have NO setpoint layer -> MUST be None, NEVER fabricated 0.0!
            assert dp["sp_tv"] is None
            assert dp["drive_cmd_tv"] is not None
            assert dp["actual_actuator_tv"] is not None

        # Auth loss and auth recovery events must both be detected in order
        al = u_rec["events"]["auth_loss"]
        ar = u_rec["events"]["auth_recovery"]
        assert al["detected"] is True
        assert ar["detected"] is True
        assert 0 <= al["event_tick"] < ar["event_tick"] < 64
        assert al["post_32"] is not None and ar["post_32"] is not None
    assert total_outer >= 1 and total_direct >= 1

    # 2) built_in_sp port (excstr native regulator): sp_tv modeled, drive_cmd_tv & actual_actuator_tv MUST be None!
    b_ex = build_mech(1, seed=M4_DEV_SEED_BASE + 70_721_003, plants=("excstr",), dims=(12, 5, 2, 2), device="cpu", include_contrib=False)
    caps = inspect_batch_port_capabilities(b_ex)[0]
    specs_ex = []
    has_builtin = False
    for cap in caps:
        if not cap.active:
            continue
        if cap.has_builtin_regulator:
            has_builtin = True
            specs_ex.append(
                ChannelWiringSpec(
                    mv_idx=cap.port_idx,
                    physical_device_id=cap.physical_device_id,
                    write_tag=f"ex.sp_{cap.port_idx}",
                    write_unit=cap.unit,
                    role="built_in_sp",
                    readback_source="sp_readback",
                )
            )
        else:
            specs_ex.append(
                ChannelWiringSpec(
                    mv_idx=cap.port_idx,
                    physical_device_id=cap.physical_device_id,
                    write_tag=f"ex.mv_{cap.port_idx}",
                    write_unit=cap.unit,
                    role="direct_actuator",
                    readback_source="actuator_pos",
                )
            )
    assert has_builtin is True
    b_ex_wired = compile_wiring_recipe(b_ex, [specs_ex])
    res_ex = run_sliced_rollout(b_ex_wired, Hold(), steps=24)
    ex_ports = res_ex["units"][0]["windows"][res_ex["full_window_label"]]["wired_ports"]
    bi_ports = [p for p in ex_ports if p["active"] and p["role"] == "built_in_sp"]
    assert len(bi_ports) >= 1
    for bp in bi_ports:
        assert bp["sp_tv"] is not None
        assert bp["drive_cmd_tv"] is None
        assert bp["actual_actuator_tv"] is None


# ==============================================================================
# 3. Blind 4-Arm Counterfactual & Equal-Action-Budget Accounting
# ==============================================================================
def test_blind_4arm_counterfactual_and_equal_budget_accounting() -> None:
    b_blind = build_dev_diag_batch("dev-blind-12x5", n_units=4, steps=64, device="cpu")

    # Verify orthogonal probe is strictly zero-sum and mutually orthogonal across active MVs
    probe = _build_orthogonal_probe_schedule(b_blind, probe_steps=16, amp=0.25)
    assert probe.shape == (16, 4, 5)
    assert float(probe.abs().max().item()) <= 0.25 + 1e-7
    assert float(probe.sum(dim=0).abs().max().item()) <= 1e-6  # exact zero-sum!
    for u in range(4):
        p_u = probe[:, u, :].to(torch.float64)
        gram = p_u.T @ p_u  # (5, 5)
        off_diag = gram - torch.diag(torch.diag(gram))
        assert float(off_diag.abs().max().item()) <= 1e-6

    # 1) Hold baseline:
    #    - Adjacent continuous handover arms (`real_history` & `permuted_history`) share exact live s_handover -> identical on Hold
    #    - Discontinuous `standalone_archive` resets cleanly (`archive_discontinuous=True`, `borrowed_prev=False`) -> matches `no_probe` on Hold
    #    - `allow_probe` & `equal_budget_uninformative` share identical probe-window TV & cost (zero info value on Hold)
    res_hold = run_blind_counterfactual_suite(b_blind, Hold, steps=64, probe_steps=16, probe_amp=0.25, prehistory_steps=16)
    assert res_hold["prior"] == "none"
    assert res_hold["unpaired"] is True
    assert res_hold["handover_mode"] == "adjacent_continuous"
    assert set(res_hold["arms"].keys()) == {
        "real_history",
        "permuted_history",
        "standalone_archive",
        "no_probe",
        "equal_budget_uninformative",
        "allow_probe",
    }

    ebc = res_hold["equal_budget_check"]
    assert ebc["arms_full_horizon_scored"] is True
    assert ebc["probe_cost_hidden"] is False
    assert ebc["adjacent_handover_continuous"] is True
    assert ebc["borrowed_prev_forbidden"] is True
    arms_b = ebc["arms"]
    assert arms_b["real_history"]["handover_mode"] == "adjacent_continuous"
    assert arms_b["real_history"]["archive_discontinuous"] is False
    assert arms_b["real_history"]["borrowed_prev"] is False
    assert arms_b["permuted_history"]["handover_mode"] == "adjacent_continuous"
    assert arms_b["permuted_history"]["archive_discontinuous"] is False
    assert arms_b["standalone_archive"]["handover_mode"] == "standalone_archive"
    assert arms_b["standalone_archive"]["archive_discontinuous"] is True
    assert arms_b["standalone_archive"]["borrowed_prev"] is False

    assert arms_b["real_history"]["full_horizon_mean_loss"] == pytest.approx(
        arms_b["permuted_history"]["full_horizon_mean_loss"], abs=1e-9
    )
    assert arms_b["standalone_archive"]["full_horizon_mean_loss"] == pytest.approx(
        arms_b["no_probe"]["full_horizon_mean_loss"], abs=1e-9
    )
    assert arms_b["allow_probe"]["full_horizon_mean_loss"] == pytest.approx(
        arms_b["equal_budget_uninformative"]["full_horizon_mean_loss"], abs=1e-9
    )
    assert arms_b["allow_probe"]["probe_window_cmd_tv"] == pytest.approx(
        arms_b["equal_budget_uninformative"]["probe_window_cmd_tv"], abs=1e-9
    )
    assert ebc["diagnostics"]["probe_budget_cmd_tv_gap_allow_vs_uninformative"] == pytest.approx(0.0, abs=1e-9)
    assert arms_b["no_probe"]["cmd_tv"] == pytest.approx(0.0, abs=1e-9)
    assert arms_b["allow_probe"]["probe_window_cmd_tv"] > 0.15
    assert arms_b["allow_probe"]["cmd_tv"] > 0.0
    assert ebc["diagnostics"]["probe_window_cmd_tv_overhead"] > 0.15
    assert arms_b["real_history"]["prehistory_cmd_tv"] > 0.15
    assert arms_b["permuted_history"]["prehistory_cmd_tv"] > 0.15
    assert arms_b["no_probe"]["prehistory_cmd_tv"] == pytest.approx(0.0, abs=1e-9)
    assert arms_b["equal_budget_uninformative"]["prehistory_cmd_tv"] == pytest.approx(0.0, abs=1e-9)
    assert arms_b["allow_probe"]["prehistory_cmd_tv"] == pytest.approx(0.0, abs=1e-9)

    # 2) History-sensitive public controller: real_history and permuted_history must diverge cleanly,
    #    and allow_probe must produce non-zero post-probe control while equal_budget_uninformative stays cold!
    res_hist = run_blind_counterfactual_suite(
        b_blind, _HistorySensitivePublicController, steps=64, probe_steps=16, probe_amp=0.25, prehistory_steps=16
    )
    h_arms = res_hist["equal_budget_check"]["arms"]
    assert h_arms["no_probe"]["cmd_tv"] == pytest.approx(0.0, abs=1e-9)
    assert h_arms["real_history"]["cmd_tv"] > 0.0
    assert h_arms["permuted_history"]["cmd_tv"] > 0.0
    assert h_arms["allow_probe"]["post_probe_cmd_tv"] > 0.0
    assert h_arms["equal_budget_uninformative"]["post_probe_cmd_tv"] == pytest.approx(0.0, abs=1e-9)
    assert h_arms["allow_probe"]["probe_window_cmd_tv"] == pytest.approx(
        h_arms["equal_budget_uninformative"]["probe_window_cmd_tv"], abs=1e-9
    )
    assert abs(h_arms["real_history"]["full_horizon_mean_loss"] - h_arms["permuted_history"]["full_horizon_mean_loss"]) > 1e-6


# ==============================================================================
# 4. End-to-End CLI Smoke Test with Tiny DirectPolicy + Hold (Strict Valid JSON)
# ==============================================================================
def test_cli_end_to_end_tiny_actor_and_hold_strict_json(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    cli_path = repo_root / "scripts" / "dev_720_diagnostic.py"
    assert cli_path.is_file()

    # Create a tiny deterministic M.4 DirectPolicy checkpoint
    torch.manual_seed(1234)
    cfg = M4Config(size="tiny", window=16, patch=4, refresh=4, fast=4, archive=0)
    net = DirectPolicy(cfg).eval()
    ckpt_path = tmp_path / "tiny_m4_actor.pt"
    torch.save(
        {
            "config": cfg.to_dict(),
            "policy": net.state_dict(),
            "obs_contract": build_obs_contract(cfg, use_archive_after_warmup=False),
        },
        ckpt_path,
    )

    # Verify loading directly via AIOM4PublicController works seamlessly too
    ctl_direct = AIOM4PublicController.from_checkpoint(ckpt_path, device="cpu")
    assert ctl_direct.PRIVILEGED is False

    hold_json_path = tmp_path / "hold_diag.json"
    actor_json_path = tmp_path / "actor_diag.json"

    for extra_args, out_file, expected_label in (
        (["--hold"], hold_json_path, "Hold"),
        (["--actor", str(ckpt_path)], actor_json_path, "AIO M.4."),
    ):
        cmd = [
            sys.executable,
            str(cli_path),
            *extra_args,
            "--suites",
            ",".join(DEFAULT_SUITE_ORDER),
            "--steps",
            "64",
            "--n-scale",
            "0.25",
            "--device",
            "cpu",
            "--out",
            str(out_file),
        ]
        proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"CLI failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert out_file.is_file()

        raw_text = out_file.read_text(encoding="utf-8")
        # Strict RFC-8259 check: NaN/Infinity forbidden!
        parsed = _strict_json_loads(raw_text)
        assert parsed["schema"] == SCHEMA_VERSION
        assert parsed["pure_dev_only"] is True
        assert parsed["frozen_eval_touched"] is False
        assert parsed["controller"]["privileged"] is False
        assert expected_label in str(parsed["controller"]["name"])
        assert set(parsed["suites"].keys()) == set(DEFAULT_SUITE_ORDER)

        # Round-trip strict serialization & summary formatting
        reserialized = dumps_strict_json(parsed, indent=0)
        assert _strict_json_loads(reserialized)["schema"] == SCHEMA_VERSION
        table = format_summary_table(parsed)
        assert "dev-linear-12x5" in table
        assert "dev-mech-train6" in table
        assert "dev-blind-12x5" in table
        assert "cmd_tv" in table and "act_tv" in table


def test_termination_latching_across_720_windows_and_aiom4_blind_sensitivity() -> None:
    # 1) Non-finite action at tick 110 (inside 96-192) on unit 0 must latch L_FAIL=500 & TV=0 in later windows
    b_lin = build_dev_diag_batch("dev-linear-12x5", n_units=2, steps=720, device="cpu")
    res_fail = run_sliced_rollout(b_lin, _DelayedNaNPublicController(fail_tick=110), steps=720)
    u0_w = res_fail["units"][0]["windows"]
    u1_w = res_fail["units"][1]["windows"]

    assert u0_w["0-96"]["terminated"] is False
    assert u0_w["0-96"]["terminated_in_window"] is False
    assert u0_w["96-192"]["terminated"] is True
    assert u0_w["96-192"]["terminated_in_window"] is True
    assert u0_w["96-192"]["first_fail_tick"] == 110
    assert u0_w["192-384"]["terminated"] is True
    assert u0_w["192-384"]["terminated_in_window"] is False
    assert u0_w["192-384"]["loss"] == pytest.approx(500.0, abs=1e-9)
    assert u0_w["384-720"]["loss"] == pytest.approx(500.0, abs=1e-9)
    assert u0_w["192-384"]["cmd_tv"] == pytest.approx(0.0, abs=1e-9)
    assert u0_w["384-720"]["actuator_tv"] == pytest.approx(0.0, abs=1e-9)
    # Peer unit 1 must remain completely unpoisoned
    assert u1_w["0-720"]["terminated"] is False
    assert u1_w["0-720"]["first_fail_tick"] is None

    # 2) Non-zero-weight AIOM4PublicController on dev-blind-12x5: verifies normalized/physical invariance
    #    and confirms real_history vs permuted_history & no_probe vs allow_probe feed distinct causal histories
    torch.manual_seed(7)
    cfg = M4Config(size="tiny", window=16, patch=4, refresh=4, fast=4, deadband=0.0, archive=0)
    net = DirectPolicy(cfg).eval()
    with torch.no_grad():
        for name, param in net.named_parameters():
            if "head" in name or "out" in name:
                param.normal_(0.0, 0.25)
    ctl = AIOM4PublicController(net, device="cpu")
    b_blind = build_dev_diag_batch("dev-blind-12x5", n_units=4, steps=48, device="cpu")

    rb_norm = run_blind_counterfactual_suite(b_blind, ctl, steps=48, probe_steps=16, prehistory_steps=16, units="normalized")
    rb_phys = run_blind_counterfactual_suite(b_blind, ctl, steps=48, probe_steps=16, prehistory_steps=16, units="physical")
    for arm_name in ("real_history", "permuted_history", "no_probe", "equal_budget_uninformative", "allow_probe"):
        assert rb_norm["equal_budget_check"]["arms"][arm_name]["full_horizon_mean_loss"] == pytest.approx(
            rb_phys["equal_budget_check"]["arms"][arm_name]["full_horizon_mean_loss"], rel=1e-4, abs=1e-4
        )
    arm_n = rb_norm["equal_budget_check"]["arms"]
    assert abs(arm_n["real_history"]["full_horizon_mean_loss"] - arm_n["permuted_history"]["full_horizon_mean_loss"]) > 1e-5
    assert abs(arm_n["no_probe"]["post_probe_mean_loss"] - arm_n["allow_probe"]["post_probe_mean_loss"]) > 1e-5

