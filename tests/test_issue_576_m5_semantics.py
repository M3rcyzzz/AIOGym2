"""Comprehensive verification suite for Issue #576 Pre-M.5 Semantic Fixes.

Covers BOTH Issue #576 bugs with exact reviewer reproducers and mathematical invariants:
  Bug 1 — One-Sided Zone Bounds (`aio/m4/obs_v2.py` & `aio/m4/m5_controller.py`):
    1. Exact Reviewer Reproducer 1:
       - `dev-linear-12x5` unit 10 CV 6 -> `bad == 0` AND `out == 0` across all 720 ticks (physical & normalized)
       - `dev-linear-48x20` unit 2 CV 33 -> `0` opposite-direction false signals across all 720 ticks
    2. Tri-state single-point public contract parsing (`active > 0.5`, `inactive in [0, 0.5]`, `unknown None/NaN/<0`),
       inactive display-range perturbation invariance (`plo`/`phi` perturbed ±100 -> `0.0` diff on `cv_feat`
       and deployed `M5Policy` / `AIOM5PublicController` / `M5ControlV1Adapter` actions), missing reading (`cv_known=0`),
       and preserved two-sided zone stiffness.
    3. Exact upper/lower swap symmetry, `physical` vs `normalized` invariance, and `S_C x S_M` equivariance.
    4. Exact 4-pipeline parity on ONE single real Hflash work-order record containing one-sided zones:
       `m5_trainer` rollout + `forward_sequence` replay, step-by-step replay, exported `AIOM5PublicController`
       (physical & normalized), and delivery `M5ControlV1Adapter`.

  Bug 2 — Continuous Adjacent Handover vs Standalone Archive & Equal-Budget Probing (`aio/m4/dev_diag_720.py`):
    5. Exact Reviewer Reproducer 2:
       - `adjacent_continuous` handover -> `max |seen[0]['cv_prev'] - end['cv_prev']| == 0.0` AND
         `max |seen[0]['cv_value'] - end['cv_value']| == 0.0` (zero `19.07793` discontinuity!)
       - `standalone_archive` -> explicitly marks `archive_discontinuous=True`, `borrowed_prev=False`,
         calls `controller.clear_context()`, NEVER borrows `prev` across reset
       - `equal_budget_uninformative` -> matches `allow_probe`'s probe-window `cmd_tv`, `cmd_travel`, and
         `probe_window_mean_loss` to `0.0` while isolating pure information value at matched intervention budget,
         and preserves all probe-period trips/failures
       - Exact `physical` vs `normalized` invariance of `AIOM5PublicController` across all 6 arms.
    6. Unified continuous-timeline wiring support across `direct_actuator`, `outer_pi_sp`, `native_sp` (`built_in_sp`),
       and `mixed` wired `ProcessBatch` / `HflashWorkOrder` batches.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m4.core_v5 import M5Config, M5Policy, M5TrainWrapper
from aio.m4.dev_diag_720 import (
    _generate_blind_prehistory,
    build_dev_diag_batch,
    dumps_strict_json,
    format_summary_table,
    run_blind_counterfactual_suite,
    run_sliced_rollout,
)
from aio.m4.m5_controller import (
    AIOM5PublicController,
    M5ControlV1Adapter,
    build_prior_v2_from_public_obs,
    compute_public_write_auth_and_clip,
)
from aio.m4.m5_trainer import (
    M5Ticket,
    M5TrainConfig,
    ppo_update_m5,
    rollout_m5_batch,
    save_m5_deploy_checkpoint,
)
from aio.m4.obs_v2 import (
    CV_IDX,
    F_CV_V2,
    ObsV2Step,
    build_obs_v2_from_public_obs,
    build_obs_v2_step,
    parse_bound_active_scalar,
    parse_bound_active_state,
    symlog,
)
from aio.m4.wiring_v1_bridge import build_v1_events_from_wiring, build_v1_point_table_from_wiring
from hflash.control.baselines import Hold
from hflash.core.step import observe, reset, step
from hflash.core.types import FaultSpec
from hflash.plants import prior as PR
from hflash.plants.mech_builder import build_mech
from hflash.protocol.obs import Obs, PublicSpec, build_obs
from hflash.wiring import ChannelWiringSpec, compile_wiring_recipe, inspect_batch_port_capabilities
from hflash.work_order import WorkOrderRecipe, compile_work_order


class _RecordingPublicController:
    """Pure-public recording controller tracking handover frames, prehistory, and `clear_context()` calls."""

    PRIVILEGED: bool = False

    def __init__(self, *, action_val: float = 0.0) -> None:
        self.action_val = float(action_val)
        self.pre: list[dict[str, Any]] = []
        self.seen: list[dict[str, Any]] = []
        self.clear_context_calls: int = 0
        self.reset_calls: int = 0

    def reset(self, spec: PublicSpec) -> None:
        _ = spec
        self.reset_calls += 1
        self.pre = []
        self.seen = []

    def clear_context(self) -> None:
        self.clear_context_calls += 1

    def observe_external_step(self, obs: Obs, issued_action: torch.Tensor) -> None:
        _ = issued_action
        self.pre.append({k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in obs.items()})

    def act(self, obs: Obs) -> torch.Tensor:
        self.seen.append({k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in obs.items()})
        return torch.full_like(obs["mv_pos"], self.action_val) * obs["mv_mask"]


class _HistoryGainSignController:
    """Pure-public controller that acts ONLY when it observed real `(dy, du)` correlation history."""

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
            self._corr = self._corr + (y - self._prev_y)[:, :, None] * self._prev_a[:, None, :]
        self._prev_y = y.clone()
        self._prev_a = a.clone()

    def act(self, obs: Obs) -> torch.Tensor:
        mv_mask = obs["mv_mask"]
        if self._corr is None:
            return torch.zeros_like(mv_mask)
        err = (obs["cv_target"] - obs["cv_value"]).to(torch.float64) * obs["cv_mask"].to(torch.float64)
        raw = torch.einsum("bc,bcm->bm", err, torch.sign(self._corr)).clamp(-0.35, 0.35)
        return raw.to(mv_mask.dtype) * mv_mask


# ==============================================================================
# 1. Exact Reviewer Reproducer 1 (dev-linear-12x5 u10 CV 6 & dev-linear-48x20 u2 CV 33)
# ==============================================================================
@pytest.mark.parametrize("calm", [True, False])
def test_reproducer_1_dev_linear_12x5_and_48x20_one_sided_zones(calm: bool) -> None:
    # 1A. dev-linear-12x5 unit 10 CV 6 (upper-only zone: lo_active=0, hi_active=1)
    b12 = build_dev_diag_batch("dev-linear-12x5", steps=720, device="cpu")
    st = reset(b12, calm=calm)
    obs_st_p = None
    obs_st_n = None
    bad_p = 0
    bad_n = 0
    out_cnt = 0
    max_pn_diff = 0.0
    max_geom_pn_diff = 0.0
    non_flat_idx = [i for i in range(F_CV_V2) if i != CV_IDX["is_flat"]]

    for k in range(720):
        o_p = observe(b12, st, k, units="physical")
        o_n = observe(b12, st, k, units="normalized")
        s_p, obs_st_p = build_obs_v2_from_public_obs(o_p, state=obs_st_p, units="physical")
        s_n, obs_st_n = build_obs_v2_from_public_obs(o_n, state=obs_st_n, units="normalized")
        if k == 0:
            assert float(o_p["cv_is_zone"][10, 6]) == 1.0
            assert float(o_p["cv_lo_active"][10, 6]) == 0.0
            assert float(o_p["cv_hi_active"][10, 6]) == 1.0
            # Verify exact tri-state encoding and zero phantom stiffness on one-sided zone
            assert float(s_p.cv_feat[10, 6, CV_IDX["lo_active"]]) == -1.0
            assert float(s_p.cv_feat[10, 6, CV_IDX["hi_active"]]) == 1.0
            assert float(s_p.log_stiff[10, 6]) == 0.0
            assert float(s_p.cv_feat[10, 6, CV_IDX["tol_norm"]]) == pytest.approx(1.0, abs=1e-6)
            assert float(s_p.cv_feat[10, 6, CV_IDX["marg_lo"]]) == 0.0

        diff_vec = (s_p.cv_feat[10, 6] - s_n.cv_feat[10, 6]).abs()
        max_pn_diff = max(max_pn_diff, float(diff_vec.max()))
        max_geom_pn_diff = max(max_geom_pn_diff, float(diff_vec[non_flat_idx].max()))
        for is_phys, s_cur in ((True, s_p), (False, s_n)):
            if (
                abs(float(s_cur.err_eff[10, 6])) > 1e-6
                or float(s_cur.viol_lo[10, 6]) > 1e-6
                or float(s_cur.viol_hi[10, 6]) > 1e-6
                or float(s_cur.cv_feat[10, 6, CV_IDX["y_in_zone"]]) < 0.5
            ):
                if is_phys:
                    bad_p += 1
                else:
                    bad_n += 1

        st, r = step(b12, st, torch.zeros((b12.n, b12.nmv)), k, calm=calm, unpermute=True)
        canon_cv = int(b12.row_perm[10, 6]) if b12.row_perm is not None else 6
        if bool(r.outside[10, canon_cv]):
            out_cnt += 1

    assert bad_p == 0, f"dev-linear-12x5 u10 cv6 physical had {bad_p}/720 false violations!"
    assert bad_n == 0, f"dev-linear-12x5 u10 cv6 normalized had {bad_n}/720 false violations!"
    assert out_cnt == 0, f"Expected simulator outside==0 on dev-linear-12x5 u10 cv6, got {out_cnt}"
    assert max_geom_pn_diff < 1e-5, f"Physical vs normalized geometric diff on u10 cv6 = {max_geom_pn_diff:.3e}"
    assert max_pn_diff < 2e-4, f"Physical vs normalized all-channel diff on u10 cv6 = {max_pn_diff:.3e}"

    # 1B. dev-linear-48x20 unit 2 CV 33 (lower-only zone: lo_active=1, hi_active=0)
    b48 = build_dev_diag_batch("dev-linear-48x20", steps=720, device="cpu")
    st48 = reset(b48, calm=calm)
    obs_st48_p = None
    obs_st48_n = None
    opp_false_p = 0
    opp_false_n = 0
    out48 = 0

    for k in range(720):
        o_p = observe(b48, st48, k, units="physical")
        o_n = observe(b48, st48, k, units="normalized")
        s_p, obs_st48_p = build_obs_v2_from_public_obs(o_p, state=obs_st48_p, units="physical")
        s_n, obs_st48_n = build_obs_v2_from_public_obs(o_n, state=obs_st48_n, units="normalized")
        if k == 0:
            assert float(o_p["cv_lo_active"][2, 33]) == 1.0
            assert float(o_p["cv_hi_active"][2, 33]) == 0.0
            assert float(s_p.cv_feat[2, 33, CV_IDX["lo_active"]]) == 1.0
            assert float(s_p.cv_feat[2, 33, CV_IDX["hi_active"]]) == -1.0
            assert float(s_p.log_stiff[2, 33]) == 0.0

        lo_a = float(o_p["cv_lo_active"][2, 33]) > 0.5
        hi_a = float(o_p["cv_hi_active"][2, 33]) > 0.5
        ok_k = float(o_p["cv_known"][2, 33]) > 0.5
        val_k = float(o_p["cv_value"][2, 33])
        lo_k = float(o_p["cv_lo"][2, 33])
        hi_k = float(o_p["cv_hi"][2, 33])
        true_in = ((not lo_a) or val_k >= lo_k) and ((not hi_a) or val_k <= hi_k)
        for is_phys, s_cur in ((True, s_p), (False, s_n)):
            if not ok_k:
                continue
            bad = (
                ((not lo_a) and (float(s_cur.viol_lo[2, 33]) > 1e-6 or float(s_cur.cv_feat[2, 33, CV_IDX["marg_lo"]]) > 1e-6))
                or ((not hi_a) and (float(s_cur.viol_hi[2, 33]) > 1e-6 or float(s_cur.cv_feat[2, 33, CV_IDX["marg_hi"]]) > 1e-6))
                or (true_in and (abs(float(s_cur.err_eff[2, 33])) > 1e-6 or float(s_cur.cv_feat[2, 33, CV_IDX["y_in_zone"]]) < 0.5))
            )
            if bad:
                if is_phys:
                    opp_false_p += 1
                else:
                    opp_false_n += 1

        st48, r48 = step(b48, st48, torch.zeros((b48.n, b48.nmv)), k, calm=calm, unpermute=True)
        canon_cv = int(b48.row_perm[2, 33]) if b48.row_perm is not None else 33
        if bool(r48.outside[2, canon_cv]):
            out48 += 1

    assert opp_false_p == 0, f"dev-linear-48x20 u2 cv33 physical had {opp_false_p}/720 false signals!"
    assert opp_false_n == 0, f"dev-linear-48x20 u2 cv33 normalized had {opp_false_n}/720 false signals!"
    assert out48 == 0


# ==============================================================================
# 2. Tri-State Contract, Inactive Display-Range Perturbation Invariance & Missing Reading
# ==============================================================================
def test_tri_state_contract_and_inactive_display_range_invariance() -> None:
    # A. Single-point scalar & tensor parsing contract: active (>0.5), inactive ([0, 0.5]), unknown (None/NaN/<0/inf)
    assert parse_bound_active_scalar(1.0) == 1.0
    assert parse_bound_active_scalar(True) == 1.0
    assert parse_bound_active_scalar(0.0) == 0.0
    assert parse_bound_active_scalar(False) == 0.0
    assert parse_bound_active_scalar(0.25) == 0.0
    for unk in (None, float("nan"), float("inf"), float("-inf"), -1.0, -0.01):
        assert math.isnan(parse_bound_active_scalar(unk))

    raw = torch.tensor([[1.0, 0.0, float("nan"), -1.0, float("inf"), 0.5]], dtype=torch.float64)
    is_act, is_inact, code = parse_bound_active_state(raw, (1, 6), device=torch.device("cpu"), dtype=torch.float64)
    assert is_act.tolist() == [[True, False, False, False, False, False]]
    assert is_inact.tolist() == [[False, True, False, False, False, True]]
    assert code.tolist() == [[1.0, -1.0, 0.0, 0.0, 0.0, -1.0]]

    # B. All 6 CV regimes simultaneously + ±100 & ±1e6 inactive display-range perturbations!
    #   CV0: upper-only zone (lo_active=0, hi_active=1), in-zone (val < lo_display < hi!)
    #   CV1: upper-only zone (lo_active=0, hi_active=1), violating upper bound (val > hi)
    #   CV2: lower-only zone (lo_active=1, hi_active=0), in-zone (val > hi_display > lo!)
    #   CV3: two-sided zone  (lo_active=1, hi_active=1), stiff 100x (zone_half=100, tol=1)
    #   CV4: unconstrained   (lo_active=0, hi_active=0), arbitrary display range
    #   CV5: upper-only zone with missing sensor (`cv_known=0`)
    cv_val = torch.tensor([[-5.0, 14.0, 25.0, 30.0, 999.0, -50.0]], dtype=torch.float64)
    cv_lo_a = torch.tensor([[-1.0, -1.0, 2.0, -100.0, -5.0, -1.0]], dtype=torch.float64)
    cv_hi_a = torch.tensor([[10.0, 10.0, 8.0, 100.0, 5.0, 10.0]], dtype=torch.float64)
    cv_tol = torch.tensor([[2.0, 2.0, 2.0, 1.0, 2.0, 2.0]], dtype=torch.float64)
    is_zone = torch.ones((1, 6), dtype=torch.float64)
    lo_act = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
    hi_act = torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.0, 1.0]], dtype=torch.float64)
    cv_ok = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 0.0]], dtype=torch.float64)

    # Perturb ONLY inactive display sides by ±100 and ±1e6 (plus display-derived target & band!)
    cv_lo_b = torch.tensor([[-101.0, 99.0, 2.0, -100.0, -1e6, -1e6]], dtype=torch.float64)
    cv_hi_b = torch.tensor([[10.0, 10.0, 108.0, 100.0, 1e6, 10.0]], dtype=torch.float64)

    mv_acc = torch.tensor([[0.2, -0.3]], dtype=torch.float64)
    mv_lo = torch.tensor([[-1.0, -1.0]], dtype=torch.float64)
    mv_hi = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    mv_slew = torch.tensor([[0.1, 0.1]], dtype=torch.float64)
    dt = torch.tensor([5.0], dtype=torch.float64)

    def _run_build_obs_pair(units: str) -> tuple[ObsV2Step, ObsV2Step, dict[str, Any], dict[str, Any]]:
        results = []
        obs_list = []
        for lo_c, hi_c in ((cv_lo_a, cv_hi_a), (cv_lo_b, cv_hi_b)):
            tgt_c = 0.5 * (lo_c + hi_c)
            scale_c = (0.5 * (hi_c - lo_c)).abs().clamp_min(1.0)
            obs_d = build_obs(
                y=cv_val,
                prev_y=cv_val - 0.5,
                target=tgt_c,
                prev_target=tgt_c,
                lo=lo_c,
                hi=hi_c,
                scale=scale_c,
                tol=cv_tol,
                cv_mask=torch.ones((1, 6), dtype=torch.float64),
                cv_is_tracked=torch.zeros((1, 6), dtype=torch.float64),
                cv_is_zone=is_zone,
                cv_is_dv=torch.zeros((1, 6), dtype=torch.float64),
                cv_known=cv_ok,
                cv_age=torch.zeros((1, 6), dtype=torch.float64),
                cv_priority=torch.ones((1, 6), dtype=torch.float64),
                cv_zone_weight=torch.ones((1, 6), dtype=torch.float64),
                cv_lo_active=lo_act,
                cv_hi_active=hi_act,
                u=mv_acc,
                prev_u=mv_acc - 0.02,
                u_lo=mv_lo,
                u_hi=mv_hi,
                slew=mv_slew,
                mv_mask=torch.ones((1, 2), dtype=torch.float64),
                pairing=torch.ones((1, 6, 2), dtype=torch.float64),
                gain_sign=torch.ones((1, 2), dtype=torch.float64),
                dt=dt,
                units=units,  # type: ignore[arg-type]
            )
            step_v2, _ = build_obs_v2_from_public_obs(obs_d, units=units)
            results.append(step_v2)
            obs_list.append(obs_d)
        return results[0], results[1], obs_list[0], obs_list[1]

    torch.manual_seed(576)
    pol = M5Policy(M5Config(size="tiny", refresh=4, window=16, patch=4)).eval()

    for units in ("physical", "normalized"):
        sa, sb, oa, ob = _run_build_obs_pair(units)
        # 1. Exact 0.0 / <1e-6 invariance across ALL 25 cv_feat channels under ±100..±1e6 inactive display perturbation!
        max_feat_diff = float((sa.cv_feat - sb.cv_feat).abs().max())
        assert max_feat_diff < 1e-6, f"Inactive display range leaked in units={units}: max_diff={max_feat_diff:.3e}"
        assert float((sa.err_eff - sb.err_eff).abs().max()) < 1e-6
        assert float((sa.log_stiff - sb.log_stiff).abs().max()) == 0.0

        # 2. Exact mathematical values on every CV
        # CV0: upper-only, val=-5 <= hi=10 -> in-zone, err_eff=0, viol_lo=0, viol_hi=0, marg_lo=0, marg_hi=symlog(15/2)
        assert float(sa.err_eff[0, 0]) == 0.0
        assert float(sa.viol_lo[0, 0]) == 0.0 and float(sa.viol_hi[0, 0]) == 0.0
        assert float(sa.cv_feat[0, 0, CV_IDX["marg_lo"]]) == 0.0
        assert math.isclose(float(sa.cv_feat[0, 0, CV_IDX["marg_hi"]]), float(symlog(torch.tensor(7.5))), rel_tol=1e-5)
        assert float(sa.cv_feat[0, 0, CV_IDX["y_in_zone"]]) == 1.0
        assert float(sa.log_stiff[0, 0]) == 0.0
        assert float(sa.cv_feat[0, 0, CV_IDX["tol_norm"]]) == pytest.approx(1.0, abs=1e-6)

        # CV1: upper-only, val=14 > hi=10 -> violating hi by 2*tol -> err_eff = -symlog(2), y_in_zone=0
        exp_v2 = float(symlog(torch.tensor(2.0)))
        assert math.isclose(float(sa.viol_hi[0, 1]), exp_v2, rel_tol=1e-5)
        assert math.isclose(float(sa.err_eff[0, 1]), -exp_v2, rel_tol=1e-5)
        assert float(sa.viol_lo[0, 1]) == 0.0
        assert float(sa.cv_feat[0, 1, CV_IDX["y_in_zone"]]) == 0.0
        assert float(sa.log_stiff[0, 1]) == 0.0

        # CV2: lower-only, val=25 >= lo=2 -> in-zone (even though > hi_display=8!), err_eff=0, viol_hi=0, marg_hi=0
        assert float(sa.err_eff[0, 2]) == 0.0
        assert float(sa.viol_lo[0, 2]) == 0.0 and float(sa.viol_hi[0, 2]) == 0.0
        assert float(sa.cv_feat[0, 2, CV_IDX["marg_hi"]]) == 0.0
        assert math.isclose(float(sa.cv_feat[0, 2, CV_IDX["marg_lo"]]), float(symlog(torch.tensor(11.5))), rel_tol=1e-5)
        assert float(sa.cv_feat[0, 2, CV_IDX["y_in_zone"]]) == 1.0
        assert float(sa.log_stiff[0, 2]) == 0.0

        # CV3: two-sided zone preserves true 100x stiffness!
        assert math.isclose(float(sa.cv_feat[0, 3, CV_IDX["tol_norm"]]), 0.01, rel_tol=1e-5)
        assert math.isclose(float(sa.log_stiff[0, 3]), math.log(100.0) / math.log(300.0), rel_tol=1e-5)
        assert float(sa.cv_feat[0, 3, CV_IDX["y_in_zone"]]) == 1.0

        # CV4: unconstrained zone -> zero violations, margins, err_eff, log_stiff; y_in_zone=1
        assert float(sa.err_eff[0, 4]) == 0.0
        assert float(sa.viol_lo[0, 4]) == 0.0 and float(sa.viol_hi[0, 4]) == 0.0
        assert float(sa.cv_feat[0, 4, CV_IDX["marg_lo"]]) == 0.0 and float(sa.cv_feat[0, 4, CV_IDX["marg_hi"]]) == 0.0
        assert float(sa.log_stiff[0, 4]) == 0.0
        assert float(sa.cv_feat[0, 4, CV_IDX["y_in_zone"]]) == 1.0

        # CV5: missing sensor (`cv_known=0`) -> zero violations, err_eff, y_in_zone, zero leak
        assert float(sa.err_eff[0, 5]) == 0.0
        assert float(sa.viol_lo[0, 5]) == 0.0 and float(sa.viol_hi[0, 5]) == 0.0
        assert float(sa.cv_feat[0, 5, CV_IDX["y_in_zone"]]) == 0.0

        # 3. Deployed AIOM5PublicController action invariance under inactive display-range perturbation!
        ctl_a = AIOM5PublicController(pol, device="cpu", units=units)  # type: ignore[arg-type]
        ctl_b = AIOM5PublicController(pol, device="cpu", units=units)  # type: ignore[arg-type]
        act_a = ctl_a.act(oa)  # type: ignore[arg-type]
        act_b = ctl_b.act(ob)  # type: ignore[arg-type]
        assert float((act_a - act_b).abs().max()) < 1e-6

    # C. M5ControlV1Adapter inactive display-range perturbation invariance (including missing PV!)
    def _make_v1_pt(r_lo_0: float, r_hi_2: float, r_lo_5: float) -> dict[str, Any]:
        return {
            "version": "aio.control/v1",
            "id": "site_576",
            "revision": "1",
            "period_s": 5.0,
            "max_age_s": 30.0,
            "ttl_s": 5.0,
            "cv": {
                "cv0": {"pv": "cv0.PV", "unit": "K", "range": [r_lo_0, 10.0], "zone": {"low": None, "high": 10.0}, "tolerance": 2.0, "priority": 1.0},
                "cv1": {"pv": "cv1.PV", "unit": "K", "range": [r_lo_0, 10.0], "zone": {"low": None, "high": 10.0}, "tolerance": 2.0, "priority": 1.0},
                "cv2": {"pv": "cv2.PV", "unit": "K", "range": [2.0, r_hi_2], "zone": {"low": 2.0, "high": None}, "tolerance": 2.0, "priority": 1.0},
                "cv3": {"pv": "cv3.PV", "unit": "K", "range": [-100.0, 100.0], "zone": {"low": -100.0, "high": 100.0}, "tolerance": 1.0, "priority": 1.0},
                "cv4": {"pv": "cv4.PV", "unit": "K", "range": [r_lo_0, r_hi_2], "zone": {"low": None, "high": None}, "tolerance": 2.0, "priority": 1.0},
                "cv5": {"pv": "cv5.PV", "unit": "K", "range": [r_lo_5, 10.0], "zone": {"low": None, "high": 10.0}, "tolerance": 2.0, "priority": 1.0},
            },
            "mv": {
                "mv0": {"applied": "mv0.APPLIED", "unit": "%", "range": [-1.0, 1.0], "limits": {"low": -1.0, "high": 1.0}, "max_step": 0.1},
                "mv1": {"applied": "mv1.APPLIED", "unit": "%", "range": [-1.0, 1.0], "limits": {"low": -1.0, "high": 1.0}, "max_step": 0.1},
            },
            "links": [
                {"from": "mv0", "to": "cv0", "direction": "positive"},
                {"from": "mv1", "to": "cv2", "direction": "negative"},
            ],
        }

    t0 = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    ts0 = t0.isoformat().replace("+00:00", "Z")
    evs = [
        {"signal": "cv0.PV", "value": -5.0, "quality": "good", "sampled_at": ts0},
        {"signal": "cv1.PV", "value": 14.0, "quality": "good", "sampled_at": ts0},
        {"signal": "cv2.PV", "value": 25.0, "quality": "good", "sampled_at": ts0},
        {"signal": "cv3.PV", "value": 30.0, "quality": "good", "sampled_at": ts0},
        {"signal": "cv4.PV", "value": 999.0, "quality": "good", "sampled_at": ts0},
        # cv5.PV intentionally omitted (missing reading!)
        {"signal": "mv0.APPLIED", "value": 0.2, "quality": "good", "sampled_at": ts0},
        {"signal": "mv1.APPLIED", "value": -0.3, "quality": "good", "sampled_at": ts0},
    ]
    ad_a = M5ControlV1Adapter(_make_v1_pt(-1.0, 8.0, -1.0), policy=pol, device="cpu")
    ad_b = M5ControlV1Adapter(_make_v1_pt(-101.0, 108.0, -1e6), policy=pol, device="cpu")
    ad_a.ingest(evs)
    ad_b.ingest(evs)
    dec_a = ad_a.suggest(t0)
    dec_b = ad_b.suggest(t0)
    for mid in ("mv0", "mv1"):
        assert dec_a["moves"][mid]["status"] == dec_b["moves"][mid]["status"]
        assert float(dec_a["moves"][mid]["move"]) == pytest.approx(float(dec_b["moves"][mid]["move"]), abs=1e-7)
        assert float(dec_a["moves"][mid]["delta"]) == pytest.approx(float(dec_b["moves"][mid]["delta"]), abs=1e-7)


# ==============================================================================
# 3. Upper/Lower Swap Symmetry, Physical/Normalized Invariance & S_C x S_M Equivariance
# ==============================================================================
def test_one_sided_swap_symmetry_phys_norm_invariance_and_sc_sm_equivariance() -> None:
    # A. Multi-tick exact upper/lower swap symmetry (`y -> -y`, `lo <-> -hi`, `lo_active <-> hi_active`)
    st_a = None
    st_b = None
    vals = [torch.tensor([[3.0, 12.0, -4.0]], dtype=torch.float64), torch.tensor([[5.5, 9.0, -7.0]], dtype=torch.float64), torch.tensor([[11.0, 6.0, -1.0]], dtype=torch.float64)]
    lo_a = torch.tensor([[-50.0, 8.0, -5.0]], dtype=torch.float64)
    hi_a = torch.tensor([[10.0, 80.0, 5.0]], dtype=torch.float64)
    la_a = torch.tensor([[0.0, 1.0, 1.0]], dtype=torch.float64)
    ha_a = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float64)
    tol = torch.tensor([[2.0, 2.0, 1.0]], dtype=torch.float64)
    is_zone = torch.ones((1, 3), dtype=torch.float64)
    mv_acc = torch.zeros((1, 2), dtype=torch.float64)
    mv_lo = torch.full((1, 2), -1.0, dtype=torch.float64)
    mv_hi = torch.full((1, 2), 1.0, dtype=torch.float64)
    mv_slew = torch.full((1, 2), 0.1, dtype=torch.float64)
    dt = torch.tensor([5.0], dtype=torch.float64)

    for v in vals:
        sa, st_a = build_obs_v2_step(
            cv_val=v, cv_ref=torch.zeros_like(v), cv_lo=lo_a, cv_hi=hi_a, cv_tol=tol,
            is_zone=is_zone, lo_active=la_a, hi_active=ha_a,
            mv_acc=mv_acc, mv_lo=mv_lo, mv_hi=mv_hi, mv_slew=mv_slew, dt=dt, state=st_a,
        )
        sb, st_b = build_obs_v2_step(
            cv_val=-v, cv_ref=torch.zeros_like(v), cv_lo=-hi_a, cv_hi=-lo_a, cv_tol=tol,
            is_zone=is_zone, lo_active=ha_a, hi_active=la_a,
            mv_acc=mv_acc, mv_lo=mv_lo, mv_hi=mv_hi, mv_slew=mv_slew, dt=dt, state=st_b,
        )
        assert torch.allclose(sa.err_eff, -sb.err_eff, atol=1e-6)
        assert torch.allclose(sa.viol_lo, sb.viol_hi, atol=1e-6)
        assert torch.allclose(sa.viol_hi, sb.viol_lo, atol=1e-6)
        assert torch.allclose(sa.cv_feat[..., CV_IDX["marg_lo"]], sb.cv_feat[..., CV_IDX["marg_hi"]], atol=1e-6)
        assert torch.allclose(sa.cv_feat[..., CV_IDX["marg_hi"]], sb.cv_feat[..., CV_IDX["marg_lo"]], atol=1e-6)
        assert torch.allclose(sa.cv_feat[..., CV_IDX["err_scale"]], -sb.cv_feat[..., CV_IDX["err_scale"]], atol=1e-6)
        assert torch.allclose(sa.cv_feat[..., CV_IDX["dy_tol"]], -sb.cv_feat[..., CV_IDX["dy_tol"]], atol=1e-6)
        assert torch.allclose(sa.cv_feat[..., CV_IDX["d2y_tol"]], -sb.cv_feat[..., CV_IDX["d2y_tol"]], atol=1e-6)
        assert torch.allclose(sa.cv_feat[..., CV_IDX["lo_rel"]], -sb.cv_feat[..., CV_IDX["hi_rel"]], atol=1e-6)
        assert torch.allclose(sa.cv_feat[..., CV_IDX["hi_rel"]], -sb.cv_feat[..., CV_IDX["lo_rel"]], atol=1e-6)
        assert torch.allclose(sa.cv_feat[..., CV_IDX["lo_active"]], sb.cv_feat[..., CV_IDX["hi_active"]], atol=1e-6)
        assert torch.allclose(sa.cv_feat[..., CV_IDX["hi_active"]], sb.cv_feat[..., CV_IDX["lo_active"]], atol=1e-6)
        assert torch.allclose(sa.cv_feat[..., CV_IDX["y_in_zone"]], sb.cv_feat[..., CV_IDX["y_in_zone"]], atol=1e-6)
        assert torch.allclose(sa.cv_feat[..., CV_IDX["tol_norm"]], sb.cv_feat[..., CV_IDX["tol_norm"]], atol=1e-6)
        assert torch.allclose(sa.log_stiff, sb.log_stiff, atol=1e-6)

    # B. S_C x S_M permutation equivariance with mixed setpoint / two-sided / lo-only / hi-only / uncon / DV!
    torch.manual_seed(99)
    pol = M5Policy(M5Config(size="tiny", refresh=4, window=16, patch=4)).eval()
    c, m = 6, 3
    cv_val_m = torch.tensor([[-3.0, 12.0, 20.0, 2.0, 5.0, 1.5]], dtype=torch.float64)
    cv_ref_m = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
    cv_lo_m = torch.tensor([[-20.0, 5.0, -10.0, -5.0, -1.0, -1.0]], dtype=torch.float64)
    cv_hi_m = torch.tensor([[10.0, 50.0, 10.0, 5.0, 1.0, 1.0]], dtype=torch.float64)
    cv_tol_m = torch.tensor([[1.5, 1.5, 0.5, 0.5, 1.0, 1.0]], dtype=torch.float64)
    is_zone_m = torch.tensor([[1.0, 1.0, 1.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    is_dv_m = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
    lo_act_m = torch.tensor([[0.0, 1.0, 1.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
    hi_act_m = torch.tensor([[1.0, 0.0, 1.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
    mv_acc_m = torch.tensor([[0.1, -0.4, 0.3]], dtype=torch.float64)
    mv_lo_m = torch.full((1, m), -1.0, dtype=torch.float64)
    mv_hi_m = torch.full((1, m), 1.0, dtype=torch.float64)
    mv_sl_m = torch.full((1, m), 0.1, dtype=torch.float64)
    prior = torch.zeros((1, c, m, 3))
    prior[:, :5, :, 0] = 1.0
    prior[:, 5, :, 2] = 1.0
    prior[0, 0, 1, 1] = 1.0
    prior[0, 0, 1, 2] = 1.0
    prior[0, 1, 2, 1] = -1.0
    prior[0, 1, 2, 2] = 1.0

    perm_c = torch.tensor([4, 1, 5, 0, 3, 2], dtype=torch.long)
    perm_m = torch.tensor([2, 0, 1], dtype=torch.long)
    s1, _ = build_obs_v2_step(
        cv_val=cv_val_m, cv_ref=cv_ref_m, cv_lo=cv_lo_m, cv_hi=cv_hi_m, cv_tol=cv_tol_m,
        is_zone=is_zone_m, is_dv=is_dv_m, lo_active=lo_act_m, hi_active=hi_act_m,
        mv_acc=mv_acc_m, mv_lo=mv_lo_m, mv_hi=mv_hi_m, mv_slew=mv_sl_m, dt=dt,
    )
    s2, _ = build_obs_v2_step(
        cv_val=cv_val_m[:, perm_c], cv_ref=cv_ref_m[:, perm_c], cv_lo=cv_lo_m[:, perm_c], cv_hi=cv_hi_m[:, perm_c],
        cv_tol=cv_tol_m[:, perm_c], is_zone=is_zone_m[:, perm_c], is_dv=is_dv_m[:, perm_c],
        lo_active=lo_act_m[:, perm_c], hi_active=hi_act_m[:, perm_c],
        mv_acc=mv_acc_m[:, perm_m], mv_lo=mv_lo_m[:, perm_m], mv_hi=mv_hi_m[:, perm_m], mv_slew=mv_sl_m[:, perm_m],
        dt=dt,
    )
    with torch.no_grad():
        mu1, _, _ = pol.step_act(s1, prior, dt)
        mu2, _, _ = pol.step_act(s2, prior[:, perm_c][:, :, perm_m], dt)
    assert torch.allclose(mu1[:, perm_m], mu2, atol=1e-5)


# ==============================================================================
# 4. Single Real Hflash Work-Order Parity Across ALL 4 Pipelines
# ==============================================================================
def test_four_pipeline_parity_on_same_real_hflash_work_order(tmp_path: Path) -> None:
    # Build a real Hflash work-order record containing explicit one-sided zone CVs (from dev-linear-12x5 unit 10!)
    b_all = build_dev_diag_batch("dev-linear-12x5", steps=64, device="cpu")
    b_unit = b_all.select_units(torch.tensor([10], dtype=torch.long))
    wo = compile_work_order(
        b_unit,
        WorkOrderRecipe(
            wiring_modes=("mixed_direct_sp",),
            period_ticks_choices=(1,),
            delay_ticks_choices=(0,),
            in_flight_policies=("ordered_pipelined",),
            auth_event_prob=0.0,
            plan_steps=16,
        ),
        seed=57601,
        calm_reset=True,
    )
    obs0_p = observe(wo.batch, wo.initial_state, 0, units="physical")
    obs0_n = observe(wo.batch, wo.initial_state, 0, units="normalized")
    # Confirm this real work-order unit contains one-sided zone CV(s)!
    zon0 = (obs0_p["cv_is_zone"][0] > 0.5) & (obs0_p["cv_mask"][0] > 0.5)
    lo0 = obs0_p["cv_lo_active"][0] > 0.5
    hi0 = obs0_p["cv_hi_active"][0] > 0.5
    one_sided0 = zon0 & (lo0 ^ hi0)
    assert int(one_sided0.sum().item()) >= 1, "Expected >=1 one-sided zone CV on real work-order unit 10"

    # Train-wrapper + exported deploy-only checkpoint
    torch.manual_seed(576)
    t_cfg = M5TrainConfig(
        size="tiny", refresh=4, window=16, patch=4,
        steps=12, groups=2, batch=1, micro_batch=2, time_chunk=6,
        max_prehistory=0, use_critic=True, use_aux_sysid=True, use_work_order=True,
        ppo_epochs=1, device="cpu",
    )
    wrapper = M5TrainWrapper(t_cfg.to_m5_config(), priv_dim=16, use_critic=True).eval()
    ckpt_path = tmp_path / "m5_576_deploy.pt"
    save_m5_deploy_checkpoint(ckpt_path, wrapper, step_idx=1)

    # Pipeline 1: Real Hflash training slice (rollout_m5_batch + forward_sequence replay parity!)
    tk = M5Ticket(
        step_idx=0, domain="hflash_linear", domain_draw_idx=0, family="standard_v2",
        shape="12x5", dims=(12, 5, 2, 2), comp_z=None, comp_topology=None,
        prior_mode="full", prehistory_steps=0, prehistory_mode="cold_start",
        quiet=True, use_work_order=True, batch_size=1,
        env_seed=10_000_576, wo_seed=57601, action_seed=10_000_577,
    )
    buf = rollout_m5_batch(wrapper, wo.batch, wo.initial_state.clone(), tk, t_cfg, device=torch.device("cpu"), use_bf16=False)
    # Zero phantom violations on inactive sides across the entire training rollout buffer!
    for cv_i in range(wo.batch.ncv):
        if bool(zon0[cv_i] and (not lo0[cv_i]) and hi0[cv_i]):
            assert float(buf.obs_seq.viol_lo[:, :, cv_i].abs().max()) == 0.0
            assert float(buf.obs_seq.log_stiff[:, :, cv_i].abs().max()) == 0.0
        if bool(zon0[cv_i] and lo0[cv_i] and (not hi0[cv_i])):
            assert float(buf.obs_seq.viol_hi[:, :, cv_i].abs().max()) == 0.0
            assert float(buf.obs_seq.log_stiff[:, :, cv_i].abs().max()) == 0.0

    ema_pol = M5Policy(t_cfg.to_m5_config())
    ema_pol.load_state_dict(wrapper.policy.state_dict(), strict=True)
    opt = torch.optim.AdamW(wrapper.parameters(), lr=1e-4)
    wrapper.train()
    upd = ppo_update_m5(wrapper, ema_pol, opt, buf, t_cfg, device=torch.device("cpu"), use_bf16=False)
    assert upd["replay_error"] < 1e-4

    # Restore exact pre-step weights via exported deploy checkpoint for Pipelines 2, 3, and 4
    ctl_p = AIOM5PublicController.from_checkpoint(ckpt_path, device="cpu", units="physical")
    ctl_n = AIOM5PublicController.from_checkpoint(ckpt_path, device="cpu", units="normalized")
    deploy_pol = ctl_p.policy.eval()

    # Pipeline 2: Step-by-step replay (`observe` -> `build_obs_v2_from_public_obs` -> `M5Policy.step_act`)
    step_p, _ = build_obs_v2_from_public_obs(obs0_p, units="physical")
    prior_p = build_prior_v2_from_public_obs(obs0_p, is_paired=True)
    dt0 = obs0_p["dt"].float().reshape(1)
    with torch.no_grad():
        mu_replay, _, _ = deploy_pol.step_act(step_p, prior_p, dt0, None)
    _, a_replay = compute_public_write_auth_and_clip(obs0_p, mu_replay.clamp(-1.0, 1.0), device=torch.device("cpu"), unbatched=False)

    # Pipeline 3: Exported deploy policy (`AIOM5PublicController` in BOTH physical & normalized units!)
    ctl_p.reset(wo.batch.public_spec(units="physical", unpaired=False))
    ctl_n.reset(wo.batch.public_spec(units="normalized", unpaired=False))
    a_ctl_p = ctl_p.act(obs0_p)
    a_ctl_n = ctl_n.act(obs0_n)
    assert float((a_replay - a_ctl_p).abs().max()) < 1e-6
    assert float((a_ctl_p - a_ctl_n).abs().max()) < 1e-5

    # Pipeline 4: Delivery adapter (`M5ControlV1Adapter`) built from the EXACT SAME work-order record
    # with explicit one-sided zone bounds & true `cv_tol`!
    pt = build_v1_point_table_from_wiring("wo_576", wo.batch, obs0_p, episode=0, units="physical")
    spec0 = wo.batch.public_spec(episode=0, units="physical", unpaired=False)
    for i, rname in enumerate(spec0.row_names):
        if rname in pt["cv"] and float(obs0_p["cv_is_zone"][0, i]) > 0.5:
            la_i = float(obs0_p["cv_lo_active"][0, i]) > 0.5
            ha_i = float(obs0_p["cv_hi_active"][0, i]) > 0.5
            pt["cv"][rname]["zone"] = {
                "low": float(obs0_p["cv_lo"][0, i]) if la_i else None,
                "high": float(obs0_p["cv_hi"][0, i]) if ha_i else None,
            }
            pt["cv"][rname]["tolerance"] = float(obs0_p["cv_tol"][0, i])
        elif "dv" in pt and rname in pt["dv"]:
            pt["dv"][rname]["tolerance"] = float(obs0_p["cv_tol"][0, i])

    adapter = M5ControlV1Adapter.from_checkpoint(pt, ckpt_path, device="cpu", decision_mode="shadow")
    t0 = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    evs0_raw = build_v1_events_from_wiring(wo.batch, obs0_p, wo.initial_state, episode=0, ts=t0, dt_s=float(dt0[0].item()))
    # Strip inactive display-edge zone_low/zone_high events so one-sided zones match the real site contract
    inactive_zone_sigs: set[str] = set()
    for rname, cspec in pt["cv"].items():
        if isinstance(cspec.get("zone"), dict):
            if cspec["zone"].get("low") is None:
                inactive_zone_sigs.add(f"{rname}.zone_low")
            if cspec["zone"].get("high") is None:
                inactive_zone_sigs.add(f"{rname}.zone_high")
    evs0 = [ev for ev in evs0_raw if ev["signal"] not in inactive_zone_sigs]
    adapter.ingest(evs0)
    dec0 = adapter.suggest(t0)

    # Compare M5ControlV1Adapter normalized delta (`delta / max_step`) vs AIOM5PublicController (`a_ctl_p`)!
    mv_names = list(spec0.mv_names)
    for j, mname in enumerate(mv_names):
        if mname not in dec0["moves"]:
            continue
        m_dec = dec0["moves"][mname]
        nom_step = float(pt["mv"][mname]["max_step"])
        a_adapter_j = float(m_dec["delta"]) / max(nom_step, 1e-12)
        assert math.isclose(a_adapter_j, float(a_ctl_p[0, j]), abs_tol=1e-4), (
            f"Pipeline 3 vs 4 mismatch on {mname}: controller={float(a_ctl_p[0, j]):.6f}, adapter={a_adapter_j:.6f}"
        )

    # Also verify M5ControlV1Adapter action is 100% invariant when perturbing inactive display range by ±100!
    pt_pert = {**pt, "cv": {k: dict(v) for k, v in pt["cv"].items()}}
    for rname, cspec in pt_pert["cv"].items():
        if isinstance(cspec.get("zone"), dict):
            r_lo, r_hi = cspec["range"]
            if cspec["zone"].get("low") is None:
                cspec["range"] = [r_lo - 100.0, r_hi]
            if cspec["zone"].get("high") is None:
                cspec["range"] = [r_lo, r_hi + 100.0]
    ad_pert = M5ControlV1Adapter.from_checkpoint(pt_pert, ckpt_path, device="cpu", decision_mode="shadow")
    ad_pert.ingest(evs0)
    dec_pert = ad_pert.suggest(t0)
    for mname in dec0["moves"]:
        assert float(dec0["moves"][mname]["delta"]) == pytest.approx(float(dec_pert["moves"][mname]["delta"]), abs=1e-7)


# ==============================================================================
# 5. Exact Reviewer Reproducer 2: Adjacent Continuous Handover, Standalone Archive & Equal-Budget Probe
# ==============================================================================
@pytest.mark.parametrize("calm,units", [(False, "normalized"), (True, "physical")])
def test_reproducer_2_adjacent_continuous_handover_vs_standalone_archive_and_equal_budget_probe(
    calm: bool, units: str
) -> None:
    b = build_dev_diag_batch("dev-blind-12x5", n_units=4, steps=64, device="cpu")
    pre = _generate_blind_prehistory(b, prehistory_steps=32, probe_amp=0.25, units=units, calm=calm)  # type: ignore[arg-type]
    end_obs = pre["handover_obs"]

    recs: list[_RecordingPublicController] = []

    def _factory() -> _RecordingPublicController:
        r = _RecordingPublicController(action_val=0.0)
        recs.append(r)
        return r

    res = run_blind_counterfactual_suite(
        b,
        _factory,
        steps=64,
        probe_steps=16,
        probe_amp=0.25,
        prehistory_steps=32,
        units=units,  # type: ignore[arg-type]
        calm=calm,
    )
    assert res["arm_order"] == [
        "real_history",
        "permuted_history",
        "standalone_archive",
        "no_probe",
        "equal_budget_uninformative",
        "allow_probe",
    ]
    real_rec, perm_rec, sa_rec, nop_rec, uninf_rec, prb_rec = recs

    # 1. Adjacent continuous handover: ZERO discontinuity (`0.0`, NEVER 19.07793 jump!)
    assert float((real_rec.seen[0]["cv_prev"] - end_obs["cv_prev"]).abs().max()) == 0.0
    assert float((real_rec.seen[0]["cv_value"] - end_obs["cv_value"]).abs().max()) == 0.0
    assert float((real_rec.seen[0]["mv_prev_pos"] - end_obs["mv_prev_pos"]).abs().max()) == 0.0
    assert float((real_rec.seen[0]["mv_pos"] - end_obs["mv_pos"]).abs().max()) == 0.0
    assert real_rec.clear_context_calls == 0

    # 2. Permuted history gets the EXACT SAME live current frame `obs(b, s_handover, W_pre)`
    assert float((perm_rec.seen[0]["cv_prev"] - end_obs["cv_prev"]).abs().max()) == 0.0
    assert float((perm_rec.seen[0]["cv_value"] - end_obs["cv_value"]).abs().max()) == 0.0
    assert float((perm_rec.pre[-1]["cv_value"] - end_obs["cv_prev"]).abs().max()) < 1e-5
    assert perm_rec.clear_context_calls == 0

    # 3. Standalone archive explicitly marks discontinuity, calls `clear_context()`, NEVER borrows `prev`
    sa_arm = res["arms"]["standalone_archive"]
    assert sa_arm["handover_mode"] == "standalone_archive"
    assert sa_arm["archive_discontinuous"] is True
    assert sa_arm["borrowed_prev"] is False
    assert sa_arm["start_tick"] == 0
    assert sa_rec.clear_context_calls == 1
    assert float((sa_rec.seen[0]["cv_prev"] - sa_rec.seen[0]["cv_value"]).abs().max()) == 0.0

    # 4. Equal-budget uninformative control matches allow_probe's exact probe-window budget & cost
    ebc = res["equal_budget_check"]
    diag = ebc["diagnostics"]
    assert diag["probe_budget_cmd_tv_gap_allow_vs_uninformative"] == pytest.approx(0.0, abs=1e-12)
    assert diag["probe_budget_cmd_travel_gap_allow_vs_uninformative"] == pytest.approx(0.0, abs=1e-12)
    assert ebc["arms"]["allow_probe"]["probe_window_mean_loss"] == pytest.approx(
        ebc["arms"]["equal_budget_uninformative"]["probe_window_mean_loss"], abs=1e-9
    )
    assert len(uninf_rec.pre) == 0
    assert len(prb_rec.pre) == 16
    assert len(uninf_rec.seen) == 64 - 16
    assert len(prb_rec.seen) == 64 - 16

    # 5. Exact algebraic decomposition: net_gain == info_value - perturbation_cost
    assert diag["symmetry_break_loss_delta"] == pytest.approx(
        diag["probe_information_value_loss_delta"] - diag["probe_perturbation_cost_loss_delta"],
        abs=1e-9,
    )

    # 6. Strict RFC-8259 JSON & table formatting succeed cleanly
    _ = dumps_strict_json(res, indent=0)
    tbl = format_summary_table({"suites": {"dev-blind-12x5": res}, "controller": {"name": "Rec"}, "config": {"steps": 64}})
    assert "equal_budget_uninformative" in tbl and "standalone_archive" in tbl

    # 7. Information-value isolation on a history-sensitive controller
    res_h = run_blind_counterfactual_suite(
        b, _HistoryGainSignController, steps=64, probe_steps=16, probe_amp=0.25, prehistory_steps=32, units=units, calm=calm  # type: ignore[arg-type]
    )
    h_arms = res_h["equal_budget_check"]["arms"]
    assert h_arms["allow_probe"]["probe_window_cmd_tv"] == pytest.approx(
        h_arms["equal_budget_uninformative"]["probe_window_cmd_tv"], abs=1e-12
    )
    assert h_arms["allow_probe"]["probe_window_cmd_travel"] == pytest.approx(
        h_arms["equal_budget_uninformative"]["probe_window_cmd_travel"], abs=1e-12
    )
    assert h_arms["allow_probe"]["post_probe_cmd_tv"] > 0.0
    assert h_arms["equal_budget_uninformative"]["post_probe_cmd_tv"] == pytest.approx(0.0, abs=1e-12)


def test_probe_period_failures_preserved_and_m5_six_arm_phys_norm_invariance() -> None:
    # A. Confirm probe-period trips/failures are NEVER masked in allow_probe or equal_budget_uninformative
    b = build_dev_diag_batch("dev-blind-12x5", n_units=2, steps=32, device="cpu")
    # Force an immediate tight trip ceiling on unit 0 so it trips during the probe window!
    b_trip = b.select_units(torch.tensor([0, 1], dtype=torch.long))
    t_lo = torch.full((b_trip.n, b_trip.ncv), -1e6, dtype=b_trip.dtype, device=b_trip.device)
    t_hi = torch.full((b_trip.n, b_trip.ncv), 1e6, dtype=b_trip.dtype, device=b_trip.device)
    st0_trip = reset(b_trip, calm=True)
    t_lo[0] = st0_trip.yt[0] - 1e-4
    t_hi[0] = st0_trip.yt[0] + 1e-4
    b_trip.c["trip_lo"] = t_lo
    b_trip.c["trip_hi"] = t_hi

    res_trip = run_blind_counterfactual_suite(
        b_trip, Hold, steps=32, probe_steps=8, probe_amp=0.5, prehistory_steps=8, calm=True
    )
    for arm_name in ("allow_probe", "equal_budget_uninformative"):
        u0 = res_trip["arms"][arm_name]["units"][0]
        w_full = u0["windows"][res_trip["arms"][arm_name]["full_window_label"]]
        assert w_full["terminated"] is True
        assert w_full["first_trip_tick"] is not None and w_full["first_trip_tick"] < 8
    assert res_trip["equal_budget_check"]["arms"]["allow_probe"]["full_horizon_mean_loss"] == pytest.approx(
        res_trip["equal_budget_check"]["arms"]["equal_budget_uninformative"]["full_horizon_mean_loss"], abs=1e-9
    )

    # B. AIOM5PublicController physical vs normalized invariance across ALL 6 arms (including standalone_archive!)
    torch.manual_seed(5762)
    pol = M5Policy(M5Config(size="tiny", refresh=4, window=16, patch=4)).eval()
    ctl_p = AIOM5PublicController(pol, device="cpu", units="physical")
    ctl_n = AIOM5PublicController(pol, device="cpu", units="normalized")
    r_p = run_blind_counterfactual_suite(b, ctl_p, steps=24, probe_steps=6, prehistory_steps=8, units="physical", calm=True)
    r_n = run_blind_counterfactual_suite(b, ctl_n, steps=24, probe_steps=6, prehistory_steps=8, units="normalized", calm=True)
    for arm_name in r_p["arm_order"]:
        lp = r_p["equal_budget_check"]["arms"][arm_name]["full_horizon_mean_loss"]
        ln = r_n["equal_budget_check"]["arms"][arm_name]["full_horizon_mean_loss"]
        assert lp == pytest.approx(ln, rel=1e-4, abs=1e-4), f"M.5 phys vs norm mismatch on arm {arm_name}: {lp} vs {ln}"


# ==============================================================================
# 6. Unified Wiring Support (direct_actuator, outer_pi_sp, native_sp, mixed)
# ==============================================================================
def test_unified_wiring_continuous_timeline_all_four_modes() -> None:
    b_lin = PR.build(2, seed=920_729_101, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True)
    wo_direct = compile_work_order(b_lin, WorkOrderRecipe(wiring_modes=("all_direct",), plan_steps=24), seed=5761)
    wo_outer = compile_work_order(b_lin, WorkOrderRecipe(wiring_modes=("all_sp",), plan_steps=24), seed=5762)
    wo_mixed = compile_work_order(
        b_lin,
        WorkOrderRecipe(
            wiring_modes=("mixed_direct_sp",),
            period_ticks_choices=(1, 2),
            delay_ticks_choices=(0, 1),
            auth_event_prob=0.5,
            plan_steps=24,
        ),
        seed=5763,
    )

    # native_sp (`built_in_sp` on excstr!)
    b_ex = build_mech(1, seed=920_729_102, plants=("excstr",), dims=(12, 5, 2, 2), device="cpu", include_contrib=False)
    caps = inspect_batch_port_capabilities(b_ex)[0]
    specs_native = []
    for cap in caps:
        if not cap.active:
            continue
        if cap.has_builtin_regulator:
            specs_native.append(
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
            specs_native.append(
                ChannelWiringSpec(
                    mv_idx=cap.port_idx,
                    physical_device_id=cap.physical_device_id,
                    write_tag=f"ex.mv_{cap.port_idx}",
                    write_unit=cap.unit,
                    role="direct_actuator",
                    readback_source="actuator_pos",
                )
            )
    b_native = compile_wiring_recipe(b_ex, [specs_native])

    torch.manual_seed(5763)
    pol = M5Policy(M5Config(size="tiny", refresh=4, window=16, patch=4)).eval()

    for label, target in (
        ("direct_actuator", wo_direct),
        ("outer_pi_sp", wo_outer),
        ("mixed", wo_mixed),
        ("native_sp", b_native),
    ):
        pb = target.batch if hasattr(target, "batch") else target
        init_st = target.initial_state if hasattr(target, "initial_state") else None
        pre = _generate_blind_prehistory(
            pb, prehistory_steps=8, probe_amp=0.25, units="physical", calm=True, initial_state=init_st
        )
        end_obs = pre["handover_obs"]

        # Verify exact handover continuity on wired observations (including write-point positions!)
        recs: list[_RecordingPublicController] = []

        def _rec_factory() -> _RecordingPublicController:
            r = _RecordingPublicController(action_val=0.0)
            recs.append(r)
            return r

        res_rec = run_blind_counterfactual_suite(
            target, _rec_factory, steps=16, probe_steps=4, prehistory_steps=8, units="physical", calm=True
        )
        assert res_rec["wired"] is True, f"{label}: expected wired=True"
        real_rec, perm_rec, sa_rec = recs[0], recs[1], recs[2]
        assert float((real_rec.seen[0]["cv_prev"] - end_obs["cv_prev"]).abs().max()) == 0.0, f"{label}: cv_prev jump"
        assert float((real_rec.seen[0]["cv_value"] - end_obs["cv_value"]).abs().max()) == 0.0, f"{label}: cv_value jump"
        assert float((real_rec.seen[0]["mv_write_point_pos"] - end_obs["mv_write_point_pos"]).abs().max()) == 0.0
        assert float((perm_rec.seen[0]["cv_value"] - end_obs["cv_value"]).abs().max()) == 0.0
        assert sa_rec.clear_context_calls == 1
        assert res_rec["arms"]["standalone_archive"]["archive_discontinuous"] is True

        # Verify AIOM5PublicController runs cleanly through BOTH run_sliced_rollout and run_blind_counterfactual_suite
        ctl = AIOM5PublicController(pol, device="cpu", units="physical", require_wired_contract=True)
        r_slice = run_sliced_rollout(target, ctl, steps=16, units="physical", calm=True)
        r_blind = run_blind_counterfactual_suite(target, ctl, steps=16, probe_steps=4, prehistory_steps=8, units="physical", calm=True)
        assert r_slice["wired"] is True
        assert r_blind["equal_budget_check"]["diagnostics"]["probe_budget_cmd_tv_gap_allow_vs_uninformative"] == pytest.approx(
            0.0, abs=1e-12
        )
        _ = dumps_strict_json(r_slice, indent=0)
        _ = dumps_strict_json(r_blind, indent=0)
