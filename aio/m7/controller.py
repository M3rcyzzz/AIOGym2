"""Deploy-Only Pure-Neural Public Controller (`AIOM7PublicController`) & `AIOM7ControlV1Session`.

Constitutional guarantees:
  - `PRIVILEGED = False`, ONE unified pure-neural `M7Policy` (`base` + `grow`), 1 forward pass per tick,
    ZERO runtime model switching, ZERO formulas/PID/MPC/QP, ZERO simulator/oracle/privileged refs.
  - Step-0 bit-exact equivalence to `AIOM2Controller` on standard suites (`obs.get("mv_write_auth") is None`),
    while respecting write-point bounds & revoked write authority via `compute_public_write_auth_and_clip`
    on wired suites and `aio.control/v1`.
  - Supports `reset(spec)`, `act(obs)`, `observe_external_step(obs, issued_action)`,
    `clear_context()`, `resume(spec)`, `restart(failed_mask)`, and `last_raw_action`.
  - Natively serves `aio.control/v1` via `AIOM7ControlV1Session` (`ControlV1Session` subclass)
    and `hflash.bench.plugin` / `scripts/dev_720_diagnostic.py --plugin aio.m7.controller:load_m7_controller`.
"""
from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import torch

from aio.m2_net import (
    SLEW_COORD_CAPPED_V1,
    SLEW_COORD_NOMINAL_V2,
    check_encoded_obs_finite,
)
from aio.m4.control_v1 import ControlV1Session, parse_iso8601
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m7.model import (
    M7_ARCH_VERSION,
    M7Config,
    M7ObsTracker,
    M7Policy,
    M7State,
    extract_m7_step_features,
    load_m7_checkpoint,
    m7_model_name,
    m7_param_count,
)
from hflash.protocol.obs import Obs, PublicSpec

M7_ADAPTER_VERSION: str = "aio.m7.control_v1_session/1.0"


def _obs_shape(obs: Obs) -> tuple[bool, int, int, int, torch.device, torch.dtype]:
    ref = obs["mv_pos"]
    is_t = isinstance(ref, torch.Tensor)
    out_dev = ref.device if is_t else torch.device("cpu")
    out_dt = ref.dtype if (is_t and ref.is_floating_point()) else torch.float32
    unbatched = (ref.ndim == 1) if is_t else (np.asarray(ref).ndim == 1)
    cv_s = obs["cv_value"].shape if isinstance(obs["cv_value"], torch.Tensor) else np.asarray(obs["cv_value"]).shape
    mv_s = ref.shape if is_t else np.asarray(ref).shape
    b, c, m = (1, int(cv_s[0]), int(mv_s[0])) if unbatched else (int(cv_s[0]), int(cv_s[1]), int(mv_s[1]))
    return unbatched, b, c, m, out_dev, out_dt


class AIOM7PublicController:
    """Strict deploy-only `PublicController` wrapping `M7Policy` (`AIO M.7 OmniGrow`)."""

    PRIVILEGED: bool = False

    def __init__(
        self,
        policy: M7Policy,
        *,
        device: Optional[Union[str, torch.device]] = None,
        units: Optional[Literal["physical", "normalized"]] = "physical",
        amp: bool = True,
        stay: bool = True,
        paired: Optional[bool] = None,
        max_batch: Optional[int] = None,
        strict_finite: Optional[bool] = None,
        checkpoint_meta: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not isinstance(policy, M7Policy):
            raise TypeError(f"AIOM7PublicController accepts ONLY M7Policy, got {type(policy).__name__}")
        if units is not None and units not in ("physical", "normalized"):
            raise ValueError(f"Unsupported units={units!r}; expected 'physical', 'normalized', or None")
        self.policy = policy.eval()
        self.device = torch.device(device) if device is not None else next(self.policy.parameters()).device
        self.policy.to(self.device)
        self.cfg: M7Config = self.policy.cfg
        self.default_units: Optional[Literal["physical", "normalized"]] = units
        self.amp: bool = bool(amp) and self.device.type == "cuda"
        self.stay = bool(stay)
        self.paired_override = paired
        self.max_batch = max_batch
        self.strict_finite: bool = (self.device.type != "cuda") if strict_finite is None else bool(strict_finite)
        self.checkpoint_meta: dict[str, Any] = dict(checkpoint_meta) if checkpoint_meta is not None else {}
        self._spec: Optional[PublicSpec] = None
        self._clear_state()

    @classmethod
    def from_checkpoint(
        cls,
        path: Union[str, Path],
        *,
        device: Union[str, torch.device] = "cpu",
        units: Literal["physical", "normalized"] = "physical",
        amp: bool = True,
        stay: bool = True,
        paired: Optional[bool] = None,
    ) -> "AIOM7PublicController":
        pol, meta = load_m7_checkpoint(path, device=device)
        return cls(pol, device=device, units=units, amp=amp, stay=stay, paired=paired, checkpoint_meta=meta)

    def _clear_state(self) -> None:
        self._batch_shape: Optional[tuple[int, int, int]] = None
        self._obs_tracker: Optional[M7ObsTracker] = None
        self._m7_state: Optional[M7State] = None
        self._m7_states: list[Optional[M7State]] = []
        self._unit_needs_init: Optional[torch.Tensor] = None
        self.last_raw_action: Optional[torch.Tensor] = None

    def reset(self, spec: Optional[PublicSpec] = None) -> None:
        self._spec = spec
        self._clear_state()

    def clear_context(self, *, keep_plant_memory: bool = True) -> None:
        """Clear discontinuous short-term causal context across a standalone-archive boundary."""
        if (not keep_plant_memory) or (self._m7_state is None and not self._m7_states):
            self._clear_state()
            return
        self._obs_tracker = self._unit_needs_init = self.last_raw_action = None
        if self._m7_state is not None:
            self._m7_state = self._m7_state.clear_short_term_context(keep_plant_memory=True)
        if self._m7_states:
            self._m7_states = [
                (s.clear_short_term_context(keep_plant_memory=True) if s is not None else None)
                for s in self._m7_states
            ]

    def resume(self, spec: PublicSpec) -> None:
        prev = self._spec
        same = prev is not None and (spec.ncv, spec.nmv, spec.units, spec.paired) == (
            prev.ncv, prev.nmv, prev.units, prev.paired
        )
        if not self.stay or not same:
            self.reset(spec)
        else:
            self._spec = spec

    def restart(self, failed_mask: torch.Tensor) -> None:
        fm = failed_mask.to(device=self.device, dtype=torch.bool).reshape(-1)
        if self._batch_shape is None or fm.shape[0] != self._batch_shape[0]:
            if bool(fm.any().item()):
                self._clear_state()
            return
        self._unit_needs_init = fm.clone() if self._unit_needs_init is None else (self._unit_needs_init | fm)

    def _effective_units(self, obs: Obs) -> Optional[str]:
        if self._spec is not None and self._spec.units in ("physical", "normalized"):
            return str(self._spec.units)
        if isinstance(obs, Mapping) and obs.get("units") in ("physical", "normalized"):
            return str(obs["units"])
        return self.default_units

    def _eff_max_batch(self, B: int, C: int) -> int:
        if self.max_batch is not None:
            return max(1, int(self.max_batch))
        if self.device.type == "cuda":
            return 16 if C >= 40 else (32 if C >= 20 else 64)
        return B

    def _prepare_and_step(
        self, obs: Obs
    ) -> tuple[bool, torch.device, torch.dtype, dict[str, Any], M7ObsTracker, torch.Tensor, torch.Tensor, int]:
        unbatched, b, c, m, out_dev, out_dt = _obs_shape(obs)
        if self._batch_shape != (b, c, m):
            self._clear_state()
            self._batch_shape = (b, c, m)
        elif self._unit_needs_init is not None:
            rst = self._unit_needs_init
            if self._obs_tracker is not None:
                self._obs_tracker = self._obs_tracker.reset_rows(rst)
            if self._m7_state is not None:
                self._m7_state = M7Policy.reset_state_rows(self._m7_state, rst)
            if self._m7_states:
                eff_mb = self._eff_max_batch(b, c)
                for ci, sc in enumerate(self._m7_states):
                    if sc is not None:
                        b0 = ci * eff_mb
                        b1 = min(b0 + eff_mb, b)
                        self._m7_states[ci] = M7Policy.reset_state_rows(sc, rst[b0:b1])
            self._unit_needs_init = None

        is_paired = (
            bool(self.paired_override)
            if self.paired_override is not None
            else (bool(self._spec.paired) if self._spec is not None else True)
        )
        obs_in: Mapping[str, Any] = obs
        if not is_paired:
            obs_d = dict(obs)
            for k in ("pairing", "gain_sign", "pair_sign"):
                if obs_d.get(k) is not None:
                    v = obs_d[k]
                    obs_d[k] = torch.zeros_like(v) if isinstance(v, torch.Tensor) else np.zeros_like(np.asarray(v))
            obs_in = obs_d

        use_nom_base = getattr(self.policy.base, "slew_coord_version", SLEW_COORD_CAPPED_V1) == SLEW_COORD_NOMINAL_V2
        step_in, next_tr = extract_m7_step_features(
            obs_in,
            self._obs_tracker,
            units=self._effective_units(obs),
            use_nominal_slew_base=use_nom_base,
            use_nominal_slew_grow=self.cfg.use_nominal_slew_grow,
            device=self.device,
            dtype=torch.float32,
        )
        cv_fb = step_in["cv_f_base"]
        mv_fb = step_in["mv_f_base"]
        pair_b = step_in["pair_base"]
        cv_fr = step_in["cv_f_rich"]
        mv_fr = step_in["mv_f_rich"]
        pair_pr = step_in["pair_prior"]
        cm = step_in["cv_mask"]
        mm = step_in["mv_mask"]
        s_sign = step_in["s_sign"]
        dual_mv = step_in["dual_mv"]
        pair_is_signed = bool(step_in["pair_is_signed"])

        if self.strict_finite:
            prev_bad = (
                self._obs_tracker is not None
                and not bool(torch.isfinite(self._obs_tracker.prev_act_base).all().item())
            )
            check_encoded_obs_finite(
                obs_in, cv_fb, mv_fb, pair_b, cm, mm, s_sign, dual_mv, ignore_prev_act_cols=prev_bad
            )

        eff_mb = self._eff_max_batch(b, c)
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            if b <= eff_mb:
                out = self.policy.forward_step(
                    cv_fb, mv_fb, pair_b, cv_fr, mv_fr, pair_pr, cm, mm, s_sign, dual_mv, self._m7_state,
                    pair_is_signed=pair_is_signed,
                )
                out["_chunked_states"] = None
            else:
                n_chunks = (b + eff_mb - 1) // eff_mb
                cur_states = self._m7_states if len(self._m7_states) == n_chunks else [None] * n_chunks
                next_states: list[Optional[M7State]] = [None] * n_chunks
                mu_l, ls_l, ac_l, ap_l = [], [], [], []
                for ci in range(n_chunks):
                    b0 = ci * eff_mb
                    b1 = min(b0 + eff_mb, b)
                    oc = self.policy.forward_step(
                        cv_fb[b0:b1], mv_fb[b0:b1], pair_b[b0:b1],
                        cv_fr[b0:b1], mv_fr[b0:b1], pair_pr[b0:b1],
                        cm[b0:b1], mm[b0:b1], s_sign[b0:b1], dual_mv[b0:b1], cur_states[ci],
                        pair_is_signed=pair_is_signed,
                    )
                    next_states[ci] = oc["state"].detach()
                    mu_l.append(oc["mu_phys"])
                    ls_l.append(oc["log_std_phys"])
                    ac_l.append(oc["a_can"])
                    ap_l.append(oc["a_pub"])
                out = {
                    "mu_phys": torch.cat(mu_l, dim=0),
                    "log_std_phys": torch.cat(ls_l, dim=0),
                    "a_can": torch.cat(ac_l, dim=0),
                    "a_pub": torch.cat(ap_l, dim=0),
                    "state": None,
                    "_chunked_states": next_states,
                }
        return unbatched, out_dev, out_dt, out, next_tr, mm, s_sign, eff_mb

    def _commit_state(self, out: dict[str, Any], next_tr: M7ObsTracker) -> None:
        self._obs_tracker = next_tr
        if out.get("_chunked_states") is not None:
            self._m7_states = out["_chunked_states"]
            self._m7_state = None
        else:
            self._m7_state = out["state"].detach()
            self._m7_states = []

    @torch.no_grad()
    def act(self, obs: Obs) -> torch.Tensor:
        unbatched, out_dev, out_dt, out, next_tr, mm, s_sign, _ = self._prepare_and_step(obs)
        # Exact bit-parity with AIOM2Controller when standard unwired obs (no mv_write_auth);
        # immediate write-authority gating & write-point bound clipping on wired / v1 suites.
        a_pub = torch.tanh(out["mu_phys"].float()) * mm * s_sign
        if obs.get("mv_write_auth") is not None:
            a_raw = torch.nan_to_num(a_pub, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
            write_auth_mask, clipped_req = compute_public_write_auth_and_clip(
                obs, a_raw, device=self.device, unbatched=unbatched, use_fp64=True
            )
            a_auth = a_raw * write_auth_mask.to(a_raw.dtype)
            self._commit_state(out, next_tr.with_prev_act(clipped_req))
            self.last_raw_action = (a_auth[0] if unbatched else a_auth).detach().to(device=out_dev, dtype=out_dt)
            res = clipped_req[0] if unbatched else clipped_req
            return res.to(device=out_dev, dtype=out_dt)

        self._commit_state(out, next_tr.with_prev_act(a_pub))
        self.last_raw_action = (a_pub[0] if unbatched else a_pub).detach().to(device=out_dev, dtype=out_dt)
        res = a_pub[0] if unbatched else a_pub
        return res.to(device=out_dev, dtype=out_dt) if (res.device != out_dev or res.dtype != out_dt) else res.clone()

    @torch.no_grad()
    def observe_external_step(self, obs: Obs, issued_action: torch.Tensor) -> None:
        unbatched, _, _, out, next_tr, _, _, _ = self._prepare_and_step(obs)
        a_ext = (
            issued_action.to(self.device, torch.float32)
            if isinstance(issued_action, torch.Tensor)
            else torch.as_tensor(np.asarray(issued_action), device=self.device, dtype=torch.float32)
        )
        if unbatched and a_ext.ndim == 1:
            a_ext = a_ext.unsqueeze(0)
        if obs.get("mv_write_auth") is not None:
            _, clipped_ext = compute_public_write_auth_and_clip(
                obs, a_ext, device=self.device, unbatched=unbatched, use_fp64=True
            )
        else:
            clipped_ext = a_ext.clamp(-1.0, 1.0)
        self._commit_state(out, next_tr.with_prev_act(clipped_ext))
        self.last_raw_action = None


# ==============================================================================
# aio.control/v1 Session Subclass (`AIOM7ControlV1Session`)
# ==============================================================================
class _M7ControlV1Bridge:
    """Pure-neural `M7Policy.forward_step` callback invoked by `ControlV1Session` (`policy_output_kind='v1_move'`)."""

    def __init__(self, policy_net: M7Policy, *, device: Optional[Union[str, torch.device]] = None) -> None:
        if not isinstance(policy_net, M7Policy):
            raise TypeError(f"AIOM7ControlV1Session requires M7Policy, got {type(policy_net).__name__}")
        self.policy = policy_net.eval()
        self.device = torch.device(device) if device is not None else next(self.policy.parameters()).device
        self.policy.to(self.device)
        self._session: Optional[ControlV1Session] = None
        self._obs_tracker: Optional[M7ObsTracker] = None
        self._m7_state: Optional[M7State] = None
        self._encoded_ticks: int = 0

    def bind_session(self, session: ControlV1Session) -> None:
        self._session = session

    def reset(self) -> None:
        self._obs_tracker = self._m7_state = None
        self._encoded_ticks = 0

    @staticmethod
    def _ff(v: Any) -> Optional[float]:
        if isinstance(v, bool) or v is None:
            return None
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return f if math.isfinite(f) else None

    def _step_tick(
        self,
        s: ControlV1Session,
        t_k: datetime,
        row_k: Sequence[Sequence[float]],
        live_mvs: Optional[Mapping[str, Mapping[str, Any]]],
    ) -> torch.Tensor:
        snap = s._causal_snapshot(t_k)
        nc_cv, nc, nm = len(s._cv_ids), len(s._cv_ids) + len(s._dv_ids), len(s._mv_ids)
        dev, f64 = self.device, torch.float64
        z_cv = lambda: torch.zeros((1, nc), device=dev, dtype=f64)  # noqa: E731
        o_cv = lambda: torch.ones((1, nc), device=dev, dtype=f64)  # noqa: E731
        cv_val, cv_tgt, cv_lo, cv_hi, cv_tol, cv_band = z_cv(), z_cv(), z_cv(), o_cv(), o_cv(), o_cv()
        cv_known, cv_age, cv_trk, cv_zon, cv_dv, cv_prio = z_cv(), z_cv(), z_cv(), z_cv(), z_cv(), o_cv()

        def _fresh(key: str, ma: float) -> tuple[Optional[float], float]:
            rec = snap.get(key)
            if rec is None:
                return None, 0.0
            ok, age, _ = s._is_good_fresh(rec, t_k, ma)
            return (self._ff(rec.value) if ok else None), max(0.0, float(age))

        for i, cid in enumerate(s._cv_ids):
            cs = s.cv_specs[cid]
            ma, rng = float(cs.get("max_age_s", s.default_max_age_s)), (cs.get("range") or [0.0, 100.0])
            r_lo, r_hi = float(rng[0]), float(rng[1])
            pv, age = _fresh(f"{cid}.pv", ma)
            if pv is not None:
                cv_val[0, i], cv_known[0, i] = pv, 1.0
            cv_age[0, i] = age
            z_spec = cs.get("zone")
            if isinstance(z_spec, Mapping) or snap.get(f"{cid}.zone_low") is not None or snap.get(f"{cid}.zone_high") is not None:
                cv_zon[0, i] = 1.0
                zl, zh = (self._ff(z_spec.get("low")), self._ff(z_spec.get("high"))) if isinstance(z_spec, Mapping) else (None, None)
                zl_r, _ = _fresh(f"{cid}.zone_low", ma)
                zh_r, _ = _fresh(f"{cid}.zone_high", ma)
                lo_f = zl_r if zl_r is not None else (zl if zl is not None else r_lo)
                hi_f = zh_r if zh_r is not None else (zh if zh is not None else r_hi)
                ref_v = 0.5 * (lo_f + hi_f)
                tol_def = max(1e-6, 0.05 * max(1e-6, abs(hi_f - lo_f)))
            else:
                cv_trk[0, i] = 1.0
                lims = cs.get("limits") or {}
                lo_c, hi_c = self._ff(lims.get("low")), self._ff(lims.get("high"))
                lo_f, hi_f = (lo_c if lo_c is not None else r_lo), (hi_c if hi_c is not None else r_hi)
                tv_r, _ = _fresh(f"{cid}.target", ma)
                tv_s = self._ff(cs.get("target"))
                ref_v = tv_r if tv_r is not None else (tv_s if tv_s is not None else 0.5 * (lo_f + hi_f))
                tol_def = max(1e-6, 0.05 * max(1e-6, r_hi - r_lo))
            tol_c = self._ff(cs.get("tolerance"))
            tol_v = tol_c if (tol_c is not None and tol_c > 0.0) else tol_def
            cv_lo[0, i], cv_hi[0, i], cv_tgt[0, i], cv_tol[0, i], cv_band[0, i] = lo_f, hi_f, ref_v, max(1e-9, tol_v), max(1e-9, tol_v)
            cv_prio[0, i] = max(0.0, float(cs.get("priority", 1.0)))

        for off, did in enumerate(s._dv_ids):
            idx, ds = nc_cv + off, s.dv_specs[did]
            ma, rng = float(ds.get("max_age_s", s.default_max_age_s)), (ds.get("range") or [0.0, 100.0])
            r_lo, r_hi = float(rng[0]), float(rng[1])
            half = max(1e-9, 0.5 * (r_hi - r_lo))
            cv_dv[0, idx], cv_lo[0, idx], cv_hi[0, idx], cv_tgt[0, idx], cv_band[0, idx], cv_tol[0, idx], cv_prio[0, idx] = (
                1.0, r_lo, r_hi, 0.5 * (r_lo + r_hi), half, 0.02 * half, 0.0
            )
            dv, age = _fresh(f"{did}.pv", ma)
            if dv is not None:
                cv_val[0, idx], cv_known[0, idx], cv_age[0, idx] = dv, 1.0, age

        z_mv = lambda: torch.zeros((1, nm), device=dev, dtype=f64)  # noqa: E731
        mv_pos, mv_lo, mv_hi = z_mv(), z_mv(), torch.ones((1, nm), device=dev, dtype=f64)
        mv_slew, mv_slew_nom = z_mv(), z_mv()
        mv_ach, mv_ach_ok, mv_sat = z_mv(), z_mv(), z_mv()
        mv_conf, mv_auth, mv_win, mv_req = (
            torch.ones((1, nm), device=dev, dtype=f64),
            torch.ones((1, nm), device=dev, dtype=f64),
            torch.ones((1, nm), device=dev, dtype=f64),
            z_mv(),
        )
        for j, mid in enumerate(s._mv_ids):
            ms, pcap, rm = s.mv_specs[mid], s._mv_port_caps[mid], row_k[nc + j]
            rng, nom_step = (ms.get("range") or [0.0, 100.0]), max(1e-9, float(s._mv_channels[mid].step))
            mv_req[0, j] = max(-1.0, min(1.0, float(rm[3])))
            if live_mvs is not None and mid in live_mvs:
                st = live_mvs[mid]
                lo_v = float(st["low"]) if st["low"] is not None else float(rng[0])
                hi_v = float(st["high"]) if st["high"] is not None else float(rng[1])
                obs_base = st.get("applied_base", st["base"])
                base_v, conf_ok, act_v = (
                    (float(obs_base) if obs_base is not None else 0.0),
                    bool(st.get("confirmed", True)),
                    st.get("actual"),
                )
                has_base = obs_base is not None
                mv_auth[0, j] = 1.0 if st.get("reason") is None else 0.0
                mv_win[0, j] = 1.0 if (bool(st.get("write_window_open", True)) and not bool(st.get("in_flight_busy", False))) else 0.0
            else:
                ma, lims = float(ms.get("max_age_s", s.default_max_age_s)), (ms.get("limits") or {})
                lo_v = float(lims["low"]) if lims.get("low") is not None else float(rng[0])
                hi_v = float(lims["high"]) if lims.get("high") is not None else float(rng[1])
                fv_app, _ = _fresh(f"{mid}.applied", ma)
                base_v, has_base, conf_ok = (fv_app if fv_app is not None else 0.0), (fv_app is not None), (float(rm[7]) > 0.5)
                act_v = _fresh(f"{mid}.actual", ma)[0] if bool(pcap["gap_subtractable"]) else None
            if bool(pcap["gap_subtractable"]) and act_v is not None and has_base:
                ach_v, ach_ok_f = float(act_v) * float(pcap["actual_to_cmd_scale"]), 1.0
            else:
                ach_v, ach_ok_f = base_v, 0.0
            mv_pos[0, j], mv_lo[0, j], mv_hi[0, j] = base_v, lo_v, hi_v
            mv_slew_nom[0, j], mv_slew[0, j] = nom_step, min(nom_step, max(0.0, hi_v - lo_v))
            mv_ach[0, j], mv_ach_ok[0, j], mv_sat[0, j], mv_conf[0, j] = (
                ach_v, ach_ok_f, (float(rm[6]) if ach_ok_f > 0.5 else 0.0), (1.0 if conf_ok else 0.0)
            )

        pair_sign = s._causal_prior(t_k).to(dev, f64).unsqueeze(0)[..., 1]
        obs_dict = {
            "cv_value": cv_val, "cv_target": cv_tgt, "cv_lo": cv_lo, "cv_hi": cv_hi, "cv_band": cv_band, "cv_tol": cv_tol,
            "cv_mask": o_cv(), "cv_is_tracked": cv_trk, "cv_is_zone": cv_zon, "cv_is_dv": cv_dv, "cv_known": cv_known,
            "cv_age": cv_age, "cv_priority": cv_prio, "mv_pos": mv_pos, "mv_lo": mv_lo, "mv_hi": mv_hi, "mv_slew": mv_slew,
            "mv_slew_nom": mv_slew_nom, "mv_mask": torch.ones((1, nm), device=dev, dtype=f64), "mv_achieved": mv_ach,
            "mv_ach_known": mv_ach_ok, "mv_sat": mv_sat, "mv_confirmed": mv_conf, "mv_write_auth": mv_auth,
            "mv_write_window_open": mv_win, "pairing": (pair_sign.abs() > 0.5).to(f64),
            "pair_sign": pair_sign, "gain_sign": z_mv(), "dt": torch.tensor([s.period_s], device=dev, dtype=f64),
        }
        tr_in = self._obs_tracker.with_prev_act(mv_req) if self._obs_tracker is not None else None
        use_nom_base = getattr(self.policy.base, "slew_coord_version", SLEW_COORD_CAPPED_V1) == SLEW_COORD_NOMINAL_V2
        step_in, next_tr = extract_m7_step_features(
            obs_dict, tr_in, units="physical",
            use_nominal_slew_base=use_nom_base,
            use_nominal_slew_grow=self.policy.cfg.use_nominal_slew_grow,
            device=dev,
        )
        out = self.policy.forward_step(
            step_in["cv_f_base"], step_in["mv_f_base"], step_in["pair_base"],
            step_in["cv_f_rich"], step_in["mv_f_rich"], step_in["pair_prior"],
            step_in["cv_mask"], step_in["mv_mask"], step_in["s_sign"], step_in["dual_mv"],
            self._m7_state, pair_is_signed=bool(step_in["pair_is_signed"]),
        )
        self._obs_tracker = next_tr.with_prev_act(mv_req)
        self._m7_state = out["state"].detach()
        return out["a_pub"][0]

    @torch.no_grad()
    def __call__(
        self, history_rows: list[list[list[float]]], spec_enc: list[list[float]], as_of: datetime
    ) -> list[float]:
        _ = (spec_enc, as_of)
        s = self._session
        if s is None:
            raise RuntimeError("_M7ControlV1Bridge is not bound to an AIOM7ControlV1Session")
        n_hist = len(s._history_timestamps)
        if self._encoded_ticks > n_hist:
            self.reset()
        a_last: Optional[torch.Tensor] = None
        while self._encoded_ticks < n_hist:
            idx = self._encoded_ticks
            a_last = self._step_tick(
                s, s._history_timestamps[idx], history_rows[idx], s._last_mv_states if idx == n_hist - 1 else None
            )
            self._encoded_ticks += 1
        if a_last is None:
            return [0.0] * len(s._mv_ids)
        a_vec = torch.nan_to_num(a_last, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        moves: list[float] = []
        for j, mid in enumerate(s._mv_ids):
            st = s._last_mv_states.get(mid)
            if st is None or st["reason"] is not None or not bool(st.get("write_window_open", True)) or bool(st.get("in_flight_busy", False)):
                moves.append(0.0)
                continue
            nom = float(s._mv_channels[mid].step)
            eff = min(nom, max(0.0, float(st["high"]) - float(st["low"]))) if (st["low"] is not None and st["high"] is not None) else nom
            raw_d = float(a_vec[j].item()) * eff
            up, dn = float(st["up_avail"]), float(st["down_avail"])
            moves.append(
                (min(1.0, raw_d / up) if up > 1e-12 else 0.0)
                if raw_d > 0.0
                else ((max(-1.0, raw_d / dn) if dn > 1e-12 else 0.0) if raw_d < 0.0 else 0.0)
            )
        return moves


class AIOM7ControlV1Session(ControlV1Session):
    """Thin `ControlV1Session` subclass natively serving `aio.control/v1` with `M7Policy`."""

    PRIVILEGED: bool = False

    def __init__(
        self,
        point_table: Mapping[str, Any],
        *,
        policy: M7Policy,
        device: Optional[Union[str, torch.device]] = None,
        model_name_str: Optional[str] = None,
        decision_mode: str = "shadow",
        allow_independent_mv: bool = True,
    ) -> None:
        bridge = _M7ControlV1Bridge(policy, device=device)
        self._m7_bridge = bridge
        self.m7_policy = bridge.policy
        self.device = bridge.device
        self.cfg = bridge.policy.cfg
        super().__init__(
            point_table,
            policy=bridge,
            model_name_str=model_name_str or m7_model_name(bridge.policy),
            decision_mode=decision_mode,
            allow_independent_mv=allow_independent_mv,
            policy_output_kind="v1_move",
            deadband=0.0,
            refresh_every=1,
        )
        bridge.bind_session(self)

    @classmethod
    def from_checkpoint(
        cls,
        point_table: Mapping[str, Any],
        path: Union[str, Path],
        *,
        device: Union[str, torch.device] = "cpu",
        model_name_str: Optional[str] = None,
        decision_mode: str = "shadow",
        allow_independent_mv: bool = True,
    ) -> "AIOM7ControlV1Session":
        pol, meta = load_m7_checkpoint(path, device=device)
        return cls(
            point_table,
            policy=pol,
            device=device,
            model_name_str=model_name_str or str(meta.get("model_name") or m7_model_name(pol)),
            decision_mode=decision_mode,
            allow_independent_mv=allow_independent_mv,
        )

    def clear_context(self) -> None:
        super().clear_context()
        self._m7_bridge.reset()

    def reset(self) -> None:
        self.clear_context()

    def suggest(
        self,
        as_of: str | datetime,
        *,
        decision_id: Optional[str] = None,
        decision_timestamps: Optional[Sequence[str | datetime]] = None,
    ) -> dict[str, Any]:
        t_now = parse_iso8601(as_of)
        out = super().suggest(as_of, decision_id=decision_id, decision_timestamps=decision_timestamps)
        out["adapter_version"] = M7_ADAPTER_VERSION
        out["input_transform_version"] = M7_ARCH_VERSION
        if t_now in self._cached_decisions:
            self._cached_decisions[t_now]["adapter_version"] = M7_ADAPTER_VERSION
            self._cached_decisions[t_now]["input_transform_version"] = M7_ARCH_VERSION
        return out


def load_m7_controller(
    arg: Optional[Union[str, Path]] = None,
    *,
    device: str = "cpu",
    units: Literal["physical", "normalized"] = "physical",
    stay: bool = True,
    paired: Optional[bool] = None,
) -> tuple[AIOM7PublicController, dict[str, Any]]:
    """Plugin factory for `hflash.bench.plugin:build_controller` & `scripts/dev_720_diagnostic.py --plugin`."""
    if not arg:
        raise ValueError("aio.m7.controller:load_m7_controller requires --arg/--plugin-arg PATH to an M.7 checkpoint")
    p = Path(arg).expanduser()
    ctl = AIOM7PublicController.from_checkpoint(p, device=device, units=units, stay=stay, paired=paired)
    return ctl, {
        "name": m7_model_name(ctl.policy),
        "class": type(ctl).__name__,
        "path": str(p),
        "params": m7_param_count(ctl.policy),
        "privileged": False,
        "config": ctl.cfg.to_dict(),
        "arch": M7_ARCH_VERSION,
        "checkpoint_step": ctl.checkpoint_meta.get("checkpoint_step"),
    }


policy = load_m7_controller

__all__ = [
    "AIOM7ControlV1Session",
    "AIOM7PublicController",
    "M7_ADAPTER_VERSION",
    "load_m7_controller",
    "policy",
]
