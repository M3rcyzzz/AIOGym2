"""Deploy-Only Pure-Neural Public Controller (`AIOM6PublicController`) & `AIOM6ControlV1Session`.

Constitutional guarantees:
  - `PRIVILEGED = False`, 100% pure neural `M6Policy` with ZERO aux heads, ZERO critic,
    ZERO formulas, and ZERO references to simulator batches, states, or oracles.
  - Supports `reset(spec)`, `act(obs)`, `observe_external_step(obs, issued_action)`,
    `clear_context()`, `resume(spec)`, `restart(failed_mask)`, and `last_raw_action`.
  - Uses `compute_public_write_auth_and_clip(..., use_fp64=True)` for exact wired/unwired safety.
  - Natively serves `aio.control/v1` via `AIOM6ControlV1Session` (`ControlV1Session` subclass).
"""
from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import torch

from aio.m4.control_v1 import ControlV1Session, parse_iso8601
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m6.model import (
    BOX_V2_MAX_DELTA,
    CLEAN_OBS_VERSIONS,
    FORBIDDEN_DEPLOY_KEY_FRAGMENTS,
    M6_ARCH_VERSION,
    M6Config,
    M6ObsTracker,
    M6Policy,
    M6State,
    _assert_clean_m6_state_dict,
    box_v2_to_slew_action,
    clip_delta_box_to_bounds,
    extract_m6_step_features,
    load_deploy_checkpoint,
    m6_model_name,
    m6_param_count,
    resolve_mv_wp_dir_known,
    slew_action_to_box_v2,
)
from hflash.protocol.obs import Obs, PublicSpec

M6_ADAPTER_VERSION: str = "aio.m6.control_v1_session/1.0"
_M7_DEEP_ARCH_ALIASES: frozenset[str] = frozenset(
    {
        "aio.m7.deep_policy/1.0",
        "m7_deep",
        "m7-deep",
    }
)
_M7_DEEP_CFG_UNIQUE_KEYS: frozenset[str] = frozenset(
    {
        "k_rev",
        "haar_min_width",
        "rev_lags",
        "skip_cv_tail",
        "n_readout_iters",
    }
)
_DEPLOY_STATE_DICT_KEYS: tuple[str, ...] = (
    "state_dict",
    "policy_state_dict",
    "model_state_dict",
    "model",
    "policy_ema",
    "policy",
)


def is_m7_deep_checkpoint_payload(raw: Mapping[str, Any]) -> bool:
    """Return True iff `raw` is a serialized `M7DeepPolicy` checkpoint payload."""
    arch_raw = str(raw.get("arch") or "").strip().lower()
    if arch_raw in _M7_DEEP_ARCH_ALIASES or arch_raw.startswith("aio.m7.deep_policy"):
        return True
    if arch_raw:
        return False
    if isinstance(raw.get("m7_deep_cfg"), Mapping):
        return True
    cfg_raw = raw.get("config")
    if isinstance(cfg_raw, Mapping) and any(k in cfg_raw for k in _M7_DEEP_CFG_UNIQUE_KEYS):
        return True
    return False


def _is_m7_deep_policy(policy: M6Policy) -> bool:
    return any(
        cls.__name__ == "M7DeepPolicy" and getattr(cls, "__module__", "") == "aio.m7.deep_policy"
        for cls in type(policy).__mro__
    )


def _policy_model_name(policy: M6Policy) -> str:
    if _is_m7_deep_policy(policy):
        from aio.m7.deep_policy import m7_deep_model_name

        return m7_deep_model_name(policy)  # type: ignore[arg-type]
    return m6_model_name(policy.cfg)


def _policy_arch_version(policy: M6Policy) -> str:
    if _is_m7_deep_policy(policy):
        from aio.m7.deep_policy import M7_DEEP_ARCH_VERSION

        return M7_DEEP_ARCH_VERSION
    return M6_ARCH_VERSION


def _extract_deploy_state_dict(raw: Mapping[str, Any], ckpt_path: Path) -> Mapping[str, Any]:
    for key in _DEPLOY_STATE_DICT_KEYS:
        val = raw.get(key)
        if isinstance(val, Mapping) and val:
            return val
    raise ValueError(
        f"Checkpoint {ckpt_path} missing required state_dict mapping "
        f"(expected one of {_DEPLOY_STATE_DICT_KEYS})"
    )


def load_m6_or_m7_deep_checkpoint(
    path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    *,
    weights_only: bool = True,
) -> tuple[M6Policy, dict[str, Any]]:
    """Auto-detect and load an `M6Policy` or `M7DeepPolicy` deploy checkpoint (`weights_only=True`)."""
    if not weights_only:
        raise ValueError("Deploy checkpoint loading requires weights_only=True")
    ckpt_path = Path(path).expanduser()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Deploy checkpoint not found: {ckpt_path}")
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected Mapping checkpoint in {ckpt_path}, got {type(raw).__name__}")
    for top_k in raw:
        if any(
            frag in str(top_k).lower()
            for frag in (*FORBIDDEN_DEPLOY_KEY_FRAGMENTS, "optimizer", "wrapper", "ema_state")
        ):
            raise ValueError(f"Checkpoint {ckpt_path} contains forbidden training-only section {top_k!r}")

    if is_m7_deep_checkpoint_payload(raw):
        from aio.m7.deep_policy import (
            M7_DEEP_ARCH_VERSION,
            M7DeepConfig,
            M7DeepPolicy,
            m7_deep_model_name,
            m7_deep_param_count,
        )

        cfg_raw = raw.get("m7_deep_cfg")
        if not isinstance(cfg_raw, Mapping):
            cfg_raw = raw.get("config")
        if not isinstance(cfg_raw, Mapping):
            raise ValueError(
                f"M.7-Deep checkpoint {ckpt_path} missing required 'm7_deep_cfg' or 'config' mapping"
            )
        sd_raw = _extract_deploy_state_dict(raw, ckpt_path)
        cfg = M7DeepConfig.from_dict(cfg_raw)
        pol = M7DeepPolicy(cfg)
        pol.load_state_dict(_assert_clean_m6_state_dict(sd_raw), strict=True)
        pol.to(torch.device(device)).eval()
        step_val = raw.get("checkpoint_step")
        if step_val is None:
            step_val = raw.get("step")
        return pol, {
            "arch": M7_DEEP_ARCH_VERSION,
            "raw_arch": str(raw.get("arch") or M7_DEEP_ARCH_VERSION),
            "model_name": str(raw.get("model_name") or m7_deep_model_name(pol)),
            "params": int(raw.get("params") or m7_deep_param_count(pol)),
            "checkpoint_step": step_val,
            "config": cfg.to_dict(),
            "path": str(ckpt_path),
        }

    arch_raw = str(raw.get("arch") or "").strip()
    if arch_raw and arch_raw != M6_ARCH_VERSION:
        raise ValueError(
            f"Checkpoint {ckpt_path} has unsupported arch={arch_raw!r} for M.6/M.7-Deep loader"
        )
    return load_deploy_checkpoint(ckpt_path, device=device)
_CPU_NUMPY_DTYPES: tuple[torch.dtype, ...] = (
    torch.float32,
    torch.float64,
    torch.float16,
    torch.int64,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
    torch.bool,
)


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


class AIOM6PublicController:
    """Strict deploy-only `PublicController` wrapping `M6Policy`."""

    PRIVILEGED: bool = False

    def __init__(
        self,
        policy: M6Policy,
        *,
        device: Optional[Union[str, torch.device]] = None,
        units: Literal["physical", "normalized"] = "physical",
        stay: bool = True,
        paired: Optional[bool] = None,
        compact_ms: bool = True,
        delegate_unknown_dir_to_hold: bool = False,
        amp: bool = False,
        use_cuda_graph: bool = False,
        cuda_graph_max_cache: Optional[int] = None,
        cuda_graph_backend: Optional[str] = None,
        checkpoint_meta: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not isinstance(policy, M6Policy):
            raise TypeError(f"AIOM6PublicController accepts ONLY M6Policy, got {type(policy).__name__}")
        if units not in ("physical", "normalized"):
            raise ValueError(f"Unsupported units={units!r}; expected 'physical' or 'normalized'")
        self.policy = policy.eval()
        self.device = torch.device(device) if device is not None else next(self.policy.parameters()).device
        self.policy.to(self.device)
        self.cfg: M6Config = self.policy.cfg
        self.default_units: Literal["physical", "normalized"] = units
        self.stay, self.paired_override = bool(stay), paired
        self.compact_ms: bool = bool(compact_ms)
        self.delegate_unknown_dir_to_hold: bool = bool(delegate_unknown_dir_to_hold)
        self.amp: bool = bool(amp) and self.device.type == "cuda"
        self.use_cuda_graph: bool = bool(use_cuda_graph)
        self._cuda_graph_max_cache: Optional[int] = (
            max(1, int(cuda_graph_max_cache)) if cuda_graph_max_cache is not None else None
        )
        self._cuda_graph_backend: Optional[str] = (
            str(cuda_graph_backend) if cuda_graph_backend is not None else None
        )
        self._cg_stepper: Optional[Any] = None
        self._cg_step_active: bool = False
        self._cg_failed_shapes: set[tuple[int, int, int]] = set()
        self.checkpoint_meta: dict[str, Any] = dict(checkpoint_meta) if checkpoint_meta is not None else {}
        self._spec: Optional[PublicSpec] = None
        self._init_cuda_graph_stepper()
        self._clear_state()

    def _init_cuda_graph_stepper(self) -> None:
        """Optionally initialize a zero-sync CUDA-Graph stepper for GPU batched eval (auto-fallback to eager)."""
        self._cg_stepper = None
        if not self.use_cuda_graph:
            return
        is_cuda_ready = self.device.type == "cuda" and torch.cuda.is_available()
        if (not is_cuda_ready) and (self._cuda_graph_backend is None):
            return
        is_m7_deep = _is_m7_deep_policy(self.policy)
        is_m6_gapless = (
            (not is_m7_deep)
            and getattr(self.cfg, "edge_pipe_mode", "gapless") == "gapless"
            and getattr(self.policy, "edge_pipe_bridge", None) is None
        )
        if not (is_m7_deep or is_m6_gapless):
            return
        try:
            from aio.m6.step_fastpath import CUDAGraphM6Stepper, CUDAGraphM7DeepStepper

            ac_dt: Optional[torch.dtype] = torch.bfloat16 if (self.amp and is_cuda_ready) else None

            if self._cuda_graph_max_cache is not None:
                cache_sz = self._cuda_graph_max_cache
            elif is_cuda_ready:
                try:
                    gpu_gib = float(torch.cuda.get_device_properties(self.device).total_memory) / float(1024**3)
                except Exception:
                    gpu_gib = 16.0
                cache_sz = (1 if gpu_gib <= 24.0 else 4) if is_m7_deep else (2 if gpu_gib <= 24.0 else 6)
            else:
                cache_sz = 2

            eff_backend: Any = self._cuda_graph_backend if self._cuda_graph_backend is not None else "auto"
            if is_m7_deep:
                self._cg_stepper = CUDAGraphM7DeepStepper(
                    self.policy,  # type: ignore[arg-type]
                    max_cache_size=cache_sz,
                    backend=eff_backend,
                    autocast_dtype=ac_dt,
                )
            else:
                self._cg_stepper = CUDAGraphM6Stepper(
                    self.policy,
                    max_cache_size=cache_sz,
                    backend=eff_backend,
                    autocast_dtype=ac_dt,
                )
        except Exception:
            self._cg_stepper = None

    def release_cuda_graphs(self) -> None:
        """Release cached CUDA graphs cleanly (e.g. after training-loop DEV eval)."""
        had_cuda_res = (self._cg_stepper is not None) and self.device.type == "cuda"
        if self._cg_stepper is not None:
            self._cg_stepper.invalidate_cache()
            self._cg_stepper = None
        self._m6_state = None
        self._cg_step_active = False
        self._cg_failed_shapes.clear()
        if had_cuda_res and torch.cuda.is_available():
            torch.cuda.empty_cache()

    @classmethod
    def from_checkpoint(
        cls, path: Union[str, Path], *, device: Union[str, torch.device] = "cpu",
        units: Literal["physical", "normalized"] = "physical", stay: bool = True, paired: Optional[bool] = None,
        compact_ms: bool = True, delegate_unknown_dir_to_hold: bool = False,
        amp: bool = False, use_cuda_graph: bool = False,
        cuda_graph_max_cache: Optional[int] = None, cuda_graph_backend: Optional[str] = None,
        weights_only: bool = True,
    ) -> "AIOM6PublicController":
        pol, meta = load_m6_or_m7_deep_checkpoint(path, device=device, weights_only=weights_only)
        return cls(
            pol, device=device, units=units, stay=stay, paired=paired,
            compact_ms=compact_ms, delegate_unknown_dir_to_hold=delegate_unknown_dir_to_hold,
            amp=amp, use_cuda_graph=use_cuda_graph,
            cuda_graph_max_cache=cuda_graph_max_cache, cuda_graph_backend=cuda_graph_backend,
            checkpoint_meta=meta,
        )

    def _clear_state(self) -> None:
        self._batch_shape: Optional[tuple[int, int, int]] = None
        self._obs_tracker: Optional[M6ObsTracker] = None
        self._m6_state: Optional[M6State] = None
        self._unit_needs_init: Optional[torch.Tensor] = None
        self._episode_compact_ms: Optional[bool] = None
        self._cg_step_active = False
        self.last_raw_action: Optional[torch.Tensor] = None
        if self._cg_stepper is not None:
            self._cg_stepper.reset()
        self._cov_unit_active: Optional[torch.Tensor] = None
        self._cov_unit_taken: Optional[torch.Tensor] = None
        self._cov_unit_known: Optional[torch.Tensor] = None
        self._cov_unit_issuable: Optional[torch.Tensor] = None
        self._cov_unit_issuable_taken: Optional[torch.Tensor] = None
        self._cov_tick_pairs: list[torch.Tensor] = []
        self._cov_tick_issuable_pairs: list[torch.Tensor] = []
        self._cov_ticks: int = 0

    def get_takeover_coverage_stats(self, *, whole_plant_cost: Optional[float] = None) -> dict[str, Any]:
        """Return exact per-tick & per-unit takeover coverage stats using canonical telemetry keys.

        Reports both assignment fraction (`takeover_mv_coverage_pct`) and issuable-opportunity
        coverage (`issuable_opportunity_coverage_pct`, computed strictly over the intersection
        `active & mv_write_auth & mv_issue_eligible`, falling back cleanly to `active & mv_write_auth`
        when `mv_issue_eligible` is absent, never using non-zero action count as a proxy).

        When `delegate_unknown_dir_to_hold=True`, channels with unconfirmed direction output exact
        `0.0` (hold write-point `du=0`: holds actuator position constant on `direct_actuator` ports
        and holds setpoint on `outer_pi_sp`/`built_in_sp` ports so the inner PI continues regulating).
        """
        cost_val = (
            float(whole_plant_cost)
            if (whole_plant_cost is not None and math.isfinite(float(whole_plant_cost)))
            else None
        )
        if self._cov_ticks <= 0 or self._cov_unit_active is None or self._cov_unit_taken is None or self._cov_unit_known is None:
            return {
                "delegate_unknown_dir_to_hold": bool(self.delegate_unknown_dir_to_hold),
                "ticks": 0,
                "n_units": 0,
                "active_mv_ticks": 0,
                "taken_mv_ticks": 0,
                "delegated_mv_ticks": 0,
                "known_dir_mv_ticks": 0,
                "issuable_opportunity_ticks": 0,
                "issuable_taken_ticks": 0,
                "takeover_mv_coverage_pct": 0.0,
                "issuable_opportunity_coverage_pct": 0.0,
                "takeover_unit_full_pct": 0.0,
                "takeover_unit_partial_pct": 0.0,
                "takeover_unit_zero_pct": 0.0,
                "whole_plant_cost": cost_val,
                "per_unit_mv_coverage_pct": [],
                "per_tick_mv_coverage_pct": [],
                "per_unit_issuable_opportunity_coverage_pct": [],
                "per_tick_issuable_opportunity_coverage_pct": [],
                "per_unit_issuable_opportunity_ticks": [],
                "per_unit_issuable_taken_ticks": [],
            }
        u_act = self._cov_unit_active.detach().cpu().tolist()
        u_taken = self._cov_unit_taken.detach().cpu().tolist()
        u_known = self._cov_unit_known.detach().cpu().tolist()
        u_iss = (
            self._cov_unit_issuable.detach().cpu().tolist()
            if self._cov_unit_issuable is not None
            else [0] * len(u_act)
        )
        u_iss_taken = (
            self._cov_unit_issuable_taken.detach().cpu().tolist()
            if self._cov_unit_issuable_taken is not None
            else [0] * len(u_act)
        )
        tick_pairs = torch.stack(self._cov_tick_pairs, dim=0).detach().cpu().tolist() if self._cov_tick_pairs else []
        tick_iss_pairs = (
            torch.stack(self._cov_tick_issuable_pairs, dim=0).detach().cpu().tolist()
            if self._cov_tick_issuable_pairs
            else []
        )

        active_tot = int(sum(u_act))
        taken_tot = int(sum(u_taken))
        known_tot = int(sum(u_known))
        iss_tot = int(sum(u_iss))
        iss_taken_tot = int(sum(u_iss_taken))
        deleg_tot = max(0, active_tot - taken_tot)
        mv_cov_pct = (100.0 * float(taken_tot) / float(active_tot)) if active_tot > 0 else 0.0
        iss_cov_pct = (100.0 * float(iss_taken_tot) / float(iss_tot)) if iss_tot > 0 else 0.0

        n_valid = sum(1 for a in u_act if int(a) > 0)
        n_full = sum(1 for a, t in zip(u_act, u_taken) if int(a) > 0 and int(t) == int(a))
        n_zero = sum(1 for a, t in zip(u_act, u_taken) if int(a) > 0 and int(t) == 0)
        n_partial = max(0, n_valid - n_full - n_zero)
        unit_full_pct = (100.0 * float(n_full) / float(n_valid)) if n_valid > 0 else 0.0
        unit_partial_pct = (100.0 * float(n_partial) / float(n_valid)) if n_valid > 0 else 0.0
        unit_zero_pct = (100.0 * float(n_zero) / float(n_valid)) if n_valid > 0 else 0.0

        per_unit_pct = [
            round(100.0 * float(t) / float(a), 4) if int(a) > 0 else 0.0
            for a, t in zip(u_act, u_taken)
        ]
        per_tick_pct = [
            round(100.0 * float(t) / float(a), 4) if int(a) > 0 else 0.0
            for a, t in tick_pairs
        ]
        per_unit_iss_pct = [
            round(100.0 * float(t) / float(a), 4) if int(a) > 0 else 0.0
            for a, t in zip(u_iss, u_iss_taken)
        ]
        per_tick_iss_pct = [
            round(100.0 * float(t) / float(a), 4) if int(a) > 0 else 0.0
            for a, t in tick_iss_pairs
        ]
        return {
            "delegate_unknown_dir_to_hold": bool(self.delegate_unknown_dir_to_hold),
            "ticks": int(self._cov_ticks),
            "n_units": int(len(u_act)),
            "active_mv_ticks": active_tot,
            "taken_mv_ticks": taken_tot,
            "delegated_mv_ticks": deleg_tot,
            "known_dir_mv_ticks": known_tot,
            "issuable_opportunity_ticks": iss_tot,
            "issuable_taken_ticks": iss_taken_tot,
            "takeover_mv_coverage_pct": round(mv_cov_pct, 4),
            "issuable_opportunity_coverage_pct": round(iss_cov_pct, 4),
            "takeover_unit_full_pct": round(unit_full_pct, 4),
            "takeover_unit_partial_pct": round(unit_partial_pct, 4),
            "takeover_unit_zero_pct": round(unit_zero_pct, 4),
            "whole_plant_cost": cost_val,
            "per_unit_mv_coverage_pct": per_unit_pct,
            "per_tick_mv_coverage_pct": per_tick_pct,
            "per_unit_issuable_opportunity_coverage_pct": per_unit_iss_pct,
            "per_tick_issuable_opportunity_coverage_pct": per_tick_iss_pct,
            "per_unit_issuable_opportunity_ticks": [int(x) for x in u_iss],
            "per_unit_issuable_taken_ticks": [int(x) for x in u_iss_taken],
        }

    def reset(self, spec: Optional[PublicSpec] = None) -> None:
        self._spec = spec
        self._clear_state()

    def clear_context(self, *, keep_plant_memory: bool = True) -> None:
        """Clear discontinuous short-term causal context across a standalone-archive boundary."""
        if (not keep_plant_memory) or (self._m6_state is None):
            self._clear_state()
            return
        self._obs_tracker = self._unit_needs_init = self.last_raw_action = None
        if self._episode_compact_ms is True:
            self._episode_compact_ms = None
        self._m6_state = self._m6_state.clear_short_term_context(keep_plant_memory=True)

    def resume(self, spec: PublicSpec) -> None:
        prev = self._spec
        same = prev is not None and (spec.ncv, spec.nmv, spec.units, spec.paired) == (prev.ncv, prev.nmv, prev.units, prev.paired)
        if not self.stay or not same:
            self.reset(spec)
        else:
            self._spec = spec
            if self._episode_compact_ms is True:
                self._episode_compact_ms = None

    def restart(self, failed_mask: torch.Tensor) -> None:
        fm = failed_mask.to(device=self.device, dtype=torch.bool).reshape(-1)
        if self._batch_shape is None or fm.shape[0] != self._batch_shape[0]:
            if bool(fm.any().item()):
                self._clear_state()
            return
        self._unit_needs_init = fm.clone() if self._unit_needs_init is None else (self._unit_needs_init | fm)

    def _effective_units(self) -> Literal["physical", "normalized"]:
        if self._spec is not None and self._spec.units in ("physical", "normalized"):
            return self._spec.units  # type: ignore[return-value]
        return self.default_units

    def _resolve_episode_compact_ms(
        self, obs_in: Mapping[str, Any], is_paired: bool, dual_mv: torch.Tensor
    ) -> bool:
        """Hoist episode-level `compact_ms` once at episode/segment start (zero per-tick `.item()` syncs).

        Returns `True` iff `self.compact_ms` is enabled, `is_paired` is `True`, and every active MV has
        a known 1-D `gain_sign` (`|gain_sign| > 0.5`). Automatically returns `False` on blind/unpaired,
        partial-prior, 2-D-only `pair_sign`, and uncertified wired (`outer_pi_sp`/`ROLE_UNKNOWN`) runs.
        """
        if bool(getattr(self.cfg, "single_slot_mv", False)):
            return True
        if (not self.compact_ms) or (not is_paired):
            return False
        wp_raw = obs_in.get("mv_wp_dir_known")
        gs_raw = obs_in.get("gain_sign")
        mm_raw = obs_in.get("mv_mask")
        if wp_raw is not None and gs_raw is not None:
            wp_is_t = isinstance(wp_raw, torch.Tensor)
            gs_is_t = isinstance(gs_raw, torch.Tensor)
            mm_is_t = isinstance(mm_raw, torch.Tensor)
            if (
                (not wp_is_t or (wp_raw.device.type == "cpu" and wp_raw.dtype in _CPU_NUMPY_DTYPES))
                and (not gs_is_t or (gs_raw.device.type == "cpu" and gs_raw.dtype in _CPU_NUMPY_DTYPES))
                and (mm_raw is None or not mm_is_t or (mm_raw.device.type == "cpu" and mm_raw.dtype in _CPU_NUMPY_DTYPES))
            ):
                wp_np = wp_raw.detach().numpy() if wp_is_t else np.asarray(wp_raw)
                gs_np = gs_raw.detach().numpy() if gs_is_t else np.asarray(gs_raw)
                known_np = (wp_np > 0.5) & (np.abs(gs_np) > 0.5)
                if mm_raw is None:
                    return not bool(np.any(~known_np))
                mm_np = mm_raw.detach().numpy() if mm_is_t else np.asarray(mm_raw)
                return not bool(np.any((~known_np) & (mm_np > 0.5)))
            return not bool(dual_mv.any().item())
        if gs_raw is None:
            return False
        gs_is_t = isinstance(gs_raw, torch.Tensor)
        mm_is_t = isinstance(mm_raw, torch.Tensor)
        if (not gs_is_t or (gs_raw.device.type == "cpu" and gs_raw.dtype in _CPU_NUMPY_DTYPES)) and (
            mm_raw is None or not mm_is_t or (mm_raw.device.type == "cpu" and mm_raw.dtype in _CPU_NUMPY_DTYPES)
        ):
            gs_np = gs_raw.detach().numpy() if gs_is_t else np.asarray(gs_raw)
            if mm_raw is None:
                return not bool(np.any(np.abs(gs_np) <= 0.5))
            mm_np = mm_raw.detach().numpy() if mm_is_t else np.asarray(mm_raw)
            return not bool(np.any((np.abs(gs_np) <= 0.5) & (mm_np > 0.5)))
        return not bool(dual_mv.any().item())

    def _prepare_and_step(self, obs: Obs) -> tuple[bool, torch.device, torch.dtype, dict[str, Any], M6ObsTracker, torch.Tensor, torch.Tensor]:
        unbatched, b, c, m, out_dev, out_dt = _obs_shape(obs)
        rst: Optional[torch.Tensor] = None
        if self._batch_shape != (b, c, m):
            self._clear_state()
            self._batch_shape = (b, c, m)
        elif self._unit_needs_init is not None:
            rst = self._unit_needs_init
            if self._obs_tracker is not None:
                self._obs_tracker = self._obs_tracker.reset_rows(rst)
            if self._cg_stepper is None and self._m6_state is not None:
                if hasattr(self._m6_state, "reset_rows"):
                    self._m6_state = self._m6_state.reset_rows(rst)
                else:
                    self._m6_state = M6Policy.reset_state_rows(self._m6_state, rst)
            self._unit_needs_init = None
        is_paired = bool(self.paired_override) if self.paired_override is not None else (bool(self._spec.paired) if self._spec is not None else True)
        obs_in: Mapping[str, Any] = obs
        if not is_paired:
            obs_d = dict(obs)
            for k in ("pairing", "gain_sign", "pair_sign", "mv_wp_dir_known"):
                if obs_d.get(k) is not None:
                    v = obs_d[k]
                    obs_d[k] = torch.zeros_like(v) if isinstance(v, torch.Tensor) else np.zeros_like(np.asarray(v))
            obs_in = obs_d
        dir_known_b = resolve_mv_wp_dir_known(obs_in, device=self.device, unbatched=unbatched)
        cv_f, mv_f, prior, cm, mm, s_sign, dual_mv, next_tr = extract_m6_step_features(
            obs_in,
            self._obs_tracker,
            units=self._effective_units(),
            use_nominal_slew=self.cfg.use_nominal_slew,
            obs_version=self.cfg.obs_version,
            action_space=self.cfg.action_space,
            device=self.device,
        )
        if self._episode_compact_ms is None:
            self._episode_compact_ms = self._resolve_episode_compact_ms(obs_in, is_paired, dual_mv)

        out: Optional[dict[str, Any]] = None
        self._cg_step_active = False
        if self._cg_stepper is not None and (b, c, m) not in self._cg_failed_shapes:
            try:
                out = self._cg_stepper.step(
                    cv_f, mv_f, prior, cm, mm, s_sign, dual_mv,
                    state=self._m6_state,
                    compact_ms=self._episode_compact_ms,
                    reset_mask=(rst if self._m6_state is not None else None),
                    return_state=True,
                    clone_outputs=False,
                )
                self._cg_step_active = True
            except Exception:
                # Auto-fallback to eager on non-CUDA-graph shapes or capture OOM (remember failing shape)
                self._cg_failed_shapes.add((b, c, m))
                self._cg_stepper.invalidate_cache()
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if rst is not None and self._m6_state is not None:
                    if hasattr(self._m6_state, "reset_rows"):
                        self._m6_state = self._m6_state.reset_rows(rst)
                    else:
                        self._m6_state = M6Policy.reset_state_rows(self._m6_state, rst)
                out = None

        if out is None:
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                out = self.policy.step(
                    cv_f, mv_f, prior, cm, mm, s_sign, dual_mv, self._m6_state,
                    inplace_state=True,
                    compact_ms=self._episode_compact_ms,
                )
        return (
            unbatched,
            out_dev,
            out_dt,
            out,
            next_tr,
            mm,
            dir_known_b,
        )

    @torch.no_grad()
    def act(self, obs: Obs) -> torch.Tensor:
        unbatched, out_dev, out_dt, out, next_tr, mm, dir_known_b = self._prepare_and_step(obs)
        active_mv = mm > 0.5
        known_mv = active_mv & dir_known_b
        taken_mv = known_mv if self.delegate_unknown_dir_to_hold else active_mv
        # Issuable opportunity mask: strict intersection `active & mv_write_auth & mv_issue_eligible`
        # (falling back cleanly to `active & mv_write_auth` if `mv_issue_eligible` is absent in obs;
        # NEVER using non-zero action count as a proxy for opportunities).
        issuable_opp = active_mv
        for _opp_key in ("mv_write_auth", "mv_issue_eligible"):
            _raw_flag = obs.get(_opp_key)
            if _raw_flag is not None:
                _t_flag = (
                    _raw_flag.to(device=self.device)
                    if isinstance(_raw_flag, torch.Tensor)
                    else torch.as_tensor(np.asarray(_raw_flag), device=self.device)
                )
                if unbatched and _t_flag.ndim == 1:
                    _t_flag = _t_flag.unsqueeze(0)
                _b_flag = _t_flag if _t_flag.dtype == torch.bool else (_t_flag > 0.5)
                issuable_opp = issuable_opp & _b_flag
        issuable_taken = issuable_opp & taken_mv

        act_u = active_mv.to(torch.int64).sum(dim=-1)
        taken_u = taken_mv.to(torch.int64).sum(dim=-1)
        known_u = known_mv.to(torch.int64).sum(dim=-1)
        iss_u = issuable_opp.to(torch.int64).sum(dim=-1)
        iss_taken_u = issuable_taken.to(torch.int64).sum(dim=-1)
        if self._cov_unit_active is None or self._cov_unit_active.shape != act_u.shape:
            self._cov_unit_active = act_u.clone()
            self._cov_unit_taken = taken_u.clone()
            self._cov_unit_known = known_u.clone()
            self._cov_unit_issuable = iss_u.clone()
            self._cov_unit_issuable_taken = iss_taken_u.clone()
        else:
            self._cov_unit_active = self._cov_unit_active + act_u
            assert (
                self._cov_unit_taken is not None
                and self._cov_unit_known is not None
                and self._cov_unit_issuable is not None
                and self._cov_unit_issuable_taken is not None
            )
            self._cov_unit_taken = self._cov_unit_taken + taken_u
            self._cov_unit_known = self._cov_unit_known + known_u
            self._cov_unit_issuable = self._cov_unit_issuable + iss_u
            self._cov_unit_issuable_taken = self._cov_unit_issuable_taken + iss_taken_u
        self._cov_tick_pairs.append(torch.stack((act_u.sum(), taken_u.sum())))
        self._cov_tick_issuable_pairs.append(torch.stack((iss_u.sum(), iss_taken_u.sum())))
        self._cov_ticks += 1

        if self.cfg.action_space == "box_v2":
            delta_box_pub = torch.nan_to_num(
                out["delta_box_pub"], nan=0.0, posinf=BOX_V2_MAX_DELTA, neginf=-BOX_V2_MAX_DELTA
            ).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
            if self.delegate_unknown_dir_to_hold:
                delta_box_pub = delta_box_pub * dir_known_b.to(delta_box_pub.dtype)
            a_raw = box_v2_to_slew_action(
                delta_box_pub, obs, use_nominal_slew=self.cfg.use_nominal_slew, device=self.device
            )
            write_auth_mask, clipped_req = compute_public_write_auth_and_clip(
                obs, a_raw, device=self.device, unbatched=unbatched, use_fp64=True
            )
            if self.delegate_unknown_dir_to_hold:
                write_auth_mask = write_auth_mask & dir_known_b
                clipped_req = clipped_req * dir_known_b.to(clipped_req.dtype)
            a_auth = a_raw * write_auth_mask.to(a_raw.dtype)
            out_action = clipped_req
            # CRITICAL INVARIANCE: clip prev_du_req_box ONLY by physical box bounds [u_lo, u_hi] & write_auth, NEVER by mv_slew_nom!
            du_req_box = clip_delta_box_to_bounds(
                delta_box_pub, obs, write_auth_mask, device=self.device, dtype=next_tr.prev_u.dtype
            )
            self._obs_tracker = next_tr.with_prev_act(clipped_req, prev_du_req_box=du_req_box)
        else:
            a_raw = torch.nan_to_num(out["a_pub"], nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
            if self.delegate_unknown_dir_to_hold:
                a_raw = a_raw * dir_known_b.to(a_raw.dtype)
            write_auth_mask, clipped_req = compute_public_write_auth_and_clip(
                obs, a_raw, device=self.device, unbatched=unbatched, use_fp64=True
            )
            if self.delegate_unknown_dir_to_hold:
                write_auth_mask = write_auth_mask & dir_known_b
                clipped_req = clipped_req * dir_known_b.to(clipped_req.dtype)
            a_auth = a_raw * write_auth_mask.to(a_raw.dtype)
            out_action = clipped_req
            if self.cfg.obs_version in CLEAN_OBS_VERSIONS:
                du_req_box = slew_action_to_box_v2(
                    clipped_req, obs, use_nominal_slew=self.cfg.use_nominal_slew, device=self.device, dtype=next_tr.prev_u.dtype
                )
                self._obs_tracker = next_tr.with_prev_act(clipped_req, prev_du_req_box=du_req_box)
            else:
                self._obs_tracker = next_tr.with_prev_act(clipped_req)
        # Preserve live stepper state view identity (already detached) for zero-copy per-tick graph replay!
        self._m6_state = out["state"] if self._cg_step_active else out["state"].detach()
        self.last_raw_action = (a_auth[0] if unbatched else a_auth).detach().to(device=out_dev, dtype=out_dt)
        return (out_action[0] if unbatched else out_action).to(device=out_dev, dtype=out_dt)

    @torch.no_grad()
    def observe_external_step(self, obs: Obs, issued_action: torch.Tensor) -> None:
        unbatched, _, _, out, next_tr, _, _ = self._prepare_and_step(obs)
        ext_dt = next_tr.prev_u.dtype
        a_ext = issued_action.to(self.device, ext_dt) if isinstance(issued_action, torch.Tensor) else torch.as_tensor(np.asarray(issued_action), device=self.device, dtype=ext_dt)
        if unbatched and a_ext.ndim == 1:
            a_ext = a_ext.unsqueeze(0)
        _, clipped_ext = compute_public_write_auth_and_clip(obs, a_ext, device=self.device, unbatched=unbatched, use_fp64=True)
        if self.cfg.obs_version in CLEAN_OBS_VERSIONS or self.cfg.action_space == "box_v2":
            # Compute du_req_box in FP64 so k_slew cancels identically across gauge-scaled prehistories!
            du_req_box = slew_action_to_box_v2(
                clipped_ext.to(torch.float64),
                obs,
                use_nominal_slew=self.cfg.use_nominal_slew,
                device=self.device,
                dtype=torch.float64,
            )
            self._obs_tracker = next_tr.with_prev_act(clipped_ext, prev_du_req_box=du_req_box)
        else:
            self._obs_tracker = next_tr.with_prev_act(clipped_ext)
        self._m6_state = out["state"] if self._cg_step_active else out["state"].detach()
        self.last_raw_action = None


# ==============================================================================
# aio.control/v1 Session Subclass (`AIOM6ControlV1Session`)
# ==============================================================================
class _M6ControlV1Bridge:
    """Pure-neural `M6Policy.step` callback invoked by `ControlV1Session` (`policy_output_kind='v1_move'`)."""

    def __init__(
        self,
        policy_net: M6Policy,
        *,
        device: Optional[Union[str, torch.device]] = None,
        compact_ms: bool = True,
    ) -> None:
        if not isinstance(policy_net, M6Policy):
            raise TypeError(f"AIOM6ControlV1Session requires M6Policy, got {type(policy_net).__name__}")
        self.policy = policy_net.eval()
        self.device = torch.device(device) if device is not None else next(self.policy.parameters()).device
        self.policy.to(self.device)
        self.compact_ms: bool = bool(compact_ms)
        # `aio.control/v1` supplies 2-D CV-MV links (`pair_sign`) with `gain_sign == 0`, so legacy dual-slot
        # models use dual orientation (`dual_mv=True`) while opt-in `single_slot_mv=True` stays `Ms == M`.
        self._episode_compact_ms: bool = bool(getattr(self.policy.cfg, "single_slot_mv", False))
        self._session: Optional[ControlV1Session] = None
        self._obs_tracker: Optional[M6ObsTracker] = None
        self._m6_state: Optional[M6State] = None
        self._encoded_ticks: int = 0

    def bind_session(self, session: ControlV1Session) -> None:
        self._session = session

    def reset(self) -> None:
        self._obs_tracker = self._m6_state = None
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

    @staticmethod
    def _src_ma(spec: Mapping[str, Any], key: str, default_ma: float) -> float:
        raw = spec.get(key)
        if isinstance(raw, Mapping) and raw.get("max_age_s") is not None:
            v = _M6ControlV1Bridge._ff(raw.get("max_age_s"))
            if v is not None and v > 0.0:
                return v
        return float(default_ma)

    @staticmethod
    def _parse_bool(val: Any) -> Optional[bool]:
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            if val == 1:
                return True
            if val == 0:
                return False
            return None
        if isinstance(val, str):
            s = val.strip().lower()
            if s in ("true", "1", "yes", "on", "allowed", "enable", "enabled"):
                return True
            if s in ("false", "0", "no", "off", "denied", "disable", "disabled"):
                return False
        return None

    def _step_tick(self, s: ControlV1Session, t_k: datetime, row_k: Sequence[Sequence[float]], live_mvs: Optional[Mapping[str, Mapping[str, Any]]]) -> torch.Tensor:
        snap = s._causal_snapshot(t_k)
        nc_cv, nc, nm = len(s._cv_ids), len(s._cv_ids) + len(s._dv_ids), len(s._mv_ids)
        dev, f64 = self.device, torch.float64
        z_cv, o_cv = lambda: torch.zeros((1, nc), device=dev, dtype=f64), lambda: torch.ones((1, nc), device=dev, dtype=f64)  # noqa: E731
        cv_val, cv_tgt, cv_lo, cv_hi, cv_tol, cv_band = z_cv(), z_cv(), z_cv(), o_cv(), o_cv(), o_cv()
        cv_known, cv_age, cv_trk, cv_zon, cv_dv, cv_prio = z_cv(), z_cv(), z_cv(), z_cv(), z_cv(), o_cv()

        def _fresh(key: str, ma: float) -> tuple[Optional[float], float]:
            rec = snap.get(key)
            if rec is None:
                return None, 0.0
            ok, age, _ = s._is_good_fresh(rec, t_k, ma)
            return (self._ff(rec.value) if ok else None), max(0.0, float(age))

        cv_ok_all = True
        for i, cid in enumerate(s._cv_ids):
            cs = s.cv_specs[cid]
            ma, rng = float(cs.get("max_age_s", s.default_max_age_s)), (cs.get("range") or [0.0, 100.0])
            pv_ma = self._src_ma(cs, "pv", ma)
            tgt_ma = self._src_ma(cs, "target", ma)
            r_lo, r_hi = float(rng[0]), float(rng[1])
            lims = cs.get("limits") or {}
            c_lim_lo, c_lim_hi = self._ff(lims.get("low")), self._ff(lims.get("high"))
            for side_key in ("low", "high"):
                l_rec = snap.get(f"{cid}.limit_{side_key}")
                if l_rec is not None:
                    l_ok, _, _ = s._is_good_fresh(l_rec, t_k, ma)
                    l_val = self._ff(l_rec.value) if l_ok else None
                    if l_ok and l_val is not None:
                        if side_key == "low":
                            c_lim_lo = l_val
                        else:
                            c_lim_hi = l_val
                    else:
                        cv_ok_all = False
            if c_lim_lo is not None and c_lim_hi is not None and c_lim_lo >= c_lim_hi - 1e-12:
                cv_ok_all = False
            pv, age = _fresh(f"{cid}.pv", pv_ma)
            if pv is not None:
                cv_val[0, i], cv_known[0, i] = pv, 1.0
            else:
                cv_ok_all = False
            cv_age[0, i] = age
            z_spec = cs.get("zone")
            if isinstance(z_spec, Mapping) or snap.get(f"{cid}.zone_low") is not None or snap.get(f"{cid}.zone_high") is not None:
                cv_zon[0, i] = 1.0
                zl, zh = (self._ff(z_spec.get("low")), self._ff(z_spec.get("high"))) if isinstance(z_spec, Mapping) else (None, None)
                zl_rec, zh_rec = snap.get(f"{cid}.zone_low"), snap.get(f"{cid}.zone_high")
                zl_r, _ = _fresh(f"{cid}.zone_low", ma)
                zh_r, _ = _fresh(f"{cid}.zone_high", ma)
                if (zl_rec is not None and zl_r is None) or (zh_rec is not None and zh_r is None):
                    cv_ok_all = False
                lo_f = zl_r if zl_r is not None else (zl if zl is not None else (c_lim_lo if c_lim_lo is not None else r_lo))
                hi_f = zh_r if zh_r is not None else (zh if zh is not None else (c_lim_hi if c_lim_hi is not None else r_hi))
                if lo_f > hi_f + 1e-9 or (c_lim_lo is not None and lo_f < c_lim_lo - 1e-9) or (c_lim_hi is not None and hi_f > c_lim_hi + 1e-9):
                    cv_ok_all = False
                ref_v = 0.5 * (lo_f + hi_f)
                tol_def = max(1e-6, 0.05 * max(1e-6, abs(hi_f - lo_f)))
            else:
                cv_trk[0, i] = 1.0
                lo_f = c_lim_lo if c_lim_lo is not None else r_lo
                hi_f = c_lim_hi if c_lim_hi is not None else r_hi
                tgt_rec = snap.get(f"{cid}.target")
                tv_r, _ = _fresh(f"{cid}.target", tgt_ma)
                tv_s = self._ff(cs.get("target"))
                if tgt_rec is not None:
                    if tv_r is None:
                        cv_ok_all = False
                    ref_v = tv_r if tv_r is not None else (tv_s if tv_s is not None else 0.5 * (lo_f + hi_f))
                elif tv_s is not None:
                    ref_v = tv_s
                else:
                    cv_ok_all = False
                    ref_v = 0.5 * (lo_f + hi_f)
                if (c_lim_lo is not None and ref_v < c_lim_lo - 1e-9) or (c_lim_hi is not None and ref_v > c_lim_hi + 1e-9):
                    cv_ok_all = False
                tol_def = max(1e-6, 0.05 * max(1e-6, r_hi - r_lo))
            tol_c = self._ff(cs.get("tolerance"))
            tol_v = tol_c if (tol_c is not None and tol_c > 0.0) else tol_def
            cv_lo[0, i], cv_hi[0, i], cv_tgt[0, i], cv_tol[0, i], cv_band[0, i] = lo_f, hi_f, ref_v, max(1e-9, tol_v), max(1e-9, tol_v)
            cv_prio[0, i] = max(0.0, float(cs.get("priority", 1.0)))

        for off, did in enumerate(s._dv_ids):
            idx, ds = nc_cv + off, s.dv_specs[did]
            ma, rng = float(ds.get("max_age_s", s.default_max_age_s)), (ds.get("range") or [0.0, 100.0])
            dv_ma = self._src_ma(ds, "pv", ma)
            r_lo, r_hi = float(rng[0]), float(rng[1])
            half = max(1e-9, 0.5 * (r_hi - r_lo))
            cv_dv[0, idx], cv_lo[0, idx], cv_hi[0, idx], cv_tgt[0, idx], cv_band[0, idx], cv_tol[0, idx], cv_prio[0, idx] = 1.0, r_lo, r_hi, 0.5 * (r_lo + r_hi), half, 0.02 * half, 0.0
            dv, age = _fresh(f"{did}.pv", dv_ma)
            if dv is not None:
                cv_val[0, idx], cv_known[0, idx], cv_age[0, idx] = dv, 1.0, age

        z_mv = lambda: torch.zeros((1, nm), device=dev, dtype=f64)  # noqa: E731
        mv_pos, mv_lo, mv_hi, mv_slew, mv_slew_nom = z_mv(), z_mv(), torch.ones((1, nm), device=dev, dtype=f64), z_mv(), z_mv()
        mv_ach, mv_ach_ok, mv_sat, mv_conf, mv_req = z_mv(), z_mv(), z_mv(), torch.ones((1, nm), device=dev, dtype=f64), z_mv()
        mv_w_auth, mv_win_open, mv_same_dim = torch.ones((1, nm), device=dev, dtype=f64), torch.ones((1, nm), device=dev, dtype=f64), z_mv()
        for j, mid in enumerate(s._mv_ids):
            ms, pcap, rm = s.mv_specs[mid], s._mv_port_caps[mid], row_k[nc + j]
            rng, nom_step = (ms.get("range") or [0.0, 100.0]), max(1e-9, float(s._mv_channels[mid].step))
            mv_req[0, j] = max(-1.0, min(1.0, float(rm[3])))
            mv_same_dim[0, j] = 1.0 if bool(pcap["gap_subtractable"]) else 0.0
            if live_mvs is not None and mid in live_mvs:
                st = live_mvs[mid]
                lo_v = float(st["low"]) if st["low"] is not None else float(rng[0])
                hi_v = float(st["high"]) if st["high"] is not None else float(rng[1])
                obs_base = st.get("applied_base", st["base"])
                base_v, conf_ok, act_v = (float(obs_base) if obs_base is not None else 0.0), bool(st.get("confirmed", True)), st.get("actual")
                has_base = obs_base is not None
                mv_w_auth[0, j] = 1.0 if (st["reason"] is None and not bool(st.get("in_flight_busy", False))) else 0.0
                mv_win_open[0, j] = 1.0 if bool(st.get("write_window_open", True)) else 0.0
            else:
                ma, lims = float(ms.get("max_age_s", s.default_max_age_s)), (ms.get("limits") or {})
                app_ma = self._src_ma(ms, "applied", ma)
                act_ma = self._src_ma(ms, "actual", ma)
                wa_ma = self._src_ma(ms, "write_allowed", ma)
                lo_v = float(lims["low"]) if lims.get("low") is not None else float(rng[0])
                hi_v = float(lims["high"]) if lims.get("high") is not None else float(rng[1])
                mv_lim_ok = True
                for side_key in ("low", "high"):
                    ml_rec = snap.get(f"{mid}.limit_{side_key}")
                    if ml_rec is not None:
                        ml_ok, _, _ = s._is_good_fresh(ml_rec, t_k, ma)
                        ml_val = self._ff(ml_rec.value) if ml_ok else None
                        if ml_ok and ml_val is not None:
                            if side_key == "low":
                                lo_v = ml_val
                            else:
                                hi_v = ml_val
                        else:
                            mv_lim_ok = False
                fv_app, _ = _fresh(f"{mid}.applied", app_ma)
                base_v, has_base, conf_ok = (fv_app if fv_app is not None else 0.0), (fv_app is not None), (float(rm[7]) > 0.5)
                act_v = None
                if bool(pcap["gap_subtractable"]):
                    src_kind = str(pcap.get("actual_source", ""))
                    cand_sigs: list[tuple[str, float]] = []
                    if src_kind == "inner_loop_pv":
                        cand_sigs.append((f"{mid}.inner_pv", act_ma))
                        if pcap.get("inner_pv_signal"):
                            ips = str(pcap["inner_pv_signal"])
                            cand_sigs.append((ips, act_ma))
                            if "." not in ips:
                                cand_sigs.append((f"{ips}.pv", act_ma))
                        cand_sigs.append((f"{mid}.actual", act_ma))
                    elif src_kind == "setpoint_channel_readback":
                        sp_ma = self._src_ma(ms, "sp_readback", act_ma)
                        cand_sigs.append((f"{mid}.sp_readback", sp_ma))
                        if pcap.get("sp_readback_signal"):
                            sps = str(pcap["sp_readback_signal"])
                            cand_sigs.append((sps, sp_ma))
                            if "." not in sps:
                                cand_sigs.append((f"{sps}.pv", sp_ma))
                        cand_sigs.append((f"{mid}.actual", sp_ma))
                    elif src_kind == "valve_position":
                        cand_sigs.append((f"{mid}.valve_position", act_ma))
                        cand_sigs.append((f"{mid}.actual", act_ma))
                    else:
                        cand_sigs.append((f"{mid}.actual", act_ma))
                    for sig_k, sig_ma in cand_sigs:
                        if snap.get(sig_k) is not None:
                            act_v = _fresh(sig_k, sig_ma)[0]
                            break
                ww_rec = snap.get(f"{mid}.write_window_open")
                win_open = True
                if ww_rec is not None:
                    ww_ok, _, _ = s._is_good_fresh(ww_rec, t_k, wa_ma)
                    if ww_ok:
                        parsed_ww = self._parse_bool(ww_rec.value)
                        if parsed_ww is False or (parsed_ww is None and s.decision_mode == "advisory"):
                            win_open = False
                    elif s.decision_mode == "advisory":
                        win_open = False
                in_flight_busy = False
                ack_ok = conf_ok
                if ms.get("in_flight_policy") is not None or ms.get("ack_timeout_s") is not None:
                    ifp_m = str(ms.get("in_flight_policy") or "ordered_pipelined")
                    delay_ticks_m = int(ms.get("delay_ticks", 0) or 0)
                    ack_to_s = (
                        float(ms["ack_timeout_s"])
                        if ms.get("ack_timeout_s") is not None
                        else float(delay_ticks_m + 1) * s.period_s
                    )
                    rs = s._evaluate_mv_request_state(mid, t_k, in_flight_policy=ifp_m, ack_timeout_s=ack_to_s)
                    if s.request_state_unify_dispatch:
                        in_flight_busy = bool(rs["single_in_flight_blocked"])
                        ack_ok = (not rs["is_unconfirmed"]) and (not rs["pending_timed_out"]) and bool(rs["last_settled_ok"])
                mv_w_auth[0, j] = (
                    1.0
                    if (cv_ok_all and mv_lim_ok and has_base and (float(rm[8]) > 0.5) and ack_ok and (not in_flight_busy))
                    else 0.0
                )
                mv_win_open[0, j] = 1.0 if win_open else 0.0
            if bool(pcap["gap_subtractable"]) and act_v is not None and has_base:
                ach_v, ach_ok_f = float(act_v) * float(pcap["actual_to_cmd_scale"]), 1.0
            else:
                ach_v, ach_ok_f = base_v, 0.0
            mv_pos[0, j], mv_lo[0, j], mv_hi[0, j] = base_v, lo_v, hi_v
            mv_slew_nom[0, j], mv_slew[0, j] = nom_step, min(nom_step, max(0.0, hi_v - lo_v))
            mv_ach[0, j], mv_ach_ok[0, j], mv_sat[0, j], mv_conf[0, j] = ach_v, ach_ok_f, (float(rm[6]) if ach_ok_f > 0.5 else 0.0), (1.0 if conf_ok else 0.0)

        pair_sign = s._causal_prior(t_k).to(dev, f64).unsqueeze(0)[..., 1]
        pairing = (pair_sign.abs() > 0.5).to(f64)
        cv_idx = {cid: i for i, cid in enumerate(s._cv_ids)}
        mv_idx = {mid: j for j, mid in enumerate(s._mv_ids)}
        for lk in s.links_raw:
            known_raw = lk.get("known_at")
            if known_raw is not None and parse_iso8601(known_raw) > t_k:
                continue
            f_id, t_id = str(lk.get("from", "")), str(lk.get("to", ""))
            if f_id not in mv_idx or t_id not in cv_idx:
                continue
            ci, mj = cv_idx[t_id], mv_idx[f_id]
            pairing[0, ci, mj] = 0.0 if (lk.get("connected", True) is False) else 1.0
        obs_dict = {
            "cv_value": cv_val, "cv_target": cv_tgt, "cv_lo": cv_lo, "cv_hi": cv_hi, "cv_band": cv_band, "cv_tol": cv_tol,
            "cv_mask": o_cv(), "cv_is_tracked": cv_trk, "cv_is_zone": cv_zon, "cv_is_dv": cv_dv, "cv_known": cv_known,
            "cv_age": cv_age, "cv_priority": cv_prio, "mv_pos": mv_pos, "mv_lo": mv_lo, "mv_hi": mv_hi, "mv_slew": mv_slew,
            "mv_slew_nom": mv_slew_nom, "mv_mask": torch.ones((1, nm), device=dev, dtype=f64), "mv_achieved": mv_ach,
            "mv_ach_known": mv_ach_ok, "mv_sat": mv_sat, "mv_confirmed": mv_conf, "pairing": pairing,
            "pair_sign": pair_sign, "gain_sign": z_mv(), "dt": torch.tensor([s.period_s], device=dev, dtype=f64),
        }
        if self.policy.cfg.obs_version in CLEAN_OBS_VERSIONS:
            obs_dict["mv_write_auth"] = mv_w_auth
            obs_dict["mv_write_window_open"] = mv_win_open
            obs_dict["mv_ach_same_dim"] = mv_same_dim
        w_mv_f = (mv_hi - mv_lo).clamp_min(0.0)
        du_req_box = torch.where(w_mv_f > 1e-9, (mv_req * mv_slew_nom) / w_mv_f.clamp_min(1e-9), torch.zeros_like(w_mv_f))
        if self._obs_tracker is not None:
            if self.policy.cfg.action_space == "box_v2":
                # Preserve `du_next` from the prior tick (box-bound clipped ONLY, never max_step-clamped!).
                tr_in = self._obs_tracker.with_prev_act(mv_req)
            elif self.policy.cfg.obs_version in CLEAN_OBS_VERSIONS:
                tr_in = self._obs_tracker.with_prev_act(mv_req, prev_du_req_box=du_req_box)
            else:
                tr_in = self._obs_tracker.with_prev_act(mv_req)
        else:
            tr_in = None
        cv_f, mv_f, prior, cm, mm, s_sign, dual_mv, next_tr = extract_m6_step_features(
            obs_dict,
            tr_in,
            units="physical",
            use_nominal_slew=self.policy.cfg.use_nominal_slew,
            obs_version=self.policy.cfg.obs_version,
            action_space=self.policy.cfg.action_space,
            device=dev,
        )
        out = self.policy.step(
            cv_f, mv_f, prior, cm, mm, s_sign, dual_mv, self._m6_state,
            inplace_state=True,
            compact_ms=self._episode_compact_ms,
        )
        if self.policy.cfg.action_space == "box_v2":
            db_pub = torch.nan_to_num(
                out["delta_box_pub"], nan=0.0, posinf=BOX_V2_MAX_DELTA, neginf=-BOX_V2_MAX_DELTA
            ).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
            du_next = clip_delta_box_to_bounds(db_pub, obs_dict, (mv_w_auth > 0.5) & (mv_win_open > 0.5), device=dev, dtype=next_tr.prev_u.dtype)
            self._obs_tracker = next_tr.with_prev_act(mv_req, prev_du_req_box=du_next)
            self._m6_state = out["state"].detach()
            return db_pub[0]
        self._obs_tracker = (
            next_tr.with_prev_act(mv_req, prev_du_req_box=du_req_box)
            if self.policy.cfg.obs_version in CLEAN_OBS_VERSIONS
            else next_tr.with_prev_act(mv_req)
        )
        self._m6_state = out["state"].detach()
        return out["a_pub"][0]

    @torch.no_grad()
    def __call__(self, history_rows: list[list[list[float]]], spec_enc: list[list[float]], as_of: datetime) -> list[float]:
        _ = (spec_enc, as_of)
        s = self._session
        if s is None:
            raise RuntimeError("_M6ControlV1Bridge is not bound to an AIOM6ControlV1Session")
        n_hist = len(s._history_timestamps)
        if self._encoded_ticks > n_hist:
            self.reset()
        a_last: Optional[torch.Tensor] = None
        while self._encoded_ticks < n_hist:
            idx = self._encoded_ticks
            a_last = self._step_tick(s, s._history_timestamps[idx], history_rows[idx], s._last_mv_states if idx == n_hist - 1 else None)
            self._encoded_ticks += 1
        if a_last is None:
            return [0.0] * len(s._mv_ids)
        is_box = self.policy.cfg.action_space == "box_v2"
        lim = BOX_V2_MAX_DELTA if is_box else 1.0
        a_vec = torch.nan_to_num(a_last, nan=0.0, posinf=lim, neginf=-lim).clamp(-lim, lim)
        moves: list[float] = []
        for j, mid in enumerate(s._mv_ids):
            st = s._last_mv_states.get(mid)
            if st is None or st["reason"] is not None or not bool(st.get("write_window_open", True)) or bool(st.get("in_flight_busy", False)):
                moves.append(0.0)
                continue
            if is_box:
                ms = s.mv_specs[mid]
                rng = ms.get("range") or [0.0, 100.0]
                lo_v = float(st["low"]) if st["low"] is not None else float(rng[0])
                hi_v = float(st["high"]) if st["high"] is not None else float(rng[1])
                raw_d = float(a_vec[j].item()) * max(0.0, hi_v - lo_v)
            else:
                nom = float(s._mv_channels[mid].step)
                if self.policy.cfg.use_nominal_slew:
                    raw_d = float(a_vec[j].item()) * nom
                else:
                    eff = min(nom, max(0.0, float(st["high"]) - float(st["low"]))) if (st["low"] is not None and st["high"] is not None) else nom
                    raw_d = float(a_vec[j].item()) * eff
            up, dn = float(st["up_avail"]), float(st["down_avail"])
            moves.append((min(1.0, raw_d / up) if up > 1e-12 else 0.0) if raw_d > 0.0 else ((max(-1.0, raw_d / dn) if dn > 1e-12 else 0.0) if raw_d < 0.0 else 0.0))
        return moves


class AIOM6ControlV1Session(ControlV1Session):
    """Thin `ControlV1Session` subclass natively serving `aio.control/v1` with `M6Policy` / `M7DeepPolicy`."""

    PRIVILEGED: bool = False

    def __init__(
        self, point_table: Mapping[str, Any], *, policy: M6Policy, device: Optional[Union[str, torch.device]] = None,
        model_name_str: Optional[str] = None, decision_mode: str = "shadow", allow_independent_mv: bool = True,
        compact_ms: bool = True,
    ) -> None:
        bridge = _M6ControlV1Bridge(policy, device=device, compact_ms=compact_ms)
        self._m6_bridge, self.m6_policy, self.device, self.cfg = bridge, bridge.policy, bridge.device, bridge.policy.cfg
        self._arch_version: str = _policy_arch_version(bridge.policy)
        super().__init__(
            point_table, policy=bridge, model_name_str=model_name_str or _policy_model_name(bridge.policy),
            decision_mode=decision_mode, allow_independent_mv=allow_independent_mv,
            policy_output_kind="v1_move", deadband=0.0, refresh_every=1,
        )
        bridge.bind_session(self)

    @classmethod
    def from_checkpoint(
        cls, point_table: Mapping[str, Any], path: Union[str, Path], *, device: Union[str, torch.device] = "cpu",
        model_name_str: Optional[str] = None, decision_mode: str = "shadow", allow_independent_mv: bool = True,
        compact_ms: bool = True, weights_only: bool = True,
    ) -> "AIOM6ControlV1Session":
        pol, meta = load_m6_or_m7_deep_checkpoint(path, device=device, weights_only=weights_only)
        return cls(
            point_table, policy=pol, device=device,
            model_name_str=model_name_str or str(meta.get("model_name") or _policy_model_name(pol)),
            decision_mode=decision_mode, allow_independent_mv=allow_independent_mv, compact_ms=compact_ms,
        )

    def clear_context(self) -> None:
        super().clear_context()
        self._m6_bridge.reset()

    def reset(self) -> None:
        self.clear_context()

    def suggest(self, as_of: str | datetime, *, decision_id: Optional[str] = None, decision_timestamps: Optional[Sequence[str | datetime]] = None) -> dict[str, Any]:
        t_now = parse_iso8601(as_of)
        out = super().suggest(as_of, decision_id=decision_id, decision_timestamps=decision_timestamps)
        out["adapter_version"], out["input_transform_version"] = M6_ADAPTER_VERSION, self._arch_version
        if t_now in self._cached_decisions:
            self._cached_decisions[t_now]["adapter_version"] = M6_ADAPTER_VERSION
            self._cached_decisions[t_now]["input_transform_version"] = self._arch_version
        return out


def load_m6_controller(
    arg: Optional[Union[str, Path]] = None, *, device: str = "cpu",
    units: Literal["physical", "normalized"] = "physical", stay: bool = True, paired: Optional[bool] = None,
    compact_ms: bool = True, delegate_unknown_dir_to_hold: bool = False, weights_only: bool = True,
) -> tuple[AIOM6PublicController, dict[str, Any]]:
    """Plugin factory for `hflash.bench.plugin:build_controller` & `scripts/dev_720_diagnostic.py --plugin`."""
    if not arg:
        raise ValueError(
            "aio.m6.controller:load_m6_controller requires --arg/--plugin-arg PATH to an M.6/M.7-Deep checkpoint"
        )
    p = Path(arg).expanduser()
    ctl = AIOM6PublicController.from_checkpoint(
        p, device=device, units=units, stay=stay, paired=paired, compact_ms=compact_ms,
        delegate_unknown_dir_to_hold=delegate_unknown_dir_to_hold, weights_only=weights_only,
    )
    return ctl, {
        "name": str(ctl.checkpoint_meta.get("model_name") or _policy_model_name(ctl.policy)),
        "class": type(ctl).__name__, "path": str(p),
        "params": m6_param_count(ctl.policy), "privileged": False, "config": ctl.cfg.to_dict(),
        "arch": _policy_arch_version(ctl.policy), "checkpoint_step": ctl.checkpoint_meta.get("checkpoint_step"),
    }


policy = load_m6_controller

__all__ = [
    "AIOM6ControlV1Session",
    "AIOM6PublicController",
    "M6_ADAPTER_VERSION",
    "is_m7_deep_checkpoint_payload",
    "load_m6_controller",
    "load_m6_or_m7_deep_checkpoint",
    "policy",
]
