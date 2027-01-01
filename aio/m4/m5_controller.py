"""Deploy-Only Pure-Neural Public Controller (`AIOM5PublicController`) & `M5ControlV1Adapter` for AIO M.5.

Constitutional deployment guarantees:
  - 100% pure neural network (`M5Policy` + `aio.m5.obs_contract/v2`): ZERO PID, ZERO MPC,
    ZERO Smith predictor, ZERO RLS/QP formulas, ZERO `M5AuxSysIDHeads`, ZERO `M5PrivilegedCritic`.
  - Strict public isolation (`PRIVILEGED = False`): NEVER imports, accepts, or references
    internal simulator batches, simulation states, or external plant specs.
  - Strict deploy-checkpoint verification: rejects any checkpoint containing training-only
    keys (`aux_heads`, `critic`, `privileged`, `sysid`) or incompatible `obs_contract`.
  - Exact `units="physical"` vs `units="normalized"` action invariance (`< 1e-5`) and
    exact `S_C x S_M` slot-permutation equivariance.
  - Deterministic `mu` readout at deploy (ZERO `deadband=0.10` paralysis!).
  - Seamlessly plugs into:
      * `hflash.bench.runner.PublicRunner`
      * `scripts/dev_720_diagnostic.py --plugin aio.m4.m5_controller:load_m5_controller --plugin-arg CKPT`
      * `scripts/eval_m5_hflash.py`
      * `hflash.admission.evaluate_admission_pack`
      * `aio.control/v1` point-table stepping via `M5ControlV1Adapter`.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import torch

from aio.m4.control_v1 import (
    INTERFACE_VERSION as CONTROL_V1_INTERFACE_VERSION,
    ControlV1Session,
    parse_iso8601,
)
from aio.m4.core_v5 import (
    M5Config,
    M5Policy,
    M5State,
    m5_model_name,
    m5_model_size,
)
from aio.m4.obs_v2 import (
    OBS_CONTRACT_V2_VERSION,
    ObsV2State,
    build_obs_v2_from_public_obs,
    build_obs_v2_step,
    parse_bound_active_scalar,
)
from hflash.protocol.obs import Obs, PublicSpec

M5_ADAPTER_VERSION: str = "aio.m5.control_v1_adapter/1.0"

_FORBIDDEN_DEPLOY_KEY_FRAGMENTS: tuple[str, ...] = (
    "aux_heads",
    "critic",
    "privileged",
    "sysid",
)

WIRED_PUBLIC_OBS_REQUIRED_KEYS: tuple[str, ...] = (
    "mv_write_auth",
    "mv_write_window_open",
    "mv_confirmed",
    "mv_issue_eligible",
    "mv_ach_same_dim",
    "mv_write_point_pos",
    "mv_write_point_lo",
    "mv_write_point_hi",
    "mv_write_point_slew_nom",
)


def validate_wired_public_obs(obs: Mapping[str, Any]) -> None:
    """Verify a wired public `Obs` carries required pre-step causal authority & readback keys."""
    missing = [k for k in WIRED_PUBLIC_OBS_REQUIRED_KEYS if k not in obs or obs[k] is None]
    if missing:
        raise ValueError(
            "Unsupported wired public observation: missing required causal public keys "
            f"{missing} (expected all of {list(WIRED_PUBLIC_OBS_REQUIRED_KEYS)})"
        )


def _assert_clean_deploy_state_dict(state_dict: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Verify a deploy state_dict contains ZERO training-only aux/critic/privileged keys."""
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise ValueError("Deploy checkpoint state_dict must be a non-empty Mapping")
    clean: dict[str, torch.Tensor] = {}
    for raw_k, val in state_dict.items():
        k = str(raw_k)
        lk = k.lower()
        for frag in _FORBIDDEN_DEPLOY_KEY_FRAGMENTS:
            if frag in lk:
                raise ValueError(
                    f"Deploy checkpoint rejected: forbidden training-only key {k!r} "
                    f"(matched {frag!r}). Export strictly via export_deploy_state_dict()."
                )
        if not isinstance(val, torch.Tensor):
            raise TypeError(f"Expected tensor weight for key {k!r}, got {type(val).__name__}")
        clean[k] = val
    return clean


def load_m5_deploy_checkpoint(
    path: Union[str, Path],
    *,
    device: Union[str, torch.device] = "cpu",
) -> tuple[M5Policy, dict[str, Any]]:
    """Load a strictly deploy-only AIO M.5 checkpoint (`best.pt` / `actor.pt`).

    Rejects any checkpoint containing training-only keys (`aux_heads`, `critic`, `privileged`,
    `sysid`, `optimizer`, `wrapper_state_dict`) or an incompatible `obs_contract`.
    """
    ckpt_path = Path(path).expanduser()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"M.5 deploy checkpoint not found: {ckpt_path}")

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected Mapping checkpoint payload in {ckpt_path}, got {type(raw).__name__}")

    # Reject raw resumable training checkpoints or leaked top-level training sections.
    for top_k in raw.keys():
        tk_low = str(top_k).lower()
        for frag in (*_FORBIDDEN_DEPLOY_KEY_FRAGMENTS, "optimizer", "wrapper_state_dict", "ema_state_dict"):
            if frag in tk_low:
                raise ValueError(
                    f"Checkpoint {ckpt_path} contains training-only section {top_k!r}; "
                    "deploy controllers accept ONLY deploy-exported checkpoints (actor.pt / best.pt)."
                )

    obs_contract = raw.get("obs_contract")
    if obs_contract is not None and str(obs_contract) != OBS_CONTRACT_V2_VERSION:
        raise ValueError(
            f"Incompatible obs_contract={obs_contract!r} in {ckpt_path}; expected {OBS_CONTRACT_V2_VERSION!r}"
        )

    cfg_raw = raw.get("config")
    if cfg_raw is None:
        raise ValueError(f"Deploy checkpoint {ckpt_path} is missing required 'config' field")
    cfg = M5Config.from_dict(cfg_raw)

    sd_raw: Optional[Mapping[str, Any]] = None
    for sd_key in ("state_dict", "actor", "policy", "model"):
        cand = raw.get(sd_key)
        if isinstance(cand, Mapping):
            sd_raw = cand
            break
    if sd_raw is None:
        raise ValueError(f"Deploy checkpoint {ckpt_path} is missing 'state_dict' mapping")

    clean_sd = _assert_clean_deploy_state_dict(sd_raw)

    dev = torch.device(device)
    policy = M5Policy(cfg)
    policy.load_state_dict(clean_sd, strict=True)
    policy.to(dev)
    policy.eval()

    meta: dict[str, Any] = {
        "model_name": str(raw.get("model_name") or m5_model_name(cfg)),
        "params": int(raw.get("params") or m5_model_size(cfg)),
        "obs_contract": OBS_CONTRACT_V2_VERSION,
        "checkpoint_step": raw.get("checkpoint_step"),
        "config": cfg.to_dict(),
        "path": str(ckpt_path),
    }
    return policy, meta


def _as_2d_tensor(
    val: Any,
    device: torch.device,
    dtype: torch.dtype,
    *,
    unbatched: bool,
) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        t = val.to(device=device, dtype=dtype if val.is_floating_point() else val.dtype)
        if t.dtype != dtype:
            t = t.to(dtype=dtype)
    else:
        t = torch.as_tensor(np.asarray(val), device=device, dtype=dtype)
    if unbatched and t.ndim == 1:
        t = t.unsqueeze(0)
    return t


def _as_3d_tensor(
    val: Any,
    device: torch.device,
    dtype: torch.dtype,
    *,
    unbatched: bool,
) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        t = val.to(device=device, dtype=dtype)
    else:
        t = torch.as_tensor(np.asarray(val), device=device, dtype=dtype)
    if unbatched and t.ndim == 2:
        t = t.unsqueeze(0)
    return t


def build_prior_v2_from_public_obs(
    obs: Mapping[str, Any],
    *,
    is_paired: bool = True,
    device: Optional[torch.device | str] = None,
    unbatched: bool = False,
) -> torch.Tensor:
    """Build pure-public `(B, C, M, 3)` edge prior `(possible_link, signed_dir, dir_known)`.

    Zero `.item()`, `.nonzero()`, or CPU syncs; strictly `S_C x S_M` equivariant.
      - Known signed link: `(1, ±1, 1)`
      - Unknown active link (unpaired or undeclared off-diagonal): `(1, 0, 0)`
      - Inactive / DV channel edge: `(0, 0, 1)`
    """
    cv_val = obs["cv_value"]
    dev = (
        torch.device(device)
        if device is not None
        else (cv_val.device if isinstance(cv_val, torch.Tensor) else torch.device("cpu"))
    )
    f32 = torch.float32
    cv_mask = _as_2d_tensor(obs["cv_mask"], dev, f32, unbatched=unbatched)
    mv_mask = _as_2d_tensor(obs["mv_mask"], dev, f32, unbatched=unbatched)
    b, c = cv_mask.shape
    m = mv_mask.shape[1]

    cv_is_dv_raw = obs.get("cv_is_dv")
    cv_is_dv = (
        _as_2d_tensor(cv_is_dv_raw, dev, f32, unbatched=unbatched)
        if cv_is_dv_raw is not None
        else torch.zeros((b, c), device=dev, dtype=f32)
    )

    active_edge = (cv_mask[:, :, None] > 0.5) & (cv_is_dv[:, :, None] <= 0.5) & (mv_mask[:, None, :] > 0.5)
    possible = active_edge.to(f32)
    signed_dir = torch.zeros((b, c, m), device=dev, dtype=f32)
    dir_known = (~active_edge).to(f32)

    if is_paired:
        pairing_raw = obs.get("pairing")
        gain_sign_raw = obs.get("gain_sign")
        pair_sign_raw = obs.get("pair_sign")

        p_link = (
            (_as_3d_tensor(pairing_raw, dev, f32, unbatched=unbatched) > 0.5) & active_edge
            if pairing_raw is not None
            else torch.zeros_like(active_edge)
        )
        if pair_sign_raw is not None:
            ps_t = _as_3d_tensor(pair_sign_raw, dev, f32, unbatched=unbatched)
            ps_nz = (ps_t.abs() > 0.5) & active_edge
            ps_sgn = ps_t.sign()
        else:
            ps_nz = torch.zeros_like(active_edge)
            ps_sgn = torch.zeros((b, c, m), device=dev, dtype=f32)

        if gain_sign_raw is not None:
            gs_t = _as_2d_tensor(gain_sign_raw, dev, f32, unbatched=unbatched)
            gs_nz = (gs_t.abs() > 0.5)[:, None, :].expand(b, c, m)
            gs_sgn = gs_t.sign()[:, None, :].expand(b, c, m)
        else:
            gs_nz = torch.zeros_like(active_edge)
            gs_sgn = torch.zeros((b, c, m), device=dev, dtype=f32)

        use_ps = ps_nz
        use_pg = (~ps_nz) & p_link & gs_nz
        signed_dir = torch.where(use_ps, ps_sgn, torch.where(use_pg, gs_sgn, signed_dir))
        dir_known = torch.where(use_ps | use_pg, torch.ones_like(dir_known), dir_known)

    return torch.stack((possible, signed_dir, dir_known), dim=-1)


def compute_public_write_auth_and_clip(
    obs: Mapping[str, Any],
    action: torch.Tensor,
    *,
    device: torch.device,
    unbatched: bool,
    use_fp64: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scale-invariant write-authority mask and bound-clipped normalized move in `[-1, 1]`.

    Pure public tensor ops (ZERO `.item()` / CPU syncs, 100% invariant between physical and normalized).

    Args:
        obs: Public observation mapping (`mv_pos`/`mv_lo`/`mv_hi`/`mv_slew` or wired write-point keys).
        action: Proposed normalized move tensor in `[-1, 1]`.
        device: Target compute device.
        unbatched: Whether `obs` inputs are unbatched 1D tensors/arrays.
        use_fp64: If `True` (default, keeps physical-unit deployment 100% bit-identical in FP64),
            run bound-clipping arithmetic in `torch.float64`. If `False`, opt-in FP32 fast path
            matching FP64 to `< 1e-6` on normalized `[0, 1]` bounds while avoiding 1:64 FP64
            throttling on Blackwell GB202 during batched search rollouts.
    """
    work_dtype = torch.float64 if use_fp64 else torch.float32
    use_wp = (
        obs.get("mv_write_point_pos") is not None
        and obs.get("mv_write_point_lo") is not None
        and obs.get("mv_write_point_hi") is not None
        and obs.get("mv_write_point_slew_nom") is not None
    )
    if use_wp:
        mv_pos = _as_2d_tensor(obs["mv_write_point_pos"], device, work_dtype, unbatched=unbatched)
        mv_lo = _as_2d_tensor(obs["mv_write_point_lo"], device, work_dtype, unbatched=unbatched)
        mv_hi = _as_2d_tensor(obs["mv_write_point_hi"], device, work_dtype, unbatched=unbatched)
        mv_slew_nom = _as_2d_tensor(obs["mv_write_point_slew_nom"], device, work_dtype, unbatched=unbatched)
        mv_slew_raw = obs.get("mv_write_point_slew")
        mv_slew = (
            _as_2d_tensor(mv_slew_raw, device, work_dtype, unbatched=unbatched)
            if mv_slew_raw is not None
            else mv_slew_nom
        )
    else:
        mv_pos = _as_2d_tensor(obs["mv_pos"], device, work_dtype, unbatched=unbatched)
        mv_lo = _as_2d_tensor(obs["mv_lo"], device, work_dtype, unbatched=unbatched)
        mv_hi = _as_2d_tensor(obs["mv_hi"], device, work_dtype, unbatched=unbatched)
        mv_slew = _as_2d_tensor(obs["mv_slew"], device, work_dtype, unbatched=unbatched)
        mv_slew_nom_raw = obs.get("mv_slew_nom")
        mv_slew_nom = (
            _as_2d_tensor(mv_slew_nom_raw, device, work_dtype, unbatched=unbatched)
            if mv_slew_nom_raw is not None
            else mv_slew
        )

    mv_mask = _as_2d_tensor(obs["mv_mask"], device, work_dtype, unbatched=unbatched)
    active_mv = mv_mask > 0.5
    # Scale-invariant pinned check relative to nominal slew (never hardcoded in raw units!)
    wp_span = (mv_hi - mv_lo).clamp_min(0.0)
    slew_scale = mv_slew_nom.clamp_min(1e-12)
    pinned = (wp_span <= 1e-9 * slew_scale) | (mv_slew <= 1e-12)
    mv_movable = active_mv & (~pinned)

    lim_raw = obs.get("mv_lim_conflict")
    lim_conflict = (
        _as_2d_tensor(lim_raw, device, work_dtype, unbatched=unbatched).clamp(0.0, 1.0)
        if lim_raw is not None
        else torch.zeros_like(mv_mask)
    )
    write_auth = mv_movable.to(work_dtype) * (1.0 - lim_conflict).clamp(0.0, 1.0)

    w_auth_raw = obs.get("mv_write_auth")
    if w_auth_raw is not None:
        write_auth = write_auth * _as_2d_tensor(w_auth_raw, device, work_dtype, unbatched=unbatched).clamp(0.0, 1.0)

    write_auth_mask = write_auth > 0.5
    issue_raw = obs.get("mv_issue_eligible")
    if issue_raw is not None:
        write_auth_mask = write_auth_mask & (_as_2d_tensor(issue_raw, device, work_dtype, unbatched=unbatched) > 0.5)
    else:
        win_raw = obs.get("mv_write_window_open")
        if win_raw is not None:
            write_auth_mask = write_auth_mask & (_as_2d_tensor(win_raw, device, work_dtype, unbatched=unbatched) > 0.5)

    a_work = torch.nan_to_num(action.to(device=device, dtype=work_dtype), nan=0.0, posinf=1.0, neginf=-1.0).clamp(
        -1.0, 1.0
    )
    a_auth = a_work * write_auth_mask.to(work_dtype)
    # Actions `a in [-1, 1]` are expressed in nominal slew (`mv_slew_nom` / `step_eng`) units matching
    # `hflash` (`linear_kernel.py` & `wiring.py`): convert to physical delta via `slew_scale` (`mv_slew_nom`)
    # BEFORE clamping by physical box bounds `[mv_lo, mv_hi]` and physical slew `±mv_slew`, so interior
    # narrow-box / gauge-scaled moves execute at exact 1.000x magnitude without `(mv_slew / mv_slew_nom)` shrinkage.
    raw_delta = a_auth * slew_scale
    if use_wp:
        up_avail = torch.minimum((mv_hi - mv_pos).clamp_min(0.0), mv_slew)
        dn_avail = torch.minimum((mv_pos - mv_lo).clamp_min(0.0), mv_slew)
        eff_delta = torch.where(
            raw_delta >= 0.0,
            torch.minimum(raw_delta, up_avail),
            torch.maximum(raw_delta, -dn_avail),
        )
    else:
        eff_delta = torch.minimum(torch.maximum(raw_delta, mv_lo - mv_pos), mv_hi - mv_pos)
        eff_delta = torch.clamp(eff_delta, -mv_slew, mv_slew)

    valid = write_auth_mask & (mv_slew_nom > 1e-12)
    clipped = torch.where(valid, (eff_delta / slew_scale).clamp(-1.0, 1.0), torch.zeros_like(eff_delta))
    if use_wp:
        # Scale-invariant write-point deadband in physical box-span units (`wp_span = mv_hi - mv_lo`),
        # NOT `mv_slew_nom`-normalized `clipped` units: snaps FP32 rail/near-zero noise cleanly to
        # exact `0.0` for `zero_delta_policy="no_send"` while remaining 100% invariant to `mv_slew_nom`
        # gauge scaling (`k_slew`) and positive affine engineering-unit transforms.
        clipped = torch.where(eff_delta.abs() <= 1e-6 * wp_span, torch.zeros_like(clipped), clipped)
    clipped = torch.nan_to_num(clipped, nan=0.0, posinf=1.0, neginf=-1.0).to(dtype=action.dtype)
    return write_auth_mask, clipped


class AIOM5PublicController:
    """Strict deploy-only `PublicController` wrapping `M5Policy` + `aio.m5.obs_contract/v2`.

    Implements `reset(spec)`, `resume(spec)`, `restart(failed_mask)`, `observe_external_step(obs, a)`,
    and `act(obs)`. Zero aux heads, zero critic, zero formulas, zero privileged state.
    """

    PRIVILEGED: bool = False

    def __init__(
        self,
        policy: M5Policy,
        *,
        device: Optional[Union[str, torch.device]] = None,
        units: Literal["physical", "normalized"] = "physical",
        stay: bool = True,
        paired: Optional[bool] = None,
        require_wired_contract: bool = False,
        checkpoint_meta: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not isinstance(policy, M5Policy):
            raise TypeError(
                f"AIOM5PublicController accepts ONLY deployable M5Policy, got {type(policy).__name__}"
            )
        if units not in ("physical", "normalized"):
            raise ValueError(f"Unsupported units={units!r}; expected 'physical' or 'normalized'")

        self.policy = policy.eval()
        if device is not None:
            self.device = torch.device(device)
            self.policy.to(self.device)
        else:
            self.device = next(self.policy.parameters()).device
        self.cfg: M5Config = self.policy.cfg
        self.default_units: Literal["physical", "normalized"] = units
        self.stay = bool(stay)
        self.paired_override = paired
        self.require_wired_contract = bool(require_wired_contract)
        self.obs_contract_version: str = OBS_CONTRACT_V2_VERSION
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
        stay: bool = True,
        paired: Optional[bool] = None,
        require_wired_contract: bool = False,
    ) -> "AIOM5PublicController":
        """Load a deploy-only M.5 checkpoint (`best.pt` / `actor.pt`) as a `PublicController`."""
        policy, meta = load_m5_deploy_checkpoint(path, device=device)
        return cls(
            policy,
            device=device,
            units=units,
            stay=stay,
            paired=paired,
            require_wired_contract=require_wired_contract,
            checkpoint_meta=meta,
        )

    def _clear_state(self) -> None:
        self._batch_shape: Optional[tuple[int, int, int]] = None
        self._obs_state: Optional[ObsV2State] = None
        self._m5_state: Optional[M5State] = None
        self._prev_req: Optional[torch.Tensor] = None
        self._unit_needs_init: Optional[torch.Tensor] = None
        self._tick: int = 0
        self.last_raw_action: Optional[torch.Tensor] = None

    def reset(self, spec: PublicSpec) -> None:
        """Reset all causal observation & recurrent pair-memory states for a fresh episode."""
        self._spec = spec
        self._clear_state()

    def clear_context(self, *, keep_plant_memory: bool = True) -> None:
        """Clear discontinuous short-term causal context across a standalone-archive boundary.

        Drops finite-difference `ObsV2State`, `_prev_req`, and short-term recurrent trajectory
        buffers (`du_ring`, `ms_e1`, `ms_e2`, `gru_h`, `hist_ring`) and forces a slow-context
        refresh on the next tick so no phantom step jump crosses a physical plant reset.
        When `keep_plant_memory=True` (default), preserves persistent excitation-gated pair
        and MV-Gram beliefs learned from the standalone archive; when `False`, clears all state.
        """
        if (not keep_plant_memory) or (self._m5_state is None):
            self._clear_state()
            return
        st = self._m5_state
        self._obs_state = None
        self._prev_req = None
        self._unit_needs_init = None
        self._m5_state = st.clear_short_term_context(keep_plant_memory=True)
        self._tick = 0

    def resume(self, spec: PublicSpec) -> None:
        """Continue an `own-stay` rollout across windows when interface matches, else reset cleanly."""
        prev = self._spec
        same_interface = (
            prev is not None
            and (spec.ncv, spec.nmv) == (prev.ncv, prev.nmv)
            and spec.units == prev.units
            and spec.paired == prev.paired
        )
        if not self.stay or not same_interface:
            self.reset(spec)
        else:
            self._spec = spec

    def restart(self, failed_mask: torch.Tensor) -> None:
        """Mark failed/tripped units for clean cold-start state reset on the next `act()`."""
        fm = failed_mask.to(device=self.device, dtype=torch.bool).reshape(-1)
        if self._batch_shape is None or fm.shape[0] != self._batch_shape[0]:
            if bool(fm.any().item()):
                self._clear_state()
            return
        if self._unit_needs_init is None:
            self._unit_needs_init = fm.clone()
        else:
            self._unit_needs_init = self._unit_needs_init | fm

    def _effective_units(self) -> Literal["physical", "normalized"]:
        if self._spec is not None and self._spec.units in ("physical", "normalized"):
            return self._spec.units  # type: ignore[return-value]
        return self.default_units

    def _is_paired(self) -> bool:
        if self.paired_override is not None:
            return bool(self.paired_override)
        if self._spec is not None:
            return bool(self._spec.paired)
        return True

    def _prepare_step_inputs(
        self,
        obs: Obs,
    ) -> tuple[bool, int, int, int, torch.device, torch.dtype]:
        if self.require_wired_contract:
            validate_wired_public_obs(obs)

        ref = obs["mv_pos"]
        in_is_torch = isinstance(ref, torch.Tensor)
        out_dev = ref.device if in_is_torch else torch.device("cpu")
        out_dtype = ref.dtype if (in_is_torch and ref.is_floating_point()) else torch.float32
        unbatched = (ref.ndim == 1) if in_is_torch else (np.asarray(ref).ndim == 1)

        cv_ref = obs["cv_value"]
        if unbatched:
            b = 1
            c = int(cv_ref.shape[0]) if isinstance(cv_ref, torch.Tensor) else int(np.asarray(cv_ref).shape[0])
            m = int(ref.shape[0]) if isinstance(ref, torch.Tensor) else int(np.asarray(ref).shape[0])
        else:
            b = int(cv_ref.shape[0]) if isinstance(cv_ref, torch.Tensor) else int(np.asarray(cv_ref).shape[0])
            c = int(cv_ref.shape[1]) if isinstance(cv_ref, torch.Tensor) else int(np.asarray(cv_ref).shape[1])
            m = int(ref.shape[1]) if isinstance(ref, torch.Tensor) else int(np.asarray(ref).shape[1])

        if self._batch_shape != (b, c, m):
            self._clear_state()
            self._batch_shape = (b, c, m)
        elif self._unit_needs_init is not None:
            rst = self._unit_needs_init
            if self._obs_state is not None:
                self._obs_state = self._obs_state.reset_mask(rst)
            if self._m5_state is not None:
                self._m5_state = self._m5_state.reset_mask(rst)
            if self._prev_req is not None:
                self._prev_req = torch.where(rst[:, None], torch.zeros_like(self._prev_req), self._prev_req)
            self._unit_needs_init = None

        return unbatched, b, c, m, out_dev, out_dtype

    @torch.no_grad()
    def act(self, obs: Obs) -> torch.Tensor:
        """Compute deterministic bounded MV action in `[-1, 1]` purely from causal public `obs`."""
        unbatched, b, _c, m, out_dev, out_dtype = self._prepare_step_inputs(obs)
        eff_units = self._effective_units()

        obs_step, next_obs_state = build_obs_v2_from_public_obs(
            obs,
            mv_req=self._prev_req,
            state=self._obs_state,
            units=eff_units,
            device=self.device,
        )
        prior_t = build_prior_v2_from_public_obs(
            obs,
            is_paired=self._is_paired(),
            device=self.device,
            unbatched=unbatched,
        )
        dt_raw = obs["dt"]
        dt_t = (
            dt_raw.to(device=self.device, dtype=torch.float32)
            if isinstance(dt_raw, torch.Tensor)
            else torch.as_tensor(dt_raw, device=self.device, dtype=torch.float32)
        )
        if dt_t.ndim == 0:
            dt_t = dt_t.reshape(1).expand(b)
        elif dt_t.numel() == 1 and b > 1:
            dt_t = dt_t.reshape(1).expand(b)
        else:
            dt_t = dt_t.reshape(b)

        mu, _log_std, next_m5_state = self.policy.step_act(obs_step, prior_t, dt_t, self._m5_state)
        a_raw = torch.nan_to_num(mu, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        write_auth_mask, clipped_req = compute_public_write_auth_and_clip(
            obs,
            a_raw,
            device=self.device,
            unbatched=unbatched,
        )
        a_auth = a_raw * write_auth_mask.to(a_raw.dtype)
        is_wired = obs.get("mv_write_auth") is not None
        out_action = clipped_req if is_wired else a_auth

        self._obs_state = next_obs_state.detach()
        self._m5_state = next_m5_state.detach()
        self._prev_req = clipped_req.detach().clone()
        self._tick += 1

        raw_out = a_auth[0] if unbatched else a_auth
        self.last_raw_action = raw_out.detach().to(device=out_dev, dtype=out_dtype)

        out = out_action[0] if unbatched else out_action
        return out.to(device=out_dev, dtype=out_dtype)

    @torch.no_grad()
    def observe_external_step(self, obs: Obs, issued_action: torch.Tensor) -> None:
        """Causally ingest one pre-handover / external-probe tick using the ACTUAL issued command.

        Warms up `ObsV2State` and `M5State` (persistent excitation-gated pair memory, cascaded
        multi-scale EMA, GRU, and temporal history ring) without overwriting the incumbent command.
        """
        unbatched, b, _c, _m, _out_dev, _out_dtype = self._prepare_step_inputs(obs)
        eff_units = self._effective_units()

        obs_step, next_obs_state = build_obs_v2_from_public_obs(
            obs,
            mv_req=self._prev_req,
            state=self._obs_state,
            units=eff_units,
            device=self.device,
        )
        prior_t = build_prior_v2_from_public_obs(
            obs,
            is_paired=self._is_paired(),
            device=self.device,
            unbatched=unbatched,
        )
        dt_raw = obs["dt"]
        dt_t = (
            dt_raw.to(device=self.device, dtype=torch.float32)
            if isinstance(dt_raw, torch.Tensor)
            else torch.as_tensor(dt_raw, device=self.device, dtype=torch.float32)
        )
        if dt_t.ndim == 0:
            dt_t = dt_t.reshape(1).expand(b)
        elif dt_t.numel() == 1 and b > 1:
            dt_t = dt_t.reshape(1).expand(b)
        else:
            dt_t = dt_t.reshape(b)

        _mu, _log_std, next_m5_state = self.policy.step_act(obs_step, prior_t, dt_t, self._m5_state)

        a_ext = _as_2d_tensor(issued_action, self.device, torch.float32, unbatched=unbatched)
        _auth_m, clipped_ext = compute_public_write_auth_and_clip(
            obs,
            a_ext,
            device=self.device,
            unbatched=unbatched,
        )
        self._obs_state = next_obs_state.detach()
        self._m5_state = next_m5_state.detach()
        self._prev_req = clipped_ext.detach().clone()
        self.last_raw_action = None
        self._tick += 1


class _M5ControlV1PolicyBridge:
    """Pure-neural `ObsV2` + `M5Policy.step_act` callback invoked directly by `ControlV1Session`.

    Delegates 100% of `aio.control/v1` event ingestion, causal filtering, staleness/freshness,
    authorization, write-window, in-flight/ack state, rate/direction limits, quantization,
    `proposed = applied + delta`, and strict refusal logic to `ControlV1Session` — replacing ONLY
    the model observation encoder (`build_obs_v2_step`, `units="physical"`) and neural forward pass!
    """

    def __init__(
        self,
        policy: M5Policy,
        *,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        if not isinstance(policy, M5Policy):
            raise TypeError(f"M.5 ControlV1 session requires deployable M5Policy, got {type(policy).__name__}")
        self.policy: M5Policy = policy.eval()
        if device is not None:
            self.device: torch.device = torch.device(device)
            self.policy.to(self.device)
        else:
            self.device = next(self.policy.parameters()).device
        self.m5_cfg: M5Config = self.policy.cfg
        self._session: Optional[ControlV1Session] = None
        self._obs_state: Optional[ObsV2State] = None
        self._m5_state: Optional[M5State] = None
        self._encoded_ticks: int = 0

    def bind_session(self, session: ControlV1Session) -> None:
        self._session = session

    def reset(self) -> None:
        self._obs_state = None
        self._m5_state = None
        self._encoded_ticks = 0

    @staticmethod
    def _finite_float(val: Any) -> Optional[float]:
        if isinstance(val, bool) or val is None:
            return None
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return None
        return fv if math.isfinite(fv) else None

    def _encode_tick(
        self,
        session: ControlV1Session,
        t_k: datetime,
        row_enc_k: Sequence[Sequence[float]],
        *,
        mv_states_live: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, M5State]:
        snap = session._causal_snapshot(t_k)
        cv_ids = session._cv_ids
        dv_ids = session._dv_ids
        mv_ids = session._mv_ids
        n_cv = len(cv_ids)
        n_dv = len(dv_ids)
        nc = n_cv + n_dv
        nm = len(mv_ids)
        dev = self.device
        f64 = torch.float64

        cv_val = torch.zeros((1, nc), device=dev, dtype=f64)
        cv_ref = torch.zeros((1, nc), device=dev, dtype=f64)
        cv_lo = torch.zeros((1, nc), device=dev, dtype=f64)
        cv_hi = torch.zeros((1, nc), device=dev, dtype=f64)
        cv_tol = torch.ones((1, nc), device=dev, dtype=f64)
        cv_band = torch.ones((1, nc), device=dev, dtype=f64)
        cv_ok = torch.zeros((1, nc), device=dev, dtype=f64)
        cv_age = torch.zeros((1, nc), device=dev, dtype=f64)
        is_zone = torch.zeros((1, nc), device=dev, dtype=f64)
        is_dv = torch.zeros((1, nc), device=dev, dtype=f64)
        cv_weight = torch.ones((1, nc), device=dev, dtype=f64)
        lo_active = torch.full((1, nc), float("nan"), device=dev, dtype=f64)
        hi_active = torch.full((1, nc), float("nan"), device=dev, dtype=f64)

        for idx, cid in enumerate(cv_ids):
            cs = session.cv_specs[cid]
            max_age = float(cs.get("max_age_s", session.default_max_age_s))
            rng = cs.get("range") or [0.0, 100.0]
            r_lo, r_hi = float(rng[0]), float(rng[1])
            span = max(1e-6, r_hi - r_lo)

            pv_rec = snap.get(f"{cid}.pv")
            pv_ok, pv_age, _ = session._is_good_fresh(pv_rec, t_k, max_age)
            fv_pv = self._finite_float(pv_rec.value) if (pv_ok and pv_rec is not None) else None
            if pv_ok and fv_pv is not None:
                cv_val[0, idx] = fv_pv
                cv_ok[0, idx] = 1.0
                cv_age[0, idx] = max(0.0, float(pv_age))
            else:
                cv_val[0, idx] = 0.0
                cv_ok[0, idx] = 0.0
                cv_age[0, idx] = max(0.0, float(pv_age)) if pv_rec is not None else 0.0

            zone_spec = cs.get("zone")
            lims = cs.get("limits") or {}
            z_lo_rec = snap.get(f"{cid}.zone_low")
            z_hi_rec = snap.get(f"{cid}.zone_high")
            is_zone_cv = isinstance(zone_spec, Mapping) or (z_lo_rec is not None) or (z_hi_rec is not None)
            if is_zone_cv:
                is_zone[0, idx] = 1.0
                z_lo_raw = self._finite_float(zone_spec.get("low")) if isinstance(zone_spec, Mapping) else None
                z_hi_raw = self._finite_float(zone_spec.get("high")) if isinstance(zone_spec, Mapping) else None
                if z_lo_rec is not None:
                    z_ok, _, _ = session._is_good_fresh(z_lo_rec, t_k, max_age)
                    z_v = self._finite_float(z_lo_rec.value) if z_ok else None
                    if z_v is not None:
                        z_lo_raw = z_v
                if z_hi_rec is not None:
                    z_ok, _, _ = session._is_good_fresh(z_hi_rec, t_k, max_age)
                    z_v = self._finite_float(z_hi_rec.value) if z_ok else None
                    if z_v is not None:
                        z_hi_raw = z_v

                lo_act_v = 1.0 if (z_lo_raw is not None) else 0.0
                hi_act_v = 1.0 if (z_hi_raw is not None) else 0.0
                lo_v = z_lo_raw if z_lo_raw is not None else r_lo
                hi_v = z_hi_raw if z_hi_raw is not None else r_hi

                if lo_act_v > 0.5 and hi_act_v > 0.5:
                    ref_v = 0.5 * (lo_v + hi_v)
                    tol_default = max(1e-6, 0.05 * abs(hi_v - lo_v))
                elif lo_act_v > 0.5:
                    ref_v = lo_v
                    tol_default = 1.0
                elif hi_act_v > 0.5:
                    ref_v = hi_v
                    tol_default = 1.0
                else:
                    ref_v = 0.0
                    tol_default = 1.0

                tol_cfg = self._finite_float(cs.get("tolerance"))
                tol_v = tol_cfg if (tol_cfg is not None and tol_cfg > 0.0) else tol_default
                lo_active[0, idx] = lo_act_v
                hi_active[0, idx] = hi_act_v
            else:
                lo_cfg = self._finite_float(lims.get("low"))
                hi_cfg = self._finite_float(lims.get("high"))
                has_lo = lo_cfg is not None
                has_hi = hi_cfg is not None
                lo_v = lo_cfg if lo_cfg is not None else r_lo
                hi_v = hi_cfg if hi_cfg is not None else r_hi
                ll_rec = snap.get(f"{cid}.limit_low")
                if ll_rec is not None:
                    ll_ok, _, _ = session._is_good_fresh(ll_rec, t_k, max_age)
                    ll_v = self._finite_float(ll_rec.value) if ll_ok else None
                    if ll_v is not None:
                        lo_v = ll_v
                        has_lo = True
                lh_rec = snap.get(f"{cid}.limit_high")
                if lh_rec is not None:
                    lh_ok, _, _ = session._is_good_fresh(lh_rec, t_k, max_age)
                    lh_v = self._finite_float(lh_rec.value) if lh_ok else None
                    if lh_v is not None:
                        hi_v = lh_v
                        has_hi = True
                if has_lo:
                    lo_active[0, idx] = 1.0
                if has_hi:
                    hi_active[0, idx] = 1.0
                tgt_rec = snap.get(f"{cid}.target")
                tgt_v = None
                if tgt_rec is not None:
                    t_ok, _, _ = session._is_good_fresh(tgt_rec, t_k, max_age)
                    if t_ok:
                        tgt_v = self._finite_float(tgt_rec.value)
                if tgt_v is None:
                    tgt_v = self._finite_float(cs.get("target"))
                ref_v = tgt_v if tgt_v is not None else 0.5 * (lo_v + hi_v)
                tol_cfg = self._finite_float(cs.get("tolerance"))
                tol_v = tol_cfg if (tol_cfg is not None and tol_cfg > 0.0) else max(1e-6, 0.05 * span)

            cv_lo[0, idx] = lo_v
            cv_hi[0, idx] = hi_v
            cv_ref[0, idx] = ref_v
            cv_tol[0, idx] = max(1e-9, tol_v)
            cv_band[0, idx] = max(1e-9, tol_v)
            cv_weight[0, idx] = max(0.0, float(cs.get("priority", 1.0)))

        for offset, did in enumerate(dv_ids):
            idx = n_cv + offset
            ds = session.dv_specs[did]
            max_age = float(ds.get("max_age_s", session.default_max_age_s))
            rng = ds.get("range") or [0.0, 100.0]
            r_lo, r_hi = float(rng[0]), float(rng[1])
            half = max(1e-9, 0.5 * (r_hi - r_lo))
            is_dv[0, idx] = 1.0
            cv_lo[0, idx] = r_lo
            cv_hi[0, idx] = r_hi
            cv_ref[0, idx] = 0.5 * (r_lo + r_hi)
            cv_band[0, idx] = half
            cv_tol[0, idx] = max(1e-9, 0.02 * half)
            cv_weight[0, idx] = 0.0
            dv_rec = snap.get(f"{did}.pv")
            dv_ok, dv_age, _ = session._is_good_fresh(dv_rec, t_k, max_age)
            fv_dv = self._finite_float(dv_rec.value) if (dv_ok and dv_rec is not None) else None
            if dv_ok and fv_dv is not None:
                cv_val[0, idx] = fv_dv
                cv_ok[0, idx] = 1.0
                cv_age[0, idx] = max(0.0, float(dv_age))

        mv_acc = torch.zeros((1, nm), device=dev, dtype=f64)
        mv_lo = torch.zeros((1, nm), device=dev, dtype=f64)
        mv_hi = torch.ones((1, nm), device=dev, dtype=f64)
        mv_slew = torch.full((1, nm), 0.1, device=dev, dtype=f64)
        mv_slew_nom = torch.full((1, nm), 0.1, device=dev, dtype=f64)
        mv_req = torch.zeros((1, nm), device=dev, dtype=f64)
        mv_ach = torch.zeros((1, nm), device=dev, dtype=f64)
        mv_ach_ok = torch.zeros((1, nm), device=dev, dtype=f64)
        mv_sat = torch.zeros((1, nm), device=dev, dtype=f64)
        mv_auth = torch.zeros((1, nm), device=dev, dtype=f64)
        mv_ack_pending = torch.zeros((1, nm), device=dev, dtype=f64)

        for j, mid in enumerate(mv_ids):
            ms = session.mv_specs[mid]
            ch = session._mv_channels[mid]
            pcap = session._mv_port_caps[mid]
            rng = ms.get("range") or [0.0, 100.0]
            lims = ms.get("limits") or {}
            nom_step = max(1e-9, float(ch.step))
            row_m = row_enc_k[nc + j]

            # Causal previous normalized request strictly from ControlV1Session (`sent` > `advisory` > proxy > 0)
            mv_req[0, j] = max(-1.0, min(1.0, float(row_m[3])))

            if mv_states_live is not None and mid in mv_states_live:
                st = mv_states_live[mid]
                lo_v = float(st["low"]) if st["low"] is not None else float(rng[0])
                hi_v = float(st["high"]) if st["high"] is not None else float(rng[1])
                base_opt = st.get("applied_base", st["base"])
                base_v = float(base_opt) if base_opt is not None else 0.0
                auth_ok = (
                    (st["reason"] is None)
                    and bool(st.get("write_window_open", True))
                    and (not bool(st.get("in_flight_busy", False)))
                )
                conf_ok = bool(st.get("confirmed", True))
                gap_sub = bool(pcap["gap_subtractable"])
                act_v = st.get("actual")
                if gap_sub and act_v is not None and base_opt is not None:
                    scale_a = float(pcap["actual_to_cmd_scale"])
                    ach_v = float(act_v) * scale_a
                    ach_ok_f = 1.0
                else:
                    ach_v = base_v
                    ach_ok_f = 0.0
                sat_f = float(row_m[6]) if ach_ok_f > 0.5 else 0.0
            else:
                max_age = float(ms.get("max_age_s", session.default_max_age_s))
                lo_v = float(lims["low"]) if lims.get("low") is not None else float(rng[0])
                hi_v = float(lims["high"]) if lims.get("high") is not None else float(rng[1])
                mlo = snap.get(f"{mid}.limit_low")
                if mlo is not None and session._is_good_fresh(mlo, t_k, max_age)[0]:
                    lv = self._finite_float(mlo.value)
                    if lv is not None:
                        lo_v = lv
                mhi = snap.get(f"{mid}.limit_high")
                if mhi is not None and session._is_good_fresh(mhi, t_k, max_age)[0]:
                    hv = self._finite_float(mhi.value)
                    if hv is not None:
                        hi_v = hv
                app_rec = snap.get(f"{mid}.applied")
                app_ok, _, _ = session._is_good_fresh(app_rec, t_k, max_age)
                fv_app = self._finite_float(app_rec.value) if (app_ok and app_rec is not None) else None
                base_v = fv_app if fv_app is not None else 0.0
                auth_ok = (fv_app is not None) and (float(row_m[8]) > 0.5)
                conf_ok = float(row_m[7]) > 0.5
                gap_sub = bool(pcap["gap_subtractable"])
                act_rec = snap.get(f"{mid}.actual") if gap_sub else None
                act_ok = (act_rec is not None) and session._is_good_fresh(act_rec, t_k, max_age)[0]
                fv_act = self._finite_float(act_rec.value) if (act_ok and act_rec is not None) else None
                if gap_sub and fv_act is not None and fv_app is not None:
                    ach_v = fv_act * float(pcap["actual_to_cmd_scale"])
                    ach_ok_f = 1.0
                else:
                    ach_v = base_v
                    ach_ok_f = 0.0
                sat_f = float(row_m[6]) if ach_ok_f > 0.5 else 0.0

            mv_acc[0, j] = base_v
            mv_lo[0, j] = lo_v
            mv_hi[0, j] = hi_v
            mv_slew_nom[0, j] = nom_step
            mv_slew[0, j] = min(nom_step, max(0.0, hi_v - lo_v))
            mv_ach[0, j] = ach_v
            mv_ach_ok[0, j] = ach_ok_f
            mv_sat[0, j] = sat_f
            mv_auth[0, j] = 1.0 if auth_ok else 0.0
            mv_ack_pending[0, j] = 0.0 if conf_ok else 1.0

        dt_t = torch.tensor([session.period_s], device=dev, dtype=torch.float32)
        obs_step, next_obs_state = build_obs_v2_step(
            cv_val=cv_val,
            cv_ref=cv_ref,
            cv_lo=cv_lo,
            cv_hi=cv_hi,
            cv_tol=cv_tol,
            cv_band=cv_band if n_dv > 0 else None,
            cv_ok=cv_ok,
            cv_age=cv_age,
            is_zone=is_zone,
            is_dv=is_dv,
            cv_weight=cv_weight,
            lo_active=lo_active,
            hi_active=hi_active,
            mv_acc=mv_acc,
            mv_lo=mv_lo,
            mv_hi=mv_hi,
            mv_slew=mv_slew,
            mv_slew_nom=mv_slew_nom,
            mv_req=mv_req,
            mv_ach=mv_ach,
            mv_ach_ok=mv_ach_ok,
            mv_sat=mv_sat,
            mv_auth=mv_auth,
            mv_ack_pending=mv_ack_pending,
            dt=dt_t,
            state=self._obs_state,
            units="physical",
        )
        prior_t = session._causal_prior(t_k).to(device=dev, dtype=torch.float32).unsqueeze(0)
        mu, log_std, next_m5_state = self.policy.step_act(obs_step, prior_t, dt_t, self._m5_state)
        self._obs_state = next_obs_state.detach()
        self._m5_state = next_m5_state.detach()
        return mu, log_std, next_m5_state

    @torch.no_grad()
    def __call__(
        self,
        history_rows: list[list[list[float]]],
        spec_enc: list[list[float]],
        as_of: datetime,
    ) -> list[float]:
        _ = spec_enc  # M.5 uses its own `aio.m5.obs_contract/v2` encoder directly on causal session state.
        session = self._session
        if session is None:
            raise RuntimeError("_M5ControlV1PolicyBridge is not bound to a ControlV1Session")

        hist_ts = session._history_timestamps
        n_hist = len(hist_ts)
        if self._encoded_ticks > n_hist:
            self.reset()

        mu_last: Optional[torch.Tensor] = None
        while self._encoded_ticks < n_hist:
            idx = self._encoded_ticks
            t_k = hist_ts[idx]
            is_live = idx == (n_hist - 1)
            mu_last, _, _ = self._encode_tick(
                session,
                t_k,
                history_rows[idx],
                mv_states_live=session._last_mv_states if is_live else None,
            )
            self._encoded_ticks += 1

        nm = len(session._mv_ids)
        if mu_last is None:
            return [0.0] * nm

        a_vec = torch.nan_to_num(mu_last[0], nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        # Convert M.5 normalized move (in `eff_slew` units, matching AIOM5PublicController) into
        # exact `v1_move` fraction of `up_avail` / `down_avail` so ControlV1Session's `apply_v1_move`
        # executes the EXACT same delta & quantization (`proposed = applied + delta`)!
        out_moves: list[float] = []
        for j, mid in enumerate(session._mv_ids):
            st = session._last_mv_states.get(mid)
            if (
                st is None
                or st["reason"] is not None
                or (not bool(st.get("write_window_open", True)))
                or bool(st.get("in_flight_busy", False))
            ):
                out_moves.append(0.0)
                continue
            nom_step = float(session._mv_channels[mid].step)
            lo_v = st["low"]
            hi_v = st["high"]
            eff_slew = (
                min(nom_step, max(0.0, float(hi_v) - float(lo_v)))
                if (lo_v is not None and hi_v is not None)
                else nom_step
            )
            raw_delta = float(a_vec[j].item()) * eff_slew
            if raw_delta > 0.0:
                up_av = float(st["up_avail"])
                out_moves.append(min(1.0, raw_delta / up_av) if up_av > 1e-12 else 0.0)
            elif raw_delta < 0.0:
                dn_av = float(st["down_avail"])
                out_moves.append(max(-1.0, raw_delta / dn_av) if dn_av > 1e-12 else 0.0)
            else:
                out_moves.append(0.0)
        return out_moves


class _M5ControlV1Session(ControlV1Session):
    """`ControlV1Session` subclass bound to an M.5 pure-neural `_M5ControlV1PolicyBridge`.

    Inherits 100% of verified `ControlV1Session` event parsing, staleness, authorization,
    write-window, rate/direction limits, quantization, `proposed = applied + delta`,
    in-flight/ack state, and refusal semantics without duplicating a single protocol rule.
    """

    PRIVILEGED: bool = False

    def __init__(
        self,
        point_table: Mapping[str, Any],
        *,
        policy: M5Policy,
        device: Optional[Union[str, torch.device]] = None,
        model_name_str: Optional[str] = None,
        decision_mode: str = "shadow",
        allow_independent_mv: bool = True,
    ) -> None:
        bridge = _M5ControlV1PolicyBridge(policy, device=device)
        self._m5_bridge: _M5ControlV1PolicyBridge = bridge
        self.m5_policy: M5Policy = bridge.policy
        self.device: torch.device = bridge.device
        self.cfg: M5Config = bridge.m5_cfg
        super().__init__(
            point_table,
            policy=bridge,
            model_name_str=model_name_str or m5_model_name(bridge.m5_cfg),
            decision_mode=decision_mode,
            allow_independent_mv=allow_independent_mv,
            policy_output_kind="v1_move",
            deadband=0.0,
            refresh_every=int(bridge.m5_cfg.refresh),
        )
        bridge.bind_session(self)

    def clear_context(self) -> None:
        super().clear_context()
        self._m5_bridge.reset()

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
        out = super().suggest(
            as_of,
            decision_id=decision_id,
            decision_timestamps=decision_timestamps,
        )
        out["adapter_version"] = M5_ADAPTER_VERSION
        out["input_transform_version"] = OBS_CONTRACT_V2_VERSION
        if t_now in self._cached_decisions:
            self._cached_decisions[t_now]["adapter_version"] = M5_ADAPTER_VERSION
            self._cached_decisions[t_now]["input_transform_version"] = OBS_CONTRACT_V2_VERSION
        return out


def make_m5_control_v1_session(
    point_table: Mapping[str, Any],
    policy: M5Policy,
    *,
    device: Optional[Union[str, torch.device]] = None,
    model_name_str: Optional[str] = None,
    decision_mode: str = "shadow",
    allow_independent_mv: bool = True,
) -> ControlV1Session:
    """Create a verified `ControlV1Session` driven by a deploy-only pure-neural `M5Policy`.

    Shares 100% of `aio.m4.control_v1.ControlV1Session` (event ingestion, staleness/freshness,
    authorization, write-window, rate/direction limits, quantization, `proposed = applied + delta`,
    in-flight/ack state, and strict refusal on missing/stale/unauthorized signals), substituting
    only the pure-neural `ObsV2` encoder and `M5Policy.step_act` forward pass.
    """
    return _M5ControlV1Session(
        point_table,
        policy=policy,
        device=device,
        model_name_str=model_name_str,
        decision_mode=decision_mode,
        allow_independent_mv=allow_independent_mv,
    )


class M5ControlV1Adapter:
    """Strict `aio.control/v1` delivery adapter delegating 100% of protocol semantics to `ControlV1Session`.

    Zero duplicated event parsing, staleness, authorization, limit/quantization, or refusal logic:
    wraps `make_m5_control_v1_session(point_table, policy, ...)` directly so every normal & abnormal
    `aio.control/v1` contract rule matches `ControlV1Session` identically while running pure-neural
    `ObsV2` + `M5Policy.step_act`.
    """

    PRIVILEGED: bool = False

    def __init__(
        self,
        point_table: Mapping[str, Any],
        *,
        policy: M5Policy,
        device: Optional[Union[str, torch.device]] = None,
        model_name_str: Optional[str] = None,
        decision_mode: str = "shadow",
        allow_independent_mv: bool = True,
    ) -> None:
        self._session: _M5ControlV1Session = _M5ControlV1Session(
            point_table,
            policy=policy,
            device=device,
            model_name_str=model_name_str,
            decision_mode=decision_mode,
            allow_independent_mv=allow_independent_mv,
        )
        self.policy: M5Policy = self._session.m5_policy
        self.device: torch.device = self._session.device
        self.cfg: M5Config = self._session.cfg

    @property
    def session(self) -> ControlV1Session:
        return self._session

    @property
    def capabilities(self) -> Any:
        return self._session.capabilities

    @property
    def model_name(self) -> str:
        return self._session.model_name

    @property
    def decision_mode(self) -> str:
        return self._session.decision_mode

    @property
    def site_id(self) -> str:
        return self._session.site_id

    @property
    def revision(self) -> str:
        return self._session.revision

    @property
    def period_s(self) -> float:
        return self._session.period_s

    @property
    def default_max_age_s(self) -> float:
        return self._session.default_max_age_s

    @property
    def ttl_s(self) -> float:
        return self._session.ttl_s

    @property
    def point_table(self) -> dict[str, Any]:
        return self._session.point_table

    @property
    def cv_specs(self) -> dict[str, dict[str, Any]]:
        return self._session.cv_specs

    @property
    def dv_specs(self) -> dict[str, dict[str, Any]]:
        return self._session.dv_specs

    @property
    def mv_specs(self) -> dict[str, dict[str, Any]]:
        return self._session.mv_specs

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
    ) -> "M5ControlV1Adapter":
        """Load a deploy-only M.5 checkpoint into a `ControlV1Session`-backed `M5ControlV1Adapter`."""
        policy, meta = load_m5_deploy_checkpoint(path, device=device)
        return cls(
            point_table,
            policy=policy,
            device=device,
            model_name_str=model_name_str or str(meta.get("model_name") or m5_model_name(policy.cfg)),
            decision_mode=decision_mode,
            allow_independent_mv=allow_independent_mv,
        )

    def clear_context(self) -> None:
        """Reset all ingested events, causal `ObsV2State`, `M5State`, and cached decisions."""
        self._session.clear_context()

    def reset(self) -> None:
        self._session.clear_context()

    def register_decision_timestamps(
        self,
        timestamps: Sequence[str | datetime],
        *,
        replace: bool = False,
    ) -> None:
        self._session.register_decision_timestamps(timestamps, replace=replace)

    def ingest(self, events: Sequence[Mapping[str, Any]]) -> None:
        """Append causal `aio.control/v1` events via `ControlV1Session.ingest`."""
        self._session.ingest(events)

    @torch.no_grad()
    def suggest(
        self,
        as_of: str | datetime,
        *,
        decision_id: Optional[str] = None,
        decision_timestamps: Optional[Sequence[str | datetime]] = None,
    ) -> dict[str, Any]:
        """Compute one idempotent `aio.control/v1` decision at causal timestamp `as_of`."""
        return self._session.suggest(
            as_of,
            decision_id=decision_id,
            decision_timestamps=decision_timestamps,
        )


def load_m5_controller(
    arg: Optional[Union[str, Path]] = None,
    *,
    device: str = "cpu",
    units: Literal["physical", "normalized"] = "physical",
    stay: bool = True,
    paired: Optional[bool] = None,
    require_wired_contract: bool = False,
) -> tuple[AIOM5PublicController, dict[str, Any]]:
    """Plugin factory for `scripts/dev_720_diagnostic.py --plugin aio.m4.m5_controller:load_m5_controller`
    and `hflash.bench.plugin.build_controller`.
    """
    if not arg:
        raise ValueError(
            "aio.m4.m5_controller:load_m5_controller requires --plugin-arg/--arg PATH to a deploy-only M.5 checkpoint"
        )
    p = Path(arg).expanduser()
    ctl = AIOM5PublicController.from_checkpoint(
        p,
        device=device,
        units=units,
        stay=stay,
        paired=paired,
        require_wired_contract=require_wired_contract,
    )
    meta: dict[str, Any] = {
        "name": m5_model_name(ctl.cfg),
        "class": type(ctl).__name__,
        "path": str(p),
        "params": m5_model_size(ctl.cfg),
        "privileged": False,
        "config": ctl.cfg.to_dict(),
        "obs_contract": OBS_CONTRACT_V2_VERSION,
        "checkpoint_step": ctl.checkpoint_meta.get("checkpoint_step"),
    }
    return ctl, meta


# Alias matching `aio.m4.hflash_controller:policy` convention.
policy = load_m5_controller

__all__ = [
    "M5_ADAPTER_VERSION",
    "WIRED_PUBLIC_OBS_REQUIRED_KEYS",
    "validate_wired_public_obs",
    "load_m5_deploy_checkpoint",
    "build_prior_v2_from_public_obs",
    "compute_public_write_auth_and_clip",
    "AIOM5PublicController",
    "make_m5_control_v1_session",
    "M5ControlV1Adapter",
    "load_m5_controller",
    "policy",
]
