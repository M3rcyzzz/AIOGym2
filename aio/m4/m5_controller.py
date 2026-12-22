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
    apply_v1_move,
    compute_v1_available_travel,
    format_iso8601,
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scale-invariant write-authority mask and bound-clipped normalized move in `[-1, 1]`.

    Pure public tensor ops (ZERO `.item()` / CPU syncs, 100% invariant between physical and normalized).
    """
    f64 = torch.float64
    use_wp = (
        obs.get("mv_write_point_pos") is not None
        and obs.get("mv_write_point_lo") is not None
        and obs.get("mv_write_point_hi") is not None
        and obs.get("mv_write_point_slew_nom") is not None
    )
    if use_wp:
        mv_pos = _as_2d_tensor(obs["mv_write_point_pos"], device, f64, unbatched=unbatched)
        mv_lo = _as_2d_tensor(obs["mv_write_point_lo"], device, f64, unbatched=unbatched)
        mv_hi = _as_2d_tensor(obs["mv_write_point_hi"], device, f64, unbatched=unbatched)
        mv_slew_nom = _as_2d_tensor(obs["mv_write_point_slew_nom"], device, f64, unbatched=unbatched)
        mv_slew_raw = obs.get("mv_write_point_slew")
        mv_slew = (
            _as_2d_tensor(mv_slew_raw, device, f64, unbatched=unbatched)
            if mv_slew_raw is not None
            else mv_slew_nom
        )
    else:
        mv_pos = _as_2d_tensor(obs["mv_pos"], device, f64, unbatched=unbatched)
        mv_lo = _as_2d_tensor(obs["mv_lo"], device, f64, unbatched=unbatched)
        mv_hi = _as_2d_tensor(obs["mv_hi"], device, f64, unbatched=unbatched)
        mv_slew = _as_2d_tensor(obs["mv_slew"], device, f64, unbatched=unbatched)
        mv_slew_nom_raw = obs.get("mv_slew_nom")
        mv_slew_nom = (
            _as_2d_tensor(mv_slew_nom_raw, device, f64, unbatched=unbatched)
            if mv_slew_nom_raw is not None
            else mv_slew
        )

    mv_mask = _as_2d_tensor(obs["mv_mask"], device, f64, unbatched=unbatched)
    active_mv = mv_mask > 0.5
    # Scale-invariant pinned check relative to nominal slew (never hardcoded in raw units!)
    slew_scale = mv_slew_nom.clamp_min(1e-12)
    pinned = ((mv_hi - mv_lo).clamp_min(0.0) <= 1e-9 * slew_scale) | (mv_slew <= 1e-12)
    mv_movable = active_mv & (~pinned)

    lim_raw = obs.get("mv_lim_conflict")
    lim_conflict = (
        _as_2d_tensor(lim_raw, device, f64, unbatched=unbatched).clamp(0.0, 1.0)
        if lim_raw is not None
        else torch.zeros_like(mv_mask)
    )
    write_auth = mv_movable.to(f64) * (1.0 - lim_conflict).clamp(0.0, 1.0)

    w_auth_raw = obs.get("mv_write_auth")
    if w_auth_raw is not None:
        write_auth = write_auth * _as_2d_tensor(w_auth_raw, device, f64, unbatched=unbatched).clamp(0.0, 1.0)

    write_auth_mask = write_auth > 0.5
    issue_raw = obs.get("mv_issue_eligible")
    if issue_raw is not None:
        write_auth_mask = write_auth_mask & (_as_2d_tensor(issue_raw, device, f64, unbatched=unbatched) > 0.5)
    else:
        win_raw = obs.get("mv_write_window_open")
        if win_raw is not None:
            write_auth_mask = write_auth_mask & (_as_2d_tensor(win_raw, device, f64, unbatched=unbatched) > 0.5)

    a_f64 = torch.nan_to_num(action.to(device=device, dtype=f64), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
    a_auth = a_f64 * write_auth_mask.to(f64)
    raw_delta = a_auth * mv_slew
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
        clipped = torch.where(clipped.abs() <= 1e-6, torch.zeros_like(clipped), clipped)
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
        self._m5_state = M5State(
            tick=0,
            has_ctx=False,
            du_ring=torch.zeros_like(st.du_ring),
            pair_fast=st.pair_fast.detach().clone(),
            u2_fast=st.u2_fast.detach().clone(),
            y2_fast=st.y2_fast.detach().clone(),
            pair_slow=st.pair_slow.detach().clone(),
            u2_slow=st.u2_slow.detach().clone(),
            y2_slow=st.y2_slow.detach().clone(),
            pair_excit=st.pair_excit.detach().clone(),
            u2_excit=st.u2_excit.detach().clone(),
            y2_excit=st.y2_excit.detach().clone(),
            excit_count=st.excit_count.detach().clone(),
            gram_fast=st.gram_fast.detach().clone(),
            gram_slow=st.gram_slow.detach().clone(),
            gram_excit=st.gram_excit.detach().clone(),
            gram_u2_fast=st.gram_u2_fast.detach().clone(),
            gram_u2_slow=st.gram_u2_slow.detach().clone(),
            gram_u2_excit=st.gram_u2_excit.detach().clone(),
            ms_e1=torch.zeros_like(st.ms_e1),
            ms_e2=torch.zeros_like(st.ms_e2),
            gru_h=torch.zeros_like(st.gru_h),
            hist_ring=None if st.hist_ring is None else torch.zeros_like(st.hist_ring),
            cached_edge=torch.zeros_like(st.cached_edge),
            cached_ctx_cv=torch.zeros_like(st.cached_ctx_cv),
            cached_ctx_mv=torch.zeros_like(st.cached_ctx_mv),
        )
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
        self._tick += 1


class M5ControlV1Adapter:
    """Public `aio.control/v1` point-table session adapter wrapping deploy-only `M5Policy`.

    Matches `ControlV1Session`'s public point-table lifecycle (`ingest`, `suggest`, `clear_context`,
    `from_checkpoint`) while feeding `aio.m5.obs_contract/v2` strictly from causal site events.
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
    ) -> None:
        if str(point_table.get("version", "")) != CONTROL_V1_INTERFACE_VERSION:
            raise ValueError(
                f"Unsupported point_table version={point_table.get('version')!r}; "
                f"expected {CONTROL_V1_INTERFACE_VERSION!r}"
            )
        if decision_mode not in ("replay", "shadow", "advisory"):
            raise ValueError(f"Unsupported decision_mode={decision_mode!r}")
        if not isinstance(policy, M5Policy):
            raise TypeError(f"M5ControlV1Adapter requires deployable M5Policy, got {type(policy).__name__}")

        self.policy = policy.eval()
        if device is not None:
            self.device = torch.device(device)
            self.policy.to(self.device)
        else:
            self.device = next(self.policy.parameters()).device
        self.cfg: M5Config = self.policy.cfg
        self.model_name: str = model_name_str or m5_model_name(self.cfg)
        self.decision_mode = str(decision_mode)

        self.site_id = str(point_table["id"])
        self.revision = str(point_table["revision"])
        self.period_s = float(point_table["period_s"])
        self.default_max_age_s = float(point_table["max_age_s"])
        self.ttl_s = float(point_table.get("ttl_s", self.period_s))
        if self.period_s <= 0.0 or self.default_max_age_s <= 0.0 or self.ttl_s <= 0.0:
            raise ValueError("period_s, max_age_s, and ttl_s must be > 0")

        self.point_table = dict(point_table)
        self.cv_specs: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in (point_table.get("cv") or {}).items() if v.get("enabled", True)
        }
        self.dv_specs: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in (point_table.get("dv") or {}).items() if v.get("enabled", True)
        }
        self.mv_specs: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in (point_table.get("mv") or {}).items() if v.get("enabled", True)
        }
        if not self.cv_specs or not self.mv_specs:
            raise ValueError("point_table must define at least one enabled CV and one enabled MV")

        self._cv_ids: tuple[str, ...] = tuple(self.cv_specs.keys())
        self._dv_ids: tuple[str, ...] = tuple(self.dv_specs.keys())
        self._mv_ids: tuple[str, ...] = tuple(self.mv_specs.keys())
        self._links_raw: list[dict[str, Any]] = [dict(x) for x in (point_table.get("links") or ())]

        self._events: list[tuple[datetime, datetime, int, str, Any, str]] = []
        self._event_seq: int = 0
        self._obs_state: Optional[ObsV2State] = None
        self._m5_state: Optional[M5State] = None
        self._prev_req: Optional[torch.Tensor] = None
        self._cached_decisions: dict[datetime, dict[str, Any]] = {}
        self._decision_seq: int = 0

    @classmethod
    def from_checkpoint(
        cls,
        point_table: Mapping[str, Any],
        path: Union[str, Path],
        *,
        device: Union[str, torch.device] = "cpu",
        model_name_str: Optional[str] = None,
        decision_mode: str = "shadow",
    ) -> "M5ControlV1Adapter":
        """Load a deploy-only M.5 checkpoint into an `M5ControlV1Adapter` session."""
        policy, meta = load_m5_deploy_checkpoint(path, device=device)
        return cls(
            point_table,
            policy=policy,
            device=device,
            model_name_str=model_name_str or str(meta.get("model_name") or m5_model_name(policy.cfg)),
            decision_mode=decision_mode,
        )

    def clear_context(self) -> None:
        """Reset all ingested events, causal `ObsV2State`, `M5State`, and cached decisions."""
        self._events.clear()
        self._event_seq = 0
        self._obs_state = None
        self._m5_state = None
        self._prev_req = None
        self._cached_decisions.clear()
        self._decision_seq = 0

    def reset(self) -> None:
        self.clear_context()

    def ingest(self, events: Sequence[Mapping[str, Any]]) -> None:
        """Append causal `aio.control/v1` events (`signal`, `value`, `quality`, `sampled_at`, `available_at`)."""
        for ev in events:
            sig = str(ev["signal"])
            t_samp = parse_iso8601(ev["sampled_at"])
            t_avail = parse_iso8601(ev.get("available_at", ev["sampled_at"]))
            if t_avail < t_samp:
                t_avail = t_samp
            qual = str(ev.get("quality", "good")).lower()
            seq = int(ev.get("sequence", self._event_seq))
            self._event_seq += 1
            self._events.append((t_samp, t_avail, seq, sig, ev.get("value"), qual))

    def _causal_snapshot(self, as_of: datetime) -> dict[str, tuple[datetime, Any, str]]:
        """Return latest causal reading `(sampled_at, value, quality)` per signal with `available_at <= as_of`."""
        best: dict[str, tuple[datetime, int, Any, str]] = {}
        for t_samp, t_avail, seq, sig, val, qual in self._events:
            if t_avail > as_of or t_samp > as_of:
                continue
            prev = best.get(sig)
            if prev is None or (t_samp, seq) >= (prev[0], prev[1]):
                best[sig] = (t_samp, seq, val, qual)
        return {sig: (ts, val, q) for sig, (ts, _seq, val, q) in best.items()}

    def _build_prior_tensor(self) -> torch.Tensor:
        nc = len(self._cv_ids) + len(self._dv_ids)
        nm = len(self._mv_ids)
        cv_pos = {cid: i for i, cid in enumerate(self._cv_ids)}
        mv_pos = {mid: j for j, mid in enumerate(self._mv_ids)}
        possible = torch.zeros((1, nc, nm), device=self.device, dtype=torch.float32)
        signed = torch.zeros((1, nc, nm), device=self.device, dtype=torch.float32)
        known = torch.ones((1, nc, nm), device=self.device, dtype=torch.float32)
        # Active controlled CV x MV pairs default to (1, 0, 0) (unknown link/direction); DVs stay (0, 0, 1).
        if self._cv_ids and nm > 0:
            possible[:, : len(self._cv_ids), :] = 1.0
            known[:, : len(self._cv_ids), :] = 0.0
        for lnk in self._links_raw:
            f_id = str(lnk.get("from", ""))
            t_id = str(lnk.get("to", ""))
            if f_id not in mv_pos or t_id not in cv_pos:
                continue
            ci = cv_pos[t_id]
            mj = mv_pos[f_id]
            d_raw = str(lnk.get("direction", "unknown")).strip().lower()
            if d_raw in ("positive", "pos", "+", "+1", "1"):
                possible[0, ci, mj] = 1.0
                signed[0, ci, mj] = 1.0
                known[0, ci, mj] = 1.0
            elif d_raw in ("negative", "neg", "-", "-1"):
                possible[0, ci, mj] = 1.0
                signed[0, ci, mj] = -1.0
                known[0, ci, mj] = 1.0
            elif d_raw in ("none", "no_link", "0"):
                possible[0, ci, mj] = 0.0
                signed[0, ci, mj] = 0.0
                known[0, ci, mj] = 1.0
        return torch.stack((possible, signed, known), dim=-1)

    @staticmethod
    def _num_val(val: Any, default: float) -> tuple[float, bool]:
        if isinstance(val, bool) or val is None:
            return float(default), False
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return float(default), False
        if not math.isfinite(fv):
            return float(default), False
        return fv, True

    @torch.no_grad()
    def suggest(self, as_of: str | datetime) -> dict[str, Any]:
        """Compute one idempotent `aio.control/v1` decision at causal timestamp `as_of`."""
        t_now = parse_iso8601(as_of)
        if t_now in self._cached_decisions:
            return dict(self._cached_decisions[t_now])

        snap = self._causal_snapshot(t_now)
        all_rows = list(self._cv_ids) + list(self._dv_ids)
        nc = len(all_rows)
        nm = len(self._mv_ids)
        dev = self.device
        f64 = torch.float64

        cv_val = torch.zeros((1, nc), device=dev, dtype=f64)
        cv_ref = torch.zeros((1, nc), device=dev, dtype=f64)
        cv_lo = torch.zeros((1, nc), device=dev, dtype=f64)
        cv_hi = torch.zeros((1, nc), device=dev, dtype=f64)
        cv_tol = torch.ones((1, nc), device=dev, dtype=f64)
        cv_ok = torch.zeros((1, nc), device=dev, dtype=f64)
        cv_age = torch.zeros((1, nc), device=dev, dtype=f64)
        is_zone = torch.zeros((1, nc), device=dev, dtype=f64)
        is_dv = torch.zeros((1, nc), device=dev, dtype=f64)
        cv_weight = torch.ones((1, nc), device=dev, dtype=f64)
        lo_active = torch.full((1, nc), float("nan"), device=dev, dtype=f64)
        hi_active = torch.full((1, nc), float("nan"), device=dev, dtype=f64)

        def _lookup_sig(*candidates: Any) -> Optional[tuple[datetime, Any, str]]:
            for cand in candidates:
                if isinstance(cand, str) and cand and cand in snap:
                    return snap[cand]
            return None

        for idx, cid in enumerate(self._cv_ids):
            sp = self.cv_specs[cid]
            rng = sp.get("range") or [0.0, 100.0]
            r_lo, r_hi = float(rng[0]), float(rng[1])
            span = max(1e-6, r_hi - r_lo)
            max_age = float(sp.get("max_age_s", self.default_max_age_s))
            rec = _lookup_sig(f"{cid}.pv", sp.get("pv"), f"{cid}.PV")
            if rec is not None:
                ts_r, v_r, q_r = rec
                age_s = max(0.0, (t_now - ts_r).total_seconds())
                fv, ok_num = self._num_val(v_r, 0.0)
                ok_flag = ok_num and (q_r == "good") and (age_s <= max_age)
                cv_val[0, idx] = fv if ok_flag else 0.0
                cv_ok[0, idx] = 1.0 if ok_flag else 0.0
                cv_age[0, idx] = age_s
            else:
                cv_val[0, idx] = 0.0

            zone_spec = sp.get("zone")
            lims = sp.get("limits") or {}
            z_lo_ev = snap.get(f"{cid}.zone_low")
            z_hi_ev = snap.get(f"{cid}.zone_high")
            is_zone_cv = isinstance(zone_spec, Mapping) or (z_lo_ev is not None) or (z_hi_ev is not None)
            if is_zone_cv:
                is_zone[0, idx] = 1.0
                z_lo_raw: Optional[float] = None
                z_hi_raw: Optional[float] = None
                if isinstance(zone_spec, Mapping):
                    if zone_spec.get("low") is not None:
                        v_lo, ok_lo = self._num_val(zone_spec.get("low"), 0.0)
                        if ok_lo:
                            z_lo_raw = v_lo
                    if zone_spec.get("high") is not None:
                        v_hi, ok_hi = self._num_val(zone_spec.get("high"), 0.0)
                        if ok_hi:
                            z_hi_raw = v_hi
                if z_lo_ev is not None:
                    ts_z, v_z, q_z = z_lo_ev
                    if q_z == "good" and max(0.0, (t_now - ts_z).total_seconds()) <= max_age:
                        v_lo, ok_lo = self._num_val(v_z, 0.0)
                        if ok_lo:
                            z_lo_raw = v_lo
                if z_hi_ev is not None:
                    ts_z, v_z, q_z = z_hi_ev
                    if q_z == "good" and max(0.0, (t_now - ts_z).total_seconds()) <= max_age:
                        v_hi, ok_hi = self._num_val(v_z, 0.0)
                        if ok_hi:
                            z_hi_raw = v_hi

                # Single-point public bound-activity contract: explicit override > zone bound presence (None = inactive!)
                if "lo_active" in sp and sp["lo_active"] is not None:
                    lo_act_v = parse_bound_active_scalar(sp["lo_active"])
                elif isinstance(zone_spec, Mapping) and "lo_active" in zone_spec and zone_spec["lo_active"] is not None:
                    lo_act_v = parse_bound_active_scalar(zone_spec["lo_active"])
                else:
                    lo_act_v = 1.0 if (z_lo_raw is not None) else 0.0

                if "hi_active" in sp and sp["hi_active"] is not None:
                    hi_act_v = parse_bound_active_scalar(sp["hi_active"])
                elif isinstance(zone_spec, Mapping) and "hi_active" in zone_spec and zone_spec["hi_active"] is not None:
                    hi_act_v = parse_bound_active_scalar(zone_spec["hi_active"])
                else:
                    hi_act_v = 1.0 if (z_hi_raw is not None) else 0.0

                lo_en_c = (not math.isfinite(lo_act_v)) or (lo_act_v > 0.5)
                hi_en_c = (not math.isfinite(hi_act_v)) or (hi_act_v > 0.5)
                lo_v = z_lo_raw if z_lo_raw is not None else r_lo
                hi_v = z_hi_raw if z_hi_raw is not None else r_hi

                if lo_en_c and hi_en_c:
                    ref_v = 0.5 * (lo_v + hi_v)
                    tol_default = max(1e-6, 0.05 * abs(hi_v - lo_v))
                elif lo_en_c:
                    ref_v = lo_v
                    tol_default = 1.0
                elif hi_en_c:
                    ref_v = hi_v
                    tol_default = 1.0
                else:
                    ref_v = 0.0
                    tol_default = 1.0

                if sp.get("tolerance") is not None:
                    tol_v, ok_t = self._num_val(sp.get("tolerance"), tol_default)
                    if not ok_t:
                        tol_v = tol_default
                else:
                    tol_v = tol_default
                lo_active[0, idx] = lo_act_v
                hi_active[0, idx] = hi_act_v
            else:
                has_lim_lo = lims.get("low") is not None
                has_lim_hi = lims.get("high") is not None
                lo_v = float(lims["low"]) if has_lim_lo else r_lo
                hi_v = float(lims["high"]) if has_lim_hi else r_hi
                lim_lo_ev = snap.get(f"{cid}.limit_low")
                if lim_lo_ev is not None and lim_lo_ev[2] == "good":
                    v_ll, ok_ll = self._num_val(lim_lo_ev[1], lo_v)
                    if ok_ll:
                        lo_v = v_ll
                        has_lim_lo = True
                lim_hi_ev = snap.get(f"{cid}.limit_high")
                if lim_hi_ev is not None and lim_hi_ev[2] == "good":
                    v_lh, ok_lh = self._num_val(lim_hi_ev[1], hi_v)
                    if ok_lh:
                        hi_v = v_lh
                        has_lim_hi = True
                if "lo_active" in sp and sp["lo_active"] is not None:
                    lo_active[0, idx] = parse_bound_active_scalar(sp["lo_active"])
                elif has_lim_lo:
                    lo_active[0, idx] = 1.0
                if "hi_active" in sp and sp["hi_active"] is not None:
                    hi_active[0, idx] = parse_bound_active_scalar(sp["hi_active"])
                elif has_lim_hi:
                    hi_active[0, idx] = 1.0
                tgt_raw = sp.get("target")
                tgt_ev = _lookup_sig(f"{cid}.target", tgt_raw if isinstance(tgt_raw, str) else None)
                if tgt_ev is not None and tgt_ev[2] == "good":
                    ref_v, _ = self._num_val(tgt_ev[1], 0.5 * (lo_v + hi_v))
                else:
                    ref_v, _ = self._num_val(tgt_raw, 0.5 * (lo_v + hi_v))
                tol_v = float(sp.get("tolerance", max(1e-6, 0.05 * span)))

            cv_lo[0, idx] = lo_v
            cv_hi[0, idx] = hi_v
            cv_ref[0, idx] = ref_v
            cv_tol[0, idx] = max(1e-9, tol_v)
            cv_weight[0, idx] = max(0.0, float(sp.get("priority", 1.0)))

        cv_band = torch.zeros((1, nc), device=dev, dtype=f64)
        has_cv_band = False
        for offset, did in enumerate(self._dv_ids):
            idx = len(self._cv_ids) + offset
            sp = self.dv_specs[did]
            rng = sp.get("range") or [0.0, 100.0]
            r_lo, r_hi = float(rng[0]), float(rng[1])
            span = max(1e-6, r_hi - r_lo)
            max_age = float(sp.get("max_age_s", self.default_max_age_s))
            rec = _lookup_sig(f"{did}.pv", sp.get("pv"), f"{did}.PV")
            is_dv[0, idx] = 1.0
            cv_lo[0, idx] = r_lo
            cv_hi[0, idx] = r_hi
            cv_ref[0, idx] = 0.5 * (r_lo + r_hi)
            if sp.get("tolerance") is not None:
                tol_dv, ok_td = self._num_val(sp.get("tolerance"), max(1e-9, 0.1 * span))
                cv_tol[0, idx] = max(1e-9, tol_dv if ok_td else 0.1 * span)
            else:
                cv_tol[0, idx] = max(1e-9, 0.1 * span)
            cv_band[0, idx] = max(1e-9, 0.5 * span)
            has_cv_band = True
            cv_weight[0, idx] = 0.0
            if rec is not None:
                ts_r, v_r, q_r = rec
                age_s = max(0.0, (t_now - ts_r).total_seconds())
                fv, ok_num = self._num_val(v_r, 0.0)
                ok_dv = ok_num and (q_r == "good") and (age_s <= max_age)
                cv_val[0, idx] = fv if ok_dv else 0.0
                cv_ok[0, idx] = 1.0 if ok_dv else 0.0
                cv_age[0, idx] = age_s
        if has_cv_band:
            for idx in range(len(self._cv_ids)):
                cv_band[0, idx] = cv_tol[0, idx]

        mv_acc = torch.zeros((1, nm), device=dev, dtype=f64)
        mv_lo = torch.zeros((1, nm), device=dev, dtype=f64)
        mv_hi = torch.ones((1, nm), device=dev, dtype=f64)
        mv_slew = torch.full((1, nm), 0.1, device=dev, dtype=f64)
        mv_ach = torch.zeros((1, nm), device=dev, dtype=f64)
        mv_ach_ok = torch.zeros((1, nm), device=dev, dtype=f64)
        mv_auth = torch.ones((1, nm), device=dev, dtype=f64)
        mv_meta: list[dict[str, Any]] = []

        for j, mid in enumerate(self._mv_ids):
            sp = self.mv_specs[mid]
            rng = sp.get("range") or [0.0, 100.0]
            lims = sp.get("limits") or {}
            lo_v = float(lims["low"]) if lims.get("low") is not None else float(rng[0])
            hi_v = float(lims["high"]) if lims.get("high") is not None else float(rng[1])
            mv_llo_ev = snap.get(f"{mid}.limit_low")
            if mv_llo_ev is not None and mv_llo_ev[2] == "good":
                v_mll, ok_mll = self._num_val(mv_llo_ev[1], lo_v)
                if ok_mll:
                    lo_v = v_mll
            mv_lhi_ev = snap.get(f"{mid}.limit_high")
            if mv_lhi_ev is not None and mv_lhi_ev[2] == "good":
                v_mlh, ok_mlh = self._num_val(mv_lhi_ev[1], hi_v)
                if ok_mlh:
                    hi_v = v_mlh
            ms_raw = sp.get("max_step")
            if isinstance(ms_raw, Mapping):
                step_dn = float(ms_raw.get("down", ms_raw.get("up", 0.1 * max(1e-6, hi_v - lo_v))))
                step_up = float(ms_raw.get("up", step_dn))
            elif ms_raw is not None:
                step_dn = step_up = float(ms_raw)
            else:
                step_dn = step_up = 0.1 * max(1e-6, hi_v - lo_v)
            nom_step = max(1e-9, max(step_dn, step_up))

            app_rec = _lookup_sig(f"{mid}.applied", sp.get("applied"), f"{mid}.APPLIED")
            base_v = 0.5 * (lo_v + hi_v)
            base_ok = False
            if app_rec is not None:
                fv, ok_n = self._num_val(app_rec[1], base_v)
                if ok_n and app_rec[2] == "good":
                    base_v = fv
                    base_ok = True

            auth_ok = base_ok
            wa_rec = _lookup_sig(f"{mid}.write_allowed", sp.get("write_allowed"))
            if wa_rec is not None:
                wval = wa_rec[1]
                if isinstance(wval, bool):
                    auth_ok = auth_ok and wval
                elif isinstance(wval, (int, float)):
                    auth_ok = auth_ok and (float(wval) > 0.5)
            win_rec = snap.get(f"{mid}.write_window_open")
            if win_rec is not None:
                win_val = win_rec[1]
                if isinstance(win_val, bool):
                    auth_ok = auth_ok and win_val
                elif isinstance(win_val, (int, float)):
                    auth_ok = auth_ok and (float(win_val) > 0.5)
            mode_rec = _lookup_sig(f"{mid}.mode", sp.get("mode"))
            if mode_rec is not None:
                mval = str(mode_rec[1]).strip().lower()
                if mval in ("manual", "local", "local_manual", "off", "inhibited"):
                    auth_ok = False

            ach_v = base_v
            ach_ok_f = 0.0
            if sp.get("actual_source") != "none_unobserved":
                a_rec = _lookup_sig(f"{mid}.actual", sp.get("actual"))
                if a_rec is not None:
                    afv, a_ok_n = self._num_val(a_rec[1], base_v)
                    if a_ok_n and a_rec[2] == "good":
                        ach_v = afv
                        ach_ok_f = 1.0

            mv_acc[0, j] = base_v
            mv_lo[0, j] = lo_v
            mv_hi[0, j] = hi_v
            mv_slew[0, j] = nom_step
            mv_ach[0, j] = ach_v
            mv_ach_ok[0, j] = ach_ok_f
            mv_auth[0, j] = 1.0 if auth_ok else 0.0
            mv_meta.append(
                {
                    "mid": mid,
                    "base": base_v,
                    "base_ok": base_ok,
                    "auth_ok": auth_ok,
                    "low": lo_v,
                    "high": hi_v,
                    "step_up": step_up,
                    "step_down": step_dn,
                    "nom_step": nom_step,
                    "resolution": sp.get("resolution"),
                    "unit": str(sp.get("unit", "eu")),
                }
            )

        dt_t = torch.tensor([self.period_s], device=dev, dtype=torch.float32)
        obs_step, next_obs_state = build_obs_v2_step(
            cv_val=cv_val,
            cv_ref=cv_ref,
            cv_lo=cv_lo,
            cv_hi=cv_hi,
            cv_tol=cv_tol,
            cv_band=cv_band if has_cv_band else None,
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
            mv_slew_nom=mv_slew,
            mv_req=self._prev_req,
            mv_ach=mv_ach,
            mv_ach_ok=mv_ach_ok,
            mv_auth=mv_auth,
            dt=dt_t,
            state=self._obs_state,
            units="physical",
        )
        prior_t = self._build_prior_tensor()
        mu, _log_std, next_m5_state = self.policy.step_act(obs_step, prior_t, dt_t, self._m5_state)
        a_vec = torch.nan_to_num(mu[0], nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)

        self._obs_state = next_obs_state.detach()
        self._m5_state = next_m5_state.detach()

        req_next = torch.zeros((1, nm), device=dev, dtype=torch.float32)
        moves_out: dict[str, dict[str, Any]] = {}
        for j, st in enumerate(mv_meta):
            mid = st["mid"]
            if not st["base_ok"]:
                moves_out[mid] = dict(
                    status="hold",
                    base=round(st["base"], 10),
                    move=0.0,
                    delta=0.0,
                    proposed=round(st["base"], 10),
                    unit=st["unit"],
                    reason="missing_applied",
                )
                continue
            if not st["auth_ok"]:
                moves_out[mid] = dict(
                    status="hold",
                    base=round(st["base"], 10),
                    move=0.0,
                    delta=0.0,
                    proposed=round(st["base"], 10),
                    unit=st["unit"],
                    reason="write_not_allowed",
                )
                continue
            dn_avail, up_avail = compute_v1_available_travel(
                base=st["base"],
                low=st["low"],
                high=st["high"],
                max_step={"down": st["step_down"], "up": st["step_up"]},
                max_rate=None,
                elapsed_s=self.period_s,
                allow_down=True,
                allow_up=True,
            )
            a_j = float(a_vec[j].item())
            proposed, delta, q_reason = apply_v1_move(
                base=st["base"],
                move=a_j,
                down_avail=dn_avail,
                up_avail=up_avail,
                low=st["low"],
                high=st["high"],
                resolution=st["resolution"],
            )
            if abs(delta) <= 1e-12:
                moves_out[mid] = dict(
                    status="hold",
                    base=round(st["base"], 10),
                    move=0.0,
                    delta=0.0,
                    proposed=round(st["base"], 10),
                    unit=st["unit"],
                    reason=q_reason or "active_hold",
                )
            else:
                eff_move = (delta / up_avail) if (delta > 0.0 and up_avail > 0.0) else (
                    (delta / dn_avail) if (delta < 0.0 and dn_avail > 0.0) else 0.0
                )
                eff_move = round(max(-1.0, min(1.0, eff_move)), 8)
                req_next[0, j] = max(-1.0, min(1.0, float(delta) / float(st["nom_step"])))
                moves_out[mid] = dict(
                    status="suggest",
                    base=round(st["base"], 10),
                    move=eff_move,
                    delta=delta,
                    proposed=proposed,
                    unit=st["unit"],
                )

        self._prev_req = req_next.detach()
        self._decision_seq += 1
        dec_id = f"{self.site_id}-m5-{self._decision_seq:06d}"
        out: dict[str, Any] = dict(
            id=self.site_id,
            revision=self.revision,
            model=self.model_name,
            interface_version=CONTROL_V1_INTERFACE_VERSION,
            adapter_version=M5_ADAPTER_VERSION,
            input_transform_version=OBS_CONTRACT_V2_VERSION,
            decision_id=dec_id,
            as_of=format_iso8601(t_now),
            valid_until=format_iso8601(t_now + timedelta(seconds=self.ttl_s)),
            decision_mode=self.decision_mode,
            moves=moves_out,
        )
        self._cached_decisions[t_now] = out
        return dict(out)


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
    "M5ControlV1Adapter",
    "load_m5_controller",
    "policy",
]
