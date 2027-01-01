"""Hflash `PublicController` adapter (`AIOM4PublicController`) for AIO M.4 (`DirectPolicy`).

Constitutional deployment guarantees:
  - 100% pure neural network (`DirectPolicy`): ZERO PID/MPC/Smith/QP formulas, ZERO RLS,
    ZERO world/value decoders at deploy.
  - Strict public isolation (`PRIVILEGED = False`): NEVER imports, accepts, or references
    `ProcessBatch`, `SimState`, or `ExternalPlantSpec`. Passes `_contains_forbidden_ref`
    at `fresh`, `after_reset`, and `after_act`.
  - Exact `S_C x S_M` slot-permutation equivariance under `apply_permutation` / `unpermute_action`.
  - Seamless support for both `units="normalized"` and `units="physical"` (with fixed-origin
    causal coordinate framing), paired & unpaired graphs (`pairing`, `pair_sign`, `gain_sign`),
    tracked / zone / DV channels, optional `mv_achieved` readbacks, pinned/masked MVs, and
    continuous multi-window `own-stay` (`resume` + partial-unit `restart`).
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import numpy as np
import torch

from aio.m4.core import DirectPolicy, F_REC, F_SPEC, F_SPEC_V3, decode, fast_inputs, load_m4_actor, model_name
from aio.m4.obs_contract import (
    DEFAULT_MAX_AGE_DT_MULT,
    DEFAULT_MAX_AGE_MIN_S,
    ObsContract,
    build_obs_contract,
    parse_obs_contract,
)
from hflash.protocol.obs import Obs, PublicSpec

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
    """Verify a wired public `Obs` carries required pre-step causal authority & readback keys (#558)."""
    missing = [k for k in WIRED_PUBLIC_OBS_REQUIRED_KEYS if k not in obs or obs[k] is None]
    if missing:
        raise ValueError(
            "Unsupported wired public observation: missing required causal public keys "
            f"{missing} (expected all of {list(WIRED_PUBLIC_OBS_REQUIRED_KEYS)})"
        )


def _to_tensor(
    val: Any,
    device: torch.device,
    dtype: torch.dtype,
    *,
    unbatched: bool = False,
    expected_ndim_batched: Optional[int] = None,
) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        t = val.to(device=device, dtype=dtype if val.is_floating_point() else val.dtype)
    else:
        t = torch.as_tensor(np.asarray(val), device=device, dtype=dtype)
    if unbatched and expected_ndim_batched is not None and t.ndim == expected_ndim_batched - 1:
        t = t.unsqueeze(0)
    return t


def _infer_units_from_obs(
    obs: Mapping[str, Any],
    cv_band: torch.Tensor,
    cv_target: torch.Tensor,
    cv_mask: torch.Tensor,
    mv_lo: torch.Tensor,
    mv_hi: torch.Tensor,
    mv_mask: torch.Tensor,
) -> str:
    mv_act = mv_mask > 0.5
    cv_act = cv_mask > 0.5
    mv_norm = (
        True
        if not bool(mv_act.any().item())
        else bool(
            (
                (((mv_lo + 1.0).abs() <= 1e-3) & ((mv_hi - 1.0).abs() <= 1e-3))
                | ((mv_lo.abs() <= 1e-6) & (mv_hi.abs() <= 1e-6))
            )[mv_act]
            .all()
            .item()
        )
    )
    cv_norm = (
        True
        if not bool(cv_act.any().item())
        else bool((((cv_band - 1.0).abs() <= 1e-3) & (cv_target.abs() <= 1e-3))[cv_act].all().item())
    )
    return "normalized" if (mv_norm and cv_norm) else "physical"


def _build_prior(
    *,
    cv_mask: torch.Tensor,
    cv_is_dv: torch.Tensor,
    mv_mask: torch.Tensor,
    pairing: torch.Tensor,
    gain_sign: torch.Tensor,
    pair_sign: Optional[torch.Tensor],
    is_paired: bool,
    known_no_link: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Map public `pairing` / `pair_sign` / `gain_sign` into M.4's `(B, C, M, 3)` prior tensor.

    Encoding of each edge `(possible_link, signed_dir, dir_known)`:
      - Unknown link/direction:      `(1,  0, 0)` (all undeclared active non-DV CV x active MV
                                                   pairs, and declared pairs with unknown sign)
      - Known signed direct link:    `(1, ±1, 1)` (declared paired/pair_sign links with known sign)
      - Confirmed no direct link:    `(0,  0, 1)` (ONLY padded/inactive channels, DV channels, or
                                                   pairs explicitly excluded via `known_no_link`)
    Hflash `pairing` declares primary pairings only—not proof of zero cross-coupling—so undeclared
    active off-diagonal pairs remain `(1, 0, 0)` rather than `(0, 0, 1)`.
    Strictly equivariant under `S_C x S_M` slot permutations.
    """
    b, c = cv_mask.shape
    m = mv_mask.shape[1]
    dtype = cv_mask.dtype
    device = cv_mask.device

    active_edge = (cv_mask[:, :, None] > 0.5) & (cv_is_dv[:, :, None] <= 0.5) & (mv_mask[:, None, :] > 0.5)
    possible = active_edge.to(dtype)
    signed_dir = torch.zeros((b, c, m), device=device, dtype=dtype)
    dir_known = (~active_edge).to(dtype)

    if is_paired:
        p_link = (pairing > 0.5) & active_edge
        if pair_sign is not None:
            ps_nz = (pair_sign.abs() > 0.5) & active_edge
            ps_sgn = pair_sign.sign()
        else:
            ps_nz = torch.zeros_like(p_link)
            ps_sgn = torch.zeros((b, c, m), device=device, dtype=dtype)

        gs_nz = (gain_sign.abs() > 0.5)[:, None, :].expand(b, c, m)
        gs_sgn = gain_sign.sign()[:, None, :].expand(b, c, m)

        any_link = p_link | ps_nz
        use_ps = ps_nz
        use_pg = (~ps_nz) & p_link & gs_nz

        signed_dir = torch.where(use_ps, ps_sgn, torch.where(use_pg, gs_sgn, signed_dir))
        dir_known = torch.where(use_ps | use_pg, torch.ones_like(dir_known), dir_known)

        if known_no_link is not None:
            excl_raw = (
                known_no_link.to(device=device, dtype=torch.bool)
                if known_no_link.dtype == torch.bool
                else (known_no_link.to(device=device) > 0.5)
            )
            excl = active_edge & (~any_link) & excl_raw
            possible = torch.where(excl, torch.zeros_like(possible), possible)
            dir_known = torch.where(excl, torch.ones_like(dir_known), dir_known)

    return torch.stack((possible, signed_dir, dir_known), dim=-1)


class AIOM4PublicController:
    """Strict `hflash.bench.runner.PublicController` wrapping an AIO M.4 `DirectPolicy`.

    Implements `reset(spec)`, `resume(spec)`, `restart(failed_mask)`, and `act(obs)`.
    Zero formulas, zero privileged state, strictly deterministic and permutation-equivariant.
    """

    PRIVILEGED: bool = False

    def __init__(
        self,
        net: DirectPolicy,
        *,
        device: Optional[Union[str, torch.device]] = None,
        stay: bool = True,
        use_archive_after_warmup: Optional[bool] = None,
        paired: Optional[bool] = None,
        obs_contract: Optional[Union[ObsContract, Mapping[str, Any]]] = None,
        refresh_every_override: Optional[int] = None,
        require_wired_contract: bool = False,
    ) -> None:
        self.net = net.eval()
        if device is not None:
            self.device = torch.device(device)
            self.net.to(self.device)
        else:
            self.device = next(self.net.parameters()).device
        self.cfg = self.net.cfg
        self.stay = bool(stay)
        if obs_contract is not None:
            parsed_contract = parse_obs_contract(obs_contract, self.cfg)
            eff_use_arc = (
                parsed_contract.use_archive_after_warmup
                if use_archive_after_warmup is None
                else bool(use_archive_after_warmup)
            )
        else:
            eff_use_arc = False if use_archive_after_warmup is None else bool(use_archive_after_warmup)
            parsed_contract = parse_obs_contract(
                build_obs_contract(self.cfg, use_archive_after_warmup=eff_use_arc),
                self.cfg,
            )
        eff_refresh = int(
            parsed_contract.refresh_every if refresh_every_override is None else refresh_every_override
        )
        if eff_refresh < 1:
            raise ValueError(f"refresh_every_override must be >= 1, got {eff_refresh}")
        self.obs_contract = replace(
            parsed_contract,
            use_archive_after_warmup=eff_use_arc,
            refresh_every=eff_refresh,
        )
        self.use_archive_after_warmup = eff_use_arc
        self.refresh_every = eff_refresh
        self._max_archive_k = int(self.obs_contract.max_archive_k)
        self.paired_override = paired
        self.require_wired_contract = bool(require_wired_contract)

        self._spec: Optional[PublicSpec] = None
        self._clear_state()

    @classmethod
    def from_checkpoint(
        cls,
        path: Union[str, Path],
        *,
        device: Union[str, torch.device] = "cpu",
        stay: bool = True,
        use_archive_after_warmup: Optional[bool] = None,
        paired: Optional[bool] = None,
        obs_contract: Optional[Union[ObsContract, Mapping[str, Any]]] = None,
        refresh_every_override: Optional[int] = None,
        require_wired_contract: bool = False,
    ) -> AIOM4PublicController:
        """Load an AIO M.4 checkpoint directly as a `PublicController` (honoring locked `obs_contract`)."""
        p = Path(path)
        net = load_m4_actor(p, device=device)
        ck_contract = obs_contract
        if ck_contract is None:
            ck = torch.load(p, map_location="cpu", weights_only=True)
            if isinstance(ck, Mapping) and ck.get("obs_contract") is not None:
                ck_contract = ck["obs_contract"]
        return cls(
            net,
            device=device,
            stay=stay,
            use_archive_after_warmup=use_archive_after_warmup,
            paired=paired,
            obs_contract=ck_contract,
            refresh_every_override=refresh_every_override,
            require_wired_contract=require_wired_contract,
        )

    def _clear_state(self) -> None:
        self._batch_shape: Optional[tuple[int, int, int]] = None
        self._hist: Optional[torch.Tensor] = None
        self._ctx: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self._archive_chunks: list[torch.Tensor] = []
        self._archive_valid: Optional[torch.Tensor] = None
        self._archive_end_ticks: Optional[torch.Tensor] = None
        self._archive_edges: Optional[torch.Tensor] = None
        self._pending_archive: Optional[torch.Tensor] = None
        self._pending_archive_valid: Optional[torch.Tensor] = None
        self._pending_archive_end_tick: int = 0
        self._prev_action: Optional[torch.Tensor] = None
        self._tick: int = 0
        self._unit_needs_init: Optional[torch.Tensor] = None
        self._cv_origin: Optional[torch.Tensor] = None
        self._cv_scale0: Optional[torch.Tensor] = None
        self._cv_init_done: Optional[torch.Tensor] = None
        self._cv_tol0: Optional[torch.Tensor] = None
        self._cv_tol0_init: Optional[torch.Tensor] = None
        self._cum_tgt_shift: Optional[torch.Tensor] = None
        self._os_val_prev: Optional[torch.Tensor] = None
        self._os_bound_prev: Optional[torch.Tensor] = None
        self._os_bound0: Optional[torch.Tensor] = None
        self._os_tol0: Optional[torch.Tensor] = None
        self._os_init: Optional[torch.Tensor] = None
        self._mv_mid0: Optional[torch.Tensor] = None
        self._mv_half0: Optional[torch.Tensor] = None
        self._mv_init_done: Optional[torch.Tensor] = None
        self._mv_slew_nom0: Optional[torch.Tensor] = None
        self._mv_pos_f0: Optional[torch.Tensor] = None
        self._mv_norm_init: Optional[torch.Tensor] = None
        self._wired_pending_base: Optional[torch.Tensor] = None
        self._last_encoded: Optional[dict[str, Optional[torch.Tensor]]] = None

    def reset(self, spec: PublicSpec) -> None:
        """Reset causal history buffer and cached context for a new episode or batch."""
        self._spec = spec
        self._clear_state()

    def resume(self, spec: PublicSpec) -> None:
        """Continue an own-stay rollout across windows if shape/interface match, else reset cleanly."""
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
        """Mark failed/tripped units for clean per-unit cold-start re-initialization on next `act()`."""
        fm = failed_mask.to(device=self.device, dtype=torch.bool).reshape(-1)
        if not bool(fm.any().item()):
            return
        if self._batch_shape is None or fm.shape[0] != self._batch_shape[0]:
            self._clear_state()
            return
        if self._unit_needs_init is None:
            self._unit_needs_init = fm.clone()
        else:
            self._unit_needs_init = self._unit_needs_init | fm
        if self._archive_valid is not None:
            self._archive_valid = self._archive_valid & (~fm[:, None])
        if self._pending_archive_valid is not None:
            self._pending_archive_valid = self._pending_archive_valid & (~fm)
        self._ctx = None

    def _is_paired(self) -> bool:
        if self.paired_override is not None:
            return bool(self.paired_override)
        if self._spec is not None:
            return bool(self._spec.paired)
        return True

    def _encode_obs_step(
        self,
        obs: Obs,
        *,
        is_cold_start: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert one public `Obs` into `(row, spec, prior, dt, mv_movable)` tensors on `self.device`.

        Uses strictly causal fixed-origin coordinate framing (identical across `units="normalized"`
        and `units="physical"`, and invariant to affine engineering-unit rescales).
        """
        if self.require_wired_contract:
            validate_wired_public_obs(obs)

        ref = obs["mv_pos"]
        unbatched = (ref.ndim == 1) if isinstance(ref, torch.Tensor) else (np.asarray(ref).ndim == 1)
        dev = self.device
        f64 = torch.float64
        f32 = torch.float32

        g1 = lambda k: _to_tensor(obs[k], dev, f64, unbatched=unbatched, expected_ndim_batched=2)  # noqa: E731
        g2 = lambda k: _to_tensor(obs[k], dev, f64, unbatched=unbatched, expected_ndim_batched=3)  # noqa: E731

        cv_value = g1("cv_value")
        cv_target = g1("cv_target")
        cv_prev_target = g1("cv_prev_target")
        cv_lo = g1("cv_lo")
        cv_hi = g1("cv_hi")
        cv_band = g1("cv_band")
        cv_tol = g1("cv_tol") if ("cv_tol" in obs and obs["cv_tol"] is not None) else cv_band
        cv_mask = g1("cv_mask")
        cv_is_zone = g1("cv_is_zone")
        cv_is_dv = g1("cv_is_dv")
        cv_known = g1("cv_known")
        cv_age = g1("cv_age")
        cv_priority = g1("cv_priority")
        cv_zone_w_raw = obs.get("cv_zone_weight")
        cv_zone_w = (
            _to_tensor(cv_zone_w_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2)
            if cv_zone_w_raw is not None
            else cv_priority
        )

        use_wired_wp = (
            obs.get("mv_write_point_pos") is not None
            and obs.get("mv_write_point_lo") is not None
            and obs.get("mv_write_point_hi") is not None
            and obs.get("mv_write_point_slew_nom") is not None
        )
        if use_wired_wp:
            mv_pos = g1("mv_write_point_pos")
            mv_lo = g1("mv_write_point_lo")
            mv_hi = g1("mv_write_point_hi")
            mv_slew_nom = g1("mv_write_point_slew_nom")
            mv_slew_raw = obs.get("mv_write_point_slew")
            mv_slew = (
                _to_tensor(mv_slew_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2)
                if mv_slew_raw is not None
                else mv_slew_nom
            )
        else:
            mv_pos = g1("mv_pos")
            mv_lo = g1("mv_lo")
            mv_hi = g1("mv_hi")
            mv_slew = g1("mv_slew")
            mv_slew_nom_raw = obs.get("mv_slew_nom")
            mv_slew_nom = (
                _to_tensor(mv_slew_nom_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2)
                if mv_slew_nom_raw is not None
                else mv_slew
            )
        mv_mask = g1("mv_mask")
        pairing = g2("pairing")
        gain_sign = g1("gain_sign")
        ps_raw = obs.get("pair_sign")
        pair_sign = (
            _to_tensor(ps_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=3)
            if ps_raw is not None
            else None
        )

        dt_raw = _to_tensor(obs["dt"], dev, f64)
        b, c = cv_value.shape
        m = mv_pos.shape[1]
        if dt_raw.ndim == 0:
            dt_vec = dt_raw.expand(b).clone()
        elif dt_raw.numel() == 1 and b > 1:
            dt_vec = dt_raw.reshape(1).expand(b).clone()
        else:
            dt_vec = dt_raw.reshape(b)
        dt_vec = dt_vec.clamp_min(1e-4)

        units = (
            self._spec.units
            if self._spec is not None
            else _infer_units_from_obs(obs, cv_band, cv_target, cv_mask, mv_lo, mv_hi, mv_mask)
        )
        is_norm = units == "normalized"

        cold_c = is_cold_start[:, None].expand(b, c)
        cold_m = is_cold_start[:, None].expand(b, m)
        active_cv = cv_mask > 0.5
        active_mv = mv_mask > 0.5
        is_zone = (cv_is_zone > 0.5) & active_cv
        is_dv = (cv_is_dv > 0.5) & active_cv
        known_b = (cv_known > 0.5) & active_cv

        # ---- CV fixed-origin causal normalization ----
        if self._cv_origin is None or self._cv_origin.shape != (b, c):
            self._cv_origin = torch.zeros((b, c), device=dev, dtype=f64)
            self._cv_scale0 = torch.ones((b, c), device=dev, dtype=f64)
            self._cv_init_done = torch.zeros((b, c), device=dev, dtype=torch.bool)
            self._cv_tol0 = torch.ones((b, c), device=dev, dtype=f64)
            self._cv_tol0_init = torch.zeros((b, c), device=dev, dtype=torch.bool)
            self._cum_tgt_shift = torch.zeros((b, c), device=dev, dtype=f64)
            self._os_val_prev = torch.zeros((b, c), device=dev, dtype=f64)
            self._os_bound_prev = torch.zeros((b, c), device=dev, dtype=f64)
            self._os_bound0 = torch.zeros((b, c), device=dev, dtype=f64)
            self._os_tol0 = torch.ones((b, c), device=dev, dtype=f64)
            self._os_init = torch.zeros((b, c), device=dev, dtype=torch.bool)
        assert (
            self._cv_scale0 is not None
            and self._cv_init_done is not None
            and self._cv_tol0 is not None
            and self._cv_tol0_init is not None
            and self._cum_tgt_shift is not None
            and self._os_val_prev is not None
            and self._os_bound_prev is not None
            and self._os_bound0 is not None
            and self._os_tol0 is not None
            and self._os_init is not None
        )

        # Reset coordinate frames for any cold-starting / restarted unit.
        self._cv_init_done = self._cv_init_done & (~cold_c)
        self._cv_tol0_init = self._cv_tol0_init & (~cold_c)
        self._cum_tgt_shift = torch.where(cold_c, torch.zeros_like(self._cum_tgt_shift), self._cum_tgt_shift)
        self._os_init = self._os_init & (~cold_c)
        self._os_val_prev = torch.where(cold_c, torch.zeros_like(self._os_val_prev), self._os_val_prev)
        self._os_bound_prev = torch.where(cold_c, torch.zeros_like(self._os_bound_prev), self._os_bound_prev)

        if is_norm:
            # Fixed-initial-frame causal alignment for normalized Hflash obs (#489):
            # When dynamic range / zone width changes (`band_t != band_0`), `cv_tol_t = tol_phys / band_t`,
            # so `cv_ratio = cv_tol0 / cv_tol_t = band_t / band_0` (or explicit `cv_frame_scale_ratio`
            # if supplied) maps current value, target shift, limits, and tolerance back into the
            # exact fixed initial reference frame (`origin = target_0, scale = band_0`) matching
            # `units="physical"` bit-for-bit without fabricating sign-inverted diffs.
            need_tol_latch = (~self._cv_tol0_init) & active_cv & (cv_tol > 1e-12)
            self._cv_tol0 = torch.where(need_tol_latch, cv_tol.clamp_min(1e-12), self._cv_tol0)
            self._cv_tol0_init = self._cv_tol0_init | need_tol_latch
            cv_ratio_raw = obs.get("cv_frame_scale_ratio")
            if cv_ratio_raw is not None:
                cv_ratio = _to_tensor(cv_ratio_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2).clamp_min(1e-12)
            else:
                has_tol_anchor = self._cv_tol0_init & (cv_tol > 1e-12)
                cv_ratio = torch.where(
                    has_tol_anchor,
                    self._cv_tol0 / cv_tol.clamp_min(1e-12),
                    torch.ones_like(cv_tol),
                )
            step_shift = torch.where(cold_c, torch.zeros_like(cv_prev_target), -cv_prev_target * cv_ratio) * cv_mask
            self._cum_tgt_shift = self._cum_tgt_shift + step_shift
            ref_norm = self._cum_tgt_shift * cv_mask
            val_norm = torch.where(known_b, cv_value * cv_ratio + ref_norm, ref_norm) * cv_mask
            lo_cv_norm = (cv_lo * cv_ratio + ref_norm) * cv_mask
            hi_cv_norm = (cv_hi * cv_ratio + ref_norm) * cv_mask
            tol_norm = (cv_tol * cv_ratio).clamp_min(1e-6) * cv_mask
            age_s = (cv_age * dt_vec[:, None]).clamp_min(0.0) * cv_mask
        else:
            need_latch = (~self._cv_init_done) & active_cv
            safe_band_cur = cv_band.clamp_min(1e-12)
            self._cv_origin = torch.where(need_latch, cv_target, self._cv_origin)
            self._cv_scale0 = torch.where(need_latch, safe_band_cur, self._cv_scale0)
            self._cv_init_done = self._cv_init_done | need_latch
            scale_use = torch.where(self._cv_init_done, self._cv_scale0, safe_band_cur).clamp_min(1e-12)
            origin_use = torch.where(self._cv_init_done, self._cv_origin, cv_target)
            ref_norm = ((cv_target - origin_use) / scale_use) * cv_mask
            val_norm = torch.where(known_b, (cv_value - origin_use) / scale_use, ref_norm) * cv_mask
            lo_cv_norm = ((cv_lo - origin_use) / scale_use) * cv_mask
            hi_cv_norm = ((cv_hi - origin_use) / scale_use) * cv_mask
            tol_norm = (cv_tol / scale_use).clamp_min(1e-6) * cv_mask
            age_s = cv_age.clamp_min(0.0) * cv_mask

        zone_mid = 0.5 * (lo_cv_norm + hi_cv_norm)
        zone_half = (0.5 * (hi_cv_norm - lo_cv_norm)).clamp_min(1e-6)
        ref_cv = torch.where(is_zone, zone_mid, ref_norm)
        ref_cv = torch.where(is_dv | (~active_cv), val_norm, ref_cv)
        tol_cv = torch.where(is_zone, zone_half, tol_norm) * cv_mask
        ok_cv = known_b.to(f64)
        zmask_cv = is_zone.to(f64)

        # Optional one-sided work-order contract (bound_active_input=True, F_SPEC_V3=9; #508):
        # Strictly preserves legacy contract when bound_active_input=False or when cv_lo_active/cv_hi_active
        # are absent (unknown -> 0.0, NEVER inferred from display span). When active & one-sided, normalizes
        # relative to the active bound in units of cv_tol (bandf) so hist/spec/act are 100% invariant to
        # arbitrary display-span padding (plo/phi) and swap symmetrically under CV coordinate sign-flip.
        lo_act_feat = torch.zeros((b, c), device=dev, dtype=f64)
        hi_act_feat = torch.zeros((b, c), device=dev, dtype=f64)
        if bool(getattr(self.cfg, "bound_active_input", False)):
            la_raw = obs.get("cv_lo_active")
            ha_raw = obs.get("cv_hi_active")
            if la_raw is not None and ha_raw is not None:
                lo_act_b = (_to_tensor(la_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2) > 0.5) & active_cv
                hi_act_b = (_to_tensor(ha_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2) > 0.5) & active_cv
                ctrl_cv = active_cv & (~is_dv)
                lo_act_feat = torch.where(ctrl_cv, torch.where(lo_act_b, torch.ones_like(lo_act_feat), -torch.ones_like(lo_act_feat)), lo_act_feat)
                hi_act_feat = torch.where(ctrl_cv, torch.where(hi_act_b, torch.ones_like(hi_act_feat), -torch.ones_like(hi_act_feat)), hi_act_feat)
                is_lo_only = is_zone & lo_act_b & (~hi_act_b)
                is_hi_only = is_zone & (~lo_act_b) & hi_act_b
                is_os = is_lo_only | is_hi_only
                if bool(is_os.any()):
                    act_b_raw = torch.where(is_lo_only, cv_lo, cv_hi)
                    tol_safe = cv_tol.clamp_min(1e-12)
                    need_os = (~self._os_init) & is_os
                    if is_norm:
                        cv_prev_raw = obs.get("cv_prev")
                        cv_prev_t = (
                            _to_tensor(cv_prev_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2)
                            if cv_prev_raw is not None
                            else cv_value
                        )
                        rel_cur = (cv_value - act_b_raw) / tol_safe
                        os_val_init = torch.where(known_b, rel_cur, torch.zeros_like(rel_cur))
                        os_val_cont = torch.where(known_b, self._os_val_prev + (cv_value - cv_prev_t) / tol_safe, self._os_val_prev)
                        os_val = torch.where(need_os, os_val_init, os_val_cont)
                        os_b = torch.where(
                            need_os,
                            torch.zeros_like(os_val),
                            torch.where(known_b, os_val - rel_cur, self._os_bound_prev),
                        )
                        os_tol = torch.ones_like(tol_cv)
                    else:
                        self._os_bound0 = torch.where(need_os, act_b_raw, self._os_bound0)
                        self._os_tol0 = torch.where(need_os, tol_safe, self._os_tol0)
                        os_tol0_s = self._os_tol0.clamp_min(1e-12)
                        os_b = (act_b_raw - self._os_bound0) / os_tol0_s
                        os_val = torch.where(
                            known_b,
                            (cv_value - self._os_bound0) / os_tol0_s,
                            torch.where(need_os, os_b, self._os_val_prev),
                        )
                        os_tol = (tol_safe / os_tol0_s).clamp_min(1e-6)
                    self._os_init = self._os_init | need_os
                    self._os_val_prev = torch.where(is_os, os_val, self._os_val_prev)
                    self._os_bound_prev = torch.where(is_os, os_b, self._os_bound_prev)
                    val_norm = torch.where(is_os, os_val, val_norm) * cv_mask
                    ref_cv = torch.where(is_os, os_b, ref_cv)
                    tol_cv = torch.where(is_os, os_tol, tol_cv) * cv_mask
                    lo_cv_norm = torch.where(is_lo_only, os_b, torch.where(is_hi_only, torch.full_like(lo_cv_norm, -16.0), lo_cv_norm))
                    hi_cv_norm = torch.where(is_hi_only, os_b, torch.where(is_lo_only, torch.full_like(hi_cv_norm, 16.0), hi_cv_norm))
        zone_w_eff = torch.where(cv_zone_w > 0.0, cv_zone_w, cv_priority)
        weight_cv = torch.where(
            is_dv | (~active_cv),
            torch.zeros_like(cv_priority),
            torch.where(is_zone, zone_w_eff, cv_priority),
        ) * cv_mask

        z_cv = torch.zeros((b, c), device=dev, dtype=f64)
        row_cv = torch.stack(
            (val_norm, ok_cv, age_s, ref_cv, z_cv, z_cv, z_cv, z_cv, z_cv, z_cv),
            dim=-1,
        )
        spec_cv = torch.stack(
            (
                lo_cv_norm.clamp(-16.0, 16.0),
                hi_cv_norm.clamp(-16.0, 16.0),
                tol_cv.clamp(0.0, 16.0),
                weight_cv.clamp(0.0, 16.0),
                zmask_cv,
                z_cv,
            ),
            dim=-1,
        )

        # ---- MV fixed-origin causal normalization ----
        mv_width = (mv_hi - mv_lo).clamp_min(0.0)
        pinned = (mv_width <= 1e-9 * mv_slew_nom.clamp_min(1e-12)) | (mv_slew <= 1e-12)
        mv_movable = active_mv & (~pinned)

        cur_mid = 0.5 * (mv_lo + mv_hi)
        cur_half = 0.5 * torch.maximum(mv_width, (mv_slew_nom / 64.0).clamp_min(1e-12))

        if self._mv_mid0 is None or self._mv_mid0.shape != (b, m):
            self._mv_mid0 = torch.zeros((b, m), device=dev, dtype=f64)
            self._mv_half0 = torch.ones((b, m), device=dev, dtype=f64)
            self._mv_init_done = torch.zeros((b, m), device=dev, dtype=torch.bool)
            self._mv_slew_nom0 = torch.ones((b, m), device=dev, dtype=f64)
            self._mv_pos_f0 = torch.zeros((b, m), device=dev, dtype=f64)
            self._mv_norm_init = torch.zeros((b, m), device=dev, dtype=torch.bool)
        assert (
            self._mv_half0 is not None
            and self._mv_init_done is not None
            and self._mv_slew_nom0 is not None
            and self._mv_pos_f0 is not None
            and self._mv_norm_init is not None
        )

        self._mv_init_done = self._mv_init_done & (~cold_m)
        self._mv_norm_init = self._mv_norm_init & (~cold_m)
        z_mv = torch.zeros((b, m), device=dev, dtype=f64)
        mv_prev_pos_raw = obs.get("mv_write_point_prev_pos") if use_wired_wp else obs.get("mv_prev_pos")
        mv_prev_pos = (
            _to_tensor(mv_prev_pos_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2)
            if mv_prev_pos_raw is not None
            else mv_pos
        )
        mv_ach_raw = (
            obs.get("mv_write_point_achieved")
            if (use_wired_wp and obs.get("mv_write_point_achieved") is not None)
            else obs.get("mv_achieved")
        )

        if is_norm:
            # Fixed-initial-frame causal alignment for normalized Hflash MVs (#489):
            # In normalized Hflash obs, `mv_pos = (u - mid_t) / half_t`, `mv_prev_pos = (prev_u - mid_t) / half_t`,
            # `mv_slew_nom = slew_phys / half_t`. Thus `mv_ratio = mv_slew_nom0 / mv_slew_nom_t = half_t / half_0`
            # and `mid_shift_f0 = mv_pos_f0(t-1) - mv_prev_pos * mv_ratio = (mid_t - mid_0) / half_0`,
            # keeping position, achieved readback, and updated limits in the exact initial frame `0`
            # so limit tightening immediately reflects the new constraint without fabricating valve motion.
            need_mv_norm = (~self._mv_norm_init) & active_mv
            self._mv_slew_nom0 = torch.where(
                need_mv_norm & (mv_slew_nom > 1e-12),
                mv_slew_nom.clamp_min(1e-12),
                self._mv_slew_nom0,
            )
            mv_ratio_raw = obs.get("mv_frame_scale_ratio")
            if mv_ratio_raw is not None:
                mv_ratio = _to_tensor(mv_ratio_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2).clamp_min(1e-12)
            else:
                has_mv_anchor = self._mv_norm_init & (mv_slew_nom > 1e-12) & (self._mv_slew_nom0 > 1e-12)
                mv_ratio = torch.where(
                    has_mv_anchor,
                    self._mv_slew_nom0 / mv_slew_nom.clamp_min(1e-12),
                    torch.ones_like(mv_slew_nom),
                )
            mid_shift_f0 = torch.where(
                self._mv_norm_init & active_mv,
                self._mv_pos_f0 - mv_prev_pos * mv_ratio,
                z_mv,
            )
            q_norm = torch.where(active_mv, mv_pos * mv_ratio + mid_shift_f0, z_mv)
            lo_mv_norm = torch.where(active_mv, mv_lo * mv_ratio + mid_shift_f0, z_mv)
            hi_mv_norm = torch.where(active_mv, mv_hi * mv_ratio + mid_shift_f0, z_mv)
            rate_norm = torch.where(active_mv, mv_slew_nom * mv_ratio, z_mv)
            self._mv_pos_f0 = torch.where(active_mv, q_norm, z_mv)
            self._mv_norm_init = self._mv_norm_init | need_mv_norm
            if mv_ach_raw is not None:
                mv_ach = _to_tensor(mv_ach_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2)
                ach_norm = torch.where(active_mv, mv_ach * mv_ratio + mid_shift_f0, z_mv)
            else:
                ach_norm = z_mv
        else:
            need_mv_latch = (~self._mv_init_done) & active_mv
            self._mv_mid0 = torch.where(need_mv_latch, cur_mid, self._mv_mid0)
            self._mv_half0 = torch.where(need_mv_latch, cur_half, self._mv_half0)
            self._mv_init_done = self._mv_init_done | need_mv_latch
            mv_mid = torch.where(self._mv_init_done, self._mv_mid0, cur_mid)
            mv_half = torch.where(self._mv_init_done, self._mv_half0, cur_half).clamp_min(1e-12)
            q_norm = torch.where(active_mv, (mv_pos - mv_mid) / mv_half, z_mv)
            lo_mv_norm = torch.where(active_mv, (mv_lo - mv_mid) / mv_half, z_mv)
            hi_mv_norm = torch.where(active_mv, (mv_hi - mv_mid) / mv_half, z_mv)
            rate_norm = torch.where(active_mv, mv_slew_nom / mv_half, z_mv)
            if mv_ach_raw is not None:
                mv_ach = _to_tensor(mv_ach_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2)
                ach_norm = torch.where(active_mv, (mv_ach - mv_mid) / mv_half, z_mv)
            else:
                ach_norm = z_mv

        if self._prev_action is None or self._prev_action.shape != (b, m):
            prev_req = z_mv
        else:
            prev_req = torch.where(cold_m, z_mv, self._prev_action.to(device=dev, dtype=f64)) * mv_mask

        mv_ach_same_dim_raw = obs.get("mv_ach_same_dim")
        same_dim_b: Optional[torch.Tensor] = (
            (_to_tensor(mv_ach_same_dim_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2) > 0.5)
            if mv_ach_same_dim_raw is not None
            else None
        )

        if mv_ach_raw is not None:
            ach_known_raw = obs.get("mv_ach_known")
            read_ok = (
                _to_tensor(ach_known_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2)
                if ach_known_raw is not None
                else mv_mask
            ) * mv_mask
            if same_dim_b is not None:
                # Only compute execution deviation when readback shares the physical dimension of
                # `mv_pos`; mark cross-dimensional / missing readbacks as missing (`0.0`, #558).
                read_ok = read_ok * same_dim_b.to(f64)
                ach_norm = torch.where(same_dim_b, ach_norm, q_norm)
            mv_act_age_raw = obs.get("mv_actual_age")
            if mv_act_age_raw is not None:
                # Gate stale execution readbacks identically to `aio.control/v1` (`max(2*dt, 30s)`).
                mv_act_age = _to_tensor(mv_act_age_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2)
                rb_age_s = (mv_act_age * dt_vec[:, None]) if is_norm else mv_act_age
                rb_max_age_s = (DEFAULT_MAX_AGE_DT_MULT * dt_vec[:, None]).clamp_min(DEFAULT_MAX_AGE_MIN_S)
                read_ok = read_ok * (rb_age_s <= rb_max_age_s + 1e-9).to(f64)
            gap = (q_norm - ach_norm) * read_ok
            mv_sat_raw = obs.get("mv_sat")
            if mv_sat_raw is not None:
                sat = _to_tensor(mv_sat_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2) * read_ok
            else:
                sat = ((ach_norm >= hi_mv_norm - 1e-3).to(f64) - (ach_norm <= lo_mv_norm + 1e-3).to(f64)) * read_ok
        else:
            read_ok = z_mv
            gap = z_mv
            sat = z_mv

        mv_conf_raw = obs.get("mv_confirmed")
        ack = (
            _to_tensor(mv_conf_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2)
            if mv_conf_raw is not None
            else mv_mask
        ) * mv_mask
        mv_conf_lim_raw = obs.get("mv_lim_conflict")
        lim_conflict = (
            _to_tensor(mv_conf_lim_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2)
            if mv_conf_lim_raw is not None
            else z_mv
        )
        write_auth = mv_movable.to(f64) * (1.0 - lim_conflict).clamp(0.0, 1.0)
        mv_w_auth_raw = obs.get("mv_write_auth")
        if mv_w_auth_raw is not None:
            mv_w_auth = _to_tensor(mv_w_auth_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2).clamp(0.0, 1.0)
            write_auth = write_auth * mv_w_auth
        write_auth_mask = write_auth > 0.5
        mv_issue_raw = obs.get("mv_issue_eligible")
        if mv_issue_raw is not None:
            mv_issue = _to_tensor(mv_issue_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2)
            write_auth_mask = write_auth_mask & (mv_issue > 0.5)
        else:
            mv_w_win_raw = obs.get("mv_write_window_open")
            if mv_w_win_raw is not None:
                mv_w_win = _to_tensor(mv_w_win_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2)
                write_auth_mask = write_auth_mask & (mv_w_win > 0.5)
        ok_mv = mv_mask
        if self.obs_contract.mv_mode_encoding == "per_channel_kind" and obs.get("mv_kind_code") is not None:
            role_mv = (
                _to_tensor(obs["mv_kind_code"], dev, f64, unbatched=unbatched, expected_ndim_batched=2) * mv_mask
            )
        else:
            role_mv = mv_mask

        row_mv = torch.stack(
            (q_norm, ok_mv, z_mv, prev_req, gap, read_ok, sat, ack, write_auth, role_mv),
            dim=-1,
        )
        spec_mv = torch.stack(
            (
                lo_mv_norm.clamp(-16.0, 16.0),
                hi_mv_norm.clamp(-16.0, 16.0),
                rate_norm.clamp(0.0, 16.0),
                0.03 * mv_mask,
                z_mv,
                z_mv,
            ),
            dim=-1,
        )

        row = torch.cat((row_cv, row_mv), dim=1).to(f32)
        spec_t = torch.cat((spec_cv, spec_mv), dim=1).to(f32)
        if int(self.cfg.spec_dim) > F_SPEC:
            strict_raw = obs.get("cv_strict_delivery")
            if strict_raw is not None:
                strict_cv = (_to_tensor(strict_raw, dev, f32, unbatched=unbatched, expected_ndim_batched=2) > 0.5).to(f32) * cv_mask.to(f32)
            else:
                strict_cv = torch.zeros((b, c), device=dev, dtype=f32)
            strict_mv = torch.zeros((b, m), device=dev, dtype=f32)
            extra = torch.cat((strict_cv, strict_mv), dim=1).unsqueeze(-1)
            if int(self.cfg.spec_dim) >= F_SPEC_V3:
                mv_z = torch.zeros((b, m), device=dev, dtype=f32)
                ba_lo = torch.cat((lo_act_feat.to(f32), mv_z), dim=1).unsqueeze(-1)
                ba_hi = torch.cat((hi_act_feat.to(f32), mv_z), dim=1).unsqueeze(-1)
                extra = torch.cat((extra, ba_lo, ba_hi), dim=-1)
            elif int(self.cfg.spec_dim) > F_SPEC + 1:
                pad_more = torch.zeros((b, c + m, int(self.cfg.spec_dim) - F_SPEC - 1), device=dev, dtype=f32)
                extra = torch.cat((extra, pad_more), dim=-1)
            spec_t = torch.cat((spec_t, extra), dim=-1)
        prior_t = _build_prior(
            cv_mask=cv_mask.to(f32),
            cv_is_dv=cv_is_dv.to(f32),
            mv_mask=mv_mask.to(f32),
            pairing=pairing.to(f32),
            gain_sign=gain_sign.to(f32),
            pair_sign=pair_sign.to(f32) if pair_sign is not None else None,
            is_paired=self._is_paired(),
        )
        row = torch.nan_to_num(row, nan=0.0, posinf=16.0, neginf=-16.0)
        spec_t = torch.nan_to_num(spec_t, nan=0.0, posinf=16.0, neginf=-16.0)
        return row, spec_t, prior_t, dt_vec.to(f32), write_auth_mask

    def _clip_prev_req(
        self,
        obs: Obs,
        action: torch.Tensor,
        write_auth_mask: torch.Tensor,
        *,
        unbatched: bool,
        cold_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute `obs_contract/v1` `prev_req` (`sent_clipped_norm_delta`) matching `ControlV1Session` (#558).

        Clips the requested move `action * mv_slew` against available MV bounds `[mv_lo, mv_hi]`
        (anchoring on the causal in-flight target under `ordered_pipelined` when `mv_pending_count > 0`)
        and normalizes by `mv_slew_nom`, producing exact `(u_clipped - u_base) / mv_slew_nom` in `[-1, 1]`
        (identical across `units="normalized"`, `units="physical"`, and `ControlV1Session`).
        """
        dev = self.device
        f64 = torch.float64
        use_wired_wp = (
            obs.get("mv_write_point_pos") is not None
            and obs.get("mv_write_point_lo") is not None
            and obs.get("mv_write_point_hi") is not None
            and obs.get("mv_write_point_slew_nom") is not None
        )
        if use_wired_wp:
            mv_pos = _to_tensor(obs["mv_write_point_pos"], dev, f64, unbatched=unbatched, expected_ndim_batched=2)
            mv_lo = _to_tensor(obs["mv_write_point_lo"], dev, f64, unbatched=unbatched, expected_ndim_batched=2)
            mv_hi = _to_tensor(obs["mv_write_point_hi"], dev, f64, unbatched=unbatched, expected_ndim_batched=2)
            mv_slew_nom = _to_tensor(obs["mv_write_point_slew_nom"], dev, f64, unbatched=unbatched, expected_ndim_batched=2)
            mv_slew_raw = obs.get("mv_write_point_slew")
            mv_slew = (
                _to_tensor(mv_slew_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2)
                if mv_slew_raw is not None
                else mv_slew_nom
            )
            pend_raw = obs.get("mv_pending_count")
            has_pend = (
                (_to_tensor(pend_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2) > 0.5)
                if pend_raw is not None
                else torch.zeros_like(mv_pos, dtype=torch.bool)
            )
            wa_raw = obs.get("mv_write_auth")
            wa_b = (
                (_to_tensor(wa_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2) > 0.5)
                if wa_raw is not None
                else write_auth_mask.to(device=dev, dtype=torch.bool)
            )
            use_pb = has_pend & wa_b
            if cold_mask is not None:
                use_pb = use_pb & (~cold_mask.to(device=dev, dtype=torch.bool)[:, None])
            if self._wired_pending_base is not None and self._wired_pending_base.shape == mv_pos.shape:
                base_pos = torch.where(use_pb, self._wired_pending_base, mv_pos)
            else:
                base_pos = mv_pos
        else:
            mv_pos = _to_tensor(obs["mv_pos"], dev, f64, unbatched=unbatched, expected_ndim_batched=2)
            mv_lo = _to_tensor(obs["mv_lo"], dev, f64, unbatched=unbatched, expected_ndim_batched=2)
            mv_hi = _to_tensor(obs["mv_hi"], dev, f64, unbatched=unbatched, expected_ndim_batched=2)
            mv_slew = _to_tensor(obs["mv_slew"], dev, f64, unbatched=unbatched, expected_ndim_batched=2)
            mv_slew_nom_raw = obs.get("mv_slew_nom")
            mv_slew_nom = (
                _to_tensor(mv_slew_nom_raw, dev, f64, unbatched=unbatched, expected_ndim_batched=2)
                if mv_slew_nom_raw is not None
                else mv_slew
            )
            base_pos = mv_pos
        a_f64 = action.to(device=dev, dtype=f64).clamp(-1.0, 1.0)
        raw_delta = a_f64 * mv_slew
        if use_wired_wp:
            up_avail = torch.minimum((mv_hi - base_pos).clamp_min(0.0), mv_slew)
            dn_avail = torch.minimum((base_pos - mv_lo).clamp_min(0.0), mv_slew)
            eff_delta = torch.where(
                raw_delta >= 0.0,
                torch.minimum(raw_delta, up_avail),
                torch.maximum(raw_delta, -dn_avail),
            )
        else:
            eff_delta = torch.minimum(torch.maximum(raw_delta, mv_lo - base_pos), mv_hi - base_pos)
            eff_delta = torch.clamp(eff_delta, -mv_slew, mv_slew)
        safe_nom = mv_slew_nom.clamp_min(1e-12)
        valid = write_auth_mask.to(device=dev, dtype=torch.bool) & (mv_slew_nom > 1e-12)
        clipped = torch.where(valid, (eff_delta / safe_nom).clamp(-1.0, 1.0), torch.zeros_like(eff_delta))
        if use_wired_wp:
            clipped = torch.where(clipped.abs() <= 1e-6, torch.zeros_like(clipped), clipped)
            next_pb = torch.where(
                valid & (clipped.abs() > 0.0),
                torch.minimum(torch.maximum(base_pos + eff_delta, mv_lo), mv_hi),
                base_pos,
            )
            self._wired_pending_base = next_pb.detach().clone()
        return torch.nan_to_num(clipped, nan=0.0, posinf=1.0, neginf=-1.0).to(dtype=action.dtype)

    @torch.no_grad()
    def act(self, obs: Obs) -> torch.Tensor:
        """Compute bounded finite MV action `[-1, 1]` purely from causal public `obs`."""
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

        w = self.cfg.window
        shape_changed = self._hist is None or self._batch_shape != (b, c, m)
        if shape_changed:
            self._clear_state()
            self._batch_shape = (b, c, m)
            cold_mask = torch.ones((b,), device=self.device, dtype=torch.bool)
        elif self._unit_needs_init is not None and bool(self._unit_needs_init.any().item()):
            cold_mask = self._unit_needs_init.clone()
            self._unit_needs_init = None
        else:
            cold_mask = torch.zeros((b,), device=self.device, dtype=torch.bool)

        row, spec_t, prior_t, dt_t, write_auth_mask = self._encode_obs_step(obs, is_cold_start=cold_mask)

        if shape_changed or self._hist is None:
            # Causal cold start: repeat valid t=0 public obs so diff=0 and prev_req=0.
            self._hist = row[:, None, :, :].expand(b, w + 1, c + m, F_REC).clone()
        else:
            shifted = torch.cat((self._hist[:, 1:], row[:, None]), dim=1)
            if bool(cold_mask.any().item()):
                repeated = row[:, None, :, :].expand(b, w + 1, c + m, F_REC)
                shifted = torch.where(cold_mask[:, None, None, None], repeated, shifted)
                if self._pending_archive is not None:
                    self._pending_archive = torch.where(
                        cold_mask[:, None, None, None],
                        repeated,
                        self._pending_archive,
                    )
                if self._pending_archive_valid is not None:
                    self._pending_archive_valid = self._pending_archive_valid & (~cold_mask)
                if self._archive_chunks:
                    self._archive_chunks = [
                        torch.where(cold_mask[:, None, None, None], repeated, ch)
                        for ch in self._archive_chunks
                    ]
                if self._archive_edges is not None:
                    self._archive_edges = torch.where(
                        cold_mask[:, None, None, None, None],
                        torch.zeros_like(self._archive_edges),
                        self._archive_edges,
                    )
                if self._archive_valid is not None:
                    self._archive_valid = self._archive_valid & (~cold_mask[:, None])
                if self._archive_end_ticks is not None:
                    self._archive_end_ticks = torch.where(
                        cold_mask[:, None],
                        torch.full_like(self._archive_end_ticks, int(self._tick)),
                        self._archive_end_ticks,
                    )
            self._hist = shifted

        # Optional archive promotion after causal warmup (honors `obs_contract.max_archive_k`).
        if self.use_archive_after_warmup and self._max_archive_k > 0:
            if self._tick > 0 and (self._tick % w == 0):
                if self._pending_archive is not None:
                    self._archive_chunks.append(self._pending_archive)
                    pend_v = (
                        self._pending_archive_valid
                        if self._pending_archive_valid is not None
                        else torch.ones((b,), device=self.device, dtype=torch.bool)
                    )[:, None]
                    pend_et = torch.full(
                        (b, 1), int(self._pending_archive_end_tick), device=self.device, dtype=torch.long
                    )
                    self._archive_valid = (
                        pend_v
                        if self._archive_valid is None
                        else torch.cat((self._archive_valid, pend_v), dim=1)
                    )
                    self._archive_end_ticks = (
                        pend_et
                        if self._archive_end_ticks is None
                        else torch.cat((self._archive_end_ticks, pend_et), dim=1)
                    )
                    if len(self._archive_chunks) > self._max_archive_k:
                        self._archive_chunks.pop(0)
                        self._archive_valid = self._archive_valid[:, 1:]
                        self._archive_end_ticks = self._archive_end_ticks[:, 1:]
                    arc_stack = torch.stack(self._archive_chunks, dim=1)
                    self._archive_edges = self.net.archive_edges(arc_stack, dt_t, prior_t)
                    self._ctx = None
                self._pending_archive = self._hist.clone()
                self._pending_archive_valid = torch.ones((b,), device=self.device, dtype=torch.bool)
                self._pending_archive_end_tick = self._tick

        if self._ctx is None or (self._tick % self.refresh_every == 0):
            age_s: Optional[torch.Tensor] = None
            arc_valid: Optional[torch.Tensor] = None
            if self._archive_edges is not None:
                k_arc_cur = int(self._archive_edges.shape[1])
                if self._archive_end_ticks is not None and self._archive_end_ticks.shape == (b, k_arc_cur):
                    end_t = self._archive_end_ticks.to(device=self.device, dtype=torch.float64)
                    age_s = ((float(self._tick) - end_t).clamp_min(0.0) * dt_t.to(dtype=torch.float64)[:, None]).to(
                        dtype=torch.float32
                    )
                if self._archive_valid is not None and self._archive_valid.shape == (b, k_arc_cur):
                    arc_valid = self._archive_valid
            self._ctx = self.net.context(
                self._hist,
                dt_t,
                prior_t,
                self._archive_edges,
                archive_age_s=age_s,
                archive_valid=arc_valid,
            )

        fast = fast_inputs(self._hist[:, -self.cfg.fast - 1 :], spec_t, c, spec_dim=int(self.cfg.spec_dim))
        mu = self.net.act(self._ctx, fast[:, None])[:, 0]
        a = decode(mu, self.cfg.deadband)
        a = torch.nan_to_num(a, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        a = a * write_auth_mask.to(a.dtype)

        prev_req_clipped = self._clip_prev_req(obs, a, write_auth_mask, unbatched=unbatched, cold_mask=cold_mask)
        # On wired public observations (`mv_write_auth` present), emit the exact limit-clipped move
        # matching `HflashPretrainArena` and `ControlV1Session` (`aio.control/v1`, #558), while keeping
        # legacy unwired rollouts 100% bit-identical.
        out_action = prev_req_clipped if ("mv_write_auth" in obs and obs["mv_write_auth"] is not None) else a

        self._last_encoded = dict(
            row=row.detach().clone(),
            hist=self._hist.detach().clone(),
            spec=spec_t.detach().clone(),
            prior=prior_t.detach().clone(),
            fast=fast.detach().clone(),
            mu=mu.detach().clone(),
            raw_action=a.detach().clone(),
            action=out_action.detach().clone(),
            prev_req=prev_req_clipped.detach().clone(),
            write_auth_mask=write_auth_mask.detach().clone(),
            archive_edges=None if self._archive_edges is None else self._archive_edges.detach().clone(),
        )

        self._prev_action = prev_req_clipped.detach().clone()
        self._tick += 1

        out = out_action[0] if unbatched else out_action
        return out.to(device=out_dev, dtype=out_dtype)

    @torch.no_grad()
    def observe_external_step(self, obs: Obs, issued_action: torch.Tensor) -> None:
        """Ingest one pre-takeover incumbent tick using the ACTUAL issued command (#502).

        Updates causal history, coordinate frame anchors, optional archive promotion, and
        `_prev_action` with the incumbent controller's actual issued MV command (NEVER a
        shadow neural proposal) so takeover at tick `W` starts from genuine plant history.
        """
        if self.require_wired_contract:
            validate_wired_public_obs(obs)

        ref = obs["mv_pos"]
        in_is_torch = isinstance(ref, torch.Tensor)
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

        w = self.cfg.window
        shape_changed = self._hist is None or self._batch_shape != (b, c, m)
        if shape_changed:
            self._clear_state()
            self._batch_shape = (b, c, m)
            cold_mask = torch.ones((b,), device=self.device, dtype=torch.bool)
        elif self._unit_needs_init is not None and bool(self._unit_needs_init.any().item()):
            cold_mask = self._unit_needs_init.clone()
            self._unit_needs_init = None
        else:
            cold_mask = torch.zeros((b,), device=self.device, dtype=torch.bool)

        row, _, prior_t, dt_t, write_auth_mask = self._encode_obs_step(obs, is_cold_start=cold_mask)
        if shape_changed or self._hist is None:
            self._hist = row[:, None, :, :].expand(b, w + 1, c + m, F_REC).clone()
        else:
            shifted = torch.cat((self._hist[:, 1:], row[:, None]), dim=1)
            if bool(cold_mask.any().item()):
                repeated = row[:, None, :, :].expand(b, w + 1, c + m, F_REC)
                shifted = torch.where(cold_mask[:, None, None, None], repeated, shifted)
                if self._pending_archive is not None:
                    self._pending_archive = torch.where(
                        cold_mask[:, None, None, None],
                        repeated,
                        self._pending_archive,
                    )
                if self._pending_archive_valid is not None:
                    self._pending_archive_valid = self._pending_archive_valid & (~cold_mask)
                if self._archive_chunks:
                    self._archive_chunks = [
                        torch.where(cold_mask[:, None, None, None], repeated, ch)
                        for ch in self._archive_chunks
                    ]
                if self._archive_edges is not None:
                    self._archive_edges = torch.where(
                        cold_mask[:, None, None, None, None],
                        torch.zeros_like(self._archive_edges),
                        self._archive_edges,
                    )
                if self._archive_valid is not None:
                    self._archive_valid = self._archive_valid & (~cold_mask[:, None])
                if self._archive_end_ticks is not None:
                    self._archive_end_ticks = torch.where(
                        cold_mask[:, None],
                        torch.full_like(self._archive_end_ticks, int(self._tick)),
                        self._archive_end_ticks,
                    )
            self._hist = shifted

        if self.use_archive_after_warmup and self._max_archive_k > 0:
            if self._tick > 0 and (self._tick % w == 0):
                if self._pending_archive is not None:
                    self._archive_chunks.append(self._pending_archive)
                    pend_v = (
                        self._pending_archive_valid
                        if self._pending_archive_valid is not None
                        else torch.ones((b,), device=self.device, dtype=torch.bool)
                    )[:, None]
                    pend_et = torch.full(
                        (b, 1), int(self._pending_archive_end_tick), device=self.device, dtype=torch.long
                    )
                    self._archive_valid = (
                        pend_v
                        if self._archive_valid is None
                        else torch.cat((self._archive_valid, pend_v), dim=1)
                    )
                    self._archive_end_ticks = (
                        pend_et
                        if self._archive_end_ticks is None
                        else torch.cat((self._archive_end_ticks, pend_et), dim=1)
                    )
                    if len(self._archive_chunks) > self._max_archive_k:
                        self._archive_chunks.pop(0)
                        self._archive_valid = self._archive_valid[:, 1:]
                        self._archive_end_ticks = self._archive_end_ticks[:, 1:]
                    arc_stack = torch.stack(self._archive_chunks, dim=1)
                    self._archive_edges = self.net.archive_edges(arc_stack, dt_t, prior_t)
                self._pending_archive = self._hist.clone()
                self._pending_archive_valid = torch.ones((b,), device=self.device, dtype=torch.bool)
                self._pending_archive_end_tick = self._tick

        a_ext = _to_tensor(issued_action, self.device, torch.float32, unbatched=unbatched, expected_ndim_batched=2)
        a_ext = torch.nan_to_num(a_ext, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0) * write_auth_mask.to(torch.float32)
        self._prev_action = self._clip_prev_req(obs, a_ext, write_auth_mask, unbatched=unbatched, cold_mask=cold_mask).detach().clone()
        self._ctx = None
        self._tick += 1


def policy(
    arg: Optional[str],
    device: str = "cpu",
    **kw: Any,
) -> tuple[AIOM4PublicController, dict[str, Any]]:
    """`hflash.bench` plugin factory: load an AIO M.4 checkpoint (`actor.pt`/`best.pt`/`last.pt`)."""
    if not arg:
        raise ValueError("aio.m4.hflash_controller:policy requires --arg PATH to an M.4 checkpoint")
    p = Path(arg)
    ctl = AIOM4PublicController.from_checkpoint(p, device=device, **kw)
    meta = {
        "name": model_name(ctl.cfg),
        "path": str(p),
        "privileged": False,
        "config": ctl.cfg.to_dict(),
        "obs_contract": ctl.obs_contract.to_dict(),
    }
    return ctl, meta


__all__ = [
    "WIRED_PUBLIC_OBS_REQUIRED_KEYS",
    "AIOM4PublicController",
    "policy",
    "validate_wired_public_obs",
]
