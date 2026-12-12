"""On-demand privileged training teacher sidecar (`TeacherSidecar`) for hflash.

Attaches externally to a `ProcessBatch` without mutating it. When not mounted, incurs zero memory
and zero compute overhead. Provides:
  - Local linear step-response identification labels (`labels(k)`) at logarithmic lag knots
  - Privileged local-model DMC teacher actions (`act(state, k)`) in 'now', 'late', or 'fixed' mode
"""
from __future__ import annotations

from typing import Literal, Optional

import torch

from hflash.control.dmc import DMCSolver, StepResponseModel, step_responses
from hflash.control.oracle import _active_actuator_faults, calm_free_response_linear
from hflash.core.rng import rand_stateless
from hflash.core.step import step_pure
from hflash.core.types import BIG, ProcessBatch, SimState
from hflash.protocol.obs import permute_action

LABEL_LAGS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)


class TeacherSidecar:
    """On-demand training teacher sidecar providing identification labels and teacher actions.

    Never modifies `ProcessBatch`. Marked `PRIVILEGED = True` so `PublicRunner` refuses it.
    """

    PRIVILEGED: bool = True

    def __init__(
        self,
        batch: ProcessBatch,
        *,
        mode: Literal["now", "late", "fixed"] = "late",
        horizon: int = 60,
        move_suppression: float = 1.0,
        late_range: tuple[int, int] = (10, 40),
        label_lags: tuple[int, ...] = LABEL_LAGS,
        relinearize_mech_every: int = 10,
    ) -> None:
        if mode not in ("now", "late", "fixed"):
            raise ValueError(f"mode must be 'now', 'late', or 'fixed', got {mode!r}")
        self.batch = batch
        self.mode = mode
        self.horizon = int(horizon)
        self.move_suppression = float(move_suppression)
        self.label_lags = tuple(int(l) for l in label_lags if 1 <= int(l) <= self.horizon)
        if not self.label_lags:
            self.label_lags = (min(1, self.horizon),)
        self.relinearize_mech_every = max(1, int(relinearize_mech_every))
        self._seg_cache: dict[int, tuple[StepResponseModel, DMCSolver]] = {}
        self._dyn_cache: Optional[tuple[int, torch.Tensor, StepResponseModel, DMCSolver]] = None
        self._eff_k = self._build_eff_k(batch, mode, late_range)

    @staticmethod
    def _build_eff_k(batch: ProcessBatch, mode: str, late_range: tuple[int, int]) -> torch.Tensor:
        seg_k = batch.seg_k
        if mode == "now":
            return seg_k.clone()
        if mode == "fixed":
            out = seg_k.clone()
            if out.shape[1] > 1:
                out[:, 1:] = BIG
            return out
        # 'late': delayed model renewal after process-change segments (deterministic from batch.seed)
        lo, hi = int(late_range[0]), int(late_range[1])
        u = rand_stateless(batch.seed, -777, seg_k.shape, device=batch.device, dtype=torch.float32, salt=919)
        delay = (lo + torch.floor(u * (hi - lo + 1))).long()
        delay[:, 0] = 0
        # Non-initial segments with kind >= 0 receive delayed model update
        has_ev = batch.kinds >= 0
        eff = seg_k + delay * has_ev.long()
        return eff.flip(1).cummin(1).values.flip(1)

    def _get_segment_model(self, seg_idx: int) -> tuple[StepResponseModel, DMCSolver]:
        if seg_idx not in self._seg_cache:
            sr = step_responses(
                self.batch,
                seg=seg_idx,
                k=None,
                horizon=self.horizon,
                apply_public_perm=False,
            )
            solver = DMCSolver(
                sr.S_pub,
                horizon=self.horizon,
                move_suppression=self.move_suppression,
                integ=sr.integ,
                zone_weight_ratio=sr.zone_weight_ratio_pub,
            )
            self._seg_cache[seg_idx] = (sr, solver)
        return self._seg_cache[seg_idx]

    def teacher_seg(self, k: int) -> torch.Tensor:
        return (self._eff_k <= k).sum(1) - 1

    @torch.no_grad()
    def labels(self, k: int, *, public_order: bool = True) -> torch.Tensor:
        """Local linear step-response identification labels `(B, nmv, ncv * len(label_lags))` at step `k`.

        Compressed via `asinh` in public `(scale / slew)` units.
        """
        b = self.batch
        seg_t = b.seg_at(k)
        sr = step_responses(b, seg=seg_t, k=k, horizon=self.horizon, apply_public_perm=public_order)
        lags = list(self.label_lags)
        sl = sr.S_pub[:, lags]  # (B, n_lags, ncv, nmv)
        return torch.asinh(sl).permute(0, 3, 2, 1).reshape(b.n, b.nmv, b.ncv * len(lags))

    @torch.no_grad()
    def free_response(
        self,
        state: SimState,
        k: int,
        horizon: Optional[int] = None,
    ) -> torch.Tensor:
        """Exact calm free response `(B, H, ncv)` in canonical `y_true` units from `state` at decision `k`."""
        H = int(horizon or self.horizon)
        b = self.batch
        fz = b.freeze_at(k)
        fast_y = calm_free_response_linear(fz, state, k, H)
        if fast_y is not None:
            return fast_y
        st = state.clone()
        zero_a = torch.zeros(b.n, b.nmv, dtype=b.dtype, device=b.device)
        ys = []
        for j in range(H):
            st, _ = step_pure(fz, st, zero_a, k + j, guard_mode="fixed", calm=True, unpermute=False)
            ys.append(st.yt)
        return torch.stack(ys, dim=1)  # (B, H, ncv)

    @torch.no_grad()
    def act(
        self,
        state: SimState,
        k: int,
        *,
        full_plan: bool = False,
        public_order: bool = True,
    ) -> torch.Tensor:
        """Compute privileged teacher move `(B, nmv)` in `[-1, 1]` (or plan `(B, M, nmv)` if `full_plan=True`)."""
        b = self.batch
        c = b.c
        seg_now = b.seg_at(k)
        t_task = b.task(seg_now, k)

        if self.mode == "fixed":
            sr, solver = self._get_segment_model(0)
        else:
            use_seg = seg_now if self.mode == "now" else self.teacher_seg(k)
            need_rebuild = True
            if self._dyn_cache is not None:
                last_k, last_seg, sr_c, solver_c = self._dyn_cache
                same_seg = bool((use_seg == last_seg).all())
                if same_seg and (k - last_k) >= 0 and (k - last_k) < self.relinearize_mech_every:
                    sr, solver = sr_c, solver_c
                    need_rebuild = False
            if need_rebuild:
                sr = step_responses(b, seg=use_seg, k=k, horizon=self.horizon, state=state, apply_public_perm=False)
                solver = DMCSolver(
                    sr.S_pub,
                    horizon=self.horizon,
                    move_suppression=self.move_suppression,
                    integ=sr.integ,
                    zone_weight_ratio=sr.zone_weight_ratio_pub,
                )
                self._dyn_cache = (int(k), use_seg.clone(), sr, solver)

        y_free_raw = self.free_response(state, k, horizon=self.horizon)  # (B, H, ncv)
        scale = t_task["scale"].clamp_min(1e-12)
        tgt = torch.where(c["rst"] > 0, t_task["rtgt"], state.target)
        y_free_rel = (y_free_raw - tgt[:, None, :]) / scale[:, None, :]
        z_lo_rel = (t_task["lo"] - tgt) / scale
        z_hi_rel = (t_task["hi"] - tgt) / scale
        slew = c["slew"].clamp_min(1e-12)
        u_lo_rel = (t_task["ulo"] - state.u) / slew
        u_hi_rel = (t_task["uhi"] - state.u) / slew
        stick_mv, slew_mult = _active_actuator_faults(b.freeze_at(k))
        mvm_eff = c["mvm"] * (~stick_mv).to(b.dtype)

        mv_out = solver.solve(
            y_free_rel,
            y_target=torch.zeros_like(tgt),
            cv_is_tracked=c["trk"],
            cv_is_zone=c["zon"],
            cv_priority=t_task["cvw"],
            cv_mask=c["rowm"],
            z_lo=z_lo_rel,
            z_hi=z_hi_rel,
            u_lo_rel=u_lo_rel,
            u_hi_rel=u_hi_rel,
            mv_mask=mvm_eff,
            slew_scale=slew_mult,
            full_plan=full_plan,
        )
        if public_order and b.mv_perm is not None:
            mv_out = permute_action(mv_out, b.mv_perm)
        return mv_out
