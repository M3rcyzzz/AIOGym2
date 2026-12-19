"""GPU-batched Hflash `pretrain_suite` mechanistic ODE bridge for AIO M.4 direct RL.

Bridges Hflash's MIT-licensed `pretrain_suite` mechanistic ODE plants into AIO M.4's exact
public observation and RL rollout contract:
    - `hist (B*G, W+1, C+M, 10)`, optional `archive (B*G, K, W+1, C+M, 10)`
    - `snap (B*G, C+M, 10)`, `spec (B*G, C+M, 6)`, `prior (B*G, C, M, 3)`, `dt (B*G,)`
    - `fork(G)` with bit-exact exogenous sharing across sibling forks (including stateless
      SplitMix64 noise seeds and `MechGroupRuntime` ODE solvers)
    - `step(action) -> (cost (B*G,), metrics (B*G, 6))` plus `last_max_viol`,
      `last_any_viol`, and `last_econ_cost` for the 8-metric contract.

ZERO DATA LEAKAGE GUARANTEE:
    `HflashPretrainArena` strictly draws ONLY from `hflash.plants.pretrain_suite`
    (`suite == "pretrain_suite"`, `split == "train"`, `heldout == False`) and explicitly
    asserts disjointness from all 20 frozen evaluation families (`mech-heldout` +
    `mech-industrial`, i.e., `core_suite` heldout, `modern_suite` heldout, and
    `contrib_suite`) both at import time and on every instantiation.
"""
from __future__ import annotations

from dataclasses import fields as dataclass_fields
from typing import Any, Literal, Optional

import torch

from aio.m4.core import F_REC, F_SPEC
from aio.m4.hflash_controller import _build_prior
from hflash.bench.suites import MECH_HELDOUT_FAMILIES, MECH_INDUSTRIAL_FAMILIES
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import ProcessBatch, SimState
from hflash.plants.mech_builder import build_mech
from hflash.plants.pretrain_suite import PRETRAIN_PLANTS
from hflash.plants.registry import get_plant, list_plants

# ---------------------------------------------------------------------------
# Strict zero-leakage plant discovery (pretrain_suite ONLY)
# ---------------------------------------------------------------------------
FROZEN_EVAL_PLANTS: frozenset[str] = frozenset(
    list(MECH_HELDOUT_FAMILIES)
    + list(MECH_INDUSTRIAL_FAMILIES)
    + [info.name for info in list_plants(split="eval", include_contrib=True)]
    + [info.name for info in list_plants(heldout=True, include_contrib=True)]
)

_PRETRAIN_INFOS = tuple(
    info
    for info in list_plants(suite="pretrain_suite", split="train", heldout=False, include_contrib=False)
    if info.name in PRETRAIN_PLANTS
)

HFLASH_PRETRAIN_PLANTS: tuple[str, ...] = tuple(info.name for info in _PRETRAIN_INFOS)
_HFLASH_PRETRAIN_SET: frozenset[str] = frozenset(HFLASH_PRETRAIN_PLANTS)

# Static compact (C, M) dimension metadata (no symbolic compilation at import time).
HFLASH_PRETRAIN_DIMS: dict[str, tuple[int, int]] = {
    info.name: (max(int(info.ncv), int(info.ny)), int(info.nmv)) for info in _PRETRAIN_INFOS
}

# Hard import-time zero-leakage invariants.
assert len(HFLASH_PRETRAIN_PLANTS) > 0, "No Hflash pretrain_suite plants discovered"
assert len(FROZEN_EVAL_PLANTS) >= 20, f"Expected >=20 frozen eval plants, got {len(FROZEN_EVAL_PLANTS)}"
assert _HFLASH_PRETRAIN_SET.isdisjoint(FROZEN_EVAL_PLANTS), (
    f"DATA LEAKAGE: HFLASH_PRETRAIN_PLANTS overlaps FROZEN_EVAL_PLANTS: "
    f"{sorted(_HFLASH_PRETRAIN_SET & FROZEN_EVAL_PLANTS)}"
)
for _pname in HFLASH_PRETRAIN_PLANTS:
    _pinfo = get_plant(_pname, include_contrib=False)
    assert (
        _pinfo.suite == "pretrain_suite" and _pinfo.split == "train" and (not _pinfo.heldout)
    ), f"Invalid pretrain plant metadata for {_pname!r}: {_pinfo}"

# Scale factor converting Hflash tracking/zone bands into Field-equivalent cost units
# (1 Hflash band ~= 0.25 Field units so RLOO advantages match Field scale cleanly).
_BAND_TO_FIELD: float = 0.25
_HUBER_DELTA: float = 3.0


def _huber_sq(x: torch.Tensor, delta: float = _HUBER_DELTA) -> torch.Tensor:
    """Quadratic up to `delta`, linear beyond `delta` (exact x^2 inside `|x| <= delta`)."""
    ax = x.abs()
    return torch.where(ax <= delta, x * x, 2.0 * delta * ax - delta * delta)


def _fork_sim_state(state: SimState, groups: int) -> SimState:
    """Contiguously replicate every batched tensor in `SimState` along dim 0."""
    return SimState(
        **{
            f.name: (
                getattr(state, f.name).repeat_interleave(groups, dim=0).clone()
                if getattr(state, f.name) is not None
                else None
            )
            for f in dataclass_fields(state)
        }
    )


class HflashPretrainArena:
    """GPU-batched M.4 direct-RL adapter over Hflash's `pretrain_suite` mechanistic ODEs.

    Encodes Hflash public normalized `Obs` into M.4's exact fixed-origin causal coordinates
    (identical to `AIOM4PublicController._encode_obs_step(..., units="normalized")`) so policies
    trained on `HflashPretrainArena` transfer cleanly to Hflash evaluation suites with zero
    representation gap.
    """

    def __init__(
        self,
        cfg: Any,
        b: int,
        plant_name: str,
        seed: int,
        device: Any,
        steps: int,
        prior: str = "full",
        history: str = "mixed",
        archive_k: Optional[int] = None,
        guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "static_guarded",
        permute_slots: bool = True,
        nseg: Optional[int] = None,
    ) -> None:
        # Strict zero-leakage validation on every instantiation.
        if plant_name in FROZEN_EVAL_PLANTS:
            raise ValueError(
                f"ZERO-LEAKAGE VIOLATION: plant {plant_name!r} is a frozen evaluation plant "
                f"and is forbidden in HflashPretrainArena"
            )
        if plant_name not in _HFLASH_PRETRAIN_SET:
            raise ValueError(
                f"Plant {plant_name!r} is not in Hflash pretrain_suite "
                f"(allowed: {HFLASH_PRETRAIN_PLANTS})"
            )
        pinfo = get_plant(plant_name, include_contrib=False)
        if pinfo.suite != "pretrain_suite" or pinfo.split != "train" or pinfo.heldout:
            raise ValueError(
                f"ZERO-LEAKAGE VIOLATION: plant {plant_name!r} has suite={pinfo.suite!r}, "
                f"split={pinfo.split!r}, heldout={pinfo.heldout}"
            )
        if prior not in ("full", "mixed", "none"):
            raise ValueError(f"Unsupported prior={prior!r}; expected one of ('full', 'mixed', 'none')")
        if history not in ("mixed", "random", "pi", "quiet"):
            raise ValueError(f"Unsupported history={history!r}; expected one of ('mixed', 'random', 'pi', 'quiet')")
        if int(b) < 1 or int(steps) < 1:
            raise ValueError(f"b and steps must be positive integers, got b={b}, steps={steps}")

        k_arc = int(getattr(cfg, "archive", 0)) if archive_k is None else int(archive_k)
        if k_arc < 0:
            raise ValueError(f"archive_k must be >= 0, got {k_arc}")

        out_dev = torch.device(device)
        # Hflash solver supports CPU and CUDA natively; fall back to CPU physics on MPS/other.
        sim_dev = out_dev if out_dev.type in ("cpu", "cuda") else torch.device("cpu")

        self.b = int(b)
        self.plant_name = str(plant_name)
        self.steps = int(steps)
        self.dev = device
        self._out_dev = out_dev
        self._sim_dev = sim_dev
        self.groups = 1
        self.prior_mode = str(prior)
        self.history_kind = str(history)
        self.guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = guard_mode
        self.window = int(cfg.window)
        self.archive_k = k_arc
        self.w = self.window * (1 + k_arc)
        self.seed = int(seed)

        total_horizon = self.w + self.steps
        nseg_use = int(nseg) if nseg is not None else min(8, max(4, total_horizon // 80 + 2))

        self._batch: ProcessBatch = build_mech(
            self.b,
            seed=self.seed,
            plants=[self.plant_name],
            dims="compact",
            device=sim_dev,
            dtype=torch.float32,
            nseg=nseg_use,
            permute_slots=bool(permute_slots),
            include_contrib=False,
            fast_train=True,
        )
        self.c = int(self._batch.ncv)
        self.m = int(self._batch.nmv)

        # Build causal prehistory and archive over w = window * (1 + archive_k) ticks.
        self._sim_k: int = 0
        self._state: SimState
        self._cum_tgt_shift: torch.Tensor
        full_hist, spec_takeover, prior_takeover, dt_takeover = self._build_prehistory()

        # Freeze static episode metadata (spec, prior, dt) at takeover so rollout == replay!
        self.spec = spec_takeover.to(device=out_dev, dtype=torch.float32)
        self.prior = prior_takeover.to(device=out_dev, dtype=torch.float32)
        self.dt = dt_takeover.to(device=out_dev, dtype=torch.float32)

        if k_arc > 0:
            chunks = [
                full_hist[:, j * self.window : (j + 1) * self.window + 1]
                for j in range(k_arc)
            ]
            self.archive: Optional[torch.Tensor] = torch.stack(chunks, dim=1).to(
                device=out_dev, dtype=torch.float32
            ).clone()
            self.hist = full_hist[:, -self.window - 1 :].to(device=out_dev, dtype=torch.float32).clone()
        else:
            self.archive = None
            self.hist = full_hist.to(device=out_dev, dtype=torch.float32).clone()

        self.snap = self.hist[:, -1].clone()
        self.time = 0

        # 8-metric contract buffers (updated on every step()).
        z_b = torch.zeros(self.b, device=out_dev, dtype=torch.float32)
        self.last_max_viol = z_b.clone()
        self.last_any_viol = torch.zeros(self.b, device=out_dev, dtype=torch.bool)
        self.last_econ_cost = z_b.clone()

    def _encode_obs(
        self,
        obs: dict[str, Any],
        prev_req: torch.Tensor,
        *,
        is_cold_start: bool,
        cum_tgt_shift: torch.Tensor,
        prior_mask: Optional[torch.Tensor] = None,
        compute_static: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Map one normalized Hflash `Obs` dict into M.4's exact 10-rec / 6-spec / 3-prior tensors."""
        dev = self._sim_dev
        f32 = torch.float32

        cv_value = obs["cv_value"].to(device=dev, dtype=f32)
        cv_prev_target = obs["cv_prev_target"].to(device=dev, dtype=f32)
        cv_lo = obs["cv_lo"].to(device=dev, dtype=f32)
        cv_hi = obs["cv_hi"].to(device=dev, dtype=f32)
        cv_tol = obs["cv_tol"].to(device=dev, dtype=f32)
        cv_mask = obs["cv_mask"].to(device=dev, dtype=f32)
        cv_is_zone = obs["cv_is_zone"].to(device=dev, dtype=f32)
        cv_is_dv = obs["cv_is_dv"].to(device=dev, dtype=f32)
        cv_known = obs["cv_known"].to(device=dev, dtype=f32)
        cv_age = obs["cv_age"].to(device=dev, dtype=f32)
        cv_priority = obs["cv_priority"].to(device=dev, dtype=f32)
        cv_zone_w = obs.get("cv_zone_weight")
        cv_zone_w_t = cv_zone_w.to(device=dev, dtype=f32) if cv_zone_w is not None else cv_priority

        mv_pos = obs["mv_pos"].to(device=dev, dtype=f32)
        mv_lo = obs["mv_lo"].to(device=dev, dtype=f32)
        mv_hi = obs["mv_hi"].to(device=dev, dtype=f32)
        mv_slew = obs["mv_slew"].to(device=dev, dtype=f32)
        mv_slew_nom = obs["mv_slew_nom"].to(device=dev, dtype=f32)
        mv_mask = obs["mv_mask"].to(device=dev, dtype=f32)
        dt_vec = obs["dt"].to(device=dev, dtype=f32).reshape(-1).clamp_min(1e-4)

        n_b, c = cv_value.shape
        m = mv_pos.shape[1]
        active_cv = cv_mask > 0.5
        active_mv = mv_mask > 0.5
        is_zone = (cv_is_zone > 0.5) & active_cv
        is_dv = (cv_is_dv > 0.5) & active_cv
        known_b = (cv_known > 0.5) & active_cv

        # Fixed-origin causal CV normalization (exact match with AIOM4PublicController).
        if is_cold_start:
            new_shift = torch.zeros_like(cum_tgt_shift)
        else:
            new_shift = cum_tgt_shift + (-cv_prev_target) * cv_mask
        ref_norm = new_shift * cv_mask
        val_norm = torch.where(known_b, cv_value + ref_norm, ref_norm) * cv_mask
        lo_cv_norm = (cv_lo + ref_norm) * cv_mask
        hi_cv_norm = (cv_hi + ref_norm) * cv_mask
        tol_norm = cv_tol.clamp_min(1e-6) * cv_mask
        age_s = (cv_age * dt_vec[:, None]).clamp_min(0.0) * cv_mask

        zone_mid = 0.5 * (lo_cv_norm + hi_cv_norm)
        zone_half = (0.5 * (hi_cv_norm - lo_cv_norm)).clamp_min(1e-6)
        ref_cv = torch.where(is_zone, zone_mid, ref_norm)
        ref_cv = torch.where(is_dv | (~active_cv), val_norm, ref_cv)
        tol_cv = torch.where(is_zone, zone_half, tol_norm) * cv_mask
        ok_cv = known_b.to(f32)
        zmask_cv = is_zone.to(f32)

        z_cv = torch.zeros((n_b, c), device=dev, dtype=f32)
        row_cv = torch.stack(
            (val_norm, ok_cv, age_s, ref_cv, z_cv, z_cv, z_cv, z_cv, z_cv, z_cv),
            dim=-1,
        )

        # MV normalization (exact match with AIOM4PublicController).
        mv_width = (mv_hi - mv_lo).clamp_min(0.0)
        pinned = (mv_width <= 1e-9) | (mv_slew <= 1e-9)
        mv_movable = active_mv & (~pinned)
        mv_mid = 0.5 * (mv_lo + mv_hi)
        mv_half = 0.5 * torch.maximum(mv_width, (mv_slew_nom / 64.0).clamp_min(1e-9))

        z_mv = torch.zeros((n_b, m), device=dev, dtype=f32)
        q_norm = torch.where(active_mv, (mv_pos - mv_mid) / mv_half, z_mv)
        lo_mv_norm = torch.where(active_mv, (mv_lo - mv_mid) / mv_half, z_mv)
        hi_mv_norm = torch.where(active_mv, (mv_hi - mv_mid) / mv_half, z_mv)
        rate_norm = torch.where(active_mv, mv_slew_nom / mv_half, z_mv)

        mv_ach_raw = obs.get("mv_achieved")
        if mv_ach_raw is not None:
            mv_ach = mv_ach_raw.to(device=dev, dtype=f32)
            ach_norm = torch.where(active_mv, (mv_ach - mv_mid) / mv_half, z_mv)
            ach_known_raw = obs.get("mv_ach_known")
            read_ok = (
                ach_known_raw.to(device=dev, dtype=f32) if ach_known_raw is not None else mv_mask
            ) * mv_mask
            gap = (q_norm - ach_norm) * read_ok
            mv_sat_raw = obs.get("mv_sat")
            if mv_sat_raw is not None:
                sat = mv_sat_raw.to(device=dev, dtype=f32) * read_ok
            else:
                sat = ((ach_norm >= hi_mv_norm - 1e-3).to(f32) - (ach_norm <= lo_mv_norm + 1e-3).to(f32)) * read_ok
        else:
            ach_norm = q_norm
            read_ok = z_mv
            gap = z_mv
            sat = z_mv

        mv_conf_raw = obs.get("mv_confirmed")
        ack = (mv_conf_raw.to(device=dev, dtype=f32) if mv_conf_raw is not None else mv_mask) * mv_mask
        mv_lim_raw = obs.get("mv_lim_conflict")
        lim_conflict = mv_lim_raw.to(device=dev, dtype=f32) if mv_lim_raw is not None else z_mv
        write_auth = mv_movable.to(f32) * (1.0 - lim_conflict).clamp(0.0, 1.0)
        ok_mv = mv_mask
        role_mv = mv_mask

        row_mv = torch.stack(
            (q_norm, ok_mv, z_mv, prev_req * mv_mask, gap, read_ok, sat, ack, write_auth, role_mv),
            dim=-1,
        )
        row = torch.nan_to_num(torch.cat((row_cv, row_mv), dim=1), nan=0.0, posinf=16.0, neginf=-16.0)

        spec_t: Optional[torch.Tensor] = None
        prior_t: Optional[torch.Tensor] = None
        dt_out: Optional[torch.Tensor] = None
        if compute_static:
            zone_w_eff = torch.where(cv_zone_w_t > 0.0, cv_zone_w_t, cv_priority)
            weight_cv = (
                torch.where(
                    is_dv | (~active_cv),
                    torch.zeros_like(cv_priority),
                    torch.where(is_zone, zone_w_eff, cv_priority),
                )
                * cv_mask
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
            spec_t = torch.nan_to_num(
                torch.cat((spec_cv, spec_mv), dim=1), nan=0.0, posinf=16.0, neginf=-16.0
            )
            prior_t = _build_prior(
                cv_mask=cv_mask,
                cv_is_dv=cv_is_dv,
                mv_mask=mv_mask,
                pairing=obs["pairing"].to(device=dev, dtype=f32),
                gain_sign=obs["gain_sign"].to(device=dev, dtype=f32),
                pair_sign=obs["pair_sign"].to(device=dev, dtype=f32)
                if obs.get("pair_sign") is not None
                else None,
                is_paired=(self.prior_mode != "none"),
            )
            if self.prior_mode == "mixed" and prior_mask is not None:
                active_edge = (
                    (cv_mask[:, :, None] > 0.5)
                    & (cv_is_dv[:, :, None] <= 0.5)
                    & (mv_mask[:, None, :] > 0.5)
                )
                hide = active_edge & (~prior_mask)
                unknown_edge = torch.stack(
                    (
                        torch.ones((n_b, c, m), device=dev, dtype=f32),
                        torch.zeros((n_b, c, m), device=dev, dtype=f32),
                        torch.zeros((n_b, c, m), device=dev, dtype=f32),
                    ),
                    dim=-1,
                )
                prior_t = torch.where(hide[..., None], unknown_edge, prior_t)
            dt_out = dt_vec

        return (
            row,
            new_shift,
            val_norm,
            ref_cv,
            q_norm,
            ach_norm,
            write_auth,
            zmask_cv,
            rate_norm.clamp_min(1e-4),
            mv_movable,
            spec_t,
            prior_t,
            dt_out,
        )

    @torch.no_grad()
    def _warmup_batch(
        self,
        batch: ProcessBatch,
        gen: torch.Generator,
        *,
        calm_fallback: bool = False,
    ) -> tuple[
        SimState,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Run `self.w` causal pre-takeover steps on `batch` and return full history + takeover state."""
        dev = self._sim_dev
        f32 = torch.float32
        n_b = batch.n
        c, m = batch.ncv, batch.nmv
        w_pre = self.w

        st = hflash_reset(batch, calm=False)
        cum_shift = torch.zeros((n_b, c), device=dev, dtype=f32)
        zero_req = torch.zeros((n_b, m), device=dev, dtype=f32)

        # Per-episode randomized prehistory style: PRBS+PI / PI / quiet.
        if calm_fallback or self.history_kind == "quiet":
            prbs_amp = torch.zeros((n_b, 1), device=dev, dtype=f32)
            kp_pre = torch.full((n_b, 1), 0.14, device=dev, dtype=f32)
            ki_pre = torch.full((n_b, 1), 0.025, device=dev, dtype=f32)
            stale_recent = torch.zeros((n_b, 1), device=dev, dtype=torch.bool)
        else:
            u_style = torch.rand((n_b,), generator=gen, device=dev, dtype=f32)
            if self.history_kind == "random":
                use_prbs = torch.ones((n_b,), device=dev, dtype=torch.bool)
            elif self.history_kind == "pi":
                use_prbs = torch.zeros((n_b,), device=dev, dtype=torch.bool)
            else:
                # mixed: ~55% PRBS+PI, ~25% PI, ~20% quiet
                use_prbs = u_style < 0.55
            is_quiet = (self.history_kind == "mixed") & (u_style >= 0.80)
            prbs_amp = torch.where(
                use_prbs,
                0.08 + 0.14 * torch.rand((n_b,), generator=gen, device=dev, dtype=f32),
                torch.zeros((n_b,), device=dev, dtype=f32),
            )[:, None]
            kp_pre = torch.where(
                is_quiet,
                torch.full((n_b,), 0.10, device=dev, dtype=f32),
                0.12 + 0.14 * torch.rand((n_b,), generator=gen, device=dev, dtype=f32),
            )[:, None]
            ki_pre = torch.where(
                is_quiet,
                torch.full((n_b,), 0.015, device=dev, dtype=f32),
                0.015 + 0.030 * torch.rand((n_b,), generator=gen, device=dev, dtype=f32),
            )[:, None]
            stale_recent = (
                (torch.rand((n_b, 1), generator=gen, device=dev, dtype=f32) < 0.25)
                if self.archive_k >= 1
                else torch.zeros((n_b, 1), device=dev, dtype=torch.bool)
            )

        # Pre-generate piecewise-constant PRBS nudges so every MV excites causally.
        hold_len = 8
        n_blk = (w_pre + hold_len - 1) // hold_len
        prbs_blocks = (2.0 * torch.rand((n_b, n_blk, m), generator=gen, device=dev, dtype=f32) - 1.0)
        prbs_seq = prbs_blocks.repeat_interleave(hold_len, dim=1)[:, :w_pre] * prbs_amp[:, None, :]
        if self.archive_k >= 1:
            # Optionally quieten the recent window so archive recall carries identification evidence.
            recent_start = w_pre - self.window
            prbs_seq[:, recent_start:] = torch.where(
                stale_recent[:, None, :],
                torch.zeros_like(prbs_seq[:, recent_start:]),
                prbs_seq[:, recent_start:],
            )

        # Static partial visibility mask for prior == "mixed".
        prior_mask: Optional[torch.Tensor] = None
        if self.prior_mode == "mixed":
            prior_mask = torch.rand((n_b, c, m), generator=gen, device=dev, dtype=f32) < 0.65

        full_hist = torch.empty((n_b, w_pre + 1, c + m, F_REC), device=dev, dtype=f32)
        obs0_paired = hflash_observe(batch, st, 0, units="normalized", unpaired=False)
        obs0_pub = (
            hflash_observe(batch, st, 0, units="normalized", unpaired=True)
            if self.prior_mode == "none"
            else obs0_paired
        )
        (
            row0,
            cum_shift,
            val_norm,
            ref_cv,
            q_norm,
            ach_norm,
            write_auth,
            zmask_cv,
            rate_norm,
            _,
            _,
            _,
            _,
        ) = self._encode_obs(obs0_pub, zero_req, is_cold_start=True, cum_tgt_shift=cum_shift)
        full_hist[:, 0] = row0

        # Pre-controller state (incremental PI on paired public obs).
        pair_w = obs0_paired["pairing"].to(device=dev, dtype=f32) * obs0_paired["gain_sign"].to(
            device=dev, dtype=f32
        )[:, None, :]
        pair_norm = pair_w.abs().sum(dim=1).clamp_min(1.0)
        prev_sig = torch.zeros((n_b, m), device=dev, dtype=f32)
        obs_cur_paired = obs0_paired

        for k in range(w_pre):
            cv_val_p = obs_cur_paired["cv_value"].to(device=dev, dtype=f32)
            cv_m_p = obs_cur_paired["cv_mask"].to(device=dev, dtype=f32)
            cv_trk_p = obs_cur_paired["cv_is_tracked"].to(device=dev, dtype=f32)
            cv_kn_p = obs_cur_paired["cv_known"].to(device=dev, dtype=f32)
            err_cv = (-cv_val_p) * cv_m_p * cv_trk_p * cv_kn_p
            sig = (err_cv[:, :, None] * pair_w).sum(dim=1) / pair_norm
            u_pi = (kp_pre * (sig - prev_sig) + ki_pre * sig).clamp(-0.55, 0.55)
            prev_sig = sig

            # Gentle mean-reversion toward MV center only when PRBS is active to avoid boundary drift.
            u_act = (u_pi + prbs_seq[:, k] - 0.04 * q_norm * (prbs_amp > 0).to(f32)).clamp(-0.75, 0.75)
            u_act = u_act * write_auth * (~(st.tripped | st.fail))[:, None].to(f32)

            st, _ = hflash_step(batch, st, u_act, k, guard_mode=self.guard_mode, calm=False, unpermute=True)
            obs_cur_paired = hflash_observe(batch, st, k + 1, units="normalized", unpaired=False)
            obs_pub = (
                hflash_observe(batch, st, k + 1, units="normalized", unpaired=True)
                if self.prior_mode == "none"
                else obs_cur_paired
            )
            is_last = k == w_pre - 1
            (
                row_k,
                cum_shift,
                val_norm,
                ref_cv,
                q_norm,
                ach_norm,
                write_auth,
                zmask_cv,
                rate_norm,
                _,
                spec_t,
                prior_t,
                dt_out,
            ) = self._encode_obs(
                obs_pub,
                u_act,
                is_cold_start=False,
                cum_tgt_shift=cum_shift,
                prior_mask=prior_mask,
                compute_static=is_last,
            )
            full_hist[:, k + 1] = row_k

        assert spec_t is not None and prior_t is not None and dt_out is not None
        return (
            st,
            full_hist,
            cum_shift,
            val_norm,
            ref_cv,
            q_norm,
            ach_norm,
            write_auth,
            zmask_cv,
            rate_norm,
            spec_t,
            prior_t,
            dt_out,
        )

    @torch.no_grad()
    def _build_prehistory(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build causal prehistory with selective calm fallback if any unit trips pre-takeover."""
        gen = torch.Generator(device=self._sim_dev).manual_seed((self.seed * 6364136223846793005 + 1442695040888963407) & ((1 << 63) - 1))
        (
            st,
            full_hist,
            cum_shift,
            val_norm,
            ref_cv,
            q_norm,
            ach_norm,
            write_auth,
            zmask_cv,
            rate_norm,
            spec_t,
            prior_t,
            dt_out,
        ) = self._warmup_batch(self._batch, gen, calm_fallback=False)

        # If any episode tripped during noisy PRBS prehistory, cleanly re-warm ONLY those
        # episodes with calm gentle-PI-only so RL rollouts start live and physically continuous.
        bad_pre = st.tripped | st.fail
        if bool(bad_pre.any().item()):
            bad_idx = bad_pre.nonzero().flatten()
            sub_batch = self._batch.select_units(bad_idx)
            gen_fb = torch.Generator(device=self._sim_dev).manual_seed((self.seed + 918273) & ((1 << 63) - 1))
            (
                st_fb,
                hist_fb,
                shift_fb,
                val_fb,
                ref_fb,
                q_fb,
                ach_fb,
                auth_fb,
                zm_fb,
                rate_fb,
                spec_fb,
                prior_fb,
                dt_fb,
            ) = self._warmup_batch(sub_batch, gen_fb, calm_fallback=True)
            # Merge recovered units back into state & tensors.
            merged_fields = {}
            for f in dataclass_fields(st):
                v_all = getattr(st, f.name)
                v_fb = getattr(st_fb, f.name)
                if v_all is None:
                    merged_fields[f.name] = None
                else:
                    v_new = v_all.clone()
                    v_new[bad_idx] = v_fb
                    merged_fields[f.name] = v_new
            st = SimState(**merged_fields)
            full_hist[bad_idx] = hist_fb
            cum_shift[bad_idx] = shift_fb
            val_norm[bad_idx] = val_fb
            ref_cv[bad_idx] = ref_fb
            q_norm[bad_idx] = q_fb
            ach_norm[bad_idx] = ach_fb
            write_auth[bad_idx] = auth_fb
            zmask_cv[bad_idx] = zm_fb
            rate_norm[bad_idx] = rate_fb
            spec_t[bad_idx] = spec_fb
            prior_t[bad_idx] = prior_fb
            dt_out[bad_idx] = dt_fb

        self._state = st
        self._sim_k = self.w
        self._cum_tgt_shift = cum_shift

        out_dev = self._out_dev
        self.y = val_norm.to(device=out_dev, dtype=torch.float32)
        self.target = ref_cv.to(device=out_dev, dtype=torch.float32)
        self.q = q_norm.to(device=out_dev, dtype=torch.float32)
        self.a = ach_norm.to(device=out_dev, dtype=torch.float32)
        self.mob = write_auth.to(device=out_dev, dtype=torch.float32)
        self.zmask = zmask_cv.to(device=out_dev, dtype=torch.float32)
        self.rate = rate_norm.to(device=out_dev, dtype=torch.float32)
        self.dead = (st.tripped | st.fail).to(device=out_dev, dtype=torch.bool)
        return full_hist, spec_t, prior_t, dt_out

    def fork(self, groups: int) -> None:
        """Clone `ProcessBatch`, `SimState`, and all batched tensors across `groups` sibling forks.

        Preserves bit-identical exogenous disturbances, sensor noise (via per-unit SplitMix64
        seeds in `ProcessBatch.select_units`), and mechanistic ODE states across siblings while
        allowing independent action trajectories to diverge cleanly.
        """
        g = int(groups)
        if g < 1:
            raise ValueError(f"groups must be >= 1, got {groups}")
        if g == 1:
            return
        if self.groups != 1:
            raise ValueError("one fork per context")

        idx = torch.arange(self.b, device=self._sim_dev, dtype=torch.long).repeat_interleave(g)
        self._batch = self._batch.select_units(idx)
        self._state = _fork_sim_state(self._state, g)

        for name, val in list(vars(self).items()):
            if isinstance(val, torch.Tensor) and val.ndim >= 1 and val.shape[0] == self.b:
                setattr(self, name, val.repeat_interleave(g, dim=0).clone())
        self.groups = g

    @torch.no_grad()
    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one mechanistic ODE control step and return `(cost, metrics)` in FP32."""
        sim_dev = self._sim_dev
        out_dev = self._out_dev
        f32 = torch.float32

        act = action.to(device=sim_dev, dtype=f32).clamp(-1.0, 1.0)
        dead_sim = self.dead.to(device=sim_dev, dtype=torch.bool)
        mob_sim = self.mob.to(device=sim_dev, dtype=f32)
        active = (~dead_sim).to(f32)
        req = act * active[:, None] * mob_sim

        u0 = self._state.u
        xv0 = self._state.xv

        new_st, out = hflash_step(
            self._batch,
            self._state,
            req,
            self._sim_k,
            guard_mode=self.guard_mode,
            calm=False,
            unpermute=True,
        )
        self._state = new_st
        self._sim_k += 1
        self.time += 1

        # Compute clean Field-scaled control cost & 6-metric / 8-metric outputs.
        bc = self._batch.c
        seg = self._batch.seg_at(self._sim_k - 1)
        task_cur = self._batch.task(seg, self._sim_k - 1)
        trk_mask = bc["trk"].to(f32)
        zon_mask = bc["zon"].to(f32)
        ctrl_mask = (trk_mask + zon_mask).clamp(0.0, 1.0)
        n_ctrl = ctrl_mask.sum(dim=1).clamp_min(1.0)
        cvw = task_cur["cvw"].to(f32)
        mvm = bc["mvm"].to(f32)
        n_mv = mvm.sum(dim=1).clamp_min(1.0)
        slew_nom = bc["slew"].to(f32).clamp_min(1e-6)

        e_trk = (out.erc.to(f32) * _BAND_TO_FIELD) * trk_mask
        e_zon = (out.viol.to(f32) * _BAND_TO_FIELD) * zon_mask
        trk_term = (_huber_sq(e_trk, _HUBER_DELTA) * cvw).sum(dim=1) / n_ctrl
        zon_term = (4.0 * _huber_sq(e_zon, _HUBER_DELTA)).sum(dim=1) / n_ctrl

        du_cmd = (new_st.u - u0).abs().to(f32) * mvm
        dxv_act = (new_st.xv - xv0).abs().to(f32) * mvm
        travel_frac = dxv_act / slew_nom
        cmd_frac = du_cmd / slew_nom

        travel_pen = 0.025 * travel_frac.square().sum(dim=1) / n_mv
        cmd_pen = 0.018 * cmd_frac.sum(dim=1) / n_mv

        bad = (out.trip | out.fail).to(torch.bool)
        newtrip = bad & (~dead_sim)
        dead_next = dead_sim | bad

        loss = trk_term + zon_term + travel_pen + cmd_pen
        cost = loss * active + 0.5 * newtrip.to(f32) + 3.0 * dead_next.to(f32)
        cost = torch.nan_to_num(cost, nan=3.0, posinf=3.0, neginf=0.0)

        # Scaled travel in [-1, 1] normalized span (2 * [0, 1] travel) matching Field's metric scale.
        travel_span = (2.0 * dxv_act).sum(dim=1)
        cmd_span = (2.0 * du_cmd).sum(dim=1)
        iae_val = (e_trk.abs() + e_zon.abs()).sum(dim=1) / n_ctrl
        in_band_val = ((~out.outside).to(f32) * ctrl_mask).sum(dim=1) / n_ctrl

        metrics = torch.stack(
            (
                iae_val * active,
                travel_span * active,
                newtrip.to(f32),
                active,
                in_band_val * active,
                cmd_span * active,
            ),
            dim=-1,
        )
        metrics = torch.nan_to_num(metrics, nan=0.0, posinf=0.0, neginf=0.0)

        # Constraint violation & economic cost attributes (8-metric contract).
        max_viol = (out.viol.to(f32) * _BAND_TO_FIELD * zon_mask).amax(dim=1) * active
        any_viol = ((max_viol > 1e-6) | bad) & (~dead_sim)
        econ_cost = torch.zeros_like(max_viol)

        # Observe public state after step (NEVER mutate self.spec / self.prior / self.dt).
        obs_next = hflash_observe(
            self._batch,
            self._state,
            self._sim_k,
            units="normalized",
            unpaired=(self.prior_mode == "none"),
        )
        (
            row_next,
            cum_next,
            val_norm,
            ref_cv,
            q_norm,
            ach_norm,
            write_auth,
            zmask_cv,
            rate_norm,
            _,
            _,
            _,
            _,
        ) = self._encode_obs(
            obs_next,
            req,
            is_cold_start=False,
            cum_tgt_shift=self._cum_tgt_shift,
            compute_static=False,
        )
        self._cum_tgt_shift = torch.nan_to_num(cum_next, nan=0.0, posinf=0.0, neginf=0.0)

        self.snap = row_next.to(device=out_dev, dtype=f32)
        self.y = val_norm.to(device=out_dev, dtype=f32)
        self.target = ref_cv.to(device=out_dev, dtype=f32)
        self.q = q_norm.to(device=out_dev, dtype=f32)
        self.a = ach_norm.to(device=out_dev, dtype=f32)
        self.mob = write_auth.to(device=out_dev, dtype=f32)
        self.zmask = zmask_cv.to(device=out_dev, dtype=f32)
        self.rate = rate_norm.to(device=out_dev, dtype=f32)
        self.dead = dead_next.to(device=out_dev, dtype=torch.bool)
        self.last_max_viol = max_viol.to(device=out_dev, dtype=f32)
        self.last_any_viol = any_viol.to(device=out_dev, dtype=torch.bool)
        self.last_econ_cost = econ_cost.to(device=out_dev, dtype=f32)

        return cost.to(device=out_dev, dtype=f32), metrics.to(device=out_dev, dtype=f32)


__all__ = [
    "FROZEN_EVAL_PLANTS",
    "HFLASH_PRETRAIN_PLANTS",
    "HFLASH_PRETRAIN_DIMS",
    "HflashPretrainArena",
]
