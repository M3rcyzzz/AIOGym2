"""Shared external-simulator benchmark harness for AIO1 and hflash reference controllers.

Strictly zero-leakage paired evaluation on any external black-box dynamic plant:
  - Hold       : zero MV move (0-point anchor)
  - SIMCPI     : hflash official Skogestad SIMC-PI tuned once from t=0 black-box step tests
  - StaticMPC  : hflash official DMC (frozen t=0 step-response model + offset-free observer + QP)
  - AIO1       : latest Stage 10 round-510 pretrained network (`aio.interface.encode` + `aio.net`)
  - AIO1-blind : same AIO1 weights with pairing and gain sign masked out

Scoring matches AIOGym-Bench H5 (`hflash.bench.loss.step_huber_loss`, delta=3 bands, 10x zone,
1e-3 move, L_FAIL=500 latched on trip/crash) plus H4 out-of-band / in-spec metrics and true
physical engineering-unit errors.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

from aio import interface as IF
from aio import net as N
from aio.frame import canonical
from hflash.bench.loss import HUBER_DELTA, MOVE_WEIGHT, ZONE_WEIGHT, step_huber_loss
from hflash.control.baselines import Hold, SIMCPI, StaticMPC
from hflash.control.dmc import NominalModel
from hflash.core.types import L_FAIL
from hflash.protocol.obs import PublicSpec, make_spec


@dataclass
class PlantConfig:
    """Public commissioning specification of an external dynamic plant."""

    name: str
    simulator: str
    dt: float
    cv_names: tuple[str, ...]
    cv_units: tuple[str, ...]
    mv_names: tuple[str, ...]
    mv_units: tuple[str, ...]
    y0: np.ndarray            # (ncv,) nominal steady-state values
    u0: np.ndarray            # (nmv,) nominal steady-state MV values
    cv_band: np.ndarray       # (ncv,) tracking tolerance band / scale (physical units)
    cv_lo: np.ndarray         # (ncv,) lower safety/zone limit
    cv_hi: np.ndarray         # (ncv,) upper safety/zone limit
    cv_tracked: np.ndarray    # (ncv,) 1.0 if tracked, 0.0 if zone-only
    cv_zone: np.ndarray       # (ncv,) 1.0 if zone-constrained (can also be tracked with safety limits)
    cv_integ: np.ndarray      # (ncv,) bool: integrating CV (e.g. vessel level)
    cv_priority: np.ndarray   # (ncv,) priority weights (mean ~ 1)
    cv_noise_std: np.ndarray  # (ncv,) measurement noise std (physical units)
    cv_trip_lo: np.ndarray    # (ncv,) hard trip lower limit (interlock)
    cv_trip_hi: np.ndarray    # (ncv,) hard trip upper limit (interlock)
    mv_lo: np.ndarray         # (nmv,) lower MV limit
    mv_hi: np.ndarray         # (nmv,) upper MV limit
    mv_slew: np.ndarray       # (nmv,) max MV change per decision step
    pairing: tuple[int, ...]  # length nmv: paired CV index for each MV
    gain_sign: np.ndarray     # (nmv,) +1 or -1 commissioning steady gain sign


@dataclass
class EpisodeSpec:
    """Deterministic paired scenario (events + noise seed) shared across all controllers."""

    name: str
    steps: int
    k_first: int
    seed: int
    target_fn: Callable[[int, np.ndarray], np.ndarray]        # (k, y0) -> (ncv,) setpoint
    disturbance_fn: Callable[[int, Any], None]                # (k, env) -> mutate external disturbance
    description: str = ""


class ExternalEnv:
    """Minimal interface an external simulator plant must implement."""

    config: PlantConfig

    def reset(self) -> np.ndarray:
        """Reset plant cleanly to nominal steady state and return true y0 (ncv,)."""
        raise NotImplementedError

    def step(self, u: np.ndarray) -> tuple[np.ndarray, bool, str]:
        """Apply MV vector u (nmv,), advance by dt, return (y_true, failed, err_msg)."""
        raise NotImplementedError

    def apply_disturbance(self, k: int, ep: EpisodeSpec) -> None:
        ep.disturbance_fn(k, self)


def build_hflash_obs(
    cfg: PlantConfig,
    y_meas: np.ndarray,
    y_prev: np.ndarray,
    sp: np.ndarray,
    sp_prev: np.ndarray,
    u: np.ndarray,
    u_prev: np.ndarray,
    *,
    paired: bool = True,
) -> dict[str, torch.Tensor]:
    """Construct an exact `hflash` public `Obs` dict in normalized coordinates."""
    ncv, nmv = len(cfg.cv_names), len(cfg.mv_names)
    scale = cfg.cv_band
    span = cfg.mv_hi - cfg.mv_lo
    pair = np.zeros((ncv, nmv), dtype=np.float32)
    sign = np.zeros(nmv, dtype=np.float32)
    if paired:
        for j, i in enumerate(cfg.pairing):
            pair[i, j] = 1.0
        sign = np.sign(cfg.gain_sign).astype(np.float32)

    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32))
    return {
        "cv_value": t((y_meas - sp) / scale),
        "cv_prev": t((y_prev - sp) / scale),
        "cv_target": t(np.zeros(ncv)),
        "cv_prev_target": t((sp_prev - sp) / scale),
        "cv_lo": t((cfg.cv_lo - sp) / scale),
        "cv_hi": t((cfg.cv_hi - sp) / scale),
        "cv_band": t(np.ones(ncv)),
        "cv_mask": t(np.ones(ncv)),
        "cv_is_tracked": t(cfg.cv_tracked),
        "cv_is_zone": t(cfg.cv_zone),
        "cv_is_dv": t(np.zeros(ncv)),
        "cv_known": t(np.ones(ncv)),
        "cv_age": t(np.zeros(ncv)),
        "cv_priority": t(cfg.cv_priority),
        "mv_pos": t(2.0 * (u - cfg.mv_lo) / span - 1.0),
        "mv_prev_pos": t(2.0 * (u_prev - cfg.mv_lo) / span - 1.0),
        "mv_lo": t(-np.ones(nmv)),
        "mv_hi": t(np.ones(nmv)),
        "mv_slew": t(2.0 * np.minimum(cfg.mv_slew, span) / span),
        "mv_mask": t(np.ones(nmv)),
        "pairing": t(pair),
        "gain_sign": t(sign),
        "dt": torch.tensor(float(cfg.dt), dtype=torch.float32),
    }


def make_public_spec(cfg: PlantConfig, *, paired: bool = True) -> PublicSpec:
    return make_spec(
        len(cfg.cv_names),
        len(cfg.mv_names),
        dt=cfg.dt,
        row_names=cfg.cv_names,
        mv_names=cfg.mv_names,
        units="normalized",
        paired=paired,
        cv_units=cfg.cv_units,
        mv_units=cfg.mv_units,
    )


def identify_nominal_model_from_step_tests(
    make_env: Callable[[], ExternalEnv],
    horizon: int = 60,
    step_slew_mult: float = 1.0,
) -> tuple[NominalModel, dict[str, Any]]:
    """Run black-box commissioning step tests on the external simulator to build `NominalModel`.

    Runs:
      1) Baseline zero-move rollout for `horizon` steps (verifies steady-state hold drift too)
      2) For each MV j, steps MV j by `step_slew_mult * mv_slew[j]` at k=0 and holds for `horizon` steps.
    Returns `(NominalModel, diagnostics)`.
    """
    env0 = make_env()
    cfg = env0.config
    ncv, nmv = len(cfg.cv_names), len(cfg.mv_names)

    # 1. Zero-move baseline
    y_base = np.zeros((horizon + 1, ncv), dtype=np.float64)
    y_base[0] = env0.reset()
    for k in range(horizon):
        yk, failed, msg = env0.step(cfg.u0.copy())
        if failed:
            raise RuntimeError(f"Hold step test failed at k={k}: {msg}")
        y_base[k + 1] = yk

    hold_drift_bands = np.max(np.abs(y_base - y_base[0:1]) / cfg.cv_band[None, :], axis=0)

    # 2. Per-MV step responses
    S_pub = np.zeros((1, horizon + 1, ncv, nmv), dtype=np.float64)
    for j in range(nmv):
        env_j = make_env()
        y_init = env_j.reset()
        du_phys = float(step_slew_mult * cfg.mv_slew[j])
        if cfg.u0[j] + du_phys > cfg.mv_hi[j]:
            du_phys = -du_phys
        u_step = cfg.u0.copy()
        u_step[j] = cfg.u0[j] + du_phys
        du_slew = du_phys / float(cfg.mv_slew[j])

        y_traj = np.zeros((horizon + 1, ncv), dtype=np.float64)
        y_traj[0] = y_init
        for k in range(horizon):
            yk, failed, msg = env_j.step(u_step)
            if failed:
                raise RuntimeError(f"MV {cfg.mv_names[j]} step test failed at k={k}: {msg}")
            y_traj[k + 1] = yk

        # Public normalized step response: (y_step - y_base) / cv_band per 1 slew unit
        S_pub[0, :, :, j] = ((y_traj - y_base) / cfg.cv_band[None, :]) / du_slew

    pair = np.zeros((1, ncv, nmv), dtype=np.float32)
    for j, i in enumerate(cfg.pairing):
        pair[0, i, j] = 1.0

    # Check empirical signs vs configured signs
    emp_signs = [float(np.sign(S_pub[0, -1, cfg.pairing[j], j])) for j in range(nmv)]
    diag = dict(
        horizon=horizon,
        hold_max_drift_bands={cfg.cv_names[i]: round(float(hold_drift_bands[i]), 4) for i in range(ncv)},
        terminal_gain_pub=np.round(S_pub[0, -1], 4).tolist(),
        paired_empirical_signs=emp_signs,
        paired_configured_signs=[float(x) for x in np.sign(cfg.gain_sign)],
    )

    nom = NominalModel(
        S_pub=torch.tensor(S_pub, dtype=torch.float32),
        Sd_pub=torch.zeros(1, horizon + 1, ncv, ncv, dtype=torch.float32),
        gain_pub=torch.tensor(S_pub[:, -1], dtype=torch.float32),
        integ=torch.tensor(cfg.cv_integ[None, :], dtype=torch.bool),
        zone_weight_ratio=torch.ones(1, ncv, dtype=torch.float32),
        pairing=torch.tensor(pair, dtype=torch.float32),
        mv_mask=torch.ones(1, nmv, dtype=torch.float32),
        cv_mask=torch.ones(1, ncv, dtype=torch.float32),
    )
    return nom, diag


class AIO1Wrapper:
    """Zero-shot AIO1 Stage 10 pretrained neural controller (matches `aio.net.Controller` exactly)."""

    def __init__(self, ckpt_path: str | Path, *, device: str = "mps", blind: bool = False):
        self.device = torch.device(device if (device != "mps" or torch.backends.mps.is_available()) else "cpu")
        self.net, self.ck = N.load(str(ckpt_path), device=str(self.device))
        self.blind = bool(blind)
        self.h = None
        self.prev = None
        self.last_obs = None
        self.cfg: Optional[PlantConfig] = None

    def reset(self, cfg: PlantConfig) -> None:
        self.cfg = cfg
        self.h = None
        self.prev = None
        self.last_obs = None
        if hasattr(self.net, "forget"):
            self.net.forget()

    @torch.no_grad()
    def act(
        self,
        y_meas: np.ndarray,
        y_prev: np.ndarray,
        sp: np.ndarray,
        sp_prev: np.ndarray,
        u: np.ndarray,
        u_prev: np.ndarray,
    ) -> np.ndarray:
        cfg = self.cfg
        assert cfg is not None
        nmv = len(cfg.mv_names)
        pkt = IF.encode(
            values=y_meas,
            previous=y_prev,
            target=sp,
            last_target=sp_prev,
            scale=cfg.cv_band,
            lower=cfg.cv_lo,
            upper=cfg.cv_hi,
            tracking=cfg.cv_tracked,
            command=u,
            last_command=u_prev,
            u_low=cfg.mv_lo,
            u_high=cfg.mv_hi,
            slew=cfg.mv_slew,
            pairing=cfg.pairing,
            dt=cfg.dt,
            sign=cfg.gain_sign,
            weight=cfg.cv_priority,
        )
        o_t = torch.as_tensor(pkt, dtype=torch.float32, device=self.device)[None]
        unp = torch.ones(1, dtype=torch.bool, device=self.device) if self.blind else None
        o, s = canonical(o_t, unp)
        if self.prev is None:
            self.prev = torch.zeros(1, IF.shape(o.shape[-1])[1], dtype=torch.float32, device=self.device)
        mean, _second, mask, _, self.h = self.net.steps(o[:, None], self.prev[:, None], self.h, need_read=False)
        self.prev = torch.tanh(mean[:, 0]) * mask[:, 0]
        moves = (self.prev * s)[0, :nmv].detach().cpu().numpy().astype(np.float64)
        return np.clip(moves, -1.0, 1.0)


class HflashBaselineWrapper:
    """Adapter running official `hflash.control.baselines` (`Hold`, `SIMCPI`, `StaticMPC`)."""

    def __init__(self, ctl: Any, *, paired: bool = True):
        self.ctl = ctl
        self.paired = paired
        self.cfg: Optional[PlantConfig] = None

    def reset(self, cfg: PlantConfig) -> None:
        self.cfg = cfg
        self.ctl.reset(make_public_spec(cfg, paired=self.paired))

    @torch.no_grad()
    def act(
        self,
        y_meas: np.ndarray,
        y_prev: np.ndarray,
        sp: np.ndarray,
        sp_prev: np.ndarray,
        u: np.ndarray,
        u_prev: np.ndarray,
    ) -> np.ndarray:
        assert self.cfg is not None
        obs = build_hflash_obs(self.cfg, y_meas, y_prev, sp, sp_prev, u, u_prev, paired=self.paired)
        mv = self.ctl.act(obs)
        return np.clip(mv.detach().cpu().numpy().astype(np.float64), -1.0, 1.0)


def run_episode(
    make_env: Callable[[], ExternalEnv],
    controller: Any,
    ep: EpisodeSpec,
) -> dict[str, Any]:
    """Run one paired closed-loop episode and return H5/H4/physical metrics + trace."""
    env = make_env()
    cfg = env.config
    ncv, nmv = len(cfg.cv_names), len(cfg.mv_names)
    rng = np.random.default_rng(ep.seed)
    noise = rng.normal(0.0, 1.0, size=(ep.steps + 1, ncv)) * cfg.cv_noise_std[None, :]

    y_true = env.reset().astype(np.float64)
    u = cfg.u0.copy().astype(np.float64)
    u_prev = u.copy()
    sp = ep.target_fn(0, cfg.y0).astype(np.float64)
    sp_prev = sp.copy()

    y_meas = y_true + noise[0]
    y_prev = y_meas.copy()
    controller.reset(cfg)

    T = ep.steps
    Y_true = np.zeros((T + 1, ncv), dtype=np.float64)
    SP = np.zeros((T + 1, ncv), dtype=np.float64)
    U = np.zeros((T + 1, nmv), dtype=np.float64)
    MOVES = np.zeros((T, nmv), dtype=np.float64)
    Y_true[0] = y_true
    SP[0] = sp
    U[0] = u

    step_losses = np.zeros(T, dtype=np.float64)
    in_spec_arr = np.zeros((T, ncv), dtype=np.float64)
    viol_arr = np.zeros((T, ncv), dtype=np.float64)
    failed = False
    tripped = False
    trip_k = None
    fail_msg = ""

    trk_t = torch.tensor(cfg.cv_tracked, dtype=torch.float64)
    zon_t = torch.tensor(cfg.cv_zone, dtype=torch.float64)
    pri_t = torch.tensor(cfg.cv_priority, dtype=torch.float64)
    zeros_t = torch.zeros(ncv, dtype=torch.float64)
    n_row = float(np.maximum(1.0, np.sum(np.maximum(cfg.cv_tracked, cfg.cv_zone))))

    t0 = time.time()
    for k in range(T):
        sp = ep.target_fn(k, cfg.y0).astype(np.float64)
        SP[k] = sp
        env.apply_disturbance(k, ep)

        if failed or tripped:
            step_losses[k] = L_FAIL
            Y_true[k + 1] = y_true
            U[k + 1] = u
            SP[k + 1] = ep.target_fn(k + 1, cfg.y0).astype(np.float64)
            continue

        move = controller.act(y_meas, y_prev, sp, sp_prev, u, u_prev)
        if not np.all(np.isfinite(move)):
            failed = True
            fail_msg = f"non-finite action at k={k}"
            step_losses[k] = L_FAIL
            trip_k = k
            continue

        move = np.clip(move, -1.0, 1.0)
        u_next = np.clip(u + move * cfg.mv_slew, cfg.mv_lo, cfg.mv_hi)
        realized_move = (u_next - u) / np.maximum(cfg.mv_slew, 1e-12)
        MOVES[k] = realized_move

        y_next, sim_fail, err_msg = env.step(u_next)
        if sim_fail or not np.all(np.isfinite(y_next)):
            failed = True
            fail_msg = f"simulator failure at k={k}: {err_msg}"
            step_losses[k] = L_FAIL
            trip_k = k
            Y_true[k + 1] = y_true
            U[k + 1] = u_next
            continue

        # Check hard safety interlocks
        if np.any(y_next < cfg.cv_trip_lo) or np.any(y_next > cfg.cv_trip_hi):
            tripped = True
            bad_idx = np.where((y_next < cfg.cv_trip_lo) | (y_next > cfg.cv_trip_hi))[0]
            fail_msg = "trip " + ", ".join(
                f"{cfg.cv_names[i]}={y_next[i]:.3f} outside [{cfg.cv_trip_lo[i]:.3f},{cfg.cv_trip_hi[i]:.3f}]"
                for i in bad_idx
            )
            trip_k = k + 1

        # Compute exact H5 step Huber loss on TRUE values
        sp_eval = ep.target_fn(k + 1, cfg.y0).astype(np.float64)
        err_bands = np.abs(y_next - sp_eval) / cfg.cv_band
        erc = np.where(cfg.cv_tracked > 0.5, err_bands, 0.0)
        v_lo = np.maximum(0.0, (cfg.cv_lo - y_next) / cfg.cv_band)
        v_hi = np.maximum(0.0, (y_next - cfg.cv_hi) / cfg.cv_band)
        viol = np.where(cfg.cv_zone > 0.5, v_lo + v_hi, 0.0)

        if tripped:
            step_losses[k] = L_FAIL
        else:
            sl = step_huber_loss(
                torch.tensor(erc, dtype=torch.float64),
                torch.tensor(viol, dtype=torch.float64),
                torch.tensor(realized_move, dtype=torch.float64),
                pri_t * trk_t,
                zeros_t,
                zeros_t,
                zeros_t,
                n_row=n_row,
            )
            step_losses[k] = float(sl.item())

        # In-spec and violation masks
        trk_ok = (err_bands <= 1.0) | (cfg.cv_tracked < 0.5)
        zon_ok = (viol <= 0.0) | (cfg.cv_zone < 0.5)
        in_spec_arr[k] = (trk_ok & zon_ok).astype(np.float64)
        viol_arr[k] = (viol > 0.0).astype(np.float64)

        y_prev = y_meas
        y_true = y_next.astype(np.float64)
        y_meas = y_true + noise[k + 1]
        sp_prev = sp
        u_prev = u
        u = u_next
        Y_true[k + 1] = y_true
        U[k + 1] = u
        SP[k + 1] = sp_eval

    wall_s = time.time() - t0
    sl_scored = step_losses[ep.k_first :]
    in_spec_scored = in_spec_arr[ep.k_first :]
    viol_scored = viol_arr[ep.k_first :]
    moves_scored = MOVES[ep.k_first :]

    # Valve reversal fraction
    if len(moves_scored) > 1:
        prod = moves_scored[1:] * moves_scored[:-1]
        reversals = float(np.mean(prod < -1e-4))
    else:
        reversals = 0.0

    # Per-CV physical MAE / RMSE over scored steps (if safe)
    err_phys = np.abs(Y_true[ep.k_first + 1 :] - SP[ep.k_first + 1 :])
    per_cv_mae = {cfg.cv_names[i]: round(float(np.mean(err_phys[:, i])), 4) for i in range(ncv)}
    per_cv_rmse = {cfg.cv_names[i]: round(float(np.sqrt(np.mean(err_phys[:, i] ** 2))), 4) for i in range(ncv)}
    per_cv_in_spec = {cfg.cv_names[i]: round(100.0 * float(np.mean(in_spec_scored[:, i])), 1) for i in range(ncv)}

    return dict(
        episode=ep.name,
        mean_loss=float(np.mean(sl_scored)),
        in_spec_pct=100.0 * float(np.mean(in_spec_scored)),
        zone_viol_pct=100.0 * float(np.mean(viol_scored)),
        safe=not (failed or tripped),
        failed=failed,
        tripped=tripped,
        trip_k=trip_k,
        fail_msg=fail_msg,
        mean_move=float(np.mean(np.abs(moves_scored))),
        reversal_pct=100.0 * reversals,
        wall_s=round(wall_s, 2),
        per_cv_mae=per_cv_mae,
        per_cv_rmse=per_cv_rmse,
        per_cv_in_spec=per_cv_in_spec,
        trace=dict(
            y=np.round(Y_true, 5).tolist(),
            sp=np.round(SP, 5).tolist(),
            u=np.round(U, 5).tolist(),
        ),
    )


def summarize_benchmark(results_by_ctl: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Aggregate paired multi-episode results across controllers."""
    summary = {}
    hold_loss = float(np.mean([r["mean_loss"] for r in results_by_ctl["hold"]]))
    mpc_loss = float(np.mean([r["mean_loss"] for r in results_by_ctl["static_mpc"]])) if "static_mpc" in results_by_ctl else None

    for name, eps in results_by_ctl.items():
        mean_loss = float(np.mean([r["mean_loss"] for r in eps]))
        loss_red = 100.0 * (hold_loss - mean_loss) / max(hold_loss, 1e-9)
        vs_mpc = (
            100.0 * (hold_loss - mean_loss) / max(hold_loss - mpc_loss, 1e-9)
            if (mpc_loss is not None and hold_loss > mpc_loss + 1e-9)
            else None
        )
        summary[name] = dict(
            mean_loss=round(mean_loss, 3),
            loss_reduction_vs_hold_pct=round(loss_red, 1),
            recovery_vs_static_mpc_pct=round(vs_mpc, 1) if vs_mpc is not None else None,
            in_spec_pct=round(float(np.mean([r["in_spec_pct"] for r in eps])), 1),
            zone_viol_pct=round(float(np.mean([r["zone_viol_pct"] for r in eps])), 1),
            safe_pct=round(100.0 * float(np.mean([1.0 if r["safe"] else 0.0 for r in eps])), 1),
            mean_move=round(float(np.mean([r["mean_move"] for r in eps])), 4),
            reversal_pct=round(float(np.mean([r["reversal_pct"] for r in eps])), 1),
            total_wall_s=round(float(np.sum([r["wall_s"] for r in eps])), 1),
            per_episode=[
                dict(
                    episode=r["episode"],
                    mean_loss=round(r["mean_loss"], 3),
                    in_spec_pct=round(r["in_spec_pct"], 1),
                    zone_viol_pct=round(r["zone_viol_pct"], 1),
                    safe=r["safe"],
                    fail_msg=r["fail_msg"],
                    per_cv_mae=r["per_cv_mae"],
                )
                for r in eps
            ],
        )
    return summary


# ---------------------------------------------------------------------------
# Authoritative provenance, tamper-evident manifests & referee physics audit
# ---------------------------------------------------------------------------

def strict_json_dumps(obj: Any, *, indent: int = 2) -> str:
    """Serialize JSON rejecting NaN / Infinity (AGENTS.md rule 12)."""
    return json.dumps(obj, indent=indent, allow_nan=False, sort_keys=False)


def sha256_file(path: str | Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def checkpoint_provenance(ckpt_path: str | Path, ck: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    p = Path(ckpt_path).expanduser().resolve()
    cfg = (ck or {}).get("config") or {}
    return {
        "filename": p.name,
        "sha256": sha256_file(p),
        "size_bytes": int(p.stat().st_size),
        "iter": int((ck or {}).get("iter", -1)) if (ck or {}).get("iter") is not None else -1,
        "samples": int((ck or {}).get("samples", -1)) if (ck or {}).get("samples") is not None else -1,
        "sim": str(cfg.get("sim", "aio.sim")),
        "seq": str(cfg.get("seq", "")),
        "unpaired": float(cfg.get("unpaired", 0.0) or 0.0),
    }


def plant_manifest(cfg: PlantConfig, episodes: Sequence[EpisodeSpec]) -> dict[str, Any]:
    """Canonical JSON-serializable benchmark manifest (hashes config + every episode schedule)."""
    ep_entries = []
    for ep in episodes:
        # Hash the exact setpoint trajectory SP[0..T] so any schedule tweak invalidates anchors
        sp_mat = np.stack([ep.target_fn(k, cfg.y0).astype(np.float64) for k in range(ep.steps + 1)], axis=0)
        sp_sha = hashlib.sha256(np.round(sp_mat, 8).tobytes()).hexdigest()
        ep_entries.append(
            {
                "name": ep.name,
                "steps": int(ep.steps),
                "k_first": int(ep.k_first),
                "seed": int(ep.seed),
                "description": ep.description,
                "sp_trajectory_sha256": sp_sha,
            }
        )
    return {
        "schema_version": 1,
        "name": cfg.name,
        "simulator": cfg.simulator,
        "dt": float(cfg.dt),
        "cv_names": list(cfg.cv_names),
        "cv_units": list(cfg.cv_units),
        "mv_names": list(cfg.mv_names),
        "mv_units": list(cfg.mv_units),
        "y0": [round(float(x), 8) for x in cfg.y0],
        "u0": [round(float(x), 8) for x in cfg.u0],
        "cv_band": [round(float(x), 8) for x in cfg.cv_band],
        "cv_lo": [round(float(x), 8) for x in cfg.cv_lo],
        "cv_hi": [round(float(x), 8) for x in cfg.cv_hi],
        "cv_tracked": [float(x) for x in cfg.cv_tracked],
        "cv_zone": [float(x) for x in cfg.cv_zone],
        "cv_integ": [bool(x) for x in cfg.cv_integ],
        "cv_priority": [round(float(x), 8) for x in cfg.cv_priority],
        "cv_noise_std": [round(float(x), 8) for x in cfg.cv_noise_std],
        "cv_trip_lo": [round(float(x), 8) for x in cfg.cv_trip_lo],
        "cv_trip_hi": [round(float(x), 8) for x in cfg.cv_trip_hi],
        "mv_lo": [round(float(x), 8) for x in cfg.mv_lo],
        "mv_hi": [round(float(x), 8) for x in cfg.mv_hi],
        "mv_slew": [round(float(x), 8) for x in cfg.mv_slew],
        "pairing": [int(i) for i in cfg.pairing],
        "gain_sign": [float(np.sign(x)) for x in cfg.gain_sign],
        "loss_spec": {
            "huber_delta": float(HUBER_DELTA),
            "zone_weight": float(ZONE_WEIGHT),
            "move_weight": float(MOVE_WEIGHT),
            "l_fail": float(L_FAIL),
        },
        "episodes": ep_entries,
    }


def manifest_sha256(manifest: dict[str, Any]) -> str:
    canonical_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical_bytes).hexdigest()


def audit_external_env(
    make_env: Callable[[], ExternalEnv],
    diag: dict[str, Any],
    *,
    max_hold_drift_bands: float = 0.05,
    min_paired_gain: float = 0.05,
    determinism_steps: int = 5,
) -> dict[str, Any]:
    """Run hard referee physics & determinism integrity gates on an external simulator plant."""
    env = make_env()
    cfg = env.config
    checks: list[dict[str, Any]] = []

    # 1. Steady-state hold drift gate
    drifts = diag.get("hold_max_drift_bands", {})
    max_drift = max((float(v) for v in drifts.values()), default=float("inf"))
    checks.append(
        {
            "name": "steady_state_hold_drift",
            "passed": bool(math.isfinite(max_drift) and max_drift <= max_hold_drift_bands),
            "detail": f"max_drift={max_drift:.4f} bands (limit <= {max_hold_drift_bands})",
        }
    )

    # 2. Black-box empirical vs configured sign consistency gate
    emp = [float(x) for x in diag.get("paired_empirical_signs", [])]
    conf = [float(x) for x in diag.get("paired_configured_signs", [])]
    signs_ok = len(emp) == len(conf) and len(emp) > 0 and all(e == c and e != 0.0 for e, c in zip(emp, conf))
    checks.append(
        {
            "name": "paired_sign_consistency",
            "passed": bool(signs_ok),
            "detail": f"empirical={emp} vs configured={conf}",
        }
    )

    # 3. Non-zero paired controllability gate
    gains = np.asarray(diag.get("terminal_gain_pub", []), dtype=np.float64)
    paired_gains = [abs(float(gains[cfg.pairing[j], j])) for j in range(len(cfg.pairing))] if gains.ndim == 2 else []
    min_g = min(paired_gains) if paired_gains else 0.0
    checks.append(
        {
            "name": "nonzero_paired_controllability",
            "passed": bool(len(paired_gains) == len(cfg.mv_names) and min_g >= min_paired_gain),
            "detail": f"min_abs_paired_gain={min_g:.4f} (limit >= {min_paired_gain})",
        }
    )

    # 4. Operating-point feasibility & safety margin gate
    y0_in_zone = bool(np.all((cfg.y0 > cfg.cv_lo) & (cfg.y0 < cfg.cv_hi)))
    y0_in_trip = bool(np.all((cfg.y0 > cfg.cv_trip_lo) & (cfg.y0 < cfg.cv_trip_hi)))
    u0_in_mv = bool(np.all((cfg.u0 > cfg.mv_lo) & (cfg.u0 < cfg.mv_hi)))
    checks.append(
        {
            "name": "operating_point_margin",
            "passed": bool(y0_in_zone and y0_in_trip and u0_in_mv),
            "detail": f"y0_in_zone={y0_in_zone}, y0_in_trip={y0_in_trip}, u0_in_mv={u0_in_mv}",
        }
    )

    # 5. Bit-exact reset() determinism gate (zero cross-episode state leakage)
    u_probe = np.clip(cfg.u0 + 0.5 * cfg.mv_slew, cfg.mv_lo, cfg.mv_hi)
    trajs = []
    det_err = ""
    for _ in range(2):
        y_init = env.reset().astype(np.float64)
        rows = [y_init]
        for k in range(determinism_steps):
            yk, failed, msg = env.step(u_probe)
            if failed or not np.all(np.isfinite(yk)):
                det_err = f"probe failed at k={k}: {msg}"
                break
            rows.append(yk.astype(np.float64))
        trajs.append(np.stack(rows, axis=0))
    if det_err or trajs[0].shape != trajs[1].shape:
        det_ok = False
        max_diff = float("inf")
    else:
        max_diff = float(np.max(np.abs(trajs[0] - trajs[1])))
        det_ok = bool(math.isfinite(max_diff) and max_diff <= 1e-9)
    checks.append(
        {
            "name": "reset_determinism",
            "passed": det_ok,
            "detail": det_err or f"max_abs_diff={max_diff:.3e} over {determinism_steps} probe steps",
        }
    )

    all_passed = all(c["passed"] for c in checks)
    return {
        "passed": bool(all_passed),
        "checks": checks,
    }
