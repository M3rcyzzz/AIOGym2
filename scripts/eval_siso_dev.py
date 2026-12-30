#!/usr/bin/env python3
"""Standalone Pure-DEV SISO (1x1) Unified 0-100 Diagnostic Evaluator (`dev-siso-1x1`).

Evaluates any pure-public deployable controller (`AIO M.6` `actor.pt` / `best_full720.pt`,
`AIO M.2` `OmniPlan`, or `Hold`) on a deterministic 16-unit pure 1x1 SISO battery across
8 representative single-loop categories (disjoint seed range `991000..991015`, ZERO overlap
with frozen 8-track AIOGym-Bench suites or `DEV_DIAG_SUITE_ORDER`).

Scores every unit on the unified `0-100` benchmark ruler (`0=Hold`, `100=Causal Oracle`
via `AdaptiveCausalOracleM2`, per-unit `per_unit_recovery` bounded `[-100, +120]`) paired
with Safety %.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m2_env import AdaptiveCausalOracleM2
from aio.m2_net import AIOM2Controller, _clean_state_dict_m2, load_aio_m2_policy
from aio.m4.dev_diag_720 import DEV_BENCH_SCORE_MAX, DEV_BENCH_SCORE_MIN
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m6.controller import AIOM6PublicController
from aio.m6.model import M6Policy, m6_model_name
from hflash.bench.runner import _normalize_action
from hflash.bench.scale import compute_tau_floor, per_unit_recovery
from hflash.control.baselines import Hold
from hflash.core.step import observe, reset, step
from hflash.core.types import L_FAIL, ProcessBatch, SimState
from hflash.plants import prior as PR
from hflash.work_order import WorkOrderRecipe, compile_work_order

SISO_DEV_SCHEMA: str = "aio-dev-siso-1x1/1.0"
SISO_DEV_SEED_BASE: int = 991000


@dataclass(frozen=True)
class SisoCategorySpec:
    name: str
    family: str
    dims: tuple[int, int, int, int]
    wired: bool = False
    unpaired: bool = False


SISO_DEV_CATEGORIES: tuple[SisoCategorySpec, ...] = (
    SisoCategorySpec("standard_v2", "standard_v2", (1, 1, 1, 0)),
    SisoCategorySpec("long_delay_rhp", "long_delay_rhp", (1, 1, 0, 0)),
    SisoCategorySpec("boundary_park", "boundary_park", (1, 1, 1, 0)),
    SisoCategorySpec("grade_transition", "grade_transition", (1, 1, 0, 0)),
    SisoCategorySpec("periodic_disturbance", "periodic_disturbance", (1, 1, 1, 0)),
    SisoCategorySpec("strong_nonlinear", "strong_nonlinear", (1, 1, 1, 0)),
    SisoCategorySpec("multi_fault_stress", "multi_fault_stress", (1, 1, 0, 0), wired=True),
    SisoCategorySpec("blind_unknown_sign", "standard_v2", (1, 1, 1, 0), unpaired=True),
)


def _resolve_device(raw: str) -> str:
    d = str(raw).strip().lower()
    if d == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if d not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Unsupported --device {raw!r}; expected auto, cpu, cuda, or mps")
    return d


def load_eval_controller(
    ckpt: Optional[Union[str, Path]],
    *,
    hold: bool = False,
    controller_type: Literal["auto", "m6", "m2"] = "auto",
    device: str = "cpu",
    units: Literal["physical", "normalized"] = "physical",
) -> tuple[Any, dict[str, Any]]:
    """Load a pure-public deployable controller (`AIO M.6`, `AIO M.2` OmniPlan, or `Hold`)."""
    if hold:
        return Hold(), {"name": "Hold", "class": "Hold", "type": "hold", "privileged": False}
    if ckpt is None:
        raise ValueError("Specify either --ckpt <path> or --hold")
    p = Path(ckpt).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {p}")

    if controller_type in ("auto", "m6"):
        try:
            ctl = AIOM6PublicController.from_checkpoint(p, device=device, units=units)
            return ctl, {"name": m6_model_name(ctl.cfg), "class": type(ctl).__name__, "type": "m6", "source": str(p), "privileged": False}
        except Exception as exc_m6:
            if controller_type == "m6":
                raise
            # Reject privileged/training-only checkpoints explicitly instead of falling back.
            if "privileged" in str(exc_m6).lower():
                raise

    net, ck = load_aio_m2_policy(str(p), device=device)
    if isinstance(ck, Mapping) and ck.get("policy_ema") is not None:
        net.load_state_dict(_clean_state_dict_m2(ck["policy_ema"]), strict=True)
    ctl_m2 = AIOM2Controller(net.eval(), device=torch.device(device), amp=(device == "cuda"))
    ctl_m2._units = units
    return ctl_m2, {"name": f"AIO M.2 ({p.stem})", "class": type(ctl_m2).__name__, "type": "m2", "source": str(p), "privileged": False}


def build_siso_unit(
    cat: SisoCategorySpec,
    unit_idx: int,
    seed: int,
    *,
    steps: int,
    device: str = "cpu",
) -> tuple[ProcessBatch, SimState]:
    """Build one deterministic 1x1 SISO Pure-DEV plant."""
    batch = PR.build(1, seed=int(seed), dims=cat.dims, family=cat.family, device=device, permute_slots=True)
    if cat.wired:
        is_sp = (int(unit_idx) % 2) == 1
        recipe = WorkOrderRecipe(
            wiring_modes=("native_only",) if is_sp else ("all_direct",),
            period_ticks_choices=(1,),
            delay_ticks_choices=(0,),
            auth_event_prob=0.0,
            plan_steps=max(int(steps), 720),
        )
        wo = compile_work_order(
            batch,
            recipe,
            seed=int(seed) + 10_000,
            builtin_regulators=({(0, 0): "explicit_inner_pi"} if is_sp else None),
            calm_reset=False,
        )
        return wo.batch, wo.initial_state
    return batch, reset(batch, calm=False)


@torch.no_grad()
def _rollout_unit(
    batch: ProcessBatch,
    st0: SimState,
    ctl: Any,
    *,
    steps: int,
    units: Literal["physical", "normalized"],
    unpaired: bool,
    mode: Literal["public", "hold", "oracle"],
) -> tuple[float, bool]:
    st = st0.clone()
    dev = batch.device
    eff_loss = torch.zeros(int(steps), dtype=torch.float64, device=dev)
    stopped = bool((st.fail | st.tripped).any().item())
    za = torch.zeros((1, 1), dtype=batch.dtype, device=dev)
    oracle: Optional[AdaptiveCausalOracleM2] = None
    if mode == "oracle":
        oracle = AdaptiveCausalOracleM2(horizon=80, replan_every=2, fast_linear_kernels=True)
        oracle.reset(batch)
    elif mode == "public":
        if getattr(ctl, "PRIVILEGED", False):
            raise PermissionError(f"PRIVILEGED controller {type(ctl).__name__} is forbidden in dev-siso-1x1")
        ctl.reset(batch.public_spec(units=units, unpaired=unpaired))

    for k in range(int(steps)):
        bad_action = False
        if mode == "hold" or stopped:
            act = za
        elif mode == "oracle":
            assert oracle is not None
            obs_o = observe(batch, st, k, units=units, unpaired=False)
            gs, mm = obs_o["gain_sign"], obs_o["mv_mask"]
            s_sign = torch.where(gs.abs() > 0.5, torch.sign(gs), torch.ones_like(gs)) * mm
            a_oc, _ = oracle.query(batch, st, k, s_sign, mm)
            a_pub = (a_oc * s_sign).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
            _, act = compute_public_write_auth_and_clip(obs_o, a_pub, device=dev, unbatched=False, use_fp64=(dev.type == "cpu"))
            act = act.to(device=dev, dtype=batch.dtype)
        else:
            obs_p = observe(batch, st, k, units=units, unpaired=unpaired)
            raw_a = ctl.act(obs_p)
            a_raw = _normalize_action(raw_a, 1, 1, dev, batch.dtype)
            bad_action = bool((~torch.isfinite(a_raw)).any().item())
            act = za if bad_action else a_raw.clamp(-1.0, 1.0)

        st, out = step(batch, st, act, k, guard_mode="adaptive", calm=False, unpermute=True)
        bad = bad_action or bool((out.fail | out.trip | (~torch.isfinite(out.loss))).any().item())
        stopped = stopped or bad
        eff_loss[k] = float(L_FAIL) if stopped else float(out.loss.clamp(0.0, float(L_FAIL)).item())

    kf = max(0, min(int(batch.k_first[0].item()), int(steps) - 1))
    return float(eff_loss[kf:].mean().item()), (not stopped)


def evaluate_siso_dev(
    ctl: Any,
    *,
    controller_meta: Optional[Mapping[str, Any]] = None,
    steps: int = 720,
    n_per_cat: int = 2,
    device: str = "cpu",
    units: Literal["physical", "normalized"] = "physical",
) -> dict[str, Any]:
    """Run the standalone Pure-DEV 1x1 SISO battery and score on unified 0-100 + Safety %."""
    if isinstance(ctl, M6Policy):
        ctl = AIOM6PublicController(ctl.eval(), device=device, units=units)
    if getattr(ctl, "PRIVILEGED", False):
        raise PermissionError(f"PRIVILEGED controller {type(ctl).__name__} is forbidden in dev-siso-1x1")
    n_pc = max(1, int(n_per_cat))
    stride = max(2, n_pc)
    unit_rows: list[dict[str, Any]] = []
    seeds_used: list[int] = []

    sim_dev = "cuda" if device == "cuda" else "cpu"
    for ci, cat in enumerate(SISO_DEV_CATEGORIES):
        for ui in range(n_pc):
            sd = SISO_DEV_SEED_BASE + ci * stride + ui
            seeds_used.append(sd)
            batch, st0 = build_siso_unit(cat, ui, sd, steps=int(steps), device=sim_dev)
            h_loss, h_safe = _rollout_unit(batch, st0, None, steps=int(steps), units=units, unpaired=cat.unpaired, mode="hold")
            o_loss, o_safe = _rollout_unit(batch, st0, None, steps=int(steps), units=units, unpaired=cat.unpaired, mode="oracle")
            c_loss, c_safe = _rollout_unit(batch, st0, ctl, steps=int(steps), units=units, unpaired=cat.unpaired, mode="public")
            unit_rows.append({
                "category": cat.name, "unit_idx": ui, "seed": sd, "dims": list(cat.dims),
                "wired": cat.wired, "unpaired": cat.unpaired,
                "loss": c_loss, "safe": c_safe, "hold_loss": h_loss, "hold_safe": h_safe,
                "oracle_loss": o_loss, "oracle_safe": o_safe,
            })

    c_arr = np.array([r["loss"] for r in unit_rows], dtype=np.float64)
    h_arr = np.array([r["hold_loss"] for r in unit_rows], dtype=np.float64)
    o_arr = np.array([r["oracle_loss"] for r in unit_rows], dtype=np.float64)
    tau_floor = compute_tau_floor(h_arr, o_arr)
    _, shaped_s, _ = per_unit_recovery(c_arr, h_arr, o_arr, tau_floor=tau_floor)
    bounded_s = np.clip(shaped_s, DEV_BENCH_SCORE_MIN, DEV_BENCH_SCORE_MAX)
    for r, sc in zip(unit_rows, bounded_s.tolist()):
        r["score"] = round(float(sc), 4)

    cats_out: dict[str, dict[str, Any]] = {}
    for cat in SISO_DEV_CATEGORIES:
        sub = [r for r in unit_rows if r["category"] == cat.name]
        cats_out[cat.name] = {
            "n_units": len(sub),
            "bench_score": round(float(np.mean([r["score"] for r in sub])), 4),
            "safe_pct": round(100.0 * float(np.mean([1.0 if r["safe"] else 0.0 for r in sub])), 2),
            "mean_loss": round(float(np.mean([r["loss"] for r in sub])), 4),
            "hold_loss": round(float(np.mean([r["hold_loss"] for r in sub])), 4),
            "oracle_loss": round(float(np.mean([r["oracle_loss"] for r in sub])), 4),
        }

    return {
        "schema": SISO_DEV_SCHEMA,
        "suite": "dev-siso-1x1",
        "pure_dev_only": True,
        "frozen_eval_touched": False,
        "controller": dict(controller_meta) if controller_meta is not None else {"name": type(ctl).__name__, "privileged": False},
        "config": {"steps": int(steps), "n_per_cat": n_pc, "n_units": len(unit_rows), "units": units, "seed_range": [min(seeds_used), max(seeds_used)]},
        "bench_score": round(float(np.mean(bounded_s)), 4),
        "safe_pct": round(100.0 * float(np.mean([1.0 if r["safe"] else 0.0 for r in unit_rows])), 2),
        "mean_loss": round(float(np.mean(c_arr)), 4),
        "hold_mean_loss": round(float(np.mean(h_arr)), 4),
        "oracle_mean_loss": round(float(np.mean(o_arr)), 4),
        "tau_floor": round(float(tau_floor), 6),
        "categories": cats_out,
        "units": unit_rows,
    }


def format_siso_summary_table(report: Mapping[str, Any]) -> str:
    cfg = report["config"]
    ctl = report["controller"]
    lines = [
        f"=== Pure-DEV SISO 1x1 Diagnostic ({report['suite']}) | controller={ctl.get('name')} | steps={cfg['steps']} | N={cfg['n_units']} ===",
        f"Unified 0-100 Ruler (0=Hold, 100=Causal Oracle, bounded [-100, +120]): Score={report['bench_score']:.2f}/100 | Safety={report['safe_pct']:.1f}%",
        f"Anti-overfit: pure_dev_only=True | frozen_eval_touched=False | seed_range={cfg['seed_range']}",
        "",
        f"{'Category':<22} {'N':>2}  {'Score':>7}  {'Safe%':>6}  {'Loss':>8}  {'Hold':>8}  {'Oracle':>8}",
        "-" * 72,
    ]
    for cname, cr in report["categories"].items():
        lines.append(
            f"{cname:<22} {cr['n_units']:>2}  {cr['bench_score']:>7.2f}  {cr['safe_pct']:>5.1f}%  "
            f"{cr['mean_loss']:>8.3f}  {cr['hold_loss']:>8.3f}  {cr['oracle_loss']:>8.3f}"
        )
    lines.append("-" * 72)
    lines.append(
        f"{'OVERALL':<22} {cfg['n_units']:>2}  {report['bench_score']:>7.2f}  {report['safe_pct']:>5.1f}%  "
        f"{report['mean_loss']:>8.3f}  {report['hold_mean_loss']:>8.3f}  {report['oracle_mean_loss']:>8.3f}"
    )
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Standalone Pure-DEV 1x1 SISO Unified 0-100 Diagnostic Tool")
    ap.add_argument("--ckpt", "--actor", dest="ckpt", type=str, default=None, help="Deployable AIO M.6 or AIO M.2 OmniPlan checkpoint (.pt)")
    ap.add_argument("--hold", action="store_true", default=False, help="Evaluate zero-move Hold baseline (scores 0.0/100)")
    ap.add_argument("--controller-type", type=str, default="auto", choices=("auto", "m6", "m2"))
    ap.add_argument("--steps", type=int, default=720, help="Rollout horizon in ticks (default: 720)")
    ap.add_argument("--n-per-cat", type=int, default=2, help="Units per category (default: 2 -> 16 total units)")
    ap.add_argument("--device", type=str, default="cpu", choices=("auto", "cpu", "cuda", "mps"))
    ap.add_argument("--units", type=str, default="physical", choices=("physical", "normalized"))
    ap.add_argument("--json-out", "--out", dest="json_out", type=str, default=None, help="Optional strict JSON report path")
    ap.add_argument("--quiet", action="store_true", default=False)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    dev = _resolve_device(args.device)
    ctl, meta = load_eval_controller(args.ckpt, hold=bool(args.hold), controller_type=args.controller_type, device=dev, units=args.units)
    report = evaluate_siso_dev(ctl, controller_meta=meta, steps=int(args.steps), n_per_cat=int(args.n_per_cat), device=dev, units=args.units)
    if args.json_out:
        out_p = Path(args.json_out).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not args.quiet:
        print(format_siso_summary_table(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
