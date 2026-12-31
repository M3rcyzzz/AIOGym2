"""Decoupled replay exporter for AIOGym Bench (zero `aio` coupling).

Runs every compared controller on the EXACT same episode, same event schedule, and same noise
realization, exporting strict RFC-8259 JSON via `dumps_strict`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import torch

from hflash.bench.runner import PrivilegedRunner, PublicRunner
from hflash.bench.scale import BENCH_VERSION, FrozenScale, dumps_strict
from hflash.core.types import BIG, HORIZON, ProcessBatch


def _round_list(xs: list[Any], digits: int = 5) -> list[Any]:
    out = []
    for x in xs:
        if isinstance(x, list):
            out.append(_round_list(x, digits))
        elif isinstance(x, bool):
            out.append(x)
        elif isinstance(x, (int, float)):
            out.append(round(float(x), digits))
        else:
            out.append(x)
    return out


@torch.no_grad()
def export_replay(
    batch: ProcessBatch,
    controllers: dict[str, Any],
    *,
    index: int = 0,
    steps: Optional[int] = None,
    units: Literal["normalized", "physical"] = "normalized",
    unpaired: bool = False,
    scale: Optional[FrozenScale] = None,
    out_path: Optional[Path | str] = None,
    meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run all `controllers` on the exact same episode `index` of `batch` and export a replay dict.

    Public controllers run via `PublicRunner`; privileged controllers (`PRIVILEGED=True`) run via
    `PrivilegedRunner` and are explicitly tagged `privileged: true` in the replay payload.
    """
    if not (0 <= int(index) < batch.n):
        raise IndexError(f"index={index} out of range for batch.n={batch.n}")
    i = int(index)
    n_steps = int(steps if steps is not None else HORIZON)
    c = batch.c

    active_rows = (c["rowm"][i] > 0.5).nonzero().flatten().tolist()
    if not active_rows:
        active_rows = list(range(batch.ncv))
    active_mvs = (c["mvm"][i] > 0.5).nonzero().flatten().tolist()
    if not active_mvs:
        active_mvs = list(range(batch.nmv))

    def _pick(seq: list[Any], idxs: list[int]) -> list[Any]:
        return [seq[idx] for idx in idxs]

    def _role(r: int) -> str:
        if float(c["trk"][i, r]) > 0.5:
            return "tracked"
        if float(c["zon"][i, r]) > 0.5:
            return "zone"
        return "dv"

    ep_spec = batch.public_spec(units=units, unpaired=unpaired, episode=i)
    if ep_spec.row_perm is not None:
        ep_row_names = [""] * batch.ncv
        for pub_k, can_r in enumerate(ep_spec.row_perm):
            ep_row_names[can_r] = ep_spec.row_names[pub_k]
    else:
        ep_row_names = list(ep_spec.row_names)
    if ep_spec.mv_perm is not None:
        ep_mv_names = [""] * batch.nmv
        for pub_k, can_j in enumerate(ep_spec.mv_perm):
            ep_mv_names[can_j] = ep_spec.mv_names[pub_k]
    else:
        ep_mv_names = list(ep_spec.mv_names)

    pair_mat = c["link"][i]
    rows_info = []
    for r in range(batch.ncv):
        if float(c["rowm"][i, r]) <= 0.5:
            continue
        mv_hits = (pair_mat[r] > 0.5).nonzero().flatten().tolist()
        rows_info.append(
            {
                "index": r,
                "name": ep_row_names[r] if r < len(ep_row_names) else f"cv_{r}",
                "role": _role(r),
                "integrating": bool(float(c["integ"][i, r]) > 0.5),
                "band": round(float(c["bandf"][i, r]), 5),
                "mv": int(mv_hits[0]) if mv_hits else None,
            }
        )

    mvs_info = []
    for j in range(batch.nmv):
        if float(c["mvm"][i, j]) <= 0.5:
            continue
        row_hits = (pair_mat[:, j] > 0.5).nonzero().flatten().tolist()
        mvs_info.append(
            {
                "index": j,
                "name": ep_mv_names[j] if j < len(ep_mv_names) else f"mv_{j}",
                "slew": round(float(c["slew"][i, j]), 5),
                "sign": int(round(float(c["psign"][i, j]))),
                "row": int(row_hits[0]) if row_hits else None,
            }
        )

    events = []
    segments = []
    for e in range(batch.nseg):
        sk = int(batch.seg_k[i, e].item())
        if sk >= BIG:
            continue
        t_seg = batch.task(torch.full((batch.n,), e, dtype=torch.long, device=batch.device))
        lo_all = t_seg["lo"][i].tolist()
        hi_all = t_seg["hi"][i].tolist()
        lo_s = [None if abs(float(lo_all[r])) > 1e5 else round(float(lo_all[r]), 5) for r in active_rows]
        hi_s = [None if abs(float(hi_all[r])) > 1e5 else round(float(hi_all[r]), 5) for r in active_rows]
        segments.append(
            {
                "k": sk,
                "lo": lo_s,
                "hi": hi_s,
                "weight": _round_list(_pick(t_seg["cvw"][i].tolist(), active_rows), 3),
                "u_lo": _round_list(_pick(t_seg["ulo"][i].tolist(), active_mvs), 4),
                "u_hi": _round_list(_pick(t_seg["uhi"][i].tolist(), active_mvs), 4),
                "reachable": _round_list(_pick(t_seg["rtgt"][i].tolist(), active_rows), 5),
            }
        )
        if e >= 1 and int(batch.kinds[i, e].item()) >= 0:
            events.append(
                {
                    "k": sk,
                    "kind_id": int(batch.kinds[i, e].item()),
                    "ramp": int(round(float(batch.ramp[i, e].item()))),
                }
            )

    pub_runner = PublicRunner(units=units, unpaired=unpaired)
    priv_runner = PrivilegedRunner(units=units, unpaired=unpaired)
    # Run ONLY the selected episode `i` (up to 64x faster than simulating the entire batch!)
    sub_batch = batch if batch.n == 1 else batch.select_units([i])

    ctl_out: dict[str, Any] = {}
    for name, ctl in controllers.items():
        is_priv = bool(getattr(ctl, "PRIVILEGED", False))
        runner = priv_runner if is_priv else pub_runner
        # If controller holds a pre-bound batch-wide model/solver (e.g. StaticMPC/AdaptiveMPC with batch.n > 1),
        # fall back to full batch unless batch.n == 1 so stateful batch-size-N controllers stay compatible.
        _m_obj = getattr(ctl, "model", None) or getattr(ctl, "_model", None)
        _s_obj = getattr(ctl, "_solver", None)
        _bound_b = None
        if _m_obj is not None:
            for _attr in ("S", "S_pub"):
                _arr = getattr(_m_obj, _attr, None)
                if _arr is not None and getattr(_arr, "ndim", 0) >= 1:
                    _bound_b = int(_arr.shape[0])
                    break
        if _bound_b is None and _s_obj is not None and getattr(_s_obj, "_A_X", None) is not None:
            _bound_b = int(_s_obj._A_X.shape[0])
        use_full = (batch.n > 1) and (_bound_b == batch.n)
        run_b = batch if use_full else sub_batch
        t_idx = i if use_full else 0
        res = runner.run([run_b], ctl, steps=n_steps, trace_indices=[t_idx])
        assert res.trace is not None
        unit_l = float(res.unit_losses[t_idx].item())
        first_trip_rec: Optional[dict[str, Any]] = None
        if res.interlock_audit is not None:
            for tr_rec in res.interlock_audit.get("first_trips", ()):
                if int(tr_rec["unit"]) == int(t_idx):
                    first_trip_rec = dict(tr_rec)
                    first_trip_rec["unit"] = i
                    break
        trip_dirs_seq: list[list[str]] = []
        for step_rec in res.trace:
            lo_h = step_rec.get("trip_lo_hit")
            hi_h = step_rec.get("trip_hi_hit")
            if lo_h is not None and hi_h is not None:
                lo_r = _pick(lo_h[0], active_rows)
                hi_r = _pick(hi_h[0], active_rows)
                trip_dirs_seq.append(
                    ["both" if (l_ and h_) else ("lo" if l_ else ("hi" if h_ else "")) for l_, h_ in zip(lo_r, hi_r)]
                )
            else:
                trip_dirs_seq.append([""] * len(active_rows))
        entry: dict[str, Any] = {
            "privileged": is_priv,
            "mean_loss": round(unit_l, 6),
            "failed": bool(res.failed[0, t_idx].item()),
            "tripped": bool(res.tripped[0, t_idx].item()),
            "first_trip": first_trip_rec,
            "y_true": [_round_list(_pick(step["y_true"][0], active_rows), 5) for step in res.trace],
            "y_meas": [_round_list(_pick(step["y_meas"][0], active_rows), 5) for step in res.trace],
            "target": [_round_list(_pick(step["target"][0], active_rows), 5) for step in res.trace],
            "ref": [_round_list(_pick(step["ref"][0], active_rows), 5) for step in res.trace],
            "ok_lo": [_round_list(_pick(step["ok_lo"][0], active_rows), 5) for step in res.trace],
            "ok_hi": [_round_list(_pick(step["ok_hi"][0], active_rows), 5) for step in res.trace],
            "u": [_round_list(_pick(step["u"][0], active_mvs), 4) for step in res.trace],
            "outside": [_pick(step["outside"][0], active_rows) for step in res.trace],
            "viol": [_round_list(_pick(step["viol"][0], active_rows), 5) for step in res.trace],
            "trip_dir": trip_dirs_seq,
            "loss": [round(float(step["loss"][0]), 5) for step in res.trace],
        }
        if scale is not None and scale.hold_losses.size == batch.n:
            from hflash.bench.scale import per_unit_recovery

            _, shaped_i, _ = per_unit_recovery(
                [unit_l], [float(scale.hold_losses[i])], [float(scale.oracle_losses[i])], tau_floor=scale.tau_floor
            )
            entry["aiogym_score"] = round(float(shaped_i[0]), 4)
        ctl_out[name] = entry

    payload: dict[str, Any] = {
        "schema": "aiogym-bench-replay/1.0",
        "version": BENCH_VERSION,
        "index": i,
        "steps": n_steps,
        "dt_s": float(c["dt"][i].item()),
        "k_first": int(batch.k_first[i].item()),
        "units": units,
        "unpaired": bool(unpaired),
        "struct": {
            "ncv": len(rows_info),
            "nmv": len(mvs_info),
            "rows": rows_info,
            "mvs": mvs_info,
        },
        "events": events,
        "segments": segments,
        "controllers": ctl_out,
    }
    if meta:
        payload["meta"] = meta

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(dumps_strict(payload), encoding="utf-8")
        tmp.replace(p)
    return payload
