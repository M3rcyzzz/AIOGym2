#!/usr/bin/env python3
"""Generate up-to-date AIOGym-Bench H5 v2 site replays directly from Hflash frozen packs & refs.

Every replay runs ALL four controllers — AIO model (current weights), Static-model MPC,
a causal reference candidate, and Hold — on the EXACT same frozen H5 v2
episode, event schedule, and noise realization, exporting strict RFC-8259 JSON directly
consumable by `monitoring/research-site/src/replay/SuiteReplay.tsx` with scores based on each replay's measured losses.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("AIO_SEQ_AMP", "1")
os.environ.setdefault("AIO_SEQ_ROOMS", "2")

from experiments.shared_rl_view import research_site_sim_replay as R
from experiments.shared_rl_view import site_i18n
from hflash.bench.pack import thaw_pack
from hflash.bench.plugin import build_controller
from hflash.bench.replay import export_replay
from hflash.bench.scale import FrozenScale, dumps_strict, per_unit_recovery
from hflash.control.baselines import Hold, StaticMPC
from hflash.control.oracle import ExactLinearNow, OracleNMPC, compute_batch_sha256
from hflash.core.types import BIG
from hflash.plants.prior import EVENTS

DEFAULT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "file": "sim-median-replay.json",
        "suite": "synth-12x5",
        "n_units": 64,
        "pick_mode": "median",
        "pick": "median static-model MPC loss of the frozen AIOGym Bench synth-12x5 suite",
        "pick_zh": "在冻结 AIOGym Bench 标准 12×5 评测集里取静态模型MPC 代价居中的回合",
        "plant": None,
        "dev": "cuda",
    },
    {
        "file": "sim-level-replay.json",
        "suite": "synth-12x5",
        "n_units": 64,
        "pick_mode": "level",
        "pick": "median static-model MPC loss of the integrating-level episodes in frozen AIOGym Bench synth-12x5",
        "pick_zh": "在冻结 AIOGym Bench 标准 12×5 带液位（积分量）回合里取静态模型MPC 代价居中的那个",
        "plant": None,
        "dev": "cuda",
    },
    {
        "file": "sim-shift-replay.json",
        "suite": "shift-12x5",
        "n_units": 32,
        "pick_mode": "median",
        "pick": "median static-model MPC loss of the frozen AIOGym Bench shift-12x5 permanent-drift suite",
        "pick_zh": "在冻结 AIOGym Bench 永久漂移/变工况 12×5 评测集里取静态模型MPC 代价居中的回合",
        "plant": None,
        "dev": "cuda",
    },
    {
        "file": "sim-tep-replay.json",
        "suite": "mech-industrial",
        "n_units": 6,
        "pick_mode": "plant:tep",
        "pick": "frozen AIOGym Bench mech-industrial TEP-v1 episode",
        "pick_zh": "冻结 AIOGym Bench 工业机理赛道中的 TEP 田纳西–伊斯曼回合",
        "plant": "tep",
        "dev": "cpu",
    },
    {
        "file": "sim-bsm1-replay.json",
        "suite": "mech-heldout",
        "n_units": 14,
        "pick_mode": "plant:bsm1",
        "pick": "frozen AIOGym Bench mech-heldout BSM1-v1 episode",
        "pick_zh": "冻结 AIOGym Bench 机理赛道中的 BSM1 污水处理回合",
        "plant": "bsm1",
        "dev": "cpu",
    },
)


def _pick_unit(batch, refs: dict[str, Any], pick_mode: str) -> int:
    n = batch.n
    mpc_l = np.asarray(refs["static_mpc_losses"], dtype=np.float64)
    if pick_mode.startswith("plant:"):
        target = pick_mode.split(":", 1)[1].strip().lower()
        pnames = (batch.meta or {}).get("plant_names") or []
        hits = [i for i, nm in enumerate(pnames) if str(nm).lower() == target]
        if not hits:
            raise ValueError(f"Plant {target!r} not found in batch plant_names={pnames}")
        return hits[len(hits) // 2]
    if pick_mode == "level":
        is_ig = ((batch.c["integ"] > 0.5) & (batch.c["prc"] > 0.5)).any(dim=-1).cpu().numpy()
        cand = [i for i in range(n) if bool(is_ig[i])] or list(range(n))
    else:
        cand = list(range(n))
    cand.sort(key=lambda i: float(mpc_l[i]))
    return int(cand[len(cand) // 2])


def _pick_oracle_controller(batch, refs: dict[str, Any], idx: int, is_mech: bool):
    """Recreate the lowest-loss available candidate. It can differ from the frozen anchor."""
    e_h, e_relin = (40, 20) if is_mech else (60, 15)
    o_h, o_ev = (8, 60) if is_mech else (24, 6)
    cands: list[tuple[str, float]] = []
    for key in (
        "exact_linear_now_losses",
        "exact_linear_damped_losses",
        "exact_linear_heavy_losses",
        "exact_linear_smith_losses",
        "exact_linear_ultra_losses",
        "oracle_nmpc_losses",
        "static_mpc_losses",
    ):
        arr = refs.get(key)
        if isinstance(arr, list) and idx < len(arr):
            cands.append((key, float(arr[idx])))
    best_key = min(cands, key=lambda kv: kv[1])[0] if cands else "exact_linear_now_losses"
    if best_key == "exact_linear_ultra_losses":
        return ExactLinearNow(
            horizon=60, relinearize_every=20, auto_horizon=False, move_suppression=80.0, zone_backoff=0.10,
            use_steady_layer=False, fast_mech_free=True, obs_gain=0.25, integ_l1=0.15, integ_l2=0.005,
        ), best_key
    if best_key == "exact_linear_smith_losses":
        return ExactLinearNow(
            horizon=60, relinearize_every=15, auto_horizon=False, move_suppression=20.0, zone_backoff=0.10,
            use_steady_layer=False, fast_mech_free=True, obs_gain=0.28, integ_l1=0.18, integ_l2=0.008,
        ), best_key
    if best_key == "exact_linear_heavy_losses":
        return ExactLinearNow(horizon=e_h, relinearize_every=15, auto_horizon=False, move_suppression=8.0, zone_backoff=0.10, fast_mech_free=True), best_key
    if best_key == "exact_linear_damped_losses":
        return ExactLinearNow(horizon=e_h, relinearize_every=e_relin, auto_horizon=False, move_suppression=3.0, zone_backoff=0.10, fast_mech_free=True), best_key
    if best_key == "oracle_nmpc_losses":
        return OracleNMPC(horizon=o_h, iters=3, every=o_ev, linear_horizon=e_h, auto_horizon=False), best_key
    if best_key == "static_mpc_losses":
        return StaticMPC.from_batch(batch, horizon=max(e_h, 60), robust=is_mech), best_key
    return ExactLinearNow(horizon=e_h, relinearize_every=e_relin, auto_horizon=False, fast_mech_free=True), best_key


def _build_raw_for_converter(
    batch,
    rep: dict[str, Any],
    refs: dict[str, Any],
    idx: int,
    spec: dict[str, Any],
    *,
    ckpt_path: str,
    label_en: str,
    label_zh: str,
    ck_meta: dict[str, Any],
    steps: int,
) -> dict[str, Any]:
    c = batch.c
    n_rows = int((c["rowm"][idx] > 0.5).sum().item())
    n_mvs = int((c["mvm"][idx] > 0.5).sum().item())
    dt_s = float(c["dt"][idx].item()) if "dt" in c else 30.0
    k_first = int(batch.k_first[idx].item()) if hasattr(batch, "k_first") else 30
    is_mech = len(batch.mech_groups) > 0

    rows = []
    pair_mat = c["link"][idx]
    rst_t = c["rst"][idx] if "rst" in c else torch.zeros(batch.ncv, device=batch.device)
    for r in range(n_rows):
        role = "tracked" if float(c["trk"][idx, r]) > 0.5 else ("zone" if float(c["zon"][idx, r]) > 0.5 else "dv")
        mv_hits = (pair_mat[r] > 0.5).nonzero().flatten().tolist()
        rname = batch.row_names[r] if r < len(batch.row_names) else ""
        row_d: dict[str, Any] = {
            "role": role,
            "integrating": bool(float(c["integ"][idx, r]) > 0.5),
            "band": float(c["bandf"][idx, r]),
            "mv": int(mv_hits[0]) if mv_hits else None,
            "rest": bool(float(rst_t[r]) > 0.5),
        }
        if is_mech and rname and not rname.startswith("cv_"):
            row_d["name"] = rname
        rows.append(row_d)

    mvs = []
    for j in range(n_mvs):
        row_hits = (pair_mat[:, j] > 0.5).nonzero().flatten().tolist()
        mname = batch.mv_names[j] if j < len(batch.mv_names) else ""
        mv_d: dict[str, Any] = {
            "slew": float(c["slew"][idx, j]),
            "sign": int(round(float(c["psign"][idx, j]))),
            "row": int(row_hits[0]) if row_hits else None,
        }
        if is_mech and mname and not mname.startswith("mv_"):
            mv_d["name"] = mname
        mvs.append(mv_d)

    # Extract event schedule & segment limits cleanly
    events = []
    segments = []
    for e in range(batch.nseg):
        sk = int(batch.seg_k[idx, e].item())
        if sk >= BIG or sk >= steps:
            continue
        t_seg = batch.task(torch.full((batch.n,), e, dtype=torch.long, device=batch.device))
        lo_s = [None if abs(float(v)) > 1e4 else float(v) for v in t_seg["lo"][idx, :n_rows].tolist()]
        hi_s = [None if abs(float(v)) > 1e4 else float(v) for v in t_seg["hi"][idx, :n_rows].tolist()]
        u_lo_s = [float(v) for v in t_seg["ulo"][idx, :n_mvs].tolist()]
        u_hi_s = [float(v) for v in t_seg["uhi"][idx, :n_mvs].tolist()]
        reach_s = [float(v) for v in t_seg["rtgt"][idx, :n_rows].tolist()]
        wt_s = [float(v) for v in t_seg["cvw"][idx, :n_rows].tolist()]
        segments.append(
            {
                "k": sk,
                "lo": lo_s,
                "hi": hi_s,
                "weight": wt_s,
                "u_lo": u_lo_s,
                "u_hi": u_hi_s,
                "reachable": reach_s,
                "constrained": False,
            }
        )
        if e >= 1:
            kid = int(batch.kinds[idx, e].item())
            if 0 <= kid < len(EVENTS):
                kname = EVENTS[kid]
                events.append(
                    {
                        "k": sk,
                        "kind": kname,
                        "ramp": int(round(float(batch.ramp[idx, e].item()))),
                    }
                )

    scale = FrozenScale.from_refs_dict(refs)
    h_u = float(refs["hold_losses"][idx])
    o_u = float(refs["oracle_losses"][idx])

    # The frozen anchors define the scale. Replayed controllers can have different losses.
    ctls_raw: dict[str, Any] = {}
    for cid in ("aio", "dmc", "teacher", "hold"):
        ce = rep["controllers"][cid]
        out_flags = ce["outside"]
        score_steps = sum(sum(row) for k, row in enumerate(out_flags) if k >= k_first)
        n_active_rows = sum(1 for r in rows if r["role"] in ("tracked", "zone"))
        tot_cv_steps = max(1, (steps - k_first) * n_active_rows)
        in_spec_pct = 100.0 * (1.0 - float(score_steps) / float(tot_cv_steps))
        u_loss = float(ce["mean_loss"])
        _, shaped, _ = per_unit_recovery([u_loss], [h_u], [o_u], tau_floor=scale.tau_floor)

        ctls_raw[cid] = {
            "name_zh": "",
            "score": int(score_steps),
            "cost": round(u_loss, 5),
            "mean_loss": round(u_loss, 5),
            "h5_score": float(shaped[0]),
            "in_spec_pct": round(in_spec_pct, 1),
            "failed": bool(ce["failed"] or ce["tripped"]),
            "y": ce["y_true"],
            "ym": ce["y_meas"],
            "target": ce["target"],
            "ref": ce["ref"],
            "u": ce["u"],
            "outside": out_flags,
            "ok_lo": ce["ok_lo"],
            "ok_hi": ce["ok_hi"],
        }

    nz = sum(1 for r in rows if r["role"] == "zone")
    nd = sum(1 for r in rows if r["role"] == "dv")
    nr = sum(1 for r in rows if r.get("rest"))
    nq = int(batch.dims[3]) if len(batch.dims) >= 4 else 2
    P0 = batch.params(torch.zeros(batch.n, dtype=torch.long, device=batch.device))
    tau_med = float(P0["tau"][idx, :n_rows, :n_mvs].median().item()) if "tau" in P0 else 15.0
    dead_med = float(P0["dead"][idx, :n_rows, :n_mvs].median().item()) if "dead" in P0 else 2.0
    if not math.isfinite(tau_med) or tau_med <= 0:
        tau_med = 15.0
    if not math.isfinite(dead_med) or dead_med < 0:
        dead_med = 0.0

    raw: dict[str, Any] = {
        "seed": int(batch.seed) if isinstance(batch.seed, int) else int(batch.seed[idx].item()),
        "n": int(batch.n),
        "index": int(idx),
        "horizon": int(steps),
        "dt_s": dt_s,
        "k_first": int(k_first),
        "pick": spec["pick"],
        "pick_zh": spec["pick_zh"],
        "struct": {
            "nm": n_mvs,
            "nz": nz,
            "nd": nd,
            "nq": nq,
            "spare": nr,
            "arch": "mechanism" if is_mech else "interacting",
            "time_scale": round(tau_med, 2),
            "dead_ratio": round(dead_med / max(tau_med, 1.0), 3),
            "linear": not is_mech,
            "load_dependent": bool("warp" in c and float(c["warp"][idx].item()) > 0.5),
            "rows": rows,
            "mvs": mvs,
        },
        "events": events,
        "segments": segments,
        "controllers": ctls_raw,
        "source": {
            "trainer": "hflash.h5",
            "file": Path(ckpt_path).name,
            "which": Path(ckpt_path).stem,
            "label": label_en,
            "label_zh": label_zh,
            "suite": spec["suite"],
            "iter": ck_meta.get("iter"),
            "samples": ck_meta.get("samples"),
        },
    }
    if spec.get("plant"):
        raw["plant"] = spec["plant"]
    return raw


def _build_aio_controller(ckpt: str, arch: str, device: str, batch: Any):
    if arch == "auto":
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        if isinstance(ck, dict):
            a = str(ck.get("arch") or "").lower()
            m = str(ck.get("model") or "").lower()
            if a == "m3" or "m.3." in m or "omnifound" in m:
                arch = "m3"
            elif a == "m2" or "m.2." in m or "omniplan" in m:
                arch = "m2"
            else:
                arch = "aio"
        else:
            arch = "aio"
    if arch == "m2":
        from aio.m2_net import AIOM2Controller, load_aio_m2_policy
        dev = torch.device(device)
        pol, ck = load_aio_m2_policy(ckpt, device=dev)
        if isinstance(ck, dict) and "policy_ema" in ck:
            pol.load_state_dict(ck["policy_ema"], strict=True)
        pol.eval()
        return AIOM2Controller(pol, device=dev, amp=False)
    if arch == "m3":
        from aio.m3_net import AIOM3Controller, load_aio_m3_policy
        dev = torch.device(device)
        pol, ck = load_aio_m3_policy(ckpt, device=dev)
        if isinstance(ck, dict) and "policy_ema" in ck:
            pol.load_state_dict(ck["policy_ema"], strict=True)
        pol.eval()
        return AIOM3Controller(pol, device=dev, amp=False)
    aio_ctl, _ = build_controller("aio.hflash_adapter:policy", ckpt, device=device, batch=batch)
    return aio_ctl


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate Hflash H5 v2 site replays for research-site")
    ap.add_argument("--h5-v2-dir", type=Path, default=Path("/mnt/d/aiogym2-runs/h5_bench_v2"))
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--arch", type=str, default="auto", choices=("auto", "aio", "m2", "m3"))
    ap.add_argument("--label", type=str, default="AIO M.2.30M.OmniPlan")
    ap.add_argument("--label-zh", type=str, default="AIO M.2.30M.OmniPlan")
    ap.add_argument("--steps", type=int, default=720)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ck_raw = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ck_meta = {"iter": ck_raw.get("iter"), "samples": ck_raw.get("samples")} if isinstance(ck_raw, dict) else {}
    del ck_raw

    if args.device == "cuda" and torch.cuda.is_available():
        policy_dev = "cuda"
    elif args.device == "mps" and torch.backends.mps.is_available():
        policy_dev = "mps"
    else:
        policy_dev = "cpu"
    batch_cache: dict[str, tuple[Any, dict[str, Any]]] = {}

    manifest_rows = []
    for spec in DEFAULT_SPECS:
        t0 = time.time()
        sname = spec["suite"]
        n_u = int(spec["n_units"])
        run_dev = spec["dev"] if (spec["dev"] == "cuda" and torch.cuda.is_available()) else "cpu"
        if sname not in batch_cache:
            pack_p = args.h5_v2_dir / "packs" / f"{sname}_n{n_u}_w1.npz"
            ref_p = args.h5_v2_dir / "refs" / f"{sname}_n{n_u}_w1_s{args.steps}.refs.json"
            if not ref_p.is_file():
                raise FileNotFoundError(f"Missing frozen H5 v2 refs: {ref_p}")
            refs = json.loads(ref_p.read_text(encoding="utf-8"))
            batches, _ = thaw_pack(pack_p, device=run_dev)
            if (len(batches) != 1 or batches[0].n != n_u or refs.get("suite") != sname
                    or refs.get("steps") != args.steps or refs.get("batch_sha256") != compute_batch_sha256(batches)):
                raise ValueError(f"Frozen pack and scoring references do not match: {pack_p} / {ref_p}")
            batch_cache[sname] = (batches[0], refs)

        batch, refs = batch_cache[sname]
        is_mech = len(batch.mech_groups) > 0
        idx = _pick_unit(batch, refs, spec["pick_mode"])
        aio_ctl = _build_aio_controller(args.ckpt, args.arch, policy_dev, batch)
        # export_replay runs the selected unit. Bind each MPC to that same unit.
        unit = batch.select_units([idx])
        dmc_ctl = StaticMPC.from_batch(unit, horizon=60, robust=is_mech)
        ora_ctl, ora_name = _pick_oracle_controller(unit, refs, idx, is_mech=is_mech)
        hold_ctl = Hold()

        print(f"[replay] {spec['file']} ({sname} u={idx}, oracle={ora_name}, dev={run_dev})...", flush=True)
        rep = export_replay(
            batch,
            {"aio": aio_ctl, "dmc": dmc_ctl, "teacher": ora_ctl, "hold": hold_ctl},
            index=idx,
            steps=args.steps,
            units="normalized",
            unpaired=False,
        )
        raw = _build_raw_for_converter(
            batch,
            rep,
            refs,
            idx,
            spec,
            ckpt_path=args.ckpt,
            label_en=args.label,
            label_zh=args.label_zh,
            ck_meta=ck_meta,
            steps=args.steps,
        )
        raw["source"]["candidate"] = ora_name.removesuffix("_losses")
        raw["source"]["anchors"] = {
            "hold_loss": refs["hold_losses"][idx], "oracle_loss": refs["oracle_losses"][idx],
            "tau_floor": FrozenScale.from_refs_dict(refs).tau_floor, "batch_sha256": refs["batch_sha256"],
        }
        page_d = R.convert(raw)
        missing = site_i18n.missing_zh(page_d, spec["file"])
        if missing:
            raise RuntimeError(f"Missing zh fields in {spec['file']}: {missing}")
        out_p = args.out_dir / spec["file"]
        out_p.write_text(dumps_strict(page_d, separators=(",", ":")), encoding="utf-8")
        sc_str = " | ".join(f"{r['controller']}={r.get('h5_score')}" for r in page_d["runs"])
        print(f"  -> wrote {out_p.name} ({out_p.stat().st_size//1024} KB, {time.time()-t0:.1f}s): {sc_str}", flush=True)
        manifest_rows.append({"file": spec["file"], "suite": sname, "index": idx, "scores": {r["controller"]: r.get("h5_score") for r in page_d["runs"]}})
        del aio_ctl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (args.out_dir / "_hflash_replays_manifest.json").write_text(dumps_strict(manifest_rows, indent=2), encoding="utf-8")
    print("=== HFLASH_SITE_REPLAYS_DONE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
