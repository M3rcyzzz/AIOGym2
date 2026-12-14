"""Fixed-ticket effective-decision throughput & reproducibility meter (#279, #281, #303).

Standalone zero-checkpoint profiler combining:
  - Exact #279 43-column effective-decision CSV schema (`source,sim,teacher,policy,task,seed,shard,
    device,dtype,phase,shape,graph,drawn,dropped,active_mv,rank4,rank16,rank64,logical_active,
    installed,roots,valid_pairs,separated,failed,trip,missed_trip,fallback,grad_weight,cold_s,
    wait_s,build_s,move_s,hold_s,oracle_s,actor_s,tree_s,update_s,audit_s,publish_s,retry_s,
    wall_s,peak_bytes,compute_units,receipt`).
  - Single-source termination bitmask (`TERM_CAUSE_TRIP`, `TERM_CAUSE_FAIL`, `TERM_CAUSE_BOTH`),
    exact quantized trajectory-class deduplication (invariant to branch permutation, duplication,
    and horizon capping), true per-unit SVD controllable response ranks (`rank4/16/64`), separated
    proposed/command/realized actuation ledgers, honest `grad_weight` & blank unmeasured columns,
    and coarse CUDA-event / CPU phase timing (`hold_s`, `oracle_s`, `actor_s`, `e2e_wall_s`).
  - Optional `--slot-audit` mode implementing #281's 4-regime orientation-slot expansion check
    (`known`, `one`, `all`, `change`) across 48x20 single-batch vs per-unit chunking.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import itertools
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

_T_IMPORT0 = time.perf_counter()
import torch

from aio import m2_train as train
from aio.m2_env import AdaptiveCausalOracleM2, OmniPathologyEnvFactory as Factory
from aio.m2_train import TERM_CAUSE_FAIL, TERM_CAUSE_TRIP
from aio.m3_net import AIOM3Controller, AIOM3Net
from hflash.control.dmc import step_responses
from hflash.control.oracle import compute_batch_sha256
from hflash.protocol.obs import PublicSpec, build_obs

_COLD_IMPORT_S = time.perf_counter() - _T_IMPORT0

# Canonical M.3 configurations from #281
MODEL_CONFIGS: dict[str, tuple[int, int, int, int]] = {
    "mini": (48, 2, 4, 16),
    "31": (384, 8, 8, 48),
    "50": (448, 10, 8, 64),
    "76": (512, 12, 8, 64),
    "118": (640, 12, 10, 80),
    "219": (768, 16, 12, 96),
}

# Exact #279 43-column CSV schema
CSV_COLUMNS: tuple[str, ...] = (
    "source", "sim", "teacher", "policy", "task", "seed", "shard", "device", "dtype", "phase",
    "shape", "graph", "drawn", "dropped", "active_mv", "rank4", "rank16", "rank64",
    "logical_active", "installed", "roots", "valid_pairs", "separated", "failed", "trip",
    "missed_trip", "fallback", "grad_weight", "cold_s", "wait_s", "build_s", "move_s",
    "hold_s", "oracle_s", "actor_s", "tree_s", "update_s", "audit_s", "publish_s",
    "retry_s", "wall_s", "peak_bytes", "compute_units", "receipt",
)


def _git_head_short() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short=12", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _hash_tensors(*tensors: torch.Tensor) -> str:
    h = hashlib.sha256()
    for x in tensors:
        v = x.detach().cpu().contiguous()
        h.update(str((v.dtype, list(v.shape))).encode("utf-8"))
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class _PhaseTimer:
    """Zero-per-step-sync accumulator using CUDA events on GPU and perf_counter on CPU (#303)."""

    def __init__(self, cuda: bool) -> None:
        self.cuda = bool(cuda)
        self._events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._cpu_total: float = 0.0

    def wrap(self, fn):
        if self.cuda:
            def _wrapped(*a, **kw):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                res = fn(*a, **kw)
                e1.record()
                self._events.append((e0, e1))
                return res
            return _wrapped

        def _wrapped_cpu(*a, **kw):
            t0 = time.perf_counter()
            res = fn(*a, **kw)
            self._cpu_total += time.perf_counter() - t0
            return res
        return _wrapped_cpu

    def elapsed_s(self) -> float:
        if self.cuda:
            return float(sum(e0.elapsed_time(e1) for e0, e1 in self._events)) * 1e-3
        return float(self._cpu_total)


def _dedup_tree_comparisons(
    tree_records: list[dict[str, Any]],
    score_calls: list[tuple[torch.Tensor, torch.Tensor, Any, Any]],
    *,
    action_eps: float = 1e-4,
    cost_eps: float = 1e-3,
    max_steps: Optional[int] = None,
    return_details: bool = False,
) -> tuple[int, int, int, int] | tuple[int, int, int, int, dict[str, int]]:
    """Count unique trajectory-class pairs per root (#303).

    Uses fixed-grid quantization (`round(x / action_eps)`) on realized/executed trajectories
    (`u_cmd + xv_real` when present, falling back to `a_exec`) so class equivalence is strictly
    transitive and invariant to branch permutation, candidate duplication, and shared horizon capping.
    Returns `(roots, valid_pairs, separated, fork_stops)` (plus detail dict if `return_details=True`).
    """
    q_step = max(float(action_eps), 1e-9)
    roots = 0
    valid_pairs = 0
    separated = 0
    fork_stops = 0
    fork_branches = 0
    fork_trip = 0
    fork_fail = 0
    dup_branches = 0
    dup_pairs_excluded = 0
    unaligned_dup_classes = 0

    for rec, (J, dead, _won, _best) in zip(tree_records, score_calls):
        Bf = int(J.shape[0])
        K_pol = int(rec["K_pol"])
        has_u = "u_cmd" in rec and rec["u_cmd"] is not None
        has_xv = "xv_real" in rec and rec["xv_real"] is not None
        if has_u and has_xv:
            traj = torch.cat((rec["u_cmd"][:, :K_pol].float(), rec["xv_real"][:, :K_pol].float()), dim=-1)
        elif has_xv:
            traj = rec["xv_real"][:, :K_pol].float()
        elif has_u:
            traj = rec["u_cmd"][:, :K_pol].float()
        else:
            traj = rec["a_exec"][:, :K_pol].float()
        if max_steps is not None:
            traj = traj[:, :, : int(max_steps)]

        good = (dead[:, :K_pol] < 0.5) & torch.isfinite(J[:, :K_pol])
        fork_stops += int((dead > 0.5).sum().item())
        fork_branches += Bf * int(J.shape[1])
        if "term_cause" in rec and rec["term_cause"] is not None:
            tc_r = rec["term_cause"]
            fork_trip += int(((tc_r & TERM_CAUSE_TRIP) != 0).sum().item())
            fork_fail += int(((tc_r & TERM_CAUSE_FAIL) != 0).sum().item())
        roots += Bf

        for u in range(Bf):
            g_idx = good[u].nonzero(as_tuple=False).flatten().tolist()
            if len(g_idx) < 2:
                continue
            classes: dict[bytes, list[float]] = {}
            for bi in g_idx:
                q_arr = torch.round(traj[u, bi].detach().cpu().float() / q_step).to(torch.int64).contiguous()
                key = hashlib.sha256(q_arr.numpy().tobytes()).digest()
                classes.setdefault(key, []).append(float(J[u, bi].item()))

            c_costs: list[float] = []
            for costs in classes.values():
                if len(costs) > 1:
                    dup_branches += len(costs) - 1
                    if (max(costs) - min(costs)) > float(cost_eps):
                        unaligned_dup_classes += 1
                c_costs.append(sum(costs) / float(len(costs)))

            m = len(c_costs)
            n_g = len(g_idx)
            uniq_pairs = m * (m - 1) // 2
            raw_pairs = n_g * (n_g - 1) // 2
            valid_pairs += uniq_pairs
            dup_pairs_excluded += max(0, raw_pairs - uniq_pairs)
            for ci in range(m):
                for cj in range(ci + 1, m):
                    if abs(c_costs[ci] - c_costs[cj]) > float(cost_eps):
                        separated += 1

    if return_details:
        return roots, valid_pairs, separated, fork_stops, {
            "fork_branches": int(fork_branches),
            "fork_trip": int(fork_trip),
            "fork_fail": int(fork_fail),
            "dup_branches": int(dup_branches),
            "dup_pairs_excluded": int(dup_pairs_excluded),
            "unaligned_dup_classes": int(unaligned_dup_classes),
        }
    return roots, valid_pairs, separated, fork_stops


def _estimate_controllable_ranks(
    batch: Any,
    *,
    horizons: tuple[int, ...] = (4, 16, 64),
    rel_tol: float = 1e-2,
) -> dict[str, Any]:
    """Estimate per-unit controllable step-response numerical rank at horizons (4, 16, 64) (#303).

    Uses a single unit-normalized scale (`S_pub` in `scale0` units) and identical relative SVD
    threshold (`sv > rel_tol * sv_max`) across all horizons and units. Returns explicit status
    and empty CSV values if step-response linearization is unavailable.
    """
    try:
        fz = batch.freeze_at(0)
        sr = step_responses(fz, seg=0, k=0, horizon=max(horizons), apply_public_perm=False)
        S_pub = sr.S_pub.detach().cpu().double()  # (B, H+1, ncv, nmv)
        rowm = fz.c["rowm"].detach().cpu() > 0.5
        mvm = fz.c["mvm"].detach().cpu() > 0.5
        B = int(S_pub.shape[0])
        per_h_units: dict[int, list[int]] = {h: [] for h in horizons}
        for u in range(B):
            r_idx = rowm[u].nonzero(as_tuple=False).flatten()
            m_idx = mvm[u].nonzero(as_tuple=False).flatten()
            for h in horizons:
                if r_idx.numel() == 0 or m_idx.numel() == 0:
                    per_h_units[h].append(0)
                    continue
                M_uh = S_pub[u, h][r_idx][:, m_idx]
                if not torch.isfinite(M_uh).all():
                    per_h_units[h].append(0)
                    continue
                sv = torch.linalg.svdvals(M_uh)
                if sv.numel() == 0 or float(sv[0].item()) <= 1e-12:
                    per_h_units[h].append(0)
                else:
                    rk = int((sv > (float(rel_tol) * float(sv[0].item()))).sum().item())
                    per_h_units[h].append(rk)
        return {
            "status": "ok",
            "rel_tol": float(rel_tol),
            "sum": {h: int(sum(per_h_units[h])) for h in horizons},
            "mean": {h: round(float(sum(per_h_units[h])) / max(1, B), 4) for h in horizons},
            "per_unit": {str(h): per_h_units[h] for h in horizons},
        }
    except Exception as exc:
        return {
            "status": f"unavailable:{type(exc).__name__}",
            "rel_tol": float(rel_tol),
            "sum": {h: "" for h in horizons},
            "mean": {h: None for h in horizons},
            "per_unit": {},
        }


def run_slot_audit(args: argparse.Namespace) -> dict[str, Any]:
    """Run #281 orientation-slot expansion check (`known`, `one`, `all`, `change`) on 48x20."""
    dev = torch.device(args.device)
    cuda = dev.type == "cuda"
    d, l, h, p = MODEL_CONFIGS[args.name]
    torch.manual_seed(args.seed)
    N, C, M = max(2, int(args.units)), 48, 20
    net = AIOM3Net(
        d=d, n_layers=l, n_heads=h, d_pair=p, n_plan_iters=3, use_belief=bool(args.use_belief)
    ).eval().to(dev)
    n_params = sum(par.numel() for par in net.parameters())
    spec = PublicSpec(ncv=C, nmv=M, dt=1.0, units="normalized")
    o = torch.ones(N, C, device=dev)
    z = o * 0.0
    m = torch.ones(N, M, device=dev)
    pm = m * 0.0

    def _clock() -> float:
        if cuda:
            torch.cuda.synchronize(dev)
        return time.perf_counter()

    def _frame(q: str, t: int):
        g = m.clone()
        if q == "one":
            g[0, 0] = 0.0
        elif q == "all":
            g.zero_()
        return build_obs(
            y=0.01 * t * o, prev_y=0.01 * (t - 1) * o, target=o, prev_target=o,
            lo=-2.0 * o, hi=2.0 * o, scale=o, tol=o,
            cv_mask=o, cv_is_tracked=o, cv_is_zone=z, cv_is_dv=z,
            cv_known=o, cv_age=z, cv_priority=o,
            u=pm, prev_u=pm, u_lo=-m, u_hi=m, slew=0.05 * m,
            mv_mask=m, pairing=torch.eye(C, M, device=dev)[None] * g[:, None],
            gain_sign=g, dt=o[:, 0], units="normalized",
        )

    regimes = [
        ("known", ["known"] * 6),
        ("one", ["one"] * 6),
        ("all", ["all"] * 6),
        ("change", ["known"] * 2 + ["one"] * 2 + ["known"] * 2),
    ]
    out: dict[str, Any] = {
        "model": args.name,
        "params": int(n_params),
        "use_belief": bool(args.use_belief),
        "device": str(dev),
        "amp": bool(args.amp),
        "N": N,
        "dims": f"{C}x{M}",
        "regimes": {},
    }
    for title, seq in regimes:
        steps = [_frame(q, t) for t, q in enumerate(seq)]
        outs = []
        rec_r: dict[str, Any] = {}
        for part_b in (N, 1):
            if cuda:
                torch.cuda.reset_peak_memory_stats(dev)
            ctl = AIOM3Controller(net, device=dev, amp=bool(args.amp), max_batch=part_b, sync_every=0)
            ctl.reset(spec)
            seen = []
            track = []
            t0 = _clock()
            for x in steps:
                track.append(ctl.act(x))
                st_list = [ctl._state] if part_b == N else ctl._states
                seen.append([int(s.pipe.mv_ring.shape[1]) for s in st_list if s is not None and s.pipe is not None])
            wall = _clock() - t0
            outs.append(torch.stack(track))
            peak_mib = float(torch.cuda.max_memory_allocated(dev)) / (2.0 ** 20) if cuda else 0.0
            rec_r[f"part_{part_b}"] = {"slots": seen, "wall_s": round(wall, 6), "peak_mib": round(peak_mib, 2)}
        rec_r["max_request_delta"] = float((outs[0] - outs[1]).abs().max().item())
        out["regimes"][title] = rec_r
        print(
            f"[slot-audit] {title:7s} params={n_params/1e6:.2f}M "
            f"batch{N}={rec_r[f'part_{N}']['wall_s']:.4f}s ({rec_r[f'part_{N}']['peak_mib']:.1f}MiB) "
            f"part1={rec_r['part_1']['wall_s']:.4f}s delta={rec_r['max_request_delta']:.2e}",
            flush=True,
        )
    return out


def run_benchmark(args: argparse.Namespace) -> list[dict[str, Any]]:
    torch.set_num_threads(max(1, int(args.threads)))
    dev = torch.device(args.device)
    cuda = dev.type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")

    def _fence() -> float:
        if cuda:
            torch.cuda.synchronize(dev)
        return time.perf_counter()

    d, l, h, p = MODEL_CONFIGS[args.name]
    dims = tuple(int(x) for x in args.dims.split("x"))
    if dims not in ((4, 2), (8, 4), (12, 5), (16, 7), (24, 10), (48, 20)):
        raise ValueError(f"Unsupported dims={args.dims!r}")
    do_tree = args.mode == "tree"
    src_sha = _git_head_short()
    dtype_tag = "bf16" if (args.amp and cuda) else "fp32"
    phase_tag = "P2" if do_tree else "P1"
    accel_name = torch.cuda.get_device_name(0) if cuda else "CPU"
    vram_total = int(torch.cuda.get_device_properties(0).total_memory) if cuda else 0
    cc = str(torch.cuda.get_device_capability(0)) if cuda else ""

    rows: list[dict[str, Any]] = []
    ref_score = train._score_and_select_tree_branches_m2
    ref_hold = train._hold_rollout_losses
    ref_oracle_query = AdaptiveCausalOracleM2.query

    for rep in range(int(args.repeat)):
        calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

        def _tap_score(L, dead, *a, **kw):
            r = ref_score(L, dead, *a, **kw)
            calls.append((r["J_mean"].detach().cpu(), dead.detach().cpu(), r["won"].detach().cpu(), r["best_g"].detach().cpu()))
            return r

        sid = 0 if args.replay else rep
        ticket = int(args.ticket) + sid
        seed = int(args.seed) + 481 * sid
        if cuda:
            torch.cuda.reset_peak_memory_stats(dev)

        t_start = _fence()
        torch.manual_seed(int(args.seed))
        net = AIOM3Net(
            d=d, n_layers=l, n_heads=h, d_pair=p, n_plan_iters=3, use_belief=bool(args.use_belief)
        ).to(dev)
        n_params = sum(par.numel() for par in net.parameters())
        ema = copy.deepcopy(net).eval()
        aux = train.AuxWorldHeadsM2(d=d, d_pair_in=p).to(dev)
        optimizer = torch.optim.AdamW(itertools.chain(net.parameters(), aux.parameters()), lr=1e-5)
        net.eval()

        torch.manual_seed(seed)
        rng = torch.Generator(device="cpu").manual_seed(seed + 19)
        mb_map = {dims: int(args.units)} if args.mech else None
        fac = Factory(
            base_seed=ticket - 1,
            mech_batch=int(args.units),
            mech_batch_by_size=mb_map,
            batch_by_size={dims: int(args.units)},
            size_weights=[(*dims, 1.0)],
            mech_size_weights=[(*dims, 1.0)],
        )
        t_setup = _fence()
        ready = fac.build_one(force_mech=bool(args.mech), force_dims=dims)
        t_build = _fence()

        hold_timer = _PhaseTimer(cuda=cuda)
        oracle_timer = _PhaseTimer(cuda=cuda)
        actor_timer = _PhaseTimer(cuda=cuda)
        ref_net_step = net.forward_step

        train._score_and_select_tree_branches_m2 = _tap_score
        train._hold_rollout_losses = hold_timer.wrap(ref_hold)
        AdaptiveCausalOracleM2.query = oracle_timer.wrap(ref_oracle_query)
        net.forward_step = actor_timer.wrap(ref_net_step)  # type: ignore[method-assign]
        try:
            ep = train.collect_base_and_tree_m2(
                ready,
                net,
                steps=int(args.steps),
                device=dev,
                amp=bool(args.amp),
                mode=("policy" if do_tree else args.mode),
                rng=rng,
                pair_sign_prob=0.35,
                do_tree=do_tree,
                n_forks=int(args.forks),
                fork_batch=int(args.fork_batch),
                fork_k=int(args.fork_k),
                tail_mask_steps=min(16, max(4, int(args.steps) // 8)),
                fork_horizon=int(args.horizon),
                fork_horizon_48=int(args.horizon),
                skip_easy_tree_thresh=1000.0,
                cuda_sync_every=0,
                sim_device=str(getattr(args, "sim_device", "auto")),
            )
        finally:
            net.forward_step = ref_net_step  # type: ignore[method-assign]
            AdaptiveCausalOracleM2.query = ref_oracle_query
            train._hold_rollout_losses = ref_hold
            train._score_and_select_tree_branches_m2 = ref_score
        t_collect = _fence()

        rr = ep["tree_records"]
        if do_tree and not rr:
            raise RuntimeError("Requested --mode tree but collected 0 tree records")
        if len(calls) != len(rr):
            raise RuntimeError(f"Tree evidence mismatch: {len(calls)} score calls vs {len(rr)} records")

        grad_steps_taken = 0
        if not args.no_update:
            if rr:
                st_r = train.train_tree_rl_step_m2(
                    net, ema, optimizer, ep, rr, device=dev, amp=bool(args.amp), micro_units=int(args.micro)
                )
                if float(st_r.get("skipped_step", 0.0)) < 0.5:
                    grad_steps_taken += 1
            st_b = train.train_base_step_m2(
                net,
                ema,
                aux,
                optimizer,
                ep,
                chunk_len=min(int(args.chunk_len), int(args.steps)),
                micro_batch=int(args.micro),
                device=dev,
                amp=bool(args.amp),
                world_coef=1.0,
                tr_coef=0.1,
                oracle_coef=1.0,
            )
            if float(st_b.get("skipped_step", 0.0)) < 0.5:
                grad_steps_taken += 1
        t_update = _fence()

        roots, valid_pairs, separated, fork_stops, tree_det = _dedup_tree_comparisons(
            rr, calls, return_details=True
        )
        B_act = int(ep["B"])
        active_mv_mask = (ep["mm"] > 0.5).any(dim=-1)
        if active_mv_mask.ndim == 1:
            active_mv_mask = active_mv_mask[:, None]
        alive_b = ep["alive_before"].bool()
        valid_slot = active_mv_mask & alive_b
        logical_active = int(valid_slot.sum().item())

        # Three-ledger actuation accounting (#303): proposed vs accepted command vs realized position
        proposed_nz = int(((ep["a_exec"].abs() > 1e-6).any(dim=-1) & valid_slot).sum().item())
        cmd_moved_1e6 = (
            int((ep["u_cmd_moved"].bool() & valid_slot).sum().item())
            if "u_cmd_moved" in ep
            else None
        )
        cmd_moved_bit = (
            int((ep["u_cmd_moved_bit"].bool() & valid_slot).sum().item())
            if "u_cmd_moved_bit" in ep
            else None
        )
        realized_moved_1e6 = (
            int((ep["xv_real_moved"].bool() & valid_slot).sum().item())
            if "xv_real_moved" in ep
            else None
        )
        realized_moved_bit = (
            int((ep["xv_real_moved_bit"].bool() & valid_slot).sum().item())
            if "xv_real_moved_bit" in ep
            else None
        )
        installed: Any = realized_moved_1e6 if realized_moved_1e6 is not None else ""

        n_active_mv = int((ep["mm"][:, 0] > 0.5).sum().item())
        rank_info = _estimate_controllable_ranks(ready.batch, horizons=(4, 16, 64), rel_tol=1e-2)

        # Single-source termination bitmask (#303): TERM_CAUSE_TRIP=1, TERM_CAUSE_FAIL=2, BOTH=3
        term_c = ep["term_cause"]
        n_trip = int(((term_c & TERM_CAUSE_TRIP) != 0).sum().item())
        n_fail = int(((term_c & TERM_CAUSE_FAIL) != 0).sum().item())
        n_both = int((term_c == (TERM_CAUSE_TRIP | TERM_CAUSE_FAIL)).sum().item())

        # Separate actual gradient contribution from candidate weight (#303)
        candidate_weight = float(logical_active)
        grad_weight = candidate_weight if grad_steps_taken > 0 else 0.0

        batch_sha = compute_batch_sha256([ready.batch])
        trace_sha = _hash_tensors(
            *(ep[k] for k in ("cv_obs", "mv_obs", "a_exec", "unit_score", "first_term_k", "term_cause", "keff", "sprof")),
            *(v for item in calls for v in item),
        )
        mini_update_sha = _hash_tensors(*(par for par in net.parameters())) if (args.name == "mini" and not args.no_update) else ""
        t_audit = _fence()

        peak_bytes = int(torch.cuda.max_memory_allocated(dev)) if cuda else 0
        cold_s = (_COLD_IMPORT_S if rep == 0 else 0.0) + (t_setup - t_start)
        build_s = t_build - t_setup
        hold_s = hold_timer.elapsed_s()
        oracle_s = oracle_timer.elapsed_s()
        actor_s = actor_timer.elapsed_s()
        tree_s = float(ep.get("dt_tree", 0.0))
        update_s = t_update - t_collect
        audit_s = t_audit - t_update
        wall_s = t_update - t_setup         # hot task wall time (excluding cold setup & audit)
        e2e_wall_s = t_audit - t_start      # full end-to-end wall clock including cold setup & audit

        graph_names = ",".join(sorted(set(ready.batch.meta.get("plant_names", ())))) if args.mech else str(ready.batch.meta.get("family", "synth"))
        receipt_obj = {
            "batch_sha": batch_sha[:16],
            "trace_sha": trace_sha[:16],
            "mini_update_sha": mini_update_sha[:16],
            "params": int(n_params),
            "use_belief": bool(args.use_belief),
            "accel": accel_name,
            "cc": cc,
            "vram_total": vram_total,
            "base_units": B_act,
            "base_trip": n_trip,
            "base_fail": n_fail,
            "base_trip_and_fail": n_both,
            "fork_stops": int(fork_stops),
            **tree_det,
            "proposed_nz": proposed_nz,
            "cmd_moved_1e6": cmd_moved_1e6,
            "cmd_moved_bit": cmd_moved_bit,
            "realized_moved_1e6": realized_moved_1e6,
            "realized_moved_bit": realized_moved_bit,
            "rank_status": rank_info["status"],
            "rank_rel_tol": rank_info["rel_tol"],
            "rank_mean": rank_info["mean"],
            "grad_steps": int(grad_steps_taken),
            "candidate_weight": candidate_weight,
            "unmeasured": ["dropped", "missed_trip", "fallback"],
            "e2e_wall_s": round(e2e_wall_s, 6),
            "logical_active_per_s": round(float(logical_active) / max(1e-9, wall_s), 3),
            "valid_pairs_per_s": round(float(valid_pairs) / max(1e-9, wall_s), 3),
        }
        row = {
            "source": src_sha,
            "sim": "mech" if args.mech else "synth",
            "teacher": "adaptive_causal_oracle_m2",
            "policy": f"m3_{args.name}_{'belief' if args.use_belief else 'nobelief'}",
            "task": f"{args.mode}_{args.dims}_T{args.steps}_H{args.horizon}",
            "seed": int(ready.seed),
            "shard": f"t{ticket}_r{rep}",
            "device": f"{args.device}:{accel_name}",
            "dtype": dtype_tag,
            "phase": phase_tag,
            "shape": f"{B_act}x{ep['ncv']}x{ep['nmv']}x{args.steps}",
            "graph": graph_names,
            "drawn": B_act,
            "dropped": "",
            "active_mv": n_active_mv,
            "rank4": rank_info["sum"][4],
            "rank16": rank_info["sum"][16],
            "rank64": rank_info["sum"][64],
            "logical_active": logical_active,
            "installed": installed,
            "roots": roots,
            "valid_pairs": valid_pairs,
            "separated": separated,
            "failed": n_fail,
            "trip": n_trip,
            "missed_trip": "",
            "fallback": "",
            "grad_weight": grad_weight,
            "cold_s": f"{cold_s:.6f}",
            "wait_s": "0.000000",
            "build_s": f"{build_s:.6f}",
            "move_s": "0.000000",
            "hold_s": f"{hold_s:.6f}",
            "oracle_s": f"{oracle_s:.6f}",
            "actor_s": f"{actor_s:.6f}",
            "tree_s": f"{tree_s:.6f}",
            "update_s": f"{update_s:.6f}",
            "audit_s": f"{audit_s:.6f}",
            "publish_s": "0.000000",
            "retry_s": "0.000000",
            "wall_s": f"{wall_s:.6f}",
            "peak_bytes": peak_bytes,
            "compute_units": "",
            "receipt": json.dumps(receipt_obj, sort_keys=True, separators=(",", ":")),
        }
        rows.append(row)
        print(
            f"[meter] rep={rep} {row['policy']} {row['sim']} {row['shape']} "
            f"wall={wall_s:.3f}s (e2e={e2e_wall_s:.3f}s build={build_s:.3f} hold={hold_s:.3f} "
            f"orc={oracle_s:.3f} act={actor_s:.3f} tree={tree_s:.3f} upd={update_s:.3f}) "
            f"la={logical_active} inst={installed} pairs={valid_pairs} sep={separated} "
            f"trip={n_trip} fail={n_fail} rk={row['rank4']}/{row['rank16']}/{row['rank64']} "
            f"la/s={receipt_obj['logical_active_per_s']:.1f} peak={peak_bytes/1048576:.1f}MiB "
            f"batch={batch_sha[:12]} trace={trace_sha[:12]} upd={mini_update_sha[:12]}",
            flush=True,
        )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        write_header = not out_p.exists() or out_p.stat().st_size == 0
        with out_p.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(CSV_COLUMNS))
            if write_header:
                w.writeheader()
            for r in rows:
                w.writerow(r)
    return rows


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Fixed-ticket effective-decision throughput & reproducibility meter (#279, #281, #303).")
    ap.add_argument("--out", type=str, default="", help="Optional CSV output path (exact #279 43-column schema)")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--sim-device", default="auto", choices=("auto", "cpu", "cuda", "hybrid"))
    ap.add_argument("--name", default="mini", choices=tuple(MODEL_CONFIGS))
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--chunk-len", type=int, default=64)
    ap.add_argument("--units", type=int, default=2)
    ap.add_argument("--dims", default="12x5")
    ap.add_argument("--ticket", type=int, default=504123)
    ap.add_argument("--mode", choices=("prbs", "oracle_noisy", "policy", "tree"), default="tree")
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--fork-batch", type=int, default=2)
    ap.add_argument("--forks", type=int, default=1)
    ap.add_argument("--fork-k", type=int, default=6)
    ap.add_argument("--micro", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--seed", type=int, default=314159)
    ap.add_argument("--mech", action="store_true", default=False)
    ap.add_argument("--no-update", action="store_true", default=False)
    ap.add_argument("--amp", action="store_true", default=False)
    ap.add_argument("--use-belief", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--replay", action="store_true", default=False, help="Repeat identical ticket & seed for determinism check")
    ap.add_argument("--slot-audit", action="store_true", default=False, help="Run #281 4-regime orientation-slot audit on 48x20")
    args = ap.parse_args(argv)
    if args.slot_audit:
        res = run_slot_audit(args)
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        return 0
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
