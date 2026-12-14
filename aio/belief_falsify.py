"""Falsifiable online-identification & counterfactual history evaluation harness (#277).

Implements:
  1. `verify_toy_ab_bounds()`: exact rational (`fractions.Fraction`) verifier of the two exhaustive
     Toy A/B tasks defining informed vs uninformed vs swapped-history vs self-purchased-probe vs
     continuation-dependent optimal move bounds (`0.5125 / 1.0 / 4.8875 / 0.7125 / 1.3125 / 4.41875 / 5.0`).
  2. `build_counterfactual_plant_pair()`: constructs matched continuous MIMO H-Flash twin batches
     `(batch_a, batch_b)` with IDENTICAL public graph, gain sign, steady-state DC gain, targets,
     limits, and initial physical point, differing ONLY in hidden transient dynamics (fast
     minimum-phase lead vs non-minimum-phase inverse response + deadtime).
  3. `build_collinear_actuator_pair()`: constructs matched twin batches where two MVs share
     identical common-mode steady-state & transient effect (`K0 + K1` identical, same signs) while
     differing in differential authority (`(K0, K1) = (1.6k, 0.4k)` vs `(0.4k, 1.6k)`), proving
     that co-moving history is indistinguishable while orthogonal excitation identifies them.
  4. `run_five_way_belief_falsification()`: runs the 5-way counterfactual ablation
     (`real`, `swapped`, `cleared`, `static`, `frozen`) on identical takeover state & current public
     observation, reporting full-order `J`, worst-10% tail, actual stroke, trips/recovery, per-step
     p50/p99 latency, per-unit belief memory bytes, and the strict falsification gate
     `J_real < min(J_swapped, J_cleared)`.
"""
from __future__ import annotations

import copy
import math
import time
from fractions import Fraction
from typing import Any, Callable, Optional

import numpy as np
import torch

import hflash
from hflash.bench.runner import _normalize_action
from hflash.core.types import ProcessBatch, SimState
from hflash.plants.prior import derive as _derive_zoh_modes


def verify_toy_ab_bounds() -> dict[str, Any]:
    """Exact rational verification of #277 Toy A/B & continuation-ambiguity bounds."""
    F = Fraction
    actions = tuple(F(x) for x in ("-1", "-0.25", "0", "0.25", "1"))

    def y(kind: int, u: Fraction, old: Fraction) -> Fraction:
        return u if kind == 0 else (-u + 2 * old)

    def J(kind: int, u: Fraction, next_u: Fraction = F(0), r: Fraction = F(0)) -> Fraction:
        return (
            (y(kind, u, F(0)) - 1) ** 2
            + (y(kind, next_u, u) - r) ** 2
            + F(1, 10) * (u ** 2 + (next_u - u) ** 2 + next_u ** 2)
        )

    def _solve_pair(cost_fn: Callable[[int, Fraction], Fraction]) -> dict[str, Any]:
        best = [min(actions, key=lambda u: cost_fn(i, u)) for i in (0, 1)]
        informed = (cost_fn(0, best[0]) + cost_fn(1, best[1])) / 2
        swapped = (cost_fn(0, best[1]) + cost_fn(1, best[0])) / 2
        shared_cost, shared_u = min(((cost_fn(0, u) + cost_fn(1, u)) / 2, u) for u in actions)
        return {
            "best_u": [float(b) for b in best],
            "informed": float(informed),
            "shared_u": float(shared_u),
            "uninformed": float(shared_cost),
            "swapped": float(swapped),
            "informed_frac": informed,
            "uninformed_frac": shared_cost,
            "swapped_frac": swapped,
        }

    plant_ab = _solve_pair(lambda i, u: J(i, u))
    cont_ab = _solve_pair(lambda i, u: J(0, u, F(0) if i == 0 else u, F(-2)))

    probe_totals: dict[str, dict[str, Any]] = {}
    for p in (F(1, 4), F(1, 2)):
        probe_costs = []
        for i in (0, 1):
            seq = [F(0), p, F(0), F(0), F(0)]
            ys = [y(i, u, prev) for prev, u in zip(seq, seq[1:])]
            assert ys[-2:] == [F(0), F(0)], f"Probe did not settle last two obs to zero for plant {i}"
            probe_costs.append(sum(v * v for v in ys) + F(1, 5) * p * p)
        total = plant_ab["informed_frac"] + (probe_costs[0] + probe_costs[1]) / 2
        probe_totals[f"{float(p):.2f}"] = {
            "probe_costs": [float(c) for c in probe_costs],
            "total": float(total),
            "total_frac": total,
        }

    # Exact assertions against #277 specification
    assert plant_ab["informed_frac"] == F(41, 80)       # 0.5125
    assert plant_ab["uninformed_frac"] == F(1, 1)       # 1.0
    assert plant_ab["swapped_frac"] == F(391, 80)       # 4.8875
    assert probe_totals["0.25"]["total_frac"] == F(57, 80)   # 0.7125
    assert probe_totals["0.50"]["total_frac"] == F(105, 80)  # 1.3125
    assert cont_ab["informed_frac"] == F(707, 160)      # 4.41875
    assert cont_ab["uninformed_frac"] == F(5, 1)        # 5.0
    assert cont_ab["best_u"][0] * cont_ab["best_u"][1] < 0.0  # opposite optimal first moves!

    return {
        "plant_ab": {k: v for k, v in plant_ab.items() if not k.endswith("_frac")},
        "probes": {p: {k: v for k, v in d.items() if not k.endswith("_frac")} for p, d in probe_totals.items()},
        "continuation_ab": {k: v for k, v in cont_ab.items() if not k.endswith("_frac")},
    }


def _clone_batch_with_P(base: ProcessBatch, P_new: torch.Tensor) -> ProcessBatch:
    return ProcessBatch(
        n=base.n,
        dims=(base.ncv, base.nmv, base.nd, base.nq),
        lay=dict(base.lay),
        tlay=dict(base.tlay),
        P=P_new.clone(),
        T=base.T.clone(),
        seg_k=base.seg_k.clone(),
        c={k: v.clone() for k, v in base.c.items()},
        start={k: v.clone() for k, v in base.start.items()},
        kinds=base.kinds.clone(),
        ramp=base.ramp.clone(),
        hold_k=base.hold_k.clone(),
        k_first=base.k_first.clone(),
        settled_k=base.settled_k.clone(),
        tgt_ramp=(base.tgt_ramp.clone() if base.tgt_ramp is not None else None),
        s0=base.s0,
        dmax=base.dmax,
        seed=base.seed,
        mech_groups=list(base.mech_groups),
        faults=base.faults,
        cap=base.cap,
        row_perm=(base.row_perm.clone() if base.row_perm is not None else None),
        mv_perm=(base.mv_perm.clone() if base.mv_perm is not None else None),
        blind=base.blind,
        row_names=base.row_names,
        mv_names=base.mv_names,
        family_id=(base.family_id.clone() if base.family_id is not None else None),
        meta=copy.deepcopy(base.meta),
    )


def _set_P_field(P: torch.Tensor, lay: dict[str, tuple[int, int, tuple[int, ...]]], name: str, val: torch.Tensor) -> None:
    s0, s1, shape = lay[name]
    P[:, :, s0:s1] = val.reshape(P.shape[0], P.shape[1], s1 - s0).to(device=P.device, dtype=P.dtype)


def _get_P_field(P: torch.Tensor, lay: dict[str, tuple[int, int, tuple[int, ...]]], name: str) -> torch.Tensor:
    s0, s1, shape = lay[name]
    return P[:, :, s0:s1].reshape(P.shape[0], P.shape[1], *shape)


def _zero_disturbances_and_noise(batch: ProcessBatch) -> ProcessBatch:
    """Zero exogenous disturbances & sensor noise so counterfactual pairs match exactly on quiet prefix."""
    c_new = {k: v.clone() for k, v in batch.c.items()}
    for k in ("ou_s", "per_amp", "pulse_amp", "od_s", "nw", "cn_s", "spike", "bad", "quant"):
        if k in c_new:
            c_new[k].zero_()
    if "an_T" in c_new:
        c_new["an_T"].zero_()
    if "an_ph" in c_new:
        c_new["an_ph"].zero_()
    if "integ" in c_new:
        c_new["integ"].zero_()
    if "nlag" in c_new:
        c_new["nlag"].zero_()
    if "as" in c_new:
        c_new["as"].zero_()
    P_new = batch.P.clone()
    if "dlev" in batch.lay:
        s0, s1, _ = batch.lay["dlev"]
        P_new[:, :, s0:s1].zero_()
    out = _clone_batch_with_P(batch, P_new)
    out.c = c_new
    return out


def build_counterfactual_plant_pair(
    *,
    n_units: int = 4,
    dims: tuple[int, int, int, int] = (4, 2, 1, 0),
    seed: int = 27701,
    device: torch.device | str = "cpu",
    zero_noise: bool = True,
) -> tuple[ProcessBatch, ProcessBatch]:
    """Build matched MIMO twin batches `(batch_fast_minphase, batch_inv_rhp_delay)` with IDENTICAL
    public graph, gain sign, steady-state DC gain `K`, targets, limits, and starting state, differing
    ONLY in hidden transient dynamics (fast minimum-phase vs non-minimum-phase inverse response + delay).
    """
    dev = torch.device(device)
    base = hflash.build(
        n=n_units,
        dims=dims,
        family="standard_v2",
        seed=seed,
        device=dev,
        faults=0.0,
    )
    if zero_noise:
        base = _zero_disturbances_and_noise(base)

    # Zero nonlinear output warp so steady-state & quiet settle points match tightly
    P_a = base.P.clone()
    P_b = base.P.clone()
    for P_cur, beta_val, dead_val in ((P_a, 1.5, 0.0), (P_b, -6.5, 3.0)):
        K = _get_P_field(P_cur, base.lay, "K")
        ncv_d, nu_d = K.shape[-2], K.shape[-1]
        shp = (base.n, P_cur.shape[1], ncv_d, nu_d)
        p_dict = {
            "p1r": torch.full(shp, -0.55, device=dev, dtype=P_cur.dtype),
            "p1i": torch.zeros(shp, device=dev, dtype=P_cur.dtype),
            "p2r": torch.full(shp, -0.24, device=dev, dtype=P_cur.dtype),
            "p2i": torch.zeros(shp, device=dev, dtype=P_cur.dtype),
            "beta": torch.full(shp, float(beta_val), device=dev, dtype=P_cur.dtype),
            "first": torch.zeros(shp, device=dev, dtype=P_cur.dtype),
        }
        _derive_zoh_modes(p_dict)
        for fk in ("p1r", "p1i", "p2r", "p2i", "c0r", "c0i", "c1r", "c1i"):
            _set_P_field(P_cur, base.lay, fk, p_dict[fk])
        dead_t = _get_P_field(P_cur, base.lay, "dead").clone()
        dead_t[..., : base.dims[1]] = float(dead_val)
        _set_P_field(P_cur, base.lay, "dead", dead_t)
        # Keep linear output curve (wa=1, wb=0, wc=0) and linear frictionless valve (gam=1, fs=0, fd=0)
        _set_P_field(P_cur, base.lay, "wa", torch.ones_like(_get_P_field(P_cur, base.lay, "wa")))
        _set_P_field(P_cur, base.lay, "wb", torch.zeros_like(_get_P_field(P_cur, base.lay, "wb")))
        _set_P_field(P_cur, base.lay, "wc", torch.zeros_like(_get_P_field(P_cur, base.lay, "wc")))
        _set_P_field(P_cur, base.lay, "fs", torch.zeros_like(_get_P_field(P_cur, base.lay, "fs")))
        _set_P_field(P_cur, base.lay, "fd", torch.zeros_like(_get_P_field(P_cur, base.lay, "fd")))
        _set_P_field(P_cur, base.lay, "gam", torch.ones_like(_get_P_field(P_cur, base.lay, "gam")))

    batch_a = _clone_batch_with_P(base, P_a)
    batch_b = _clone_batch_with_P(base, P_b)
    for b_cur in (batch_a, batch_b):
        for sk in ("u", "un"):
            if sk in b_cur.start and "ue" in b_cur.start:
                b_cur.start[sk] = b_cur.start["ue"].clone()
    return batch_a, batch_b


def build_collinear_actuator_pair(
    *,
    n_units: int = 2,
    dims: tuple[int, int, int, int] = (4, 2, 1, 0),
    seed: int = 27702,
    device: torch.device | str = "cpu",
) -> tuple[ProcessBatch, ProcessBatch]:
    """Build matched twin batches whose MV0 & MV1 have IDENTICAL common-mode response (`K0+K1` equal,
    identical poles/deadtime/signs) and OPPOSITE differential split (`(1.6k, 0.4k)` vs `(0.4k, 1.6k)`)."""
    assert dims[1] >= 2, "Collinear actuator pair requires at least 2 MVs"
    ba, _ = build_counterfactual_plant_pair(n_units=n_units, dims=dims, seed=seed, device=device, zero_noise=True)
    P_a = ba.P.clone()
    P_b = ba.P.clone()
    K_base = _get_P_field(P_a, ba.lay, "K").clone()
    # Equalize poles & deadtime across MV0 and MV1 so common-mode du0 == du1 gives IDENTICAL y(t) at every step!
    for fk in ("p1r", "p1i", "p2r", "p2i", "c0r", "c0i", "c1r", "c1i", "dead"):
        arr = _get_P_field(P_a, ba.lay, fk).clone()
        arr[..., 1] = arr[..., 0]
        _set_P_field(P_a, ba.lay, fk, arr)
        _set_P_field(P_b, ba.lay, fk, arr)
    k_avg = 0.5 * (K_base[..., 0].abs() + K_base[..., 1].abs()).clamp_min(0.4)
    sgn0 = torch.where(K_base[..., 0] < 0, -torch.ones_like(k_avg), torch.ones_like(k_avg))
    K_a = K_base.clone()
    K_b = K_base.clone()
    K_a[..., 0] = 1.6 * k_avg * sgn0
    K_a[..., 1] = 0.4 * k_avg * sgn0
    K_b[..., 0] = 0.4 * k_avg * sgn0
    K_b[..., 1] = 1.6 * k_avg * sgn0
    _set_P_field(P_a, ba.lay, "K", K_a)
    _set_P_field(P_b, ba.lay, "K", K_b)

    batch_a = _clone_batch_with_P(ba, P_a)
    batch_b = _clone_batch_with_P(ba, P_b)
    # Match start point (calm equilibrium), active mask, slew, valve lag, and limits between MV0 & MV1
    # so identical co-moving commands du0 == du1 execute identically and yield bit-identical y_A(t) == y_B(t)!
    for b_cur in (batch_a, batch_b):
        for sk in ("u", "un", "ue"):
            if sk in b_cur.start and b_cur.start[sk].shape[-1] >= 2:
                v0 = b_cur.start["ue"][..., 0].clone()
                b_cur.start[sk][..., 0] = v0
                b_cur.start[sk][..., 1] = v0
        if "mvm" in b_cur.c and b_cur.c["mvm"].shape[-1] >= 2:
            b_cur.c["mvm"][..., 0] = 1.0
            b_cur.c["mvm"][..., 1] = 1.0
        for ck in ("aa", "slew", "c_seat", "psign"):
            if ck in b_cur.c and b_cur.c[ck].shape[-1] >= 2:
                b_cur.c[ck][..., 1] = b_cur.c[ck][..., 0]
        if "link" in b_cur.c and b_cur.c["link"].shape[-1] >= 2:
            b_cur.c["link"][..., 1] = b_cur.c["link"][..., 0]
        for tk in ("ulo", "uhi"):
            s0, s1, _ = b_cur.tlay[tk]
            v = b_cur.T[:, :, s0:s1]
            v[..., 1] = v[..., 0]
    return batch_a, batch_b


@torch.no_grad()
def _warmup_controller_on_batch(
    batch: ProcessBatch,
    ctl: Any,
    *,
    probe_steps: int,
    settle_steps: int,
    probe_amp: float,
    static_zero: bool = False,
) -> tuple[SimState, dict[str, torch.Tensor]]:
    """Run a deterministic symmetric pulse + quiet settle prefix so takeover physical state matches."""
    ctl.reset(batch.public_spec())
    st = hflash.reset(batch)
    n, nmv = batch.n, batch.dims[1]
    half = max(1, probe_steps // 2)
    total_pre = probe_steps + settle_steps
    for k in range(total_pre):
        obs = hflash.observe(batch, st, k)
        _ = ctl.act(obs)  # feed history causally into controller without using its action during probe
        if static_zero or k >= probe_steps:
            a_cmd = torch.zeros((n, nmv), device=st.u.device, dtype=st.u.dtype)
        elif k < half:
            a_cmd = torch.full((n, nmv), float(probe_amp), device=st.u.device, dtype=st.u.dtype)
        else:
            a_cmd = torch.full((n, nmv), -float(probe_amp), device=st.u.device, dtype=st.u.dtype)
        st, _ = hflash.step(batch, st, a_cmd, k)
    return st, hflash.observe(batch, st, total_pre)


@torch.no_grad()
def _rollout_order_from_state(
    batch: ProcessBatch,
    st_init: SimState,
    ctl: Any,
    *,
    k_start: int,
    eval_steps: int,
) -> dict[str, Any]:
    """Execute full evaluation order starting from `st_init` at step `k_start`."""
    st = st_init.clone()
    n = batch.n
    dev = st.u.device
    losses = torch.zeros((eval_steps, n), device=dev, dtype=torch.float64)
    stroke = torch.zeros((n,), device=dev, dtype=torch.float64)
    tripped_any = torch.zeros((n,), device=dev, dtype=torch.bool)
    failed_any = torch.zeros((n,), device=dev, dtype=torch.bool)
    step_ms: list[float] = []
    first_action: Optional[torch.Tensor] = None

    for j in range(eval_steps):
        k = k_start + j
        obs = hflash.observe(batch, st, k)
        t0 = time.perf_counter()
        raw_act = ctl.act(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        act = _normalize_action(raw_act, batch.n, batch.nmv, dev, st.u.dtype)
        if first_action is None:
            first_action = act.detach().clone()
        u_prev = st.ua.clone()
        st, out = hflash.step(batch, st, act, k)
        stop = st.tripped | st.fail
        tripped_any |= st.tripped
        failed_any |= st.fail
        losses[j] = torch.where(stop, torch.full_like(out.loss, 500.0), out.loss).double()
        stroke += (st.ua - u_prev).abs().sum(dim=-1).double() * (~stop).double()

    per_unit_J = losses.mean(dim=0).cpu().numpy()
    k_worst = max(1, int(math.ceil(0.10 * n)))
    sorted_J = np.sort(per_unit_J)[::-1]
    belief_bytes = int(ctl.belief_memory_bytes()) if hasattr(ctl, "belief_memory_bytes") else 0
    return {
        "J_mean": float(np.mean(per_unit_J)),
        "J_worst10": float(np.mean(sorted_J[:k_worst])),
        "J_p90": float(np.percentile(per_unit_J, 90)),
        "per_unit_J": [round(float(x), 6) for x in per_unit_J.tolist()],
        "stroke_mean": float(stroke.mean().item()),
        "trip_rate": float(tripped_any.float().mean().item()),
        "fail_rate": float(failed_any.float().mean().item()),
        "latency_p50_ms": float(np.percentile(step_ms, 50)) if step_ms else 0.0,
        "latency_p99_ms": float(np.percentile(step_ms, 99)) if step_ms else 0.0,
        "belief_bytes_per_unit": float(belief_bytes) / float(max(1, n)),
        "first_action": first_action,
    }


@torch.no_grad()
def run_five_way_belief_falsification(
    make_controller: Callable[[], Any],
    batch_a: ProcessBatch,
    batch_b: ProcessBatch,
    *,
    probe_steps: int = 8,
    settle_steps: int = 44,
    eval_steps: int = 80,
    probe_amp: float = 0.25,
    swap_scope: str = "belief",
) -> dict[str, Any]:
    """Run the 5-way counterfactual history falsification ablation (`real`, `swapped`, `cleared`,
    `static`, `frozen`) on matched twin batches `(batch_a, batch_b)` (#277).

    `swap_scope`:
      - `'belief'`: swaps/clears/freezes ONLY `BeliefCacheM3` via `get_belief`/`set_belief`/
        `clear_belief`/`freeze_belief` (isolating `OnlineBeliefModuleM3` with identical encoder trunk!).
      - `'full'`: swaps/clears full recurrent controller state (`snapshot_state`/`restore_state`/`reset`),
        applicable to any stateful controller including frozen M.2 or M.3 without belief.
    """
    if swap_scope not in ("belief", "full"):
        raise ValueError(f"Unsupported swap_scope={swap_scope!r}; expected 'belief' or 'full'")
    k_takeover = int(probe_steps + settle_steps)

    # Warm up fresh controllers on A and B to capture authentic pre-takeover histories and plant states
    ctl_a_real = make_controller()
    ctl_b_real = make_controller()
    st_a, obs_a = _warmup_controller_on_batch(batch_a, ctl_a_real, probe_steps=probe_steps, settle_steps=settle_steps, probe_amp=probe_amp)
    st_b, obs_b = _warmup_controller_on_batch(batch_b, ctl_b_real, probe_steps=probe_steps, settle_steps=settle_steps, probe_amp=probe_amp)

    # Check takeover boundary similarity (last measurements & valve positions)
    takeover_y_diff = float((obs_a["cv_value"] - obs_b["cv_value"]).abs().max().item())
    takeover_u_diff = float((obs_a["mv_pos"] - obs_b["mv_pos"]).abs().max().item())

    # Capture belief / full snapshots for exact counterfactual injection
    has_belief_api = hasattr(ctl_a_real, "get_belief") and hasattr(ctl_a_real, "set_belief")
    if swap_scope == "belief" and not has_belief_api:
        raise TypeError("swap_scope='belief' requires controller with get_belief/set_belief/clear_belief/freeze_belief")

    snap_a_full = ctl_a_real.snapshot_state() if hasattr(ctl_a_real, "snapshot_state") else None
    snap_b_full = ctl_b_real.snapshot_state() if hasattr(ctl_b_real, "snapshot_state") else None
    belief_a = ctl_a_real.get_belief() if has_belief_api else None
    belief_b = ctl_b_real.get_belief() if has_belief_api else None

    modes_out: dict[str, dict[str, Any]] = {}
    first_acts: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _make_seeded(snap_own: Any, own_batch: ProcessBatch, mode: str, other_snap: Any, other_belief: Any) -> Any:
        c = make_controller()
        if mode == "static":
            _warmup_controller_on_batch(own_batch, c, probe_steps=probe_steps, settle_steps=settle_steps, probe_amp=0.0, static_zero=True)
            return c
        c.reset(own_batch.public_spec())
        if snap_own is not None and hasattr(c, "restore_state"):
            c.restore_state(snap_own)
        else:
            _warmup_controller_on_batch(own_batch, c, probe_steps=probe_steps, settle_steps=settle_steps, probe_amp=probe_amp)
        if mode == "real":
            return c
        if mode == "swapped":
            if swap_scope == "belief":
                c.set_belief(other_belief)
            elif other_snap is not None and hasattr(c, "restore_state"):
                c.restore_state(other_snap)
            else:
                raise RuntimeError("Controller lacks restore_state for swap_scope='full'")
            return c
        if mode == "cleared":
            if swap_scope == "belief":
                c.clear_belief()
            else:
                c.reset(own_batch.public_spec())
            return c
        if mode == "frozen":
            if hasattr(c, "freeze_belief"):
                c.freeze_belief(True)
            return c
        raise ValueError(f"Unknown mode {mode!r}")

    for mode in ("real", "swapped", "cleared", "static", "frozen"):
        c_a = _make_seeded(snap_a_full, batch_a, mode, snap_b_full, belief_b)
        c_b = _make_seeded(snap_b_full, batch_b, mode, snap_a_full, belief_a)
        res_a = _rollout_order_from_state(batch_a, st_a, c_a, k_start=k_takeover, eval_steps=eval_steps)
        res_b = _rollout_order_from_state(batch_b, st_b, c_b, k_start=k_takeover, eval_steps=eval_steps)
        fa, fb = res_a.pop("first_action"), res_b.pop("first_action")
        first_acts[mode] = (fa, fb)
        modes_out[mode] = {
            "J_mean": 0.5 * (res_a["J_mean"] + res_b["J_mean"]),
            "J_worst10": 0.5 * (res_a["J_worst10"] + res_b["J_worst10"]),
            "J_p90": 0.5 * (res_a["J_p90"] + res_b["J_p90"]),
            "stroke_mean": 0.5 * (res_a["stroke_mean"] + res_b["stroke_mean"]),
            "trip_rate": 0.5 * (res_a["trip_rate"] + res_b["trip_rate"]),
            "fail_rate": 0.5 * (res_a["fail_rate"] + res_b["fail_rate"]),
            "latency_p50_ms": 0.5 * (res_a["latency_p50_ms"] + res_b["latency_p50_ms"]),
            "latency_p99_ms": max(res_a["latency_p99_ms"], res_b["latency_p99_ms"]),
            "belief_bytes_per_unit": 0.5 * (res_a["belief_bytes_per_unit"] + res_b["belief_bytes_per_unit"]),
            "plant_a": res_a,
            "plant_b": res_b,
        }

    # Counterfactual action sensitivity at exact takeover step k_takeover
    swap_delta_a = float((first_acts["real"][0] - first_acts["swapped"][0]).abs().max().item())
    swap_delta_b = float((first_acts["real"][1] - first_acts["swapped"][1]).abs().max().item())
    clear_delta_a = float((first_acts["real"][0] - first_acts["cleared"][0]).abs().max().item())
    clear_delta_b = float((first_acts["real"][1] - first_acts["cleared"][1]).abs().max().item())

    j_real = modes_out["real"]["J_mean"]
    j_swap = modes_out["swapped"]["J_mean"]
    j_clear = modes_out["cleared"]["J_mean"]
    return {
        "swap_scope": swap_scope,
        "takeover_step": k_takeover,
        "takeover_y_max_diff": takeover_y_diff,
        "takeover_u_max_diff": takeover_u_diff,
        "max_takeover_action_delta_swap": max(swap_delta_a, swap_delta_b),
        "max_takeover_action_delta_clear": max(clear_delta_a, clear_delta_b),
        "modes": modes_out,
        "gates": {
            "history_beats_swapped": bool(j_real < j_swap),
            "history_beats_cleared": bool(j_real < j_clear),
            "falsification_passed": bool(j_real < min(j_swap, j_clear)),
        },
    }


__all__ = [
    "build_collinear_actuator_pair",
    "build_counterfactual_plant_pair",
    "run_five_way_belief_falsification",
    "verify_toy_ab_bounds",
]
