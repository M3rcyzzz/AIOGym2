"""Falsifiable online-identification & counterfactual history evaluation harness (#277, #333).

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
  5. `#333` MIMO Subspace-Mode Identifiability Harness:
     - `verify_mimo_subspace_bounds()`: exact rational verifier for `(H+, H-)` all-positive,
       diagonally dominant, identical-singular-value MIMO twins (`m in {4, 8, 12, 16, 20}`) whose
       rank-`(m-1)` blind history leaves `b` unidentifiable (`J_blind = 1/2`, `J_known = 1/4`,
       `J_wrong = 5/4`, paid probe total `117/320`).
     - `sample_subspace_mode_pair()` & `build_mimo_subspace_pair()`: whole-subspace-family train/eval
       splitter, random axis permutation & physical sign flip, shared causal H-Flash dynamics, and
       independent difficulty axes (`sensor_noise_std` vs `0.5/m` separation, `readback_known`,
       `analyzer_period`).
     - `audit_mimo_subspace_indep_exc()` & `run_mimo_subspace_falsification()`: reproduces the
       `indep_exc` boundary across 1x/dual slots and evaluates a controller's same weights across
       `info_real`, `info_swapped`, `info_cleared`, `blind`, `diag_only`, `rand_budget`, and
       `irrelevant_target` with decomposed value metrics and zero blind-world leakage.
"""
from __future__ import annotations

import copy
import hashlib
import math
import time
from fractions import Fraction
from itertools import product
from types import SimpleNamespace
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

import hflash
from hflash.bench.runner import _normalize_action
from hflash.core.types import ProcessBatch, SimState
from hflash.plants.prior import best_pairing as _best_pairing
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


# ---------------------------------------------------------------- #333 MIMO Subspace-Mode Identifiability Harness
def verify_mimo_subspace_bounds(dims: Sequence[int] = (4, 8, 12, 16, 20)) -> dict[int, dict[str, Any]]:
    """Exact rational (`fractions.Fraction`) verification of the #333 MIMO subspace-twin witness.

    For each `m` divisible by 4 (`m >= 4`), constructs:
      - `b = (1, 1, -1, -1) * (m // 4)`, `c = (1, -1, 1, -1) * (m // 4)`
      - `H+ = 2.5 J + 0.75 Q + 0.5 P`, `H- = 2.5 J + 0.75 Q - 0.5 P`
        where `J = 11^T / m`, `P = bb^T / m`, `Q = I - J - P`.
    Verifies strict positivity, strict diagonal dominance, symmetry, identical `H^T H`,
    rank-`(m-1)` blind subspace `b^perp`, exact single-order static costs
    (`J_blind = 1/2`, `J_known = 1/4`, `J_wrong = 5/4`), nominal-map zero-gradient trap,
    and single-step paid probe (`p = b/4`, price `37/320`, total `117/320 < 1/2`).
    """
    Q = Fraction

    def _dot(x: tuple[Fraction, ...], y: tuple[Fraction, ...]) -> Fraction:
        return sum((a * b for a, b in zip(x, y)), Q(0))

    def _add(x: tuple[Fraction, ...], y: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
        return tuple(a + b for a, b in zip(x, y))

    def _mul(t: Fraction | int, x: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
        return tuple(t * a for a in x)

    def _mv(A: tuple[tuple[Fraction, ...], ...], x: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
        return tuple(_dot(row, x) for row in A)

    def _mean(x: tuple[Fraction, ...]) -> Fraction:
        return sum(x, Q(0)) / Q(len(x))

    results: dict[int, dict[str, Any]] = {}
    for m in dims:
        if m < 4 or m % 4 != 0:
            raise ValueError(f"MIMO subspace witness requires m >= 4 divisible by 4, got {m}")
        b = tuple(Q(v) for v in ((1, 1, -1, -1) * (m // 4)))
        c = tuple(Q(v) for v in ((1, -1, 1, -1) * (m // 4)))
        ones = (Q(1),) * m
        zero = (Q(0),) * m

        def _make_H(sign: int) -> tuple[tuple[Fraction, ...], ...]:
            return tuple(
                tuple(
                    Q(3, 4) * int(i == j) + Q(7, 4 * m) + (sign * Q(1, 2) - Q(3, 4)) * a * z / m
                    for j, z in enumerate(b)
                )
                for i, a in enumerate(b)
            )

        G, R = _make_H(1), _make_H(-1)
        # Strict positivity and strict diagonal dominance in every row & column
        for A in (G, R):
            assert tuple(zip(*A)) == A, "H must be symmetric"
            for i, row in enumerate(A):
                assert min(row) > 0, "All entries of H must be strictly positive"
                assert row[i] > max(row[:i] + row[i + 1 :]), "Diagonal entry must strictly dominate row"
        # Exact difference H+ - H- = b b^T / m and identical Gram H^T H
        for i in range(m):
            for j in range(m):
                assert G[i][j] - R[i][j] == b[i] * b[j] / m
                g_gram = sum((G[k][i] * G[k][j] for k in range(m)), Q(0))
                r_gram = sum((R[k][i] * R[k][j] for k in range(m)), Q(0))
                assert g_gram == r_gram, "H+^T H+ must equal H-^T H- identically"

        # Exact eigen-actions on 1, c, b
        for A, s in ((G, 1), (R, -1)):
            assert _mv(A, ones) == _mul(Q(5, 2), ones)
            assert _mv(A, c) == _mul(Q(3, 4), c)
            assert _mv(A, b) == _mul(Q(s, 2), b)

        # m - 1 independent zero-information basis vectors in b^perp
        for j in range(1, m):
            xj = tuple(Q(int(k == j)) - Q(int(k == 0)) * b[0] * b[j] for k in range(m))
            assert _dot(xj, b) == 0 and _mv(G, xj) == _mv(R, xj)

        lam = Q(1, 4)

        def _cost(A: tuple[tuple[Fraction, ...], ...], x: tuple[Fraction, ...], r: tuple[Fraction, ...] = b) -> Fraction:
            err = _add(_mv(A, x), _mul(-1, r))
            return (_dot(err, err) + lam * _dot(x, x)) / (2 * m)

        for A, s in ((G, 1), (R, -1)):
            x_opt = _mul(s, b)
            assert _add(_mv(A, _add(_mv(A, x_opt), _mul(-1, b))), _mul(lam, x_opt)) == zero
            assert _cost(A, x_opt) == Q(1, 4)
            assert _cost(A, zero) == Q(1, 2)
            assert _cost(A, _mul(-1, x_opt)) == Q(5, 4)

        # Nominal-map zero-gradient trap along b: R^T G b + lam b = 0
        assert _add(_mv(R, _mv(G, b)), _mul(lam, b)) == zero

        # Single-step paid probe p = b / 4 + reset (distinguishable under +-1/16 sensor noise)
        p = _mul(Q(1, 4), b)
        probe_price = Q(37, 320)
        for A, s in ((G, 1), (R, -1)):
            assert min(s * a * y for a, y in zip(b, _mv(A, p))) > Q(1, 16)
            price = _cost(A, p, zero) + Q(2, 5) * _mean(tuple(abs(v) for v in p))
            assert price == probe_price
            assert _cost(A, _mul(s, b)) + price == Q(117, 320)

        if m == 4:
            grid_min = min((_cost(G, x) + _cost(R, x)) / 2 for x in product((Q(-1), Q(0), Q(1)), repeat=4))
            assert grid_min == Q(1, 2)

        # One-tick slew-limited reachable optimum on [-1/2, 1/2]^m from x = 0: x = +-b/2
        half_opt = _mul(Q(1, 2), b)
        assert _cost(G, half_opt) == Q(5, 16) and _cost(R, _mul(-1, half_opt)) == Q(5, 16)
        assert _cost(G, _mul(-1, half_opt)) == Q(13, 16) and _cost(R, half_opt) == Q(13, 16)

        results[m] = {
            "blind_rank": m - 1,
            "smallest_primary_margin": float(R[0][0] - max(R[0][1:])),
            "smallest_primary_margin_frac": R[0][0] - max(R[0][1:]),
            "J_blind": 0.5,
            "J_known": 0.25,
            "J_wrong": 1.25,
            "J_one_tick_slew05_known": float(Q(5, 16)),
            "J_one_tick_slew05_wrong": float(Q(13, 16)),
            "probe_price": float(probe_price),
            "J_paid": float(Q(117, 320)),
            "paid_margin": float(Q(1, 2) - Q(117, 320)),
            "separation_scale": 0.5 / float(m),
        }
    return results


def _balanced_walsh_candidates(m: int) -> list[tuple[int, ...]]:
    """Deterministic pool of distinct balanced {+1,-1}^m directions orthogonal to 1."""
    assert m >= 4 and m % 4 == 0
    # Build canonical 4-periodic Walsh modes + quarter-block permutations / higher-order modes
    base4 = [
        (1, 1, -1, -1),
        (1, -1, 1, -1),
        (1, -1, -1, 1),
    ]
    cands: list[tuple[int, ...]] = [pat * (m // 4) for pat in base4]
    if m >= 8:
        half = m // 2
        # Add block-modulated modes (each orthogonal to 1 and to many peers)
        block_signs = [(1,) * half + (-1,) * half]
        if m >= 12 and m % 4 == 0:
            q = m // 4
            block_signs.append((1,) * q + (-1,) * q + (1,) * q + (-1,) * q)
            block_signs.append((1,) * q + (-1,) * q + (-1,) * q + (1,) * q)
        for bs in block_signs:
            if bs not in cands and sum(bs) == 0:
                cands.append(bs)
            for pat in base4:
                rep = pat * (m // 4)
                prod_v = tuple(a * b for a, b in zip(bs, rep))
                if sum(prod_v) == 0 and prod_v not in cands:
                    cands.append(prod_v)
    return cands


SUBSPACE_MOTHER_STRUCTURES: tuple[str, ...] = (
    "single_mode",
    "dual_mode_asymmetric_gain",
    "one_way_cross_block",
)
SUBSPACE_TRAIN_STRUCTURES: tuple[str, ...] = ("single_mode", "dual_mode_asymmetric_gain")
SUBSPACE_EVAL_STRUCTURES: tuple[str, ...] = ("one_way_cross_block",)


def subspace_ticket_digest(
    spec: dict[str, Any] | None = None,
    *,
    H_pos: Optional[torch.Tensor] = None,
    H_neg: Optional[torch.Tensor] = None,
    b: Optional[torch.Tensor] = None,
    c: Optional[torch.Tensor] = None,
    blind_u: Optional[torch.Tensor] = None,
    info_u: Optional[torch.Tensor] = None,
) -> str:
    """Canonical SHA-256 hex digest of a realized MIMO subspace ticket (#336).

    Hashes the FINAL realized physical matrices `(H_pos, H_neg)`, target directions `(b, c)`,
    and timed identification histories `(blind_u, info_u)`, explicitly EXCLUDING random noise,
    `rand_u`, seeds, and pre-permutation indices so different random noise can never mask an
    identical underlying ticket.
    """
    if spec is not None:
        H_pos = spec["H_pos"]
        H_neg = spec["H_neg"]
        b = spec["b"]
        c = spec["c"]
        blind_u = spec["blind_u"]
        info_u = spec["info_u"]
    assert H_pos is not None and H_neg is not None and b is not None and c is not None
    assert blind_u is not None and info_u is not None
    h = hashlib.sha256()
    for name, arr in (
        ("H_pos", H_pos),
        ("H_neg", H_neg),
        ("b", b),
        ("c", c),
        ("blind_u", blind_u),
        ("info_u", info_u),
    ):
        t = arr.detach().to(device="cpu", dtype=torch.float64).contiguous()
        q = torch.round(t * 1e9).to(torch.int64).numpy()
        h.update(name.encode("ascii"))
        h.update(str(tuple(q.shape)).encode("ascii"))
        h.update(q.tobytes())
    return h.hexdigest()


def subspace_structure_signature(H_pos: torch.Tensor, H_neg: torch.Tensor) -> dict[str, Any]:
    """Permutation- and sign-flip-invariant structural signature of a twin pair `(H_pos, H_neg)` (#336).

    Because `D_s P H P^T D_s` is an orthogonal similarity transform for any permutation `P` and
    diagonal sign flip `D_s`, both the sorted singular values and the Frobenius asymmetry norm
    `||H - H^T||_F` are strictly invariant under axis relabeling and coordinate sign flips.
    """
    Hp = H_pos.detach().to(device="cpu", dtype=torch.float64)
    Hn = H_neg.detach().to(device="cpu", dtype=torch.float64)
    sv_p = tuple(round(float(v), 5) for v in torch.linalg.svdvals(Hp).tolist())
    sv_n = tuple(round(float(v), 5) for v in torch.linalg.svdvals(Hn).tolist())
    asym_p = round(float(torch.linalg.norm(Hp - Hp.T, ord="fro").item()), 5)
    asym_n = round(float(torch.linalg.norm(Hn - Hn.T, ord="fro").item()), 5)
    return {
        "singular_values_pos": sv_p,
        "singular_values_neg": sv_n,
        "asymmetry_fro_pos": asym_p,
        "asymmetry_fro_neg": asym_n,
        "signature_key": (sv_p, asym_p),
    }


def _build_mother_twins(
    b_perm: torch.Tensor,
    c_perm: torch.Tensor,
    structure: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct `(H_pos_raw, H_neg_raw)` in all-positive coordinate space for a given mother structure."""
    m = int(b_perm.shape[0])
    mf = float(m)
    P_b = torch.outer(b_perm, b_perm) / mf
    eye = torch.eye(m, dtype=torch.float64)
    S_base = 0.75 * eye + (1.75 / mf) - 0.75 * P_b
    if structure == "single_mode":
        return S_base + 0.5 * P_b, S_base - 0.5 * P_b
    d_perm = b_perm * c_perm  # orthogonal to 1, b_perm, and c_perm
    if structure == "dual_mode_asymmetric_gain":
        # Two unequal-gain orthogonal modes: extra 1.15 eigenmode along d_perm (invariant spectrum)
        P_d = torch.outer(d_perm, d_perm) / mf
        S = S_base + (1.15 - 0.75) * P_d
        return S + 0.5 * P_b, S - 0.5 * P_b
    if structure == "one_way_cross_block":
        # Asymmetric one-way cross-zone coupling d_perm -> c_perm (||H - H^T||_F = 0.30 * sqrt(2) > 0)
        # Since b_perm is orthogonal to both c_perm and d_perm, H+^T H+ == H-^T H- and H+- b == +-0.5 b hold exactly!
        A = 0.30 * torch.outer(c_perm, d_perm) / mf
        S = S_base + A
        return S + 0.5 * P_b, S - 0.5 * P_b
    raise ValueError(f"Unsupported mother structure={structure!r}; expected one of {SUBSPACE_MOTHER_STRUCTURES}")


def sample_subspace_mode_pair(
    m: int,
    *,
    split: str = "canonical",
    seed: int = 33301,
    permute_axes: bool = False,
    flip_signs: bool = False,
    structure: str = "auto",
) -> dict[str, Any]:
    """Sample orthogonal Rademacher directions `(b, c)`, twin gain matrices `(H+, H-)`, and
    matched rank-`(m-1)` histories (`blind_u`, `info_u`, `rand_u`) for #333 / #336.

    `structure`:
      - `'auto'` (default):
          - `split='canonical'` -> `'single_mode'` (exact #333 witness, `holdout_level='none'`).
          - `split='train'` -> draws from `('single_mode', 'dual_mode_asymmetric_gain')`
            (symmetric spectra) with even realized ticket-digest parity (`holdout_level='mother_structure'`).
          - `split='eval'` -> draws from `('one_way_cross_block',)` (asymmetric one-way cross-zone
            coupling, provably permutation- & sign-flip-inequivalent to train!) with odd realized
            ticket-digest parity (`holdout_level='mother_structure'`).
      - Explicit `'single_mode'`, `'dual_mode_asymmetric_gain'`, or `'one_way_cross_block'`:
          - Uses that exact mother structure. When `split in ('train', 'eval')`, enforces strict
            disjointness on the FINAL realized ticket digest `(H_pos, H_neg, b, c, blind_u, info_u)`
            via deterministic digest-parity partitioning (`holdout_level='ticket_only'`, honestly
            marking that both splits belong to the same permutation-orbit mother structure and are
            held out strictly against ticket reuse rather than cross-structure extrapolation).
    """
    if m < 4 or m % 4 != 0:
        raise ValueError(f"m must be >= 4 and divisible by 4, got {m}")
    if split not in ("canonical", "train", "eval"):
        raise ValueError(f"Unsupported split={split!r}; expected 'canonical', 'train', or 'eval'")
    if structure != "auto" and structure not in SUBSPACE_MOTHER_STRUCTURES:
        raise ValueError(f"Unsupported structure={structure!r}; expected 'auto' or one of {SUBSPACE_MOTHER_STRUCTURES}")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    if structure == "auto":
        if split == "canonical":
            resolved_structure = "single_mode"
            holdout_level = "none"
        elif split == "train":
            s_idx = int(torch.randint(0, len(SUBSPACE_TRAIN_STRUCTURES), (1,), generator=gen).item())
            resolved_structure = SUBSPACE_TRAIN_STRUCTURES[s_idx]
            holdout_level = "mother_structure"
        else:
            s_idx = int(torch.randint(0, len(SUBSPACE_EVAL_STRUCTURES), (1,), generator=gen).item())
            resolved_structure = SUBSPACE_EVAL_STRUCTURES[s_idx]
            holdout_level = "mother_structure"
    else:
        resolved_structure = structure
        holdout_level = "none" if split == "canonical" else "ticket_only"

    pool = _balanced_walsh_candidates(m)
    target_parity = 0 if split == "train" else 1

    def _draw_candidate() -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
        if split == "canonical":
            b_raw = torch.tensor([1.0, 1.0, -1.0, -1.0] * (m // 4), dtype=torch.float64)
            c_raw = torch.tensor([1.0, -1.0, 1.0, -1.0] * (m // 4), dtype=torch.float64)
            fam_idx = 0
        else:
            elig_b = [idx for idx in range(len(pool)) if (idx % 2 == target_parity)]
            if not elig_b:
                elig_b = list(range(len(pool)))
            pick_i = int(torch.randint(0, len(elig_b), (1,), generator=gen).item())
            fam_idx = elig_b[pick_i]
            b_raw = torch.tensor(pool[fam_idx], dtype=torch.float64)
            ortho_c = [
                idx for idx, vec in enumerate(pool)
                if idx != fam_idx and abs(sum(a * d for a, d in zip(pool[fam_idx], vec))) == 0
            ]
            if not ortho_c:
                raise RuntimeError(f"No orthogonal companion mode found for m={m}, family_index={fam_idx}")
            pick_c = int(torch.randint(0, len(ortho_c), (1,), generator=gen).item())
            c_raw = torch.tensor(pool[ortho_c[pick_c]], dtype=torch.float64)

        perm_c = torch.randperm(m, generator=gen) if permute_axes else torch.arange(m, dtype=torch.long)
        if flip_signs:
            sign_c = torch.where(
                torch.randint(0, 2, (m,), generator=gen, dtype=torch.long) == 0,
                torch.ones(m, dtype=torch.float64),
                -torch.ones(m, dtype=torch.float64),
            )
        else:
            sign_c = torch.ones(m, dtype=torch.float64)

        b_perm = b_raw[perm_c]
        c_perm = c_raw[perm_c]
        Hp_raw, Hn_raw = _build_mother_twins(b_perm, c_perm, resolved_structure)
        D = sign_c[:, None] * sign_c[None, :]
        Hp = Hp_raw * D
        Hn = Hn_raw * D
        b_fin = b_perm * sign_c
        c_fin = c_perm * sign_c

        x_fin = torch.zeros((m + 2, m), dtype=torch.float64)
        x_fin[1:m, 1:] = torch.eye(m - 1, dtype=torch.float64) * 0.25
        x_fin[1:m, 0] = -0.25 * b_fin[1:] * b_fin[0]
        z_fin = x_fin * (b_fin * c_fin)
        dig = subspace_ticket_digest(H_pos=Hp, H_neg=Hn, b=b_fin, c=c_fin, blind_u=x_fin, info_u=z_fin)
        return fam_idx, perm_c, sign_c, b_fin, c_fin, Hp, Hn, x_fin, z_fin, dig

    # Enforce strict final realized ticket-digest disjointness between train (even) and eval (odd)
    # whenever randomization is enabled or multiple candidates exist.
    chosen = _draw_candidate()
    if split in ("train", "eval"):
        max_attempts = 128 if (permute_axes or flip_signs) else 64
        for _ in range(max_attempts):
            if (int(chosen[-1][:8], 16) & 1) == target_parity:
                break
            chosen = _draw_candidate()
        else:
            # Deterministic fallback scan over eligible unpermuted pool pairs when permute_axes=False
            found = None
            if not permute_axes and not flip_signs:
                pref_order = [idx for idx in range(len(pool)) if (idx % 2 == target_parity)] + [
                    idx for idx in range(len(pool)) if (idx % 2 != target_parity)
                ]
                for fi in pref_order:
                    b_r = torch.tensor(pool[fi], dtype=torch.float64)
                    for ci, vec in enumerate(pool):
                        if ci == fi or abs(sum(a * d for a, d in zip(pool[fi], vec))) != 0:
                            continue
                        c_r = torch.tensor(vec, dtype=torch.float64)
                        Hp, Hn = _build_mother_twins(b_r, c_r, resolved_structure)
                        x_f = torch.zeros((m + 2, m), dtype=torch.float64)
                        x_f[1:m, 1:] = torch.eye(m - 1, dtype=torch.float64) * 0.25
                        x_f[1:m, 0] = -0.25 * b_r[1:] * b_r[0]
                        z_f = x_f * (b_r * c_r)
                        dig = subspace_ticket_digest(H_pos=Hp, H_neg=Hn, b=b_r, c=c_r, blind_u=x_f, info_u=z_f)
                        if (int(dig[:8], 16) & 1) == target_parity:
                            found = (
                                fi,
                                torch.arange(m, dtype=torch.long),
                                torch.ones(m, dtype=torch.float64),
                                b_r,
                                c_r,
                                Hp,
                                Hn,
                                x_f,
                                z_f,
                                dig,
                            )
                            break
                    if found is not None:
                        break
            if found is not None:
                chosen = found

    family_index, perm, sign, b, c, H_pos, H_neg, x, z, ticket_digest = chosen

    # Position-L2-energy-matched random-direction baseline (kept alongside exact-stroke rand_sign_u; #335)
    rand_u = torch.zeros((m + 2, m), dtype=torch.float64)
    raw_r = torch.randn((m - 1, m), generator=gen, dtype=torch.float64)
    step_norm = z[1:m].norm(dim=-1, keepdim=True).clamp_min(1e-9)
    raw_r = raw_r / raw_r.norm(dim=-1, keepdim=True).clamp_min(1e-9) * step_norm
    rand_u[1:m] = raw_r.clamp(-0.5, 0.5)

    # Exact per-step per-channel L1-stroke & L2-position-energy matched random-direction baseline (#335):
    # multiplying blind_u columns by a fixed random sign vector in {-1, +1}^m changes the joint subspace
    # direction while preserving |du_k| and ||u_k||_2 bit-for-bit at every step and channel.
    rand_sign = torch.where(
        torch.randint(0, 2, (m,), generator=gen, dtype=torch.long) == 0,
        torch.ones(m, dtype=torch.float64),
        -torch.ones(m, dtype=torch.float64),
    )
    rand_sign_u = x * rand_sign

    G_pair = torch.stack((H_pos, H_neg), dim=0)
    order = _best_pairing(G_pair.float(), torch.ones((2, m), dtype=torch.float32))
    same_default_rga = bool(torch.equal(order[0], order[1]))
    sig = subspace_structure_signature(H_pos, H_neg)

    return {
        "m": m,
        "split": split,
        "structure": resolved_structure,
        "holdout_level": holdout_level,
        "ticket_digest": ticket_digest,
        "structure_signature": sig,
        "family_index": family_index,
        "perm": perm,
        "sign": sign,
        "b": b,
        "c": c,
        "H_pos": H_pos,
        "H_neg": H_neg,
        "blind_u": x,
        "info_u": z,
        "rand_u": rand_u,
        "rand_sign": rand_sign,
        "rand_sign_u": rand_sign_u,
        "rga_order": order,
        "same_default_rga": same_default_rga,
        "separation_scale": 0.5 / float(m),
    }


def build_mimo_subspace_pair(
    *,
    m: int = 8,
    n_units: int = 2,
    seed: int = 33308,
    device: torch.device | str = "cpu",
    split: str = "canonical",
    permute_axes: bool = False,
    flip_signs: bool = False,
    structure: str = "auto",
    pole_r: float = 0.0,
    dead_steps: float = 0.0,
    sensor_noise_std: float = 0.0,
    analyzer_period: int = 0,
    readback_known: bool = True,
    order_target: str = "b",
) -> tuple[ProcessBatch, ProcessBatch, dict[str, Any]]:
    """Build matched real H-Flash MIMO twin batches `(batch_pos, batch_neg, meta)` for #333.

    Maps normalized `x in [-1, 1]^m` linearly onto H-Flash valve space `u = 0.5 + 0.5 * x in [0, 1]^m`
    with `K_phys = 2 * H±` and equilibrium `u_e = 0.5`, `bias = -K_phys @ u_e` so steady-state
    `y(u) = H± @ x` exactly, normalized `mv_pos == x`, and `mv_slew == 0.5`.
    Exposes explicit independent difficulty axes:
      - `pole_r` (0.0 for fast/near-static lag; negative in (-0.9, 0) for shared causal lag)
      - `dead_steps` (shared causal transport delay)
      - `sensor_noise_std` (reported alongside `noise_to_sep_ratio = sensor_noise_std / (0.5 / m)`)
      - `analyzer_period` (0 for fresh every step; >= 2 for slow-clock held analyzer)
      - `readback_known` (controls whether achieved valve readback is observed)
    """
    if order_target not in ("b", "c"):
        raise ValueError(f"Unsupported order_target={order_target!r}; expected 'b' or 'c'")
    dev = torch.device(device)
    spec = sample_subspace_mode_pair(
        m,
        split=split,
        seed=seed,
        permute_axes=permute_axes,
        flip_signs=flip_signs,
        structure=structure,
    )
    base = hflash.build(
        n=n_units,
        dims=(m, m, 1, 0),
        family="standard_v2",
        seed=seed,
        device=dev,
        faults=0.0,
    )
    base = _zero_disturbances_and_noise(base)

    # Configure uniform square tracked CVs & active MVs with zero nonlinearity/friction
    c_new = {k: v.clone() for k, v in base.c.items()}
    c_new["trk"].fill_(1.0)
    c_new["zon"].zero_()
    c_new["dvr"].zero_()
    c_new["mvm"].fill_(1.0)
    if "mvf" in c_new:
        c_new["mvf"].fill_(1.0)
    c_new["rowm"].fill_(1.0)
    if "mrow" in c_new:
        c_new["mrow"].zero_()
    if "curve_kind" in c_new:
        c_new["curve_kind"].zero_()
    if "warp" in c_new:
        c_new["warp"].zero_()
    if "kap" in c_new:
        c_new["kap"].zero_()
    c_new["aa"].zero_()  # aa=0 -> instantaneous valve tracking (ua = u, no valve lag)
    if "uact" in c_new:
        c_new["uact"].zero_()
        c_new["uact"][:, :m].fill_(1.0)
    if "dact" in c_new:
        c_new["dact"].zero_()
    c_new["slew"].fill_(0.25)  # 2 * 0.25 / 1.0 == 0.5 in normalized MV space
    c_new["c_seat"].zero_()
    c_new["link"] = torch.eye(m, device=dev, dtype=c_new["link"].dtype).unsqueeze(0).expand(n_units, -1, -1).clone()
    # Public diagonal gain sign (identical for H+ and H- since sign^2 == 1 -> diag(H+) > 0 and diag(H-) > 0!)
    c_new["psign"].fill_(1.0)
    c_new["nw"].fill_(float(sensor_noise_std))
    if analyzer_period > 1:
        c_new["an_T"].fill_(float(analyzer_period))
        c_new["an_ph"].zero_()
    c_new["dt"].fill_(1.0)
    if "bandf" in c_new:
        c_new["bandf"].fill_(1.0)
    if "sband" in c_new:
        c_new["sband"].fill_(1.0)

    # Task window: wide cv bounds [-10, 10], scale=1, mv box [0, 1], target = 0 during prefix (caller sets order target)
    T_new = base.T.clone()
    for tk, val in (
        ("ulo", 0.0),
        ("uhi", 1.0),
        ("lo", -10.0),
        ("hi", 10.0),
        ("plo", -10.0),
        ("phi", 10.0),
        ("alo", -10.0),
        ("ahi", 10.0),
        ("blo", -10.0),
        ("bhi", 10.0),
        ("scale", 1.0),
        ("cvw", 1.0),
        ("tgt", 0.0),
        ("rtgt", 0.0),
    ):
        if tk in base.tlay:
            s0, s1, _ = base.tlay[tk]
            T_new[:, :, s0:s1].fill_(val)

    # Shared causal dynamics across all (i, j) edges
    K_base = _get_P_field(base.P, base.lay, "K")
    ncv_d, nu_d = K_base.shape[-2], K_base.shape[-1]
    n_seg = base.P.shape[1]
    shp = (n_units, n_seg, ncv_d, nu_d)

    def _build_one(H_mat: torch.Tensor) -> ProcessBatch:
        P_cur = base.P.clone()
        K_cur = torch.zeros(shp, device=dev, dtype=P_cur.dtype)
        # K_phys = 2 * H so u = 0.5 + 0.5 * x yields K_phys @ (u - 0.5) = H @ x
        K_phys = (2.0 * H_mat).to(device=dev, dtype=P_cur.dtype)
        K_cur[..., :m, :m] = K_phys.view(1, 1, m, m)
        _set_P_field(P_cur, base.lay, "K", K_cur)

        # Exact first-order ZOH dynamics: sr(k+1) = exp(p1r) sr(k) + (1 - exp(p1r)) u(k), steady-state gain = 1.0
        # Static instantaneous mode uses p1r = -60.0 (exp(-60) == 0 in FP32 -> sr(k+1) == u(k)).
        p1_eff = float(pole_r) if pole_r < -1e-4 else -60.0
        for fk, fv in (
            ("p1r", p1_eff),
            ("p1i", 0.0),
            ("p2r", -60.0),
            ("p2i", 0.0),
            ("c0r", 1.0),
            ("c0i", 0.0),
            ("c1r", 0.0),
            ("c1i", 0.0),
        ):
            _set_P_field(P_cur, base.lay, fk, torch.full(shp, fv, device=dev, dtype=P_cur.dtype))

        dead_t = torch.zeros(shp, device=dev, dtype=P_cur.dtype)
        dead_t[..., :m] = float(dead_steps)
        _set_P_field(P_cur, base.lay, "dead", dead_t)
        _set_P_field(P_cur, base.lay, "wa", torch.zeros_like(_get_P_field(P_cur, base.lay, "wa")))
        _set_P_field(P_cur, base.lay, "wb", torch.zeros_like(_get_P_field(P_cur, base.lay, "wb")))
        _set_P_field(P_cur, base.lay, "wc", torch.zeros_like(_get_P_field(P_cur, base.lay, "wc")))
        _set_P_field(P_cur, base.lay, "fs", torch.zeros_like(_get_P_field(P_cur, base.lay, "fs")))
        _set_P_field(P_cur, base.lay, "fd", torch.zeros_like(_get_P_field(P_cur, base.lay, "fd")))
        _set_P_field(P_cur, base.lay, "gam", torch.ones_like(_get_P_field(P_cur, base.lay, "gam")))
        if "tlag" in base.lay:
            _set_P_field(P_cur, base.lay, "tlag", torch.zeros_like(_get_P_field(P_cur, base.lay, "tlag")))
        # Bias cancels equilibrium K_phys @ (0.5 * 1) so y(u=0.5) == 0 exactly
        eq_bias = -(K_phys @ torch.full((m,), 0.5, device=dev, dtype=P_cur.dtype))
        _set_P_field(P_cur, base.lay, "bias", eq_bias.view(1, 1, m).expand(n_units, n_seg, m).clone())

        out = _clone_batch_with_P(base, P_cur)
        out.row_perm = None
        out.mv_perm = None
        out.c = {k: v.clone() for k, v in c_new.items()}
        out.c["bias"] = eq_bias.view(1, m).expand(n_units, m).clone()
        out.T = T_new.clone()
        for sk in ("u", "un", "ue"):
            if sk in out.start:
                out.start[sk] = torch.full((n_units, m), 0.5, device=dev, dtype=P_cur.dtype)
        for sk in ("v", "tgt"):
            if sk in out.start:
                out.start[sk] = torch.zeros((n_units, m), device=dev, dtype=P_cur.dtype)
        return out

    batch_pos = _build_one(spec["H_pos"])
    batch_neg = _build_one(spec["H_neg"])
    sep_scale = float(spec["separation_scale"])
    meta = dict(spec)
    meta.update(
        {
            "pole_r": float(pole_r),
            "dead_steps": float(dead_steps),
            "sensor_noise_std": float(sensor_noise_std),
            "noise_to_sep_ratio": float(sensor_noise_std) / max(sep_scale, 1e-12),
            "analyzer_period": int(analyzer_period),
            "readback_known": bool(readback_known),
            "order_target": order_target,
        }
    )
    return batch_pos, batch_neg, meta


@torch.no_grad()
def audit_mimo_subspace_indep_exc(
    dims: Sequence[int] = (4, 8, 12, 16, 20),
    *,
    seed: int = 27702,
    device: torch.device | str = "cpu",
) -> list[dict[str, Any]]:
    """Reproduce the #333 `indep_exc` boundary audit across `dims` in both 1x and dual-slot modes."""
    from aio.m3_net import AIOM3Controller, AIOM3Net

    dev = torch.device(device)
    rows: list[dict[str, Any]] = []
    for m in dims:
        spec = sample_subspace_mode_pair(m, split="canonical", seed=seed)
        G = torch.stack((spec["H_pos"], spec["H_neg"]), dim=0)
        x = spec["blind_u"]
        z = spec["info_u"]
        rank_x = int(torch.linalg.matrix_rank(x).item())
        rank_z = int(torch.linalg.matrix_rank(z).item())
        u = torch.stack((x, x, z, z), dim=0)
        y = (u @ G.repeat(2, 1, 1)).to(device=dev, dtype=torch.float32)
        u_f = u.to(device=dev, dtype=torch.float32)
        blind_resp_gap = float((y[0] - y[1]).abs().max().item())
        info_resp_gap = float((y[2] - y[3]).abs().max().item())

        gaps: list[float] = []
        for dual in (False, True):
            torch.manual_seed(int(seed))
            net = AIOM3Net(
                d=48,
                n_layers=2,
                n_heads=4,
                d_pair=16,
                n_plan_iters=2,
                window=32,
                lags=(1, 2, 4, 8),
                max_lag=8,
                use_belief=True,
            ).to(dev).eval()
            ctl = AIOM3Controller(net, device=dev, amp=False, physical_slots=dual)
            ctl.reset(SimpleNamespace(units="normalized"))
            one = torch.ones((4, m), device=dev, dtype=torch.float32)
            zero = torch.zeros_like(one)
            eye = torch.eye(m, device=dev, dtype=torch.float32).expand(4, -1, -1)
            scores = []
            for k in range(m + 2):
                p = max(0, k - 1)
                a, ap = u_f[:, k], u_f[:, p]
                obs = {
                    "cv_value": y[:, k],
                    "cv_prev": y[:, p],
                    "cv_target": zero,
                    "cv_prev_target": zero,
                    "cv_lo": -10.0 * one,
                    "cv_hi": 10.0 * one,
                    "cv_band": one,
                    "cv_tol": one,
                    "cv_mask": one,
                    "cv_is_tracked": one,
                    "cv_is_zone": zero,
                    "cv_is_dv": zero,
                    "cv_known": one,
                    "cv_age": zero,
                    "cv_priority": one,
                    "dt": torch.ones((4,), device=dev, dtype=torch.float32),
                    "mv_pos": a,
                    "mv_prev_pos": ap,
                    "mv_lo": -one,
                    "mv_hi": one,
                    "mv_slew": 0.5 * one,
                    "mv_slew_nom": 0.5 * one,
                    "mv_achieved": a,
                    "mv_prev_achieved": ap,
                    "mv_ach_known": one,
                    "mv_confirmed": one,
                    "mv_sat": zero,
                    "mv_mask": one,
                    "pairing": eye,
                    "gain_sign": one,
                }
                _ = ctl.act(obs)
                scores.append(net._last_belief_indep_exc.clone())
            indep = torch.stack(scores, dim=0)
            gap = float((indep - indep[:, :1]).abs().max().item())
            gaps.append(gap)

        rows.append(
            {
                "m": m,
                "same_default_rga": bool(spec["same_default_rga"]),
                "rank_blind": rank_x,
                "rank_info": rank_z,
                "blind_response_gap": blind_resp_gap,
                "info_response_gap": info_resp_gap,
                "indep_exc_gap_1x": gaps[0],
                "indep_exc_gap_dual": gaps[1],
            }
        )
    return rows


def _mimo_subspace_static_cost(H_pair: torch.Tensor, x_pair: torch.Tensor, r_vec: torch.Tensor) -> torch.Tensor:
    """Exact #333 static single-order cost `J(H, x; r) = (||Hx - r||^2 + 0.25 ||x||^2) / (2m)`."""
    m = H_pair.shape[-1]
    err = torch.einsum("bij,bj->bi", H_pair.double(), x_pair.double()) - r_vec.double()[None, :]
    return ((err * err).sum(dim=-1) + 0.25 * (x_pair.double() * x_pair.double()).sum(dim=-1)) / (2.0 * float(m))


@torch.no_grad()
def run_mimo_subspace_falsification(
    make_controller: Callable[[], Any],
    *,
    m: int = 8,
    split: str = "canonical",
    seed: int = 33308,
    permute_axes: bool = False,
    flip_signs: bool = False,
    structure: str = "auto",
    sensor_noise_std: float = 0.0,
    readback_known: bool = True,
    analyzer_period: int = 0,
    device: torch.device | str = "cpu",
    swap_scope: str = "belief",
    action_mode: str = "one_tick_slew",
    mv_slew_limit: float = 0.5,
    prefix_slew_policy: str = "scale",
) -> dict[str, Any]:
    """Evaluate one controller (same weights) across all #333/#335 MIMO subspace-identifiability modes:
      - `info_real`: informative rank-`(m-1)` history `z`, true responses, target `b`
      - `info_swapped`: informative history `z`, swapped responses / belief (`H+ <-> H-`), target `b`
      - `info_cleared`: informative history `z`, cleared belief / state at takeover, target `b`
      - `blind`: unidentifiable rank-`(m-1)` history `x` (`x @ b == 0`), target `b`
        (guarantees zero leakage: `blind_world_action_diff == 0.0` when `sensor_noise_std == 0`)
      - `diag_only`: diagonal-only / per-loop feedback history (`y_i = H_ii * z_i`, no cross-MV coupling)
      - `rand_budget`: position-L2-energy-matched random-direction history (scaled to obey `mv_slew`)
      - `rand_stroke_matched`: exact per-step per-channel L1-stroke & L2-energy matched random-direction
        history (`blind_u * rand_sign`, identical `|du|` and `||u||_2` at every step & channel!)
      - `irrelevant_target_info` & `irrelevant_target_blind`: target `c` in `b^perp` (zero value of `b`-info)

    Prefix realizability (`prefix_slew_policy`, #335):
      - `'scale'` (default): when `mv_slew_limit < 0.5`, uniformly scales all prefixes by
        `alpha = mv_slew_limit / 0.5`, recomputes measurements `y = H @ (alpha * u)` from the
        realized commands, and updates `separation_scale` & `noise_to_sep_ratio` accordingly.
      - `'reject'`: raises `ValueError` if `mv_slew_limit < 0.5` cannot realize the canonical prefix.
      - `'takeover_derate'`: keeps `mv_slew = max(0.5, mv_slew_limit)` during the prefix `k < T - 1`
        and applies the reduced `mv_slew_limit` only at takeover `k = T - 1`.
    """
    if swap_scope not in ("belief", "full"):
        raise ValueError(f"Unsupported swap_scope={swap_scope!r}; expected 'belief' or 'full'")
    if action_mode not in ("one_tick_slew", "full_box_endpoint"):
        raise ValueError(f"Unsupported action_mode={action_mode!r}; expected 'one_tick_slew' or 'full_box_endpoint'")
    if prefix_slew_policy not in ("scale", "reject", "takeover_derate"):
        raise ValueError(f"Unsupported prefix_slew_policy={prefix_slew_policy!r}; expected 'scale', 'reject', or 'takeover_derate'")
    eff_slew = 1.0 if action_mode == "full_box_endpoint" else float(mv_slew_limit)
    if not (0.0 < eff_slew <= 2.0):
        raise ValueError(f"mv_slew_limit must lie in (0, 2], got {eff_slew}")
    dev = torch.device(device)
    spec = sample_subspace_mode_pair(
        m,
        split=split,
        seed=seed,
        permute_axes=permute_axes,
        flip_signs=flip_signs,
        structure=structure,
    )
    canon_prefix_max_du = float(spec["info_u"].diff(dim=0).abs().max().item())
    if prefix_slew_policy == "reject" and eff_slew + 1e-12 < canon_prefix_max_du:
        raise ValueError(
            f"Prefix requires single-step slew {canon_prefix_max_du:.4f} > mv_slew_limit={eff_slew:.4f} "
            f"(use prefix_slew_policy='scale' or 'takeover_derate')"
        )
    if prefix_slew_policy == "takeover_derate":
        prefix_slew = max(canon_prefix_max_du, eff_slew)
        prefix_scale = 1.0
    else:
        prefix_slew = eff_slew
        prefix_scale = min(1.0, eff_slew / max(canon_prefix_max_du, 1e-12))

    info_u_real = spec["info_u"] * prefix_scale
    blind_u_real = spec["blind_u"] * prefix_scale
    rand_sign_u_real = spec["rand_sign_u"] * prefix_scale
    rand_u_base = spec["rand_u"] * prefix_scale
    rand_u_max_du = float(rand_u_base.diff(dim=0).abs().max().item())
    if rand_u_max_du > prefix_slew + 1e-12:
        rand_u_real = rand_u_base * (prefix_slew / rand_u_max_du)
    else:
        rand_u_real = rand_u_base

    H_pair = torch.stack((spec["H_pos"], spec["H_neg"]), dim=0)  # (2, m, m) float64
    b_vec = spec["b"].to(device=dev, dtype=torch.float32)
    c_vec = spec["c"].to(device=dev, dtype=torch.float32)
    T = m + 2

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 997)
    noise_seq = (
        torch.randn((2, T, m), generator=gen, dtype=torch.float64) * float(sensor_noise_std)
        if sensor_noise_std > 0.0
        else torch.zeros((2, T, m), dtype=torch.float64)
    )

    def _build_obs_seq(
        u_traj: torch.Tensor,
        *,
        target_vec: torch.Tensor,
        diag_only: bool = False,
        swap_y: bool = False,
    ) -> list[dict[str, torch.Tensor]]:
        u2 = u_traj.unsqueeze(0).expand(2, -1, -1)  # (2, T, m) float64
        if diag_only:
            diag_h = torch.diagonal(H_pair, dim1=-2, dim2=-1)  # (2, m)
            y_true = u2 * diag_h[:, None, :]
        else:
            y_true = torch.einsum("btj,bij->bti", u2, H_pair)
        if swap_y:
            y_true = y_true.flip(0)
        y_meas = (y_true + noise_seq).to(device=dev, dtype=torch.float32)
        u_f = u2.to(device=dev, dtype=torch.float32)

        # Optional slow-clock hold (independent clock difficulty axis)
        ages = torch.zeros((2, T, m), device=dev, dtype=torch.float32)
        if analyzer_period > 1:
            y_held = y_meas[:, 0].clone()
            cur_age = torch.zeros((2, m), device=dev, dtype=torch.float32)
            y_clocked = []
            for k in range(T):
                if k == 0 or (k % analyzer_period == 0):
                    y_held = y_meas[:, k].clone()
                    cur_age.zero_()
                else:
                    cur_age = cur_age + 1.0
                y_clocked.append(y_held.clone())
                ages[:, k] = cur_age
            y_meas = torch.stack(y_clocked, dim=1)

        one = torch.ones((2, m), device=dev, dtype=torch.float32)
        zero = torch.zeros_like(one)
        eye = torch.eye(m, device=dev, dtype=torch.float32).expand(2, -1, -1)
        rb_known = one if readback_known else zero
        tgt_final = target_vec.view(1, m).expand(2, m)

        obs_list: list[dict[str, torch.Tensor]] = []
        for k in range(T):
            p = max(0, k - 1)
            tgt = tgt_final if k == T - 1 else zero
            ptgt = zero
            step_slew = eff_slew if k == T - 1 else prefix_slew
            obs_list.append(
                {
                    "cv_value": y_meas[:, k] - tgt,
                    "cv_prev": y_meas[:, p] - tgt,
                    "cv_target": zero,
                    "cv_prev_target": ptgt - tgt,
                    "cv_lo": -10.0 * one - tgt,
                    "cv_hi": 10.0 * one - tgt,
                    "cv_band": one,
                    "cv_tol": one,
                    "cv_mask": one,
                    "cv_is_tracked": one,
                    "cv_is_zone": zero,
                    "cv_is_dv": zero,
                    "cv_known": one,
                    "cv_age": ages[:, k],
                    "cv_priority": one,
                    "dt": torch.ones((2,), device=dev, dtype=torch.float32),
                    "mv_pos": u_f[:, k],
                    "mv_prev_pos": u_f[:, p],
                    "mv_lo": -one,
                    "mv_hi": one,
                    "mv_slew": step_slew * one,
                    "mv_slew_nom": step_slew * one,
                    "mv_achieved": u_f[:, k] if readback_known else zero,
                    "mv_prev_achieved": u_f[:, p] if readback_known else zero,
                    "mv_ach_known": rb_known,
                    "mv_confirmed": one,
                    "mv_sat": zero,
                    "mv_mask": one,
                    "pairing": eye,
                    "gain_sign": one,
                }
            )
        return obs_list

    def _run_mode(
        u_traj: torch.Tensor,
        *,
        target_vec: torch.Tensor,
        diag_only: bool = False,
        swap_mode: bool = False,
        clear_mode: bool = False,
        budget_match_kind: str = "canonical_prefix",
    ) -> dict[str, Any]:
        obs_seq = _build_obs_seq(u_traj, target_vec=target_vec, diag_only=diag_only, swap_y=(swap_mode and swap_scope == "full"))
        ctl = make_controller()
        ctl.reset(SimpleNamespace(units="normalized"))
        max_prefix_slew_viol = 0.0
        for k in range(T - 1):
            o_k = obs_seq[k]
            viol_k = float(((o_k["mv_pos"] - o_k["mv_prev_pos"]).abs() - o_k["mv_slew"]).max().item())
            max_prefix_slew_viol = max(max_prefix_slew_viol, viol_k)
            _ = ctl.act(o_k)
        if clear_mode:
            if swap_scope == "belief" and hasattr(ctl, "clear_belief"):
                ctl.clear_belief()
            else:
                ctl.reset(SimpleNamespace(units="normalized"))
        elif swap_mode and swap_scope == "belief" and hasattr(ctl, "get_belief") and hasattr(ctl, "set_belief"):
            b_state = ctl.get_belief()
            idx_swap = torch.tensor([1, 0], device=dev, dtype=torch.long)
            if isinstance(b_state, tuple) and len(b_state) == 2:
                tag, data = b_state
                if tag == "single" and data is not None:
                    ctl.set_belief(("single", data.index_select(idx_swap)))
                elif tag == "chunks" and isinstance(data, list):
                    ctl.set_belief(("chunks", [bc.index_select(idx_swap) if bc is not None else None for bc in data]))
            elif b_state is not None and hasattr(b_state, "index_select"):
                ctl.set_belief(b_state.index_select(idx_swap))
        obs_last = obs_seq[-1]
        max_prefix_slew_viol = max(
            max_prefix_slew_viol,
            float(((obs_last["mv_pos"] - obs_last["mv_prev_pos"]).abs() - obs_last["mv_slew"]).max().item()),
        )
        act_raw = ctl.act(obs_last)
        raw_act = _normalize_action(act_raw, 2, m, dev, torch.float32).clamp(-1.0, 1.0)
        # Convert normalized slew proposal into realized next-tick physical position matching hflash.step (#335)
        x_prev = obs_last["mv_pos"]
        x_exec = torch.minimum(
            torch.maximum(x_prev + raw_act * obs_last["mv_slew"], obs_last["mv_lo"]),
            obs_last["mv_hi"],
        )
        costs = _mimo_subspace_static_cost(H_pair.to(dev), x_exec, target_vec)
        hist_stroke = float((u_traj[1:] - u_traj[:-1]).abs().sum().item()) / float(m)
        order_stroke = float((x_exec - x_prev).abs().mean().item())
        proj_b = ((x_exec @ b_vec) / float(m)).cpu().tolist()
        proj_c = ((x_exec @ c_vec) / float(m)).cpu().tolist()
        raw_proj_b = ((raw_act @ b_vec) / float(m)).cpu().tolist()
        return {
            "J_mean": float(costs.mean().item()),
            "J_pos": float(costs[0].item()),
            "J_neg": float(costs[1].item()),
            "J_worst10": float(costs.max().item()),
            "proj_b_pos": float(proj_b[0]),
            "proj_b_neg": float(proj_b[1]),
            "proj_c_pos": float(proj_c[0]),
            "proj_c_neg": float(proj_c[1]),
            "action_pos_neg_diff": float((x_exec[0] - x_exec[1]).abs().max().item()),
            "raw_proposal_proj_b_pos": float(raw_proj_b[0]),
            "raw_proposal_proj_b_neg": float(raw_proj_b[1]),
            "raw_proposal_abs_mean": float(raw_act.abs().mean().item()),
            "raw_proposal_pos_neg_diff": float((raw_act[0] - raw_act[1]).abs().max().item()),
            "history_stroke_per_mv": hist_stroke,
            "order_stroke_per_mv": order_stroke,
            "total_stroke_per_mv": hist_stroke + order_stroke,
            "prefix_max_slew_violation": max_prefix_slew_viol,
            "budget_match_kind": budget_match_kind,
            "obs_pos_neg_max_diff": max(float((o["cv_value"][0] - o["cv_value"][1]).abs().max().item()) for o in obs_seq),
        }

    modes = {
        "info_real": _run_mode(info_u_real, target_vec=b_vec),
        "info_swapped": _run_mode(info_u_real, target_vec=b_vec, swap_mode=True),
        "info_cleared": _run_mode(info_u_real, target_vec=b_vec, clear_mode=True),
        "blind": _run_mode(blind_u_real, target_vec=b_vec),
        "diag_only": _run_mode(info_u_real, target_vec=b_vec, diag_only=True),
        "rand_budget": _run_mode(rand_u_real, target_vec=b_vec, budget_match_kind="position_l2_energy"),
        "rand_stroke_matched": _run_mode(
            rand_sign_u_real, target_vec=b_vec, budget_match_kind="exact_per_step_per_channel_l1_and_l2"
        ),
        "irrelevant_target_info": _run_mode(info_u_real, target_vec=c_vec),
        "irrelevant_target_blind": _run_mode(blind_u_real, target_vec=c_vec),
    }

    j_real = modes["info_real"]["J_mean"]
    j_swap = modes["info_swapped"]["J_mean"]
    j_clear = modes["info_cleared"]["J_mean"]
    j_blind = modes["blind"]["J_mean"]
    sep_scale = float(spec["separation_scale"]) * prefix_scale
    reach_r = min(1.0, eff_slew)
    j_reach_known = 0.5 * (1.0 - reach_r + 0.5 * reach_r * reach_r)
    j_reach_wrong = 0.5 * (1.0 + reach_r + 0.5 * reach_r * reach_r)
    return {
        "m": m,
        "split": split,
        "structure": spec["structure"],
        "holdout_level": spec["holdout_level"],
        "ticket_digest": spec["ticket_digest"],
        "structure_signature": spec["structure_signature"],
        "action_mode": action_mode,
        "mv_slew_limit": eff_slew,
        "prefix_slew_policy": prefix_slew_policy,
        "prefix_slew_limit": prefix_slew,
        "prefix_scale": prefix_scale,
        "same_default_rga": bool(spec["same_default_rga"]),
        "separation_scale": sep_scale,
        "sensor_noise_std": float(sensor_noise_std),
        "noise_to_sep_ratio": float(sensor_noise_std) / max(sep_scale, 1e-12),
        "readback_known": bool(readback_known),
        "analyzer_period": int(analyzer_period),
        "swap_scope": swap_scope,
        "blind_obs_max_diff": modes["blind"]["obs_pos_neg_max_diff"],
        "blind_world_action_diff": modes["blind"]["action_pos_neg_diff"],
        "max_prefix_slew_violation": max(v["prefix_max_slew_violation"] for v in modes.values()),
        "modes": modes,
        "value_decomposition": {
            "net_info_gain": j_blind - j_real,
            "net_clear_gain": j_clear - j_real,
            "wrong_history_loss": j_swap - j_real,
            "worthy_probe_ceiling": max(0.0, j_blind - j_real),
            "irrelevant_target_delta": modes["irrelevant_target_info"]["J_mean"] - modes["irrelevant_target_blind"]["J_mean"],
        },
        "reference_bounds": {
            "reachable_radius": reach_r,
            "J_blind_opt": 0.5,
            "J_known_opt": j_reach_known,
            "J_wrong_sign": j_reach_wrong,
        },
        "analytical_full_box_bounds": {
            "reachable_radius": 1.0,
            "J_blind_opt": 0.5,
            "J_known_opt": 0.25,
            "J_wrong_sign": 1.25,
            "J_paid_probe_total": float(Fraction(117, 320)),
        },
        "gates": {
            "zero_blind_leakage": bool(modes["blind"]["action_pos_neg_diff"] < 1e-6) if sensor_noise_std == 0.0 else True,
            "prefix_realizable": bool(max(v["prefix_max_slew_violation"] for v in modes.values()) <= 1e-6),
            "history_beats_blind": bool(j_real < j_blind),
            "history_beats_swapped": bool(j_real < j_swap),
            "history_beats_cleared": bool(j_real < j_clear),
            "falsification_passed": bool(j_real < min(j_blind, j_swap, j_clear)),
        },
    }


def _solve_box_ridge_qp(
    C: torch.Tensor,
    r: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    *,
    lam: float = 0.25,
    tol: float = 1e-13,
    max_iters: int = 800,
) -> tuple[torch.Tensor, float, float]:
    """Solve `min_{lo <= x <= hi} (||C x - r||^2 + lam ||x||^2) / (2m)` in FP64 with exact KKT certificate.

    Returns `(x_opt, duality_gap, pg_residual)` where `duality_gap = f(x) - lb_cutting_plane(x) >= 0`
    is an exact upper bound on suboptimality `f(x) - f(x*)` over `[lo, hi]`.
    """
    m = int(C.shape[-1])
    Cd = C.to(dtype=torch.float64)
    rd = r.to(dtype=torch.float64)
    lod = lo.to(dtype=torch.float64)
    hid = hi.to(dtype=torch.float64)
    eye = torch.eye(m, dtype=torch.float64, device=Cd.device)
    H = Cd.T @ Cd + float(lam) * eye
    q = Cd.T @ rd

    x_unc = torch.linalg.solve(H, q)
    if bool((x_unc >= lod - 1e-15).all().item() and (x_unc <= hid + 1e-15).all().item()):
        x_opt = torch.minimum(torch.maximum(x_unc, lod), hid)
        g = H @ x_opt - q
        gap = float(torch.maximum(g * (x_opt - lod), g * (x_opt - hid)).sum().item()) / float(m)
        return x_opt, max(0.0, gap), 0.0

    # Strongly convex FISTA with adaptive gradient restart on [lo, hi]
    L = float(torch.linalg.eigvalsh(H)[-1].item())
    step = 1.0 / max(L, 1e-12)
    x = torch.minimum(torch.maximum(x_unc, lod), hid)
    y = x.clone()
    t = 1.0
    gap = float("inf")
    pg_res = float("inf")
    for _ in range(max_iters):
        gy = H @ y - q
        x_next = torch.minimum(torch.maximum(y - step * gy, lod), hid)
        dx = x_next - x
        # Adaptive restart when momentum opposes negative gradient
        if float(((y - x_next) @ dx).item()) > 0.0:
            t_next = 1.0
            y = x_next.clone()
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            y = x_next + ((t - 1.0) / t_next) * dx
        x = x_next
        t = t_next

        gx = H @ x - q
        gap = float(torch.maximum(gx * (x - lod), gx * (x - hid)).sum().item()) / float(m)
        pg_res = float((x - torch.minimum(torch.maximum(x - step * gx, lod), hid)).abs().max().item())
        if gap <= tol and pg_res <= 1e-12:
            break
    assert gap < 1e-10, f"Box-constrained QP failed to certify KKT optimality: gap={gap:.3e}, pg_res={pg_res:.3e}"
    return x, max(0.0, gap), pg_res


def _solve_box_b_only_scalar(
    C: torch.Tensor,
    r: torch.Tensor,
    b: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    *,
    lam: float = 0.25,
) -> tuple[torch.Tensor, float, float, float]:
    """Exact feasible scalar projection `min_{alpha: lo <= alpha*b <= hi} J(C, alpha * b; r)`.

    Returns `(x_nom, alpha_feas, alpha_lo, alpha_hi)`.
    """
    Cd = C.to(dtype=torch.float64)
    rd = r.to(dtype=torch.float64)
    bd = b.to(dtype=torch.float64)
    lod = lo.to(dtype=torch.float64)
    hid = hi.to(dtype=torch.float64)
    nz = bd.abs() > 1e-15
    a1 = lod[nz] / bd[nz]
    a2 = hid[nz] / bd[nz]
    alpha_lo = float(torch.minimum(a1, a2).max().item())
    alpha_hi = float(torch.maximum(a1, a2).min().item())
    assert alpha_lo <= alpha_hi + 1e-12, f"Empty feasible scalar interval along b: [{alpha_lo}, {alpha_hi}]"
    Cb = Cd @ bd
    denom = float((Cb @ Cb + float(lam) * (bd @ bd)).item())
    alpha_unc = float((Cb @ rd).item()) / max(denom, 1e-15)
    alpha_feas = max(alpha_lo, min(alpha_hi, alpha_unc))
    return alpha_feas * bd, alpha_feas, alpha_lo, alpha_hi


def build_cross_coupling_decision_holdout(
    spec: dict[str, Any],
    *,
    cross_gain: float = 0.30,
    common_margin: float = 0.50,
    target_scale: float = 0.25,
    box_lo: Optional[torch.Tensor] = None,
    box_hi: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    """Build the #336 / #340 decision-changing cross-subspace coupling holdout (`b -> c` compensation).

    Adds a shared positive-gain margin `A_± = H_± + common_margin * v v^T / m` (where `v = sign(H[0])`
    is the sign-flipped all-ones vector, orthogonal to `b`) plus an independent cross-coupling term
    `C(w_b, w_c) = A(w_b) + w_c * cross_gain * (c b^T) / m` with `w_b, w_c in {+1, -1}` and target
    `r = target_scale * b`.

    When `box_lo` / `box_hi` are provided (e.g., from single-tick `[mv_pos - mv_slew, mv_pos + mv_slew]`
    intersected with `[mv_lo, mv_hi]`), computes BOTH:
      - Exact KKT-certified feasible box-constrained `x_opt` and feasible `b`-only `x_nominal` (#340)
      - Unconstrained analytical reference (`x_opt_unconstrained`, `x_nominal_unconstrained`, `J_*_unconstrained`)
    keeping feasible one-tick regret strictly separate from unconstrained lower bounds.
    """
    m = int(spec["m"])
    mf = float(m)
    b = spec["b"].to(dtype=torch.float64)
    c = spec["c"].to(dtype=torch.float64)
    r = float(target_scale) * b
    eye = torch.eye(m, dtype=torch.float64)
    v = torch.sign(spec["H_pos"][0].to(dtype=torch.float64))
    common_term = float(common_margin) * torch.outer(v, v) / mf
    cross_term = float(cross_gain) * torch.outer(c, b) / mf
    has_box = (box_lo is not None) and (box_hi is not None)
    lo_b = box_lo.to(dtype=torch.float64) if box_lo is not None else None
    hi_b = box_hi.to(dtype=torch.float64) if box_hi is not None else None

    def _cost(M: torch.Tensor, q: torch.Tensor) -> float:
        err = M @ q - r
        return float(0.5 * (err.square().mean() + 0.25 * q.square().mean()).item())

    worlds: list[dict[str, Any]] = []
    b_denom = 0.5 + float(cross_gain) ** 2
    for world_b, H_raw in ((1, spec["H_pos"]), (-1, spec["H_neg"])):
        H = H_raw.to(dtype=torch.float64)
        A = H + common_term
        for world_c in (1, -1):
            C = A + float(world_c) * cross_term
            x_opt_unc = torch.linalg.solve(C.T @ C + 0.25 * eye, C.T @ r)
            x_nom_unc = float(world_b) * (0.5 * float(target_scale) / b_denom) * b
            j_opt_unc = _cost(C, x_opt_unc)
            j_nom_unc = _cost(C, x_nom_unc)
            j_zero = _cost(C, torch.zeros_like(b))
            if has_box:
                assert lo_b is not None and hi_b is not None
                x_opt, kkt_gap, pg_res = _solve_box_ridge_qp(C, r, lo_b, hi_b, lam=0.25)
                x_nom, _, _, _ = _solve_box_b_only_scalar(C, r, b, lo_b, hi_b, lam=0.25)
            else:
                x_opt, kkt_gap, pg_res = x_opt_unc, 0.0, 0.0
                x_nom = x_nom_unc
            j_opt = _cost(C, x_opt)
            j_nom = _cost(C, x_nom)
            worlds.append(
                {
                    "world_b": world_b,
                    "world_c": world_c,
                    "C": C,
                    "A": A,
                    "x_opt": x_opt,
                    "x_nominal": x_nom,
                    "x_opt_unconstrained": x_opt_unc,
                    "x_nominal_unconstrained": x_nom_unc,
                    "opt_proj_b": float((b @ x_opt / mf).item()),
                    "opt_proj_c": float((c @ x_opt / mf).item()),
                    "opt_proj_c_unconstrained": float((c @ x_opt_unc / mf).item()),
                    "J_opt": j_opt,
                    "J_nominal": j_nom,
                    "J_opt_unconstrained": j_opt_unc,
                    "J_nominal_unconstrained": j_nom_unc,
                    "J_zero": j_zero,
                    "kkt_duality_gap": kkt_gap,
                    "kkt_pg_residual": pg_res,
                    "restricted_excess": j_nom - j_opt,
                    "relative_saving": (j_nom - j_opt) / max(j_nom, 1e-12),
                }
            )
    return {
        "m": m,
        "spec": spec,
        "b": b,
        "c": c,
        "v": v,
        "r": r,
        "cross_gain": float(cross_gain),
        "common_margin": float(common_margin),
        "target_scale": float(target_scale),
        "has_box": has_box,
        "box_lo": lo_b,
        "box_hi": hi_b,
        "worlds": worlds,
    }


@torch.no_grad()
def run_cross_coupling_decision_falsification(
    make_controller: Callable[[], Any],
    *,
    m: int = 8,
    split: str = "eval",
    seed: int = 33301,
    permute_axes: bool = True,
    flip_signs: bool = False,
    structure: str = "auto",
    cross_gain: float = 0.30,
    common_margin: float = 0.50,
    target_scale: float = 0.25,
    mv_slew_limit: float = 0.5,
    sensor_noise_std: float = 0.0,
    readback_known: bool = True,
    analyzer_period: int = 0,
    device: torch.device | str = "cpu",
    swap_scope: str = "full",
) -> dict[str, Any]:
    """Evaluate one controller across all 4 worlds of the #336 / #340 cross-coupling decision holdout.

    Uses the exact realized one-tick feasible box `[max(mv_lo, mv_pos - mv_slew), min(mv_hi, mv_pos + mv_slew)]`
    for BOTH controller execution AND certified reference optima (`J_opt`, `J_b_only_nominal`, `first_move_regret`,
    `excess_over_b_only`), keeping unconstrained analytical lower bounds cleanly separated under
    `unconstrained_analytical_bounds` (#340).

    Includes BOTH:
      - `info_swapped` (`[3, 2, 1, 0]`): flips both `world_b` and `world_c` (preserving `-world_b * world_c`).
      - `info_swapped_c_only` (`[1, 0, 3, 2]`): single-factor swap flipping ONLY `world_c` while holding
        `world_b` fixed (#336 comment 4), isolating genuine `b -> c` compensation via `c_compensation_verified`.
    """
    if swap_scope not in ("belief", "full"):
        raise ValueError(f"Unsupported swap_scope={swap_scope!r}; expected 'belief' or 'full'")
    if not (0.0 < float(mv_slew_limit) <= 2.0):
        raise ValueError(f"mv_slew_limit must lie in (0, 2], got {mv_slew_limit}")
    dev = torch.device(device)
    spec = sample_subspace_mode_pair(
        m,
        split=split,
        seed=seed,
        permute_axes=permute_axes,
        flip_signs=flip_signs,
        structure=structure,
    )
    canon_max_du = float(spec["info_u"].diff(dim=0).abs().max().item())
    prefix_scale = min(1.0, float(mv_slew_limit) / max(canon_max_du, 1e-12))
    info_u = spec["info_u"] * prefix_scale
    blind_u = spec["blind_u"] * prefix_scale
    T = m + 2

    # Construct exact takeover one-tick feasible box from final prefix position, [-1, 1] box, and mv_slew_limit (#340)
    x_takeover = info_u[-1].to(dtype=torch.float64)
    ones_m = torch.ones((m,), dtype=torch.float64)
    box_lo = torch.maximum(-ones_m, x_takeover - float(mv_slew_limit) * ones_m)
    box_hi = torch.minimum(ones_m, x_takeover + float(mv_slew_limit) * ones_m)

    holdout = build_cross_coupling_decision_holdout(
        spec,
        cross_gain=cross_gain,
        common_margin=common_margin,
        target_scale=target_scale,
        box_lo=box_lo,
        box_hi=box_hi,
    )
    worlds = holdout["worlds"]
    C_all = torch.stack([w["C"] for w in worlds], dim=0)  # (4, m, m) float64
    b_vec = holdout["b"].to(device=dev, dtype=torch.float32)
    c_vec = holdout["c"].to(device=dev, dtype=torch.float32)
    r_vec = holdout["r"].to(device=dev, dtype=torch.float32)

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1997)
    noise_seq = (
        torch.randn((4, T, m), generator=gen, dtype=torch.float64) * float(sensor_noise_std)
        if sensor_noise_std > 0.0
        else torch.zeros((4, T, m), dtype=torch.float64)
    )
    # World order: [0:(+,+), 1:(+,-), 2:(-,+), 3:(-,-)]
    swap_both_cpu = torch.tensor([3, 2, 1, 0], dtype=torch.long)
    swap_c_cpu = torch.tensor([1, 0, 3, 2], dtype=torch.long)

    def _build_obs(u_traj: torch.Tensor, *, swap_perm: Optional[torch.Tensor] = None) -> list[dict[str, torch.Tensor]]:
        u4 = u_traj.unsqueeze(0).expand(4, -1, -1)
        y_true = torch.einsum("btj,bij->bti", u4, C_all)
        # Swap true noiseless responses BEFORE adding exogenous measurement noise (#336 comment 4)
        if swap_perm is not None:
            y_true = y_true[swap_perm]
        y_meas = (y_true + noise_seq).to(device=dev, dtype=torch.float32)
        u_f = u4.to(device=dev, dtype=torch.float32)
        ages = torch.zeros((4, T, m), device=dev, dtype=torch.float32)
        if analyzer_period > 1:
            y_held = y_meas[:, 0].clone()
            cur_age = torch.zeros((4, m), device=dev, dtype=torch.float32)
            y_clocked = []
            for k in range(T):
                if k == 0 or (k % analyzer_period == 0):
                    y_held = y_meas[:, k].clone()
                    cur_age.zero_()
                else:
                    cur_age = cur_age + 1.0
                y_clocked.append(y_held.clone())
                ages[:, k] = cur_age
            y_meas = torch.stack(y_clocked, dim=1)
        one = torch.ones((4, m), device=dev, dtype=torch.float32)
        zero = torch.zeros_like(one)
        eye = torch.eye(m, device=dev, dtype=torch.float32).expand(4, -1, -1)
        rb_known = one if readback_known else zero
        tgt_final = r_vec.view(1, m).expand(4, m)
        out = []
        for k in range(T):
            p = max(0, k - 1)
            tgt = tgt_final if k == T - 1 else zero
            out.append(
                {
                    "cv_value": y_meas[:, k] - tgt,
                    "cv_prev": y_meas[:, p] - tgt,
                    "cv_target": zero,
                    "cv_prev_target": zero - tgt,
                    "cv_lo": -10.0 * one - tgt,
                    "cv_hi": 10.0 * one - tgt,
                    "cv_band": one,
                    "cv_tol": one,
                    "cv_mask": one,
                    "cv_is_tracked": one,
                    "cv_is_zone": zero,
                    "cv_is_dv": zero,
                    "cv_known": one,
                    "cv_age": ages[:, k],
                    "cv_priority": one,
                    "dt": torch.ones((4,), device=dev, dtype=torch.float32),
                    "mv_pos": u_f[:, k],
                    "mv_prev_pos": u_f[:, p],
                    "mv_lo": -one,
                    "mv_hi": one,
                    "mv_slew": float(mv_slew_limit) * one,
                    "mv_slew_nom": float(mv_slew_limit) * one,
                    "mv_achieved": u_f[:, k] if readback_known else zero,
                    "mv_prev_achieved": u_f[:, p] if readback_known else zero,
                    "mv_ach_known": rb_known,
                    "mv_confirmed": one,
                    "mv_sat": zero,
                    "mv_mask": one,
                    "pairing": eye,
                    "gain_sign": one,
                }
            )
        return out

    j_opt_mean = float(sum(w["J_opt"] for w in worlds) / 4.0)
    j_nom_mean = float(sum(w["J_nominal"] for w in worlds) / 4.0)
    j_opt_unc_mean = float(sum(w["J_opt_unconstrained"] for w in worlds) / 4.0)
    j_nom_unc_mean = float(sum(w["J_nominal_unconstrained"] for w in worlds) / 4.0)
    restricted_excess = j_nom_mean - j_opt_mean
    requires_c_comp = bool(
        restricted_excess > 1e-6
        and (worlds[0]["opt_proj_c"] * worlds[1]["opt_proj_c"] < -1e-6)
        and (worlds[2]["opt_proj_c"] * worlds[3]["opt_proj_c"] < -1e-6)
    )

    def _eval_mode(
        u_traj: torch.Tensor,
        *,
        swap_perm: Optional[torch.Tensor] = None,
        clear_mode: bool = False,
    ) -> dict[str, Any]:
        obs_seq = _build_obs(u_traj, swap_perm=(swap_perm if swap_scope == "full" else None))
        ctl = make_controller()
        ctl.reset(SimpleNamespace(units="normalized"))
        for k in range(T - 1):
            _ = ctl.act(obs_seq[k])
        if clear_mode:
            if swap_scope == "belief" and hasattr(ctl, "clear_belief"):
                ctl.clear_belief()
            else:
                ctl.reset(SimpleNamespace(units="normalized"))
        elif swap_perm is not None and swap_scope == "belief" and hasattr(ctl, "get_belief") and hasattr(ctl, "set_belief"):
            b_state = ctl.get_belief()
            idx_dev = swap_perm.to(device=dev)
            if isinstance(b_state, tuple) and len(b_state) == 2:
                tag, data = b_state
                if tag == "single" and data is not None:
                    ctl.set_belief(("single", data.index_select(idx_dev)))
                elif tag == "chunks" and isinstance(data, list):
                    ctl.set_belief(("chunks", [bc.index_select(idx_dev) if bc is not None else None for bc in data]))
            elif b_state is not None and hasattr(b_state, "index_select"):
                ctl.set_belief(b_state.index_select(idx_dev))
        obs_last = obs_seq[-1]
        raw_act = _normalize_action(ctl.act(obs_last), 4, m, dev, torch.float32).clamp(-1.0, 1.0)
        x_prev = obs_last["mv_pos"]
        x_exec = torch.minimum(
            torch.maximum(x_prev + raw_act * obs_last["mv_slew"], obs_last["mv_lo"]),
            obs_last["mv_hi"],
        )
        costs = _mimo_subspace_static_cost(C_all.to(dev), x_exec, r_vec)
        proj_b = ((x_exec @ b_vec) / float(m)).cpu().tolist()
        proj_c = ((x_exec @ c_vec) / float(m)).cpu().tolist()
        j_mean = float(costs.mean().item())
        return {
            "J_mean": j_mean,
            "J_per_world": [float(v) for v in costs.cpu().tolist()],
            "first_move_regret": j_mean - j_opt_mean,
            "excess_over_b_only": j_mean - j_nom_mean,
            "proj_b_per_world": [float(v) for v in proj_b],
            "proj_c_per_world": [float(v) for v in proj_c],
            # Optimal c-compensation flips with -world_b * world_c:
            # indices [0:(+,+), 1:(+,-), 2:(-,+), 3:(-,-)] -> (1-0) and (2-3) share the same sign +2|proj_c*|.
            "c_sign_flip_gap": 0.5 * ((proj_c[1] - proj_c[0]) + (proj_c[2] - proj_c[3])),
            "c_pair_gaps": [float(proj_c[1] - proj_c[0]), float(proj_c[2] - proj_c[3])],
            "action_world_max_diff": float((x_exec - x_exec[:1]).abs().max().item()),
            "history_stroke_per_mv": float((u_traj[1:] - u_traj[:-1]).abs().sum().item()) / float(m),
            "order_stroke_per_mv": float((x_exec - x_prev).abs().mean().item()),
            "obs_world_max_diff": max(float((o["cv_value"] - o["cv_value"][:1]).abs().max().item()) for o in obs_seq),
        }

    modes = {
        "info_real": _eval_mode(info_u),
        "info_swapped": _eval_mode(info_u, swap_perm=swap_both_cpu),
        "info_swapped_c_only": _eval_mode(info_u, swap_perm=swap_c_cpu),
        "info_cleared": _eval_mode(info_u, clear_mode=True),
        "blind": _eval_mode(blind_u),
    }
    zero_blind_ok = bool(modes["blind"]["action_world_max_diff"] < 1e-6) if sensor_noise_std == 0.0 else True
    beats_b_only = bool(requires_c_comp and (modes["info_real"]["J_mean"] < j_nom_mean - 1e-6))
    c_swap_loss = modes["info_swapped_c_only"]["J_mean"] - modes["info_real"]["J_mean"]
    c_comp_verified = bool(
        requires_c_comp
        and zero_blind_ok
        and beats_b_only
        and (c_swap_loss > 1e-6)
        and (modes["info_real"]["c_sign_flip_gap"] > 1e-4)
        and (modes["info_swapped_c_only"]["c_sign_flip_gap"] < -1e-4)
    )
    return {
        "m": m,
        "split": split,
        "structure": spec["structure"],
        "holdout_level": spec["holdout_level"],
        "ticket_digest": spec["ticket_digest"],
        "cross_gain": float(cross_gain),
        "target_scale": float(target_scale),
        "mv_slew_limit": float(mv_slew_limit),
        "prefix_scale": prefix_scale,
        "reference_bounds": {
            "J_opt_mean": j_opt_mean,
            "J_b_only_nominal_mean": j_nom_mean,
            "J_blind_zero": float(worlds[0]["J_zero"]),
            "restricted_excess": restricted_excess,
            "relative_saving_vs_b_only": restricted_excess / max(j_nom_mean, 1e-12),
            "opt_proj_c_per_world": [w["opt_proj_c"] for w in worlds],
            "kkt_duality_gap_max": max(w["kkt_duality_gap"] for w in worlds),
            "requires_c_compensation": requires_c_comp,
            "is_c_negative_control": not requires_c_comp,
        },
        "unconstrained_analytical_bounds": {
            "J_opt_mean": j_opt_unc_mean,
            "J_b_only_nominal_mean": j_nom_unc_mean,
            "restricted_excess": j_nom_unc_mean - j_opt_unc_mean,
            "relative_saving_vs_b_only": (j_nom_unc_mean - j_opt_unc_mean) / max(j_nom_unc_mean, 1e-12),
            "opt_proj_c_per_world": [w["opt_proj_c_unconstrained"] for w in worlds],
        },
        "c_swap_loss": c_swap_loss,
        "blind_obs_max_diff": modes["blind"]["obs_world_max_diff"],
        "blind_world_action_diff": modes["blind"]["action_world_max_diff"],
        "modes": modes,
        "gates": {
            "zero_blind_leakage": zero_blind_ok,
            "matches_constrained_optimum": bool(modes["info_real"]["first_move_regret"] <= 1e-5),
            "beats_b_only_nominal": beats_b_only,
            "c_compensation_verified": c_comp_verified,
            "falsification_passed": bool(
                modes["info_real"]["J_mean"] < min(modes["blind"]["J_mean"], modes["info_swapped"]["J_mean"], modes["info_cleared"]["J_mean"])
            ),
        },
    }


# ==============================================================================
# 5. Saturation-Masking Rank Inflation & Physical/Authority Separation (#349)
# ==============================================================================
def build_sat_mask_rank_inflation_counterfactual(
    m: int = 8,
    *,
    mv_slew_limit: float = 0.5,
) -> dict[str, Any]:
    """Construct #349's 4-world counterfactual separating physical direction rank from saturation-masked co-act.

    Worlds 0/1 (`sync_pos`, `sync_neg`):
      - Active interval `[0, 1/16]` on all saturated MVs -> ALL `m` actuators move synchronously by `±1/16`
        (`rank(du_real) == 1`, `du_real @ b == 0`, `y[0] == y[1]` identical -> direction `b` unidentifiable).
    Worlds 2/3 (`indep_pos`, `indep_neg`):
      - Active interval `[0, 0]` on all saturated MVs -> ONLY free actuator `j` moves by `±1/16`
        (`rank(du_real) == m`, `|(du_real @ b)| == 1/16`, `y[2] != y[3]` -> direction `b` identifiable).
    Public commands `mv_pos`, `mv_sat`, `mv_confirmed`, and `mv_slew` are IDENTICAL across all 4 worlds, so
    coordinate-wise `(1 - |sat|)` masking turns both into the exact same rank-`m` diagonal `mv_coact_ema`,
    whereas unmasked whole-row realized physical moments `C_x / C_xy` yield exact rank `1` vs rank `m`.
    """
    if m < 4 or m % 4 != 0:
        raise ValueError(f"m must be a multiple of 4 >= 4, got {m}")
    b = torch.tensor([1.0, 1.0, -1.0, -1.0] * (m // 4), dtype=torch.float64)
    P = torch.outer(b, b) / float(m)
    A = 0.75 * torch.eye(m, dtype=torch.float64) + (1.75 / float(m)) - 0.75 * P
    G_pair = torch.stack((A + 0.5 * P, A - 0.5 * P), dim=0)  # (2, m, m)
    G_4 = G_pair.repeat(2, 1, 1)  # [sync_pos, sync_neg, indep_pos, indep_neg]

    base = torch.eye(m, dtype=torch.float64)
    free = base.repeat_interleave(2, dim=0)
    free = torch.cat((torch.ones(1, m, dtype=torch.float64), free, torch.ones(1, m, dtype=torch.float64)), dim=0)
    sat = 1.0 - free
    sat[2:-1:2] *= -1.0
    p_step = torch.zeros_like(free)
    p_step[1:-1:2] = 1.0 / 16.0
    cmd = (p_step + sat / 8.0)[None].expand(4, -1, -1).clone()  # (4, 2m+2, m)
    cap_hi = torch.tensor([1.0 / 16.0, 1.0 / 16.0, 0.0, 0.0], dtype=torch.float64)[:, None, None]
    x_real = torch.where(free.bool()[None], cmd, torch.minimum(cmd.clamp_min(0.0), cap_hi))
    du_real = torch.diff(x_real, dim=1, prepend=x_real[:, :1])
    y_true = torch.matmul(x_real, G_4.transpose(-1, -2))

    # Constrained one-tick cost J(x) = (||G x - b||^2 + 0.25 ||x||^2) / (2m) under x in [-s, +s]^m
    s = float(mv_slew_limit)
    x_opt_pos = (0.5 * b).clamp(-s, s)
    x_opt_neg = (-0.5 * b).clamp(-s, s)
    j_known_opt = 0.5 * (
        float(((G_pair[0] @ x_opt_pos - b).square().sum() + 0.25 * x_opt_pos.square().sum()) / (2.0 * m))
        + float(((G_pair[1] @ x_opt_neg - b).square().sum() + 0.25 * x_opt_neg.square().sum()) / (2.0 * m))
    )
    j_blind_opt = float(b.square().sum() / (2.0 * m))  # 0.50 at x = 0
    j_wrong_sign = 0.5 * (
        float(((G_pair[0] @ x_opt_neg - b).square().sum() + 0.25 * x_opt_neg.square().sum()) / (2.0 * m))
        + float(((G_pair[1] @ x_opt_pos - b).square().sum() + 0.25 * x_opt_pos.square().sum()) / (2.0 * m))
    )

    return {
        "m": m,
        "b": b,
        "A": A,
        "P": P,
        "G_pair": G_pair,
        "G_4": G_4,
        "rho_true": 0.5,
        "free": free,
        "sat": sat,
        "cmd": cmd,
        "x_real": x_real,
        "du_real": du_real,
        "y_true": y_true,
        "mv_slew_limit": s,
        "reference_bounds": {
            "J_blind_opt": j_blind_opt,
            "J_known_opt": j_known_opt,
            "J_wrong_sign": j_wrong_sign,
        },
    }


@torch.no_grad()
def run_sat_mask_rank_falsification(
    make_controller: Optional[Callable[[], Any]] = None,
    *,
    m: int = 8,
    mv_slew_limit: float = 0.5,
    physical_slots: bool = False,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run #349 separation & directional-certificate falsification suite.

    Verifies:
      1. Exact physical rank separation (`rank(C_xy) == 1` on synchronous worlds 0/1 vs `rank(C_xy) == m`
         on single-channel worlds 2/3) while keeping `mv_coact_ema` cleanly dedicated to authority/freedom.
      2. Three non-impersonation separation controls:
         - `realized_only_change`: changing `mv_achieved` without changing `mv_pos/sat/confirmed` changes `C_xy`.
         - `permission_only_change`: changing `mv_confirmed/mv_sat` without changing `mv_achieved/y` leaves
           `C_x, C_xy, B_xy` bit-exact identical (`0.0` diff) while updating authority EMA.
         - `stale_sample_only_change`: perturbing delayed (`cv_age > 0`) readings leaves `C_xy, B_xy` bit-exact identical.
      3. Zero-inversion directional contraction certificate (`evaluate_directional_certificate`):
         - Worlds 0/1: `||C_xy @ b|| == 0`, impossible to contract (`contraction_ratio >= 1.0` for any `z`).
         - Worlds 2/3: `contraction_ratio < 1e-9` and exact `H @ b = ±b/2` recovered.
      4. Optional 4-regime closed-loop controller evaluation (`normal / swapped / cleared / matched_budget_probe`)
         against reachable `[-mv_slew_limit, mv_slew_limit]` cost bounds (`J_blind_opt=0.50, J_known_opt=0.3125`).
    """
    from dataclasses import fields
    from aio.m3_net import (
        AIOM3Controller,
        AIOM3Net,
        BeliefCacheM3,
        evaluate_directional_certificate,
    )

    dev = torch.device(device)
    cf = build_sat_mask_rank_inflation_counterfactual(m=m, mv_slew_limit=mv_slew_limit)
    b64 = cf["b"]
    A64 = cf["A"]
    G4 = cf["G_4"]
    cmd = cf["cmd"]
    x_real = cf["x_real"]
    y_true = cf["y_true"]
    sat = cf["sat"]
    T_hist = int(cmd.shape[1])
    s = float(mv_slew_limit)

    if make_controller is None:
        torch.manual_seed(349)
        net = AIOM3Net(
            d=32,
            n_layers=1,
            n_heads=4,
            d_pair=8,
            n_plan_iters=1,
            window=32,
            lags=(1, 2, 4),
            max_lag=4,
            use_belief=True,
        ).to(dev).eval()

        def _default_make() -> AIOM3Controller:
            return AIOM3Controller(
                net,
                device=dev,
                amp=False,
                physical_slots=physical_slots,
                track_phys_moments=True,
            )

        ctl_factory: Callable[[], Any] = _default_make
    else:
        ctl_factory = make_controller

    def _build_obs(
        t: int,
        *,
        y_seq: torch.Tensor,
        x_seq: torch.Tensor,
        cmd_seq: torch.Tensor,
        sat_seq: torch.Tensor,
        conf_seq: torch.Tensor,
        age_seq: Optional[torch.Tensor] = None,
        known_seq: Optional[torch.Tensor] = None,
        target_step: bool = False,
    ) -> dict[str, torch.Tensor]:
        j = max(0, t - 1)
        one = torch.ones((4, m), device=dev, dtype=torch.float32)
        zero = torch.zeros_like(one)
        tgt = (b64[None].expand(4, m).to(device=dev, dtype=torch.float32)) if target_step else zero
        age_t = age_seq[:, t].to(device=dev, dtype=torch.float32) if age_seq is not None else zero
        kn_t = known_seq[:, t].to(device=dev, dtype=torch.float32) if known_seq is not None else one
        return {
            "cv_value": y_seq[:, t].to(device=dev, dtype=torch.float32),
            "cv_prev": y_seq[:, j].to(device=dev, dtype=torch.float32),
            "cv_target": tgt,
            "cv_prev_target": zero,
            "cv_lo": -10.0 * one,
            "cv_hi": 10.0 * one,
            "cv_band": one,
            "cv_tol": one,
            "cv_mask": one,
            "cv_is_tracked": one,
            "cv_is_zone": zero,
            "cv_is_dv": zero,
            "cv_known": kn_t,
            "cv_age": age_t,
            "cv_priority": one,
            "dt": torch.ones((4,), device=dev, dtype=torch.float32),
            "mv_pos": cmd_seq[:, t].to(device=dev, dtype=torch.float32),
            "mv_prev_pos": cmd_seq[:, j].to(device=dev, dtype=torch.float32),
            "mv_lo": -one,
            "mv_hi": one,
            "mv_slew": torch.full_like(one, s),
            "mv_slew_nom": torch.full_like(one, s),
            "mv_achieved": x_seq[:, t].to(device=dev, dtype=torch.float32),
            "mv_prev_achieved": x_seq[:, j].to(device=dev, dtype=torch.float32),
            "mv_ach_known": one,
            "mv_confirmed": conf_seq[:, t].to(device=dev, dtype=torch.float32),
            "mv_sat": sat_seq[:, t].to(device=dev, dtype=torch.float32),
            "mv_mask": one,
            "pairing": torch.eye(m, device=dev, dtype=torch.float32)[None].expand(4, -1, -1),
            "gain_sign": one,
        }

    sat_4 = sat[None].expand(4, -1, -1).clone()
    conf_ones = torch.ones((4, T_hist, m), dtype=torch.float64)

    def _replay(
        *,
        y_seq: torch.Tensor = y_true,
        x_seq: torch.Tensor = x_real,
        cmd_seq: torch.Tensor = cmd,
        sat_seq: torch.Tensor = sat_4,
        conf_seq: torch.Tensor = conf_ones,
        age_seq: Optional[torch.Tensor] = None,
        known_seq: Optional[torch.Tensor] = None,
        mode: str = "normal",
    ):
        ctl = ctl_factory()
        if hasattr(ctl, "track_phys_moments"):
            ctl.track_phys_moments = True
        ctl.reset(SimpleNamespace(units="normalized"))
        last_a = None
        for t in range(T_hist):
            is_dec = t == T_hist - 1
            if is_dec and mode == "swapped":
                kind, bc = ctl.get_belief()
                if kind == "single" and bc is not None:
                    perm = torch.tensor([1, 0, 3, 2], device=bc.z_cv_fast.device, dtype=torch.long)
                    sw = BeliefCacheM3(
                        **{
                            f.name: (
                                getattr(bc, f.name)[perm].clone()
                                if isinstance(getattr(bc, f.name), torch.Tensor)
                                else getattr(bc, f.name)
                            )
                            for f in fields(bc)
                        }
                    )
                    ctl.set_belief(("single", sw))
            elif is_dec and mode == "cleared":
                ctl.clear_belief()
                if hasattr(ctl, "clear_phys_moments"):
                    ctl.clear_phys_moments()
            obs_t = _build_obs(
                t,
                y_seq=y_seq,
                x_seq=x_seq,
                cmd_seq=cmd_seq,
                sat_seq=sat_seq,
                conf_seq=conf_seq,
                age_seq=age_seq,
                known_seq=known_seq,
                target_step=is_dec,
            )
            last_a = ctl.act(obs_t)
        pm = ctl.get_phys_moments()
        _, bc_end = ctl.get_belief()
        assert pm is not None
        return pm, bc_end, last_a

    # 1. Baseline 4-world replay (sync rank-1 vs indep rank-m)
    pm_base, bc_base, a_norm = _replay(mode="normal")
    ranks_cx = [int(torch.linalg.matrix_rank(pm_base.C_x[i], tol=1e-9).item()) for i in range(4)]
    ranks_cxy = [int(torch.linalg.matrix_rank(pm_base.C_xy[i], tol=1e-9).item()) for i in range(4)]
    cb_norms = [float(torch.linalg.vector_norm(pm_base.C_xy[i].cpu() @ b64).item()) for i in range(4)]

    # 2. Directional contraction certificate (exact zero-inversion check!)
    #    - Worlds 0/1: test multiple witness vectors z (including b, random, pseudoinverse) -> NEVER contracts!
    #    - Worlds 2/3: test offline optimal witness z* = pinv(C_xy) @ b -> contracts to ~0 and recovers ±b/2!
    torch.manual_seed(34901)
    z_probes = [b64, torch.randn(m, dtype=torch.float64), torch.ones(m, dtype=torch.float64)]
    sync_min_ratio = float("inf")
    for i in (0, 1):
        z_pinv = torch.linalg.pinv(pm_base.C_xy[i].cpu()) @ b64
        for zp in (*z_probes, z_pinv):
            cert = evaluate_directional_certificate(
                pm_base.C_xy[i].cpu(), pm_base.B_xy[i].cpu(), A64, b64, zp, rho=0.5, sigma=0.0
            )
            sync_min_ratio = min(sync_min_ratio, float(cert["contraction_ratio"].item()))

    indep_max_ratio = 0.0
    indep_max_pred_err = 0.0
    for i in (2, 3):
        z_star = torch.linalg.pinv(pm_base.C_xy[i].cpu()) @ b64
        cert = evaluate_directional_certificate(
            pm_base.C_xy[i].cpu(), pm_base.B_xy[i].cpu(), A64, b64, z_star, rho=0.5, sigma=0.0
        )
        indep_max_ratio = max(indep_max_ratio, float(cert["contraction_ratio"].item()))
        hb_true = G4[i] @ b64
        indep_max_pred_err = max(indep_max_pred_err, float(torch.linalg.vector_norm(cert["Hv_hat"] - hb_true).item()))

    # 3. Three non-impersonation separation controls (#349 item 3):
    # (a) Permission/saturation-only change (identical realized x_real and y_true, zero sat + half confirmed)
    sat_zero = torch.zeros_like(sat_4)
    conf_half = torch.full_like(conf_ones, 0.5)
    pm_perm, bc_perm, _ = _replay(sat_seq=sat_zero, conf_seq=conf_half, mode="normal")
    perm_phys_diff = max(
        float((pm_perm.C_x - pm_base.C_x).abs().max().item()),
        float((pm_perm.C_xy - pm_base.C_xy).abs().max().item()),
        float((pm_perm.B_xy - pm_base.B_xy).abs().max().item()),
    )
    perm_auth_diff = float((bc_perm.mv_sat_ema - bc_base.mv_sat_ema).abs().max().item()) if bc_perm is not None else 0.0

    # (b) Stale-sample-only change (mark step t=3 stale `age=2.0` and perturb y_true[:, 3] by +5.0)
    age_stale = torch.zeros((4, T_hist, m), dtype=torch.float64)
    age_stale[:, 3, :] = 2.0
    y_stale_a = y_true.clone()
    y_stale_b = y_true.clone()
    y_stale_b[:, 3, :] += 5.0
    pm_sa, _, _ = _replay(y_seq=y_stale_a, age_seq=age_stale, mode="normal")
    pm_sb, _, _ = _replay(y_seq=y_stale_b, age_seq=age_stale, mode="normal")
    stale_phys_diff = max(
        float((pm_sa.C_xy - pm_sb.C_xy).abs().max().item()),
        float((pm_sa.B_xy - pm_sb.B_xy).abs().max().item()),
    )

    # 4. 4-regime closed-loop cost evaluation under reachable box [-s, +s]
    def _eval_action_cost(raw_act: torch.Tensor) -> dict[str, float]:
        x_exec = (raw_act.detach().cpu().to(torch.float64).clamp(-1.0, 1.0) * s).clamp(-1.0, 1.0)
        costs = []
        for wi in range(4):
            res = G4[wi] @ x_exec[wi] - b64
            costs.append(float((res.square().sum() + 0.25 * x_exec[wi].square().sum()) / (2.0 * m)))
        return {
            "J_sync_mean": 0.5 * (costs[0] + costs[1]),
            "J_indep_mean": 0.5 * (costs[2] + costs[3]),
            "J_per_world": costs,
        }

    _, _, a_swap = _replay(mode="swapped")
    _, _, a_clr = _replay(mode="cleared")
    # Matched-budget probe: same total realized step energy on all 4 worlds using a blind rank-1 excitation
    x_probe = x_real[0:1].expand(4, -1, -1).clone()
    y_probe = torch.matmul(x_probe, G4.transpose(-1, -2))
    _, _, a_probe = _replay(x_seq=x_probe, y_seq=y_probe, mode="normal")

    regimes = {
        "normal": _eval_action_cost(a_norm),
        "swapped": _eval_action_cost(a_swap),
        "cleared": _eval_action_cost(a_clr),
        "matched_budget_probe": _eval_action_cost(a_probe),
    }

    return {
        "m": m,
        "physical_slots": bool(physical_slots),
        "ranks_C_x": ranks_cx,
        "ranks_C_xy": ranks_cxy,
        "cb_norms": cb_norms,
        "certificate": {
            "sync_min_contraction_ratio": sync_min_ratio,
            "indep_max_contraction_ratio": indep_max_ratio,
            "indep_max_pred_err": indep_max_pred_err,
        },
        "separation": {
            "realized_rank_gap": ranks_cxy[2] - ranks_cxy[0],
            "permission_only_phys_diff": perm_phys_diff,
            "permission_only_auth_diff": perm_auth_diff,
            "stale_only_phys_diff": stale_phys_diff,
        },
        "regimes": regimes,
        "reference_bounds": cf["reference_bounds"],
        "gates": {
            "physical_rank_separated": (ranks_cx == [1, 1, m, m]) and (ranks_cxy == [1, 1, m, m]),
            "sync_cannot_contract": sync_min_ratio >= 1.0 - 1e-9,
            "indep_contracts_exact": (indep_max_ratio < 1e-9) and (indep_max_pred_err < 1e-9),
            "permission_isolated_from_phys": (perm_phys_diff == 0.0) and (perm_auth_diff > 0.0),
            "stale_isolated_from_phys": stale_phys_diff == 0.0,
        },
    }


__all__ = [
    "SUBSPACE_EVAL_STRUCTURES",
    "SUBSPACE_MOTHER_STRUCTURES",
    "SUBSPACE_TRAIN_STRUCTURES",
    "audit_mimo_subspace_indep_exc",
    "build_collinear_actuator_pair",
    "build_counterfactual_plant_pair",
    "build_cross_coupling_decision_holdout",
    "build_mimo_subspace_pair",
    "build_sat_mask_rank_inflation_counterfactual",
    "run_cross_coupling_decision_falsification",
    "run_five_way_belief_falsification",
    "run_mimo_subspace_falsification",
    "run_sat_mask_rank_falsification",
    "sample_subspace_mode_pair",
    "subspace_structure_signature",
    "subspace_ticket_digest",
    "verify_mimo_subspace_bounds",
    "verify_toy_ab_bounds",
]
