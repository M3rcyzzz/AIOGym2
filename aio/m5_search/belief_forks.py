"""Zero-Leakage Causal Eval Batch & POMDP Sister-Plant Belief Set (`aio/m5_search/belief_forks.py`).

Training/simulation-only module (ZERO deploy imports or deploy-controller dependencies!).

Guarantees:
  1. `make_causal_eval_batch`:
     - Calls `batch.freeze_at(fork_tick)` so ALL future scheduled SP, regime, parameter,
       declarative fault, curtailment cap, and wiring schedule events after `fork_tick`
       are strictly stripped.
     - Assigns a fresh domain-separated `search_seed` completely independent of `batch.seed`
       and recomputes `_rng_row_key` so all `repeat_k` candidates of the SAME unit `u` share
       the EXACT SAME SplitMix64 row key (Common Random Numbers for ultra-low variance).
  2. `build_belief_sister_worlds`:
     - Solves the POMDP / blind-control clairvoyance problem (Warrington et al., ICML 2021)
       AND the multi-MV partial-excitation / collinear-valve identifiability problem
       (`#591#issuecomment-7950125278`) by constructing `W = n_worlds` vectorized sister-plant
       gain hypotheses per unit on GPU via **public-history subspace reflection**:
         * Computes the strictly public canonical unknown-MV displacement Gram matrix
           `G = U_unk^T @ U_unk` from `prefix_exec_actions`, `mv_perm`, `start["u"]`,
           `c["slew"]`, `c["mvm"]`, and causal `<= fork_tick` command limits (ZERO hidden
           plant parameters, ZERO future events).
         * Decomposes `G` inside the unknown-prior MV subspace (`torch.linalg.eigh` in float64)
           to extract the unidentifiable / weakly-excited subspace projector `P_unid` (strict
           nullspace prioritized first, then weakly-excited directions, falling back cleanly
           to global `-K_unk` only when all unknown directions are full-rank excited).
         * Builds orthogonal reflections `R_sub = I - 2 * P_unid` (`w = 1`) and antipodal
           paired reflections / symmetric scale pairs strictly inside `P_unid` (`w >= 2`),
           setting `K_w = K @ R_w` on MV columns (`:nmv`) while keeping `w = 0`, known-prior
           MV columns, and DV columns bit-exact.
     - Adjusts plant `bias` at the equilibrium anchor so all sister worlds match `P^{(0)}`
       identically on any public trajectory orthogonal to `P_unid` (`0.000` replay residual,
       exact `50/50` posterior on unexcited or collinear MVs, zero sign leakage across MVs).
     - Replays `prefix_exec_actions` causally (zero future leakage, zero `batch.seed` use)
       to compute exact symmetric Bayesian posterior `belief_weights (B, W)` and Shannon
       `belief_entropy (B,)`, anchoring world `w = 0` strictly to caller's exact `sim_state`.
"""
from __future__ import annotations

import copy
from dataclasses import fields, replace
from typing import Literal, Optional, Sequence, Union

import torch
import torch.nn.functional as F

from aio.m4.m5_controller import build_prior_v2_from_public_obs
from hflash.core.limits import command_bounds
from hflash.core.linear_kernel import compute_y_true
from hflash.core.rng import _s64, compute_row_key, expand_unit_seeds
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import BIG, CapSpec, FaultSpec, ProcessBatch, SimState
from hflash.protocol.obs import unpermute_action
from hflash.wiring import ROLE_OUTER_PI_SP

# Domain-separation salt guaranteeing search PRNG streams are statistically independent
# of environment `batch.seed` even if a caller passes `search_seed == batch.seed`.
_SEARCH_SEED_SALT: int = _s64(0x5E4C4B01A7D39F25)

# Two-tier eigenvalue thresholds for partitioning the public unknown-MV excitation Gram matrix:
#   1. Strict nullspace (`<= max(NULL_ABS, NULL_REL * max_λ)`): exact unexcited MVs,
#      near-zero-init policy jitter, and collinear/synchronized MV difference directions.
#   2. Weakly-excited subspace (`<= max(WEAK_ABS, WEAK_REL * max_λ)`): used only when the
#      strict nullspace is empty so a strongly excited MV never leaks a weakly probed MV's sign.
_SUBSPACE_NULL_ABS_TOL: float = 1e-8
_SUBSPACE_NULL_REL_TOL: float = 1e-6
_SUBSPACE_WEAK_ABS_TOL: float = 1e-6
_SUBSPACE_WEAK_REL_TOL: float = 1e-3

# Symmetric magnitude schedule used in antipodal `(+s, -s)` pairs when `n_worlds` exceeds the
# number of distinct orthogonal `±1` sign-flip reflections on the unidentifiable subspace.
_SYMMETRIC_EXTRA_SCALES: tuple[float, ...] = (0.55, 1.45, 0.30, 1.85)


def _search_unit_seeds(
    search_seed: int,
    n_units: int,
    device: Union[str, torch.device],
) -> torch.Tensor:
    """Derive fresh per-unit int64 seeds `(n_units,)` purely from `search_seed`."""
    salted = _s64(int(search_seed)) ^ _SEARCH_SEED_SALT
    return expand_unit_seeds(salted, int(n_units), device)


def assign_crn_search_seeds(
    batch: ProcessBatch,
    *,
    n_units: int,
    group_size: int,
    search_seed: int,
) -> ProcessBatch:
    """Assign fresh CRN `search_seed` in-place on a freshly constructed `batch` of size `n_units * group_size`.

    All `group_size` entries belonging to unit `u` receive the EXACT SAME seed and `_rng_row_key`,
    while remaining 100% statistically independent of any original environment `batch.seed`.
    """
    b = int(n_units)
    g = int(group_size)
    if b * g != batch.n:
        raise ValueError(
            f"assign_crn_search_seeds size mismatch: n_units ({b}) * group_size ({g}) != batch.n ({batch.n})"
        )
    unit_seeds = _search_unit_seeds(int(search_seed), b, batch.device)
    rep_seeds = unit_seeds if g == 1 else unit_seeds.repeat_interleave(g)
    batch.seed = rep_seeds.clone()
    batch._rng_row_key = compute_row_key(batch.seed, batch.n, batch.device)
    return batch


@torch.no_grad()
def make_causal_eval_batch(
    batch: ProcessBatch,
    *,
    fork_tick: int,
    search_seed: int,
    repeat_k: int = 1,
) -> ProcessBatch:
    """Build a strictly causal, zero-future-leakage evaluation batch frozen at `fork_tick`.

    Args:
        batch: Source Hflash `ProcessBatch` of size `B`.
        fork_tick: Decision tick `t_f >= 0` at which all future SP/regime/parameter/fault/cap/wiring
            events are frozen and stripped.
        search_seed: Fresh integer PRNG seed for counterfactual future disturbance realizations.
            Guaranteed statistically independent of `batch.seed` (even if numerically equal).
        repeat_k: Number of candidate copies per unit (`>= 1`). All `repeat_k` copies of unit `u`
            share the EXACT SAME `_rng_row_key` (Common Random Numbers).

    Returns:
        Frozen `ProcessBatch` of size `B * repeat_k` in unit-major order `(u, k) -> u * repeat_k + k`.
    """
    k_fork = int(fork_tick)
    if k_fork < 0:
        raise ValueError(f"fork_tick must be >= 0, got {fork_tick!r}")
    rk = int(repeat_k)
    if rk < 1:
        raise ValueError(f"repeat_k must be >= 1, got {repeat_k!r}")

    frozen = batch.freeze_at(k_fork)
    if frozen.faults is not None and not bool(frozen.faults.active.any().item()):
        frozen.faults = None
    unit_seeds = _search_unit_seeds(int(search_seed), frozen.n, frozen.device)
    frozen.seed = unit_seeds
    frozen._rng_row_key = compute_row_key(unit_seeds, frozen.n, frozen.device)

    if rk == 1:
        return frozen

    idx = torch.arange(frozen.n, device=frozen.device, dtype=torch.long).repeat_interleave(rk)
    out = frozen.select_units(idx)
    # Explicitly assert/guarantee exact CRN seed & row-key replication across repeat_k
    out.seed = unit_seeds.repeat_interleave(rk).clone()
    out._rng_row_key = compute_row_key(out.seed, out.n, out.device)
    return out


def _is_all_mechanistic(batch: ProcessBatch) -> bool:
    """Return True iff `batch` has no linear `K` plant dynamics to perturb across sister worlds."""
    if "K" not in batch.lay:
        return True
    if batch._has_all_mech is True:
        return True
    if len(batch.mech_groups) == 0:
        return False
    if "mrow" in batch.c and "prc" in batch.c:
        return bool(((batch.c["prc"] <= 0) | (batch.c["mrow"] > 0)).all().item())
    return False


def _unpermute_mv_tensor(
    x_pub: torch.Tensor,
    mv_perm: Optional[torch.Tensor],
) -> torch.Tensor:
    """Map `(B, M)` or `(B, T, M)` tensor from public MV slot order to canonical MV order.

    Handles `mv_perm is None`, 1D `(M,)`, and batched 2D `(B, M)` cleanly without
    broadcasting ambiguity on 3D `(B, T, M)` sequences.
    """
    if mv_perm is None:
        return x_pub
    idx = mv_perm.to(device=x_pub.device, dtype=torch.long)
    if idx.ndim == 1:
        inv = torch.empty_like(idx)
        inv[idx] = torch.arange(idx.numel(), device=idx.device, dtype=idx.dtype)
        return x_pub.index_select(-1, inv)
    if idx.ndim != 2:
        return unpermute_action(x_pub, mv_perm)
    if x_pub.ndim == 2:
        out = torch.zeros_like(x_pub)
        return out.scatter(-1, idx, x_pub)
    if x_pub.ndim == 3:
        idx_3d = idx[:, None, :].expand_as(x_pub)
        out = torch.zeros_like(x_pub)
        return out.scatter(-1, idx_3d, x_pub)
    raise ValueError(f"_unpermute_mv_tensor expected 2D or 3D tensor, got shape {tuple(x_pub.shape)}")


def _compute_public_canon_mv_displacements(
    causal_pre: ProcessBatch,
    prefix_exec_actions: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct strictly public canonical MV displacements `u(t+1) - u(0)` (`(B, T_pre, nmv)` float64).

    Uses ONLY public quantities (`prefix_exec_actions`, `mv_perm`, `start["u"]`, `c["slew"]`,
    `c["mvm"]`, and strictly causal `<= fork_tick` public command bounds `[ulo, uhi]` &
    `cap.narrow_lim`). NEVER accesses hidden plant parameters (`K`, `gam`, `fs`, `fd`,
    `mv_gain`, `faults`, `seed`) or any event strictly after `fork_tick`.
    """
    dev = causal_pre.device
    b, t_pre, nmv = int(prefix_exec_actions.shape[0]), int(prefix_exec_actions.shape[1]), causal_pre.nmv
    a_pub = torch.nan_to_num(
        prefix_exec_actions.to(device=dev, dtype=torch.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    a_canon = _unpermute_mv_tensor(a_pub, causal_pre.mv_perm)

    u0 = causal_pre.start["u"].to(device=dev, dtype=torch.float64)
    sl_nom = causal_pre.c["slew"].to(device=dev, dtype=torch.float64)
    mvm = causal_pre.c["mvm"].to(device=dev, dtype=torch.float64)
    cap = causal_pre.cap

    u_cur = u0.clone()
    u_disp = torch.empty((b, t_pre, nmv), device=dev, dtype=torch.float64)
    for t in range(t_pre):
        t_task = causal_pre.task(causal_pre.seg_at(t), t)
        ulo_t = t_task["ulo"].to(device=dev, dtype=torch.float64)
        uhi_t = t_task["uhi"].to(device=dev, dtype=torch.float64)
        if cap is not None:
            cap_on = cap.active_at(t)
            nar = cap_on & cap.narrow_lim[:, None]
            ulo_t, uhi_t, _ = command_bounds(ulo_t, uhi_t, cap, nar, nar)
        uc = u_cur + a_canon[:, t, :] * sl_nom * mvm
        ut = torch.minimum(torch.maximum(uc, ulo_t), uhi_t)
        u_cur = u_cur + torch.minimum(torch.maximum(ut - u_cur, -sl_nom), sl_nom) * mvm
        u_disp[:, t, :] = u_cur - u0
    return u_disp


def _extra_symmetric_scale(extra_idx: torch.Tensor) -> torch.Tensor:
    """Map integer overflow index `extra_idx >= 0` to positive scale magnitudes (float64)."""
    table = torch.tensor(_SYMMETRIC_EXTRA_SCALES, device=extra_idx.device, dtype=torch.float64)
    in_tbl = extra_idx < len(_SYMMETRIC_EXTRA_SCALES)
    idx_safe = extra_idx.clamp(0, len(_SYMMETRIC_EXTRA_SCALES) - 1)
    fallback = 0.40 + 0.25 * (extra_idx - len(_SYMMETRIC_EXTRA_SCALES) + 1).clamp_min(1).to(torch.float64)
    return torch.where(in_tbl, table[idx_safe], fallback)


def _build_subspace_reflection_matrices(
    unk_canon_mv: torch.Tensor,
    n_worlds: int,
    *,
    u_disp_canon: Optional[torch.Tensor] = None,
    null_abs_tol: float = _SUBSPACE_NULL_ABS_TOL,
    null_rel_tol: float = _SUBSPACE_NULL_REL_TOL,
    weak_abs_tol: float = _SUBSPACE_WEAK_ABS_TOL,
    weak_rel_tol: float = _SUBSPACE_WEAK_REL_TOL,
) -> torch.Tensor:
    """Build `(B, W, nmv, nmv)` float64 public-history subspace reflection matrices `R_bw`.

    For each unit `b`, forms the strictly public unknown-MV Gram matrix
    `G_unk = U_unk^T @ U_unk` in canonical `u`-displacement coordinates and partitions its
    unknown-subspace eigenspectrum into:
      - Strict nullspace (`λ_j <= max(null_abs_tol, null_rel_tol * max_λ)`)
      - Weakly-excited subspace (`λ_j <= max(weak_abs_tol, weak_rel_tol * max_λ)`)
    Prioritizes the strict nullspace if nonempty, else the weakly-excited subspace if
    nonempty, else falls back cleanly to the full unknown-MV subspace (global `-K_unk`).

    Guarantees:
      - `R_bw[:, 0] == I` (exact true plant).
      - `R_bw[:, 1] == I - 2 * P_sel` (basis-invariant orthogonal reflection `R^T = R, R^2 = I`).
      - Known-prior MV columns and strongly-excited unknown directions are preserved identically
        (`R_bw @ u_id == u_id`, `0.000` history replay residual on unexcited or collinear MVs).
      - Multi-world `w >= 2` uses antipodal pairs `(w=2m, w=2m+1)` strictly inside `P_sel`
        (distinct independent orthogonal sign-flip reflections across unidentifiable axes first,
        then symmetric `(+s, -s)` magnitude pairs when all `2^{k_sel}` sign patterns are used),
        so every even `W` has exact zero mean on `P_sel` and identical unordered world sets
        across reflected sister plants.
    """
    b, nmv = int(unk_canon_mv.shape[0]), int(unk_canon_mv.shape[1])
    w = int(n_worlds)
    dev = unk_canon_mv.device
    eye_m = torch.eye(nmv, device=dev, dtype=torch.float64)
    R_bw = eye_m[None, None, :, :].expand(b, w, nmv, nmv).clone()
    if w <= 1 or nmv == 0:
        return R_bw

    m_unk = unk_canon_mv.to(device=dev, dtype=torch.bool)
    m_known = ~m_unk
    n_unk = m_unk.sum(dim=-1)  # (B,) long

    if u_disp_canon is not None and int(u_disp_canon.shape[1]) > 0:
        U_unk = u_disp_canon.to(device=dev, dtype=torch.float64) * m_unk[:, None, :].to(torch.float64)
        G_unk = torch.matmul(U_unk.transpose(1, 2), U_unk)
        G_unk = 0.5 * (G_unk + G_unk.transpose(1, 2))
    else:
        G_unk = torch.zeros((b, nmv, nmv), device=dev, dtype=torch.float64)

    # Shift known-MV diagonal block strictly above the entire unknown PSD spectrum (`<= trace(G_unk)`),
    # keeping zero off-diagonal coupling so the first `n_unk` eigenpairs are guaranteed to span `m_unk`.
    tr_unk = G_unk.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(0.0)  # (B,)
    sentinel = 2.0 * tr_unk + 1.0  # (B,)
    G_shifted = G_unk + torch.diag_embed(m_known.to(torch.float64) * sentinel[:, None])

    eigvals, eigvecs = torch.linalg.eigh(G_shifted)  # ascending eigenvalues (B, nmv), cols (B, nmv, nmv)
    col_idx = torch.arange(nmv, device=dev, dtype=torch.long)[None, :]  # (1, nmv)
    is_unk_eig = col_idx < n_unk[:, None]  # (B, nmv)

    # Zero any numerical dust on known coordinates and renormalize active unknown eigenvectors
    V_unk = eigvecs * m_unk[:, :, None].to(torch.float64)
    v_norm = V_unk.norm(dim=1, keepdim=True).clamp_min(1e-12)
    V_unk = torch.where(is_unk_eig[:, None, :], V_unk / v_norm, torch.zeros_like(V_unk))

    eigvals_unk = torch.where(is_unk_eig, eigvals.clamp_min(0.0), torch.zeros_like(eigvals))
    max_lam = eigvals_unk.amax(dim=-1)  # (B,)

    tol_null = torch.maximum(
        torch.full_like(max_lam, float(null_abs_tol)),
        float(null_rel_tol) * max_lam,
    )
    tol_weak = torch.maximum(
        torch.full_like(max_lam, float(weak_abs_tol)),
        float(weak_rel_tol) * max_lam,
    )
    is_null = is_unk_eig & (eigvals_unk <= tol_null[:, None])
    is_weak = is_unk_eig & (eigvals_unk <= tol_weak[:, None])
    has_null = is_null.any(dim=-1)
    has_weak = is_weak.any(dim=-1)

    sel_mask = torch.where(
        has_null[:, None],
        is_null,
        torch.where(has_weak[:, None], is_weak, is_unk_eig),
    )  # (B, nmv), always contiguous prefix `0 .. k_sel - 1`
    k_sel = sel_mask.sum(dim=-1)  # (B,)

    V_sel = V_unk * sel_mask[:, None, :].to(torch.float64)  # (B, nmv, nmv)
    P_sel = torch.matmul(V_sel, V_sel.transpose(1, 2))  # (B, nmv, nmv)
    P_sel = 0.5 * (P_sel + P_sel.transpose(1, 2))

    # w = 1: exact basis-invariant orthogonal reflection `R_sub = I - 2 * P_sel`
    R_bw[:, 1] = eye_m[None, :, :] - 2.0 * P_sel

    if w > 2:
        # Antipodal pairs `(w = 2*m, w = 2*m + 1)` strictly within `V_sel`:
        # exhaust distinct independent ±1 sign patterns on `k_sel` axes first,
        # then symmetric (+mag, -mag) scale pairs.
        max_sign_pairs = torch.ones_like(k_sel) << (k_sel - 1).clamp(0, 30)  # 2^{k_sel - 1}
        bit_shift = (col_idx - 1).clamp(0, 30)  # (1, nmv)
        for pair_m in range(1, (w + 1) // 2):
            w_even = 2 * pair_m
            w_odd = w_even + 1
            use_sign = pair_m < max_sign_pairs  # (B,)
            # Axis 0 gets +1; axis r >= 1 gets -1 iff bit (r - 1) of pair_m is 1
            flip_r = ((pair_m >> bit_shift) & 1).bool() & (col_idx > 0)  # (1, nmv)
            s_orth = torch.where(flip_r, -torch.ones_like(eigvals_unk), torch.ones_like(eigvals_unk))
            extra_idx = (pair_m - max_sign_pairs).clamp_min(0)
            mag = _extra_symmetric_scale(extra_idx)[:, None].expand(b, nmv)
            s_even = torch.where(use_sign[:, None], s_orth, mag)

            delta_even = torch.where(sel_mask, s_even - 1.0, torch.zeros_like(s_even))
            R_even = eye_m[None, :, :] + torch.matmul(V_sel * delta_even[:, None, :], V_sel.transpose(1, 2))
            R_bw[:, w_even] = 0.5 * (R_even + R_even.transpose(1, 2))

            if w_odd < w:
                s_odd = -s_even
                delta_odd = torch.where(sel_mask, s_odd - 1.0, torch.zeros_like(s_odd))
                R_odd = eye_m[None, :, :] + torch.matmul(V_sel * delta_odd[:, None, :], V_sel.transpose(1, 2))
                R_bw[:, w_odd] = 0.5 * (R_odd + R_odd.transpose(1, 2))

    return R_bw


def _strip_future_events_for_prefix_replay(
    batch: ProcessBatch,
    *,
    fork_tick: int,
    replay_seed: int,
) -> ProcessBatch:
    """Clone `batch` for causal `t = 0 .. fork_tick - 1` replay with ZERO future events or `batch.seed`."""
    k_fork = int(fork_tick)
    dev = batch.device
    n = batch.n

    seg_tf = batch.seg_at(k_fork)  # (B,)
    future_seg = batch.seg_k > k_fork  # (B, nseg)
    seg_k_c = torch.where(future_seg, torch.full_like(batch.seg_k, BIG), batch.seg_k.clone())

    P_tf = batch.P[batch.ar, seg_tf][:, None, :].expand_as(batch.P)
    T_tf = batch.T[batch.ar, seg_tf][:, None, :].expand_as(batch.T)
    P_c = torch.where(future_seg[:, :, None], P_tf, batch.P).clone()
    T_c = torch.where(future_seg[:, :, None], T_tf, batch.T).clone()

    kinds_c = torch.where(future_seg, torch.full_like(batch.kinds, -1), batch.kinds.clone())
    ramp_c = torch.where(future_seg, torch.zeros_like(batch.ramp), batch.ramp.clone())
    hold_k_c = torch.where(future_seg, torch.zeros_like(batch.hold_k), batch.hold_k.clone())
    tgt_ramp_c = (
        torch.where(future_seg, torch.zeros_like(batch.tgt_ramp), batch.tgt_ramp.clone())
        if batch.tgt_ramp is not None
        else None
    )

    faults_c: Optional[FaultSpec] = None
    if batch.faults is not None:
        f = batch.faults
        # Mask any fault slot starting strictly after fork_tick so future faults never touch prefix replay
        keep_f = f.active & (f.k0 <= k_fork)
        if bool(keep_f.any().item()):
            faults_c = FaultSpec(
                active=keep_f.clone(),
                kind=f.kind.clone(),
                row_mask=f.row_mask.clone(),
                mv_mask=f.mv_mask.clone(),
                k0=torch.where(keep_f, f.k0, torch.zeros_like(f.k0)),
                dur=torch.where(keep_f, f.dur, torch.ones_like(f.dur)),
                param=torch.where(keep_f, f.param, torch.zeros_like(f.param)),
                flagged=f.flagged.clone(),
            )

    cap_c: Optional[CapSpec] = None
    if batch.cap is not None:
        cp = batch.cap
        keep_cp = cp.active & (cp.k0 <= k_fork)
        cap_c = CapSpec(
            active=keep_cp.clone(),
            k0=torch.where(keep_cp, cp.k0, torch.zeros_like(cp.k0)),
            dur=torch.where(keep_cp, cp.dur, torch.ones_like(cp.dur)),
            cap_lo=cp.cap_lo.clone(),
            cap_hi=cp.cap_hi.clone(),
            expose_obs=cp.expose_obs.clone(),
            narrow_lim=cp.narrow_lim.clone(),
        )

    wspec_c = None
    if batch.wiring_spec is not None:
        wspec_c = batch.wiring_spec.clone()
        if getattr(wspec_c, "auth_schedule", None) is not None:
            asch = wspec_c.auth_schedule
            keep_slot = asch.k0 <= k_fork
            keep_act = keep_slot.unsqueeze(-1) if asch.active.ndim == asch.k0.ndim + 1 else keep_slot
            asch.active = (asch.active & keep_act).clone()
            asch.k0 = torch.where(keep_slot, asch.k0, torch.zeros_like(asch.k0))
        if getattr(wspec_c, "readback_spec", None) is not None:
            rbs = wspec_c.readback_spec
            if hasattr(rbs, "active") and hasattr(rbs, "k0"):
                keep_slot_r = rbs.k0 <= k_fork
                keep_act_r = keep_slot_r.unsqueeze(-1) if rbs.active.ndim == rbs.k0.ndim + 1 else keep_slot_r
                rbs.active = (rbs.active & keep_act_r).clone()
                rbs.k0 = torch.where(keep_slot_r, rbs.k0, torch.zeros_like(rbs.k0))

    mg_c = []
    for g in batch.mech_groups:
        g_fut = future_seg[g.idx]  # (m, nseg)
        g_tf = g.P[g.ar, seg_tf[g.idx]][:, None, :].expand_as(g.P)
        g_P = torch.where(g_fut[:, :, None], g_tf, g.P).clone()
        mg_c.append(copy.copy(g))
        mg_c[-1].P = g_P

    unit_seeds = _search_unit_seeds(int(replay_seed), n, dev)
    out = ProcessBatch(
        n=n,
        dims=(batch.ncv, batch.nmv, batch.nd, batch.nq),
        P=P_c,
        lay=batch.lay,
        T=T_c,
        tlay=batch.tlay,
        c={k: v.clone() for k, v in batch.c.items()},
        start={k: v.clone() for k, v in batch.start.items()},
        seg_k=seg_k_c,
        kinds=kinds_c,
        ramp=ramp_c,
        hold_k=hold_k_c,
        k_first=batch.k_first.clamp_max(k_fork).clone(),
        settled_k=batch.settled_k.clamp_max(k_fork).clone(),
        tgt_ramp=tgt_ramp_c,
        s0=batch.s0,
        dmax=batch.dmax,
        seed=unit_seeds,
        mech_groups=mg_c,
        faults=faults_c,
        cap=cap_c,
        row_perm=batch.row_perm.clone() if batch.row_perm is not None else None,
        mv_perm=batch.mv_perm.clone() if batch.mv_perm is not None else None,
        blind=batch.blind,
        row_names=batch.row_names,
        mv_names=batch.mv_names,
        family_id=batch.family_id.clone() if batch.family_id is not None else None,
        meta=dict(batch.meta),
        wiring_spec=wspec_c,
    )
    out._has_non_monotone = batch._has_non_monotone
    out._has_all_mech = batch._has_all_mech
    return out


def _apply_sister_world_gain_mods(
    batch_bw: ProcessBatch,
    *,
    n_units: int,
    n_worlds: int,
    unk_canon_mv: torch.Tensor,
    R_bw: torch.Tensor,
    u_anchor_mv: torch.Tensor,
) -> ProcessBatch:
    """Right-multiply MV columns of `K` by `R_bw (B, W, nmv, nmv)` & re-anchor `bias` at `u_anchor_mv`.

    Args:
        batch_bw: Expanded `ProcessBatch` of size `B * W` (unit-major `(b, w) -> b * W + w`).
        n_units: `B`.
        n_worlds: `W`.
        unk_canon_mv: `(B, nmv)` bool mask in canonical (internal unpermuted) MV coordinates.
        R_bw: `(B, W, nmv, nmv)` float64 transformation matrices (`R_bw[:, 0] == I`, known MVs
            unchanged, unidentifiable unknown-MV subspace reflected via `I - 2 * P_unid`).
        u_anchor_mv: `(B, ncv, nmv)` or `(B, 1, nmv)` or `(B, nmv)` equilibrium MV flow anchor
            so holding `u == u_anchor` (or moving strictly orthogonal to `P_unid`) yields
            identical steady-state `fast` across all `W` worlds.
    """
    b = int(n_units)
    w = int(n_worlds)
    ncv, nmv, nu = batch_bw.ncv, batch_bw.nmv, batch_bw.nu
    nseg = batch_bw.nseg
    dev = batch_bw.device
    dt = batch_bw.dtype

    k_start, k_end, k_shape = batch_bw.lay["K"]
    assert k_shape == (ncv, nu), f"Unexpected K layout shape {k_shape}, expected {(ncv, nu)}"

    P_mod = batch_bw.P.clone()
    K_view = P_mod[:, :, k_start:k_end].view(b, w, nseg, ncv, nu)
    K_mv_orig = K_view[:, :, :, :, :nmv].clone()

    # Right-multiply K[:, :nmv] by R_bw in float64: (K @ R)[c, k] = sum_j K[c, j] * R[j, k]
    K_mv_f64 = K_mv_orig.to(dtype=torch.float64)
    R_mat = R_bw.to(device=dev, dtype=torch.float64)
    K_mv_rot = torch.matmul(K_mv_f64, R_mat[:, :, None, :, :]).to(dtype=dt)

    # Guarantee bit-exact preservation on world 0 and all known-prior MV columns!
    unk_m = unk_canon_mv.to(device=dev, dtype=torch.bool)[:, None, None, None, :]
    w_gt0 = (torch.arange(w, device=dev) > 0)[None, :, None, None, None]
    K_mv_new = torch.where(unk_m & w_gt0, K_mv_rot, K_mv_orig)
    K_view[:, :, :, :, :nmv] = K_mv_new

    # Joint `(K, kp)` reflection / negative-feedback stability on wired `outer_pi_sp` channels:
    # Any physically valid inner DCS PI loop regulating `c_in = inner_pv_idx` via bare valve `m`
    # satisfies `kp * K[c_in, m] > 0` (negative feedback). Flipping `K[:, m] -> -K[:, m]` without
    # reflecting `kp` turns the inner loop into runaway positive feedback even under Hold!
    # Adjusting `kp` jointly preserves exact nominal inner-loop gain `kp_new * K_new[c_in, m] == kp_0 * K_0[c_in, m]`
    # (reducing to exact `kp_new = -kp_0` on sign flips) while leaving `w = 0`, known MVs,
    # `direct_actuator`, and `built_in_sp` channels bit-exact untouched.
    if batch_bw.wiring_spec is not None and w > 1 and ncv > 0 and nmv > 0:
        wspec = batch_bw.wiring_spec.clone()
        role_bw = wspec.role_id.to(device=dev).view(b, w, nmv)
        pv_bw = wspec.inner_pv_idx.to(device=dev, dtype=torch.long).view(b, w, nmv)
        kp_bw = wspec.kp.to(device=dev, dtype=torch.float64).view(b, w, nmv)
        is_outer = (role_bw == ROLE_OUTER_PI_SP) & (pv_bw >= 0) & (pv_bw < ncv)
        if "mvm" in batch_bw.c:
            is_outer = is_outer & (batch_bw.c["mvm"].to(device=dev).view(b, w, nmv) > 0.5)
        unk_bw = unk_canon_mv.to(device=dev, dtype=torch.bool)[:, None, :].expand(b, w, nmv)
        w_gt0_bw = (torch.arange(w, device=dev) > 0)[None, :, None]
        mod_kp_mask = is_outer & unk_bw & w_gt0_bw
        if bool(mod_kp_mask.any().item()):
            seg0 = max(0, min(int(batch_bw.s0), nseg - 1))
            pv_safe = pv_bw.clamp(0, ncv - 1)[:, :, None, :]  # (B, W, 1, nmv)
            k_old_in = torch.gather(K_mv_f64[:, :, seg0, :, :], 2, pv_safe).squeeze(2)  # (B, W, nmv)
            k_new_in = torch.gather(K_mv_new.to(dtype=torch.float64)[:, :, seg0, :, :], 2, pv_safe).squeeze(2)
            loop_gain_0 = kp_bw * k_old_in
            valid_old = k_old_in.abs() > 1e-6
            valid_new = k_new_in.abs() > 1e-6
            kp_cap = torch.maximum(torch.full_like(kp_bw, 2.0), 2.5 * kp_bw.abs())
            k_new_safe = torch.where(valid_new, k_new_in, torch.ones_like(k_new_in))
            kp_raw = (loop_gain_0 / k_new_safe).clamp(-kp_cap, kp_cap)
            kp_upd = torch.where(valid_old, torch.where(valid_new, kp_raw, torch.zeros_like(kp_bw)), kp_bw)
            wspec.kp = (
                torch.where(mod_kp_mask, kp_upd, kp_bw)
                .to(device=wspec.kp.device, dtype=wspec.kp.dtype)
                .reshape(b * w, nmv)
            )
            batch_bw.wiring_spec = wspec

    anchor = u_anchor_mv.to(device=dev, dtype=torch.float64)
    if anchor.ndim == 2:
        anchor = anchor[:, None, :]  # (B, 1, nmv)
    # (B, W, nseg, ncv) — identically 0 on w=0 and known MVs!
    dK_f64 = K_mv_new.to(dtype=torch.float64) - K_mv_f64
    delta_bias = (dK_f64 * anchor[:, None, None, :, :]).sum(dim=-1).to(dtype=dt)

    if "bias" in batch_bw.lay:
        b_start, b_end, b_shape = batch_bw.lay["bias"]
        assert b_shape == (ncv,), f"Unexpected bias layout shape {b_shape}, expected {(ncv,)}"
        bias_view = P_mod[:, :, b_start:b_end].view(b, w, nseg, ncv)
        bias_view.sub_(delta_bias)
    elif "bias" in batch_bw.c:
        c_mod = dict(batch_bw.c)
        c_bias = batch_bw.c["bias"].clone()
        c_bias.view(b, w, ncv).sub_(delta_bias[:, :, 0, :])
        c_mod["bias"] = c_bias
        batch_bw.c = c_mod

    batch_bw.P = P_mod
    return batch_bw


def _anchor_world0_and_superpose(
    *,
    sister_frozen: ProcessBatch,
    sim_state: SimState,
    replayed_state_bw: SimState,
    n_units: int,
    n_worlds: int,
) -> SimState:
    """Anchor `w = 0` strictly to caller's `sim_state` and merge sister states `w >= 1` cleanly.

    Uses exact linear superposition of `(replayed[w] - replayed[0])` onto `sim_state` so:
      - World `w = 0` is bit-exact `sim_state` (zero drift).
      - Exact real exogenous disturbances `(ou, d, od, cn)` and runtime protocol/auth/queue
        states (`in_flight`, `remote_auth`, `local_manual`, `auth_epoch`, `effective_sp`, ...)
        are preserved identically across all `W` worlds, guaranteeing exact zero blind leakage
        on quiet/unexcited histories even under `calm=False` noisy rollouts or runtime auth changes.
      - Exact counterfactual MV-excitation state differences (including `outer_pi_sp` inner-PI
        `integrator`, `drive_cmd`, and physical actuator states `u, ua, xv, buf, sr, si`) are
        preserved on excited histories (recovering exact `replayed[w]` when `calm=True`).
    """
    b = int(n_units)
    w = int(n_worlds)
    dev = sister_frozen.device
    idx_bw = torch.arange(b, device=dev, dtype=torch.long).repeat_interleave(w)
    sim_bw = sim_state.select_units(idx_bw)
    is_w0 = (torch.arange(b * w, device=dev, dtype=torch.long) % w) == 0

    def _delta(t: torch.Tensor) -> torch.Tensor:
        t_bw = t.view(b, w, *t.shape[1:])
        return (t_bw - t_bw[:, :1]).reshape_as(t)

    dv = _delta(replayed_state_bw.v)
    dl1 = _delta(replayed_state_bw.l1)
    dl2 = _delta(replayed_state_bw.l2)
    dfl = _delta(replayed_state_bw.fl)
    dprev_y = _delta(replayed_state_bw.prev_y)

    # Zero delta on mechanistic rows if hybrid batch
    non_mech_unit: Optional[torch.Tensor] = None
    if sister_frozen.mech_groups and "mrow" in sister_frozen.c:
        non_mech = (sister_frozen.c["mrow"] <= 0).to(dv.dtype)
        dv = dv * non_mech
        dl1 = dl1 * non_mech
        dl2 = dl2 * non_mech
        dfl = dfl * non_mech
        dprev_y = dprev_y * non_mech
        non_mech_unit = (sister_frozen.c["mrow"] <= 0).all(dim=-1).to(dv.dtype)

    v_new = (sim_bw.v + dv).clamp(-60.0, 60.0)
    l1_new = sim_bw.l1 + dl1
    l2_new = sim_bw.l2 + dl2
    fl_new = sim_bw.fl + dfl

    m_cv = is_w0[:, None]
    is_wired = sister_frozen.wiring_spec is not None
    if is_wired:
        # On wired plants, inner-PI (`outer_pi_sp`) feedback can cause actuator/filter states
        # `(u, ua, xv, buf, sr, si, integrator, drive_cmd)` to diverge across sister worlds on
        # excited histories while remaining identically 0 delta on unexcited/direct channels.
        du = _delta(replayed_state_bw.u)
        dprev_u = _delta(replayed_state_bw.prev_u)
        dua = _delta(replayed_state_bw.ua)
        dxv = _delta(replayed_state_bw.xv)
        dbuf = _delta(replayed_state_bw.buf)
        dsr = _delta(replayed_state_bw.sr)
        dsi = _delta(replayed_state_bw.si)
        if non_mech_unit is not None:
            du = du * non_mech_unit[:, None]
            dprev_u = dprev_u * non_mech_unit[:, None]
            dua = dua * non_mech_unit[:, None]
            dxv = dxv * non_mech_unit[:, None]
            dbuf = dbuf * non_mech_unit[:, None, None]
            dsr = dsr * non_mech_unit[:, None, None, None]
            dsi = dsi * non_mech_unit[:, None, None, None]

        m_mv = is_w0[:, None]
        m_buf = is_w0[:, None, None]
        m_sr = is_w0[:, None, None, None]
        u_out = torch.where(m_mv, sim_bw.u, (sim_bw.u + du).clamp(0.0, 1.0))
        prev_u_out = torch.where(m_mv, sim_bw.prev_u, (sim_bw.prev_u + dprev_u).clamp(0.0, 1.0))
        ua_out = torch.where(m_mv, sim_bw.ua, (sim_bw.ua + dua).clamp(0.0, 1.0))
        xv_out = torch.where(m_mv, sim_bw.xv, (sim_bw.xv + dxv).clamp(0.0, 1.0))
        if sim_bw.prev_xv is not None and replayed_state_bw.prev_xv is not None:
            dprev_xv = _delta(replayed_state_bw.prev_xv)
            if non_mech_unit is not None:
                dprev_xv = dprev_xv * non_mech_unit[:, None]
            prev_xv_out: Optional[torch.Tensor] = torch.where(
                m_mv, sim_bw.prev_xv, (sim_bw.prev_xv + dprev_xv).clamp(0.0, 1.0)
            )
        else:
            prev_xv_out = sim_bw.prev_xv
        buf_out = torch.where(m_buf, sim_bw.buf, sim_bw.buf + dbuf)
        sr_out = torch.where(m_sr, sim_bw.sr, sim_bw.sr + dsr)
        si_out = torch.where(m_sr, sim_bw.si, sim_bw.si + dsi)

        ws_s0 = sim_bw.wiring_state
        ws_rep = replayed_state_bw.wiring_state
        if ws_s0 is not None and ws_rep is not None:
            d_int = _delta(ws_rep.integrator.to(ws_s0.integrator.device, ws_s0.integrator.dtype))
            d_drv = _delta(ws_rep.drive_cmd.to(ws_s0.drive_cmd.device, ws_s0.drive_cmd.dtype))
            d_pdrv = _delta(ws_rep.prev_drive_cmd.to(ws_s0.prev_drive_cmd.device, ws_s0.prev_drive_cmd.dtype))
            if non_mech_unit is not None:
                nm_ws = non_mech_unit.to(ws_s0.integrator.device, ws_s0.integrator.dtype)[:, None]
                d_int = d_int * nm_ws
                d_drv = d_drv * nm_ws
                d_pdrv = d_pdrv * nm_ws
            m_ws = is_w0.to(ws_s0.integrator.device)[:, None]
            ws_out = replace(
                ws_s0,
                integrator=torch.where(m_ws, ws_s0.integrator, ws_s0.integrator + d_int),
                drive_cmd=torch.where(m_ws, ws_s0.drive_cmd, (ws_s0.drive_cmd + d_drv).clamp(0.0, 1.0)),
                prev_drive_cmd=torch.where(m_ws, ws_s0.prev_drive_cmd, (ws_s0.prev_drive_cmd + d_pdrv).clamp(0.0, 1.0)),
                actual_pos=torch.where(
                    m_ws, ws_s0.actual_pos, xv_out.to(ws_s0.actual_pos.device, ws_s0.actual_pos.dtype)
                ),
            )
        else:
            ws_out = ws_s0 if ws_s0 is not None else ws_rep
    else:
        buf_out = sim_bw.buf
        u_out = sim_bw.u
        prev_u_out = sim_bw.prev_u
        ua_out = sim_bw.ua
        xv_out = sim_bw.xv
        prev_xv_out = sim_bw.prev_xv
        sr_out = sim_bw.sr
        si_out = sim_bw.si
        ws_out = sim_bw.wiring_state

    P_f = sister_frozen.params(torch.zeros((b * w,), dtype=torch.long, device=dev))
    yt_new = compute_y_true(
        v_new,
        P_f,
        sim_bw.d,
        sister_frozen.c,
        nd=sister_frozen.nd,
        use_non_monotone=sister_frozen._has_non_monotone,
        buf=buf_out,
        nmv=sister_frozen.nmv,
    )
    y_shift = yt_new - sim_bw.yt

    # Guarantee w=0 is bit-exact sim_state (zero floating-point rounding drift!)
    v_out = torch.where(m_cv, sim_bw.v, v_new)
    l1_out = torch.where(m_cv, sim_bw.l1, l1_new)
    l2_out = torch.where(m_cv, sim_bw.l2, l2_new)
    fl_out = torch.where(m_cv, sim_bw.fl, fl_new)
    yt_out = torch.where(m_cv, sim_bw.yt, yt_new)
    ys_out = torch.where(m_cv, sim_bw.ys, sim_bw.ys + y_shift)
    y_out = torch.where(m_cv, sim_bw.y, sim_bw.y + y_shift)
    prev_y_out = torch.where(m_cv, sim_bw.prev_y, sim_bw.prev_y + dprev_y)
    last_out = torch.where(m_cv, sim_bw.last, sim_bw.last + y_shift)
    held_out = torch.where(m_cv, sim_bw.held, sim_bw.held + y_shift)
    pend_out = torch.where(m_cv, sim_bw.pend, sim_bw.pend + y_shift)

    if is_wired:
        return sim_bw.replace(
            u=u_out,
            prev_u=prev_u_out,
            ua=ua_out,
            xv=xv_out,
            prev_xv=prev_xv_out,
            buf=buf_out,
            sr=sr_out,
            si=si_out,
            v=v_out,
            l1=l1_out,
            l2=l2_out,
            fl=fl_out,
            yt=yt_out,
            ys=ys_out,
            y=y_out,
            prev_y=prev_y_out,
            last=last_out,
            held=held_out,
            pend=pend_out,
            wiring_state=ws_out,
        )

    return sim_bw.replace(
        v=v_out,
        l1=l1_out,
        l2=l2_out,
        fl=fl_out,
        yt=yt_out,
        ys=ys_out,
        y=y_out,
        prev_y=prev_y_out,
        last=last_out,
        held=held_out,
        pend=pend_out,
    )


def _snap_ulp_tied_world_preds(y_pred: torch.Tensor, tol: float = 1e-4) -> torch.Tensor:
    """Symmetrically snap FP32 ULP-identical world predictions `(B, W, C)` to their cluster mean.

    Prevents observation noise (`calm=False`) and normalized-CV scaling (`1/scale` up to ~50x)
    from amplifying few-ULP FP32 arithmetic differences between mathematically identical sister
    worlds (e.g., `(+K*u - bias)` vs `(-K*u + bias)`) into `~1e-7` posterior weight skew that
    multiplies large single-world gradients into `~1e-5` blind leakage.
    """
    if int(y_pred.shape[1]) <= 1:
        return y_pred
    same_w = (y_pred[:, :, None, :] - y_pred[:, None, :, :]).abs() <= float(tol)
    same_f = same_w.to(dtype=y_pred.dtype)
    return (y_pred[:, None, :, :] * same_f).sum(dim=2) / same_f.sum(dim=2).clamp_min(1.0)


@torch.no_grad()
def prune_collapsed_sister_worlds(
    sister_batch_bw: ProcessBatch,
    sister_state_bw: SimState,
    belief_weights: torch.Tensor,
    belief_entropy: torch.Tensor,
    *,
    w0_threshold: float = 0.995,
    max_entropy: float = 0.04,
) -> tuple[ProcessBatch, SimState, torch.Tensor, torch.Tensor, bool]:
    """Safely drop dead sister worlds (`W -> 1`) ONLY when EVERY unit in the batch has collapsed onto `w = 0`.

    Triggers iff `W >= 2`, `all(belief_weights[:, 0] >= w0_threshold)`, and
    `all(belief_entropy < max_entropy)`. NEVER triggers if ANY unit retains uncertainty
    (`w_0 < w0_threshold` or `belief_entropy >= max_entropy`), guaranteeing strict Art. 3
    POMDP invariance on partially-identified or blind units while giving a clean ~2x speedup
    once historical excitation has fully resolved gain signs across the batch.
    """
    b = int(belief_weights.shape[0])
    w = int(belief_weights.shape[1]) if belief_weights.ndim >= 2 else 1
    if w <= 1 or b <= 0:
        return sister_batch_bw, sister_state_bw, belief_weights, belief_entropy, False

    w0 = belief_weights[:, 0]
    all_collapsed = bool(
        (
            torch.isfinite(w0)
            & torch.isfinite(belief_entropy)
            & (w0 >= float(w0_threshold))
            & (belief_entropy < float(max_entropy))
        )
        .all()
        .item()
    )
    if not all_collapsed:
        return sister_batch_bw, sister_state_bw, belief_weights, belief_entropy, False

    idx_w0 = torch.arange(0, b * w, w, device=sister_batch_bw.device, dtype=torch.long)
    pruned_batch = sister_batch_bw.select_units(idx_w0)
    pruned_state = sister_state_bw.select_units(idx_w0)
    pruned_weights = torch.ones((b, 1), device=belief_weights.device, dtype=belief_weights.dtype)
    pruned_entropy = torch.zeros((b,), device=belief_entropy.device, dtype=belief_entropy.dtype)
    return pruned_batch, pruned_state, pruned_weights, pruned_entropy, True


@torch.no_grad()
def build_belief_sister_worlds(
    batch: ProcessBatch,
    sim_state: Optional[SimState] = None,
    *,
    fork_tick: int = 0,
    prior: Optional[torch.Tensor] = None,
    unpaired_obs: bool = False,
    n_worlds: int = 2,
    obs_sigma: float = 0.15,
    prefix_exec_actions: Optional[torch.Tensor] = None,
    prefix_true_obs_y: Optional[torch.Tensor] = None,
    prefix_valid_cv: Optional[torch.Tensor] = None,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast",
    device: Optional[Union[str, torch.device]] = None,
    search_seed: Optional[int] = None,
    prune_collapsed_worlds: bool = False,
    prune_w0_threshold: float = 0.995,
    prune_max_entropy: float = 0.04,
) -> tuple[ProcessBatch, SimState, torch.Tensor, torch.Tensor]:
    """Build vectorized POMDP sister-plant belief worlds `(B * W)` & exact Bayesian posterior weights.

    Args:
        batch: Source `ProcessBatch` of size `B`.
        sim_state: Current `SimState` at `fork_tick` (if None, resets frozen batch cleanly).
        fork_tick: Decision tick `t_f >= 0`.
        prior: Optional `(B, C, M, 3)` public edge prior `(possible_link, signed_dir, dir_known)`.
        unpaired_obs: If True, all active MVs are treated as unknown-prior (`prior_mode="none"`).
        n_worlds: Number of sister-plant worlds `W` per unit (returns `W = 1` fast path if `<= 1`,
            no unknown-prior MVs, or pure mechanistic batch without linear `K`).
        obs_sigma: Observation likelihood std in normalized CV coordinates (`> 0`).
        prefix_exec_actions: Optional `(B, T_pre, M)` public executed actions for `t = 0 .. T_pre - 1`.
        prefix_true_obs_y: Optional `(B, T_pre, C)` public normalized CV observations `obs["cv_value"]`.
        prefix_valid_cv: Optional `(B, T_pre, C)` valid controlled-CV mask (0/1 or bool).
        guard_mode: Hflash integration guard mode for prefix replay.
        device: Target device for returned `belief_weights` and `belief_entropy`.
        search_seed: Optional seed for causal prefix replay (never touches `batch.seed`).

    Returns:
        `(sister_batch_bw, sister_sim_state_bw, belief_weights, belief_entropy)`:
          - `sister_batch_bw`: Frozen `ProcessBatch` of size `B * W` in unit-major `(b, w)` order.
          - `sister_sim_state_bw`: Consistent `SimState` of size `B * W` at `fork_tick` (`w=0` exact).
          - `belief_weights`: `(B, W)` float32 posterior weights summing to `1.0`.
          - `belief_entropy`: `(B,)` float32 Shannon entropy in nats.
    """
    k_fork = int(fork_tick)
    if k_fork < 0:
        raise ValueError(f"fork_tick must be >= 0, got {fork_tick!r}")
    b = batch.n
    sim_dev = batch.device
    out_dev = torch.device(device) if device is not None else sim_dev
    w_req = max(1, int(n_worlds))

    frozen = batch.freeze_at(k_fork)
    if frozen.faults is not None and not bool(frozen.faults.active.any().item()):
        frozen.faults = None
    st_cur = hflash_reset(frozen, calm=True) if sim_state is None else sim_state.clone()

    # Fast path 1: single world or pure mechanistic batch without linear K layout
    if w_req <= 1 or _is_all_mechanistic(frozen):
        return (
            frozen,
            st_cur,
            torch.ones((b, 1), device=out_dev, dtype=torch.float32),
            torch.zeros((b,), device=out_dev, dtype=torch.float32),
        )

    # Determine per-unit unknown-prior MVs in PUBLIC coordinates
    if unpaired_obs:
        if prior is not None:
            active_pub_mv = (prior.to(device=sim_dev)[..., 0] > 0.5).any(dim=1)
        else:
            obs_f = hflash_observe(frozen, st_cur, k_fork, units="normalized", unpaired=True)
            active_pub_mv = obs_f["mv_mask"].to(device=sim_dev) > 0.5
        unk_pub_mv = active_pub_mv
    else:
        if prior is None:
            obs_f = hflash_observe(frozen, st_cur, k_fork, units="normalized", unpaired=False)
            prior_use = build_prior_v2_from_public_obs(obs_f, is_paired=True, device=sim_dev, unbatched=False)
        else:
            prior_use = prior.to(device=sim_dev, dtype=torch.float32)
        possible = prior_use[..., 0] > 0.5
        signed = prior_use[..., 1].abs() > 0.5
        known = prior_use[..., 2] > 0.5
        active_pub_mv = possible.any(dim=1)
        mv_has_known = (possible & known & signed).any(dim=1)
        unk_pub_mv = active_pub_mv & (~mv_has_known)

    # Fast path 2: ZERO units have unknown-prior MVs
    if not bool(unk_pub_mv.any().item()):
        return (
            frozen,
            st_cur,
            torch.ones((b, 1), device=out_dev, dtype=torch.float32),
            torch.zeros((b,), device=out_dev, dtype=torch.float32),
        )

    # Map public unknown-MV mask -> canonical internal MV indices matching `batch.P["K"][:, :, :nmv]`
    unk_canon_mv = _unpermute_mv_tensor(
        unk_pub_mv.to(device=sim_dev, dtype=torch.float32),
        frozen.mv_perm,
    ) > 0.5
    if "mvm" in frozen.c:
        unk_canon_mv = unk_canon_mv & (frozen.c["mvm"].to(device=sim_dev) > 0.5)
    if not bool(unk_canon_mv.any().item()):
        return (
            frozen,
            st_cur,
            torch.ones((b, 1), device=out_dev, dtype=torch.float32),
            torch.zeros((b,), device=out_dev, dtype=torch.float32),
        )
    unit_has_unknown = unk_canon_mv.any(dim=1)  # (B,) bool

    w = w_req
    idx_bw = torch.arange(b, device=sim_dev, dtype=torch.long).repeat_interleave(w)
    sister_frozen = frozen.select_units(idx_bw)

    has_prefix = (
        prefix_exec_actions is not None
        and isinstance(prefix_exec_actions, torch.Tensor)
        and prefix_exec_actions.ndim == 3
        and int(prefix_exec_actions.shape[1]) > 0
    )

    if not has_prefix:
        # Cold start / zero history: anchor bias at current `sim_state` mode so holding a=0 has zero jump!
        P_f = frozen.params(torch.zeros((b,), dtype=torch.long, device=sim_dev))
        cr = torch.stack((P_f["c0r"], P_f["c1r"]), dim=-1)
        ci = torch.stack((P_f["c0i"], P_f["c1i"]), dim=-1)
        mode_now = (cr * st_cur.sr - ci * st_cur.si).sum(dim=-1)  # (B, ncv, nu)
        u_anchor_mv = mode_now[:, :, : frozen.nmv]  # (B, ncv, nmv)
        R_bw = _build_subspace_reflection_matrices(unk_canon_mv, w, u_disp_canon=None)
        sister_frozen = _apply_sister_world_gain_mods(
            sister_frozen,
            n_units=b,
            n_worlds=w,
            unk_canon_mv=unk_canon_mv,
            R_bw=R_bw,
            u_anchor_mv=u_anchor_mv,
        )
        sister_state = st_cur.select_units(idx_bw)
        if sister_frozen.wiring_spec is not None and sister_state.wiring_state is not None and w > 1:
            # Bumplessly re-anchor inner-PI integrator on cold-start forks where `kp_w != kp_0` and `err != 0`.
            wspec_c = sister_frozen.wiring_spec
            ws_c = sister_state.wiring_state
            nmv_c = sister_frozen.nmv
            ncv_c = sister_frozen.ncv
            if nmv_c > 0 and ncv_c > 0:
                kp_bw = wspec_c.kp.to(device=ws_c.integrator.device, dtype=ws_c.integrator.dtype).view(b, w, nmv_c)
                dkp = (kp_bw[:, :1, :] - kp_bw).reshape(b * w, nmv_c)
                is_outer_c = (
                    (wspec_c.role_id.to(ws_c.integrator.device) == ROLE_OUTER_PI_SP)
                    & (wspec_c.inner_pv_idx.to(ws_c.integrator.device) >= 0)
                    & (wspec_c.inner_pv_idx.to(ws_c.integrator.device) < ncv_c)
                )
                if bool((is_outer_c & (dkp.abs() > 1e-12)).any().item()):
                    pv_idx_c = wspec_c.inner_pv_idx.to(ws_c.integrator.device).clamp(0, ncv_c - 1)
                    pv_cur = torch.gather(
                        sister_state.yt.to(device=ws_c.integrator.device, dtype=ws_c.integrator.dtype),
                        1,
                        pv_idx_c,
                    )
                    err_c = ws_c.effective_sp.to(ws_c.integrator.dtype) - pv_cur
                    t_f = sister_frozen.task(torch.zeros((b * w,), dtype=torch.long, device=sim_dev))
                    u_lo_c = t_f["ulo"].to(device=ws_c.integrator.device, dtype=ws_c.integrator.dtype).clamp(0.0, 1.0)
                    u_hi_c = t_f["uhi"].to(device=ws_c.integrator.device, dtype=ws_c.integrator.dtype).clamp(0.0, 1.0)
                    int_adj = (ws_c.integrator + dkp * err_c).clamp(u_lo_c, u_hi_c)
                    is_w0_c = (torch.arange(b * w, device=ws_c.integrator.device) % w) == 0
                    upd_m = is_outer_c & (~is_w0_c[:, None])
                    sister_state = sister_state.replace(
                        wiring_state=replace(ws_c, integrator=torch.where(upd_m, int_adj, ws_c.integrator))
                    )

        w_unif = torch.full((b, w), 1.0 / float(w), device=sim_dev, dtype=torch.float64)
        w_det = torch.zeros((b, w), device=sim_dev, dtype=torch.float64)
        w_det[:, 0] = 1.0
        w_post = torch.where(unit_has_unknown[:, None], w_unif, w_det)
        entropy = -(w_post * torch.log(w_post.clamp_min(1e-12))).sum(dim=-1)
        bw_out = w_post.to(device=out_dev, dtype=torch.float32)
        ent_out = entropy.to(device=out_dev, dtype=torch.float32)
        if prune_collapsed_worlds:
            sister_frozen, sister_state, bw_out, ent_out, _ = prune_collapsed_sister_worlds(
                sister_frozen,
                sister_state,
                bw_out,
                ent_out,
                w0_threshold=prune_w0_threshold,
                max_entropy=prune_max_entropy,
            )
        return (
            sister_frozen,
            sister_state,
            bw_out,
            ent_out,
        )

    # Prefix history replay (T_pre > 0): strictly causal, zero future leakage, calm noise-free likelihoods
    assert prefix_exec_actions is not None
    t_pre = int(prefix_exec_actions.shape[1])
    if prefix_exec_actions.shape[0] != b or prefix_exec_actions.shape[2] != batch.nmv:
        raise ValueError(
            f"prefix_exec_actions shape {tuple(prefix_exec_actions.shape)} != {(b, t_pre, batch.nmv)}"
        )

    replay_seed = 0 if search_seed is None else int(search_seed)
    causal_pre = _strip_future_events_for_prefix_replay(batch, fork_tick=k_fork, replay_seed=replay_seed)
    sister_replay = causal_pre.select_units(idx_bw)

    # Strictly public canonical unknown-MV excitation Gram matrix & subspace reflection `R_sub = I - 2 * P_unid`
    u_disp_canon = _compute_public_canon_mv_displacements(causal_pre, prefix_exec_actions)
    R_bw = _build_subspace_reflection_matrices(unk_canon_mv, w, u_disp_canon=u_disp_canon)

    # Equilibrium anchor at t=0 (`start["ue"]`) shared identically across replay and frozen rollout
    ue0 = batch.start["ue"].to(device=sim_dev, dtype=frozen.dtype)  # (B, nmv)
    sister_replay = _apply_sister_world_gain_mods(
        sister_replay,
        n_units=b,
        n_worlds=w,
        unk_canon_mv=unk_canon_mv,
        R_bw=R_bw,
        u_anchor_mv=ue0,
    )
    sister_frozen = _apply_sister_world_gain_mods(
        sister_frozen,
        n_units=b,
        n_worlds=w,
        unk_canon_mv=unk_canon_mv,
        R_bw=R_bw,
        u_anchor_mv=ue0,
    )

    st_w = hflash_reset(sister_replay, calm=True)
    sq_err_sum = torch.zeros((b, w), device=sim_dev, dtype=torch.float64)
    valid_count = torch.zeros((b, 1), device=sim_dev, dtype=torch.float64)
    ncv = batch.ncv

    has_true_y = (
        prefix_true_obs_y is not None
        and isinstance(prefix_true_obs_y, torch.Tensor)
        and prefix_true_obs_y.ndim == 3
        and int(prefix_true_obs_y.shape[1]) >= t_pre
    )
    has_valid_m = (
        prefix_valid_cv is not None
        and isinstance(prefix_valid_cv, torch.Tensor)
        and prefix_valid_cv.ndim == 3
        and int(prefix_valid_cv.shape[1]) >= t_pre
    )

    for t in range(t_pre):
        if has_true_y:
            assert prefix_true_obs_y is not None
            obs_w_t = hflash_observe(sister_replay, st_w, t, units="normalized", unpaired=unpaired_obs)
            y_pred_t = _snap_ulp_tied_world_preds(obs_w_t["cv_value"].view(b, w, ncv).to(dtype=torch.float64))
            y_true_t = prefix_true_obs_y[:, t, :].to(device=sim_dev, dtype=torch.float64)[:, None, :]
            if has_valid_m:
                assert prefix_valid_cv is not None
                v_mask_t = (prefix_valid_cv[:, t, :].to(device=sim_dev) > 0.5).to(torch.float64)[:, None, :]
            else:
                cm_t = obs_w_t["cv_mask"].view(b, w, ncv)[:, :1, :] > 0.5
                dv_t = obs_w_t["cv_is_dv"].view(b, w, ncv)[:, :1, :] <= 0.5
                v_mask_t = (cm_t & dv_t).to(torch.float64)
            diff = torch.nan_to_num(y_pred_t - y_true_t, nan=0.0, posinf=0.0, neginf=0.0)
            sq_err_sum = sq_err_sum + ((diff * diff) * v_mask_t).sum(dim=-1)
            valid_count = valid_count + v_mask_t.sum(dim=-1)

        act_t = (
            prefix_exec_actions[:, t, :]
            .to(device=sim_dev, dtype=sister_replay.dtype)
            .repeat_interleave(w, dim=0)
        )
        st_w, _ = hflash_step(
            sister_replay,
            st_w,
            act_t,
            t,
            guard_mode=guard_mode,
            calm=True,
            unpermute=True,
        )

    # Also score the post-prefix observation at `t = fork_tick` when `t_pre == fork_tick` and `sim_state` is present
    if sim_state is not None and t_pre == k_fork:
        obs_true_tf = hflash_observe(frozen, st_cur, k_fork, units="normalized", unpaired=unpaired_obs)
        obs_w_tf = hflash_observe(sister_frozen, st_w, k_fork, units="normalized", unpaired=unpaired_obs)
        y_pred_tf = _snap_ulp_tied_world_preds(obs_w_tf["cv_value"].view(b, w, ncv).to(dtype=torch.float64))
        y_true_tf = obs_true_tf["cv_value"].to(device=sim_dev, dtype=torch.float64)[:, None, :]
        v_mask_tf = (
            (obs_true_tf["cv_mask"].to(sim_dev) > 0.5)
            & (obs_true_tf["cv_known"].to(sim_dev) > 0.5)
            & (obs_true_tf["cv_is_dv"].to(sim_dev) <= 0.5)
        ).to(torch.float64)[:, None, :]
        diff_tf = torch.nan_to_num(y_pred_tf - y_true_tf, nan=0.0, posinf=0.0, neginf=0.0)
        sq_err_sum = sq_err_sum + ((diff_tf * diff_tf) * v_mask_tf).sum(dim=-1)
        valid_count = valid_count + v_mask_tf.sum(dim=-1)

    sigma2 = max(float(obs_sigma), 1e-4) ** 2
    has_obs = valid_count > 0.0
    # Calibrated symmetric Bayesian log-likelihood using total SSE (NOT MSE divided by valid_count!)
    # with Empirical-Bayes residual variance floor `max(obs_sigma^2, mse_min)` and autocorrelation
    # divisor `tau_corr = 4.0`:
    #   - Eliminates ~1000x MSE under-confidence on larger plants (12x5/24x10/48x20) & long prefixes.
    #   - Strictly permutation-invariant over the unordered world set (zero Art. 3 leakage; exact
    #     [0.5, 0.5] & ln(2) entropy on unexcited/collinear histories).
    #   - Prevents temporally correlated calm=False disturbances from falsely collapsing onto a wrong world.
    sq_min = sq_err_sum.amin(dim=-1, keepdim=True)
    delta_sq = (sq_err_sum - sq_min).clamp_min(0.0)
    delta_sq = torch.where(delta_sq <= 1e-10 * valid_count.clamp_min(1.0), torch.zeros_like(delta_sq), delta_sq)
    mse_min = sq_min / valid_count.clamp_min(1.0)
    sigma_eff2 = torch.maximum(torch.full_like(mse_min, sigma2), mse_min)
    corr_factor = 4.0
    log_w = torch.where(
        has_obs,
        (-0.5 * delta_sq / (corr_factor * sigma_eff2)).clamp(min=-60.0, max=0.0),
        torch.zeros_like(delta_sq),
    )
    w_post = F.softmax(log_w, dim=-1)

    w_det = torch.zeros((b, w), device=sim_dev, dtype=torch.float64)
    w_det[:, 0] = 1.0
    w_post = torch.where(unit_has_unknown[:, None], w_post, w_det)
    entropy = -(w_post * torch.log(w_post.clamp_min(1e-12))).sum(dim=-1)

    sister_state = _anchor_world0_and_superpose(
        sister_frozen=sister_frozen,
        sim_state=st_cur,
        replayed_state_bw=st_w,
        n_units=b,
        n_worlds=w,
    )
    bw_out = w_post.to(device=out_dev, dtype=torch.float32)
    ent_out = entropy.to(device=out_dev, dtype=torch.float32)
    if prune_collapsed_worlds:
        sister_frozen, sister_state, bw_out, ent_out, _ = prune_collapsed_sister_worlds(
            sister_frozen,
            sister_state,
            bw_out,
            ent_out,
            w0_threshold=prune_w0_threshold,
            max_entropy=prune_max_entropy,
        )
    return (
        sister_frozen,
        sister_state,
        bw_out,
        ent_out,
    )
