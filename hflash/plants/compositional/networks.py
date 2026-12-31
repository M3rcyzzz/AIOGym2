"""GPU-batched compositional multi-unit industrial physics families for Hflash.

Five pure-PyTorch FP32, physically conserving, controllable multi-unit process
networks with zero CPU-GPU synchronizations inside `step()`, exact exogenous
cloning via `fork(groups)`, unified `F_REC=10` / `F_SPEC=6` / `F_PRIOR=3`
observation protocol, and multi-segment pre-takeover archive generation
(`archive_k` in `0, 1, 2, 4`):

1. `ThermalNetwork` (`thermal`, `C=2z, M=3z+1`):
   Multi-zone thermal energy balance + shared cooling header.
2. `HeaderBufferNetwork` (`header`, `C=2z, M=2z+1`):
   Multi-vessel Torricelli buffer-tank inventory + reboiler trim + shared header.
3. `HeatExchangerRecycleNet` (`hx_recycle`, `C=2z, M=2z+1`):
   Counter-current heat-exchanger train with conserving recycle loop, tube
   fouling drift, mild inverse-response bypass lag, and shared utility header.
4. `ParallelUtilityNetwork` (`parallel_utility`, `C=z+2, M=2z+1`):
   Parallel pump/compressor train feeding a shared discharge header with
   nonlinear quadratic power/efficiency curves, visible electricity prices in
   `spec[:, C:, 5]`, surge lower bounds, and outage load redistribution.
5. `QualityInventoryNet` (`quality_inv`, `C=2z, M=2z+1`):
   Multi-stream blending + surge tank inventory + true causal asynchronous
   lab/analyzer quality delay (`3..8` ticks, exact `age_s > 0` in rec col 2),
   grade changeovers, and visible economic margin prices in `spec[..., 5]`.
"""
from __future__ import annotations

from typing import Any, Callable

import torch

F_REC: int = 10
F_SPEC: int = 6
F_SPEC_V2: int = 7
F_PRIOR: int = 3
WORK_ORDER_MODES: tuple[str, ...] = ("soft_tradeoff", "strict_delivery", "mixed")

COMPOSITIONAL_FAMILIES: tuple[str, ...] = (
    "thermal",
    "header",
    "hx_recycle",
    "parallel_utility",
    "quality_inv",
)
TRAIN_NET_Z: tuple[int, ...] = (2, 3, 4, 5)
TRAIN_NET_TOPOLOGIES: tuple[str, ...] = ("line", "ring", "star", "islands")
OOD_NET_TOPOLOGIES: tuple[str, ...] = ("tree",)
ALL_NET_TOPOLOGIES: tuple[str, ...] = ("line", "ring", "star", "islands", "tree")
NET_MODES: tuple[str, ...] = ("direct", "inner", "mixed")
PRIORS: tuple[str, ...] = ("full", "none", "mixed")


def _fork_env(self: Any, groups: int) -> None:
    """Replicate all per-plant batched tensors across `groups` sibling rollouts.

    `self.b` stays at base plant count `B` while every tensor attribute grows along
    `dim=0` from `B` to `B * groups` via contiguous `repeat_interleave`.
    """
    g = int(groups)
    if g < 1:
        raise ValueError(f"groups must be >= 1, got {groups}")
    if g == 1:
        return
    if self.groups != 1:
        raise ValueError("one fork per context")
    for name, val in list(vars(self).items()):
        if isinstance(val, torch.Tensor):
            setattr(self, name, val.repeat_interleave(g, dim=0))
    self.groups = g


def _validate_net_args(
    name: str,
    cfg: Any,
    b: int,
    z: int,
    steps: int,
    topology: str,
    mode: str,
    prior: str,
    archive_k: int | None,
) -> tuple[int, int]:
    if z < 2 or topology not in ALL_NET_TOPOLOGIES:
        raise ValueError(f"Invalid {name} z={z}, topology={topology!r}")
    if mode not in NET_MODES or prior not in PRIORS:
        raise ValueError(f"Invalid {name} mode={mode!r} or prior={prior!r}")
    if b < 1 or steps < 1:
        raise ValueError("b and steps must be positive integers")
    win = int(cfg.window)
    if win < 4:
        raise ValueError(f"cfg.window must be >= 4, got {win}")
    k_arch = int(getattr(cfg, "archive", 0)) if archive_k is None else int(archive_k)
    if k_arch < 0:
        raise ValueError(f"archive_k must be >= 0, got {k_arch}")
    return win, k_arch


def _init_per_cv_work_order(
    cfg: Any,
    spec6: torch.Tensor,
    b: int,
    c: int,
    m: int,
    primary_start: int,
    primary_end: int,
    *,
    seed: int,
    device: torch.device,
    work_order: Any = "mixed",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Attach opt-in per-CV `work_order` (col 6, F_SPEC_V2=7) without altering plant RNG (#488).

    When `cfg.work_order_input=False` (legacy v4.0-v4.3), returns `(spec6, None)` bit-exact
    and rejects explicit strict/custom work-order requests with `ValueError`.
    When `cfg.work_order_input=True`, samples or applies per-CV `strict_delivery_cv (b, c)`:
      - `'soft_tradeoff'`: all False
      - `'strict_delivery'`: True across `[primary_start:primary_end]`
      - `'mixed'`: ~25% all-soft, ~50% within-unit selective per-CV strict subset
        (`1 <= k < primary_len` strict competing CVs, rest soft), ~25% all-strict
      - sequence/tensor of length `c` or shape `(b, c)`: exact per-CV mask.
    """
    wo_enabled = bool(getattr(cfg, "work_order_input", False))
    if not wo_enabled:
        if isinstance(work_order, str) and work_order in ("mixed", "soft_tradeoff"):
            return spec6, None
        raise ValueError(
            "Per-CV strict work_order requires cfg.work_order_input=True (F_SPEC_V2=7); "
            f"got work_order={work_order!r} with work_order_input=False (#486/#488)"
        )

    strict_cv = torch.zeros((b, c), device=device, dtype=torch.bool)
    p_len = max(1, int(primary_end) - int(primary_start))
    if isinstance(work_order, str):
        wo = str(work_order).strip().lower()
        if wo not in WORK_ORDER_MODES:
            raise ValueError(f"Unsupported work_order={work_order!r}; expected one of {WORK_ORDER_MODES}")
        if wo == "strict_delivery":
            strict_cv[:, primary_start:primary_end] = True
        elif wo == "mixed":
            g_wo = torch.Generator(device=device).manual_seed((int(seed) ^ 0x488C71E5) & ((1 << 63) - 1))
            u_mode = torch.rand(b, generator=g_wo, device=device)
            scores = torch.rand((b, p_len), generator=g_wo, device=device)
            ranks = torch.argsort(scores, dim=1)
            k_sel = (
                torch.randint(1, p_len, (b,), generator=g_wo, device=device)
                if p_len > 1
                else torch.ones((b,), device=device, dtype=torch.long)
            )
            pos = torch.arange(p_len, device=device)[None, :].expand(b, p_len)
            sel_sorted = pos < k_sel[:, None]
            sel_primary = torch.zeros((b, p_len), device=device, dtype=torch.bool)
            sel_primary.scatter_(1, ranks, sel_sorted)
            all_strict = u_mode >= 0.75
            mixed_unit = (u_mode >= 0.25) & (u_mode < 0.75)
            primary_mask = torch.where(
                all_strict[:, None],
                torch.ones((b, p_len), device=device, dtype=torch.bool),
                torch.where(mixed_unit[:, None], sel_primary, torch.zeros((b, p_len), device=device, dtype=torch.bool)),
            )
            strict_cv[:, primary_start:primary_end] = primary_mask
    else:
        t_wo = torch.as_tensor(work_order, device=device, dtype=torch.bool)
        if t_wo.ndim == 1 and t_wo.shape[0] == c:
            strict_cv = t_wo[None, :].expand(b, c).clone()
        elif t_wo.ndim == 2 and t_wo.shape == (b, c):
            strict_cv = t_wo.clone()
        else:
            raise ValueError(f"Explicit per-CV work_order must have shape ({c},) or ({b}, {c}), got {tuple(t_wo.shape)}")

    col6 = torch.cat(
        (strict_cv.to(dtype=spec6.dtype), torch.zeros((b, m), device=device, dtype=spec6.dtype)),
        dim=1,
    ).unsqueeze(-1)
    return torch.cat((spec6, col6), dim=-1), strict_cv


def _per_cv_strict_surcharge(
    err_abs: torch.Tensor,
    tol: torch.Tensor,
    strict_cv: torch.Tensor | None,
    *,
    oob_step_w: float = 0.04,
    lin_w: float = 2.5,
    quad_w: float = 12.0,
) -> torch.Tensor:
    """Compute per-CV mandatory delivery surcharge strictly on designated strict CVs (#488).

    Non-strict CVs retain normal tracking/deficit/recovery loss and hard bounds/trips stay separate.
    """
    if strict_cv is None:
        return torch.zeros(err_abs.shape[0], device=err_abs.device, dtype=err_abs.dtype)
    mask_f = strict_cv.to(dtype=err_abs.dtype)
    has_any = strict_cv.any(dim=1).to(dtype=err_abs.dtype)
    denom = mask_f.sum(dim=1).clamp_min(1.0)
    oob_ex = (err_abs - tol).relu() * mask_f
    oob_any = ((err_abs > tol + 1e-7) & strict_cv).any(dim=1).to(dtype=err_abs.dtype)
    return has_any * (
        oob_step_w * oob_any
        + lin_w * oob_ex.sum(dim=1) / denom
        + quad_w * oob_ex.square().sum(dim=1) / denom
    )


def _build_laplacian(
    b: int,
    z: int,
    topology: str,
    u_fn: Callable[..., torch.Tensor],
    lo: float,
    span: float,
    device: torch.device,
) -> torch.Tensor:
    """Build a symmetric conserving graph Laplacian `L = A - diag(A.sum(-1))` of shape `(b, z, z)`."""
    adj = torch.zeros(b, z, z, device=device, dtype=torch.float32)
    if topology != "islands":
        for j in range(z - 1):
            if topology == "star":
                i = 0
            elif topology == "tree":
                i = j // 2
            else:
                i = j
            w = lo + span * u_fn(b)
            adj[:, i, j + 1] = w
            adj[:, j + 1, i] = w
        if topology == "ring" and z > 2:
            w = lo + span * u_fn(b)
            adj[:, 0, -1] = w
            adj[:, -1, 0] = w
    return adj - torch.diag_embed(adj.sum(dim=-1))


def _build_prior(
    sgn: torch.Tensor,
    prior: str,
    u_fn: Callable[..., torch.Tensor],
) -> torch.Tensor:
    """Construct `(B, C, M, 3)` qualitative edge prior `(possible, signed_dir, dir_known)`."""
    known = (sgn != 0).float()
    visibility = u_fn(*sgn.shape)
    if prior == "none":
        known = torch.zeros_like(known)
    elif prior == "mixed":
        known = known * (visibility < 0.65).float()
    return torch.stack((torch.ones_like(known), sgn * known, known), dim=-1)


def _split_archive_and_hist(
    full_hist: torch.Tensor,
    win: int,
    k_arch: int,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Slice continuous `(B, win*(1+k_arch)+1, N, F_REC)` tape into `archive` and `hist`."""
    if k_arch <= 0:
        return None, full_hist.clone()
    chunks = [full_hist[:, s * win : (s + 1) * win + 1] for s in range(k_arch)]
    archive = torch.stack(chunks, dim=1).clone()
    hist = full_hist[:, -win - 1 :].clone()
    return archive, hist


def _run_multi_segment_prehistory(
    env: Any,
    win: int,
    k_arch: int,
    u_fn: Callable[..., torch.Tensor],
    amp: float,
    apply_pulse: Callable[[bool], None],
    flow_fn: Callable[[torch.Tensor], None],
    record_fn: Callable[[torch.Tensor, int], None],
    dev: torch.device,
    on_recent_tail: Callable[[], None] | None = None,
) -> torch.Tensor:
    """Run `k_arch` distinct pre-takeover archive segments plus 1 recent history window.

    Archive segment stories (cycled by `seg % 4`):
      - 0: Setpoint & plateau excitation (active MV moves + target changes)
      - 1: Load / supply disturbance pulse (mid-segment pulse, then recovery)
      - 2: Near-saturation excursion (pushes subset of MVs toward ±0.96, then relaxes)
      - 3: Calm baseline (gentle low-movement near-steady operation)
    Final segment (`seg == k_arch`) runs clean plateau excitation at nominal conditions
    so takeover starts strictly inside safe operating bounds.
    """
    b, c, m = env.b, env.c, env.m
    total = win * (1 + k_arch)
    full_hist = torch.zeros(b, total + 1, c + m, F_REC, device=dev, dtype=torch.float32)

    record_fn(torch.zeros(b, m, device=dev, dtype=torch.float32), 0)
    full_hist[:, 0] = env.snap

    n_plat = max(2, win // 13 + 2)
    step_idx = 0
    for seg in range(k_arch + 1):
        is_archive = seg < k_arch
        seg_kind = (seg % 4) if is_archive else 0
        plateaus = (u_fn(b, n_plat, m) - 0.5) * 2.0 * amp
        sp_steps = (u_fn(b, n_plat, c) - 0.5) * 0.50

        if is_archive and seg_kind == 2:
            # Near-saturation excursion on ~35% of MVs (at least 1 per plant).
            sat_sel = u_fn(b, m) < 0.35
            sat_sel[:, 0] = True
            sat_sign = torch.where(u_fn(b, m) < 0.5, 1.0, -1.0)
            sat_target = torch.where(sat_sel, sat_sign * (0.94 + 0.06 * u_fn(b, m)), plateaus[:, 0] * 0.5)
        elif is_archive and seg_kind == 3:
            calm_pt = (u_fn(b, m) - 0.5) * 0.16
        else:
            sat_target = None
            calm_pt = None

        q1 = win // 4
        q3 = (3 * win) // 4
        pulse_on = False

        for k in range(win):
            if is_archive and seg_kind == 0:
                if k % 13 == 0:
                    env.target = sp_steps[:, k // 13]
                q_des = plateaus[:, k // 13]
            elif is_archive and seg_kind == 1:
                want_pulse = q1 <= k < q3
                if want_pulse != pulse_on:
                    apply_pulse(want_pulse)
                    pulse_on = want_pulse
                q_des = plateaus[:, k // 13] * 0.85
            elif is_archive and seg_kind == 2:
                assert sat_target is not None
                if q1 <= k < q3:
                    q_des = sat_target
                else:
                    q_des = plateaus[:, k // 13] * 0.45
            elif is_archive and seg_kind == 3:
                assert calm_pt is not None
                q_des = calm_pt + 0.03 * plateaus[:, k // 13]
            else:
                # Recent window: clean plateau excitation, gently centered in final ticks
                # so every family enters takeover well inside safe limits.
                if on_recent_tail is not None and k == max(0, win - 8):
                    on_recent_tail()
                if k >= (7 * win) // 8:
                    q_des = plateaus[:, k // 13] * 0.35
                else:
                    q_des = plateaus[:, k // 13]

            f = ((q_des - env.q) / env.rate).clamp(-1.0, 1.0)
            flow_fn(f)
            step_idx += 1
            record_fn(f, step_idx)
            full_hist[:, step_idx] = env.snap

        if pulse_on:
            apply_pulse(False)

    return full_hist


PRIORITY_CONFLICT_STRATA: tuple[str, ...] = (
    "natural",
    "mutual_conflict_selective",
    "both_feasible",
    "designated_impossible",
    "one_side_auth_drop",
    "contention_unpaired",
)


@torch.no_grad()
def analyze_thermal_tick0_conflicts(
    env: ThermalNetwork,
    *,
    grid: float = 0.0,
    eps: float = 0.001,
    target_cap: float = 0.34,
    seed: int | None = None,
) -> dict[str, torch.Tensor]:
    """Offline analytical tick-0 shared-header mutual-exclusion constructor for `ThermalNetwork` (#494/#497).

    Strictly offline (used only for training-side target stratification or independent blind audit
    construction — NEVER exposed to deploy controllers or used as supervised labels).
    Default `grid=0.0` uses continuous FP32 targets (no decimal-grid fingerprint shortcut, #497)
    and verifies every reachability and mutual-exclusion inequality AFTER FP32 rounding & clamping.
    Randomizes `(i, j)` zone-pair order and cooling/heating orientation when `seed` is given.
    """
    import itertools

    b = int(env.b)
    n = int(env.n)
    m = int(env.m)
    dev = env.air.device
    f64 = torch.float64

    y = env.air.to(dtype=f64)
    mass = env.mass.to(dtype=f64)
    dt = env.dt.to(dtype=f64)[:, None]
    k_c = dt / env.air_cap.to(dtype=f64)
    base = y + k_c * (
        0.48
        + env.load.to(dtype=f64)
        + torch.bmm(env.L.to(dtype=f64), y.unsqueeze(-1)).squeeze(-1)
        - env.ka.to(dtype=f64) * y
        - env.kx.to(dtype=f64) * (y - mass)
    )
    alpha = 0.58 * k_c
    beta = 0.48 * k_c * (1.0 + 0.18 * y)

    def _ends(sign_step: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_next = (env.q.to(dtype=f64) + sign_step * env.rate.to(dtype=f64) * env.mob.to(dtype=f64)).clamp(-1.0, 1.0)
        v = env.a.to(dtype=f64) + env.response.to(dtype=f64) * (q_next - env.a.to(dtype=f64))
        return v[:, :n], 1.0 + 0.84 * v[:, n : 2 * n], env.avail.to(dtype=f64)[:, 0] * (1.0 + 0.34 * v[:, -1]) * n

    hl, dl, sl = _ends(-1.0)
    hu, du, su = _ends(1.0)
    tol = env.spec[:, :n, 2].to(dtype=f64)

    picked = torch.zeros(b, device=dev, dtype=torch.bool)
    pair_idx = torch.zeros((b, 2), device=dev, dtype=torch.long)
    orient = torch.zeros(b, device=dev, dtype=torch.float32)
    slack = torch.zeros(b, device=dev, dtype=torch.float32)
    ref = env.target.clone()
    witness_cmds = torch.zeros((b, 2, m), device=dev, dtype=torch.float32)

    pairs = list(itertools.combinations(range(n), 2))
    signs = [1, -1]
    if seed is not None:
        import random

        rng_p = random.Random(int(seed))
        rng_p.shuffle(pairs)
        rng_p.shuffle(signs)

    q_max_all = du * torch.minimum(torch.ones_like(du), su[:, None] / (du + dl.sum(dim=1, keepdim=True) - dl))
    q_min_all = dl * torch.minimum(torch.ones_like(dl), sl[:, None] / (dl + du.sum(dim=1, keepdim=True) - du))
    y_indiv_min_f64 = base + alpha * hl - beta * q_max_all
    y_indiv_max_f64 = base + alpha * hu - beta * q_min_all

    g_jit = torch.Generator(device=dev).manual_seed(((int(seed) if seed is not None else 497) ^ 0x497C047) & ((1 << 63) - 1))
    for sign in signs:
        jit = torch.rand((b, n), generator=g_jit, device=dev, dtype=f64) * 0.002
        if sign == 1:
            # Cooling demand: need delivered cooling l >= L_i on both i and j
            bound = y_indiv_min_f64
            if float(grid) > 0.0:
                raw_tgt = torch.ceil((bound - tol + eps) / float(grid)) * float(grid)
            else:
                raw_tgt = bound - tol + eps + jit
            # Round to FP32 BEFORE verifying inequalities so public FP32 targets match proof exactly (#497).
            tgt = raw_tgt.to(dtype=torch.float32).to(dtype=f64)
            req_l = (base + alpha * hl - tgt - tol - eps) / beta
        else:
            # Heating demand: need delivered cooling l <= L_i on both i and j
            bound = y_indiv_max_f64
            if float(grid) > 0.0:
                raw_tgt = torch.floor((bound + tol - eps) / float(grid)) * float(grid)
            else:
                raw_tgt = bound + tol - eps - jit
            tgt = raw_tgt.to(dtype=torch.float32).to(dtype=f64)
            req_l = (base + alpha * hu - tgt + tol + eps) / beta

        # Check individual reachability & hard-bound safety (air_lim) AFTER FP32 rounding
        ok_indiv = (
            tgt.abs().le(target_cap)
            & (bound - tgt).abs().lt(tol - 1e-5)
            & (bound.abs() < env.air_lim - 1e-3)
        )
        for i, j in pairs:
            if sign == 1:
                lam = torch.maximum(req_l[:, i] / du[:, i], req_l[:, j] / du[:, j])
                gap = req_l[:, i] + req_l[:, j] + lam * (dl.sum(dim=1) - dl[:, i] - dl[:, j]) - su
            else:
                lam = torch.minimum(req_l[:, i] / dl[:, i], req_l[:, j] / dl[:, j])
                gap = sl - req_l[:, i] - req_l[:, j] - lam * (du.sum(dim=1) - du[:, i] - du[:, j])
                gap = torch.where(lam < 1.0 - 1e-5, gap, torch.full_like(gap, -1.0))

            feasible = ok_indiv[:, i] & ok_indiv[:, j] & (gap > eps) & (~env.dead)
            use = feasible & (~picked)
            if not bool(use.any().item()):
                continue
            picked = picked | use
            orient[use] = float(sign)
            slack[use] = gap[use].to(dtype=torch.float32)
            # Randomly orient (i, j) order per unit when seed is provided so slot 0 vs 1 is symmetric
            if seed is not None:
                g_sw = torch.Generator(device=dev).manual_seed((int(seed) + i * 31 + j * 131 + (7 if sign > 0 else 19)) & ((1 << 63) - 1))
                sw = torch.rand(b, generator=g_sw, device=dev) < 0.5
                p0 = torch.where(sw, torch.full((b,), j, device=dev, dtype=torch.long), torch.full((b,), i, device=dev, dtype=torch.long))
                p1 = torch.where(sw, torch.full((b,), i, device=dev, dtype=torch.long), torch.full((b,), j, device=dev, dtype=torch.long))
            else:
                p0 = torch.full((b,), i, device=dev, dtype=torch.long)
                p1 = torch.full((b,), j, device=dev, dtype=torch.long)

            use_idx = use.nonzero().flatten()
            for r_u in use_idx.tolist():
                wi, wj = int(p0[r_u].item()), int(p1[r_u].item())
                pair_idx[r_u, 0] = wi
                pair_idx[r_u, 1] = wj
                ref[r_u, wi] = tgt[r_u, wi].to(dtype=torch.float32)
                ref[r_u, wj] = tgt[r_u, wj].to(dtype=torch.float32)
                for slot_k, w_z in enumerate((wi, wj)):
                    witness_cmds[r_u, slot_k, :] = 0.0
                    witness_cmds[r_u, slot_k, w_z] = -float(sign)
                    witness_cmds[r_u, slot_k, n : 2 * n] = -float(sign)
                    witness_cmds[r_u, slot_k, n + w_z] = float(sign)
                    witness_cmds[r_u, slot_k, -1] = float(sign)

    # Also return individual reachable bounds [cool_min, heat_max] for anti-shortcut feasible/impossible controls
    q_cool_all = du * torch.minimum(torch.ones_like(du), su[:, None] / du.sum(dim=1, keepdim=True).clamp_min(1e-6))
    y_joint_cool = (base + alpha * hl - beta * q_cool_all).to(dtype=torch.float32)
    q_heat_all = dl * torch.minimum(torch.ones_like(dl), sl[:, None] / dl.sum(dim=1, keepdim=True).clamp_min(1e-6))
    y_joint_heat = (base + alpha * hu - beta * q_heat_all).to(dtype=torch.float32)
    return dict(
        picked=picked,
        pair_idx=pair_idx,
        orient=orient,
        gap=slack,
        conflict_target=ref,
        witness_cmds=witness_cmds,
        y_joint_cool=y_joint_cool,
        y_joint_heat=y_joint_heat,
        y_indiv_min=y_indiv_min_f64.to(dtype=torch.float32),
        y_indiv_max=y_indiv_max_f64.to(dtype=torch.float32),
    )


@torch.no_grad()
def compute_thermal_continuous_outer_bound(
    env: ThermalNetwork,
    pair_idx: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    steps: int | None = None,
    pad: float = 1e-4,
) -> dict[str, Any]:
    """Conservative FP64 monotone interval outer envelope for continuous band holding (#499).

    Strictly offline audit proof (NEVER exposed to deploy controllers). Given a `ThermalNetwork`
    at `time == 0` with `target` already set on the conflict pair `(i, j)`, propagates sound
    interval enclosures `[Y0, Y1]`, `[M0, M1]`, `[Q0, Q1]` over all simultaneous legal `[-1, 1]`
    actions across `steps` ticks independently for Branch A (protect `pair_idx[:, 0]`) and
    Branch B (protect `pair_idx[:, 1]`).

    If `env.response < 1.0` or any step violates exact monotonicity of the state transition,
    the corresponding units remain marked unexcluded (`True`) so valid trajectories are NEVER
    falsely excluded.
    """
    b = int(env.b)
    n = int(env.n)
    h_steps = int(env.steps if steps is None else steps)
    dev = env.air.device
    f64 = torch.float64
    pad_f = float(pad)

    mask_b = active_mask.to(device=dev, dtype=torch.bool)
    pidx_2 = pair_idx.to(device=dev, dtype=torch.long).reshape(-1)
    ar2 = torch.arange(2 * b, device=dev)

    # Expand initial state across 2 branches (Branch 0 = protect pair_idx[:, 0], Branch 1 = protect pair_idx[:, 1])
    y0 = env.air.repeat_interleave(2, dim=0).to(dtype=f64)
    y1 = y0.clone()
    m0 = env.mass.repeat_interleave(2, dim=0).to(dtype=f64)
    m1 = m0.clone()
    q0 = env.q.repeat_interleave(2, dim=0).to(dtype=f64)
    q1 = q0.clone()

    ka = env.ka.repeat_interleave(2, dim=0).to(dtype=f64)
    kx = env.kx.repeat_interleave(2, dim=0).to(dtype=f64)
    km = env.km.repeat_interleave(2, dim=0).to(dtype=f64)
    lap = env.L.repeat_interleave(2, dim=0).to(dtype=f64)
    hy = (env.dt.repeat_interleave(2, dim=0).to(dtype=f64))[:, None] / env.air_cap.repeat_interleave(2, dim=0).to(dtype=f64)
    hm = (env.dt.repeat_interleave(2, dim=0).to(dtype=f64))[:, None] / env.mass_cap.repeat_interleave(2, dim=0).to(dtype=f64)

    rate_base = env.rate.repeat_interleave(2, dim=0).to(dtype=f64)
    mob = env.mob.repeat_interleave(2, dim=0).to(dtype=f64)
    fault = env.fault.repeat_interleave(2, dim=0).to(dtype=f64)
    avail = env.avail.repeat_interleave(2, dim=0).to(dtype=f64)
    nominal = env.nominal.repeat_interleave(2, dim=0).to(dtype=f64)
    load = env.load.repeat_interleave(2, dim=0).to(dtype=f64)
    heat = env.heat.repeat_interleave(2, dim=0).to(dtype=f64)
    target = env.target.repeat_interleave(2, dim=0).to(dtype=f64)
    goal2 = env.goal2.repeat_interleave(2, dim=0).to(dtype=f64)
    tol = env.spec[:, :n, 2].repeat_interleave(2, dim=0).to(dtype=f64)
    air_lim = float(env.air_lim)

    direct_ok = (env.response.repeat_interleave(2, dim=0) >= 1.0 - 1e-7).all(dim=1)
    viable = torch.ones(2 * b, device=dev, dtype=torch.bool)
    mono_ok_all = bool(direct_ok.all().item())
    branch_alive_list: list[torch.Tensor] = []
    paired_alive_list: list[torch.Tensor] = []

    lap_diag = lap.diagonal(dim1=1, dim2=2)
    off_diag_nonneg = bool(((lap - torch.diag_embed(lap_diag)) >= -1e-12).all().item())

    for k in range(h_steps):
        rm = rate_base * mob
        q0 = (q0 - rm - pad_f).clamp(-1.0, 1.0)
        q1 = (q1 + rm + pad_f).clamp(-1.0, 1.0)
        h0, v0, w0, p0 = q0.split([n, n, n, 1], dim=1)
        h1, v1, w1, p1 = q1.split([n, n, n, 1], dim=1)
        d0 = 1.0 + 0.84 * v0
        d1 = 1.0 + 0.84 * v1
        s0 = avail * float(n) * (1.0 + 0.34 * p0)
        s1 = avail * float(n) * (1.0 + 0.34 * p1)
        # Independent best/worst supply share per zone (conservative outer envelope)
        f0 = d0 * torch.minimum(torch.ones_like(d0), s0 / (d0 + d1.sum(dim=1, keepdim=True) - d1).clamp_min(1e-6))
        f1 = d1 * torch.minimum(torch.ones_like(d1), s1 / (d1 + d0.sum(dim=1, keepdim=True) - d0).clamp_min(1e-6))

        mono_y = (1.0 + hy * (lap_diag - ka - kx - 0.0864 * f1) > 0.0).all(dim=1)
        mono_m = (1.0 - hm * (km + kx) > 0.0).all(dim=1)
        can_bound = direct_ok & mono_y & mono_m & off_diag_nonneg
        if not bool(can_bound.all().item()):
            mono_ok_all = False

        def _adv(y_v: torch.Tensor, m_v: torch.Tensor, h_v: torch.Tensor, w_v: torch.Tensor, f_v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            conv = kx * (y_v - m_v)
            between = torch.bmm(lap, y_v[:, :, None]).squeeze(-1)
            y_n = y_v + hy * (0.58 * h_v + 0.48 - 0.48 * f_v * (1.0 + 0.18 * y_v) + load + between - ka * y_v - conv)
            m_n = m_v + hm * (0.37 * w_v - km * m_v + conv)
            return y_n, m_n

        yl, ml = _adv(y0, m0, h0, w0, f1)
        yu, mu = _adv(y1, m1, h1, w1, f0)
        y0 = torch.where(can_bound[:, None], (yl - pad_f).clamp(-4.0, 4.0), torch.full_like(y0, -4.0))
        y1 = torch.where(can_bound[:, None], (yu + pad_f).clamp(-4.0, 4.0), torch.full_like(y1, 4.0))
        m0 = torch.where(can_bound[:, None], (ml - pad_f).clamp(-4.0, 4.0), torch.full_like(m0, -4.0))
        m1 = torch.where(can_bound[:, None], (mu + pad_f).clamp(-4.0, 4.0), torch.full_like(m1, 4.0))

        # Intersect all zones with hard non-trip limits & designated zone with PRE-step target band
        y0 = torch.maximum(y0, torch.full_like(y0, -air_lim - pad_f))
        y1 = torch.minimum(y1, torch.full_like(y1, air_lim + pad_f))
        tgt_d = target[ar2, pidx_2]
        tol_d = tol[ar2, pidx_2] + pad_f
        y0[ar2, pidx_2] = torch.maximum(y0[ar2, pidx_2], tgt_d - tol_d)
        y1[ar2, pidx_2] = torch.minimum(y1[ar2, pidx_2], tgt_d + tol_d)

        viable = viable & (y0 <= y1).all(dim=1) & (m0 <= m1).all(dim=1)
        y0 = torch.where(viable[:, None], y0, torch.full_like(y0, -4.0))
        y1 = torch.where(viable[:, None], y1, torch.full_like(y1, 4.0))

        branch_alive_list.append(viable.clone())
        paired_alive_list.append(viable.view(b, 2).all(dim=1) & mask_b)

        # Match ThermalNetwork.step exact event schedule AFTER tick k scoring
        t_next = k + 1
        if t_next == env.steps // 4:
            avail = nominal * (0.47 if env.stress else 0.78)
            load = heat * (2.0 if env.stress else 1.0)
            mob = 1.0 - fault
        if t_next == env.steps // 2:
            target = goal2.clone()
        if t_next == (env.steps * 3) // 4:
            avail = nominal.clone()
            mob = torch.ones_like(mob)
            load = torch.zeros_like(load)

    return dict(
        paired_upper_bitmap=torch.stack(paired_alive_list, dim=1),
        branch_upper_bitmap=torch.stack(branch_alive_list, dim=1),
        monotone_verified=mono_ok_all,
        pad=pad_f,
    )


@torch.no_grad()
def analyze_thermal_sustained_conflicts(
    env: ThermalNetwork,
    *,
    horizon: int = 8,
    grid: float = 0.0,
    eps: float = 0.002,
    target_cap: float = 0.45,
    seed: int | None = None,
) -> dict[str, Any]:
    """Offline constructive generator for sustained H-tick mutually-exclusive priority conflicts (#499).

    Strictly offline (audit construction ONLY — NEVER exposed to deploy controllers).
    Constructs conflict target pairs `(i, j)` that simultaneously satisfy:
      1. Strict tick-0 mutual exclusion (`req_i + req_j > supply_0` for cool or `< supply_min` for heat)
         verified in FP64 AFTER uniform quantization & FP32 rounding.
      2. Constructive H-tick continuous safe feasibility on BOTH branches: simulates a legal
         `[-1, 1]` offline witness rollout on `fork(2)` across all `0..horizon-1` ticks and retains
         ONLY pairs where BOTH Branch A (protect `i`) and Branch B (protect `j`) hold band with
         zero hard violation and zero trip for the entire `horizon` AND verify tick-0 witness crossover.
    """
    import copy
    import itertools
    import random

    b = int(env.b)
    n = int(env.n)
    h_sust = int(horizon)
    if h_sust < 1 or h_sust > int(env.steps):
        raise ValueError(f"Invalid sustained horizon={h_sust} for env.steps={env.steps}")
    dev = env.air.device
    f64 = torch.float64

    # Step 1: Simulate dedicated single-zone full-cool & full-heat envelopes over H ticks
    y_min_max = torch.empty((b, n), device=dev, dtype=torch.float32)
    y_max_min = torch.empty((b, n), device=dev, dtype=torch.float32)
    for zi in range(n):
        ec = copy.deepcopy(env)
        eh = copy.deepcopy(env)
        ac = torch.zeros((b, env.m), device=dev, dtype=torch.float32)
        ac[:, zi] = -1.0
        ac[:, n : 2 * n] = -1.0
        ac[:, n + zi] = 1.0
        ac[:, -1] = 1.0
        ah = -ac
        yc_l: list[torch.Tensor] = []
        yh_l: list[torch.Tensor] = []
        for _ in range(h_sust):
            ec.step(ac)
            eh.step(ah)
            yc_l.append(ec.air[:, zi].clone())
            yh_l.append(eh.air[:, zi].clone())
        y_min_max[:, zi] = torch.stack(yc_l, dim=1).amax(dim=1)
        y_max_min[:, zi] = torch.stack(yh_l, dim=1).amin(dim=1)

    # Step 2: Place continuous FP32 (or uniform grid) targets satisfying tick-0 mutual exclusion & H-tick reachability
    air = env.air.to(dtype=f64)
    mass = env.mass.to(dtype=f64)
    q = env.q.to(dtype=f64)
    a_st = env.a.to(dtype=f64)
    rate = env.rate.to(dtype=f64)
    mob = env.mob.to(dtype=f64)
    resp = env.response.to(dtype=f64)
    dt = env.dt.to(dtype=f64)
    cap = env.air_cap.to(dtype=f64)
    avail = env.avail.to(dtype=f64)
    load = env.load.to(dtype=f64)
    kx = env.kx.to(dtype=f64)
    ka = env.ka.to(dtype=f64)
    lap = env.L.to(dtype=f64)
    tol = env.spec[:, :n, 2].to(dtype=f64)
    s = dt[:, None] / cap

    ql = (q - rate * mob).clamp(-1.0, 1.0)
    qu = (q + rate * mob).clamp(-1.0, 1.0)
    al = a_st + resp * (ql - a_st)
    au = a_st + resp * (qu - a_st)
    hl, vl, _, pl = al.split([n, n, n, 1], dim=-1)
    hu, vu, _, pu = au.split([n, n, n, 1], dim=-1)
    dl = 1.0 + 0.84 * vl
    du = 1.0 + 0.84 * vu
    sl = (avail * (1.0 + 0.34 * pl) * n).squeeze(-1)
    su = (avail * (1.0 + 0.34 * pu) * n).squeeze(-1)

    between = torch.bmm(lap, air[:, :, None]).squeeze(-1)
    base = air + s * (0.48 + load + between - ka * air - kx * (air - mass))
    alpha = s * 0.58
    beta = s * 0.48 * (1.0 + 0.18 * air)

    picked = torch.zeros(b, device=dev, dtype=torch.bool)
    pair_idx = torch.zeros((b, 2), device=dev, dtype=torch.long)
    orient = torch.zeros(b, device=dev, dtype=torch.long)
    ref = env.target.clone()

    pairs = list(itertools.combinations(range(n), 2))
    signs = [1, -1]
    if seed is not None:
        rng_p = random.Random(int(seed))
        rng_p.shuffle(pairs)
        rng_p.shuffle(signs)

    g_jit = torch.Generator(device=dev).manual_seed(((int(seed) if seed is not None else 499) ^ 0x4995E1) & ((1 << 63) - 1))
    ym_hi = y_min_max.to(dtype=f64)
    ym_lo = y_max_min.to(dtype=f64)
    for sign in signs:
        jit = torch.rand((b, n), generator=g_jit, device=dev, dtype=f64) * 0.002
        if sign == 1:
            raw_tgt = (torch.ceil((ym_hi - tol + float(eps)) / float(grid)) * float(grid)) if float(grid) > 0.0 else (ym_hi - tol + float(eps) + jit)
            tgt = raw_tgt.to(dtype=torch.float32).to(dtype=f64)
            req_l = (base + alpha * hl - tgt - tol - 0.001) / beta
        else:
            raw_tgt = (torch.floor((ym_lo + tol - float(eps)) / float(grid)) * float(grid)) if float(grid) > 0.0 else (ym_lo + tol - float(eps) - jit)
            tgt = raw_tgt.to(dtype=torch.float32).to(dtype=f64)
            req_l = (base + alpha * hu - tgt + tol + 0.001) / beta

        ok_sust = (
            tgt.abs().le(float(target_cap))
            & (ym_hi <= tgt + tol - 0.001)
            & (ym_lo >= tgt - tol + 0.001)
            & (tgt.abs() + tol < float(env.air_lim) - 0.02)
        )
        for i, j in pairs:
            rem = ~picked
            if not bool(rem.any().item()):
                break
            if sign == 1:
                ok_pair = ok_sust[:, i] & ok_sust[:, j] & (req_l[:, i] > dl[:, i]) & (req_l[:, j] > dl[:, j])
                dl_sum = dl.sum(dim=1) - dl[:, i] - dl[:, j]
                excl = (req_l[:, i] + req_l[:, j] + dl_sum) > (su + 0.005)
            else:
                ok_pair = ok_sust[:, i] & ok_sust[:, j] & (req_l[:, i] < du[:, i]) & (req_l[:, j] < du[:, j])
                du_sum = du.sum(dim=1) - du[:, i] - du[:, j]
                excl = (req_l[:, i] + req_l[:, j] + du_sum) < (sl - 0.005)
            hit = rem & ok_pair & excl
            if bool(hit.any().item()):
                picked[hit] = True
                pair_idx[hit, 0] = i
                pair_idx[hit, 1] = j
                orient[hit] = sign
                ref[hit, i] = tgt[hit, i].to(dtype=torch.float32)
                ref[hit, j] = tgt[hit, j].to(dtype=torch.float32)

    # Step 3: Direct physical verification on fork(2) across ALL H ticks (zero false claims!)
    verified_both = torch.zeros(b, device=dev, dtype=torch.bool)
    witness_tick0_cmds = torch.zeros((b, 2, env.m), device=dev, dtype=torch.float32)
    if bool(picked.any().item()):
        ew = copy.deepcopy(env)
        ew.target = ref.clone()
        ew.goal1 = ref.clone()
        ew.snap[:, : ew.c, 3] = ref
        ew.hist[:, -1, : ew.c, 3] = ref
        ew.fork(2)
        ar2 = torch.arange(2 * b, device=dev)
        idx2 = pair_idx.reshape(-1)
        ref2 = ref.repeat_interleave(2, dim=0)
        ok_w = torch.ones(2 * b, device=dev, dtype=torch.bool)
        for k in range(h_sust):
            tgt_k = ew.target[ar2, idx2].clone()
            err = ew.air[ar2, idx2] - tgt_k
            act = torch.zeros((2 * b, ew.m), device=dev, dtype=torch.float32)
            s_dir = err.sign()
            act[ar2, idx2] = -s_dir
            act[:, n : 2 * n] = -s_dir[:, None]
            act[ar2, n + idx2] = s_dir
            act[:, -1] = s_dir
            in_mid = err.abs() < (ew.spec[ar2, idx2, 2] * 0.35)
            act[in_mid] = 0.0
            if k == 0:
                witness_tick0_cmds = act.view(b, 2, ew.m).clone()
            ew.step(act)
            ok_w &= (
                ((ew.air[ar2, idx2] - tgt_k).abs() <= ew.spec[ar2, idx2, 2] + 1e-7)
                & (~ew.dead)
                & (ew.last_max_viol <= 1e-7)
            )
        verified_both = ok_w.view(b, 2).all(dim=1) & picked

    dur_s = env.dt[verified_both] * float(h_sust) if bool(verified_both.any().item()) else torch.zeros(1, device=dev)
    return dict(
        picked=verified_both,
        pair_idx=pair_idx,
        orient=orient,
        conflict_target=ref,
        witness_cmds=witness_tick0_cmds,
        sustained_horizon_ticks=h_sust,
        sustained_duration_s_min=round(float(dur_s.min().item()), 3) if bool(verified_both.any().item()) else 0.0,
        sustained_duration_s_mean=round(float(dur_s.mean().item()), 3) if bool(verified_both.any().item()) else 0.0,
        sustained_duration_s_max=round(float(dur_s.max().item()), 3) if bool(verified_both.any().item()) else 0.0,
    )


# ===========================================================================
# 1. ThermalNetwork: Multi-zone shared-cooling energy balance (C=2z, M=3z+1)
# ===========================================================================
class ThermalNetwork:
    """Procedural energy balances for multi-zone thermal loads & a shared cooling header.

    For `z >= 2` zones:
      - `C = 2z`: `[air_0..z-1, store_0..z-1]`
      - `M = 3z + 1`: `[local_heat_0..z-1, cool_valve_0..z-1, store_heat_0..z-1, shared_speed]`
    """

    fork = _fork_env

    def __init__(
        self,
        cfg: Any,
        b: int,
        z: int,
        seed: int,
        device: Any,
        steps: int,
        topology: str = "line",
        mode: str = "mixed",
        prior: str = "full",
        stress: bool = False,
        archive_k: int | None = None,
        work_order: Any = "mixed",
        priority_conflict_mix: bool = False,
        target_grid: float = 0.0,
    ) -> None:
        win, k_arch = _validate_net_args(
            "thermal network", cfg, b, z, steps, topology, mode, prior, archive_k
        )
        if priority_conflict_mix and not bool(getattr(cfg, "work_order_input", False)):
            raise ValueError("priority_conflict_mix=True requires cfg.work_order_input=True (F_SPEC_V2=7) (#494)")
        if float(target_grid) < 0.0:
            raise ValueError(f"target_grid must be >= 0, got {target_grid}")
        dev = torch.device(device)
        self.b = int(b)
        self.n = int(z)
        self.c = c = 2 * self.n
        self.m = m = 3 * self.n + 1
        self.steps = int(steps)
        self.dev = device
        self.groups = 1
        self.topology = topology
        self.mode = mode
        self.stress = bool(stress)
        self.archive_k = k_arch
        self.w = win * (1 + k_arch)

        g = torch.Generator(device=dev).manual_seed(int(seed))

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(shape, generator=g, device=dev, dtype=torch.float32)

        def zero(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=dev, dtype=torch.float32)

        self.dt = 5.0 + 10.0 * u(self.b)
        self.air_cap = 85.0 + 150.0 * u(self.b, self.n)
        self.mass_cap = 145.0 + 340.0 * u(self.b, self.n)
        self.ka = 0.22 + 0.37 * u(self.b, self.n)
        self.km = 0.11 + 0.26 * u(self.b, self.n)
        self.kx = 0.16 + 0.26 * u(self.b, self.n)
        self.L = _build_laplacian(self.b, self.n, topology, u, 0.045, 0.085, dev)

        self.air = zero(self.b, self.n)
        self.mass = zero(self.b, self.n)
        self.q = zero(self.b, m)
        self.a = zero(self.b, m)
        self.mob = zero(self.b, m) + 1.0
        self.rate = (0.007 + 0.009 * u(self.b, m)) * self.dt[:, None]
        self.can_read = (u(self.b, m) > 0.23).float()
        inner = (u(self.b, m) < 0.5).float() if mode == "mixed" else (zero(self.b, m) + float(mode == "inner"))
        self.response = 1.0 - inner * torch.exp(-self.dt[:, None] / (15.0 + 34.0 * u(self.b, m)))
        self.role = 1.0 - 0.5 * inner
        self.dead = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.nominal = 1.06 + 0.15 * u(self.b, 1)
        self.avail = self.nominal.clone()
        self.fault = zero(self.b, m)
        self.fault[:, self.n : 2 * self.n] = (u(self.b, self.n) < 0.3).float()
        self.load = zero(self.b, self.n)
        self.heat = 0.18 + 0.23 * u(self.b, self.n)

        self.target = zero(self.b, c)
        self.goal1 = (u(self.b, c) - 0.5) * 0.68
        self.goal2 = (u(self.b, c) - 0.5) * 0.64
        self.zmask = zero(self.b, c)
        self.zmask[:, self.n :] = 1.0
        self.weight = 1.0 - 0.60 * self.zmask
        self.air_lim = 1.45 if self.stress else 2.0
        cm = zero(self.b, c)
        mm = zero(self.b, m)
        cv_lo = torch.cat((zero(self.b, self.n) - self.air_lim, zero(self.b, self.n) - 2.0), dim=1)
        cv_hi = torch.cat((zero(self.b, self.n) + self.air_lim, zero(self.b, self.n) + 2.0), dim=1)
        spec6 = torch.cat(
            (
                torch.stack((cv_lo, cv_hi, cm + 0.15, self.weight, self.zmask, cm), dim=-1),
                torch.stack((mm - 1.0, mm + 1.0, self.rate, mm + 0.022, mm, mm), dim=-1),
            ),
            dim=1,
        )
        self.spec, self.strict_delivery_cv = _init_per_cv_work_order(
            cfg, spec6, self.b, c, m, 0, self.n, seed=int(seed), device=dev, work_order=work_order
        )

        # Only local signs disclosed; remote valves steal cooling when header binds.
        sgn = zero(self.b, c, m)
        for j in range(self.n):
            for i in (j, self.n + j):
                sgn[:, i, j] = 1.0
                sgn[:, i, self.n + j] = -1.0
                sgn[:, i, 2 * self.n + j] = 1.0
        self.prior = _build_prior(sgn, prior, u)

        self.limit = zero(self.b, 1) + 1.0
        self.phys = zero(self.b, c)
        self.y = zero(self.b, c)
        self.snap = zero(self.b, c + m, F_REC)
        self.snap[:, :, 1] = 1.0
        self.snap[:, c:, 5] = self.can_read
        self.snap[:, c:, 7:9] = 1.0
        self.snap[:, c:, 9] = self.role
        self.noise = torch.randn(self.b, self.w + self.steps + 1, c, device=dev, generator=g) * 0.005

        self.last_max_viol = zero(self.b)
        self.last_any_viol = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_econ_cost = zero(self.b)

        self.priority_conflict_mix = bool(priority_conflict_mix)
        self.target_grid = float(target_grid)
        self.priority_stratum = torch.zeros(self.b, device=dev, dtype=torch.long)
        self.priority_attempted_stratum = torch.zeros(self.b, device=dev, dtype=torch.long)

        def _pulse(on: bool) -> None:
            if on:
                self.avail = self.nominal * 0.80
                self.load = self.heat * 0.75
            else:
                self.avail = self.nominal.clone()
                self.load = zero(self.b, self.n)

        pc_plan: torch.Tensor | None = None
        if self.priority_conflict_mix:
            # Separate sub-RNG preserves base plant RNG bit-exact (#494).
            # 0=natural (25%), 1=mutual_conflict_selective (40%), 2=both_feasible (15%),
            # 3=designated_impossible (10%), 4=one_side_auth_drop (10%).
            g_pc = torch.Generator(device=dev).manual_seed((int(seed) ^ 0x494C0AF1) & ((1 << 63) - 1))
            u_pc = torch.rand(self.b, generator=g_pc, device=dev)
            pc_plan = torch.zeros(self.b, device=dev, dtype=torch.long)
            pc_plan = torch.where((u_pc >= 0.25) & (u_pc < 0.65), torch.ones_like(pc_plan), pc_plan)
            pc_plan = torch.where((u_pc >= 0.65) & (u_pc < 0.80), torch.full_like(pc_plan, 2), pc_plan)
            pc_plan = torch.where((u_pc >= 0.80) & (u_pc < 0.90), torch.full_like(pc_plan, 3), pc_plan)
            pc_plan = torch.where(u_pc >= 0.90, torch.full_like(pc_plan, 4), pc_plan)
            # Causal trailing-prehistory header contention for conflict/impossible/auth strata;
            # sufficient supply for both_feasible so target proximity is never a shortcut!
            contention_mask = (pc_plan == 1) | (pc_plan == 3) | (pc_plan == 4)
            feasible_mask = pc_plan == 2

            def _apply_tail_contention() -> None:
                if bool(contention_mask.any().item()):
                    self.avail = torch.where(contention_mask[:, None], self.nominal * 0.65, self.avail)
                    self.load = torch.where(contention_mask[:, None], self.heat * 1.20, self.load)
                if bool(feasible_mask.any().item()):
                    self.avail = torch.where(feasible_mask[:, None], self.nominal * 1.05, self.avail)
                    self.load = torch.where(feasible_mask[:, None], zero(self.b, self.n), self.load)

            on_tail: Callable[[], None] | None = _apply_tail_contention
        else:
            on_tail = None

        full_hist = _run_multi_segment_prehistory(
            self,
            win,
            k_arch,
            u,
            amp=0.50,
            apply_pulse=_pulse,
            flow_fn=self._flow,
            record_fn=self._record,
            dev=dev,
            on_recent_tail=on_tail,
        )

        self.time = 0
        self.target = self.goal1.clone()
        self.dead.zero_()

        def _quantize_scalar(val: float) -> float:
            if self.target_grid > 0.0:
                val = round(val / self.target_grid) * self.target_grid
            return float(torch.tensor(val, dtype=torch.float32).item())

        if self.target_grid > 0.0:
            self.target[:, : self.n] = (
                torch.round(self.target[:, : self.n] / self.target_grid) * self.target_grid
            ).to(dtype=torch.float32)

        if self.priority_conflict_mix and pc_plan is not None and self.strict_delivery_cv is not None:
            self.priority_attempted_stratum = pc_plan.clone()
            # Uniform target resolution across all strata (default grid=0.0 continuous FP32, #497).
            info = analyze_thermal_tick0_conflicts(
                self, grid=self.target_grid, eps=0.001, target_cap=0.45, seed=int(seed) ^ 0x494A11
            )
            tol_n = self.spec[:, : self.n, 2]
            g_sel = torch.Generator(device=dev).manual_seed((int(seed) ^ 0x4945E1) & ((1 << 63) - 1))
            for r_u in range(self.b):
                st_code = int(pc_plan[r_u].item())
                if st_code == 0:
                    # Strictly untouched natural start (identical avail, load, hist, target vs mix=False, #497).
                    self.priority_stratum[r_u] = 0
                elif st_code == 1:
                    if bool(info["picked"][r_u].item()):
                        wi = int(info["pair_idx"][r_u, 0].item())
                        wj = int(info["pair_idx"][r_u, 1].item())
                        self.target[r_u, wi] = info["conflict_target"][r_u, wi]
                        self.target[r_u, wj] = info["conflict_target"][r_u, wj]
                        self.strict_delivery_cv[r_u].zero_()
                        self.strict_delivery_cv[r_u, wi] = True
                        self.priority_stratum[r_u] = 1
                    else:
                        # Contention history was modified -> NEVER mislabel as 'natural' (#497).
                        self.priority_stratum[r_u] = 5
                elif st_code == 2:
                    # Anti-shortcut: boundary-proximate targets on random pair (wi, wj) that ARE jointly feasible!
                    perm_z = torch.randperm(self.n, generator=g_sel, device=dev)
                    wi, wj = int(perm_z[0].item()), int(perm_z[1].item())
                    use_cool = bool((torch.rand(1, generator=g_sel, device=dev) < 0.5).item())
                    y_ref_row = info["y_joint_cool"][r_u] if use_cool else info["y_joint_heat"][r_u]
                    sgn = 1.0 if use_cool else -1.0
                    jit_f = (0.015 + 0.010 * torch.rand(2, generator=g_sel, device=dev)).tolist()
                    ti = _quantize_scalar(float((y_ref_row[wi] - sgn * (tol_n[r_u, wi] - jit_f[0])).clamp(-0.45, 0.45).item()))
                    tj = _quantize_scalar(float((y_ref_row[wj] - sgn * (tol_n[r_u, wj] - jit_f[1])).clamp(-0.45, 0.45).item()))
                    if abs(float(y_ref_row[wi].item()) - ti) <= float(tol_n[r_u, wi].item()) - 0.002 and abs(float(y_ref_row[wj].item()) - tj) <= float(tol_n[r_u, wj].item()) - 0.002:
                        self.target[r_u, wi] = ti
                        self.target[r_u, wj] = tj
                        self.strict_delivery_cv[r_u].zero_()
                        self.strict_delivery_cv[r_u, wi] = True
                        self.priority_stratum[r_u] = 2
                    else:
                        self.priority_stratum[r_u] = 5
                elif st_code == 3:
                    # Designated CV strictly unreachable on tick 0 using single-zone extreme bounds
                    # verified AFTER uniform quantization, FP32 rounding & clamping (#497).
                    perm_z = torch.randperm(self.n, generator=g_sel, device=dev)
                    placed = False
                    for wi_t in perm_z.tolist():
                        wi = int(wi_t)
                        tol_i = float(tol_n[r_u, wi].item())
                        y_min_i = float(info["y_indiv_min"][r_u, wi].item())
                        y_max_i = float(info["y_indiv_max"][r_u, wi].item())
                        pad_i = 0.04 + 0.02 * float(torch.rand(1, generator=g_sel, device=dev).item())
                        cand_lo = _quantize_scalar(max(-0.85, y_min_i - tol_i - pad_i))
                        cand_hi = _quantize_scalar(min(0.85, y_max_i + tol_i + pad_i))
                        ok_lo = (y_min_i - tol_i - cand_lo) > 0.005
                        ok_hi = (cand_hi - (y_max_i + tol_i)) > 0.005
                        if ok_lo and ok_hi:
                            ti = cand_lo if bool((torch.rand(1, generator=g_sel, device=dev) < 0.5).item()) else cand_hi
                        elif ok_lo:
                            ti = cand_lo
                        elif ok_hi:
                            ti = cand_hi
                        else:
                            continue
                        self.target[r_u, wi] = ti
                        self.strict_delivery_cv[r_u].zero_()
                        self.strict_delivery_cv[r_u, wi] = True
                        self.priority_stratum[r_u] = 3
                        placed = True
                        break
                    if not placed:
                        self.priority_stratum[r_u] = 5
                elif st_code == 4:
                    # One-side local authority drop at handover (publicly visible in snap[:, c:, 8]);
                    # reuse matched conflict target pair when available so target values cannot reveal stratum (#497).
                    if bool(info["picked"][r_u].item()):
                        wi = int(info["pair_idx"][r_u, 0].item())
                        wj = int(info["pair_idx"][r_u, 1].item())
                        self.target[r_u, wi] = info["conflict_target"][r_u, wi]
                        self.target[r_u, wj] = info["conflict_target"][r_u, wj]
                    else:
                        perm_z = torch.randperm(self.n, generator=g_sel, device=dev)
                        wi, wj = int(perm_z[0].item()), int(perm_z[1].item())
                    self.mob[r_u, wj] = 0.0
                    self.mob[r_u, self.n + wj] = 0.0
                    self.snap[r_u, c:, 8] = self.mob[r_u]
                    self.strict_delivery_cv[r_u].zero_()
                    self.strict_delivery_cv[r_u, wi] = True
                    self.priority_stratum[r_u] = 4
            self.goal1 = self.target.clone()
            self.spec[:, :c, 6] = self.strict_delivery_cv.to(dtype=self.spec.dtype)
        elif self.target_grid > 0.0:
            self.goal1 = self.target.clone()

        self.snap[:, :c, 3] = self.target
        full_hist[:, -1] = self.snap
        self.archive, self.hist = _split_archive_and_hist(full_hist, win, k_arch)

    def priority_conflict_strata(self) -> dict[str, int]:
        """Return per-stratum base-unit counts for anti-shortcut priority-conflict coverage (#494/#497)."""
        out: dict[str, int] = {}
        st_base = self.priority_stratum[:: self.groups]
        for idx, name in enumerate(PRIORITY_CONFLICT_STRATA):
            out[name] = int((st_base == idx).sum().item())
        return out

    def priority_conflict_diagnostics(self) -> dict[str, Any]:
        """Detailed attempted vs realized stratum coverage (paired, unpaired, mode, target_grid) (#497)."""
        att_base = self.priority_attempted_stratum[:: self.groups]
        real_base = self.priority_stratum[:: self.groups]
        attempted = {name: int((att_base == idx).sum().item()) for idx, name in enumerate(PRIORITY_CONFLICT_STRATA[:5])}
        realized = {name: int((real_base == idx).sum().item()) for idx, name in enumerate(PRIORITY_CONFLICT_STRATA)}
        return dict(
            mode=self.mode,
            topology=self.topology,
            z=self.n,
            target_grid=self.target_grid,
            attempted=attempted,
            realized=realized,
            paired_conflict_count=realized["mutual_conflict_selective"],
            unpaired_contention_count=realized["contention_unpaired"],
        )

    def _flow(self, f: torch.Tensor) -> None:
        n = self.n
        self.q = (self.q + self.rate * f * self.mob).clamp(-1.0, 1.0)
        self.a = self.a + self.response * (self.q - self.a)
        h, v, w, p = self.a.split([n, n, n, 1], dim=-1)
        desired = 1.0 + 0.84 * v
        supply = self.avail * (1.0 + 0.34 * p) * n
        self.limit = torch.minimum(torch.ones_like(supply), supply / desired.sum(dim=-1, keepdim=True).clamp_min(1e-4))
        delivered = desired * self.limit
        conv = self.kx * (self.air - self.mass)
        between = torch.bmm(self.L, self.air[:, :, None]).squeeze(-1)
        heat = 0.58 * h + 0.48 - 0.48 * delivered * (1.0 + 0.18 * self.air) + self.load
        in_air = heat + between - self.ka * self.air - conv
        in_mass = 0.37 * w - self.km * self.mass + conv
        self.air = (self.air + self.dt[:, None] * in_air / self.air_cap).clamp(-4.0, 4.0)
        self.mass = (self.mass + self.dt[:, None] * in_mass / self.mass_cap).clamp(-4.0, 4.0)

    def _record(self, req: torch.Tensor, t: int) -> None:
        self.phys = torch.cat((self.air, self.mass), dim=1)
        self.y = self.phys + self.noise[:, t]
        self.snap[:, : self.c, 0] = self.y
        self.snap[:, : self.c, 3] = self.target
        self.snap[:, self.c :, 0] = self.q
        self.snap[:, self.c :, 3] = req
        self.snap[:, self.c :, 4] = (self.q - self.a) * self.can_read
        self.snap[:, self.c :, 6] = (self.q.abs() > 0.999) * self.q.sign() * self.can_read
        self.snap[:, self.c :, 8] = self.mob

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one thermal control tick in FP32 with zero CPU syncs."""
        act = action.to(dtype=torch.float32)
        prev_dead = self.dead
        active = (~prev_dead).float()
        req = act * active[:, None] * self.mob
        old = self.a
        q0 = self.q
        self._flow(req)

        phys_now = torch.cat((self.air, self.mass), dim=-1)
        e = phys_now - self.target
        off = (e.abs() - 0.15 * self.zmask).relu()
        travel = (self.a - old).abs()
        move = (self.q - q0).abs()
        loss = (
            (self.weight * off.square()).mean(1)
            + _per_cv_strict_surcharge(e.abs(), self.spec[:, : self.c, 2], self.strict_delivery_cv)
            + 0.022 * (travel / self.rate).square().mean(1)
            + 0.018 * (move / self.rate).mean(1)
        )
        viol_vec = torch.maximum(
            (self.spec[:, : self.c, 0] - phys_now).relu(),
            (phys_now - self.spec[:, : self.c, 1]).relu(),
        )
        num_fail_now = ~torch.isfinite(loss)
        bad_proc = (self.air.abs() > self.air_lim).any(1)
        bad = bad_proc | num_fail_now
        trip = (~prev_dead) & bad
        self.dead = prev_dead | bad
        self.last_max_viol = viol_vec.max(dim=1).values * active
        self.last_any_viol = ((viol_vec > 0.0).any(dim=1) | bad) & (~prev_dead)
        self.last_econ_cost = torch.zeros_like(active)
        raw_op = torch.nan_to_num(loss * active, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        post_ev = 0.5 * trip.float() + 3.0 * self.dead.float()
        self.last_new_process_trip = ((~prev_dead) & bad_proc & (~num_fail_now)).float()
        self.last_new_numeric_fail = ((~prev_dead) & num_fail_now).float()
        self.last_new_auth_exit = torch.zeros_like(active)
        self.last_raw_op_cost = raw_op
        self.last_post_event_cost = post_ev
        cost = loss * active + post_ev

        self.time += 1
        if self.time == self.steps // 4:
            self.avail = self.nominal * (0.47 if self.stress else 0.78)
            self.load = self.heat * (2.0 if self.stress else 1.0)
            self.mob = 1.0 - self.fault
        if self.time == self.steps // 2:
            self.target = self.goal2
        if self.time == (self.steps * 3) // 4:
            self.avail = self.nominal.clone()
            self.mob = torch.ones_like(self.mob)
            self.load = torch.zeros_like(self.load)

        self._record(req, self.w + self.time)
        _spec_ok = e.abs() <= self.spec[:, : self.c, 2]
        self.last_spec_in_band_frac = _spec_ok.float().mean(1) * active
        self.last_spec_all_in_band = _spec_ok.all(1).float() * active
        metrics = torch.stack(
            (
                off.mean(1) * active,
                travel.sum(1) * active,
                trip.float(),
                active,
                (e.abs() <= 0.15).float().mean(1) * active,
                move.sum(1) * active,
            ),
            dim=-1,
        )
        return cost, metrics


# ===========================================================================
# 2. HeaderBufferNetwork: Multi-unit inventory/buffer + heat-exchange cascade
#    sharing a constrained utility header (C=2z, M=2z+1)
# ===========================================================================
class HeaderBufferNetwork:
    """Compositional multi-unit buffer-tank + reboiler-trim network on a shared header.

    For `z >= 2` interconnected vessels:
      - `C = 2z`: tracked outlet qualities `x_0..z-1` (`zmask=0`) + zone-controlled
        normalized buffer levels `l_0..z-1 = (h - 1.0) / 0.5` (`zmask=1`).
      - `M = 2z + 1`: local feed valves `u_0..z-1` (shared utility header), local
        reboiler/drain trim valves `r_0..z-1`, and shared header pressure setpoint `p`.
    """

    fork = _fork_env

    def __init__(
        self,
        cfg: Any,
        b: int,
        z: int,
        seed: int,
        device: Any,
        steps: int,
        topology: str = "line",
        mode: str = "mixed",
        prior: str = "full",
        stress: bool = False,
        archive_k: int | None = None,
        work_order: Any = "mixed",
    ) -> None:
        win, k_arch = _validate_net_args(
            "header-buffer network", cfg, b, z, steps, topology, mode, prior, archive_k
        )
        dev = torch.device(device)
        self.b = int(b)
        self.n = int(z)
        self.c = c = 2 * self.n
        self.m = m = 2 * self.n + 1
        self.steps = int(steps)
        self.dev = device
        self.groups = 1
        self.topology = topology
        self.mode = mode
        self.stress = bool(stress)
        self.archive_k = k_arch
        self.w = win * (1 + k_arch)

        g = torch.Generator(device=dev).manual_seed(int(seed))

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(shape, generator=g, device=dev, dtype=torch.float32)

        def zero(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=dev, dtype=torch.float32)

        self.dt = 3.0 + 7.0 * u(self.b)
        self.area = 20.0 + 35.0 * u(self.b, self.n)
        self.tau_x = 18.0 + 32.0 * u(self.b, self.n)
        self.k_in = 0.55 + 0.30 * u(self.b, self.n)
        self.k_trim = 0.75 + 0.30 * u(self.b, self.n)
        self.k_loss = 0.45 + 0.35 * u(self.b, self.n)
        self.k_hx = 0.15 + 0.20 * u(self.b, self.n)

        # Mass-conserving hydraulic and enthalpy-conserving recycle Laplacians.
        self.L_h = _build_laplacian(self.b, self.n, topology, u, 0.06, 0.10, dev)
        self.L_x = _build_laplacian(self.b, self.n, topology, u, 0.05, 0.09, dev)

        self.h = zero(self.b, self.n) + 1.0
        self.x = zero(self.b, self.n)
        self.q = zero(self.b, m)
        self.a = zero(self.b, m)
        self.mob = zero(self.b, m) + 1.0
        self.rate = ((0.012 + 0.014 * u(self.b, m)) * self.dt[:, None]).clamp(0.06, 0.32)
        self.can_read = (u(self.b, m) > 0.20).float()
        inner = (u(self.b, m) < 0.5).float() if mode == "mixed" else (zero(self.b, m) + float(mode == "inner"))
        self.response = 1.0 - inner * torch.exp(-self.dt[:, None] / (10.0 + 25.0 * u(self.b, m)))
        self.role = 1.0 - 0.5 * inner
        self.dead = torch.zeros(self.b, device=dev, dtype=torch.bool)

        self.nominal = 1.05 + 0.15 * u(self.b, 1)
        self.avail = self.nominal.clone()
        self.limit = zero(self.b, 1) + 1.0
        self.fault = zero(self.b, m)
        self.fault[:, : self.n] = (u(self.b, self.n) < 0.25).float()
        self.demand_load = zero(self.b, self.n)
        self.demand_base = 0.08 + 0.08 * u(self.b, self.n)
        self.q_load = zero(self.b, self.n)
        self.q_dist_base = 0.16 + 0.18 * u(self.b, self.n)

        self.target = zero(self.b, c)
        self.goal1 = torch.cat(((u(self.b, self.n) - 0.5) * 0.64, (u(self.b, self.n) - 0.5) * 0.48), dim=1)
        self.goal2 = torch.cat(((u(self.b, self.n) - 0.5) * 0.60, (u(self.b, self.n) - 0.5) * 0.44), dim=1)
        self.zmask = zero(self.b, c)
        self.zmask[:, self.n :] = 1.0
        self.weight = 1.0 - 0.55 * self.zmask
        self.x_lim = 1.45 if self.stress else 2.0
        self.h_lo = 0.25 if self.stress else 0.15
        self.h_hi = 1.75 if self.stress else 1.85
        l_lo = (self.h_lo - 1.0) / 0.50
        l_hi = (self.h_hi - 1.0) / 0.50
        cm = zero(self.b, c)
        mm = zero(self.b, m)
        cv_lo = torch.cat((zero(self.b, self.n) - self.x_lim, zero(self.b, self.n) + l_lo), dim=1)
        cv_hi = torch.cat((zero(self.b, self.n) + self.x_lim, zero(self.b, self.n) + l_hi), dim=1)
        spec6 = torch.cat(
            (
                torch.stack((cv_lo, cv_hi, cm + 0.15, self.weight, self.zmask, cm), dim=-1),
                torch.stack((mm - 1.0, mm + 1.0, self.rate, mm + 0.022, mm, mm), dim=-1),
            ),
            dim=1,
        )
        self.spec, self.strict_delivery_cv = _init_per_cv_work_order(
            cfg, spec6, self.b, c, m, 0, self.n, seed=int(seed), device=dev, work_order=work_order
        )

        # Full-rank 2x2 local Jacobian: feed valve (-x, +h), trim valve (+x, -h).
        sgn = zero(self.b, c, m)
        for j in range(self.n):
            sgn[:, j, j] = -1.0
            sgn[:, self.n + j, j] = 1.0
            sgn[:, j, self.n + j] = 1.0
            sgn[:, self.n + j, self.n + j] = -1.0
        self.prior = _build_prior(sgn, prior, u)

        self.phys = zero(self.b, c)
        self.y = zero(self.b, c)
        self.snap = zero(self.b, c + m, F_REC)
        self.snap[:, :, 1] = 1.0
        self.snap[:, c:, 5] = self.can_read
        self.snap[:, c:, 7:9] = 1.0
        self.snap[:, c:, 9] = self.role
        self.noise = torch.randn(self.b, self.w + self.steps + 1, c, device=dev, generator=g) * 0.005

        self._sub_peak_viol = zero(self.b)
        self._sub_bad = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_max_viol = zero(self.b)
        self.last_any_viol = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_econ_cost = zero(self.b)

        def _pulse(on: bool) -> None:
            if on:
                self.avail = self.nominal * 0.84
                self.demand_load = self.demand_base * 0.85
                self.q_load = self.q_dist_base * 0.85
            else:
                self.avail = self.nominal.clone()
                self.demand_load = zero(self.b, self.n)
                self.q_load = zero(self.b, self.n)

        full_hist = _run_multi_segment_prehistory(
            self, win, k_arch, u, amp=0.28, apply_pulse=_pulse, flow_fn=self._flow, record_fn=self._record, dev=dev
        )

        self.time = 0
        self.target = self.goal1
        self.snap[:, :c, 3] = self.target
        full_hist[:, -1] = self.snap
        self.dead.zero_()
        self.archive, self.hist = _split_archive_and_hist(full_hist, win, k_arch)

    def _flow(self, f: torch.Tensor) -> None:
        n = self.n
        self.q = (self.q + self.rate * f * self.mob).clamp(-1.0, 1.0)
        self.a = self.a + self.response * (self.q - self.a)
        u_feed, r_trim, p_hdr = self.a.split([n, n, 1], dim=-1)

        d_req = 1.0 + 0.65 * u_feed
        q_cap = self.avail * (1.0 + 0.35 * p_hdr) * n
        self.limit = torch.minimum(torch.ones_like(q_cap), q_cap / d_req.sum(dim=-1, keepdim=True).clamp_min(1e-4))
        f_in = d_req * self.limit
        c_out = 1.0 + 0.30 * r_trim

        sub_dt = 0.25 * self.dt[:, None]
        peak_viol = torch.zeros(self.h.shape[0], device=self.h.device, dtype=torch.float32)
        any_bad = torch.zeros(self.h.shape[0], device=self.h.device, dtype=torch.bool)
        cv_lo = self.spec[:, : self.c, 0]
        cv_hi = self.spec[:, : self.c, 1]

        for _ in range(4):
            h_pos = self.h.clamp_min(0.02)
            root_h = h_pos.sqrt()
            f_out = c_out * root_h
            inter_h = torch.bmm(self.L_h, root_h[:, :, None]).squeeze(-1)
            inter_x = torch.bmm(self.L_x, self.x[:, :, None]).squeeze(-1)
            dh = (f_in - f_out + inter_h - self.demand_load) / self.area
            holdup_cap = self.tau_x * h_pos.clamp(0.4, 1.8)
            dx = (
                -self.k_in * (f_in - 1.0)
                + self.k_trim * r_trim
                - self.k_loss * self.x
                + inter_x
                + self.k_hx * (h_pos - 1.0)
                + self.q_load
            ) / holdup_cap
            self.h = (self.h + sub_dt * dh).clamp(0.02, 2.50)
            self.x = (self.x + sub_dt * dx).clamp(-4.0, 4.0)

            l_sub = (self.h - 1.0) / 0.50
            p_sub = torch.cat((self.x, l_sub), dim=1)
            v_sub = torch.maximum((cv_lo - p_sub).relu(), (p_sub - cv_hi).relu()).max(dim=1).values
            peak_viol = torch.maximum(peak_viol, v_sub)
            b_sub = (self.x.abs() > self.x_lim).any(1) | (self.h < self.h_lo).any(1) | (self.h > self.h_hi).any(1)
            any_bad = any_bad | b_sub

        self._sub_peak_viol = peak_viol
        self._sub_bad = any_bad

    def _record(self, req: torch.Tensor, t: int) -> None:
        l_norm = (self.h - 1.0) / 0.50
        self.phys = torch.cat((self.x, l_norm), dim=1)
        self.y = self.phys + self.noise[:, t]
        self.snap[:, : self.c, 0] = self.y
        self.snap[:, : self.c, 3] = self.target
        self.snap[:, self.c :, 0] = self.q
        self.snap[:, self.c :, 3] = req
        self.snap[:, self.c :, 4] = (self.q - self.a) * self.can_read
        self.snap[:, self.c :, 6] = (self.q.abs() > 0.999) * self.q.sign() * self.can_read
        self.snap[:, self.c :, 8] = self.mob

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one header-buffer control tick in FP32 with zero CPU syncs."""
        act = action.to(dtype=torch.float32)
        prev_dead = self.dead
        active = (~prev_dead).float()
        req = act * active[:, None] * self.mob
        old = self.a
        q0 = self.q
        self._flow(req)

        l_norm = (self.h - 1.0) / 0.50
        e = torch.cat((self.x, l_norm), dim=-1) - self.target
        off = (e.abs() - 0.15 * self.zmask).relu()
        travel = (self.a - old).abs()
        move = (self.q - q0).abs()
        loss = (
            (self.weight * off.square()).mean(1)
            + _per_cv_strict_surcharge(e.abs(), self.spec[:, : self.c, 2], self.strict_delivery_cv)
            + 0.022 * (travel / self.rate).square().mean(1)
            + 0.018 * (move / self.rate).mean(1)
        )
        num_fail_now = ~torch.isfinite(loss)
        bad_proc = self._sub_bad
        bad = bad_proc | num_fail_now
        trip = (~prev_dead) & bad
        self.dead = prev_dead | bad
        self.last_max_viol = self._sub_peak_viol * active
        self.last_any_viol = ((self._sub_peak_viol > 0.0) | bad) & (~prev_dead)
        self.last_econ_cost = torch.zeros_like(active)
        raw_op = torch.nan_to_num(loss * active, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        post_ev = 0.5 * trip.float() + 3.0 * self.dead.float()
        self.last_new_process_trip = ((~prev_dead) & bad_proc & (~num_fail_now)).float()
        self.last_new_numeric_fail = ((~prev_dead) & num_fail_now).float()
        self.last_new_auth_exit = torch.zeros_like(active)
        self.last_raw_op_cost = raw_op
        self.last_post_event_cost = post_ev
        cost = loss * active + post_ev

        self.time += 1
        if self.time == self.steps // 4:
            self.avail = self.nominal * (0.68 if self.stress else 0.84)
            self.demand_load = self.demand_base * (1.45 if self.stress else 1.0)
            self.q_load = self.q_dist_base * (1.75 if self.stress else 1.0)
            self.mob = 1.0 - self.fault
        if self.time == self.steps // 2:
            self.target = self.goal2
        if self.time == (self.steps * 3) // 4:
            self.avail = self.nominal.clone()
            self.mob = torch.ones_like(self.mob)
            self.demand_load = torch.zeros_like(self.demand_load)
            self.q_load = torch.zeros_like(self.q_load)

        self._record(req, self.w + self.time)
        _spec_ok = e.abs() <= self.spec[:, : self.c, 2]
        self.last_spec_in_band_frac = _spec_ok.float().mean(1) * active
        self.last_spec_all_in_band = _spec_ok.all(1).float() * active
        metrics = torch.stack(
            (
                off.mean(1) * active,
                travel.sum(1) * active,
                trip.float(),
                active,
                (e.abs() <= 0.15).float().mean(1) * active,
                move.sum(1) * active,
            ),
            dim=-1,
        )
        return cost, metrics


# ===========================================================================
# 3. HeatExchangerRecycleNet: Counter-current HX train + recycle loop + fouling
#    + shared utility header (C=2z, M=2z+1)
# ===========================================================================
class HeatExchangerRecycleNet:
    """Counter-current heat-exchanger train with thermal recycle, fouling, and shared utility.

    For `z >= 2` exchanger stages:
      - `C = 2z`: tracked hot-side outlet temperatures `T_h_0..z-1` (`zmask=0`) +
        zone-controlled cold/recycle stream temperatures `T_c_0..z-1` (`zmask=1`).
      - `M = 2z + 1`: per-unit utility cooling valves `v_util_0..z-1` (shared header),
        per-unit bypass/reheat split valves `u_byp_0..z-1` (mild inverse-response
        wall-vs-stream dynamics), and shared utility header pressure setpoint `p_hdr`.

    Conservation invariants:
      - Internal exchanger heat `Q_hx = UA * (T_h - T_c)` leaves `T_h` and enters `T_c`.
      - Topological recycle Laplacians satisfy `1^T L_h = 0`, `1^T L_c = 0`.
      - Shared recycle loop `T_loop` exchanges `q_loop = k_loop * (T_loop - T_c)` with
        exact zero net energy leak (`sum(q_loop) + (-sum(q_loop)) = 0`).
      - Shared utility allocation satisfies `sum(f_util) <= Q_cap`.
    """

    fork = _fork_env

    def __init__(
        self,
        cfg: Any,
        b: int,
        z: int,
        seed: int,
        device: Any,
        steps: int,
        topology: str = "line",
        mode: str = "mixed",
        prior: str = "full",
        stress: bool = False,
        archive_k: int | None = None,
        work_order: Any = "mixed",
    ) -> None:
        win, k_arch = _validate_net_args(
            "hx-recycle network", cfg, b, z, steps, topology, mode, prior, archive_k
        )
        dev = torch.device(device)
        self.b = int(b)
        self.n = int(z)
        self.c = c = 2 * self.n
        self.m = m = 2 * self.n + 1
        self.steps = int(steps)
        self.dev = device
        self.groups = 1
        self.topology = topology
        self.mode = mode
        self.stress = bool(stress)
        self.archive_k = k_arch
        self.w = win * (1 + k_arch)

        g = torch.Generator(device=dev).manual_seed(int(seed))

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(shape, generator=g, device=dev, dtype=torch.float32)

        def zero(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=dev, dtype=torch.float32)

        self.dt = 4.0 + 8.0 * u(self.b)
        self.cap_h = 26.0 + 36.0 * u(self.b, self.n)
        self.cap_c = 32.0 + 44.0 * u(self.b, self.n)
        self.cap_loop = (42.0 + 28.0 * u(self.b, 1)) * float(self.n)
        self.ua0 = 0.28 + 0.24 * u(self.b, self.n)
        self.k_loop = 0.14 + 0.14 * u(self.b, self.n)
        self.k_amb_h = 0.34 + 0.22 * u(self.b, self.n)
        self.k_amb_c = 0.34 + 0.22 * u(self.b, self.n)
        self.k_util = 0.85 + 0.35 * u(self.b, self.n)
        self.k_byp_h = 0.32 + 0.16 * u(self.b, self.n)
        self.k_byp_c = 0.68 + 0.26 * u(self.b, self.n)
        # Mild inverse-response bypass time constants (wall lag faster than stream lag).
        self.tau_w = (1.1 + 0.6 * u(self.b, self.n)) * self.dt[:, None]
        self.tau_s = (5.2 + 2.8 * u(self.b, self.n)) * self.dt[:, None]

        self.L_h = _build_laplacian(self.b, self.n, topology, u, 0.05, 0.08, dev)
        self.L_c = _build_laplacian(self.b, self.n, topology, u, 0.06, 0.09, dev)

        # Physical thermal states & fouling state.
        self.t_h = zero(self.b, self.n)
        self.t_c = zero(self.b, self.n)
        self.t_loop = zero(self.b, 1)
        self.w_byp = zero(self.b, self.n)
        self.s_byp = zero(self.b, self.n)
        self.foul = zero(self.b, self.n)
        self.foul_target = zero(self.b, self.n)
        self.foul_base = 0.14 + 0.12 * u(self.b, self.n)

        self.q = zero(self.b, m)
        self.a = zero(self.b, m)
        self.mob = zero(self.b, m) + 1.0
        self.rate = ((0.011 + 0.013 * u(self.b, m)) * self.dt[:, None]).clamp(0.06, 0.30)
        self.can_read = (u(self.b, m) > 0.20).float()
        inner = (u(self.b, m) < 0.5).float() if mode == "mixed" else (zero(self.b, m) + float(mode == "inner"))
        self.response = 1.0 - inner * torch.exp(-self.dt[:, None] / (12.0 + 26.0 * u(self.b, m)))
        self.role = 1.0 - 0.5 * inner
        self.dead = torch.zeros(self.b, device=dev, dtype=torch.bool)

        self.nominal = 1.08 + 0.16 * u(self.b, 1)
        self.avail = self.nominal.clone()
        self.limit = zero(self.b, 1) + 1.0
        self.fault = zero(self.b, m)
        # 30% utility-valve outage under stress (always keeping >= 1 healthy utility valve).
        raw_fault = u(self.b, self.n) < 0.30
        all_fault = raw_fault.all(dim=1)
        raw_fault = raw_fault & (~all_fault[:, None])
        self.fault[:, : self.n] = raw_fault.float()
        self.hot_load = zero(self.b, self.n)
        self.hot_load_base = 0.18 + 0.18 * u(self.b, self.n)

        self.target = zero(self.b, c)
        self.goal1 = torch.cat(((u(self.b, self.n) - 0.5) * 0.62, (u(self.b, self.n) - 0.5) * 0.50), dim=1)
        self.goal2 = torch.cat(((u(self.b, self.n) - 0.5) * 0.58, (u(self.b, self.n) - 0.5) * 0.46), dim=1)
        self.zmask = zero(self.b, c)
        self.zmask[:, self.n :] = 1.0
        self.weight = 1.0 - 0.55 * self.zmask
        self.th_lim = 1.45 if self.stress else 2.0
        self.tc_lim = 1.65 if self.stress else 2.0
        cm = zero(self.b, c)
        mm = zero(self.b, m)
        cv_lo = torch.cat((zero(self.b, self.n) - self.th_lim, zero(self.b, self.n) - self.tc_lim), dim=1)
        cv_hi = torch.cat((zero(self.b, self.n) + self.th_lim, zero(self.b, self.n) + self.tc_lim), dim=1)
        spec6 = torch.cat(
            (
                torch.stack((cv_lo, cv_hi, cm + 0.15, self.weight, self.zmask, cm), dim=-1),
                torch.stack((mm - 1.0, mm + 1.0, self.rate, mm + 0.022, mm, mm), dim=-1),
            ),
            dim=1,
        )
        self.spec, self.strict_delivery_cv = _init_per_cv_work_order(
            cfg, spec6, self.b, c, m, 0, self.n, seed=int(seed), device=dev, work_order=work_order
        )

        # Local disclosed directions: utility valve cools T_h (-1); bypass warms T_h (+1) & T_c (+1).
        sgn = zero(self.b, c, m)
        for j in range(self.n):
            sgn[:, j, j] = -1.0
            sgn[:, j, self.n + j] = 1.0
            sgn[:, self.n + j, self.n + j] = 1.0
        self.prior = _build_prior(sgn, prior, u)

        self.phys = zero(self.b, c)
        self.y = zero(self.b, c)
        self.snap = zero(self.b, c + m, F_REC)
        self.snap[:, :, 1] = 1.0
        self.snap[:, c:, 5] = self.can_read
        self.snap[:, c:, 7:9] = 1.0
        self.snap[:, c:, 9] = self.role
        self.noise = torch.randn(self.b, self.w + self.steps + 1, c, device=dev, generator=g) * 0.005

        self._sub_peak_viol = zero(self.b)
        self._sub_bad = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_max_viol = zero(self.b)
        self.last_any_viol = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_econ_cost = zero(self.b)

        def _pulse(on: bool) -> None:
            if on:
                self.avail = self.nominal * 0.82
                self.hot_load = self.hot_load_base * 0.75
                self.foul_target = self.foul_base * 0.60
            else:
                self.avail = self.nominal.clone()
                self.hot_load = zero(self.b, self.n)
                self.foul_target = zero(self.b, self.n)

        full_hist = _run_multi_segment_prehistory(
            self, win, k_arch, u, amp=0.32, apply_pulse=_pulse, flow_fn=self._flow, record_fn=self._record, dev=dev
        )

        # Reset fouling smoothly to clean pre-run baseline at takeover.
        self.foul = self.foul * 0.25
        self.foul_target = self.foul_base * (1.45 if self.stress else 0.75)
        self.time = 0
        self.target = self.goal1
        self.snap[:, :c, 3] = self.target
        full_hist[:, -1] = self.snap
        self.dead.zero_()
        self.archive, self.hist = _split_archive_and_hist(full_hist, win, k_arch)

    def _flow(self, f: torch.Tensor) -> None:
        n = self.n
        self.q = (self.q + self.rate * f * self.mob).clamp(-1.0, 1.0)
        self.a = self.a + self.response * (self.q - self.a)
        v_util, u_byp, p_hdr = self.a.split([n, n, 1], dim=-1)

        d_req = 1.0 + 0.72 * v_util
        q_cap = self.avail * (1.0 + 0.36 * p_hdr) * n
        self.limit = torch.minimum(torch.ones_like(q_cap), q_cap / d_req.sum(dim=-1, keepdim=True).clamp_min(1e-4))
        f_util = d_req * self.limit

        sub_dt = 0.25 * self.dt[:, None]
        aw = -torch.expm1(-sub_dt / self.tau_w.clamp_min(1e-3))
        as_ = -torch.expm1(-sub_dt / self.tau_s.clamp_min(1e-3))
        af = -torch.expm1(-sub_dt / (18.0 * self.dt[:, None]))

        peak_viol = torch.zeros(self.t_h.shape[0], device=self.t_h.device, dtype=torch.float32)
        any_bad = torch.zeros(self.t_h.shape[0], device=self.t_h.device, dtype=torch.bool)
        cv_lo = self.spec[:, : self.c, 0]
        cv_hi = self.spec[:, : self.c, 1]

        for _ in range(4):
            self.w_byp = self.w_byp + aw * (u_byp - self.w_byp)
            self.s_byp = self.s_byp + as_ * (u_byp - self.s_byp)
            self.foul = (self.foul + af * (self.foul_target - self.foul)).clamp(0.0, 0.55)

            # Mild inverse response on cold/recycle stream (steady-state gain +1.0).
            byp_inv = 1.45 * self.s_byp - 0.45 * self.w_byp
            ua_eff = self.ua0 * (1.0 - self.foul) * (1.0 - 0.14 * self.w_byp).clamp(0.35, 1.35)
            q_hx = ua_eff * (self.t_h - self.t_c)
            q_loop = self.k_loop * (self.t_loop - self.t_c)
            inter_h = torch.bmm(self.L_h, self.t_h[:, :, None]).squeeze(-1)
            inter_c = torch.bmm(self.L_c, self.t_c[:, :, None]).squeeze(-1)

            in_h = (
                -q_hx
                + inter_h
                - self.k_util * (f_util - 1.0)
                + self.k_byp_h * self.w_byp
                - self.k_amb_h * self.t_h
                + self.hot_load
            )
            in_c = (
                q_hx
                + inter_c
                + q_loop
                + self.k_byp_c * byp_inv
                - self.k_amb_c * self.t_c
            )
            in_loop = -q_loop.sum(dim=-1, keepdim=True)

            self.t_h = (self.t_h + sub_dt * in_h / self.cap_h).clamp(-4.0, 4.0)
            self.t_c = (self.t_c + sub_dt * in_c / self.cap_c).clamp(-4.0, 4.0)
            self.t_loop = (self.t_loop + sub_dt * in_loop / self.cap_loop).clamp(-4.0, 4.0)

            p_sub = torch.cat((self.t_h, self.t_c), dim=1)
            v_sub = torch.maximum((cv_lo - p_sub).relu(), (p_sub - cv_hi).relu()).max(dim=1).values
            peak_viol = torch.maximum(peak_viol, v_sub)
            b_sub = (self.t_h.abs() > self.th_lim).any(1) | (self.t_c.abs() > self.tc_lim).any(1)
            any_bad = any_bad | b_sub

        self._sub_peak_viol = peak_viol
        self._sub_bad = any_bad

    def _record(self, req: torch.Tensor, t: int) -> None:
        self.phys = torch.cat((self.t_h, self.t_c), dim=1)
        self.y = self.phys + self.noise[:, t]
        self.snap[:, : self.c, 0] = self.y
        self.snap[:, : self.c, 3] = self.target
        self.snap[:, self.c :, 0] = self.q
        self.snap[:, self.c :, 3] = req
        self.snap[:, self.c :, 4] = (self.q - self.a) * self.can_read
        self.snap[:, self.c :, 6] = (self.q.abs() > 0.999) * self.q.sign() * self.can_read
        self.snap[:, self.c :, 8] = self.mob

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one heat-exchanger recycle control tick in FP32 with zero CPU syncs."""
        act = action.to(dtype=torch.float32)
        prev_dead = self.dead
        active = (~prev_dead).float()
        req = act * active[:, None] * self.mob
        old = self.a
        q0 = self.q
        self._flow(req)

        e = torch.cat((self.t_h, self.t_c), dim=-1) - self.target
        off = (e.abs() - 0.15 * self.zmask).relu()
        travel = (self.a - old).abs()
        move = (self.q - q0).abs()
        loss = (
            (self.weight * off.square()).mean(1)
            + _per_cv_strict_surcharge(e.abs(), self.spec[:, : self.c, 2], self.strict_delivery_cv)
            + 0.022 * (travel / self.rate).square().mean(1)
            + 0.018 * (move / self.rate).mean(1)
        )
        num_fail_now = ~torch.isfinite(loss)
        bad_proc = self._sub_bad
        bad = bad_proc | num_fail_now
        trip = (~prev_dead) & bad
        self.dead = prev_dead | bad
        self.last_max_viol = self._sub_peak_viol * active
        self.last_any_viol = ((self._sub_peak_viol > 0.0) | bad) & (~prev_dead)
        self.last_econ_cost = torch.zeros_like(active)
        raw_op = torch.nan_to_num(loss * active, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        post_ev = 0.5 * trip.float() + 3.0 * self.dead.float()
        self.last_new_process_trip = ((~prev_dead) & bad_proc & (~num_fail_now)).float()
        self.last_new_numeric_fail = ((~prev_dead) & num_fail_now).float()
        self.last_new_auth_exit = torch.zeros_like(active)
        self.last_raw_op_cost = raw_op
        self.last_post_event_cost = post_ev
        cost = loss * active + post_ev

        self.time += 1
        if self.time == self.steps // 4:
            self.avail = self.nominal * (0.64 if self.stress else 0.82)
            self.hot_load = self.hot_load_base * (1.75 if self.stress else 1.0)
            self.foul_target = self.foul_base * (2.0 if self.stress else 1.0)
            self.mob = 1.0 - self.fault
        if self.time == self.steps // 2:
            self.target = self.goal2
        if self.time == (self.steps * 3) // 4:
            self.avail = self.nominal.clone()
            self.mob = torch.ones_like(self.mob)
            self.hot_load = torch.zeros_like(self.hot_load)
            self.foul_target = self.foul_base * 0.65

        self._record(req, self.w + self.time)
        _spec_ok = e.abs() <= self.spec[:, : self.c, 2]
        self.last_spec_in_band_frac = _spec_ok.float().mean(1) * active
        self.last_spec_all_in_band = _spec_ok.all(1).float() * active
        metrics = torch.stack(
            (
                off.mean(1) * active,
                travel.sum(1) * active,
                trip.float(),
                active,
                (e.abs() <= 0.15).float().mean(1) * active,
                move.sum(1) * active,
            ),
            dim=-1,
        )
        return cost, metrics


# ===========================================================================
# 4. ParallelUtilityNetwork: Parallel pumps/compressors on shared discharge
#    header with nonlinear power & visible electricity price (C=z+2, M=2z+1)
# ===========================================================================
class ParallelUtilityNetwork:
    """Parallel pump/compressor units feeding a shared discharge header.

    For `z >= 2` parallel units:
      - `C = z + 2`: `z` unit surge margins `m_s_0..z-1` (`zmask=1`, explicit surge
        lower bound in `spec[:, :z, 0]`) + shared discharge header pressure `P_hdr`
        (`zmask=0`) + total net delivery flow `Q_deliv` (`zmask=0`).
      - `M = 2z + 1`: `z` unit speed setpoints `N_spd_0..z-1` + `z` unit anti-surge
        recycle valves `r_rec_0..z-1` + shared header bypass/trim valve `v_trim`.
    """

    fork = _fork_env

    def __init__(
        self,
        cfg: Any,
        b: int,
        z: int,
        seed: int,
        device: Any,
        steps: int,
        topology: str = "line",
        mode: str = "mixed",
        prior: str = "full",
        stress: bool = False,
        archive_k: int | None = None,
        work_order: Any = "mixed",
    ) -> None:
        win, k_arch = _validate_net_args(
            "parallel-utility network", cfg, b, z, steps, topology, mode, prior, archive_k
        )
        dev = torch.device(device)
        self.b = int(b)
        self.n = int(z)
        self.c = c = self.n + 2
        self.m = m = 2 * self.n + 1
        self.steps = int(steps)
        self.dev = device
        self.groups = 1
        self.topology = topology
        self.mode = mode
        self.stress = bool(stress)
        self.archive_k = k_arch
        self.w = win * (1 + k_arch)

        g = torch.Generator(device=dev).manual_seed(int(seed))

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(shape, generator=g, device=dev, dtype=torch.float32)

        def zero(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=dev, dtype=torch.float32)

        self.dt = 2.5 + 5.5 * u(self.b)
        self.tau_flow = 6.0 + 10.0 * u(self.b, self.n)
        self.cap_hdr = 12.0 + 18.0 * u(self.b, 1)
        self.k_spd = 0.72 + 0.24 * u(self.b, self.n)
        self.k_rec = 0.24 + 0.10 * u(self.b, self.n)
        self.k_rec_gross = self.k_rec + (0.24 + 0.10 * u(self.b, self.n))
        self.k_trim = 0.42 + 0.16 * u(self.b, 1)
        self.eff_c1 = 0.30 + 0.20 * u(self.b, self.n)
        self.eff_c2 = 0.45 + 0.35 * u(self.b, self.n)
        self.surge_margin_nom = zero(self.b, self.n) + 0.80
        # Conserving manifold flow-equalization Laplacian (1^T L_pipe = 0).
        self.L_pipe = _build_laplacian(self.b, self.n, topology, u, 0.05, 0.08, dev)

        # Physical states: per-unit forward flow q_fwd (nom 1.0), header pressure P_hdr (nom 0.0),
        # and filtered net delivery Q_deliv (nom 0.0).
        self.q_fwd = zero(self.b, self.n) + 1.0
        self.p_hdr = zero(self.b, 1)
        self.q_deliv = zero(self.b, 1)
        self.m_surge = zero(self.b, self.n)

        self.q = zero(self.b, m)
        self.a = zero(self.b, m)
        self.mob = zero(self.b, m) + 1.0
        self.rate = ((0.018 + 0.016 * u(self.b, m)) * self.dt[:, None]).clamp(0.08, 0.34)
        self.can_read = (u(self.b, m) > 0.20).float()
        inner = (u(self.b, m) < 0.5).float() if mode == "mixed" else (zero(self.b, m) + float(mode == "inner"))
        self.response = 1.0 - inner * torch.exp(-self.dt[:, None] / (8.0 + 18.0 * u(self.b, m)))
        self.role = 1.0 - 0.5 * inner
        self.dead = torch.zeros(self.b, device=dev, dtype=torch.bool)

        # Unit health & stress outage mask (always leaves >= z - max(1, z//3) healthy units).
        self.unit_health = zero(self.b, self.n) + 1.0
        self.unit_health_target = zero(self.b, self.n) + 1.0
        out_count = max(1, self.n // 3)
        rank = u(self.b, self.n).argsort(dim=1)
        out_mask = rank < out_count
        self.outage_unit = out_mask.float()
        self.fault = zero(self.b, m)
        self.fault[:, : self.n] = self.outage_unit
        self.fault[:, self.n : 2 * self.n] = self.outage_unit

        self.demand_load = zero(self.b, 1)
        self.demand_base = 0.14 + 0.14 * u(self.b, 1)

        # Explicit visible electricity price per MV in spec[:, C:, 5].
        spd_price = 0.04 + 0.10 * u(self.b, self.n)
        rec_price = 0.02 + 0.04 * u(self.b, self.n)
        trim_price = zero(self.b, 1)
        self.price = torch.cat((spd_price, rec_price, trim_price), dim=1)

        self.target = zero(self.b, c)
        self.goal1 = torch.cat(
            (zero(self.b, self.n) + 0.05, (u(self.b, 2) - 0.5) * 0.52),
            dim=1,
        )
        self.goal2 = torch.cat(
            (zero(self.b, self.n) + 0.05, (u(self.b, 2) - 0.5) * 0.48),
            dim=1,
        )
        self.zmask = zero(self.b, c)
        self.zmask[:, : self.n] = 1.0
        self.weight = torch.cat((zero(self.b, self.n) + 0.45, zero(self.b, 2) + 1.15), dim=1)

        self.surge_lo = -0.68 if self.stress else -0.88
        self.hdr_lim = 1.45 if self.stress else 2.0
        cm = zero(self.b, c)
        mm = zero(self.b, m)
        cv_lo = torch.cat((zero(self.b, self.n) + self.surge_lo, zero(self.b, 2) - self.hdr_lim), dim=1)
        cv_hi = torch.cat((zero(self.b, self.n) + 2.0, zero(self.b, 2) + self.hdr_lim), dim=1)
        cv_tol = torch.cat((zero(self.b, self.n) + 0.30, zero(self.b, 2) + 0.15), dim=1)
        spec6 = torch.cat(
            (
                torch.stack((cv_lo, cv_hi, cv_tol, self.weight, self.zmask, cm), dim=-1),
                torch.stack((mm - 1.0, mm + 1.0, self.rate, mm + 0.022, mm, self.price), dim=-1),
            ),
            dim=1,
        )
        self.spec, self.strict_delivery_cv = _init_per_cv_work_order(
            cfg, spec6, self.b, c, m, self.n, self.n + 2, seed=int(seed), device=dev, work_order=work_order
        )

        # Disclosed directions:
        #   N_spd_j: +m_s_j, +P_hdr, +Q_deliv
        #   r_rec_j: +m_s_j, -P_hdr, -Q_deliv
        #   v_trim : -P_hdr, +Q_deliv
        sgn = zero(self.b, c, m)
        for j in range(self.n):
            sgn[:, j, j] = 1.0
            sgn[:, self.n, j] = 1.0
            sgn[:, self.n + 1, j] = 1.0
            sgn[:, j, self.n + j] = 1.0
            sgn[:, self.n, self.n + j] = -1.0
            sgn[:, self.n + 1, self.n + j] = -1.0
        sgn[:, self.n, 2 * self.n] = -1.0
        sgn[:, self.n + 1, 2 * self.n] = 1.0
        self.prior = _build_prior(sgn, prior, u)

        self.phys = zero(self.b, c)
        self.y = zero(self.b, c)
        self.snap = zero(self.b, c + m, F_REC)
        self.snap[:, :, 1] = 1.0
        self.snap[:, c:, 5] = self.can_read
        self.snap[:, c:, 7:9] = 1.0
        self.snap[:, c:, 9] = self.role
        self.noise = torch.randn(self.b, self.w + self.steps + 1, c, device=dev, generator=g) * 0.005

        self._sub_peak_viol = zero(self.b)
        self._sub_bad = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_max_viol = zero(self.b)
        self.last_any_viol = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_econ_cost = zero(self.b)

        def _pulse(on: bool) -> None:
            if on:
                self.demand_load = self.demand_base * 0.85
            else:
                self.demand_load = zero(self.b, 1)

        full_hist = _run_multi_segment_prehistory(
            self, win, k_arch, u, amp=0.30, apply_pulse=_pulse, flow_fn=self._flow, record_fn=self._record, dev=dev
        )

        self.time = 0
        self.target = self.goal1
        self.snap[:, :c, 3] = self.target
        full_hist[:, -1] = self.snap
        self.dead.zero_()
        self.archive, self.hist = _split_archive_and_hist(full_hist, win, k_arch)

    def _flow(self, f: torch.Tensor) -> None:
        n = self.n
        self.q = (self.q + self.rate * f * self.mob).clamp(-1.0, 1.0)
        self.a = self.a + self.response * (self.q - self.a)
        n_spd, r_rec, v_trim = self.a.split([n, n, 1], dim=-1)

        sub_dt = 0.25 * self.dt[:, None]
        peak_viol = torch.zeros(self.q_fwd.shape[0], device=self.q_fwd.device, dtype=torch.float32)
        any_bad = torch.zeros(self.q_fwd.shape[0], device=self.q_fwd.device, dtype=torch.bool)
        cv_lo = self.spec[:, : self.c, 0]
        cv_hi = self.spec[:, : self.c, 1]

        for _ in range(4):
            # Smooth physical compressor coast-down (fast) and restart ramp (slower than flow lag).
            tau_h = torch.where(
                self.unit_health_target < self.unit_health,
                0.45 * self.tau_flow,
                1.35 * self.tau_flow,
            )
            a_h = -torch.expm1(-sub_dt / tau_h.clamp_min(1e-3))
            self.unit_health = (self.unit_health + a_h * (self.unit_health_target - self.unit_health)).clamp(0.25, 1.0)

            # Target unit forward flow from pump/compressor curve (drops under outage).
            q_curve = (
                self.unit_health
                * (1.0 + self.k_spd * n_spd - self.k_rec * r_rec - 0.18 * self.p_hdr).clamp(0.10, 2.60)
            )
            inter_q = torch.bmm(self.L_pipe, self.q_fwd[:, :, None]).squeeze(-1)
            dq_fwd = (q_curve - self.q_fwd + inter_q) / self.tau_flow
            self.q_fwd = (self.q_fwd + sub_dt * dq_fwd).clamp(0.05, 2.80)

            # Shared discharge header mass balance: C_hdr dP/dt = mean(q_fwd) - Q_out.
            p_abs = (1.0 + 0.38 * self.p_hdr).clamp_min(0.10)
            q_out = (1.0 + self.k_trim * v_trim) * p_abs.sqrt() + self.demand_load
            q_in_avg = self.q_fwd.mean(dim=-1, keepdim=True)
            dp_hdr = (q_in_avg - q_out) / self.cap_hdr
            self.p_hdr = (self.p_hdr + sub_dt * dp_hdr).clamp(-3.0, 3.0)
            self.q_deliv = (1.85 * (q_out - 1.0)).clamp(-3.5, 3.5)

            # Total unit flow = forward + anti-surge recycle; opening recycle raises total unit flow
            # (strictly positive d(m_surge)/d(r_rec)) while reducing net forward delivery.
            q_rec = self.unit_health * (0.52 + self.k_rec_gross * r_rec).clamp_min(0.0)
            q_unit = self.q_fwd + q_rec
            q_surge = self.unit_health * (0.72 + 0.14 * self.p_hdr).clamp(0.20, 1.40)
            rel_margin = (q_unit - q_surge) / self.unit_health.clamp_min(0.25)
            self.m_surge = (1.25 * (rel_margin - self.surge_margin_nom)).clamp(-2.5, 2.5)

            p_sub = torch.cat((self.m_surge, self.p_hdr, self.q_deliv), dim=1)
            v_sub = torch.maximum((cv_lo - p_sub).relu(), (p_sub - cv_hi).relu()).max(dim=1).values
            peak_viol = torch.maximum(peak_viol, v_sub)
            # Surge trip applies to active healthy units; header/delivery limits always apply.
            healthy_surge_bad = ((self.m_surge < self.surge_lo) & (self.unit_health > 0.75)).any(1)
            b_sub = (
                healthy_surge_bad
                | (self.p_hdr.abs() > self.hdr_lim).any(1)
                | (self.q_deliv.abs() > self.hdr_lim).any(1)
            )
            any_bad = any_bad | b_sub

        self._sub_peak_viol = peak_viol
        self._sub_bad = any_bad

    def _record(self, req: torch.Tensor, t: int) -> None:
        self.phys = torch.cat((self.m_surge, self.p_hdr, self.q_deliv), dim=1)
        self.y = self.phys + self.noise[:, t]
        self.snap[:, : self.c, 0] = self.y
        self.snap[:, : self.c, 3] = self.target
        self.snap[:, self.c :, 0] = self.q
        self.snap[:, self.c :, 3] = req
        self.snap[:, self.c :, 4] = (self.q - self.a) * self.can_read
        self.snap[:, self.c :, 6] = (self.q.abs() > 0.999) * self.q.sign() * self.can_read
        self.snap[:, self.c :, 8] = self.mob

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one parallel-utility control tick in FP32 with zero CPU syncs."""
        act = action.to(dtype=torch.float32)
        prev_dead = self.dead
        active = (~prev_dead).float()
        req = act * active[:, None] * self.mob
        old = self.a
        q0 = self.q
        self._flow(req)

        phys_now = torch.cat((self.m_surge, self.p_hdr, self.q_deliv), dim=-1)
        e = phys_now - self.target
        tol = self.spec[:, : self.c, 2]
        off = (e.abs() - tol * self.zmask).relu()
        travel = (self.a - old).abs()
        move = (self.q - q0).abs()
        loss = (
            (self.weight * off.square()).mean(1)
            + _per_cv_strict_surcharge(e.abs(), self.spec[:, : self.c, 2], self.strict_delivery_cv)
            + 0.022 * (travel / self.rate).square().mean(1)
            + 0.018 * (move / self.rate).mean(1)
        )

        # Nonlinear quadratic power / efficiency cost driven by visible electricity prices.
        n = self.n
        n_spd, r_rec, v_trim = self.a.split([n, n, 1], dim=-1)
        spd_u = 0.5 * (n_spd + 1.0)
        rec_u = 0.5 * (r_rec + 1.0)
        unit_power = self.unit_health * (self.eff_c1 * spd_u + self.eff_c2 * spd_u.square())
        rec_waste = 0.65 * rec_u.square()
        econ_vec = torch.cat((unit_power, rec_waste, torch.zeros_like(v_trim)), dim=-1)
        self.last_econ_cost = (self.price * econ_vec).mean(dim=1) * active

        num_fail_now = (~torch.isfinite(loss)) | (~torch.isfinite(self.last_econ_cost))
        bad_proc = self._sub_bad
        bad = bad_proc | num_fail_now
        trip = (~prev_dead) & bad
        self.dead = prev_dead | bad
        self.last_max_viol = self._sub_peak_viol * active
        self.last_any_viol = ((self._sub_peak_viol > 0.0) | bad) & (~prev_dead)
        raw_op = torch.nan_to_num(loss * active + self.last_econ_cost, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        post_ev = 0.5 * trip.float() + 3.0 * self.dead.float()
        self.last_new_process_trip = ((~prev_dead) & bad_proc & (~num_fail_now)).float()
        self.last_new_numeric_fail = ((~prev_dead) & num_fail_now).float()
        self.last_new_auth_exit = torch.zeros_like(active)
        self.last_raw_op_cost = raw_op
        self.last_post_event_cost = post_ev
        cost = loss * active + self.last_econ_cost + post_ev

        self.time += 1
        if self.time == self.steps // 4:
            if self.stress:
                # Forced unit degradation/outage requiring immediate healthy-unit redistribution.
                self.unit_health_target = 1.0 - 0.62 * self.outage_unit
                self.mob = 1.0 - self.fault
                self.demand_load = self.demand_base * 1.10
            else:
                self.demand_load = self.demand_base * 0.90
        if self.time == self.steps // 2:
            self.target = self.goal2
        if self.time == (self.steps * 3) // 4:
            self.unit_health_target = torch.ones_like(self.unit_health_target)
            self.mob = torch.ones_like(self.mob)
            self.demand_load = torch.zeros_like(self.demand_load)

        self._record(req, self.w + self.time)
        _spec_ok = e.abs() <= self.spec[:, : self.c, 2]
        self.last_spec_in_band_frac = _spec_ok.float().mean(1) * active
        self.last_spec_all_in_band = _spec_ok.all(1).float() * active
        metrics = torch.stack(
            (
                off.mean(1) * active,
                travel.sum(1) * active,
                trip.float(),
                active,
                (e.abs() <= 0.15).float().mean(1) * active,
                move.sum(1) * active,
            ),
            dim=-1,
        )
        return cost, metrics


# ===========================================================================
# 5. QualityInventoryNet: Multi-stream blending + surge tanks + delayed lab
#    quality analyzer + grade changeover + economic margin (C=2z, M=2z+1)
# ===========================================================================
class QualityInventoryNet:
    """Multi-stream blending + surge-tank inventory + causal asynchronous lab analyzer.

    For `z >= 2` blending vessels:
      - `C = 2z`: `z` zone-controlled surge-tank levels `l_0..z-1` (`zmask=1`, fresh
        every tick, `age_s = 0`) + `z` tracked product qualities `x_q_0..z-1` (`zmask=0`,
        causal asynchronous analyzer updating every `3..8` ticks with `1..2` tick
        turnaround delay, exact `age_s > 0` in `snap[:, z:2z, 2]`, and stale hold).
      - `M = 2z + 1`: `z` base blend feed valves `u_feed_0..z-1` (shared header),
        `z` high-grade trim/additive valves `u_add_0..z-1`, and shared throughput
        header pressure setpoint `p_hdr`.
    """

    fork = _fork_env

    def __init__(
        self,
        cfg: Any,
        b: int,
        z: int,
        seed: int,
        device: Any,
        steps: int,
        topology: str = "line",
        mode: str = "mixed",
        prior: str = "full",
        stress: bool = False,
        archive_k: int | None = None,
        work_order: Any = "mixed",
    ) -> None:
        win, k_arch = _validate_net_args(
            "quality-inventory network", cfg, b, z, steps, topology, mode, prior, archive_k
        )
        dev = torch.device(device)
        self.b = int(b)
        self.n = int(z)
        self.c = c = 2 * self.n
        self.m = m = 2 * self.n + 1
        self.steps = int(steps)
        self.dev = device
        self.groups = 1
        self.topology = topology
        self.mode = mode
        self.stress = bool(stress)
        self.archive_k = k_arch
        self.w = win * (1 + k_arch)

        g = torch.Generator(device=dev).manual_seed(int(seed))

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(shape, generator=g, device=dev, dtype=torch.float32)

        def zero(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=dev, dtype=torch.float32)

        self.dt = 3.0 + 7.0 * u(self.b)
        self.area = 24.0 + 36.0 * u(self.b, self.n)
        self.tau_q = 34.0 + 36.0 * u(self.b, self.n)
        self.k_base = 0.48 + 0.24 * u(self.b, self.n)
        self.k_add = 0.78 + 0.28 * u(self.b, self.n)
        self.k_dil = 0.52 + 0.30 * u(self.b, self.n)

        self.L_h = _build_laplacian(self.b, self.n, topology, u, 0.05, 0.09, dev)
        self.L_q = _build_laplacian(self.b, self.n, topology, u, 0.04, 0.08, dev)

        self.h = zero(self.b, self.n) + 1.0
        self.x_q = zero(self.b, self.n)
        self.q = zero(self.b, m)
        self.a = zero(self.b, m)
        self.mob = zero(self.b, m) + 1.0
        self.rate = ((0.012 + 0.014 * u(self.b, m)) * self.dt[:, None]).clamp(0.06, 0.30)
        self.can_read = (u(self.b, m) > 0.20).float()
        inner = (u(self.b, m) < 0.5).float() if mode == "mixed" else (zero(self.b, m) + float(mode == "inner"))
        self.response = 1.0 - inner * torch.exp(-self.dt[:, None] / (10.0 + 24.0 * u(self.b, m)))
        self.role = 1.0 - 0.5 * inner
        self.dead = torch.zeros(self.b, device=dev, dtype=torch.bool)

        self.nominal = 1.06 + 0.16 * u(self.b, 1)
        self.avail = self.nominal.clone()
        self.limit = zero(self.b, 1) + 1.0
        self.fault = zero(self.b, m)
        raw_fault = u(self.b, self.n) < 0.28
        raw_fault = raw_fault & (~raw_fault.all(dim=1)[:, None])
        self.fault[:, : self.n] = raw_fault.float()
        self.demand_load = zero(self.b, self.n)
        self.demand_base = 0.06 + 0.07 * u(self.b, self.n)
        self.q_dist = zero(self.b, self.n)
        self.q_dist_base = 0.12 + 0.14 * u(self.b, self.n)

        # True causal asynchronous analyzer parameters (3..8 tick period, 1..2 tick lab lag).
        self.lab_period = (3 + (u(self.b, self.n) * 6.0).long()).clamp(3, 8)
        self.lab_phase = (u(self.b, self.n) * self.lab_period.float()).long()
        self.lab_lag = (1 + (u(self.b, self.n) * 2.0).long()).clamp(1, 2)
        # Independent pre-history equilibrium samples for t < 0 (matches PhysicalField, #800):
        #   - `lab_buf` slots 1, 2, 3 hold pre-history samples taken at t = -3, -2, -1
        #     (preserving any still-in-flight t = -1 sample when lab_lag == 2).
        #   - `_lab_init_y` holds the most recent pre-history assay already delivered on or
        #     before t = 0, sampled at `t_sample0 = -(lab_phase + lab_lag) < 0` with initial age
        #     `lab_phase + lab_lag` ticks (strictly matching `(t + lab_phase) % lab_period == 0`
        #     and strictly independent of `self.noise[:, 0]`).
        lab_pre_seed = (int(seed) * 2_654_435_761 + 0x2F6E2B1) & 0x7FFFFFFF
        g_lab = torch.Generator(device=dev).manual_seed(lab_pre_seed)
        pre_lab_noise = torch.randn(self.b, 5, self.n, device=dev, generator=g_lab, dtype=torch.float32) * 0.005
        self.lab_buf = self.x_q[:, None, :] + pre_lab_noise[:, :4, :]
        self._lab_init_y = torch.where(
            self.lab_phase == 0,
            self.lab_buf.gather(1, torch.remainder(-self.lab_lag, 4).unsqueeze(1)).squeeze(1),
            self.x_q + pre_lab_noise[:, 4, :],
        )
        self.lab_y = self._lab_init_y.clone()
        self.lab_age_ticks = (self.lab_lag + self.lab_phase).float()

        # Visible economic margin prices in spec[..., 5].
        feed_price = 0.015 + 0.025 * u(self.b, self.n)
        add_price = 0.045 + 0.085 * u(self.b, self.n)
        hdr_price = zero(self.b, 1)
        self.mv_price = torch.cat((feed_price, add_price, hdr_price), dim=1)
        self.cv_price = torch.cat((zero(self.b, self.n), 0.02 + 0.03 * u(self.b, self.n)), dim=1)

        # Grade targets: goal2 represents an explicit product grade changeover on quality CVs.
        self.target = zero(self.b, c)
        g1_lvl = (u(self.b, self.n) - 0.5) * 0.42
        g1_qual = (u(self.b, self.n) - 0.5) * 0.50
        grade_shift = torch.where(u(self.b, self.n) < 0.5, 1.0, -1.0) * (0.28 + 0.24 * u(self.b, self.n))
        g2_lvl = (u(self.b, self.n) - 0.5) * 0.40
        g2_qual = (g1_qual + grade_shift).clamp(-0.68, 0.68)
        self.goal1 = torch.cat((g1_lvl, g1_qual), dim=1)
        self.goal2 = torch.cat((g2_lvl, g2_qual), dim=1)

        self.zmask = zero(self.b, c)
        self.zmask[:, : self.n] = 1.0
        self.weight = torch.cat((zero(self.b, self.n) + 0.45, zero(self.b, self.n) + 1.10), dim=1)
        self.h_lo = 0.25 if self.stress else 0.15
        self.h_hi = 1.75 if self.stress else 1.85
        self.q_lim = 1.45 if self.stress else 2.0
        l_lo = (self.h_lo - 1.0) / 0.50
        l_hi = (self.h_hi - 1.0) / 0.50
        cm = zero(self.b, c)
        mm = zero(self.b, m)
        cv_lo = torch.cat((zero(self.b, self.n) + l_lo, zero(self.b, self.n) - self.q_lim), dim=1)
        cv_hi = torch.cat((zero(self.b, self.n) + l_hi, zero(self.b, self.n) + self.q_lim), dim=1)
        cv_tol = torch.cat((zero(self.b, self.n) + 0.20, zero(self.b, self.n) + 0.15), dim=1)
        spec6 = torch.cat(
            (
                torch.stack((cv_lo, cv_hi, cv_tol, self.weight, self.zmask, self.cv_price), dim=-1),
                torch.stack((mm - 1.0, mm + 1.0, self.rate, mm + 0.022, mm, self.mv_price), dim=-1),
            ),
            dim=1,
        )
        self.spec, self.strict_delivery_cv = _init_per_cv_work_order(
            cfg, spec6, self.b, c, m, self.n, 2 * self.n, seed=int(seed), device=dev, work_order=work_order
        )

        # Full-rank 2x2 local Jacobian: feed valve (+level, -quality); additive valve (-level, +quality).
        sgn = zero(self.b, c, m)
        for j in range(self.n):
            sgn[:, j, j] = 1.0
            sgn[:, self.n + j, j] = -1.0
            sgn[:, j, self.n + j] = -1.0
            sgn[:, self.n + j, self.n + j] = 1.0
        self.prior = _build_prior(sgn, prior, u)

        self.phys = zero(self.b, c)
        self.y = zero(self.b, c)
        self.snap = zero(self.b, c + m, F_REC)
        self.snap[:, :, 1] = 1.0
        self.snap[:, c:, 5] = self.can_read
        self.snap[:, c:, 7:9] = 1.0
        self.snap[:, c:, 9] = self.role
        self.noise = torch.randn(self.b, self.w + self.steps + 1, c, device=dev, generator=g) * 0.005

        self._sub_peak_viol = zero(self.b)
        self._sub_bad = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_max_viol = zero(self.b)
        self.last_any_viol = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_econ_cost = zero(self.b)

        def _pulse(on: bool) -> None:
            if on:
                self.avail = self.nominal * 0.84
                self.demand_load = self.demand_base * 0.85
                self.q_dist = self.q_dist_base * 0.85
            else:
                self.avail = self.nominal.clone()
                self.demand_load = zero(self.b, self.n)
                self.q_dist = zero(self.b, self.n)

        full_hist = _run_multi_segment_prehistory(
            self, win, k_arch, u, amp=0.28, apply_pulse=_pulse, flow_fn=self._flow, record_fn=self._record, dev=dev
        )

        self.time = 0
        self.target = self.goal1
        self.snap[:, :c, 3] = self.target
        full_hist[:, -1] = self.snap
        self.dead.zero_()
        self.archive, self.hist = _split_archive_and_hist(full_hist, win, k_arch)

    def _flow(self, f: torch.Tensor) -> None:
        n = self.n
        self.q = (self.q + self.rate * f * self.mob).clamp(-1.0, 1.0)
        self.a = self.a + self.response * (self.q - self.a)
        u_feed, u_add, p_hdr = self.a.split([n, n, 1], dim=-1)

        d_req = 1.0 + 0.65 * u_feed
        q_cap = self.avail * (1.0 + 0.35 * p_hdr) * n
        self.limit = torch.minimum(torch.ones_like(q_cap), q_cap / d_req.sum(dim=-1, keepdim=True).clamp_min(1e-4))
        f_in = d_req * self.limit
        c_out = 1.0 + 0.25 * u_add

        sub_dt = 0.25 * self.dt[:, None]
        peak_viol = torch.zeros(self.h.shape[0], device=self.h.device, dtype=torch.float32)
        any_bad = torch.zeros(self.h.shape[0], device=self.h.device, dtype=torch.bool)
        cv_lo = self.spec[:, : self.c, 0]
        cv_hi = self.spec[:, : self.c, 1]

        for _ in range(4):
            h_pos = self.h.clamp_min(0.05)
            root_h = h_pos.sqrt()
            f_out = c_out * root_h
            inter_h = torch.bmm(self.L_h, root_h[:, :, None]).squeeze(-1)
            inter_q = torch.bmm(self.L_q, self.x_q[:, :, None]).squeeze(-1)
            dh = (f_in - f_out + inter_h - self.demand_load) / self.area
            holdup_cap = self.tau_q * h_pos.clamp(0.4, 1.8)
            dx_q = (
                -self.k_base * (f_in - 1.0)
                + self.k_add * u_add
                - self.k_dil * f_out * self.x_q
                + inter_q
                + self.q_dist
            ) / holdup_cap
            self.h = (self.h + sub_dt * dh).clamp(0.05, 2.50)
            self.x_q = (self.x_q + sub_dt * dx_q).clamp(-4.0, 4.0)

            l_sub = (self.h - 1.0) / 0.50
            p_sub = torch.cat((l_sub, self.x_q), dim=1)
            v_sub = torch.maximum((cv_lo - p_sub).relu(), (p_sub - cv_hi).relu()).max(dim=1).values
            peak_viol = torch.maximum(peak_viol, v_sub)
            b_sub = (self.h < self.h_lo).any(1) | (self.h > self.h_hi).any(1) | (self.x_q.abs() > self.q_lim).any(1)
            any_bad = any_bad | b_sub

        self._sub_peak_viol = peak_viol
        self._sub_bad = any_bad

    def _record(self, req: torch.Tensor, t: int) -> None:
        n = self.n
        l_norm = (self.h - 1.0) / 0.50
        self.phys = torch.cat((l_norm, self.x_q), dim=1)
        raw = self.phys + self.noise[:, t]
        y_lvl = raw[:, :n]
        raw_q = raw[:, n:]

        # Strictly causal asynchronous analyzer with turnaround lag and stale hold.
        self.lab_buf[:, t % 4] = raw_q
        if t == 0:
            # `raw_q` (sampled at t=0) enters slot 0 for future arrival at t = lab_lag;
            # the assay already visible at t=0 comes from pre-history sample
            # `t_sample0 = -(lab_phase + lab_lag) < 0` (independent of `self.noise[:, 0]`),
            # while any in-flight t = -1 sample stays intact in `lab_buf[:, 3]` (#800).
            self.lab_y = self._lab_init_y.clone()
            self.lab_age_ticks = (self.lab_lag + self.lab_phase).float()
        else:
            arrived = torch.remainder(t + self.lab_phase, self.lab_period) == 0
            read_slot = torch.remainder(t - self.lab_lag, 4).unsqueeze(1)
            delayed_q = self.lab_buf.gather(1, read_slot).squeeze(1)
            self.lab_y = torch.where(arrived, delayed_q, self.lab_y)
            self.lab_age_ticks = torch.where(arrived, self.lab_lag.float(), self.lab_age_ticks + 1.0)

        self.y = torch.cat((y_lvl, self.lab_y), dim=1)
        self.snap[:, : self.c, 0] = self.y
        self.snap[:, :n, 2] = 0.0
        self.snap[:, n : self.c, 2] = self.lab_age_ticks * self.dt[:, None]
        self.snap[:, : self.c, 3] = self.target
        self.snap[:, self.c :, 0] = self.q
        self.snap[:, self.c :, 3] = req
        self.snap[:, self.c :, 4] = (self.q - self.a) * self.can_read
        self.snap[:, self.c :, 6] = (self.q.abs() > 0.999) * self.q.sign() * self.can_read
        self.snap[:, self.c :, 8] = self.mob

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one quality-inventory control tick in FP32 with zero CPU syncs."""
        act = action.to(dtype=torch.float32)
        prev_dead = self.dead
        active = (~prev_dead).float()
        req = act * active[:, None] * self.mob
        old = self.a
        q0 = self.q
        self._flow(req)

        n = self.n
        l_norm = (self.h - 1.0) / 0.50
        phys_now = torch.cat((l_norm, self.x_q), dim=-1)
        e = phys_now - self.target
        tol = self.spec[:, : self.c, 2]
        off = (e.abs() - tol * self.zmask).relu()
        travel = (self.a - old).abs()
        move = (self.q - q0).abs()
        loss = (
            (self.weight * off.square()).mean(1)
            + _per_cv_strict_surcharge(e.abs(), self.spec[:, : self.c, 2], self.strict_delivery_cv)
            + 0.022 * (travel / self.rate).square().mean(1)
            + 0.018 * (move / self.rate).mean(1)
        )

        # Economic margin cost: additive usage + feed utility + quality giveaway above spec.
        mv_econ = (self.mv_price * (0.5 * (self.a + 1.0))).mean(dim=1)
        giveaway = (self.x_q - self.target[:, n:]).relu()
        cv_econ = (self.cv_price[:, n:] * giveaway).mean(dim=1)
        self.last_econ_cost = (mv_econ + cv_econ) * active

        num_fail_now = (~torch.isfinite(loss)) | (~torch.isfinite(self.last_econ_cost))
        bad_proc = self._sub_bad
        bad = bad_proc | num_fail_now
        trip = (~prev_dead) & bad
        self.dead = prev_dead | bad
        self.last_max_viol = self._sub_peak_viol * active
        self.last_any_viol = ((self._sub_peak_viol > 0.0) | bad) & (~prev_dead)
        raw_op = torch.nan_to_num(loss * active + self.last_econ_cost, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        post_ev = 0.5 * trip.float() + 3.0 * self.dead.float()
        self.last_new_process_trip = ((~prev_dead) & bad_proc & (~num_fail_now)).float()
        self.last_new_numeric_fail = ((~prev_dead) & num_fail_now).float()
        self.last_new_auth_exit = torch.zeros_like(active)
        self.last_raw_op_cost = raw_op
        self.last_post_event_cost = post_ev
        cost = loss * active + self.last_econ_cost + post_ev

        self.time += 1
        if self.time == self.steps // 4:
            self.avail = self.nominal * (0.72 if self.stress else 0.85)
            self.demand_load = self.demand_base * (1.35 if self.stress else 1.0)
            self.q_dist = self.q_dist_base * (1.50 if self.stress else 1.0)
            self.mob = 1.0 - self.fault
        if self.time == self.steps // 2:
            self.target = self.goal2
        if self.time == (self.steps * 3) // 4:
            self.avail = self.nominal.clone()
            self.mob = torch.ones_like(self.mob)
            self.demand_load = torch.zeros_like(self.demand_load)
            self.q_dist = torch.zeros_like(self.q_dist)

        self._record(req, self.w + self.time)
        _spec_ok = e.abs() <= self.spec[:, : self.c, 2]
        self.last_spec_in_band_frac = _spec_ok.float().mean(1) * active
        self.last_spec_all_in_band = _spec_ok.all(1).float() * active
        metrics = torch.stack(
            (
                off.mean(1) * active,
                travel.sum(1) * active,
                trip.float(),
                active,
                (e.abs() <= 0.15).float().mean(1) * active,
                move.sum(1) * active,
            ),
            dim=-1,
        )
        return cost, metrics


COMPOSITIONAL_CLASSES: dict[str, type] = {
    "thermal": ThermalNetwork,
    "header": HeaderBufferNetwork,
    "hx_recycle": HeatExchangerRecycleNet,
    "parallel_utility": ParallelUtilityNetwork,
    "quality_inv": QualityInventoryNet,
}

__all__ = [
    "F_REC",
    "F_SPEC",
    "F_PRIOR",
    "COMPOSITIONAL_FAMILIES",
    "TRAIN_NET_Z",
    "TRAIN_NET_TOPOLOGIES",
    "OOD_NET_TOPOLOGIES",
    "ALL_NET_TOPOLOGIES",
    "NET_MODES",
    "PRIORS",
    "ThermalNetwork",
    "HeaderBufferNetwork",
    "HeatExchangerRecycleNet",
    "ParallelUtilityNetwork",
    "QualityInventoryNet",
    "COMPOSITIONAL_CLASSES",
    "PRIORITY_CONFLICT_STRATA",
    "analyze_thermal_tick0_conflicts",
    "compute_thermal_continuous_outer_bound",
    "analyze_thermal_sustained_conflicts",
]
