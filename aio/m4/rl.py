"""Pure on-policy Leave-One-Out (RLOO) policy gradient engine for AIO M.4.

No critic, no action labels, no teacher, no return model, and no PPO epochs.
Supports:
  - Standard chunked replay (`update`) and single-VJP shared-archive replay (`shared_update`)
    with exact mathematical gradient equivalence.
  - Shared-archive rollout encoding (encodes archive once per base plant B instead of B*G
    when `history == "truth"` and `groups > 1`).
  - Optional coherent multi-tick exploration (`noise_hold >= 1`) implementing an exact
    block-held stochastic policy (single Gaussian draw at each block start `t0 = k * H`,
    held across `t0 .. min(t0 + H, T) - 1`, scored strictly at block starts so the policy
    gradient is unbiased for arbitrary per-tick Jacobians, delayed effects, authority
    changes, and early termination).
"""
from __future__ import annotations

from contextlib import nullcontext
import math
from typing import Any, Callable, Optional, Union

import torch

from aio.m4.core import archive_ages_at_tick, decode, fast_inputs

__all__ = [
    "OBJECTIVE_MODES",
    "DEFAULT_FAMILY_RISK_BUDGETS",
    "ReplayDivergenceError",
    "clopper_pearson_upper",
    "resolve_family_risk_budget",
    "check_family_risk_budgets",
    "amp_mode",
    "amp_telemetry",
    "materialize",
    "roll",
    "objective_episode_costs",
    "advantages",
    "segment",
    "update",
    "shared_update",
    "offline_layer_replay_audit",
    "digest",
    "digest_spec_delivery",
    "summarize_handover",
    "summarize_spec_delivery",
    "summarize_fork_events",
]


class ReplayDivergenceError(RuntimeError):
    """Raised when rollout/replay divergence exceeds threshold before any weight update (#441)."""

    def __init__(
        self,
        message: str,
        report: dict[str, Any],
        mu_replay: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__(message)
        self.report = report
        self.mu_replay = None if mu_replay is None else mu_replay.detach().cpu()


def _build_replay_divergence_report(
    ep: dict[str, Any],
    mu_replay: torch.Tensor,
    *,
    amp_on: bool,
    micro: int,
    thresh: float,
    err_all: float,
    err_auth: float,
    path_name: str,
) -> dict[str, Any]:
    """Build exact argmax forensic metadata for a rollout/replay divergence abort (#441)."""
    mu_roll = ep["mu"].detach().float().cpu()
    mu_rep = mu_replay.detach().float().cpu()
    ok = ep["ok"].detach().float().cpu()
    scores = ep["scores"].detach().float().cpu()
    hold = int(ep.get("noise_hold", 1))
    g = max(1, int(ep.get("groups", 1)))
    ng, t_len, m_dim = mu_roll.shape
    c_dim = int(ep["prior"].shape[1])

    diff = (mu_rep - mu_roll).abs()
    if hold > 1:
        t_mask = ((torch.arange(t_len) % hold) == 0)[None, :, None]
        diff = torch.where(t_mask, diff, torch.zeros_like(diff))
    diff_san = torch.where(torch.isfinite(diff), diff, torch.full_like(diff, float("inf")))

    def _loc(arr: torch.Tensor) -> dict[str, Any]:
        flat = int(arr.argmax().item())
        tr = flat // (t_len * m_dim)
        rem = flat % (t_len * m_dim)
        tk = rem // m_dim
        mv = rem % m_dim
        return dict(
            traj=int(tr),
            plant=int(tr // g),
            fork=int(tr % g),
            tick=int(tk),
            mv=int(mv),
            mu_roll=float(mu_roll[tr, tk, mv].item()),
            mu_replay=float(mu_rep[tr, tk, mv].item()),
            abs_diff=float(diff[tr, tk, mv].item()),
            is_dead_at_tick=bool(scores[tr, tk, 4].item() <= 0.5),
            has_authority=bool(ok[tr, tk, mv].item() > 0.5),
        )

    auth_mask = ok > 0.5
    diff_auth = torch.where(auth_mask, diff_san, torch.zeros_like(diff_san))
    tape = ep["tape"].detach().float().cpu()
    spec = ep["spec"].detach().float().cpu()
    return dict(
        path=path_name,
        chunk_layout="segment_major",
        chunk_size=min(int(ng), max(1, int(micro))),
        amp_on=bool(amp_on),
        micro=int(micro),
        thresh=float(thresh),
        noise_hold=hold,
        groups=g,
        shape=dict(B=int(ng // g), G=g, T=int(t_len), C=c_dim, M=int(m_dim)),
        max_err_all=float(err_all),
        max_err_authorized_live=float(err_auth),
        non_finite_roll_count=int((~torch.isfinite(mu_roll)).sum().item()),
        non_finite_replay_count=int((~torch.isfinite(mu_rep)).sum().item()),
        argmax_all=_loc(diff_san),
        argmax_authorized_live=_loc(diff_auth) if bool(auth_mask.any()) else None,
        tape_max_abs=float(tape.abs().max().item()) if tape.numel() else 0.0,
        spec_max_abs=float(spec.abs().max().item()) if spec.numel() else 0.0,
    )

OBJECTIVE_MODES: tuple[str, ...] = ("scalar", "constrained", "bounded_lex")

# Pre-specified per-family unplanned event-rate risk budgets (#437):
# candidates exceeding any family budget fail qualification regardless of scalar J.
DEFAULT_FAMILY_RISK_BUDGETS: dict[str, float] = {
    "single_loop": 0.01,
    "mimo": 0.02,
    "direct_sp_anomaly": 0.02,
    "calm_confound": 0.02,
    "econ_quality": 0.02,
    "compositional": 0.05,
    "hflash_mech": 0.05,
    "hflash_linear": 0.05,
    "handover_audit": 0.05,
    "default": 0.05,
}


def resolve_family_risk_budget(
    family: str,
    override: Optional[float] = None,
    budgets: Optional[dict[str, float]] = None,
) -> float:
    """Resolve the pre-specified unplanned-event risk budget for a process family."""
    if override is not None:
        val = float(override)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(f"risk budget override must be in [0, 1], got {override!r}")
        return val
    table = DEFAULT_FAMILY_RISK_BUDGETS if budgets is None else budgets
    if family in table:
        return float(table[family])
    return float(table.get("default", DEFAULT_FAMILY_RISK_BUDGETS["default"]))


def clopper_pearson_upper(k: int, n: int, conf: float = 0.95) -> Optional[float]:
    """Exact one-sided Clopper-Pearson upper confidence bound for k events in n trials (#439)."""
    n_i = int(n)
    k_i = int(k)
    if n_i <= 0:
        return None
    if k_i <= 0:
        return float(1.0 - (1.0 - float(conf)) ** (1.0 / float(n_i)))
    if k_i >= n_i:
        return 1.0
    try:
        from scipy.stats import beta as _sp_beta

        return float(_sp_beta.ppf(float(conf), k_i + 1, n_i - k_i))
    except Exception:
        # Exact binomial CDF bisection fallback: solve P(Bin(n, p) <= k) = 1 - conf.
        alpha = 1.0 - float(conf)
        lo, hi = float(k_i) / float(n_i), 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            log_p = math.log(max(mid, 1e-300))
            log_q = math.log(max(1.0 - mid, 1e-300))
            cdf = 0.0
            for j in range(k_i + 1):
                lc = math.lgamma(n_i + 1) - math.lgamma(j + 1) - math.lgamma(n_i - j + 1)
                cdf += math.exp(lc + j * log_p + (n_i - j) * log_q)
            if cdf > alpha:
                lo = mid
            else:
                hi = mid
        return float(hi)


def check_family_risk_budgets(
    family_stats: dict[str, dict[str, Any]],
    budgets: Optional[dict[str, float]] = None,
    override: Optional[float] = None,
) -> dict[str, Any]:
    """Check started-live unplanned event rates per process family against risk budgets (#437/#439).

    Strictly enforces:
      - Non-finite metrics or rate > budget => `FAIL` (`passed=False`).
      - Zero valid started-live samples (`n_started_live <= 0`) => `MISSING` (`passed=False`),
        never silently treated as passing evidence.
      - Reports exact integer counts (`n_started_live`, `n_events`, `events_process_trip`,
        `events_numeric_fail`), micro-pooled `unplanned_event_rate`, optional `macro_mean_rate`,
        and exact one-sided 95% Clopper-Pearson upper bound (`ci95_upper_bound`) separately so
        finite-sample uncertainty is never conflated with the observed sample rate.
    """
    rows: dict[str, dict[str, Any]] = {}
    failed: list[str] = []
    missing: list[str] = []
    for fam, st in sorted(family_stats.items()):
        n_live = int(round(float(st.get("n_started_live", 0))))
        n_pt = int(round(float(st.get("events_process_trip", 0))))
        n_nf = int(round(float(st.get("events_numeric_fail", 0))))
        n_ev = n_pt + n_nf
        all_finite = bool(st.get("all_finite", True))
        budget = resolve_family_risk_budget(fam, override=override, budgets=budgets)
        raw_rate = st.get("unplanned_event_rate_started_live")
        if raw_rate is not None:
            rate = float(raw_rate)
        elif n_live > 0:
            rate = float(n_ev) / float(n_live)
        else:
            rate = float("nan")

        case_rates = st.get("case_rates")
        macro_rate: Optional[float] = None
        if isinstance(case_rates, (list, tuple)) and len(case_rates) > 0:
            if all(math.isfinite(float(x)) for x in case_rates):
                macro_rate = float(sum(float(x) for x in case_rates) / len(case_rates))
            else:
                all_finite = False

        if (not all_finite) or (n_live > 0 and not math.isfinite(rate)) or (raw_rate is not None and not math.isfinite(rate)):
            status = "FAIL"
            failed.append(fam)
        elif n_live <= 0:
            status = "MISSING"
            missing.append(fam)
        elif rate > budget + 1e-12:
            status = "FAIL"
            failed.append(fam)
        else:
            status = "PASS"

        ci95_up = clopper_pearson_upper(n_ev, n_live, 0.95) if n_live > 0 else None
        rows[fam] = dict(
            n_started_live=n_live,
            n_events=n_ev,
            events_process_trip=n_pt,
            events_numeric_fail=n_nf,
            unplanned_event_rate=round(rate, 6) if math.isfinite(rate) else None,
            macro_mean_rate=round(macro_rate, 6) if macro_rate is not None else None,
            ci95_upper_bound=round(ci95_up, 6) if ci95_up is not None else None,
            risk_budget=round(budget, 6),
            all_finite=bool(all_finite),
            status=status,
            passed=(status == "PASS"),
        )
    return dict(
        passed=(len(failed) == 0 and len(missing) == 0 and len(rows) > 0),
        failed_families=failed,
        missing_families=missing,
        families=rows,
    )


def _device_type(device: Any) -> str:
    if isinstance(device, torch.device):
        return device.type
    if isinstance(device, str):
        return device.split(":", 1)[0]
    raise TypeError(
        f"Expected device_type to be str or torch.device, got {type(device).__name__}: {device!r}"
    )


def amp_mode(on: bool, device_type: Any = "cuda"):
    """Return a CUDA BF16 autocast context when `on` and on CUDA, else `nullcontext()`.

    Strictly validates argument types so swapped `(device, amp)` calls or shadowed floats
    fail immediately rather than silently disabling autocast (#476, #481).
    """
    if not isinstance(on, bool):
        raise TypeError(
            f"amp_mode(on, device_type): 'on' must be bool, got {type(on).__name__}: {on!r}"
        )
    dt_str = _device_type(device_type)
    if on and dt_str == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def amp_telemetry(requested_amp: bool, device: Any) -> dict[str, Any]:
    """Report requested vs actually active mixed precision for audit transparency (#476, #481)."""
    req = bool(requested_amp)
    dt_str = _device_type(device)
    active = bool(req and dt_str == "cuda")
    return dict(
        requested_amp=req,
        device_type=dt_str,
        active_autocast=active,
        active_dtype="bfloat16" if active else "float32",
    )


def materialize(env: Any, steps: int) -> torch.Tensor:
    """Pre-allocate the causal episode tape `(ng, W + 1 + steps, N, F_REC)` from `env.hist`."""
    h = env.hist
    x = h.new_empty(h.shape[0], h.shape[1] + int(steps), *h.shape[2:])
    x[:, : h.shape[1]] = h
    return x


def _context_chunked(
    net: Any,
    h: torch.Tensor,
    dt: torch.Tensor,
    prior: torch.Tensor,
    old: Optional[torch.Tensor],
    chunk: Optional[int],
    archive_age_s: Optional[torch.Tensor] = None,
    *,
    validate_archive_meta: bool = True,
) -> tuple[torch.Tensor, ...]:
    """Compute `net.context` using exact `chunk` batch slicing so rollout matches replay (#441)."""
    ng = int(h.shape[0])
    if chunk is None or int(chunk) >= ng:
        return net.context(
            h,
            dt,
            prior,
            old,
            archive_age_s=archive_age_s,
            validate_archive_meta=validate_archive_meta,
        )
    c_sz = max(1, int(chunk))
    parts = [
        net.context(
            h[s0 : s0 + c_sz],
            dt[s0 : s0 + c_sz],
            prior[s0 : s0 + c_sz],
            None if old is None else old[s0 : s0 + c_sz],
            archive_age_s=None if archive_age_s is None else archive_age_s[s0 : s0 + c_sz],
            validate_archive_meta=validate_archive_meta,
        )
        for s0 in range(0, ng, c_sz)
    ]
    return tuple(torch.cat([p[k] for p in parts], dim=0) for k in range(len(parts[0])))


@torch.no_grad()
def roll(
    net: Any,
    env: Any,
    steps: int,
    groups: int,
    seed: int,
    sigma: float,
    amp: bool = False,
    baseline: Optional[Callable[[Any, int], torch.Tensor]] = None,
    history: str = "truth",
    noise_hold: int = 1,
    ctx_chunk: Optional[int] = None,
) -> dict[str, Any]:
    """Collect on-policy trajectories with strictly causal observations and shared exogenous forks.

    `history` substitutions (`"empty"`, `"swap"`) are strictly for evaluation ablations and retain
    the exact current measurement and fast suffix.
    """
    if history not in ("truth", "empty", "swap"):
        raise ValueError(f"Unsupported history mode: {history!r}")
    hold = int(noise_hold)
    if hold < 1:
        raise ValueError(f"noise_hold must be >= 1, got {noise_hold!r}")
    t = int(steps)
    g = int(groups)
    if t < 1 or g < 1:
        raise ValueError(f"steps and groups must be >= 1, got steps={steps}, groups={groups}")

    # Capture handover-eligible mask & optional locked work-order sampling state strictly BEFORE fork (#424, #558).
    started_live_base = (~env.dead).clone()
    n_base = int(started_live_base.shape[0])
    lock_sampling = bool(getattr(env, "lock_per_unit_sampling", False))
    base_action_seeds = getattr(env, "unit_action_seeds", None)
    base_task_weights = getattr(env, "unit_task_weights", None)
    work_order_id = getattr(env, "work_order_id", None)
    env.fork(g)
    cfg = net.cfg
    w = cfg.window
    c, m = env.c, env.m
    record = materialize(env, t)
    ng = record.shape[0]
    dev = record.device
    started_live = started_live_base.to(device=dev, dtype=torch.bool).repeat_interleave(g)
    sigma_f = float(sigma)

    if lock_sampling and isinstance(base_action_seeds, torch.Tensor) and int(base_action_seeds.numel()) >= 1:
        # Pure vectorized stateless SplitMix64 noise keyed by `(base_unit_seed, fork_idx, tick)` (#558):
        # zero loops, zero `.item()`, strictly invariant to batch size, unit order, and split-bucketing.
        from hflash.core.rng import _mix as _hf_mix, _s64 as _hf_s64, randn_stateless as _hf_randn_stateless

        b_seeds = base_action_seeds.to(device=dev, dtype=torch.int64).reshape(-1)
        if int(b_seeds.numel()) == n_base:
            u_seeds_ng = b_seeds.repeat_interleave(g)
        elif int(b_seeds.numel()) == ng:
            u_seeds_ng = b_seeds
        else:
            raise ValueError(f"unit_action_seeds has {int(b_seeds.numel())} entries, expected {n_base} or {ng}")
        fork_idx = torch.arange(g, device=dev, dtype=torch.int64).repeat(n_base)
        traj_seed = _hf_mix(u_seeds_ng + _hf_mix(fork_idx + _hf_s64(0x517CC1B727220A95)))
        roll_salt = _hf_s64(int(seed) ^ 0xA10558E2E)
        if hold == 1:
            noise = _hf_randn_stateless(traj_seed, 0, (ng, t, m), device=dev, dtype=record.dtype, salt=roll_salt)
            noise_mask = torch.ones(ng, t, dtype=torch.bool, device=dev)
        else:
            n_blocks = (t + hold - 1) // hold
            block_noise = _hf_randn_stateless(
                traj_seed, 0, (ng, n_blocks, m), device=dev, dtype=record.dtype, salt=roll_salt
            )
            noise = block_noise.repeat_interleave(hold, dim=1)[:, :t].contiguous()
            noise_mask = torch.zeros(ng, t, dtype=torch.bool, device=dev)
            noise_mask[:, ::hold] = True
    else:
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        if hold == 1:
            noise = torch.randn(ng, t, m, device=dev, generator=gen)
            noise_mask = torch.ones(ng, t, dtype=torch.bool, device=dev)
        else:
            n_blocks = (t + hold - 1) // hold
            block_noise = torch.randn(ng, n_blocks, m, device=dev, generator=gen)
            noise = block_noise.repeat_interleave(hold, dim=1)[:, :t].contiguous()
            noise_mask = torch.zeros(ng, t, dtype=torch.bool, device=dev)
            noise_mask[:, ::hold] = True

    unit_task_weights_ng: Optional[torch.Tensor] = None
    if isinstance(base_task_weights, torch.Tensor) and int(base_task_weights.numel()) >= 1:
        tw_t = base_task_weights.to(device=dev, dtype=record.dtype).reshape(-1)
        if int(tw_t.numel()) == n_base:
            unit_task_weights_ng = tw_t.repeat_interleave(g)
        elif int(tw_t.numel()) == ng:
            unit_task_weights_ng = tw_t
        else:
            raise ValueError(f"unit_task_weights has {int(tw_t.numel())} entries, expected {n_base} or {ng}")

    actions = torch.empty_like(noise)
    valid = torch.empty_like(noise)
    mu0 = torch.empty_like(noise)
    scores = record.new_empty(ng, t, 7)
    extra = torch.zeros(ng, t, 3, device=dev, dtype=torch.float32)
    # Explicit per-tick event taxonomy (#437): [process_trip, numeric_fail, auth_safe_exit]
    events = torch.zeros(ng, t, 3, device=dev, dtype=torch.float32)
    # Uncompressed cost decomposition (#437): [raw_operating_cost, post_event_cost]
    cost_parts = torch.zeros(ng, t, 2, device=dev, dtype=torch.float32)
    # Public per-channel spec-tolerance delivery (#448): [spec_in_band_frac, spec_all_in_band]
    spec_band = torch.zeros(ng, t, 2, device=dev, dtype=torch.float32)
    dyn_spec = bool(getattr(env, "dynamic_spec", False))
    spec_tape: Optional[torch.Tensor] = (
        env.spec.new_empty(ng, t, c + m, env.spec.shape[-1]) if dyn_spec else None
    )

    archive = getattr(env, "archive", None)
    if history == "empty" or baseline is not None:
        archive = None
    if history == "swap" and archive is not None:
        archive = archive.roll(1, 0)

    elapsed_offset = int(getattr(env, "archive_elapsed_steps", 0))
    base_age_raw = getattr(env, "archive_base_age_s", None)
    base_age_s: Optional[torch.Tensor] = None
    if base_age_raw is not None:
        base_age_s = torch.as_tensor(base_age_raw, device=dev, dtype=torch.float64)
        if base_age_s.ndim == 1:
            base_age_s = base_age_s[None].expand(ng, -1).contiguous()
        elif base_age_s.shape[0] * g == ng:
            base_age_s = base_age_s.repeat_interleave(g, dim=0)

    has_archive = archive is not None and not (archive.ndim == 5 and archive.shape[1] == 0)
    if has_archive and cfg.archive_order != "none":
        # Validate dt / base_age_s finiteness once before rollout so per-refresh `context()`
        # calls skip redundant GPU->CPU host syncs (`validate_archive_meta=False`).
        dt_ok = torch.isfinite(env.dt).all()
        if base_age_s is not None:
            dt_ok = dt_ok & torch.isfinite(base_age_s).all()
        if not bool(dt_ok.item()):
            raise ValueError("env.dt and archive_base_age_s must be finite")

    if not has_archive:
        old = None
    elif history == "truth" and g > 1:
        # Shared-archive rollout optimization: encode once per base plant B, then broadcast across G forks.
        with amp_mode(on=bool(amp), device_type=dev):
            old_base = net.archive_edges(archive[::g], env.dt[::g], env.prior[::g])
        old = None if old_base is None else old_base.repeat_interleave(g, dim=0)
    else:
        with amp_mode(on=bool(amp), device_type=dev):
            old = net.archive_edges(archive, env.dt, env.prior)

    ctx = None
    mu = torch.zeros((ng, m), device=dev, dtype=record.dtype)
    a = torch.zeros((ng, m), device=dev, dtype=record.dtype)
    for tick in range(t):
        if spec_tape is not None:
            spec_tape[:, tick] = env.spec
        avail = env.mob * (~env.dead)[:, None]
        valid[:, tick] = avail
        if baseline is not None:
            mu = baseline(env, tick)
            a = mu
        else:
            with amp_mode(on=bool(amp), device_type=dev):
                if tick % cfg.refresh == 0:
                    seg_end = min(tick + cfg.refresh, t)
                    if hold == 1 or ((tick + hold - 1) // hold) * hold < seg_end:
                        h = record[:, tick : tick + w + 1]
                        if history != "truth":
                            j = w - cfg.fast
                            h = h.clone()
                            h[:, :j] = h[:, j : j + 1].clone() if history == "empty" else h[:, :j].roll(1, 0)
                        age_s = (
                            archive_ages_at_tick(
                                old.shape[1],
                                w,
                                env.dt,
                                elapsed_steps=elapsed_offset + tick,
                                base_age_s=base_age_s,
                            )
                            if old is not None
                            else None
                        )
                        ctx = _context_chunked(
                            net,
                            h,
                            env.dt,
                            env.prior,
                            old,
                            ctx_chunk,
                            archive_age_s=age_s,
                            validate_archive_meta=False,
                        )
                if hold == 1 or (tick % hold == 0):
                    fast = fast_inputs(record[:, tick + w - cfg.fast : tick + w + 1], env.spec, c, spec_dim=cfg.spec_dim)
                    mu = net.act(ctx, fast[:, None])[:, 0]
                    latent = mu if sigma_f == 0.0 else mu + sigma_f * noise[:, tick]
                    a = decode(latent, cfg.deadband)
        mu0[:, tick] = mu
        actions[:, tick] = a * avail
        cost, metrics = env.step(a)
        scores[:, tick, 0] = cost
        scores[:, tick, 1:] = metrics
        mv = getattr(env, "last_max_viol", None)
        if mv is not None:
            extra[:, tick, 0] = mv
        av = getattr(env, "last_any_viol", None)
        if av is not None:
            extra[:, tick, 1] = av
        ec = getattr(env, "last_econ_cost", None)
        if ec is not None:
            extra[:, tick, 2] = ec
        ev_pt = getattr(env, "last_new_process_trip", None)
        ev_nf = getattr(env, "last_new_numeric_fail", None)
        ev_ae = getattr(env, "last_new_auth_exit", None)
        if ev_pt is not None and ev_nf is not None:
            events[:, tick, 0] = ev_pt.to(device=dev, dtype=torch.float32)
            events[:, tick, 1] = ev_nf.to(device=dev, dtype=torch.float32)
            if ev_ae is not None:
                events[:, tick, 2] = ev_ae.to(device=dev, dtype=torch.float32)
        else:
            active_f = metrics[:, 3]
            num_f = (~torch.isfinite(cost)) & (active_f > 0.5)
            proc_t = (metrics[:, 2] > 0.5) & (~num_f)
            events[:, tick, 0] = proc_t.to(device=dev, dtype=torch.float32)
            events[:, tick, 1] = num_f.to(device=dev, dtype=torch.float32)
        raw_op = getattr(env, "last_raw_op_cost", None)
        post_ev = getattr(env, "last_post_event_cost", None)
        if raw_op is not None and post_ev is not None:
            cost_parts[:, tick, 0] = raw_op.to(device=dev, dtype=torch.float32)
            cost_parts[:, tick, 1] = post_ev.to(device=dev, dtype=torch.float32)
        else:
            active_f = metrics[:, 3]
            newtrip_f = metrics[:, 2]
            dead_after = (active_f <= 0.5) | (newtrip_f > 0.5)
            post_fallback = 0.5 * newtrip_f + 3.0 * dead_after.to(dtype=cost.dtype)
            raw_fallback = torch.nan_to_num(cost - post_fallback, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0) * active_f
            cost_parts[:, tick, 0] = raw_fallback.to(device=dev, dtype=torch.float32)
            cost_parts[:, tick, 1] = post_fallback.to(device=dev, dtype=torch.float32)
        sb_frac = getattr(env, "last_spec_in_band_frac", None)
        sb_all = getattr(env, "last_spec_all_in_band", None)
        if sb_frac is not None and sb_all is not None:
            spec_band[:, tick, 0] = sb_frac.to(device=dev, dtype=torch.float32)
            spec_band[:, tick, 1] = sb_all.to(device=dev, dtype=torch.float32)
        else:
            spec_band[:, tick, 0] = metrics[:, 4].to(device=dev, dtype=torch.float32)
            spec_band[:, tick, 1] = (metrics[:, 4] >= 0.999).to(device=dev, dtype=torch.float32)
        record[:, w + tick + 1] = env.snap

    effective_control_steps = ((valid > 0.5).any(dim=-1) & (scores[:, :, 4] > 0.5)).to(dtype=torch.int64).sum()
    return dict(
        tape=record,
        noise=noise,
        noise_mask=noise_mask,
        noise_hold=hold,
        ok=valid,
        mu=mu0,
        scores=scores,
        extra=extra,
        events=events,
        cost_parts=cost_parts,
        spec_band=spec_band,
        cmd=actions,
        archive=archive,
        archive_elapsed_offset=elapsed_offset,
        archive_base_age_s=base_age_s,
        dt=env.dt,
        dt_nom=getattr(env, "dt_nom", None),
        episode_phys_s=getattr(env, "episode_phys_s", None),
        prior=env.prior,
        spec=spec_tape if spec_tape is not None else env.spec,
        groups=g,
        sigma=sigma_f,
        ctx_chunk=None if ctx_chunk is None else int(ctx_chunk),
        started_live=started_live,
        unit_task_weights=unit_task_weights_ng,
        work_order_id=work_order_id,
        effective_control_steps=effective_control_steps,
    )


def _unplanned_event_tensor(ep: dict[str, Any]) -> torch.Tensor:
    """Return `(ng, T)` binary indicator on exact first unplanned failure tick (started-live only).

    Strictly separates unplanned failures (`process_trip | numeric_fail`) from pre-handover dead
    orders (`~started_live`) and explicit authorized safe exits (`events[:, :, 2]`).
    """
    scores = ep["scores"]
    ng, t = scores.shape[:2]
    dev, dtype = scores.device, scores.dtype
    sl = ep.get("started_live")
    if sl is not None:
        sl_f = sl.to(device=dev, dtype=dtype).reshape(ng, 1)
    else:
        sl_f = torch.ones((ng, 1), device=dev, dtype=dtype)
    ev_arr = ep.get("events")
    if ev_arr is not None:
        ev = (ev_arr[:, :, 0] + ev_arr[:, :, 1]).to(device=dev, dtype=dtype).clamp(0.0, 1.0)
    else:
        ev = scores[:, :, 3].to(device=dev, dtype=dtype).clamp(0.0, 1.0)
    return ev * sl_f


def _dt_scale_col(ep: dict[str, Any], ng: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    dt_v = ep.get("dt")
    dt_nom_v = ep.get("dt_nom")
    if dt_v is None or dt_nom_v is None:
        return torch.ones((ng, 1), device=device, dtype=dtype)
    dt_t = torch.as_tensor(dt_v, device=device, dtype=dtype).reshape(-1)
    nom_t = torch.as_tensor(dt_nom_v, device=device, dtype=dtype).reshape(-1)
    if dt_t.numel() == 1:
        dt_t = dt_t.expand(ng)
    elif dt_t.numel() != ng and ng % dt_t.numel() == 0:
        dt_t = dt_t.repeat_interleave(ng // dt_t.numel())
    if nom_t.numel() == 1:
        nom_t = nom_t.expand(ng)
    elif nom_t.numel() != ng and ng % nom_t.numel() == 0:
        nom_t = nom_t.repeat_interleave(ng // nom_t.numel())
    return (dt_t / nom_t.clamp_min(1e-12)).clamp_min(1e-6).reshape(ng, 1)


def _bounded_lex_cost_stream(
    ep: dict[str, Any],
    bounded_bmax: float = 2.0,
    failure_tier: Optional[float] = None,
) -> torch.Tensor:
    """Compute bounded operating cost + separate failure tier stream (#437 option 3).

    Every surviving trajectory strictly satisfies `sum_{k=t}^{T-1} c_lex[k] < (T - t) * B * dt_scale`,
    while every unplanned failure at `t_ev >= t` pays `failure_tier * T * dt_scale` plus
    `(T - t_ev) * B * dt_scale` plus bounded pre-failure operating cost. When
    `failure_tier >= bounded_bmax` (the default), NO tripped/failed trajectory can ever obtain a
    lower objective or better return-to-go than ANY surviving sibling on any plant or disturbance.
    NOTE: bounding operating cost alters raw expected-cost optimization (`E[b(x)] != E[x]`);
    always report uncompressed `ep['scores'][:, :, 0]` (`raw J`), travel, and post-event cost.
    """
    bmax = float(bounded_bmax)
    if not math.isfinite(bmax) or bmax <= 0.0:
        raise ValueError(f"bounded_bmax must be finite and > 0, got {bounded_bmax!r}")
    ft = bmax if failure_tier is None else float(failure_tier)
    if not math.isfinite(ft) or ft < 0.0:
        raise ValueError(f"failure_tier must be finite and >= 0, got {failure_tier!r}")
    scores = ep["scores"]
    ng, t = scores.shape[:2]
    dev, dtype = scores.device, scores.dtype
    dt_scale = _dt_scale_col(ep, ng, dev, dtype)
    b_lim = bmax * dt_scale  # (ng, 1)
    cp = ep.get("cost_parts")
    if cp is not None:
        raw_op = cp[:, :, 0].to(device=dev, dtype=dtype).clamp_min(0.0)
    else:
        active_f = scores[:, :, 4]
        newtrip_f = scores[:, :, 3]
        dead_after = (active_f <= 0.5) | (newtrip_f > 0.5)
        post_ev = 0.5 * newtrip_f + 3.0 * dead_after.to(dtype=dtype) * dt_scale
        raw_op = torch.nan_to_num(scores[:, :, 0] - post_ev, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0) * active_f
    b_op = (b_lim * raw_op) / (b_lim + raw_op)
    active = scores[:, :, 4].to(device=dev, dtype=dtype)
    ev = _unplanned_event_tensor(ep)
    dead_after_ev = ev.cumsum(dim=1).clamp(0.0, 1.0)
    m_ep = ft * float(t) * dt_scale
    return b_op * active + ev * m_ep + dead_after_ev * b_lim


def objective_episode_costs(
    ep: dict[str, Any],
    *,
    objective_mode: str = "scalar",
    event_lambda: float = 0.0,
    bounded_bmax: float = 2.0,
    failure_tier: Optional[float] = None,
) -> torch.Tensor:
    """Return `(ng,)` per-trajectory scalar objective values used by `objective_mode`."""
    if objective_mode not in OBJECTIVE_MODES:
        raise ValueError(f"Unsupported objective_mode: {objective_mode!r}; expected one of {OBJECTIVE_MODES}")
    c = ep["scores"][:, :, 0]
    if objective_mode == "scalar":
        return c.mean(dim=1)
    if objective_mode == "constrained":
        lam = float(event_lambda)
        if not math.isfinite(lam) or lam < 0.0:
            raise ValueError(f"event_lambda must be finite and >= 0, got {event_lambda!r}")
        ev_ep = _unplanned_event_tensor(ep).sum(dim=1).clamp(0.0, 1.0)
        return c.mean(dim=1) + lam * ev_ep
    c_lex = _bounded_lex_cost_stream(ep, bounded_bmax=bounded_bmax, failure_tier=failure_tier)
    return c_lex.mean(dim=1)


def advantages(
    ep: dict[str, Any],
    cvar_q: Optional[float] = None,
    cvar_coef: float = 0.0,
    objective_mode: str = "scalar",
    event_lambda: float = 0.0,
    bounded_bmax: float = 2.0,
    failure_tier: Optional[float] = None,
) -> torch.Tensor:
    """Exact unbiased Leave-One-Out (RLOO) advantages across sibling forks.

    Supports three explicit training objectives (#437):
      - `scalar`: original single-stream scalar cost `R_{g,t} = -sum_{k=t}^{T-1} c_{g,k}` with
        optional frozen-threshold CVaR tail penalty.
      - `constrained`: separates business cost LOO advantage from a once-per-order unplanned-event
        indicator (`process_trip | numeric_fail`) with its own sibling LOO baseline applied strictly
        to valid pre-failure actions (`t <= t_ev`), combined as `A_bus + (event_lambda * T) * A_ev`.
        Preserves exact unbiased policy gradient for `E[J_bus] + lambda * P(unplanned_event)`.
      - `bounded_lex`: maps live operating cost through smooth strictly-bounded `B * x / (B + x)`
        and adds a separate failure tier (`failure_tier * T * dt_scale`) on unplanned events so no
        tripped/failed branch can ever outrank a surviving sibling (`0` mixed-group inversions).
    No per-group std normalization and no self-subtraction.
    """
    if objective_mode not in OBJECTIVE_MODES:
        raise ValueError(f"Unsupported objective_mode: {objective_mode!r}; expected one of {OBJECTIVE_MODES}")
    g = int(ep["groups"])
    if g < 2:
        raise ValueError("RLOO requires groups >= 2 independent action sequences")
    coef = float(cvar_coef)
    if not math.isfinite(coef) or coef < 0.0:
        raise ValueError(f"cvar_coef must be finite and >= 0, got {cvar_coef!r}")
    c = ep["scores"][:, :, 0]
    if c.shape[0] % g != 0:
        raise ValueError(f"Trajectory count {c.shape[0]} not divisible by groups {g}")

    if objective_mode == "bounded_lex":
        stream = _bounded_lex_cost_stream(ep, bounded_bmax=bounded_bmax, failure_tier=failure_tier)
    else:
        stream = c

    returns = -stream.flip(1).cumsum(1).flip(1)
    if cvar_q is not None and coef > 0.0:
        q_val = float(cvar_q)
        if not math.isfinite(q_val):
            raise ValueError(f"cvar_q must be finite when enabled, got {cvar_q!r}")
        ep_j = stream.mean(dim=1)
        tail_pen = coef * (ep_j - q_val).relu() * float(stream.shape[1])
        returns = returns - tail_pen[:, None]
    returns_g = returns.reshape(-1, g, stream.shape[1])
    other = (returns_g.sum(1, keepdim=True) - returns_g) / (g - 1)
    adv = (returns_g - other).reshape_as(stream)

    if objective_mode == "constrained":
        lam = float(event_lambda)
        if not math.isfinite(lam) or lam < 0.0:
            raise ValueError(f"event_lambda must be finite and >= 0, got {event_lambda!r}")
        if lam > 0.0:
            t_len = stream.shape[1]
            ev = _unplanned_event_tensor(ep)
            # Causal future-event return-to-go: 1 on all ticks t <= t_ev, 0 after t_ev or if survived.
            ev_rem = ev.flip(1).cumsum(1).flip(1).clamp(0.0, 1.0)
            # Episode-level sibling event baseline (strictly independent of branch g's actions).
            ev_ep = ev_rem[:, 0]
            ev_ep_g = (-ev_ep).reshape(-1, g, 1)
            other_ev = (ev_ep_g.sum(1, keepdim=True) - ev_ep_g) / (g - 1)
            active_mask = ep["scores"][:, :, 4].to(device=stream.device, dtype=stream.dtype)
            adv_ev = (((-ev_rem).reshape(-1, g, t_len) - other_ev).reshape_as(stream)) * active_mask
            adv = adv + (lam * float(t_len)) * adv_ev
    return adv


def _score_coeff(
    ep: dict[str, Any],
    adv: torch.Tensor,
    *,
    weight_denom_override: Optional[Union[float, torch.Tensor]] = None,
) -> torch.Tensor:
    """Compute exact score-function weights per `(trajectory, tick, mv)`.

    For `noise_hold == 1`, reproduces the exact per-tick Gaussian score:
        D_{b,g,t,j} = -(eps_{b,g,t,j} * m_{b,g,t,j}) * A_{b,g,t} * w_b / (sigma * W_denom * T)
    For `noise_hold > 1`, implements the exact score of the block-held stochastic policy:
    one independent Gaussian latent draw `z_k = mu_{t0} + sigma * eps_k` occurs at each block
    start `t0 = k * H` and is held across `B_k = [t0, min(t0 + H, T))`. Score weight is placed
    strictly at block-start ticks `t0` (and is exact 0 on held non-start ticks):
        D_{b,g,t0,j} = -(eps_{b,g,t0,j} * I_{b,g,k,j}) * A_{b,g,t0} * w_b / (sigma * W_denom * T)
    where `I_{b,g,k,j} = max_{u in B_k} m_{b,g,u,j}` is 1 iff MV `j` has authority on at least
    one tick in block `B_k` (strictly independent of `eps_{b,g,k,j}` because MV `j` is masked
    out by the environment prior to its first authorized tick).
    When `ep.get("unit_task_weights") is None` and `weight_denom_override is None`, executes
    the bit-identical legacy unweighted code path.
    """
    scores = ep["scores"]
    ng, t = scores.shape[:2]
    sigma = float(ep["sigma"])
    if sigma <= 0.0:
        raise ValueError("train with positive exploration (sigma > 0)")
    noise = ep["noise"]
    ok = ep["ok"]
    hold = int(ep.get("noise_hold", 1))
    if hold < 1:
        raise ValueError(f"noise_hold must be >= 1, got {hold!r}")

    utw_raw = ep.get("unit_task_weights")
    utw: Optional[torch.Tensor] = None
    if utw_raw is not None:
        utw = torch.as_tensor(utw_raw, device=adv.device, dtype=adv.dtype).reshape(-1)
        if int(utw.numel()) != ng:
            if ng % int(utw.numel()) == 0:
                utw = utw.repeat_interleave(ng // int(utw.numel()))
            else:
                raise ValueError(f"unit_task_weights length {int(utw.numel())} incompatible with ng={ng}")

    denom_ov = weight_denom_override if weight_denom_override is not None else ep.get("weight_denom_override")
    sl = ep.get("started_live")
    if denom_ov is not None:
        if isinstance(denom_ov, torch.Tensor):
            denom_ng: Union[float, torch.Tensor] = denom_ov.to(device=adv.device, dtype=adv.dtype).clamp_min(1e-12)
        else:
            denom_ng = max(float(denom_ov), 1e-12)
    elif utw is not None:
        if sl is not None:
            sl_f = sl.to(device=adv.device, dtype=adv.dtype).reshape(ng)
            denom_ng = (utw * sl_f).sum().clamp_min(1e-12)
        else:
            denom_ng = utw.sum().clamp_min(1e-12)
    else:
        # Normalize over handover-eligible (started-live) branches so pre-dead orders (#424)
        # neither dilute gradient magnitude nor introduce bias (started_live is fixed at t=0
        # before any policy action; zero CPU-GPU sync).
        if sl is not None:
            denom_ng = sl.to(device=adv.device, dtype=adv.dtype).sum().clamp_min(1.0)
        else:
            denom_ng = float(ng)

    if hold == 1:
        if utw is None:
            return -(noise * ok) * adv[..., None] / (sigma * denom_ng * t)
        return -(noise * ok) * adv[..., None] * utw[:, None, None] / (sigma * denom_ng * t)

    m = ok.shape[-1]
    n_blocks = (t + hold - 1) // hold
    pad = n_blocks * hold - t
    if pad > 0:
        ok_pad = torch.cat((ok, ok.new_zeros(ng, pad, m)), dim=1)
    else:
        ok_pad = ok
    block_ok = ok_pad.view(ng, n_blocks, hold, m).amax(dim=2)
    if utw is None:
        start_coeff = -(noise[:, ::hold] * block_ok) * adv[:, ::hold, None] / (sigma * denom_ng * t)
    else:
        start_coeff = -(noise[:, ::hold] * block_ok) * adv[:, ::hold, None] * utw[:, None, None] / (sigma * denom_ng * t)
    coeff = start_coeff.new_zeros(noise.shape)
    coeff[:, ::hold] = start_coeff
    return coeff


def segment(
    net: Any,
    h: torch.Tensor,
    dt: torch.Tensor,
    p: torch.Tensor,
    fast: torch.Tensor,
    old: Optional[torch.Tensor],
    archive_age_s: Optional[torch.Tensor] = None,
    *,
    validate_archive_meta: bool = True,
) -> torch.Tensor:
    """Single-segment replay forward used by `shared_update` (compatible with `torch.compile`)."""
    return net.act(
        net.context(
            h,
            dt,
            p,
            old,
            archive_age_s=archive_age_s,
            validate_archive_meta=validate_archive_meta,
        ),
        fast,
    )


def update(
    net: Any,
    ep: dict[str, Any],
    opt: torch.optim.Optimizer,
    amp: bool = False,
    clip: float = 1.0,
    micro: int = 32,
    model_fn: Optional[Callable[..., torch.Tensor]] = None,
    cvar_q: Optional[float] = None,
    cvar_coef: float = 0.0,
    objective_mode: str = "scalar",
    event_lambda: float = 0.0,
    bounded_bmax: float = 2.0,
    failure_tier: Optional[float] = None,
    weight_denom_override: Optional[Union[float, torch.Tensor]] = None,
) -> torch.Tensor:
    """Standard chunked replay policy gradient at the exact behavior weights (no PPO epochs)."""
    cfg = net.cfg
    fn = net if model_fn is None else model_fn
    scores = ep["scores"]
    ng, t = scores.shape[:2]
    w, s = cfg.window, cfg.refresh
    if t % s != 0 or micro < 1:
        raise ValueError("training steps must be a multiple of refresh and micro >= 1")
    raw = ep["tape"]
    c = ep["prior"].shape[1]
    dev = scores.device
    amp_on = bool(amp and _device_type(dev) == "cuda")
    adv = advantages(
        ep,
        cvar_q=cvar_q,
        cvar_coef=cvar_coef,
        objective_mode=objective_mode,
        event_lambda=event_lambda,
        bounded_bmax=bounded_bmax,
        failure_tier=failure_tier,
    )
    # Score wrt latent Gaussian mean is eps/sigma. Tanh, deadband, interlocks, quantization and
    # trips are part of the environment mapping. Never evaluate density at a clipped valve position.
    coeff = _score_coeff(ep, adv, weight_denom_override=weight_denom_override)
    hold = int(ep.get("noise_hold", 1))
    n_seg = t // s
    valid_segs = [
        seg
        for seg in range(n_seg)
        if hold == 1 or hold <= s or ((seg * s + hold - 1) // hold) * hold < (seg + 1) * s
    ]
    traj_ids = torch.arange(ng, device=dev, dtype=torch.long)
    chunk_sz = min(ng, int(micro))
    f_ix = torch.arange(-cfg.fast, 1, device=dev)
    slice_hold = bool(hold > 1 and (s % hold == 0))
    if slice_hold:
        s_ix = torch.arange(0, s, hold, device=dev)
        s_act = s // hold
    else:
        s_ix = torch.arange(s, device=dev)
        s_act = s
    err = scores.new_zeros(())
    err_auth = scores.new_zeros(())
    mu_replay_buf = torch.zeros_like(ep["mu"])
    ok_tensor = ep["ok"]
    opt.zero_grad(set_to_none=True)
    archive = ep["archive"]
    ep_spec = ep["spec"]
    elapsed_offset = int(ep.get("archive_elapsed_offset", 0))
    base_age_s = ep.get("archive_base_age_s", None)

    # Segment-major trajectory slicing aligns `context()` batch shapes identically to
    # `roll(..., ctx_chunk=micro)` so CUDA BF16 reduction order matches bit-for-bit (#441).
    for seg in valid_segs:
        start = seg * s
        ticks = start + s_ix
        for i in traj_ids.split(chunk_sz):
            h = raw[i, start : start + w + 1]
            suffix = raw[i[:, None, None], ticks[None, :, None] + w + f_ix]
            spec = (
                ep_spec[i[:, None], ticks[None, :]]
                if ep_spec.ndim == 4
                else ep_spec[i][:, None].expand(-1, s_act, -1, -1)
            )
            fast = fast_inputs(
                suffix.flatten(0, 1),
                spec.flatten(0, 1),
                c,
                spec_dim=cfg.spec_dim,
            ).view(len(i), s_act, raw.shape[2], -1)
            arc_i = None if archive is None else archive[i]
            age_i = (
                archive_ages_at_tick(
                    arc_i.shape[1],
                    w,
                    ep["dt"][i],
                    elapsed_steps=elapsed_offset + start,
                    base_age_s=None if base_age_s is None else base_age_s[i],
                )
                if (arc_i is not None and arc_i.ndim == 5 and arc_i.shape[1] > 0)
                else None
            )
            with amp_mode(on=amp_on, device_type=dev):
                if age_i is not None:
                    mu = fn(
                        h,
                        ep["dt"][i],
                        ep["prior"][i],
                        fast,
                        arc_i,
                        archive_age_s=age_i,
                        validate_archive_meta=False,
                    )
                else:
                    mu = fn(h, ep["dt"][i], ep["prior"][i], fast, arc_i)
            mu_replay_buf[i[:, None], ticks[None, :]] = mu.detach()
            diff = mu - ep["mu"][i[:, None], ticks[None, :]]
            abs_diff = diff.detach().abs()
            ok_sub = ok_tensor[i[:, None], ticks[None, :]] > 0.5
            zero_d = abs_diff.new_zeros(())
            if hold == 1 or slice_hold:
                err = torch.maximum(err, abs_diff.amax())
                err_auth = torch.maximum(err_auth, torch.where(ok_sub, abs_diff, zero_d).amax())
            else:
                start_mask = ((ticks % hold) == 0)[None, :, None]
                err = torch.maximum(err, torch.where(start_mask, abs_diff, zero_d).amax())
                err_auth = torch.maximum(err_auth, torch.where(start_mask & ok_sub, abs_diff, zero_d).amax())
            loss = (diff * coeff[i[:, None], ticks[None, :]]).sum()
            loss.backward()

    err_pair = torch.stack((err.detach().float(), err_auth.detach().float())).cpu().tolist()
    err_val = float(err_pair[0])
    err_auth_val = float(err_pair[1])
    ep["_last_replay_err_auth"] = err_auth_val
    thresh = 0.045 if amp_on else 0.0005
    if (not math.isfinite(err_val)) or err_val > thresh:
        opt.zero_grad(set_to_none=True)
        rep = _build_replay_divergence_report(
            ep,
            mu_replay_buf,
            amp_on=amp_on,
            micro=micro,
            thresh=thresh,
            err_all=err_val,
            err_auth=err_auth_val,
            path_name="update",
        )
        raise ReplayDivergenceError(
            f"rollout/replay divergence {err_val:.6g}; weights not updated",
            rep,
            mu_replay=mu_replay_buf,
        )
    try:
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), clip, error_if_nonfinite=True)
    except Exception:
        opt.zero_grad(set_to_none=True)
        raise
    opt.step()
    coeff_abs = coeff.detach().abs()
    upd_steps = (coeff_abs.amax(dim=-1) > 0.0).sum(dim=1)
    upd_l1 = coeff_abs.sum(dim=(1, 2))
    upd_host = torch.stack((upd_steps.to(torch.float64), upd_l1.to(torch.float64)), dim=0).cpu()
    ep["_last_updated_steps_per_traj"] = upd_host[0].to(dtype=upd_steps.dtype)
    ep["_last_update_l1_per_traj"] = upd_host[1].to(dtype=upd_l1.dtype)
    return torch.stack(
        (
            scores[:, :, 0].mean(),
            scores[:, :, 3].sum() / ng,
            scores[:, :, 4].sum(),
            adv.square().mean().sqrt(),
            norm,
            err,
        )
    ).detach()


def shared_update(
    net: Any,
    ep: dict[str, Any],
    opt: torch.optim.Optimizer,
    amp: bool = False,
    clip: float = 1.0,
    micro: int = 32,
    model_fn: Optional[Callable[..., torch.Tensor]] = None,
    cvar_q: Optional[float] = None,
    cvar_coef: float = 0.0,
    objective_mode: str = "scalar",
    event_lambda: float = 0.0,
    bounded_bmax: float = 2.0,
    failure_tier: Optional[float] = None,
    weight_denom_override: Optional[Union[float, torch.Tensor]] = None,
) -> torch.Tensor:
    """2-pass anchor-VJP shared-archive policy gradient; mathematically identical to `update`.

    Pass 1 encodes each base plant's archive under `torch.no_grad()` into a detached FP32 leaf
    (avoiding holding the full `(B*K)` archive autograd graph live across segment micro-batches),
    accumulates micro-batch gradients onto `leaf.grad`, then Pass 2 re-encodes `anchor` with grad
    once all segment graphs are freed and executes `anchor.backward(leaf.grad.to(anchor.dtype))`.
    """
    archive = ep["archive"]
    if archive is None or (archive.ndim == 5 and archive.shape[1] == 0):
        return update(
            net,
            ep,
            opt,
            amp=amp,
            clip=clip,
            micro=micro,
            model_fn=None,
            cvar_q=cvar_q,
            cvar_coef=cvar_coef,
            objective_mode=objective_mode,
            event_lambda=event_lambda,
            bounded_bmax=bounded_bmax,
            failure_tier=failure_tier,
            weight_denom_override=weight_denom_override,
        )

    fn = segment if model_fn is None else model_fn
    cfg = net.cfg
    scores = ep["scores"]
    ng, t = scores.shape[:2]
    s, w, g = cfg.refresh, cfg.window, int(ep["groups"])
    if t % s != 0 or ng % g != 0 or float(ep["sigma"]) <= 0.0 or micro < 1:
        raise ValueError("invalid training dimensions for shared_update")

    c = ep["prior"].shape[1]
    dev = scores.device
    amp_on = bool(amp and _device_type(dev) == "cuda")
    adv = advantages(
        ep,
        cvar_q=cvar_q,
        cvar_coef=cvar_coef,
        objective_mode=objective_mode,
        event_lambda=event_lambda,
        bounded_bmax=bounded_bmax,
        failure_tier=failure_tier,
    )
    coeff = _score_coeff(ep, adv, weight_denom_override=weight_denom_override)
    hold = int(ep.get("noise_hold", 1))

    # Pass 1: encode each base plant's archive without building an autograd graph so peak VRAM
    # never stacks `(B*K)` archive saved tensors simultaneously with segment micro-batch graphs.
    opt.zero_grad(set_to_none=True)
    with torch.no_grad(), amp_mode(on=amp_on, device_type=dev):
        anchor_val = net.archive_edges(archive[::g], ep["dt"][::g], ep["prior"][::g])
    if anchor_val is None:
        raise RuntimeError("archive_edges returned None for non-empty archive")
    anchor_dtype = anchor_val.dtype
    anchor_k = int(anchor_val.shape[1])

    # Accumulate across micro-batches in FP32, then pass back in activation dtype.
    leaf = anchor_val.detach().float().requires_grad_(True)
    del anchor_val

    n_seg = t // s
    valid_segs = [
        seg
        for seg in range(n_seg)
        if hold == 1 or hold <= s or ((seg * s + hold - 1) // hold) * hold < (seg + 1) * s
    ]
    traj_ids = torch.arange(ng, device=dev, dtype=torch.long)
    chunk_sz = min(ng, int(micro))
    f_ix = torch.arange(-cfg.fast, 1, device=dev)
    slice_hold = bool(hold > 1 and (s % hold == 0))
    if slice_hold:
        s_ix = torch.arange(0, s, hold, device=dev)
        s_act = s // hold
    else:
        s_ix = torch.arange(s, device=dev)
        s_act = s
    tape = ep["tape"]
    ep_spec = ep["spec"]
    elapsed_offset = int(ep.get("archive_elapsed_offset", 0))
    base_age_s = ep.get("archive_base_age_s", None)
    err = scores.new_zeros(())
    err_auth = scores.new_zeros(())
    mu_replay_buf = torch.zeros_like(ep["mu"])
    ok_tensor = ep["ok"]

    # Segment-major trajectory slicing aligns `context()` batch shapes identically to
    # `roll(..., ctx_chunk=micro)` so CUDA BF16 reduction order matches bit-for-bit (#441).
    for seg in valid_segs:
        start = seg * s
        ticks = start + s_ix
        for i in traj_ids.split(chunk_sz):
            h = tape[i, start : start + w + 1]
            inputs = tape[i[:, None, None], ticks[None, :, None] + w + f_ix]
            spec = (
                ep_spec[i[:, None], ticks[None, :]]
                if ep_spec.ndim == 4
                else ep_spec[i][:, None].expand(-1, s_act, -1, -1)
            )
            fast = fast_inputs(
                inputs.flatten(0, 1),
                spec.flatten(0, 1),
                c,
                spec_dim=cfg.spec_dim,
            ).view(len(i), s_act, tape.shape[2], -1)
            age_i = archive_ages_at_tick(
                anchor_k,
                w,
                ep["dt"][i],
                elapsed_steps=elapsed_offset + start,
                base_age_s=None if base_age_s is None else base_age_s[i],
            )
            with amp_mode(on=amp_on, device_type=dev):
                mu = fn(
                    net,
                    h,
                    ep["dt"][i],
                    ep["prior"][i],
                    fast,
                    leaf[i // g].to(anchor_dtype),
                    age_i,
                    validate_archive_meta=False,
                )
            mu_replay_buf[i[:, None], ticks[None, :]] = mu.detach()
            diff = mu - ep["mu"][i[:, None], ticks[None, :]]
            abs_diff = diff.detach().abs()
            ok_sub = ok_tensor[i[:, None], ticks[None, :]] > 0.5
            zero_d = abs_diff.new_zeros(())
            if hold == 1 or slice_hold:
                err = torch.maximum(err, abs_diff.amax())
                err_auth = torch.maximum(err_auth, torch.where(ok_sub, abs_diff, zero_d).amax())
            else:
                start_mask = ((ticks % hold) == 0)[None, :, None]
                err = torch.maximum(err, torch.where(start_mask, abs_diff, zero_d).amax())
                err_auth = torch.maximum(err_auth, torch.where(start_mask & ok_sub, abs_diff, zero_d).amax())
            (diff * coeff[i[:, None], ticks[None, :]]).sum().backward()

    # Release last micro-chunk references before Pass 2 builds the archive autograd graph.
    h = inputs = spec = fast = age_i = mu = diff = abs_diff = ok_sub = None  # type: ignore[assignment]

    if leaf.grad is None:
        opt.zero_grad(set_to_none=True)
        raise RuntimeError("archive graph disconnected")
    leaf_grad = leaf.grad
    del leaf
    # Pass 2: re-encode archive with grad under identical autocast and run single anchor VJP.
    with amp_mode(on=amp_on, device_type=dev):
        anchor = net.archive_edges(archive[::g], ep["dt"][::g], ep["prior"][::g])
    if anchor is None:
        opt.zero_grad(set_to_none=True)
        raise RuntimeError("archive_edges returned None during Pass 2")
    anchor.backward(leaf_grad.to(anchor.dtype))
    del anchor, leaf_grad

    err_pair = torch.stack((err.detach().float(), err_auth.detach().float())).cpu().tolist()
    err_val = float(err_pair[0])
    err_auth_val = float(err_pair[1])
    ep["_last_replay_err_auth"] = err_auth_val
    thresh = 0.045 if amp_on else 0.0005
    if (not math.isfinite(err_val)) or err_val > thresh:
        opt.zero_grad(set_to_none=True)
        rep = _build_replay_divergence_report(
            ep,
            mu_replay_buf,
            amp_on=amp_on,
            micro=micro,
            thresh=thresh,
            err_all=err_val,
            err_auth=err_auth_val,
            path_name="shared_update",
        )
        raise ReplayDivergenceError(
            f"rollout/replay divergence {err_val:.6g}; weights not updated",
            rep,
            mu_replay=mu_replay_buf,
        )
    try:
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), clip, error_if_nonfinite=True)
    except Exception:
        opt.zero_grad(set_to_none=True)
        raise
    opt.step()
    coeff_abs = coeff.detach().abs()
    upd_steps = (coeff_abs.amax(dim=-1) > 0.0).sum(dim=1)
    upd_l1 = coeff_abs.sum(dim=(1, 2))
    upd_host = torch.stack((upd_steps.to(torch.float64), upd_l1.to(torch.float64)), dim=0).cpu()
    ep["_last_updated_steps_per_traj"] = upd_host[0].to(dtype=upd_steps.dtype)
    ep["_last_update_l1_per_traj"] = upd_host[1].to(dtype=upd_l1.dtype)
    return torch.stack(
        (
            scores[:, :, 0].mean(),
            scores[:, :, 3].sum() / ng,
            scores[:, :, 4].sum(),
            adv.square().mean().sqrt(),
            norm,
            err,
        )
    ).detach()


@torch.no_grad()
def offline_layer_replay_audit(
    net: Any,
    ep: dict[str, Any],
    *,
    micro: int = 32,
    amp: bool = False,
) -> dict[str, Any]:
    """Offline fixed-weight replay isolation across layout, chunking, S=1 vs S=refresh, and amp (#441).

    Compares `ep["mu"]` against deterministic replays on the exact frozen episode tape (`tape`,
    `archive`, `prior`, `dt`, `spec`) without modifying weights, isolating input parity, single-tick
    vs multi-tick `act()`, `segment_major` (current trainer) vs `traj_major` (legacy flattened)
    micro-batch chunking, `noise_hold` decision-tick semantics, and BF16 vs FP32 sensitivity.
    """
    cfg = net.cfg
    tape = ep["tape"]
    spec = ep["spec"]
    archive = ep["archive"]
    prior = ep["prior"]
    dt = ep["dt"]
    mu_roll = ep["mu"]
    ok = ep["ok"]
    scores = ep["scores"]
    dev = tape.device
    amp_on = bool(amp and _device_type(dev) == "cuda")
    ng, t_len, m_dim = mu_roll.shape
    g = max(1, int(ep.get("groups", 1)))
    hold = max(1, int(ep.get("noise_hold", 1)))
    c_dim = int(prior.shape[1])
    w, s = cfg.window, cfg.refresh
    n_seg = t_len // s
    dec_mask = ((torch.arange(t_len, device=dev) % hold) == 0)[None, :, None]
    auth_mask = ok > 0.5

    elapsed_offset = int(ep.get("archive_elapsed_offset", 0))
    base_age_s = ep.get("archive_base_age_s", None)

    def _run_mode(use_amp: bool, m_chunk: int, s1: bool, layout: str = "segment_major") -> torch.Tensor:
        out = torch.empty_like(mu_roll)
        with amp_mode(on=bool(use_amp), device_type=dev):
            if archive is None or (archive.ndim == 5 and archive.shape[1] == 0):
                anc = None
            else:
                anc = net.archive_edges(archive[::g], dt[::g], prior[::g])
        f_ix = torch.arange(-cfg.fast, 1, device=dev)
        s_ix = torch.arange(s, device=dev)
        if layout == "segment_major":
            traj_ids = torch.arange(ng, device=dev, dtype=torch.long)
            c_sz = min(ng, max(1, int(m_chunk)))
            for seg in range(n_seg):
                start = seg * s
                ticks = start + s_ix
                for i in traj_ids.split(c_sz):
                    h = tape[i, start : start + w + 1]
                    inputs = tape[i[:, None, None], ticks[None, :, None] + w + f_ix]
                    sp = spec[i[:, None], ticks[None, :]] if spec.ndim == 4 else spec[i][:, None].expand(-1, s, -1, -1)
                    fast = fast_inputs(inputs.flatten(0, 1), sp.flatten(0, 1), c_dim, spec_dim=cfg.spec_dim).view(len(i), s, tape.shape[2], -1)
                    a_arg = None if anc is None else anc[i // g]
                    age_i = (
                        archive_ages_at_tick(
                            a_arg.shape[1],
                            w,
                            dt[i],
                            elapsed_steps=elapsed_offset + start,
                            base_age_s=None if base_age_s is None else base_age_s[i],
                        )
                        if a_arg is not None
                        else None
                    )
                    with amp_mode(on=bool(use_amp), device_type=dev):
                        ctx_r = net.context(h, dt[i], prior[i], a_arg, archive_age_s=age_i)
                        if s1:
                            mu_r = torch.stack([net.act(ctx_r, fast[:, k : k + 1])[:, 0] for k in range(s)], dim=1)
                        else:
                            mu_r = net.act(ctx_r, fast)
                    out[i[:, None], ticks[None, :]] = mu_r
        elif layout == "traj_major":
            idx = torch.arange(ng * n_seg, device=dev)
            w_ix = torch.arange(w + 1, device=dev)
            for part in idx.split(max(1, int(m_chunk))):
                i = part // n_seg
                start = (part % n_seg) * s
                ticks = start[:, None] + s_ix
                h = tape[i[:, None], start[:, None] + w_ix]
                inputs = tape[i[:, None, None], ticks[:, :, None] + w + f_ix]
                sp = spec[i[:, None], ticks] if spec.ndim == 4 else spec[i][:, None].expand(-1, s, -1, -1)
                fast = fast_inputs(inputs.flatten(0, 1), sp.flatten(0, 1), c_dim, spec_dim=cfg.spec_dim).view(len(i), s, tape.shape[2], -1)
                a_arg = None if anc is None else anc[i // g]
                age_i = (
                    archive_ages_at_tick(
                        a_arg.shape[1],
                        w,
                        dt[i],
                        elapsed_steps=elapsed_offset + start,
                        base_age_s=None if base_age_s is None else base_age_s[i],
                    )
                    if a_arg is not None
                    else None
                )
                with amp_mode(on=bool(use_amp), device_type=dev):
                    ctx_r = net.context(h, dt[i], prior[i], a_arg, archive_age_s=age_i)
                    if s1:
                        mu_r = torch.stack([net.act(ctx_r, fast[:, k : k + 1])[:, 0] for k in range(s)], dim=1)
                    else:
                        mu_r = net.act(ctx_r, fast)
                out[i[:, None], ticks] = mu_r
        else:
            raise ValueError(f"Unsupported replay layout: {layout!r}")
        return out

    def _diff_summary(mu_cmp: torch.Tensor, layout: str) -> dict[str, Any]:
        raw_diff = (mu_cmp - mu_roll).abs()
        zero_d = raw_diff.new_zeros(())
        dec_diff = torch.where(dec_mask, raw_diff, zero_d)
        auth_diff = torch.where(dec_mask & auth_mask, raw_diff, zero_d)
        diff_san = torch.where(torch.isfinite(dec_diff), dec_diff, torch.full_like(dec_diff, float("inf")))
        flat = int(diff_san.argmax().item())
        tr = flat // (t_len * m_dim)
        rem = flat % (t_len * m_dim)
        tk, mv = rem // m_dim, rem % m_dim
        return dict(
            layout=layout,
            noise_hold=hold,
            max_err_all=float(dec_diff[tr, tk, mv].item()),
            max_err_authorized_live=float(auth_diff.amax().item()),
            max_err_unmasked_all=float(raw_diff.amax().item()),
            argmax_all=dict(
                traj=int(tr),
                plant=int(tr // g),
                fork=int(tr % g),
                tick=int(tk),
                mv=int(mv),
                is_decision_tick=bool((tk % hold) == 0),
                is_dead_at_tick=bool(scores[tr, tk, 4].item() <= 0.5),
                has_authority=bool(ok[tr, tk, mv].item() > 0.5),
            ),
        )

    mu_fp32_full_s1 = _run_mode(False, ng, True, layout="segment_major")
    mu_fp32_seg_micro_s = _run_mode(False, micro, False, layout="segment_major")
    mu_fp32_traj_micro_s = _run_mode(False, micro, False, layout="traj_major")
    dec_pair_diff = torch.where(dec_mask, (mu_fp32_full_s1 - mu_fp32_seg_micro_s).abs(), mu_roll.new_zeros(()))
    seg_summary = _diff_summary(mu_fp32_seg_micro_s, "segment_major")
    res: dict[str, Any] = dict(
        noise_hold=hold,
        fp32_full_s1_vs_micro_s=float(dec_pair_diff.amax().item()),
        fp32_full_s1_vs_roll=_diff_summary(mu_fp32_full_s1, "segment_major"),
        fp32_micro_s_vs_roll=seg_summary,
        fp32_segment_major_micro_s_vs_roll=seg_summary,
        fp32_traj_major_micro_s_vs_roll=_diff_summary(mu_fp32_traj_micro_s, "traj_major"),
    )
    if amp_on:
        bf16_seg_s1 = _diff_summary(_run_mode(True, micro, True, layout="segment_major"), "segment_major")
        bf16_seg_s = _diff_summary(_run_mode(True, micro, False, layout="segment_major"), "segment_major")
        res["bf16_full_s1_vs_roll"] = _diff_summary(_run_mode(True, ng, True, layout="segment_major"), "segment_major")
        res["bf16_full_s_vs_roll"] = _diff_summary(_run_mode(True, ng, False, layout="segment_major"), "segment_major")
        res["bf16_micro_s1_vs_roll"] = bf16_seg_s1
        res["bf16_micro_s_vs_roll"] = bf16_seg_s
        res["bf16_segment_major_micro_s1_vs_roll"] = bf16_seg_s1
        res["bf16_segment_major_micro_s_vs_roll"] = bf16_seg_s
        res["bf16_traj_major_micro_s1_vs_roll"] = _diff_summary(
            _run_mode(True, micro, True, layout="traj_major"), "traj_major"
        )
        res["bf16_traj_major_micro_s_vs_roll"] = _diff_summary(
            _run_mode(True, micro, False, layout="traj_major"), "traj_major"
        )
    return res


def _first_in_band_run(band: torch.Tensor, start_idx: int, win: int) -> torch.Tensor:
    """Return ticks from `start_idx` until `win` consecutive True ticks in `band`, or `T` if none."""
    ng, t = band.shape
    out = torch.full((ng,), float(t), dtype=torch.float64)
    if t <= start_idx:
        return out
    found = torch.zeros(ng, dtype=torch.bool)
    streak = torch.zeros(ng, dtype=torch.long)
    for k in range(start_idx, t):
        streak = torch.where(band[:, k], streak + 1, torch.zeros_like(streak))
        hit = (~found) & (streak >= win)
        if bool(hit.any()):
            enter_offset = float((k - win + 1) - start_idx)
            out = torch.where(hit, torch.full_like(out, enter_offset), out)
            found = found | hit
    return out


def _resolve_dt_vec(
    val: Optional[Union[float, torch.Tensor]],
    ng: int,
    fallback: torch.Tensor,
) -> torch.Tensor:
    """Resolve optional scalar or `(ng,)` period tensor into a finite `(ng,)` FP64 CPU tensor."""
    if val is None:
        return fallback
    t = torch.as_tensor(val, dtype=torch.float64).detach().cpu().reshape(-1)
    if t.numel() == 1:
        t = t.expand(ng).clone()
    elif t.numel() != ng and t.numel() > 0 and ng % t.numel() == 0:
        t = t.repeat_interleave(ng // t.numel())
    elif t.numel() != ng:
        raise ValueError(f"Expected dt vector of length 1 or {ng}, got {t.numel()}")
    return t.clamp_min(1e-12)


def digest(
    ep: dict[str, Any],
    dt: Optional[Union[float, torch.Tensor]] = None,
    dt_nom: Optional[Union[float, torch.Tensor]] = None,
) -> dict[str, torch.Tensor]:
    """Summarize episode-level metrics (per-tick + physical-time/order-invariant) from an episode dict.

    Preserves all 11 original per-tick metrics (`J`, `iae`, `travel`, `trip`, `live`, `in_band`,
    `cmd_travel`, `max_viol`, `max_viol_dur`, `recovery_steps`, `econ_cost`) AND always adds
    physical-time / shift-invariant metrics (`J_total`, `J_per_phys_s`, `J_per_nom_tick`,
    `econ_total`, `econ_per_phys_s`, `econ_per_nom_tick`, `viol_phys_s`, `recover_phys_s`)
    so runs over the same physical shift at different decision periods `dt` compare consistently.
    """
    x = ep["scores"].double().cpu()
    ng, t = x.shape[:2]
    s = x.sum(1)
    t_safe = max(1, t)

    extra = ep.get("extra")
    if extra is not None:
        ex = extra.double().cpu()
    else:
        ex = torch.zeros(ng, t, 3, dtype=torch.float64)

    max_viol = ex[:, :, 0].amax(dim=1) if t > 0 else torch.zeros(ng, dtype=torch.float64)
    viol = (ex[:, :, 1] > 0.5) | (ex[:, :, 0] > 1e-12)
    cur_streak = torch.zeros(ng, dtype=torch.float64)
    max_viol_dur = torch.zeros(ng, dtype=torch.float64)
    for k in range(t):
        v_k = viol[:, k]
        cur_streak = torch.where(v_k, cur_streak + 1.0, torch.zeros_like(cur_streak))
        max_viol_dur = torch.maximum(max_viol_dur, cur_streak)

    band = x[:, :, 5] >= 0.999
    win = min(4, max(1, t))
    rec_start = _first_in_band_run(band, 0, win)
    mid = t // 2
    if t >= 8:
        rec_mid = _first_in_band_run(band, mid, win)
        mid_upset = (rec_start < float(mid)) & (~band[:, mid])
        recovery_steps = torch.where(mid_upset, rec_mid, rec_start)
    else:
        recovery_steps = rec_start

    ones = torch.ones(ng, dtype=torch.float64)
    dt_src = dt if dt is not None else ep.get("dt")
    dt_nom_src = dt_nom if dt_nom is not None else ep.get("dt_nom")
    dt_vec = _resolve_dt_vec(dt_src, ng, ones)
    dt_nom_vec = _resolve_dt_vec(dt_nom_src, ng, dt_vec)

    total_phys_s = (float(t_safe) * dt_vec).clamp_min(1e-12)
    nom_ticks = (total_phys_s / dt_nom_vec).clamp_min(1e-12)

    j_total = s[:, 0]
    econ_total = ex[:, :, 2].sum(1)
    econ_cost = econ_total / t_safe
    viol_phys_s = viol.double().sum(dim=1) * dt_vec
    recover_phys_s = recovery_steps * dt_vec

    # Per-trajectory handover-eligible indicator (#424): strictly (ng,) so every value in
    # digest() shares identical 1D trajectory shape. Use `summarize_handover(d)` for scalars.
    sl_raw = ep.get("started_live")
    if sl_raw is not None:
        sl_bool = sl_raw.detach().cpu().to(dtype=torch.bool).reshape(ng)
    else:
        sl_bool = torch.ones(ng, dtype=torch.bool)
    sl_f = sl_bool.double()
    pre_dead_f = (~sl_bool).double()

    return dict(
        J=j_total / t_safe,
        iae=s[:, 1] / t_safe,
        travel=s[:, 2],
        trip=s[:, 3],
        live=s[:, 4],
        in_band=s[:, 5] / t_safe,
        cmd_travel=s[:, 6],
        max_viol=max_viol,
        max_viol_dur=max_viol_dur,
        recovery_steps=recovery_steps,
        econ_cost=econ_cost,
        J_total=j_total,
        J_per_phys_s=j_total / total_phys_s,
        J_per_nom_tick=j_total / nom_ticks,
        econ_total=econ_total,
        econ_per_phys_s=econ_total / total_phys_s,
        econ_per_nom_tick=econ_total / nom_ticks,
        viol_phys_s=viol_phys_s,
        recover_phys_s=recover_phys_s,
        started_live=sl_f,
        pre_dead=pre_dead_f,
    )


def digest_spec_delivery(
    ep: dict[str, Any],
    dt: Optional[Union[float, torch.Tensor]] = None,
) -> dict[str, torch.Tensor]:
    """Compute per-unit public spec-tolerance delivery & recovery tensors alongside legacy 0.15 (#448).

    Strictly separates:
      - `in_band_015`: legacy fixed-0.15 channel-mean fraction
      - `spec_in_band`: per-channel mean fraction within public `spec[..., 2]` tolerance
      - `spec_all_in_band`: fraction of ticks where ALL CVs simultaneously satisfy `spec[..., 2]`
      - `spec_any4_after_switch`: 1 iff >= 4 consecutive all-CV-in-spec ticks occur in `t >= T // 2` without failure
      - `spec_last4_in_band`: 1 iff the final 4 ticks are all-CV-in-spec without failure
      - `spec_recovered`: 1 iff recovery window was hit without failure (separates unrecovered from T sentinel)
      - `spec_recovery_steps`: recovery ticks on recovered units, `NaN` on failed/unrecovered units
    """
    x = ep["scores"].double().cpu()
    ng, t = x.shape[:2]
    s = x.sum(1)
    t_safe = max(1, t)
    win = min(4, max(1, t))
    mid = t // 2

    sb_raw = ep.get("spec_band")
    if sb_raw is not None:
        sb = sb_raw.detach().double().cpu()
        sb_frac = sb[:, :, 0]
        sb_all_bool = sb[:, :, 1] >= 0.999
    else:
        sb_frac = x[:, :, 5]
        sb_all_bool = x[:, :, 5] >= 0.999

    spec_rec_start = _first_in_band_run(sb_all_bool, 0, win)
    if t >= 8:
        spec_rec_mid = _first_in_band_run(sb_all_bool, mid, win)
        spec_mid_upset = (spec_rec_start < float(mid)) & (~sb_all_bool[:, mid])
        spec_rec_sent = torch.where(spec_mid_upset, spec_rec_mid, spec_rec_start)
    else:
        spec_rec_sent = spec_rec_start

    failed_ep = s[:, 3] > 0.5
    spec_recovered_bool = (spec_rec_sent < float(t)) & (~failed_ep)
    spec_recovery_steps = torch.where(
        spec_recovered_bool, spec_rec_sent, torch.full_like(spec_rec_sent, float("nan"))
    )
    ones = torch.ones(ng, dtype=torch.float64)
    dt_vec = _resolve_dt_vec(dt if dt is not None else ep.get("dt"), ng, ones)
    spec_recover_phys_s = spec_recovery_steps * dt_vec

    if t >= win:
        post_half = sb_all_bool[:, mid:] if t >= 2 * win else sb_all_bool
        if post_half.shape[1] >= win:
            spec_any4_sw = post_half.unfold(1, win, 1).all(dim=-1).any(dim=1) & (~failed_ep)
        else:
            spec_any4_sw = torch.zeros(ng, dtype=torch.bool)
        spec_last4 = sb_all_bool[:, -win:].all(dim=1) & (~failed_ep)
    else:
        spec_any4_sw = torch.zeros(ng, dtype=torch.bool)
        spec_last4 = torch.zeros(ng, dtype=torch.bool)

    return dict(
        trip=s[:, 3],
        in_band_015=s[:, 5] / t_safe,
        spec_in_band=sb_frac.sum(1) / t_safe,
        spec_all_in_band=sb_all_bool.double().sum(1) / t_safe,
        spec_any4_after_switch=spec_any4_sw.double(),
        spec_last4_in_band=spec_last4.double(),
        spec_recovered=spec_recovered_bool.double(),
        spec_recovery_steps=spec_recovery_steps,
        spec_recovery_steps_with_sentinel=spec_rec_sent,
        spec_recover_phys_s=spec_recover_phys_s,
    )


def summarize_spec_delivery(
    ep_or_spec: dict[str, Any],
    dt: Optional[Union[float, torch.Tensor]] = None,
) -> dict[str, Any]:
    """Return strict JSON-safe summary of public spec-tolerance delivery & recovery (#448).

    Accepts either an episode dict from `roll()` or the output of `digest_spec_delivery()`.
    Strictly separates failed episodes, unrecovered live episodes, recovered hit-rate, and
    mean recovery steps strictly over recovered episodes (never averaging T sentinels).
    """
    d = digest_spec_delivery(ep_or_spec, dt=dt) if "scores" in ep_or_spec else ep_or_spec
    trip = d["trip"].double() > 0.5
    ng = int(trip.numel())
    n_failed = int(trip.sum().item())
    rec = d["spec_recovered"].double() > 0.5
    n_rec = int(rec.sum().item())
    n_unrec_live = int(((~trip) & (~rec)).sum().item())
    rec_steps = d["spec_recovery_steps"].double()
    rec_mean = float(rec_steps[rec].mean().item()) if n_rec > 0 else None
    return dict(
        n_total=ng,
        n_failed=n_failed,
        n_recovered=n_rec,
        n_unrecovered_live=n_unrec_live,
        recovered_hit_rate=round(float(n_rec) / float(max(1, ng)), 6),
        recovered_mean_steps=round(rec_mean, 4) if rec_mean is not None else None,
        in_band_015_mean=round(float(d["in_band_015"].double().mean().item()), 6) if ng > 0 else None,
        spec_in_band_mean=round(float(d["spec_in_band"].double().mean().item()), 6) if ng > 0 else None,
        spec_all_in_band_mean=round(float(d["spec_all_in_band"].double().mean().item()), 6) if ng > 0 else None,
        spec_any4_after_switch_n=int((d["spec_any4_after_switch"].double() > 0.5).sum().item()),
        spec_last4_in_band_n=int((d["spec_last4_in_band"].double() > 0.5).sum().item()),
    )


def summarize_handover(d: dict[str, torch.Tensor]) -> dict[str, float]:
    """Return separate all-order vs handover-eligible (started-live) scalar statistics (#424)."""
    j = d["J"].double()
    trip = d["trip"].double()
    ng = int(j.numel())
    if "started_live" in d:
        sl = d["started_live"].double() > 0.5
    else:
        sl = torch.ones(ng, dtype=torch.bool)
    n_sl = int(sl.sum().item())
    n_pre = ng - n_sl
    return dict(
        n_total=float(ng),
        n_started_live=float(n_sl),
        n_pre_dead=float(n_pre),
        started_live_frac=float(n_sl / max(1, ng)),
        pre_dead_frac=float(n_pre / max(1, ng)),
        J_all=float(j.mean().item()) if ng > 0 else float("nan"),
        J_started_live=float(j[sl].mean().item()) if n_sl > 0 else float("nan"),
        trip_rate_all=float(trip.mean().item()) if ng > 0 else float("nan"),
        trip_rate_started_live=float(trip[sl].mean().item()) if n_sl > 0 else float("nan"),
    )


def summarize_fork_events(
    ep: dict[str, Any],
    *,
    objective_mode: str = "scalar",
    event_lambda: float = 0.0,
    bounded_bmax: float = 2.0,
    failure_tier: Optional[float] = None,
) -> dict[str, Any]:
    """Read-only batch event taxonomy & mixed-fork ranking-inversion diagnostics (#437).

    Always reports uncompressed raw `J`, operating cost, and post-event loss separately from any
    transformed training objective (`objective_mode`), and strictly distinguishes:
      - `pre_dead` (`infeasible_at_start`, dead before handover)
      - `process_trip` (interlock / safety trip after handover)
      - `numeric_fail` (solver / non-finite numerical failure after handover)
      - `auth_safe_exit` (explicit authorized safe shutdown)
      - `survived` (completed full horizon without any of the above)
    """
    scores = ep["scores"].detach().double().cpu()
    ng, t = scores.shape[:2]
    g = max(1, int(ep.get("groups", 1)))
    if ng % g != 0:
        g = 1
    b = ng // g

    sl_raw = ep.get("started_live")
    if sl_raw is not None:
        sl = sl_raw.detach().cpu().to(dtype=torch.bool).reshape(ng)
    else:
        sl = torch.ones(ng, dtype=torch.bool)

    ev_raw = ep.get("events")
    if ev_raw is not None:
        ev3 = ev_raw.detach().double().cpu()
        proc_t = (ev3[:, :, 0] > 0.5) & sl[:, None]
        num_f = (ev3[:, :, 1] > 0.5) & sl[:, None]
        auth_e = (ev3[:, :, 2] > 0.5) & sl[:, None]
    else:
        proc_t = (scores[:, :, 3] > 0.5) & sl[:, None]
        num_f = torch.zeros_like(proc_t)
        auth_e = torch.zeros_like(proc_t)

    any_ev = proc_t | num_f | auth_e
    has_ev = any_ev.any(dim=1)
    first_tick = torch.where(has_ev, any_ev.to(torch.long).argmax(dim=1), torch.full((ng,), t, dtype=torch.long))
    # First-event reason per trajectory (mutually exclusive):
    # priority on identical tick: numeric_fail > process_trip > auth_safe_exit.
    t_idx = first_tick.clamp(0, max(0, t - 1))
    row_ix = torch.arange(ng, dtype=torch.long)
    at_first_nf = has_ev & num_f[row_ix, t_idx] if t > 0 else torch.zeros(ng, dtype=torch.bool)
    at_first_pt = has_ev & (~at_first_nf) & proc_t[row_ix, t_idx] if t > 0 else torch.zeros(ng, dtype=torch.bool)
    at_first_ae = has_ev & (~at_first_nf) & (~at_first_pt) & auth_e[row_ix, t_idx] if t > 0 else torch.zeros(ng, dtype=torch.bool)
    unplanned = at_first_nf | at_first_pt

    n_pre_dead = int((~sl).sum().item())
    n_sl = int(sl.sum().item())
    n_pt = int(at_first_pt.sum().item())
    n_nf = int(at_first_nf.sum().item())
    n_ae = int(at_first_ae.sum().item())
    n_surv = int((sl & (~has_ev)).sum().item())

    ev_ticks = first_tick[has_ev].double()
    first_ev_tick_mean = float(ev_ticks.mean().item()) if ev_ticks.numel() > 0 else None

    # Uncompressed cost decomposition (always reported regardless of objective_mode).
    raw_c = scores[:, :, 0]
    raw_j = raw_c.mean(dim=1)
    cp_raw = ep.get("cost_parts")
    if cp_raw is not None:
        cp = cp_raw.detach().double().cpu()
        raw_op_j = cp[:, :, 0].mean(dim=1)
        raw_post_j = cp[:, :, 1].mean(dim=1)
    else:
        active_f = scores[:, :, 4]
        newtrip_f = scores[:, :, 3]
        dead_after = (active_f <= 0.5) | (newtrip_f > 0.5)
        post_c = 0.5 * newtrip_f + 3.0 * dead_after.double()
        op_c = (raw_c - post_c).clamp_min(0.0) * active_f
        raw_op_j = op_c.mean(dim=1)
        raw_post_j = post_c.mean(dim=1)

    j_obj = objective_episode_costs(
        ep,
        objective_mode=objective_mode,
        event_lambda=event_lambda,
        bounded_bmax=bounded_bmax,
        failure_tier=failure_tier,
    ).detach().double().cpu()

    # Fork-group breakdown (B groups of G sibling trajectories).
    sl_g = sl.view(b, g)
    grp_live = sl_g.all(dim=1)
    unp_g = unplanned.view(b, g)
    has_any_unp = unp_g.any(dim=1)
    all_unp = unp_g.all(dim=1)
    grp_all_live = grp_live & (~has_any_unp)
    grp_all_ended = grp_live & all_unp
    grp_mixed = grp_live & has_any_unp & (~all_unp) if g >= 2 else torch.zeros(b, dtype=torch.bool)

    raw_j_g = raw_j.view(b, g)
    j_obj_g = j_obj.view(b, g)
    raw_c_g = raw_c.view(b, g, t)
    ft_g = first_tick.view(b, g)

    mixed_lowest_j = 0
    mixed_costlier_pre = 0
    mixed_lowest_obj = 0
    if bool(grp_mixed.any()):
        live_min_j = raw_j_g.masked_fill(unp_g, float("inf")).amin(dim=1)
        end_min_j = raw_j_g.masked_fill(~unp_g, float("inf")).amin(dim=1)
        inv_j = grp_mixed & (end_min_j < live_min_j)
        mixed_lowest_j = int(inv_j.sum().item())

        live_min_obj = j_obj_g.masked_fill(unp_g, float("inf")).amin(dim=1)
        end_min_obj = j_obj_g.masked_fill(~unp_g, float("inf")).amin(dim=1)
        inv_obj = grp_mixed & (end_min_obj < live_min_obj)
        mixed_lowest_obj = int(inv_obj.sum().item())

        for bi in inv_j.nonzero(as_tuple=False).flatten().tolist():
            k_win = int(raw_j_g[bi].masked_fill(~unp_g[bi], float("inf")).argmin().item())
            k_best_live = int(raw_j_g[bi].masked_fill(unp_g[bi], float("inf")).argmin().item())
            ti = int(ft_g[bi, k_win].item())
            if ti > 0 and float(raw_c_g[bi, k_win, :ti].sum().item()) > float(raw_c_g[bi, k_best_live, :ti].sum().item()):
                mixed_costlier_pre += 1

    n_mixed = int(grp_mixed.sum().item())
    n_unplanned = n_pt + n_nf
    return dict(
        groups_total=int(b),
        groups_started_live=int(grp_live.sum().item()),
        groups_pre_dead=int((~grp_live).sum().item()),
        groups_all_live=int(grp_all_live.sum().item()),
        groups_all_ended=int(grp_all_ended.sum().item()),
        groups_mixed=n_mixed,
        mixed_ended_lowest_J=mixed_lowest_j,
        mixed_ended_lowest_J_rate=(float(mixed_lowest_j) / float(n_mixed)) if n_mixed > 0 else None,
        mixed_ended_costlier_pre_event=mixed_costlier_pre,
        mixed_ended_lowest_obj=mixed_lowest_obj,
        mixed_ended_lowest_obj_rate=(float(mixed_lowest_obj) / float(n_mixed)) if n_mixed > 0 else None,
        n_started_live=n_sl,
        events_process_trip=n_pt,
        events_numeric_fail=n_nf,
        events_auth_safe_exit=n_ae,
        events_pre_dead=n_pre_dead,
        events_survived=n_surv,
        unplanned_event_rate_started_live=(float(n_unplanned) / float(n_sl)) if n_sl > 0 else None,
        first_event_tick_mean=first_ev_tick_mean,
        first_event_reason_counts=dict(
            survived=n_surv,
            pre_dead=n_pre_dead,
            process_trip=n_pt,
            numeric_fail=n_nf,
            auth_safe_exit=n_ae,
        ),
        raw_J_started_live=float(raw_j[sl].mean().item()) if n_sl > 0 else None,
        raw_op_cost_started_live=float(raw_op_j[sl].mean().item()) if n_sl > 0 else None,
        raw_post_event_cost_started_live=float(raw_post_j[sl].mean().item()) if n_sl > 0 else None,
        objective_J_started_live=float(j_obj[sl].mean().item()) if n_sl > 0 else None,
    )
