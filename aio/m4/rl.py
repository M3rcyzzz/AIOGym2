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

from aio.m4.core import decode, fast_inputs

__all__ = [
    "amp_mode",
    "materialize",
    "roll",
    "advantages",
    "segment",
    "update",
    "shared_update",
    "digest",
]


def _device_type(device: Any) -> str:
    if isinstance(device, torch.device):
        return device.type
    return str(device).split(":", 1)[0]


def amp_mode(on: bool, device_type: Any = "cuda"):
    """Return a CUDA BF16 autocast context when `on` and on CUDA, else `nullcontext()`."""
    if on and _device_type(device_type) == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def materialize(env: Any, steps: int) -> torch.Tensor:
    """Pre-allocate the causal episode tape `(ng, W + 1 + steps, N, F_REC)` from `env.hist`."""
    h = env.hist
    x = h.new_empty(h.shape[0], h.shape[1] + int(steps), *h.shape[2:])
    x[:, : h.shape[1]] = h
    return x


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

    # Capture handover-eligible mask strictly BEFORE fork and any post-takeover action (#424).
    started_live_base = (~env.dead).clone()
    env.fork(g)
    cfg = net.cfg
    w = cfg.window
    c, m = env.c, env.m
    record = materialize(env, t)
    ng = record.shape[0]
    dev = record.device
    started_live = started_live_base.to(device=dev, dtype=torch.bool).repeat_interleave(g)
    sigma_f = float(sigma)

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

    actions = torch.empty_like(noise)
    valid = torch.empty_like(noise)
    mu0 = torch.empty_like(noise)
    scores = record.new_empty(ng, t, 7)
    extra = torch.zeros(ng, t, 3, device=dev, dtype=torch.float32)
    dyn_spec = bool(getattr(env, "dynamic_spec", False))
    spec_tape: Optional[torch.Tensor] = (
        env.spec.new_empty(ng, t, c + m, env.spec.shape[-1]) if dyn_spec else None
    )

    archive = getattr(env, "archive", None)
    if history == "empty" or baseline is not None:
        archive = None
    if history == "swap" and archive is not None:
        archive = archive.roll(1, 0)

    if archive is None or (archive.ndim == 5 and archive.shape[1] == 0):
        old = None
    elif history == "truth" and g > 1:
        # Shared-archive rollout optimization: encode once per base plant B, then broadcast across G forks.
        with amp_mode(amp, dev):
            old_base = net.archive_edges(archive[::g], env.dt[::g], env.prior[::g])
        old = None if old_base is None else old_base.repeat_interleave(g, dim=0)
    else:
        with amp_mode(amp, dev):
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
            with amp_mode(amp, dev):
                if tick % cfg.refresh == 0:
                    seg_end = min(tick + cfg.refresh, t)
                    if hold == 1 or ((tick + hold - 1) // hold) * hold < seg_end:
                        h = record[:, tick : tick + w + 1]
                        if history != "truth":
                            j = w - cfg.fast
                            h = h.clone()
                            h[:, :j] = h[:, j : j + 1].clone() if history == "empty" else h[:, :j].roll(1, 0)
                        ctx = net.context(h, env.dt, env.prior, old)
                if hold == 1 or (tick % hold == 0):
                    fast = fast_inputs(record[:, tick + w - cfg.fast : tick + w + 1], env.spec, c)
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
        record[:, w + tick + 1] = env.snap

    return dict(
        tape=record,
        noise=noise,
        noise_mask=noise_mask,
        noise_hold=hold,
        ok=valid,
        mu=mu0,
        scores=scores,
        extra=extra,
        cmd=actions,
        archive=archive,
        dt=env.dt,
        dt_nom=getattr(env, "dt_nom", None),
        episode_phys_s=getattr(env, "episode_phys_s", None),
        prior=env.prior,
        spec=spec_tape if spec_tape is not None else env.spec,
        groups=g,
        sigma=sigma_f,
        started_live=started_live,
    )


def advantages(
    ep: dict[str, Any],
    cvar_q: Optional[float] = None,
    cvar_coef: float = 0.0,
) -> torch.Tensor:
    """Exact unbiased Leave-One-Out (RLOO) advantages across sibling forks.

    R_{g,t} = -sum_{k=t}^{T-1} c_{g,k}
    When frozen-threshold CVaR tail weighting is enabled (`cvar_q is not None` and `cvar_coef > 0`),
    adds the terminal tail penalty `-T * cvar_coef * relu(episode_J - cvar_q)` to every return-to-go
    BEFORE exact LOO subtraction (preserving exact unbiasedness for `J + cvar_coef * relu(J - cvar_q)`
    since `_score_coeff` divides by `T` and `cvar_q` is independent of the current batch).
    A_{g,t} = R_{g,t} - (1 / (G - 1)) * sum_{h != g} R_{h,t}
    No per-group std normalization and no self-subtraction.
    """
    g = int(ep["groups"])
    if g < 2:
        raise ValueError("RLOO requires groups >= 2 independent action sequences")
    coef = float(cvar_coef)
    if not math.isfinite(coef) or coef < 0.0:
        raise ValueError(f"cvar_coef must be finite and >= 0, got {cvar_coef!r}")
    c = ep["scores"][:, :, 0]
    if c.shape[0] % g != 0:
        raise ValueError(f"Trajectory count {c.shape[0]} not divisible by groups {g}")
    returns = -c.flip(1).cumsum(1).flip(1)
    if cvar_q is not None and coef > 0.0:
        q_val = float(cvar_q)
        if not math.isfinite(q_val):
            raise ValueError(f"cvar_q must be finite when enabled, got {cvar_q!r}")
        ep_j = c.mean(dim=1)
        tail_pen = coef * (ep_j - q_val).relu() * float(c.shape[1])
        returns = returns - tail_pen[:, None]
    returns = returns.reshape(-1, g, c.shape[1])
    other = (returns.sum(1, keepdim=True) - returns) / (g - 1)
    return (returns - other).reshape_as(c)


def _score_coeff(ep: dict[str, Any], adv: torch.Tensor) -> torch.Tensor:
    """Compute exact score-function weights per `(trajectory, tick, mv)`.

    For `noise_hold == 1`, reproduces the exact per-tick Gaussian score:
        D_{b,g,t,j} = -(eps_{b,g,t,j} * m_{b,g,t,j}) * A_{b,g,t} / (sigma * N_traj * T)
    For `noise_hold > 1`, implements the exact score of the block-held stochastic policy:
    one independent Gaussian latent draw `z_k = mu_{t0} + sigma * eps_k` occurs at each block
    start `t0 = k * H` and is held across `B_k = [t0, min(t0 + H, T))`. Score weight is placed
    strictly at block-start ticks `t0` (and is exact 0 on held non-start ticks):
        D_{b,g,t0,j} = -(eps_{b,g,t0,j} * I_{b,g,k,j}) * A_{b,g,t0} / (sigma * N_traj * T)
    where `I_{b,g,k,j} = max_{u in B_k} m_{b,g,u,j}` is 1 iff MV `j` has authority on at least
    one tick in block `B_k` (strictly independent of `eps_{b,g,k,j}` because MV `j` is masked
    out by the environment prior to its first authorized tick).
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
    # Normalize over handover-eligible (started-live) branches so pre-dead orders (#424)
    # neither dilute gradient magnitude nor introduce bias (started_live is fixed at t=0
    # before any policy action; zero CPU-GPU sync).
    sl = ep.get("started_live")
    if sl is not None:
        denom_ng = sl.to(device=adv.device, dtype=adv.dtype).sum().clamp_min(1.0)
    else:
        denom_ng = float(ng)
    if hold == 1:
        return -(noise * ok) * adv[..., None] / (sigma * denom_ng * t)

    m = ok.shape[-1]
    n_blocks = (t + hold - 1) // hold
    pad = n_blocks * hold - t
    if pad > 0:
        ok_pad = torch.cat((ok, ok.new_zeros(ng, pad, m)), dim=1)
    else:
        ok_pad = ok
    block_ok = ok_pad.view(ng, n_blocks, hold, m).amax(dim=2)
    start_coeff = -(noise[:, ::hold] * block_ok) * adv[:, ::hold, None] / (sigma * denom_ng * t)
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
) -> torch.Tensor:
    """Single-segment replay forward used by `shared_update` (compatible with `torch.compile`)."""
    return net.act(net.context(h, dt, p, old), fast)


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
) -> torch.Tensor:
    """Standard chunked replay policy gradient at the exact behavior weights (no PPO epochs)."""
    cfg = net.cfg
    fn = model_fn or net
    scores = ep["scores"]
    ng, t = scores.shape[:2]
    w, s = cfg.window, cfg.refresh
    if t % s != 0 or micro < 1:
        raise ValueError("training steps must be a multiple of refresh and micro >= 1")
    raw = ep["tape"]
    c = ep["prior"].shape[1]
    dev = scores.device
    amp_on = bool(amp and _device_type(dev) == "cuda")
    adv = advantages(ep, cvar_q=cvar_q, cvar_coef=cvar_coef)
    # Score wrt latent Gaussian mean is eps/sigma. Tanh, deadband, interlocks, quantization and
    # trips are part of the environment mapping. Never evaluate density at a clipped valve position.
    coeff = _score_coeff(ep, adv)
    hold = int(ep.get("noise_hold", 1))
    n_seg = t // s
    if hold == 1 or hold <= s:
        indices = torch.arange(ng * n_seg, device=dev)
    else:
        seg_ids = torch.tensor(
            [seg for seg in range(n_seg) if ((seg * s + hold - 1) // hold) * hold < (seg + 1) * s],
            device=dev,
            dtype=torch.long,
        )
        traj_ids = torch.arange(ng, device=dev, dtype=torch.long)
        indices = (traj_ids[:, None] * n_seg + seg_ids[None, :]).reshape(-1)
    context_ix = torch.arange(w + 1, device=dev)
    f_ix = torch.arange(-cfg.fast, 1, device=dev)
    s_ix = torch.arange(s, device=dev)
    err = scores.new_zeros(())
    opt.zero_grad(set_to_none=True)
    archive = ep["archive"]

    for ids in indices.split(micro):
        i = ids // n_seg
        start = (ids % n_seg) * s
        h = raw[i[:, None], start[:, None] + context_ix]
        ticks = start[:, None] + s_ix
        suffix = raw[i[:, None, None], ticks[:, :, None] + w + f_ix]
        ep_spec = ep["spec"]
        spec = ep_spec[i[:, None], ticks] if ep_spec.ndim == 4 else ep_spec[i][:, None].expand(-1, s, -1, -1)
        fast = fast_inputs(suffix.flatten(0, 1), spec.flatten(0, 1), c).view(len(i), s, raw.shape[2], -1)
        with amp_mode(amp_on, dev):
            mu = fn(h, ep["dt"][i], ep["prior"][i], fast, None if archive is None else archive[i])
        diff = mu - ep["mu"][i[:, None], ticks]
        if hold == 1:
            err = torch.maximum(err, diff.detach().abs().amax())
        else:
            start_mask = (ticks % hold) == 0
            err = torch.maximum(err, (diff.detach().abs() * start_mask[..., None]).amax())
        loss = (diff * coeff[i[:, None], ticks]).sum()
        loss.backward()

    thresh = 0.045 if amp_on else 0.0005
    if not torch.isfinite(err).item() or float(err) > thresh:
        opt.zero_grad(set_to_none=True)
        raise RuntimeError(f"rollout/replay divergence {float(err):.6g}; weights not updated")
    try:
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), clip, error_if_nonfinite=True)
    except Exception:
        opt.zero_grad(set_to_none=True)
        raise
    opt.step()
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
) -> torch.Tensor:
    """Single-VJP shared-archive policy gradient; mathematically identical to `update`.

    Encodes each base plant's archive ONCE into `anchor`, accumulates micro-batch gradients onto
    an FP32 detached leaf `leaf`, then executes a single VJP `anchor.backward(leaf.grad.to(anchor.dtype))`.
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
        )

    fn = model_fn or segment
    cfg = net.cfg
    scores = ep["scores"]
    ng, t = scores.shape[:2]
    s, w, g = cfg.refresh, cfg.window, int(ep["groups"])
    if t % s != 0 or ng % g != 0 or float(ep["sigma"]) <= 0.0 or micro < 1:
        raise ValueError("invalid training dimensions for shared_update")

    c = ep["prior"].shape[1]
    dev = scores.device
    amp_on = bool(amp and _device_type(dev) == "cuda")
    adv = advantages(ep, cvar_q=cvar_q, cvar_coef=cvar_coef)
    coeff = _score_coeff(ep, adv)
    hold = int(ep.get("noise_hold", 1))

    # Sibling groups are forks of a single exogenous prefix, contiguous in memory.
    opt.zero_grad(set_to_none=True)
    with amp_mode(amp_on, dev):
        anchor = net.archive_edges(archive[::g], ep["dt"][::g], ep["prior"][::g])

    # Accumulate across micro-batches in FP32, then pass back in activation dtype.
    leaf = anchor.detach().float().requires_grad_(True)

    n_seg = t // s
    if hold == 1 or hold <= s:
        idx = torch.arange(ng * n_seg, device=dev)
    else:
        seg_ids = torch.tensor(
            [seg for seg in range(n_seg) if ((seg * s + hold - 1) // hold) * hold < (seg + 1) * s],
            device=dev,
            dtype=torch.long,
        )
        traj_ids = torch.arange(ng, device=dev, dtype=torch.long)
        idx = (traj_ids[:, None] * n_seg + seg_ids[None, :]).reshape(-1)
    w_ix = torch.arange(w + 1, device=dev)
    f_ix = torch.arange(-cfg.fast, 1, device=dev)
    s_ix = torch.arange(s, device=dev)
    tape = ep["tape"]
    err = scores.new_zeros(())

    for part in idx.split(micro):
        i = part // n_seg
        start = (part % n_seg) * s
        ticks = start[:, None] + s_ix
        h = tape[i[:, None], start[:, None] + w_ix]
        inputs = tape[i[:, None, None], ticks[:, :, None] + w + f_ix]
        ep_spec = ep["spec"]
        spec = ep_spec[i[:, None], ticks] if ep_spec.ndim == 4 else ep_spec[i][:, None].expand(-1, s, -1, -1)
        fast = fast_inputs(inputs.flatten(0, 1), spec.flatten(0, 1), c).view(len(i), s, tape.shape[2], -1)
        with amp_mode(amp_on, dev):
            mu = fn(net, h, ep["dt"][i], ep["prior"][i], fast, leaf[i // g].to(anchor.dtype))
        diff = mu - ep["mu"][i[:, None], ticks]
        if hold == 1:
            err = torch.maximum(err, diff.detach().abs().amax())
        else:
            start_mask = (ticks % hold) == 0
            err = torch.maximum(err, (diff.detach().abs() * start_mask[..., None]).amax())
        (diff * coeff[i[:, None], ticks]).sum().backward()

    if leaf.grad is None:
        opt.zero_grad(set_to_none=True)
        raise RuntimeError("archive graph disconnected")
    anchor.backward(leaf.grad.to(anchor.dtype))

    thresh = 0.045 if amp_on else 0.0005
    if not torch.isfinite(err).item() or float(err) > thresh:
        opt.zero_grad(set_to_none=True)
        raise RuntimeError(f"rollout/replay divergence {float(err):.6g}; weights not updated")
    try:
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), clip, error_if_nonfinite=True)
    except Exception:
        opt.zero_grad(set_to_none=True)
        raise
    opt.step()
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
