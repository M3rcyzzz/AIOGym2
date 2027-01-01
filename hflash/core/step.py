"""Public functional stepping API for hflash (`reset`, `resume`, `observe`, `step`, `step_pure`)."""
from __future__ import annotations

from dataclasses import fields
from typing import Literal, Optional, Union

import torch

from hflash.core.limits import command_bounds
from hflash.core.linear_kernel import compute_phi, compute_y_true, step_linear, valve_flow_inv
from hflash.core.rng import _SALT_UNI, rand_stateless, step_noise_stateless
from hflash.core.types import ProcessBatch, SimState, StepOut
from hflash.protocol.obs import DEFAULT_OBS_VERSION, Obs, build_obs, get_obs_profile, unpermute_action


@torch.no_grad()
def reset(
    batch: ProcessBatch,
    *,
    calm: bool = False,
    cold_start_prev_u: Literal["equilibrium", "current"] = "equilibrium",
    cold_start_held_sample: Literal["noiseless", "observed"] = "noiseless",
    cold_start_quantize: bool = False,
) -> SimState:
    """Create initial `SimState` at decision 0 using stateless PRNG (strictly reproducible).

    Args:
        batch: Process batch to initialize.
        calm: If True, initialize measured `y` noise-free (`y = yt`).
        cold_start_prev_u: Semantics for tick-0 `prev_u` (published as `mv_prev_pos`):
            - ``"equilibrium"`` (default, legacy H5 / Bench v2 bit-exact): initializes
              ``prev_u = (batch.start["un"] * batch.c["mvm"]).clone()``, the pre-perturbation
              steady-state command from `prior.build`. Preserves bit-exact locked benchmark
              scores, though on displaced cold starts ``mv_pos - mv_prev_pos`` reflects the
              initial synthetic displacement (which can exceed 1x nominal slew) and exposes
              ``batch.start["un"]`` at ``k = 0``.
            - ``"current"``: initializes ``prev_u = (batch.start["u"] * batch.c["mvm"]).clone()``
              so at ``k = 0`` ``mv_prev_pos == mv_pos`` (zero synthetic pre-handover jump, 0 MVs
              exceeding 1x nominal slew, and zero steady-state ``batch.start["un"]`` leakage into
              tick-0 public obs). For ``k >= 1``, ``prev_u`` reflects actual executed transitions.
        cold_start_held_sample: Semantics for initial analyzer hold/pending buffers (`held`, `pend`)
            on slow-sampled analyzer rows (`c["an_T"] > 0`) (#739):
            - ``"noiseless"`` (default, legacy H5 / Bench v2 bit-exact): initializes
              ``held = yt.clone()`` and ``pend = yt.clone()`` (noise-free true start value).
              Preserves 100% bit-exact locked benchmark trajectories, though when ``calm=False``
              and ``c["nw"] > 0``, the first un-refreshed tick after reset jumps from the noisy
              tick-0 public reading ``y0 = yt + noise`` to noiseless ``yt`` while ``cv_age`` rises.
            - ``"observed"``: initializes both ``held = y.clone()`` and ``pend = y.clone()`` from
              the tick-0 public reading ``y`` (``yt + noise`` when ``calm=False``, ``yt`` when
              ``calm=True``, quantized when ``cold_start_quantize=True``). Exact cold-start analyzer
              timeline for a row with period ``T = an_T`` and first scheduled tick
              ``t_1 in {1, ..., T}`` where ``(t_1 + an_ph) % T == 0``:
              (1) for ``1 <= t < t_1``, ``held`` stays ``y0`` bit-for-bit as ``age`` increments
              ``1 .. t_1 - 1``; (2) at ``t = t_1``, the pre-handover pending sample (``pend = y0``)
              publishes into ``held`` (preserving bit-exact continuity with ``y0`` while ``age``
              steps up from ``t_1 - 1`` to ``T``, which ``_fresh_mask`` still classifies as
              un-refreshed), and the first post-reset process sample ``ym(t_1)`` (with sensor lag,
              white/colored noise, and quantization) enters ``pend``; (3) for ``t_1 < t < t_1 + T``,
              ``held`` remains ``y0`` while ``age`` increments ``T + 1 .. 2T - 1``; (4) at
              ``t_2 = t_1 + T`` (after one full ``T``-tick lab delay), ``ym(t_1)`` publishes into
              ``held``, ``age`` drops back to ``T`` (first ``_fresh_mask == True`` tick), and all
              subsequent analyzer states match ``"noiseless"`` bit-for-bit for identical actions.
              Modeled spikes, bad-quality outages, freeze, drift, and dropouts remain unaffected.
        cold_start_quantize: Whether to apply sensor quantization (`c["quant"]`) to the tick-0
            public CV reading `y` in `reset()` (#802):
            - ``False`` (default, legacy H5 / Bench v2 / `dev_diag_720` bit-exact): leaves tick-0
              `y` unquantized, preserving 100% bit-exact locked benchmark references.
            - ``True``: applies the same `torch.where(q > 0, torch.round(y / q.clamp_min(1e-9)) * q, y)`
              rounding used by `step_linear` at ticks ``k >= 1`` (for both ``calm=False`` and
              ``calm=True``) before initializing ``y``, ``prev_y``, ``last``, and (when
              ``cold_start_held_sample="observed"``) ``held``/``pend``. True process state ``yt``
              and sensor-lagged state ``ys`` remain unquantized.
    """
    if cold_start_prev_u not in ("equilibrium", "current"):
        raise ValueError(
            f"Unsupported cold_start_prev_u={cold_start_prev_u!r}; expected 'equilibrium' or 'current'"
        )
    if cold_start_held_sample not in ("noiseless", "observed"):
        raise ValueError(
            f"Unsupported cold_start_held_sample={cold_start_held_sample!r}; expected 'noiseless' or 'observed'"
        )
    if not isinstance(cold_start_quantize, bool):
        raise ValueError(
            f"Unsupported cold_start_quantize={cold_start_quantize!r}; expected a bool"
        )
    ncv, nmv, nd, nq, ndq, nu = batch.dims
    c, s, n, dev, f, dmax = batch.c, batch.start, batch.n, batch.device, batch.dtype, batch.dmax
    s0 = torch.full((n,), batch.s0, dtype=torch.long, device=dev)
    P = batch.params(s0)
    t0 = batch.task(s0)
    w = torch.cat((s["ue"], P["dlev"]), dim=1) if ndq > 0 else s["ue"]
    bias = P["bias"] if "bias" in P else c["bias"]
    fast = (P["K"] * w[:, None, :]).sum(dim=-1) + bias
    ig = c["integ"] > 0
    rest = torch.where(ig, -c["lam"] * (s["v"] - c["vc"]), fast)
    d0 = P["dlev"] if ndq > 0 else torch.zeros(n, 0, dtype=f, device=dev)
    yt = compute_y_true(s["v"], P, d0, c, nd=nd, use_non_monotone=batch._has_non_monotone)

    if calm:
        y = yt.clone()
    else:
        z, _ = step_noise_stateless(
            batch.seed, -1, n, batch.nnorm, batch.nuni, device=dev, dtype=f, row_key=batch._rng_row_key
        )
        y = yt + c["nw"] * z[:, ndq : ndq + ncv]
    if cold_start_quantize:
        q = c["quant"]
        y = torch.where(q > 0, torch.round(y / q.clamp_min(1e-9)) * q, y)

    tgt = t0["tgt"]
    zc = torch.zeros(n, ncv, dtype=f, device=dev)
    phi0 = compute_phi(s["un"], d0, c, nd=nd)
    dead0 = (P["dead"] / phi0[:, None, None]).round().clamp(0, dmax).long()
    mx0 = s["mx"] if "mx" in s else torch.zeros(n, 1, dtype=f, device=dev)
    alo0, ahi0 = batch.allowance_from_task(s0, t0, 0)

    prev_u_src = s["un"] if cold_start_prev_u == "equilibrium" else s["u"]
    held_src = yt if cold_start_held_sample == "noiseless" else y
    st = SimState(
        u=s["u"].clone(),
        prev_u=(prev_u_src * c["mvm"]).clone(),
        ua=s["un"].clone(),
        xv=s["un"].clone(),
        prev_xv=s["un"].clone(),
        buf=w[:, None, :].expand(n, dmax + 1, nu).contiguous(),
        sr=w[:, None, :, None].expand(n, ncv, nu, 2).contiguous(),
        si=torch.zeros(n, ncv, nu, 2, dtype=f, device=dev),
        l1=rest.clone(),
        l2=rest.clone(),
        v=s["v"].clone(),
        fl=rest.clone(),
        mx=mx0.clone(),
        ou=torch.zeros(n, ndq, dtype=f, device=dev),
        d=d0.clone(),
        odr=zc.clone(),
        od=zc.clone(),
        ys=yt.clone(),
        cn=zc.clone(),
        held=held_src.clone(),
        pend=held_src.clone(),
        age=zc.clone(),
        bad=zc.clone(),
        dropped=torch.zeros(n, ncv, dtype=torch.bool, device=dev),
        last=y.clone(),
        y=y.clone(),
        prev_y=y.clone(),
        yt=yt.clone(),
        target=tgt.clone(),
        last_target=tgt.clone(),
        thist=tgt[:, None, :].expand(n, dmax + 1, ncv).contiguous(),
        rhist=t0["rtgt"][:, None, :].expand(n, dmax + 1, ncv).contiguous(),
        alo=alo0[:, None, :].expand(n, dmax + 1, ncv).contiguous(),
        ahi=ahi0[:, None, :].expand(n, dmax + 1, ncv).contiguous(),
        lo=t0["lo"][:, None, :].expand(n, dmax + 1, ncv).contiguous(),
        hi=t0["hi"][:, None, :].expand(n, dmax + 1, ncv).contiguous(),
        fail=torch.zeros(n, dtype=torch.bool, device=dev),
        tripped=torch.zeros(n, dtype=torch.bool, device=dev),
        phi=phi0,
        dead_steps=dead0,
        phi_hist=phi0[:, None].expand(n, dmax + 1).contiguous(),
        mv_sat=torch.zeros(n, nmv, dtype=f, device=dev),
    )
    if batch.wiring_spec is not None:
        from hflash.wiring import init_wiring_state

        st = st.replace(wiring_state=init_wiring_state(batch, st))
    return st


@torch.no_grad()
def resume(
    batch: ProcessBatch,
    state: SimState,
    *,
    calm: bool = False,
    cold_start_prev_u: Literal["equilibrium", "current"] = "equilibrium",
    cold_start_held_sample: Literal["noiseless", "observed"] = "noiseless",
    cold_start_quantize: bool = False,
) -> SimState:
    """Carry a previous window's ending state into a continuation `ProcessBatch`.

    Cleanly resets any episode that previously failed or tripped (forwarding `cold_start_prev_u`,
    `cold_start_held_sample`, and `cold_start_quantize`).
    """
    if cold_start_prev_u not in ("equilibrium", "current"):
        raise ValueError(
            f"Unsupported cold_start_prev_u={cold_start_prev_u!r}; expected 'equilibrium' or 'current'"
        )
    if cold_start_held_sample not in ("noiseless", "observed"):
        raise ValueError(
            f"Unsupported cold_start_held_sample={cold_start_held_sample!r}; expected 'noiseless' or 'observed'"
        )
    if not isinstance(cold_start_quantize, bool):
        raise ValueError(
            f"Unsupported cold_start_quantize={cold_start_quantize!r}; expected a bool"
        )
    st = state.clone()
    f = st.fail | st.tripped
    if bool(f.any()):
        rest = reset(
            batch,
            calm=calm,
            cold_start_prev_u=cold_start_prev_u,
            cold_start_held_sample=cold_start_held_sample,
            cold_start_quantize=cold_start_quantize,
        )
        merged = {}
        for fld in fields(st):
            field_name = fld.name
            v_cur = getattr(st, field_name)
            v_rst = getattr(rest, field_name)
            if v_cur is None or v_rst is None:
                merged[field_name] = v_rst if v_cur is None else v_cur
                continue
            mv = f.to(v_cur.device).view(-1, *([1] * (v_cur.ndim - 1)))
            merged[field_name] = torch.where(mv, v_rst, v_cur)
        ws_merged = st.wiring_state
        if st.wiring_state is not None and rest.wiring_state is not None:
            from hflash.wiring import WiringSimState

            ws_merged = WiringSimState.where(f, rest.wiring_state, st.wiring_state)
        elif rest.wiring_state is not None:
            ws_merged = rest.wiring_state
        st = SimState(**merged, wiring_state=ws_merged)
    return st


def _apply_phys_map_to_obs(obs: Obs, batch: ProcessBatch) -> Obs:
    """Apply mechanistic `batch.meta['phys_map']` affine engineering units to a `physical` `Obs`."""
    pm = batch.meta.get("phys_map")
    if pm is None:
        return obs
    cv_off_raw = pm["cv_offset"].to(device=batch.device, dtype=obs["cv_value"].dtype)
    cv_sc_raw = pm["cv_scale"].to(device=batch.device, dtype=obs["cv_value"].dtype)
    mv_off_raw = pm["mv_offset"].to(device=batch.device, dtype=obs["mv_pos"].dtype)
    mv_sc_raw = pm["mv_scale"].to(device=batch.device, dtype=obs["mv_pos"].dtype)

    # For wired outer_pi_sp + sp_readback channels, readback values are in normalized inner-PV coordinates;
    # apply the exact same inner-PV affine map to BOTH mv_achieved and mv_prev_achieved (while masked/direct
    # channels continue using mv_offset / mv_scale identically).
    rb_off_raw = mv_off_raw
    rb_sc_raw = mv_sc_raw
    wspec = getattr(batch, "wiring_spec", None)
    if wspec is not None and batch.ncv > 0:
        from hflash.wiring import READBACK_SP_READBACK, ROLE_OUTER_PI_SP

        role_id = wspec.role_id.to(device=batch.device)
        rb_src_id = wspec.readback_source_id.to(device=batch.device)
        pv_idx = wspec.inner_pv_idx.to(device=batch.device)
        is_outer_sp_rb = (role_id == ROLE_OUTER_PI_SP) & (rb_src_id == READBACK_SP_READBACK) & (pv_idx >= 0)
        pv_idx_safe = pv_idx.clamp(0, batch.ncv - 1)
        pv_off_mv = torch.gather(cv_off_raw.to(mv_off_raw.dtype), 1, pv_idx_safe)
        pv_sc_mv = torch.gather(cv_sc_raw.to(mv_sc_raw.dtype), 1, pv_idx_safe)
        rb_off_raw = torch.where(is_outer_sp_rb, pv_off_mv, mv_off_raw)
        rb_sc_raw = torch.where(is_outer_sp_rb, pv_sc_mv, mv_sc_raw)

    cv_off, cv_sc = cv_off_raw, cv_sc_raw
    mv_off, mv_sc = mv_off_raw, mv_sc_raw
    rb_off, rb_sc = rb_off_raw, rb_sc_raw
    if batch.row_perm is not None:
        rperm = batch.row_perm.to(device=batch.device, dtype=torch.long)
        if rperm.ndim == 1:
            cv_off = cv_off.index_select(1, rperm)
            cv_sc = cv_sc.index_select(1, rperm)
        else:
            cv_off = torch.gather(cv_off, 1, rperm)
            cv_sc = torch.gather(cv_sc, 1, rperm)
    if batch.mv_perm is not None:
        mperm = batch.mv_perm.to(device=batch.device, dtype=torch.long)
        if mperm.ndim == 1:
            mv_off = mv_off.index_select(1, mperm)
            mv_sc = mv_sc.index_select(1, mperm)
            rb_off = rb_off.index_select(1, mperm)
            rb_sc = rb_sc.index_select(1, mperm)
        else:
            mv_off = torch.gather(mv_off, 1, mperm)
            mv_sc = torch.gather(mv_sc, 1, mperm)
            rb_off = torch.gather(rb_off, 1, mperm)
            rb_sc = torch.gather(rb_sc, 1, mperm)

    out = dict(obs)
    cm = obs["cv_mask"]
    known = obs["cv_known"] > 0
    out["cv_value"] = torch.where(known, cv_off + obs["cv_value"] * cv_sc, 0.0) * cm
    out["cv_prev"] = torch.where(known, cv_off + obs["cv_prev"] * cv_sc, 0.0) * cm
    out["cv_target"] = (cv_off + obs["cv_target"] * cv_sc) * cm
    out["cv_prev_target"] = (cv_off + obs["cv_prev_target"] * cv_sc) * cm
    out["cv_lo"] = (cv_off + obs["cv_lo"] * cv_sc) * cm
    out["cv_hi"] = (cv_off + obs["cv_hi"] * cv_sc) * cm
    out["cv_band"] = (obs["cv_band"] * cv_sc) * cm
    out["cv_tol"] = (obs["cv_tol"] * cv_sc) * cm

    mm = obs["mv_mask"]
    out["mv_pos"] = (mv_off + obs["mv_pos"] * mv_sc) * mm
    out["mv_prev_pos"] = (mv_off + obs["mv_prev_pos"] * mv_sc) * mm
    out["mv_lo"] = (mv_off + obs["mv_lo"] * mv_sc) * mm
    out["mv_hi"] = (mv_off + obs["mv_hi"] * mv_sc) * mm
    out["mv_slew"] = (obs["mv_slew"] * mv_sc) * mm
    if "mv_slew_nom" in obs and obs["mv_slew_nom"] is not None:
        out["mv_slew_nom"] = (obs["mv_slew_nom"] * mv_sc) * mm
    if "mv_prev_slew_nom" in obs and obs["mv_prev_slew_nom"] is not None:
        out["mv_prev_slew_nom"] = (obs["mv_prev_slew_nom"] * mv_sc) * mm
    if "mv_achieved" in obs and obs["mv_achieved"] is not None:
        if wspec is not None and "mv_ach_known" in obs and obs["mv_ach_known"] is not None:
            ach_k = obs["mv_ach_known"] > 0.5
            eff_off = torch.where(ach_k, rb_off, mv_off)
            eff_sc = torch.where(ach_k, rb_sc, mv_sc)
            out["mv_achieved"] = (eff_off + obs["mv_achieved"] * eff_sc) * mm
        else:
            out["mv_achieved"] = (mv_off + obs["mv_achieved"] * mv_sc) * mm
    if "mv_prev_achieved" in obs and obs["mv_prev_achieved"] is not None:
        if wspec is not None and "mv_prev_ach_known" in obs and obs["mv_prev_ach_known"] is not None:
            pach_k = obs["mv_prev_ach_known"] > 0.5
            peff_off = torch.where(pach_k, rb_off, mv_off)
            peff_sc = torch.where(pach_k, rb_sc, mv_sc)
            out["mv_prev_achieved"] = (peff_off + obs["mv_prev_achieved"] * peff_sc) * mm
        else:
            out["mv_prev_achieved"] = (mv_off + obs["mv_prev_achieved"] * mv_sc) * mm
    return out  # type: ignore[return-value]


def _compute_independent_c_readback(
    batch: ProcessBatch,
    state: SimState,
    k: int,
    *,
    readback_mask: Optional[torch.Tensor] = None,
    mask_readback: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-tensor decoupled readback from `batch.c['rb_mode']` (zero `.item()` / `.nonzero()`, independent of `CapSpec`)."""
    c = batch.c
    dev = state.u.device
    dt = state.u.dtype
    n, nmv = batch.n, batch.nmv
    mvm_b = c["mvm"].to(dev) > 0
    rb_mode = c["rb_mode"].to(device=dev, dtype=torch.long)
    rb_delay = (
        c["rb_delay"].to(device=dev, dtype=torch.long)
        if "rb_delay" in c
        else torch.full((n, nmv), 2, dtype=torch.long, device=dev)
    )
    un0 = batch.start["un"].to(device=dev, dtype=dt)
    pxv = state.prev_xv.to(dev, dt) if state.prev_xv is not None else state.xv.to(dev, dt)
    xv = state.xv.to(dev, dt)

    is_none = rb_mode == 1
    is_stale = rb_mode == 2
    is_delayed = rb_mode == 3

    # Delayed readback: lag=1 -> exact prev_xv; lag>=2 -> inverted buffer or handover un0 before buffer fills
    lag_eff = rb_delay.clamp(1, max(batch.dmax, 1))
    if int(k) <= 0:
        del_val = xv
        prev_del_val = un0
        del_age = torch.zeros((n, nmv), dtype=torch.long, device=dev)
    else:
        buf_mv = state.buf[:, :, :nmv].to(dev, dt)
        P_k = batch.params(batch.seg_at(k), k)
        gam_k = P_k["gam"].to(dev, dt)
        idx_cur = (lag_eff - 1).clamp(0, batch.dmax)
        q_del = torch.gather(buf_mv, 1, idx_cur[:, None, :])[:, 0, :]
        xv_del_buf = valve_flow_inv(q_del.clamp(0.0, 1.0), gam_k).clamp(0.0, 1.0)
        del_ready = int(k) >= lag_eff
        del_val = torch.where(lag_eff == 1, pxv, torch.where(del_ready, xv_del_buf, un0))

        idx_prev = lag_eff.clamp(0, batch.dmax)
        q_pdel = torch.gather(buf_mv, 1, idx_prev[:, None, :])[:, 0, :]
        xv_pdel_buf = valve_flow_inv(q_pdel.clamp(0.0, 1.0), gam_k).clamp(0.0, 1.0)
        prev_ready = (int(k) - 1) >= lag_eff
        prev_del_val = torch.where(prev_ready, xv_pdel_buf, un0)
        del_age = torch.minimum(lag_eff, torch.full_like(lag_eff, int(k)))

    curr_val = torch.where(
        is_none,
        state.u,
        torch.where(is_stale, un0, torch.where(is_delayed, del_val, xv)),
    )
    prev_val = torch.where(
        is_none,
        state.prev_u,
        torch.where(is_stale, un0, torch.where(is_delayed, prev_del_val, pxv)),
    )
    curr_valid = (~is_none) & mvm_b
    prev_valid = curr_valid if int(k) > 0 else torch.zeros_like(curr_valid)
    curr_age = torch.where(
        is_none,
        0,
        torch.where(is_stale, int(k) + 1, torch.where(is_delayed, del_age, 0)),
    )
    curr_age = torch.where(curr_valid, curr_age, 0)

    if mask_readback:
        curr_valid = torch.zeros_like(curr_valid)
        prev_valid = torch.zeros_like(prev_valid)
        curr_val = state.u
        prev_val = state.prev_u
        curr_age = torch.zeros_like(curr_age)
    elif readback_mask is not None:
        rm = torch.as_tensor(readback_mask, dtype=torch.bool, device=dev)
        if rm.ndim == 0:
            rm = rm.expand(n, nmv)
        elif rm.ndim == 1:
            rm = rm[None, :].expand(n, nmv) if rm.shape[0] == nmv else rm[:, None].expand(n, nmv)
        curr_valid = curr_valid & (~rm)
        prev_valid = prev_valid & (~rm)
        curr_val = torch.where(rm, state.u, curr_val)
        prev_val = torch.where(rm, state.prev_u, prev_val)
        curr_age = torch.where(rm, 0, curr_age)

    return curr_val, curr_valid, prev_val, prev_valid, curr_age


_OBS_TASK_SUBSET_BASE: tuple[str, ...] = ("ulo", "uhi", "plo", "phi", "scale", "cvw", "zonw")
_OBS_TASK_SUBSET_BOUNDS: tuple[str, ...] = ("ulo", "uhi", "plo", "phi", "scale", "cvw", "zonw", "lo_active", "hi_active", "lo", "hi")


@torch.no_grad()
def observe(
    batch: ProcessBatch,
    state: SimState,
    k: int,
    units: Literal["normalized", "physical"] = "normalized",
    unpaired: bool = False,
    *,
    apply_phys_map: bool = True,
    obs_version: Literal["v1", "v2", "v3"] = DEFAULT_OBS_VERSION,
    readback_mask: Optional[torch.Tensor] = None,
    mask_readback: bool = False,
    include_wiring_role: bool = False,
    include_cv_limit_semantics: bool = False,
    include_wp_dir_prior: bool = False,
) -> Obs:
    """Construct the semantic public observation `Obs` at decision `k`.

    Locks returned keys strictly to `obs_version` (`'v1'` 26 keys, `'v2'` 28 keys with
    `cv_lo_active`/`cv_hi_active`, `'v3'` 34 keys adding fixed actuator-feedback and
    limit-conflict slots with explicit validity masks) so observation schema never varies
    across peers, resets, permutations, or constraint-activation ticks (#520).

    Policy-visible wiring role contract (#735):
      - Default `include_wiring_role=False`: omits `"wiring_role_id"` to preserve bit-exact
        default schemas (34 unwired / 58 wired `v3` keys) and frozen benchmark references.
      - Opt-in `include_wiring_role=True`: adds `"wiring_role_id"` (`(B, nmv)` `int64` tensor
        in **public MV slot order**), masked strictly through
        `batch.wiring_spec.policy_visible_role_id()` (returning `ROLE_UNKNOWN` wherever
        `expose_role_to_policy` is `False` or `batch.wiring_spec is None`). Matches
        `hflash.wiring.observe_wired(...)["wiring_role_id"]` bit-for-bit on wired batches
        and NEVER leaks raw `wiring_spec`, unmasked roles, internal PID parameters, or
        hidden simulation state.

    CV limit semantics contract (#742):
      - Default `include_cv_limit_semantics=False`: omits `"cv_lo_is_process_limit"` and
        `"cv_hi_is_process_limit"` to preserve bit-exact default schemas and legacy
        `cv_lo_active` / `cv_hi_active` behavior (which stays `1.0` on tracked CVs even when
        `cv_lo` / `cv_hi` only represent a display range).
      - Opt-in `include_cv_limit_semantics=True`: adds two unitless `0.0 / 1.0` masks of
        shape `(B, ncv)` in **public CV slot order** (permuted via `row_perm`, masked to
        `0.0` where `cv_mask <= 0.5`, and left untouched by physical/affine unit transforms):
          * `"cv_lo_is_process_limit"`: `1.0` iff the current tick `k`'s lower bound on that
            process CV (`cv_is_tracked > 0.5` or `cv_is_zone > 0.5`) is a real operator-
            declared hard process limit (`isfinite(t["lo"]) & (t["lo"] > -5e5)`, matching
            `linear_kernel.py`'s `viol` enforcement threshold); `0.0` otherwise.
          * `"cv_hi_is_process_limit"`: `1.0` iff the current tick `k`'s upper bound on that
            process CV is a real operator-declared hard process limit
            (`isfinite(t["hi"]) & (t["hi"] < 5e5)`); `0.0` otherwise.
      - Interpretation of `cv_lo` / `cv_hi` alongside these masks:
          * When `cv_lo_is_process_limit == 1.0` (resp. `cv_hi_is_process_limit == 1.0`),
            `cv_lo` (resp. `cv_hi`) carries the real hard process limit (for bounded zone CVs
            and for tracked CVs built with `preserve_track_limits=True`), enforced by `viol`.
          * When `cv_lo_is_process_limit == 0.0` (resp. `cv_hi_is_process_limit == 0.0`),
            `cv_lo` (resp. `cv_hi`) carries only a display range (or DV/masked slot range)
            and is NOT enforced as a hard constraint by `viol`.
      - Strictly causal at tick `k` (derived solely from active task `t = batch.task(seg_at(k), k)`):
        NEVER leaks future work orders, hidden `SimState.lo`/`SimState.hi`, or `rtgt`/`rhist`.

    Work-order target semantics (#727):
      - `cv_target` always publishes the literal work-order setpoint `state.target`
        together with `cv_is_tracked` (`c["trk"]`) and `cv_priority` (`t["cvw"]`).
      - Hidden resting economic-push rows (`c["rst"] > 0`) are graded in the official
        H5 physical loss `J` (`StepOut.erc`) against their delayed feasible steady-state
        reference `state.rhist` rather than literal `cv_target`. Neither `c["rst"]` nor
        `state.rhist`/`rtgt` is ever exposed in `Obs` (preserving zero-leakage conformance
        Gates 3 & 7); external auditors evaluating public-only controllers can inspect both metrics
        side by side via `hflash.bench.audit.compute_public_work_order_audit` or
        `RolloutResult.work_order_audit`.

    Write-point direction prior disclosure contract:
      - Default `include_wp_dir_prior=False`: omits `"mv_wp_dir_known"` and
        `"mv_wp_dir_provenance"` to preserve 100% bit-exact locked schemas (`OBS_KEYS_V1/V2/V3`
        and existing frozen WorkOrder `controller_view_id` fingerprints).
      - Opt-in `include_wp_dir_prior=True`: adds public-MV-ordered `"mv_wp_dir_known"`
        (`(B, nmv)` float in `{0.0, 1.0}`, `1.0` iff active, not `unpaired`, write-point prior
        verified, and `abs(gain_sign) > 0.5`) and `"mv_wp_dir_provenance"` (`(B, nmv)` `int64`
        using `PRIOR_PROV_*` IDs, strictly masking hidden roles via
        `PRIOR_PROV_CERTIFIED_ROLE_HIDDEN` / `PRIOR_PROV_UNKNOWN` when `expose_role_to_policy=False`).
    """
    profile = get_obs_profile(obs_version)
    c = batch.c
    need_bound_keys = profile.supports("bound_active") or include_cv_limit_semantics
    seg_k = batch.seg_at(k)
    t = batch.task(seg_k, k, subset=_OBS_TASK_SUBSET_BOUNDS if need_bound_keys else _OBS_TASK_SUBSET_BASE)
    rowm = c["rowm"] * (1.0 - c["dvr"]) if batch.blind else c["rowm"]
    known = ((state.bad <= 0) & (~state.dropped)).to(state.y.dtype)
    age = torch.where(c["an_T"] > 0, state.age, 0.0)
    u_lo_pub = t["ulo"]
    u_hi_pub = t["uhi"]
    mv_ach_pub: Optional[torch.Tensor] = None
    mv_prev_ach_pub: Optional[torch.Tensor] = None
    mv_sat_pub: Optional[torch.Tensor] = None
    mv_ach_known_pub: Optional[torch.Tensor] = None
    mv_prev_ach_known_pub: Optional[torch.Tensor] = None
    mv_lim_conflict_pub: Optional[torch.Tensor] = None
    cap = batch.cap
    zero_mv: Optional[torch.Tensor] = None
    if cap is not None:
        cap_on = cap.active_at(k)
        nar = cap_on & cap.narrow_lim[:, None]
        u_lo_pub, u_hi_pub, lim_conflict = command_bounds(u_lo_pub, u_hi_pub, cap, nar, nar)
        if profile.supports("mv_lim_conflict"):
            mv_lim_conflict_pub = (lim_conflict & nar).to(state.u.dtype) * c["mvm"]
    elif profile.supports("mv_lim_conflict"):
        zero_mv = torch.zeros_like(state.u)
        mv_lim_conflict_pub = zero_mv
    has_wired_rb = (
        batch.wiring_spec is not None
        and state.wiring_state is not None
        and getattr(batch.wiring_spec, "readback_spec", None) is not None
    )
    has_indep_c_rb = (batch.wiring_spec is None) and ("rb_mode" in c)
    indep_rb_age_t: Optional[torch.Tensor] = None
    indep_rb_valid_t: Optional[torch.Tensor] = None
    indep_rb_val_t: Optional[torch.Tensor] = None
    wired_rb_pair_cached: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None

    if profile.supports("mv_feedback") or has_wired_rb or has_indep_c_rb:
        if has_wired_rb:
            from hflash.wiring import compute_wired_readback_age_pair, compute_wired_readback_pair

            rb_val, rb_valid, prev_rb_val, prev_rb_valid = compute_wired_readback_pair(
                batch, state, readback_mask=readback_mask, mask_readback=mask_readback
            )
            wired_rb_pair_cached = (rb_val, rb_valid, prev_rb_val, prev_rb_valid)
            curr_age_t, _ = compute_wired_readback_age_pair(
                batch, state, readback_mask=readback_mask, mask_readback=mask_readback
            )
            indep_rb_val_t = rb_val
            indep_rb_valid_t = rb_valid
            indep_rb_age_t = curr_age_t
            if profile.supports("mv_feedback"):
                prev_rb_valid_eff = prev_rb_valid if k > 0 else torch.zeros_like(prev_rb_valid)
                mv_ach_pub = torch.where(rb_valid, rb_val, state.u)
                mv_prev_ach_pub = torch.where(prev_rb_valid_eff, prev_rb_val, state.prev_u)
                if state.mv_sat is not None:
                    live_rb = rb_valid & (curr_age_t == 0)
                    mv_sat_pub = torch.where(live_rb, state.mv_sat, 0.0)
                else:
                    if zero_mv is None:
                        zero_mv = torch.zeros_like(state.u)
                    mv_sat_pub = zero_mv
                mv_ach_known_pub = rb_valid.to(state.u.dtype) * c["mvm"]
                mv_prev_ach_known_pub = prev_rb_valid_eff.to(state.u.dtype) * c["mvm"]
        elif has_indep_c_rb:
            rb_val, rb_valid, prev_rb_val, prev_rb_valid, curr_age_t = _compute_independent_c_readback(
                batch, state, k, readback_mask=readback_mask, mask_readback=mask_readback
            )
            indep_rb_val_t = rb_val
            indep_rb_valid_t = rb_valid
            indep_rb_age_t = curr_age_t
            if profile.supports("mv_feedback"):
                mv_ach_pub = torch.where(rb_valid, rb_val, state.u)
                mv_prev_ach_pub = torch.where(prev_rb_valid, prev_rb_val, state.prev_u)
                if state.mv_sat is not None:
                    live_rb = rb_valid & (curr_age_t == 0)
                    mv_sat_pub = torch.where(live_rb, state.mv_sat, 0.0)
                else:
                    if zero_mv is None:
                        zero_mv = torch.zeros_like(state.u)
                    mv_sat_pub = zero_mv
                mv_ach_known_pub = rb_valid.to(state.u.dtype) * c["mvm"]
                mv_prev_ach_known_pub = prev_rb_valid.to(state.u.dtype) * c["mvm"]
        elif profile.supports("mv_feedback"):
            if cap is not None:
                exp_m = cap.expose_obs[:, None]
                mv_ach_pub = torch.where(exp_m, state.xv, state.u)
                pxv = state.prev_xv if state.prev_xv is not None else state.xv
                mv_prev_ach_pub = torch.where(exp_m, pxv, state.prev_u)
                if state.mv_sat is not None:
                    mv_sat_pub = torch.where(exp_m, state.mv_sat, 0.0)
                else:
                    if zero_mv is None:
                        zero_mv = torch.zeros_like(state.u)
                    mv_sat_pub = zero_mv
                mv_ach_known_pub = exp_m.expand_as(state.u).to(state.u.dtype) * c["mvm"]
                if k > 0:
                    mv_prev_ach_known_pub = mv_ach_known_pub
                else:
                    if zero_mv is None:
                        zero_mv = torch.zeros_like(state.u)
                    mv_prev_ach_known_pub = zero_mv
            else:
                # Fixed schema slots with explicit known=0 masks (uses public commanded `u`/`prev_u`,
                # NEVER hidden `xv`/`mv_sat`, so unexposed units remain 100% peer-independent & leak-free).
                if zero_mv is None:
                    zero_mv = torch.zeros_like(state.u)
                mv_ach_pub = state.u
                mv_prev_ach_pub = state.prev_u
                mv_sat_pub = zero_mv
                mv_ach_known_pub = zero_mv
                mv_prev_ach_known_pub = zero_mv
            if batch.wiring_spec is not None or readback_mask is not None or mask_readback:
                from hflash.wiring import compute_wired_readback_pair

                if batch.wiring_spec is not None and state.wiring_state is not None:
                    rb_val, rb_valid, prev_rb_val, prev_rb_valid = compute_wired_readback_pair(
                        batch, state, readback_mask=readback_mask, mask_readback=mask_readback
                    )
                    wired_rb_pair_cached = (rb_val, rb_valid, prev_rb_val, prev_rb_valid)
                    prev_rb_valid_eff = prev_rb_valid if k > 0 else torch.zeros_like(prev_rb_valid)
                    if cap is None:
                        mv_ach_pub = torch.where(rb_valid, rb_val, state.u)
                        mv_prev_ach_pub = torch.where(prev_rb_valid_eff, prev_rb_val, state.prev_u)
                        mv_ach_known_pub = rb_valid.to(state.u.dtype) * c["mvm"]
                        mv_prev_ach_known_pub = prev_rb_valid_eff.to(state.u.dtype) * c["mvm"]
                    elif mask_readback or readback_mask is not None:
                        mv_ach_pub = torch.where(rb_valid, mv_ach_pub, state.u)
                        mv_prev_ach_pub = torch.where(prev_rb_valid_eff, mv_prev_ach_pub, state.prev_u)
                        mv_sat_pub = torch.where(rb_valid, mv_sat_pub, 0.0)
                        mv_ach_known_pub = mv_ach_known_pub * rb_valid.to(state.u.dtype)
                        mv_prev_ach_known_pub = mv_prev_ach_known_pub * prev_rb_valid_eff.to(state.u.dtype)
                elif mask_readback:
                    if zero_mv is None:
                        zero_mv = torch.zeros_like(state.u)
                    mv_ach_pub = state.u
                    mv_prev_ach_pub = state.prev_u
                    mv_sat_pub = zero_mv
                    mv_ach_known_pub = zero_mv
                    mv_prev_ach_known_pub = zero_mv
                elif readback_mask is not None:
                    rm = torch.as_tensor(readback_mask, dtype=torch.bool, device=state.u.device)
                    if rm.ndim == 0:
                        rm = rm.expand_as(state.u)
                    elif rm.ndim == 1:
                        rm = rm[None, :].expand_as(state.u) if rm.shape[0] == state.u.shape[1] else rm[:, None].expand_as(state.u)
                    mv_ach_pub = torch.where(rm, state.u, mv_ach_pub)
                    mv_prev_ach_pub = torch.where(rm, state.prev_u, mv_prev_ach_pub)
                    mv_sat_pub = torch.where(rm, 0.0, mv_sat_pub)
                    mv_ach_known_pub = torch.where(rm, 0.0, mv_ach_known_pub)
                    mv_prev_ach_known_pub = torch.where(rm, 0.0, mv_prev_ach_known_pub)

    lo_act_pub: Optional[torch.Tensor] = None
    hi_act_pub: Optional[torch.Tensor] = None
    if profile.supports("bound_active"):
        trk_b = c["trk"] > 0
        zon_b = c["zon"] > 0
        lo_act_pub = (
            t["lo_active"]
            if "lo_active" in t
            else (trk_b | (zon_b & (t["lo"] > -5e5))).to(t["lo"].dtype)
        )
        hi_act_pub = (
            t["hi_active"]
            if "hi_active" in t
            else (trk_b | (zon_b & (t["hi"] < 5e5))).to(t["hi"].dtype)
        )
    lo_proc_pub: Optional[torch.Tensor] = None
    hi_proc_pub: Optional[torch.Tensor] = None
    if include_cv_limit_semantics:
        prc_b = (c["trk"] > 0) | (c["zon"] > 0)
        if "prc" in c:
            prc_b = prc_b & (c["prc"] > 0)
        lo_proc_pub = (prc_b & torch.isfinite(t["lo"]) & (t["lo"] > -5e5)).to(t["lo"].dtype)
        hi_proc_pub = (prc_b & torch.isfinite(t["hi"]) & (t["hi"] < 5e5)).to(t["hi"].dtype)
    gain_sign_pub = c["psign"]
    if batch.wiring_spec is not None:
        # Never expose bare-actuator `psign` as a verified write-point direction on uncertified
        # `outer_pi_sp`, `unknown`, or explicitly undisclosed write points (preserve `pairing` link
        # provenance with unknown direction `0.0` unless verified/certified on `CompiledWiring`;
        # bit-exact for unwired, `direct_actuator`, and `built_in_sp` defaults).
        from hflash.wiring import ROLE_OUTER_PI_SP

        wspec = batch.wiring_spec
        dev_gs = gain_sign_pub.device
        r_id = wspec.role_id.to(dev_gs)
        is_outer = r_id == ROLE_OUTER_PI_SP
        wp_known = wspec.write_point_prior_known.to(dev_gs)
        cert_sgn = wspec.certified_gain_sign.to(device=dev_gs, dtype=gain_sign_pub.dtype)
        known_sgn = torch.where(is_outer | (cert_sgn.abs() > 0.5), cert_sgn, gain_sign_pub)
        gain_sign_pub = torch.where(wp_known, known_sgn, 0.0)
    mv_wp_dir_known_pub: Optional[torch.Tensor] = None
    mv_wp_dir_prov_pub: Optional[torch.Tensor] = None
    if include_wp_dir_prior:
        from hflash.wiring import policy_visible_wp_dir_disclosure

        mv_wp_dir_known_pub, mv_wp_dir_prov_pub = policy_visible_wp_dir_disclosure(
            batch,
            gain_sign_pub,
            unpaired=unpaired,
            permuted=False,
            device=state.u.device,
            dtype=state.u.dtype,
        )
    # Publish literal work-order `state.target` (`cv_target`) alongside `trk`/`cvw`.
    # Resting economic-push rows (`c["rst"] > 0`) are intentionally NOT disclosed here so
    # controllers receive zero hidden steady-state (`rhist`/`rtgt`) leakage (#727); see
    # `linear_kernel.step_linear` and `hflash.bench.audit.compute_public_work_order_audit`.
    obs = build_obs(
        y=state.y,
        prev_y=state.prev_y,
        target=state.target,
        prev_target=state.last_target,
        lo=t["plo"],
        hi=t["phi"],
        scale=t["scale"],
        tol=c["bandf"],
        cv_mask=rowm,
        cv_is_tracked=c["trk"],
        cv_is_zone=c["zon"],
        cv_is_dv=c["dvr"],
        cv_known=known,
        cv_age=age,
        cv_priority=t["cvw"],
        cv_zone_weight=t["zonw"] if "zonw" in t else c["zon"],
        cv_lo_active=lo_act_pub,
        cv_hi_active=hi_act_pub,
        cv_lo_is_process_limit=lo_proc_pub,
        cv_hi_is_process_limit=hi_proc_pub,
        u=state.u,
        prev_u=state.prev_u,
        u_lo=u_lo_pub,
        u_hi=u_hi_pub,
        slew=c["slew"],
        mv_mask=c["mvm"],
        pairing=c["link"],
        gain_sign=gain_sign_pub,
        dt=c["dt"],
        units=units,
        unpaired=unpaired,
        row_perm=batch.row_perm,
        mv_perm=batch.mv_perm,
        mv_achieved=mv_ach_pub,
        mv_prev_achieved=mv_prev_ach_pub,
        mv_sat=mv_sat_pub,
        mv_ach_known=mv_ach_known_pub,
        mv_prev_ach_known=mv_prev_ach_known_pub,
        mv_lim_conflict=mv_lim_conflict_pub,
        mv_wp_dir_known=mv_wp_dir_known_pub,
        mv_wp_dir_provenance=mv_wp_dir_prov_pub,
    )
    if units == "physical" and apply_phys_map:
        obs = _apply_phys_map_to_obs(obs, batch)
    if (batch.wiring_spec is not None and state.wiring_state is not None) or has_indep_c_rb:
        out_obs = dict(obs)
        if batch.wiring_spec is not None and state.wiring_state is not None:
            from hflash.wiring import compute_wired_public_obs_fields

            wired_pub = compute_wired_public_obs_fields(
                batch,
                state,
                k,
                units=units,
                apply_phys_map=apply_phys_map,
                readback_mask=readback_mask,
                mask_readback=mask_readback,
                dtype=obs["mv_pos"].dtype,
                _u_lo_pub=u_lo_pub,
                _u_hi_pub=u_hi_pub,
                _rb_pair=wired_rb_pair_cached,
            )
            out_obs.update(wired_pub)
        if has_wired_rb or has_indep_c_rb:
            out_dt = obs["mv_pos"].dtype
            dev_o = obs["mv_pos"].device
            assert indep_rb_age_t is not None and indep_rb_valid_t is not None and indep_rb_val_t is not None
            mvm_o = c["mvm"].to(device=dev_o, dtype=out_dt)
            age_o = indep_rb_age_t.to(device=dev_o, dtype=out_dt) * mvm_o
            if units == "physical":
                age_o = age_o * c["dt"].to(device=dev_o, dtype=out_dt)[:, None]
            if batch.mv_perm is not None:
                mp = batch.mv_perm.to(device=dev_o, dtype=torch.long)
                age_o = age_o.index_select(-1, mp) if mp.ndim == 1 else torch.gather(age_o, -1, mp)
            if "mv_achieved" in obs and "mv_ach_known" in obs:
                mv_actual_out = obs["mv_achieved"]
                mv_actual_known_out = obs["mv_ach_known"]
            else:
                k_o = indep_rb_valid_t.to(device=dev_o, dtype=out_dt) * mvm_o
                v_o = torch.where(indep_rb_valid_t.to(dev_o), indep_rb_val_t.to(dev_o, out_dt), state.u.to(dev_o, out_dt)) * mvm_o
                if batch.mv_perm is not None:
                    mp = batch.mv_perm.to(device=dev_o, dtype=torch.long)
                    k_o = k_o.index_select(-1, mp) if mp.ndim == 1 else torch.gather(k_o, -1, mp)
                    v_o = v_o.index_select(-1, mp) if mp.ndim == 1 else torch.gather(v_o, -1, mp)
                mv_actual_out = v_o
                mv_actual_known_out = k_o
            out_obs["mv_actual"] = mv_actual_out
            out_obs["mv_actual_known"] = mv_actual_known_out
            out_obs["mv_actual_age"] = age_o
        if include_wiring_role:
            from hflash.wiring import policy_visible_wiring_role_id

            out_obs["wiring_role_id"] = policy_visible_wiring_role_id(batch, device=state.u.device)
        return out_obs  # type: ignore[return-value]
    if include_wiring_role:
        from hflash.wiring import policy_visible_wiring_role_id

        out_obs = dict(obs)
        out_obs["wiring_role_id"] = policy_visible_wiring_role_id(batch, device=state.u.device)
        return out_obs  # type: ignore[return-value]
    return obs


@torch.no_grad()
def _step_unwired(
    batch: ProcessBatch,
    state: SimState,
    action: torch.Tensor,
    k: int,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive",
    calm: bool = False,
    *,
    unpermute: bool = True,
    delay_mode: Literal["instantaneous", "plug_flow"] = "instantaneous",
    trip_check: Literal["endpoint", "intra_step"] = "endpoint",
    _seg: Optional[torch.Tensor] = None,
    _t_cur: Optional[dict[str, torch.Tensor]] = None,
) -> tuple[SimState, StepOut]:
    if unpermute and batch.mv_perm is not None:
        inv = batch._mv_perm_inv
        if inv is not None and isinstance(action, torch.Tensor) and action.device == inv.device:
            a_in = action.index_select(-1, inv) if inv.ndim == 1 else torch.gather(action, -1, inv)
        else:
            a_in = unpermute_action(action, batch.mv_perm)
    else:
        a_in = action
    if calm:
        z = torch.zeros(batch.n, batch.nnorm, dtype=batch.dtype, device=batch.device)
        # Uniform = 1.0 disables stochastic spikes & random bad-quality triggers;
        # keep stateless u5 active when declarative FaultSpec is attached so dropout faults still fire.
        u = torch.ones(batch.n, batch.nuni, dtype=batch.dtype, device=batch.device)
        if batch.faults is not None and batch.faults.n_slots > 0:
            u_st = rand_stateless(
                batch.seed,
                k,
                (batch.n, batch.nuni),
                device=batch.device,
                dtype=batch.dtype,
                salt=_SALT_UNI,
                row_key=batch._rng_row_key,
            )
            u[:, 4 * batch.ncv : 5 * batch.ncv] = u_st[:, 4 * batch.ncv : 5 * batch.ncv]
    else:
        z, u = step_noise_stateless(
            batch.seed,
            k,
            batch.n,
            batch.nnorm,
            batch.nuni,
            device=batch.device,
            dtype=batch.dtype,
            row_key=batch._rng_row_key,
            j_mix=batch._rng_j_mix,
        )
    return step_linear(
        batch,
        state,
        a_in,
        k,
        z_norm=z,
        u_uni=u,
        guard_mode=guard_mode,
        delay_mode=delay_mode,
        trip_check=trip_check,
        _seg=_seg,
        _t_cur=_t_cur,
    )


@torch.no_grad()
def step(
    batch: ProcessBatch,
    state: SimState,
    action: Optional[torch.Tensor],
    k: int,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive",
    calm: bool = False,
    *,
    unpermute: bool = True,
    delay_mode: Literal["instantaneous", "plug_flow"] = "instantaneous",
    trip_check: Literal["endpoint", "intra_step"] = "endpoint",
    command_mode: Literal["delta", "absolute"] = "delta",
    command_mask: Optional[torch.Tensor] = None,
    valid_until_tick: Optional[Union[int, torch.Tensor]] = None,
    request_id: Optional[Union[int, torch.Tensor]] = None,
    record_history: bool = True,
) -> tuple[SimState, StepOut]:
    """Advance one decision step `k -> k+1` under `torch.no_grad()`.

    When `batch.wiring_spec is None` (default), executes the zero-overhead unwired kernel bit-identically.
    When `batch.wiring_spec is not None`, dispatches cleanly to `hflash.wiring.step_wired`, which delegates
    all physical plant integration back to `_step_unwired` / `step_linear`.
    """
    if batch.wiring_spec is not None:
        from hflash.wiring import step_wired

        return step_wired(
            batch,
            state,
            action,
            k,
            command_mode=command_mode,
            command_mask=command_mask,
            valid_until_tick=valid_until_tick,
            request_id=request_id,
            guard_mode=guard_mode,
            calm=calm,
            unpermute=unpermute,
            delay_mode=delay_mode,
            trip_check=trip_check,
            record_history=record_history,
        )
    assert action is not None, "action tensor is required when batch.wiring_spec is None"
    return _step_unwired(
        batch,
        state,
        action,
        k,
        guard_mode=guard_mode,
        calm=calm,
        unpermute=unpermute,
        delay_mode=delay_mode,
        trip_check=trip_check,
    )


@torch.no_grad()
def step_pure(
    batch: ProcessBatch,
    state: SimState,
    action: Optional[torch.Tensor],
    k: int,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive",
    calm: bool = False,
    *,
    unpermute: bool = True,
    delay_mode: Literal["instantaneous", "plug_flow"] = "instantaneous",
    trip_check: Literal["endpoint", "intra_step"] = "endpoint",
    command_mode: Literal["delta", "absolute"] = "delta",
    command_mask: Optional[torch.Tensor] = None,
    valid_until_tick: Optional[Union[int, torch.Tensor]] = None,
    request_id: Optional[Union[int, torch.Tensor]] = None,
    record_history: bool = True,
) -> tuple[SimState, StepOut]:
    """Referentially transparent counterfactual step (zero side effects on `batch` or `state`).

    Because `hflash` uses stateless SplitMix64 noise and pure out-of-place tensor ops, repeated
    calls at identical `(batch, state, k)` with different counterfactual actions share exact noise
    and leave `state` and `batch` untouched.
    """
    return step(
        batch,
        state,
        action,
        k,
        guard_mode=guard_mode,
        calm=calm,
        unpermute=unpermute,
        delay_mode=delay_mode,
        trip_check=trip_check,
        command_mode=command_mode,
        command_mask=command_mask,
        valid_until_tick=valid_until_tick,
        request_id=request_id,
        record_history=record_history,
    )
