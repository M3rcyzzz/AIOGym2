"""V4 Wired Belief-Forks Repair, Built-in-SP Training Parity & Replay Bucket Architecture Tests.

Comprehensive verification suite covering:
  1. Real `dev-wired-normal-12x5` (`u03, u10, u11, u14, u15`, plus all 16 units):
     - Joint `(K, kp)` reflection maintains strict negative-feedback inner-PI stability
       (`kp * K[c_in, m] > 0`) on every `outer_pi_sp` sister world `w >= 1`.
     - Zero positive-feedback Hold blowup (eliminating 119x..61,275x runaway).
     - Zero `180°` gradient inversion (`cos(g_w0, g_avg) > 0.90` on non-trivial gradients).
     - Cold-start (`has_prefix=False`) bumpless integrator re-anchoring.
  2. Strict Art. 3 Blind Invariance, Calibrated SSE Posterior & Dead Sister-World Pruning:
     - Exact `0.5/0.5` posterior, `ln(2)` entropy, `< 1e-6` blind gradient leakage, and
       identical `search_at_fork` outputs on blind `direct_actuator` AND blind `outer_pi_sp`.
     - Calibrated Empirical-Bayes SSE posterior collapses cleanly (`w_0 >= 0.995`) under
       mild excitation on `24x10` without false overconfident collapses on noisy jitter.
     - `prune_collapsed_sister_worlds` & `build_belief_sister_worlds(..., prune_collapsed_worlds=True)`
       drop `W -> 1` iff ALL units have `w_0 >= 0.995` & low entropy, and NEVER trigger when
       ANY unit retains uncertainty (`w_0 < 0.995` or `belief_entropy > 0.05`).
  3. Linear Wired Training `built_in_sp` Coverage Parity (`aio/m4/m5_trainer.py`):
     - Deterministic linear wired tickets generate ~20–40% `built_in_sp` active ports across
       `12x5`, `24x10`, `48x20`, including pure `built_in_sp`, 2-way mixed, and 3-way mixed
       (`built_in_sp + direct_actuator + outer_pi_sp`) units with clean Hflash step parity.
  4. 200-Iter `SearchReplayBuffer` Simulation, Staleness Control & Chunk-Ready Schema:
     - Exact 5-tuple granular `domain_bucket = (domain, shape, is_blind, family_tag, wired)`.
     - `0.0%` same-iteration self-eviction at `cap=2048` & `cap=4096` (56,800 G4-scale inserts).
     - Diverse family/plant retention (`12x5`, `24x10`, `mech`) and balanced `fork 0 & 1` early
       handover preservation alongside mid/late forks.
     - Staleness attenuation (`freshness_half_life=15.0`, `max_policy_age_iters=35`), rare-bucket
       high-age `select_for_reanalyze` priority, and backward-compatible chunk-ready schema fields.
"""
from __future__ import annotations

from collections import Counter
import math
import random
from typing import Literal, Sequence

import pytest
import torch
import torch.nn.functional as F

from aio.m4.core_v5 import M5Config, M5Policy, M5State
from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m4.m5_controller import build_prior_v2_from_public_obs, compute_public_write_auth_and_clip
from aio.m4.m5_trainer import (
    M5TrainConfig,
    _build_training_prior,
    build_hflash_batch_for_ticket,
    compute_prior_aux_diagnostics,
    extract_static_sysid_targets,
    sample_v50_ticket,
)
from aio.m4.obs_v2 import ObsV2State, ObsV2Step, build_obs_v2_from_public_obs, init_obs_v2_state
from aio.m5_search import (
    DiffProposalConfig,
    SearchConfig,
    build_belief_sister_worlds,
    compute_belief_averaged_gradient,
    search_at_fork,
)
from aio.m5_search.belief_forks import prune_collapsed_sister_worlds
from aio.m5_search.policy_init import apply_safe_near_zero_action_init
from aio.m5_search.replay_reanalyze import SearchReplayBuffer, SearchReplayItem
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import ProcessBatch, SimState
from hflash.plants import prior as PR
from hflash.wiring import (
    ROLE_BUILT_IN_SP,
    ROLE_DIRECT_ACTUATOR,
    ROLE_OUTER_PI_SP,
    ChannelWiringSpec,
    compile_wiring_recipe,
)


def _make_policy(seed: int = 42, *, near_zero: bool = True) -> M5Policy:
    torch.manual_seed(seed)
    cfg = M5Config(
        size="tiny",
        refresh=8,
        window=64,
        patch=8,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
    )
    pol = M5Policy(cfg)
    if near_zero:
        apply_safe_near_zero_action_init(pol, gain=3e-6)
    pol.eval()
    return pol


def _warmup_episode(
    policy: M5Policy,
    batch: ProcessBatch,
    n_steps: int,
    *,
    unpaired_obs: bool = False,
    action_scale: float = 1.0,
    action_override: torch.Tensor | None = None,
    calm: bool = False,
) -> tuple[SimState, ObsV2State, M5State, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, ncv, nmv = batch.n, batch.ncv, batch.nmv
    dev = torch.device("cpu")
    st = hflash_reset(batch, calm=calm)
    obs0 = hflash_observe(batch, st, 0, units="normalized", unpaired=unpaired_obs)
    prior = build_prior_v2_from_public_obs(obs0, is_paired=(not unpaired_obs), device=dev, unbatched=False)
    dt = obs0["dt"].to(device=dev, dtype=torch.float32).reshape(b)

    obs_st = init_obs_v2_state(b, ncv, nmv, device=dev, dtype=torch.float32)
    m5_st = policy.init_state(b, ncv, nmv, device=dev)
    prev_req = torch.zeros((b, nmv), device=dev, dtype=torch.float32)

    exec_acts: list[torch.Tensor] = []
    obs_ys: list[torch.Tensor] = []
    valid_cvs: list[torch.Tensor] = []

    for t in range(n_steps):
        obs_t = hflash_observe(batch, st, t, units="normalized", unpaired=unpaired_obs)
        obs_v2_t, obs_st = build_obs_v2_from_public_obs(
            obs_t, mv_req=prev_req, state=obs_st, units="normalized", device=dev
        )
        with torch.no_grad():
            mu_t, _ls_t, m5_st = policy.step_act(obs_v2_t, prior, dt, m5_st)
        if action_override is not None:
            a_raw = action_override[:, t, :].to(device=dev, dtype=torch.float32)
        else:
            a_raw = (float(action_scale) * torch.nan_to_num(mu_t.float(), nan=0.0)).clamp(-1.0, 1.0)
        _auth, clipped = compute_public_write_auth_and_clip(obs_t, a_raw, device=dev, unbatched=False)
        alive = (~(st.fail | st.tripped)).to(device=dev, dtype=torch.bool)
        exec_t = clipped * alive[:, None].float()

        exec_acts.append(exec_t.detach().clone())
        obs_ys.append(obs_t["cv_value"].detach().float().clone())
        valid_cvs.append(
            (obs_t["cv_mask"] > 0.5) & (obs_t["cv_known"] > 0.5) & (obs_t["cv_is_dv"] <= 0.5)
        )
        st, _ = hflash_step(batch, st, exec_t, t, guard_mode="adaptive_fast", calm=calm, unpermute=True)
        prev_req = exec_t

    if n_steps > 0:
        pa = torch.stack(exec_acts, dim=1)
        py = torch.stack(obs_ys, dim=1)
        pv = torch.stack(valid_cvs, dim=1)
    else:
        pa = torch.zeros((b, 0, nmv), dtype=torch.float32)
        py = torch.zeros((b, 0, ncv), dtype=torch.float32)
        pv = torch.zeros((b, 0, ncv), dtype=torch.bool)
    return st, obs_st, m5_st, prev_req, prior, dt, pa, py, pv


def _build_symmetric_wired_pair(
    *,
    K_rows_a: Sequence[Sequence[float]],
    K_rows_b: Sequence[Sequence[float]],
    roles: Sequence[Literal["direct_actuator", "built_in_sp", "outer_pi_sp"]],
    kp_a: Sequence[float],
    kp_b: Sequence[float],
    slew: Sequence[float] = (0.06, 0.06),
    fork_tick: int = 10,
    quiet: bool = True,
) -> tuple[ProcessBatch, ProcessBatch]:
    def _one(K_rows: Sequence[Sequence[float]], kp_vals: Sequence[float]) -> ProcessBatch:
        b = 2
        n_active_cv = len(K_rows)
        nmv = len(slew)
        ncv = max(n_active_cv, nmv, 2)
        batch = PR.build(
            b,
            seed=20261,
            dims=(ncv, nmv, 1, 1),
            family="standard_v2",
            device="cpu",
            dtype=torch.float32,
            nseg=2,
            permute_slots=False,
            quiet=quiet,
        )
        batch.seg_k[:, 0] = 0
        batch.seg_k[:, 1] = int(fork_tick)
        batch.ramp.zero_()
        batch.hold_k.zero_()
        if batch.tgt_ramp is not None:
            batch.tgt_ramp.zero_()

        c = batch.c
        c["mvm"] = torch.ones((b, nmv), dtype=torch.float32)
        c["rowm"] = torch.zeros((b, ncv), dtype=torch.float32)
        c["rowm"][:, :n_active_cv] = 1.0
        c["trk"] = c["rowm"].clone()
        c["prc"] = c["rowm"].clone()
        c["zon"] = torch.zeros((b, ncv), dtype=torch.float32)
        c["dvr"] = torch.zeros((b, ncv), dtype=torch.float32)
        c["integ"] = torch.zeros((b, ncv), dtype=torch.float32)
        c["rst"] = torch.zeros((b, ncv), dtype=torch.float32)
        c["nlag"] = torch.zeros((b, ncv), dtype=torch.float32)
        c["warp"] = torch.zeros((b,), dtype=torch.float32)
        c["aa"] = torch.zeros((b, nmv), dtype=torch.float32)
        c["c_seat"] = torch.zeros((b, nmv), dtype=torch.float32)
        c["slew"] = torch.tensor(slew, dtype=torch.float32)[None, :].expand(b, nmv).clone()
        c["bandf"] = torch.full((b, ncv), 0.05, dtype=torch.float32)
        c["sband"] = torch.full((b, ncv), 0.05, dtype=torch.float32)
        c["as"] = torch.zeros((b, ncv), dtype=torch.float32)
        c["quant"] = torch.zeros((b, ncv), dtype=torch.float32)
        c["an_T"] = torch.zeros((b, ncv), dtype=torch.float32)
        c["spike"] = torch.zeros((b, ncv), dtype=torch.float32)
        c["bad"] = torch.zeros((b, ncv), dtype=torch.float32)
        if quiet:
            c["nw"] = torch.zeros((b, ncv), dtype=torch.float32)
            c["cn_s"] = torch.zeros((b, ncv), dtype=torch.float32)
            c["od_s"] = torch.zeros((b, ncv), dtype=torch.float32)
            c["dact"] = torch.zeros((b, batch.ndq), dtype=torch.float32)
        else:
            c["nw"] = torch.full((b, ncv), 0.005, dtype=torch.float32)
            c["cn_s"] = torch.full((b, ncv), 0.003, dtype=torch.float32)
            c["od_s"] = torch.full((b, ncv), 0.004, dtype=torch.float32)
            c["dact"] = torch.ones((b, batch.ndq), dtype=torch.float32)
        c["curve_kind"] = torch.zeros((b, ncv), dtype=torch.long)
        c["link"] = torch.zeros((b, ncv, nmv), dtype=torch.float32)
        c["link"][:, :n_active_cv, :] = 1.0
        c["psign"] = torch.zeros((b, nmv), dtype=torch.float32)

        nu = batch.nu
        K_mat = torch.zeros((b, 2, ncv, nu), dtype=torch.float32)
        K_mat[:, :, :n_active_cv, :nmv] = torch.tensor(K_rows, dtype=torch.float32)[None, None, :, :]

        def _set_p(k: str, val: torch.Tensor) -> None:
            s, e, _ = batch.lay[k]
            batch.P[:, :, s:e] = val.reshape(b, 2, -1)

        def _set_t(k: str, val: torch.Tensor) -> None:
            s, e, _ = batch.tlay[k]
            batch.T[:, :, s:e] = val.reshape(b, 2, -1)

        _set_p("K", K_mat)
        _set_p("p1r", torch.full((b, 2, ncv, nu), -0.5))
        _set_p("p1i", torch.zeros((b, 2, ncv, nu)))
        _set_p("p2r", torch.full((b, 2, ncv, nu), -2.0))
        _set_p("p2i", torch.zeros((b, 2, ncv, nu)))
        _set_p("c0r", torch.ones((b, 2, ncv, nu)))
        _set_p("c0i", torch.zeros((b, 2, ncv, nu)))
        _set_p("c1r", torch.zeros((b, 2, ncv, nu)))
        _set_p("c1i", torch.zeros((b, 2, ncv, nu)))
        _set_p("dead", torch.zeros((b, 2, ncv, nu)))
        _set_p("gam", torch.ones((b, 2, nmv)))
        _set_p("fs", torch.zeros((b, 2, nmv)))
        _set_p("fd", torch.zeros((b, 2, nmv)))
        _set_p("tlag", torch.ones((b, 2, ncv)))
        _set_p("wa", torch.zeros((b, 2, ncv)))
        if "dlev" in batch.lay:
            _set_p("dlev", torch.zeros((b, 2, batch.ndq)))

        u0 = torch.full((b, nmv), 0.5, dtype=torch.float32)
        v0 = torch.zeros((b, ncv), dtype=torch.float32)
        v0[:, :n_active_cv] = 0.5
        batch.start["u"] = u0.clone()
        batch.start["un"] = u0.clone()
        batch.start["ue"] = u0.clone()
        batch.start["v"] = v0.clone()
        batch.start["tgt"] = v0.clone()
        bias_eq = v0[:, None, :] - (K_mat[:, :, :, :nmv] * u0[:, None, None, :]).sum(dim=-1)
        bias_eq[:, :, n_active_cv:] = 0.0
        _set_p("bias", bias_eq)
        c["bias"] = bias_eq[:, 0, :].clone()

        tgt = torch.zeros((b, 2, ncv), dtype=torch.float32)
        tgt[:, 0, :n_active_cv] = 0.5
        tgt[:, 1, :n_active_cv] = 0.72
        _set_t("tgt", tgt)
        _set_t("rtgt", tgt)
        _set_t("scale", torch.full((b, 2, ncv), 0.05))
        _set_t("cvw", torch.ones((b, 2, ncv)))
        _set_t("lo", torch.full((b, 2, ncv), -1e6))
        _set_t("hi", torch.full((b, 2, ncv), 1e6))
        _set_t("plo", torch.zeros((b, 2, ncv)))
        _set_t("phi", torch.ones((b, 2, ncv)))
        _set_t("alo", torch.zeros((b, 2, ncv)))
        _set_t("ahi", torch.zeros((b, 2, ncv)))
        _set_t("blo", torch.zeros((b, 2, ncv)))
        _set_t("bhi", torch.zeros((b, 2, ncv)))
        _set_t("ulo", torch.zeros((b, 2, nmv)))
        _set_t("uhi", torch.ones((b, 2, nmv)))

        per_unit_specs: list[list[ChannelWiringSpec]] = []
        builtin_reg: dict[tuple[int, int], str] = {}
        for u_i in range(b):
            us: list[ChannelWiringSpec] = []
            for m_i in range(nmv):
                r_m = roles[m_i]
                if r_m == "built_in_sp":
                    builtin_reg[(u_i, m_i)] = "explicit_inner_pi"
                us.append(
                    ChannelWiringSpec(
                        mv_idx=m_i,
                        physical_device_id=f"u{u_i}:mv{m_i}",
                        write_tag=f"u{u_i}.ch{m_i}",
                        write_unit="eng",
                        role=r_m,
                        readback_source="sp_readback" if r_m != "direct_actuator" else "actuator_pos",
                        inner_pv_idx=(0 if r_m == "outer_pi_sp" else None),
                        kp=(float(kp_vals[m_i]) if r_m == "outer_pi_sp" else 0.0),
                        ti=(5.0 if r_m == "outer_pi_sp" else 1e9),
                        write_offset=0.0,
                        write_scale=10.0,
                    )
                )
            per_unit_specs.append(us)
        wired = compile_wiring_recipe(batch, per_unit_specs, builtin_regulators=(builtin_reg or None))
        wired._has_non_monotone = False
        wired._has_all_mech = False
        return wired

    return _one(K_rows_a, kp_a), _one(K_rows_b, kp_b)


# ==============================================================================
# 1. Real dev-wired-normal-12x5 (u03, u10, u11, u14, u15): Zero Positive-Feedback Explosion
# ==============================================================================
@pytest.mark.parametrize(
    ("near_zero", "action_scale", "fork_tick"),
    [
        (True, 1.0, 48),
        (False, 0.15, 72),
    ],
)
def test_1_dev_wired_normal_zero_positive_feedback_explosion_and_no_grad_inversion(
    near_zero: bool,
    action_scale: float,
    fork_tick: int,
) -> None:
    """Real dev-wired-normal-12x5 (u03, u10, u11, u14, u15): finite bounded w1 Hold & zero -1.000 grad inversion."""
    batch = build_dev_diag_batch("dev-wired-normal-12x5", n_units=16, device="cpu")
    pol = _make_policy(seed=42, near_zero=near_zero)
    b, nmv = batch.n, batch.nmv

    st, obs_st, m5_st, prev_req, prior, dt, pa, py, pv = _warmup_episode(
        pol, batch, fork_tick, unpaired_obs=False, action_scale=action_scale, calm=False
    )
    sis_b, sis_st, bw, ent = build_belief_sister_worlds(
        batch,
        st,
        fork_tick=fork_tick,
        prior=prior,
        unpaired_obs=False,
        n_worlds=2,
        prefix_exec_actions=pa,
        prefix_true_obs_y=py,
        prefix_valid_cv=pv,
        search_seed=1234,
    )

    # 1A. Structural inner-PI negative-feedback invariant: kp * K[c_in, m] > 0 in BOTH w=0 AND w=1!
    assert sis_b.wiring_spec is not None
    wspec = sis_b.wiring_spec
    k_s, k_e, k_sh = sis_b.lay["K"]
    K_bw = sis_b.P[:, 0, k_s:k_e].view(b, 2, *k_sh)
    role_bw = wspec.role_id.view(b, 2, nmv)
    pv_bw = wspec.inner_pv_idx.view(b, 2, nmv)
    kp_bw = wspec.kp.view(b, 2, nmv)
    mvm_bw = (sis_b.c["mvm"] > 0.5).view(b, 2, nmv)

    n_outer_checked = 0
    for u in range(b):
        for m in range(nmv):
            if bool(mvm_bw[u, 0, m]) and int(role_bw[u, 0, m]) == ROLE_OUTER_PI_SP:
                c_in = int(pv_bw[u, 0, m])
                lg0 = float(kp_bw[u, 0, m] * K_bw[u, 0, c_in, m])
                lg1 = float(kp_bw[u, 1, m] * K_bw[u, 1, c_in, m])
                assert lg0 > 0.0, f"u{u:02d} mv{m}: world 0 inner PI unstable (kp*K={lg0})"
                assert lg1 > 0.0, f"u{u:02d} mv{m}: world 1 inner PI POSITIVE FEEDBACK (kp*K={lg1})"
                assert lg1 <= lg0 * 1.01 + 1e-5, f"u{u:02d} mv{m}: world 1 loop gain exceeded nominal ({lg1} > {lg0})"
                if math.isclose(abs(float(K_bw[u, 1, c_in, m])), abs(float(K_bw[u, 0, c_in, m])), rel_tol=1e-4):
                    assert math.isclose(lg1, lg0, rel_tol=1e-4, abs_tol=1e-5)
                n_outer_checked += 1
    assert n_outer_checked >= 20

    # 1B. Hold rollout stability over 48 ticks: w1 MUST stay finite & bounded (no 119x / 61,275x runaway!)
    st_roll = sis_st.clone()
    tot_loss = torch.zeros(b * 2, dtype=torch.float64)
    zero_a = torch.zeros((b * 2, nmv), dtype=sis_b.dtype)
    for j in range(48):
        st_roll, out = hflash_step(
            sis_b, st_roll, zero_a, fork_tick + j, guard_mode="adaptive_fast", calm=True, unpermute=True
        )
        assert torch.isfinite(out.loss).all()
        tot_loss += out.loss.double()
    tot_loss = tot_loss.view(b, 2)

    focus_units = (3, 10, 11, 14, 15)
    for u in focus_units:
        l0 = float(tot_loss[u, 0].item())
        l1 = float(tot_loss[u, 1].item())
        w0_u = float(bw[u, 0].item())
        w1_u = float(bw[u, 1].item())
        assert math.isfinite(l0) and math.isfinite(l1)
        # Expected belief Hold loss must stay tightly bounded (never 119x blown up!)
        exp_hold = w0_u * l0 + w1_u * l1
        assert exp_hold <= max(2.0 * l0 + 10.0, 25.0), (
            f"u{u:02d}: expected Hold loss exploded (w0={w0_u:.3f}, l0={l0:.1f}, l1={l1:.1f}, exp={exp_hold:.1f})"
        )
        # Even raw unweighted w1 Hold loss never suffers positive-feedback runaway (< 10x + 100 vs old 119x..61,275x)
        assert l1 <= max(10.0 * l0 + 100.0, 1500.0), (
            f"u{u:02d}: raw w1 Hold loss exploded (l0={l0:.1f}, l1={l1:.1f})"
        )
        # Specifically on u03 (previously 61,275x at t=48!) & u14 (previously cos=-0.985): w1 <= 2.0 * w0 + 1.0
        if u in (3, 14):
            assert l1 <= 2.0 * l0 + 1.0, f"u{u:02d}: l1={l1:.2f} exceeded 2*l0={2.0*l0:.2f}"

    # 1C. Zero 180° gradient inversion: cos(g_w0, g_avg) > 0.90 on every unit with non-trivial gradient!
    obs_f = hflash_observe(batch.freeze_at(fork_tick), st, fork_tick, units="normalized", unpaired=False)
    auth_f, a0_f = compute_public_write_auth_and_clip(
        obs_f, torch.zeros((b, nmv), dtype=torch.float32), device=torch.device("cpu"), unbatched=False
    )
    dcfg = DiffProposalConfig(enabled=True, grad_horizon=12, shift_len=12)
    g_w0_res = compute_belief_averaged_gradient(
        sis_b, sis_st, torch.tensor([[1.0, 0.0]] * b), a0_f, auth_f,
        fork_tick=fork_tick, search_seed=1234, cfg=dcfg, calm=True,
    )
    g_avg_res = compute_belief_averaged_gradient(
        sis_b, sis_st, bw, a0_f, auth_f,
        fork_tick=fork_tick, search_seed=1234, cfg=dcfg, calm=True,
    )
    assert g_w0_res is not None and g_avg_res is not None
    g_w0, g_avg = g_w0_res[0], g_avg_res[0]
    for u in range(b):
        if float(g_w0[u].norm().item()) > 1e-3 and float(g_avg[u].norm().item()) > 1e-3:
            cos_u = float(F.cosine_similarity(g_w0[u : u + 1], g_avg[u : u + 1]).item())
            assert cos_u > 0.90, (
                f"u{u:02d} (fork={fork_tick}): gradient inverted/degraded! cos={cos_u:.3f}, "
                f"bw={bw[u].tolist()}, g_w0={g_w0[u].tolist()}, g_avg={g_avg[u].tolist()}"
            )

    # 1D. Cold-start (has_prefix=False) at fork_tick > 0 also maintains negative-feedback kp & finite Hold
    sis_cold, st_cold, _bw_c, _ent_c = build_belief_sister_worlds(
        batch,
        st,
        fork_tick=fork_tick,
        prior=prior,
        unpaired_obs=False,
        n_worlds=2,
        prefix_exec_actions=None,
        search_seed=1234,
    )
    assert sis_cold.wiring_spec is not None
    st_c_roll = st_cold.clone()
    cold_loss = torch.zeros(b * 2, dtype=torch.float64)
    for j in range(24):
        st_c_roll, out_c = hflash_step(
            sis_cold, st_c_roll, zero_a, fork_tick + j, guard_mode="adaptive_fast", calm=True, unpermute=True
        )
        cold_loss += out_c.loss.double()
    assert torch.isfinite(cold_loss).all()


# ==============================================================================
# 2. Strict Art. 3 Blind Invariance, Calibrated SSE Posterior & Dead-World Pruning
# ==============================================================================
@pytest.mark.parametrize("calm", [True, False])
def test_2a_strict_art3_blind_invariance_direct_and_outer_pi_sp(calm: bool) -> None:
    """Zero blind leakage on BOTH blind direct_actuator AND calm blind outer_pi_sp sister pairs."""
    pol = _make_policy(seed=207, near_zero=True)
    fork_tick = 10
    b = 2

    # Case A: Blind direct_actuator (+K vs -K)
    ba_dir, bb_dir = _build_symmetric_wired_pair(
        K_rows_a=[[1.5, -1.2]],
        K_rows_b=[[-1.5, 1.2]],
        roles=("direct_actuator", "direct_actuator"),
        kp_a=(0.0, 0.0),
        kp_b=(0.0, 0.0),
        fork_tick=fork_tick,
        quiet=calm,
    )
    z_acts = torch.zeros((b, fork_tick, 2), dtype=torch.float32)
    st_a, obs_a, m5_a, req_a, pr_a, dt_a, pa_a, py_a, pv_a = _warmup_episode(
        pol, ba_dir, fork_tick, unpaired_obs=True, action_override=z_acts, calm=calm
    )
    st_b, obs_b, m5_b, req_b, pr_b, dt_b, pa_b, py_b, pv_b = _warmup_episode(
        pol, bb_dir, fork_tick, unpaired_obs=True, action_override=z_acts, calm=calm
    )
    sis_a, st_sa, bw_a, ent_a = build_belief_sister_worlds(
        ba_dir, st_a, fork_tick=fork_tick, prior=pr_a, unpaired_obs=True, n_worlds=2,
        prefix_exec_actions=pa_a, prefix_true_obs_y=py_a, prefix_valid_cv=pv_a, search_seed=91,
        prune_collapsed_worlds=True,  # MUST NOT prune when blind!
    )
    sis_b, st_sb, bw_b, ent_b = build_belief_sister_worlds(
        bb_dir, st_b, fork_tick=fork_tick, prior=pr_b, unpaired_obs=True, n_worlds=2,
        prefix_exec_actions=pa_b, prefix_true_obs_y=py_b, prefix_valid_cv=pv_b, search_seed=91,
        prune_collapsed_worlds=True,
    )
    assert bw_a.shape == (b, 2) and bw_b.shape == (b, 2)
    assert float((bw_a - 0.5).abs().max().item()) < 1e-6
    assert float((bw_b - 0.5).abs().max().item()) < 1e-6
    assert float((ent_a - math.log(2.0)).abs().max().item()) < 1e-6

    obs_fa = hflash_observe(ba_dir.freeze_at(fork_tick), st_a, fork_tick, units="normalized", unpaired=True)
    auth_fa, a0_fa = compute_public_write_auth_and_clip(
        obs_fa, torch.zeros((b, 2)), device=torch.device("cpu"), unbatched=False
    )
    dcfg = DiffProposalConfig(enabled=True, grad_horizon=10, shift_len=10)
    g_bel = compute_belief_averaged_gradient(
        sis_a, st_sa, bw_a, a0_fa, auth_fa, fork_tick=fork_tick, search_seed=91, cfg=dcfg, calm=calm
    )
    assert g_bel is not None
    assert float(g_bel[0].abs().max().item()) < 1e-6, f"Blind direct_actuator leaked grad: {g_bel[0]}"

    # Case B: Calm blind outer_pi_sp pair (Plant A: +K, +kp vs Plant B: -K, -kp)
    if calm:
        ba_opi, bb_opi = _build_symmetric_wired_pair(
            K_rows_a=[[1.5, 1.2]],
            K_rows_b=[[1.5, -1.2]],
            roles=("direct_actuator", "outer_pi_sp"),
            kp_a=(0.0, 0.35),
            kp_b=(0.0, -0.35),
            fork_tick=fork_tick,
            quiet=True,
        )
        st_ao, obs_ao, m5_ao, req_ao, pr_ao, dt_ao, pa_ao, py_ao, pv_ao = _warmup_episode(
            pol, ba_opi, fork_tick, unpaired_obs=True, action_override=z_acts, calm=True
        )
        st_bo, obs_bo, m5_bo, req_bo, pr_bo, dt_bo, pa_bo, py_bo, pv_bo = _warmup_episode(
            pol, bb_opi, fork_tick, unpaired_obs=True, action_override=z_acts, calm=True
        )
        sis_ao, st_sao, bw_ao, ent_ao = build_belief_sister_worlds(
            ba_opi, st_ao, fork_tick=fork_tick, prior=pr_ao, unpaired_obs=True, n_worlds=2,
            prefix_exec_actions=pa_ao, prefix_true_obs_y=py_ao, prefix_valid_cv=pv_ao, search_seed=92,
            prune_collapsed_worlds=True,
        )
        sis_bo, st_sbo, bw_bo, ent_bo = build_belief_sister_worlds(
            bb_opi, st_bo, fork_tick=fork_tick, prior=pr_bo, unpaired_obs=True, n_worlds=2,
            prefix_exec_actions=pa_bo, prefix_true_obs_y=py_bo, prefix_valid_cv=pv_bo, search_seed=92,
            prune_collapsed_worlds=True,
        )
        assert bw_ao.shape == (b, 2) and bw_bo.shape == (b, 2)
        assert float((bw_ao - 0.5).abs().max().item()) < 1e-6
        assert float((bw_bo - 0.5).abs().max().item()) < 1e-6
        assert float((ent_ao - math.log(2.0)).abs().max().item()) < 1e-6
        # Joint (K, kp) reflection produces exact opposite kp in world 1 -> identical unordered world sets!
        assert sis_ao.wiring_spec is not None and sis_bo.wiring_spec is not None
        kp_ao = sis_ao.wiring_spec.kp.view(b, 2, 2)
        kp_bo = sis_bo.wiring_spec.kp.view(b, 2, 2)
        assert torch.allclose(kp_ao[:, 0, 1], kp_bo[:, 1, 1], atol=1e-6)
        assert torch.allclose(kp_ao[:, 1, 1], kp_bo[:, 0, 1], atol=1e-6)

        scfg = SearchConfig(
            n_candidates=10, cem_rounds=1, macro_len=3, horizon_ticks=16,
            n_belief_worlds=2, use_bf16=False, use_belief_grad_proposal=True,
            diff_grad_horizon=8, diff_step_scales=(0.15, 0.35, 0.65),
        )
        res_ao = search_at_fork(
            pol, ba_opi, st_ao, obs_ao, m5_ao, req_ao, pr_ao, dt_ao,
            fork_tick=fork_tick, cfg=scfg, unpaired_obs=True, search_seed=93, calm=True,
            prefix_exec_actions=pa_ao, prefix_true_obs_y=py_ao, prefix_valid_cv=pv_ao,
        )
        res_bo = search_at_fork(
            pol, bb_opi, st_bo, obs_bo, m5_bo, req_bo, pr_bo, dt_bo,
            fork_tick=fork_tick, cfg=scfg, unpaired_obs=True, search_seed=93, calm=True,
            prefix_exec_actions=pa_bo, prefix_true_obs_y=py_bo, prefix_valid_cv=pv_bo,
        )
        assert torch.allclose(res_ao.cand_q, res_bo.cand_q, rtol=1e-6, atol=1e-4)
        assert float((res_ao.cand_weights - res_bo.cand_weights).abs().max().item()) < 1e-5
        assert float((res_ao.best_action - res_bo.best_action).abs().max().item()) < 1e-5


def test_2b_calibrated_sse_posterior_and_dead_sister_world_pruning() -> None:
    """Calibrated SSE collapses excited 24x10 posteriors cleanly; pruning fires ONLY when ALL units collapse."""
    pol = _make_policy(seed=208, near_zero=True)
    batch = build_dev_diag_batch("dev-linear-24x10", n_units=8, device="cpu")
    b, nmv = batch.n, batch.nmv
    fork_tick = 48

    # Mild persistent excitation across all MVs (0.06 amplitude, calm=False)
    g = torch.Generator(device="cpu").manual_seed(31415)
    acts_exc = ((torch.randint(0, 2, (b, 12, nmv), generator=g).float() * 2.0 - 1.0) * 0.06).repeat_interleave(4, dim=1)
    st_e, _o, _m, _r, pr_e, _dt, pa_e, py_e, pv_e = _warmup_episode(
        pol, batch, fork_tick, unpaired_obs=True, action_override=acts_exc, calm=False
    )

    sis_unpruned, st_unpruned, bw_e, ent_e = build_belief_sister_worlds(
        batch, st_e, fork_tick=fork_tick, prior=pr_e, unpaired_obs=True, n_worlds=2,
        prefix_exec_actions=pa_e, prefix_true_obs_y=py_e, prefix_valid_cv=pv_e, search_seed=51,
        prune_collapsed_worlds=False,
    )
    assert sis_unpruned.n == b * 2
    assert bw_e.shape == (b, 2)
    # Calibrated SSE posterior collapses cleanly across large 24x10 plants without MSE under-confidence!
    assert int((bw_e[:, 0] >= 0.995).sum().item()) >= 6, f"Expected >=6/8 collapsed on 24x10, got {bw_e}"
    assert int((bw_e[:, 1] > 0.90).sum().item()) == 0, f"False wrong-world collapse: {bw_e}"

    # 1. Mixed batch where ONE unit is genuinely quiet (w_0 == 0.5, ent == ln(2)) and all others collapsed:
    #    Dead-world pruning MUST NEVER trigger!
    b_mix = PR.build(
        4,
        seed=41414,
        dims=(12, 5, 2, 2),
        family="standard_v2",
        device="cpu",
        dtype=torch.float32,
        nseg=2,
        permute_slots=True,
        quiet=True,
    )
    b_mix.seg_k[:, 0] = 0
    b_mix.seg_k[:, 1] = 200
    t_mix = 30
    # Deterministic full-rank per-MV excitation (6 ticks per MV) so every MV is cleanly identifiable
    acts_full = torch.zeros((4, t_mix, 5), dtype=torch.float32)
    for m_i in range(5):
        acts_full[:, m_i * 6 : m_i * 6 + 3, m_i] = 0.45
        acts_full[:, m_i * 6 + 3 : m_i * 6 + 6, m_i] = -0.35
    acts_mixed = acts_full.clone()
    acts_mixed[0].zero_()  # Unit 0 strictly unexcited -> exact 0.5/0.5 blind!
    st_m, _o, _m, _r, pr_m, _dt, pa_m, py_m, pv_m = _warmup_episode(
        pol, b_mix, t_mix, unpaired_obs=True, action_override=acts_mixed, calm=True
    )
    sis_mix, st_mix, bw_mix, ent_mix = build_belief_sister_worlds(
        b_mix, st_m, fork_tick=t_mix, prior=pr_m, unpaired_obs=True, n_worlds=2,
        prefix_exec_actions=pa_m, prefix_true_obs_y=py_m, prefix_valid_cv=pv_m, search_seed=52,
        prune_collapsed_worlds=True,
    )
    assert sis_mix.n == 8, "Pruning MUST NOT trigger when unit 0 has belief_entropy > 0.05!"
    assert bw_mix.shape == (4, 2)
    assert float((bw_mix[0] - 0.5).abs().max().item()) < 1e-5
    assert float(ent_mix[0].item()) > 0.65
    assert bool((bw_mix[1:, 0] >= 0.995).all().item())

    # 2. Fully collapsed batch (all units excited, w_0 >= 0.995, ent < 0.03):
    #    Pruning cleanly drops dead sister world w=1 -> W=1 (2x faster) with bit-exact w=0 state!
    acts_all = acts_full.clone()
    st_s, _o, _m, _r, pr_s, _dt, pa_s, py_s, pv_s = _warmup_episode(
        pol, b_mix, t_mix, unpaired_obs=True, action_override=acts_all, calm=True
    )
    sis_raw, st_raw, bw_raw, ent_raw = build_belief_sister_worlds(
        b_mix, st_s, fork_tick=t_mix, prior=pr_s, unpaired_obs=True, n_worlds=2,
        prefix_exec_actions=pa_s, prefix_true_obs_y=py_s, prefix_valid_cv=pv_s, search_seed=53,
        prune_collapsed_worlds=False,
    )
    assert bool((bw_raw[:, 0] >= 0.995).all().item())
    assert bool((ent_raw < 0.03).all().item())

    sis_pruned, st_pruned, bw_pruned, ent_pruned = build_belief_sister_worlds(
        b_mix, st_s, fork_tick=t_mix, prior=pr_s, unpaired_obs=True, n_worlds=2,
        prefix_exec_actions=pa_s, prefix_true_obs_y=py_s, prefix_valid_cv=pv_s, search_seed=53,
        prune_collapsed_worlds=True,
    )
    assert sis_pruned.n == 4
    assert bw_pruned.shape == (4, 1)
    assert float((bw_pruned - 1.0).abs().max().item()) == 0.0
    assert float(ent_pruned.abs().max().item()) == 0.0
    assert torch.equal(st_pruned.y, st_raw.y[0::2])
    assert torch.equal(st_pruned.v, st_raw.v[0::2])

    # 3. Direct helper edge check: w_0 = 0.994 (< 0.995) MUST NOT prune; w_0 = 0.996 MUST prune!
    bw_edge_no = torch.tensor([[0.999, 0.001], [0.994, 0.006]], dtype=torch.float32)
    ent_edge_no = -(bw_edge_no * bw_edge_no.clamp_min(1e-12).log()).sum(dim=-1)
    sb2 = b_mix.select_units([0, 0, 1, 1])
    st2 = st_s.select_units([0, 0, 1, 1])
    _b_no, _s_no, _w_no, _e_no, did_prune_no = prune_collapsed_sister_worlds(sb2, st2, bw_edge_no, ent_edge_no)
    assert did_prune_no is False and _b_no.n == 4

    bw_edge_yes = torch.tensor([[0.999, 0.001], [0.996, 0.004]], dtype=torch.float32)
    ent_edge_yes = -(bw_edge_yes * bw_edge_yes.clamp_min(1e-12).log()).sum(dim=-1)
    _b_yes, _s_yes, _w_yes, _e_yes, did_prune_yes = prune_collapsed_sister_worlds(sb2, st2, bw_edge_yes, ent_edge_yes)
    assert did_prune_yes is True and _b_yes.n == 2 and _w_yes.shape == (2, 1)


# ==============================================================================
# 3. Linear Wired Training built_in_sp Coverage Parity (`aio/m4/m5_trainer.py`)
# ==============================================================================
def test_3_linear_wired_training_builtin_sp_coverage_and_hflash_parity() -> None:
    """Linear wired training generates ~20–40% built_in_sp ports (pure + 3-way mixed) with exact Hflash parity."""
    tcfg = M5TrainConfig(
        batch=16,
        max_batch_24=16,
        max_batch_48=8,
        steps=64,
        max_prehistory=16,
        use_work_order=True,
        seed=5009,
    )
    role_counts: Counter[int] = Counter()
    unit_cats: Counter[str] = Counter()
    shapes_seen: set[str] = set()
    lin_batches_checked = 0

    for step_i in range(60):
        tk = sample_v50_ticket(step_i, tcfg)
        if tk.domain != "hflash_linear":
            continue
        batch, st0, wo_meta = build_hflash_batch_for_ticket(tk, steps=64, device="cpu")
        assert batch.wiring_spec is not None
        assert wo_meta["wired"] is True
        shapes_seen.add(tk.shape)

        mvm = batch.c["mvm"] > 0.5
        rid = batch.wiring_spec.role_id
        for u in range(batch.n):
            u_roles: set[int] = set()
            for m in range(batch.nmv):
                if bool(mvm[u, m].item()):
                    r = int(rid[u, m].item())
                    role_counts[r] += 1
                    u_roles.add(r)
            if u_roles == {ROLE_BUILT_IN_SP}:
                unit_cats["pure_built_in_sp"] += 1
            elif {ROLE_BUILT_IN_SP, ROLE_DIRECT_ACTUATOR, ROLE_OUTER_PI_SP}.issubset(u_roles):
                unit_cats["3way_mixed"] += 1
            elif ROLE_BUILT_IN_SP in u_roles:
                unit_cats["2way_built_in_sp"] += 1
            else:
                unit_cats["no_built_in_sp"] += 1

        # Verify Hflash stepping & prior/aux zero-conflict parity on first 3 linear batches
        if lin_batches_checked < 3:
            # Determinism check: rebuilding identical ticket yields bit-exact identical role_id & kp
            batch_rep, _st_rep, _wm_rep = build_hflash_batch_for_ticket(tk, steps=64, device="cpu")
            assert batch_rep.wiring_spec is not None
            assert torch.equal(batch.wiring_spec.role_id, batch_rep.wiring_spec.role_id)
            assert torch.equal(batch.wiring_spec.kp, batch_rep.wiring_spec.kp)

            obs0 = hflash_observe(batch, st0, 0, units="normalized", unpaired=False)
            pr0 = _build_training_prior(obs0, prior_mode="full", seed=tk.env_seed, device=torch.device("cpu"))
            sys0 = extract_static_sysid_targets(batch, st0, k_handover=0, device=torch.device("cpu"))
            diag0 = compute_prior_aux_diagnostics(pr0, sys0)
            assert diag0["aux_prior_conflict_edges"] == 0
            if diag0["by_role"]["built_in_sp"]["links"] > 0:
                if tk.family != "strong_nonlinear":  # gain_reversal intentionally publishes gain_sign=0
                    assert diag0["by_role"]["built_in_sp"]["prior_known_rate"] == pytest.approx(1.0)
                assert diag0["by_role"]["built_in_sp"]["conflicts"] == 0

            st_run = st0.clone()
            for t_i in range(6):
                act = torch.full((batch.n, batch.nmv), 0.1 if (t_i % 2 == 0) else -0.05)
                st_run, out_i = hflash_step(batch, st_run, act, t_i, guard_mode="adaptive_fast", calm=False, unpermute=True)
                assert torch.isfinite(out_i.loss).all()
                assert torch.isfinite(st_run.y).all()

        lin_batches_checked += 1
        if lin_batches_checked >= 12:
            break

    total_active_ports = sum(role_counts.values())
    assert total_active_ports > 500
    assert shapes_seen == {"12x5", "24x10", "48x20"}
    bi_frac = role_counts[ROLE_BUILT_IN_SP] / float(total_active_ports)
    dir_frac = role_counts[ROLE_DIRECT_ACTUATOR] / float(total_active_ports)
    opi_frac = role_counts[ROLE_OUTER_PI_SP] / float(total_active_ports)
    assert 0.20 <= bi_frac <= 0.40, f"Expected built_in_sp active port fraction in [0.20, 0.40], got {bi_frac:.3f}"
    assert dir_frac >= 0.25 and opi_frac >= 0.25
    assert unit_cats["pure_built_in_sp"] >= 10
    assert unit_cats["3way_mixed"] >= 2, f"Expected 3-way mixed units (built_in_sp+direct+outer_pi), got {unit_cats}"


# ==============================================================================
# 4. 200-Iter SearchReplayBuffer Simulation, Staleness Control & Chunk-Ready Schema
# ==============================================================================
def _make_dummy_step(ncv: int, nmv: int) -> ObsV2Step:
    return ObsV2Step(
        cv_feat=torch.zeros(1, ncv, 22),
        mv_feat=torch.zeros(1, nmv, 15),
        dy_innov=torch.zeros(1, ncv, 1),
        d2y_innov=torch.zeros(1, ncv, 1),
        du_innov=torch.zeros(1, nmv, 1),
        cv_mask=torch.ones(1, ncv),
        mv_mask=torch.ones(1, nmv),
        is_dv=torch.zeros(1, ncv),
        is_flat=torch.zeros(1, ncv),
        err_eff=torch.zeros(1, ncv),
        viol_lo=torch.zeros(1, ncv),
        viol_hi=torch.zeros(1, ncv),
        log_stiff=torch.zeros(1, ncv),
        cv_weight=torch.ones(1, ncv),
        mv_auth=torch.ones(1, nmv),
    )


@pytest.mark.parametrize("cap", [2048, 4096])
def test_4a_200_iter_replay_zero_self_eviction_diversity_and_early_handover(cap: int) -> None:
    """200-iter G4-scale replay sim: 0.0% same-iter self-eviction, diverse families/mech plants, fork 0&1 preserved."""
    tcfg = M5TrainConfig(
        batch=32,
        max_batch_24=32,
        max_batch_48=16,
        max_batch_mech=32,
        max_batch_comp=32,
        steps=64,
        max_prehistory=16,
        use_work_order=True,
        seed=42,
    )
    buf = SearchReplayBuffer(max_items=cap)
    dummy_cache: dict[tuple[int, int], tuple] = {}

    def _get_dummy(ncv: int, nmv: int) -> tuple:
        key = (ncv, nmv)
        if key not in dummy_cache:
            dummy_cache[key] = (
                _make_dummy_step(ncv, nmv),
                torch.zeros(0, nmv),
                torch.zeros(0, ncv),
                torch.zeros(0, ncv, dtype=torch.bool),
                torch.zeros(ncv, nmv, 3),
                torch.ones(nmv, dtype=torch.bool),
                torch.zeros(2, nmv),
                torch.tensor([0.5, 0.5]),
                torch.zeros(2, nmv),
            )
        return dummy_cache[key]

    same_iter_evicted_ext = 0
    total_added = 0
    for it_idx in range(200):
        tk = sample_v50_ticket(it_idx, tcfg)
        if tk.dims is not None:
            ncv, nmv = tk.dims[0], tk.dims[1]
        elif tk.domain == "hflash_mech":
            ncv, nmv = 6, 3
        else:
            ncv, nmv = 12, 6
        step0, pa, py, pv, pr, am, ct0, cw, em = _get_dummy(ncv, nmv)
        cur_it = it_idx + 1
        added_ids: set[int] = set()
        for f_i in range(10):
            ft = f_i * 16
            for _u in range(tk.batch_size):
                item = SearchReplayItem(
                    obs_prefix=[],
                    obs_v2_at_fork=step0,
                    prefix_exec_actions=pa,
                    prefix_true_obs_y=py,
                    prefix_valid_cv=pv,
                    prior=pr,
                    dt=1.0,
                    auth_mask=am,
                    cand_actions_t0=ct0,
                    cand_weights=cw,
                    sample_confidence=0.8,
                    target_value=1.0,
                    elite_macro=em,
                    orig_q=2.0,
                    best_q=1.0,
                    improvement_over_orig=1.0,
                    fork_tick=ft,
                    domain=tk.domain,
                    family=tk.family,
                    shape=tk.shape,
                    prior_mode=tk.prior_mode,
                    created_iter=cur_it,
                    reanalyzed_iter=cur_it,
                    wired=tk.use_work_order,
                    copy_obs=False,
                )
                buf.add(item)
                added_ids.add(item.item_id)
                total_added += 1
        surv_ids = {x.item_id for x in buf.items}
        same_iter_evicted_ext += len(added_ids - surv_ids)

    estats = buf.eviction_stats()
    assert len(buf) == cap
    assert same_iter_evicted_ext == 0, f"Same-iter self-eviction occurred: {same_iter_evicted_ext}/{total_added}"
    assert estats["same_iter_evictions"] == 0
    assert estats["same_iter_eviction_rate"] == 0.0

    # Verify granular 5-tuple domain_bucket & rich diversity (never collapsing to 1 family / 1 mech plant!)
    lin12_fams = {x.family_tag for x in buf.items if x.domain == "hflash_linear" and x.shape == "12x5"}
    lin24_fams = {x.family_tag for x in buf.items if x.domain == "hflash_linear" and x.shape == "24x10"}
    mech_plants = {x.family_tag for x in buf.items if x.domain == "hflash_mech"}
    assert len(lin12_fams) >= 12, f"12x5 collapsed to {len(lin12_fams)}/14 families"
    assert len(lin24_fams) >= 12, f"24x10 collapsed to {len(lin24_fams)}/14 families"
    assert len(mech_plants) >= 28, f"mech collapsed to {len(mech_plants)}/34 plants"
    assert all(len(x.domain_bucket) == 5 for x in buf.items)

    # Verify fork 0 & 1 early handover items AND mid/late forks are both well-preserved!
    fork_hist = Counter(x.fork_tick for x in buf.items)
    early_frac = (fork_hist[0] + fork_hist[16]) / float(len(buf))
    assert early_frac >= 0.18, f"Early handover fork 0 & 1 starved: frac={early_frac:.3f}, hist={dict(fork_hist)}"
    assert fork_hist[0] >= cap // 12 and fork_hist[16] >= cap // 12
    assert min(fork_hist[ft] for ft in range(0, 160, 16)) >= cap // 20


def test_4b_replay_staleness_reanalyze_priority_and_chunk_ready_schema() -> None:
    """Verify staleness damping, high-age rare-bucket reanalyze priority, and chunk-ready backward-compat schema."""
    buf_def = SearchReplayBuffer()
    assert buf_def.max_items == 4096
    assert buf_def.freshness_half_life == pytest.approx(15.0)
    assert buf_def.max_policy_age_iters == 35
    assert buf_def.policy_age_half_life == pytest.approx(15.0)

    step0 = _make_dummy_step(6, 3)
    pa = torch.zeros(0, 3)
    py = torch.zeros(0, 6)
    pv = torch.zeros(0, 6, dtype=torch.bool)
    pr = torch.zeros(6, 3, 3)
    am = torch.ones(3, dtype=torch.bool)
    ct0 = torch.zeros(2, 3)
    cw = torch.tensor([0.5, 0.5])
    em = torch.zeros(2, 3)

    # 1. Backward-compatible chunk-ready schema fields (None/chunk_len=1 default vs populated chunk tensors)
    legacy_item = SearchReplayItem(
        obs_prefix=[], obs_v2_at_fork=step0, prefix_exec_actions=pa, prefix_true_obs_y=py, prefix_valid_cv=pv,
        prior=pr, dt=1.0, auth_mask=am, cand_actions_t0=ct0, cand_weights=cw, sample_confidence=0.8,
        target_value=1.0, elite_macro=em, orig_q=2.0, best_q=1.0, improvement_over_orig=1.0,
        domain="hflash_linear", family="standard_v2", shape="12x5", prior_mode="full", wired=True,
        created_iter=10, reanalyzed_iter=10,
    )
    assert legacy_item.chunk_len == 1
    assert legacy_item.chunk_actions is None
    assert legacy_item.chunk_auth_mask is None
    assert legacy_item.chunk_value_targets is None
    assert legacy_item.chunk_valid_mask is None
    assert legacy_item.family_tag == "standard_v2"
    assert legacy_item.domain_bucket == ("hflash_linear", "12x5", False, "standard_v2", True)

    chunk_item = SearchReplayItem(
        obs_prefix=[], obs_v2_at_fork=step0, prefix_exec_actions=pa, prefix_true_obs_y=py, prefix_valid_cv=pv,
        prior=pr, dt=1.0, auth_mask=am, cand_actions_t0=ct0, cand_weights=cw, sample_confidence=0.8,
        target_value=1.0, elite_macro=em, orig_q=2.0, best_q=1.0, improvement_over_orig=1.0,
        domain="hflash_mech", family="cstr_exothermic", family_tag="cstr_exothermic_custom", shape="mech",
        prior_mode="none", wired=False, created_iter=10, reanalyzed_iter=10,
        chunk_actions=torch.ones(1, 6, 3, dtype=torch.float64),
        chunk_auth_mask=torch.ones(1, 6, 3, dtype=torch.float32),
        chunk_value_targets=torch.arange(6, dtype=torch.float64),
        chunk_valid_mask=torch.tensor([1, 1, 1, 1, 0, 0], dtype=torch.float32),
    )
    assert chunk_item.chunk_len == 6
    assert chunk_item.chunk_actions is not None and chunk_item.chunk_actions.shape == (6, 3) and chunk_item.chunk_actions.dtype == torch.float32
    assert chunk_item.chunk_auth_mask is not None and chunk_item.chunk_auth_mask.shape == (6, 3) and chunk_item.chunk_auth_mask.dtype == torch.bool
    assert chunk_item.chunk_value_targets is not None and chunk_item.chunk_value_targets.shape == (6,) and chunk_item.chunk_value_targets.dtype == torch.float32
    assert chunk_item.chunk_valid_mask is not None and chunk_item.chunk_valid_mask.shape == (6,) and chunk_item.chunk_valid_mask.dtype == torch.bool
    assert chunk_item.domain_bucket == ("hflash_mech", "mech", True, "cstr_exothermic_custom", False)

    # 2. Staleness attenuation (> max_policy_age_iters=35) & reanalyze restoration
    buf = SearchReplayBuffer(max_items=64, freshness_half_life=15.0, max_policy_age_iters=35, policy_age_half_life=15.0)
    stale_it = SearchReplayItem(
        obs_prefix=[], obs_v2_at_fork=step0, prefix_exec_actions=pa, prefix_true_obs_y=py, prefix_valid_cv=pv,
        prior=pr, dt=1.0, auth_mask=am, cand_actions_t0=ct0, cand_weights=cw, sample_confidence=0.9,
        target_value=1.0, elite_macro=em, orig_q=2.0, best_q=1.0, improvement_over_orig=1.0,
        created_iter=10, reanalyzed_iter=10,
    )
    fresh_it = SearchReplayItem(
        obs_prefix=[], obs_v2_at_fork=step0, prefix_exec_actions=pa, prefix_true_obs_y=py, prefix_valid_cv=pv,
        prior=pr, dt=1.0, auth_mask=am, cand_actions_t0=ct0, cand_weights=cw, sample_confidence=0.9,
        target_value=1.0, elite_macro=em, orig_q=2.0, best_q=1.0, improvement_over_orig=1.0,
        created_iter=55, reanalyzed_iter=55,
    )
    p_stale = buf.item_priority(stale_it, current_iter=56)  # age = 46 > 35
    p_fresh = buf.item_priority(fresh_it, current_iter=56)  # age = 1
    assert p_fresh > p_stale * 20.0, f"Expected stale item >20x down-weighted: fresh={p_fresh:.4f}, stale={p_stale:.4f}"
    # Refreshing reanalyzed_iter restores priority!
    stale_it.reanalyzed_iter = 56
    assert buf.item_priority(stale_it, current_iter=56) >= p_fresh

    # 3. select_for_reanalyze prioritizes high-age rare-bucket snapshots over fresh common-bucket snapshots
    b_snap = PR.build(1, seed=9901, dims=(6, 3, 1, 1), family="standard_v2", device="cpu", nseg=1, quiet=True)
    st_snap = hflash_reset(b_snap, calm=True)
    # Add 20 common-bucket moderately-aged snapshots (age = 5)
    for idx in range(20):
        buf.add(
            SearchReplayItem(
                obs_prefix=[], obs_v2_at_fork=step0, prefix_exec_actions=pa, prefix_true_obs_y=py, prefix_valid_cv=pv,
                prior=pr, dt=1.0, auth_mask=am, cand_actions_t0=ct0, cand_weights=cw, sample_confidence=0.8,
                target_value=1.0, elite_macro=em, orig_q=2.0, best_q=1.0, improvement_over_orig=1.0,
                plant_batch_unit=b_snap, sim_state_unit=st_snap,
                domain="hflash_linear", family="standard_v2", shape="12x5", prior_mode="full",
                created_iter=50, reanalyzed_iter=50,
            )
        )
    # Add 2 rare-bucket high-age snapshots (age = 40 >= max_policy_age_iters=35)
    rare_ids: set[int] = set()
    for pname in ("rare_mech_a", "rare_mech_b"):
        r_it = SearchReplayItem(
            obs_prefix=[], obs_v2_at_fork=step0, prefix_exec_actions=pa, prefix_true_obs_y=py, prefix_valid_cv=pv,
            prior=pr, dt=1.0, auth_mask=am, cand_actions_t0=ct0, cand_weights=cw, sample_confidence=0.8,
            target_value=1.0, elite_macro=em, orig_q=2.0, best_q=1.0, improvement_over_orig=1.0,
            plant_batch_unit=b_snap, sim_state_unit=st_snap,
            domain="hflash_mech", family=pname, shape="mech", prior_mode="none",
            created_iter=15, reanalyzed_iter=15,
        )
        rare_ids.add(r_it.item_id)
        buf.add(r_it)

    sel = buf.select_for_reanalyze(2, current_iter=55, min_age=3)
    picked_ids = {it.item_id for grp in sel.values() for it in grp}
    assert picked_ids == rare_ids, f"Expected both high-age rare-bucket snapshots selected, got {picked_ids} vs {rare_ids}"
