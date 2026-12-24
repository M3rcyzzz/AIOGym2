"""Comprehensive verification suite for AIO M.5 V5 PR-1:
  1. Stage 1 Causal Teacher Bank (`FrozenOmniPlanTeacher`, `CausalTeacherBank`, `ComputeLedger`)
  2. Stage 1a Bulk Imitation + Stage 1b Student-Rollout DAgger (`stage1_dagger.py` & CLI)
  3. Stage 2 Handback-Consistent Fork Search & Unified Art. 3 Blind Locks (`fork_search.py`)

Runs 100% on CPU (`CUDA_VISIBLE_DEVICES=""`).
"""
from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest
import torch

from aio.m2_net import AIOM2Net, SLEW_COORD_CAPPED_V1, encode_public_obs_m2
from aio.m4.core_v5 import M5Config, M5Policy, m5_model_name, m5_model_size
from aio.m4.m5_controller import (
    M5ControlV1Adapter,
    build_prior_v2_from_public_obs,
    compute_public_write_auth_and_clip,
    load_m5_deploy_checkpoint,
)
from aio.m4.wiring_v1_bridge import (
    build_v1_events_from_wiring,
    build_v1_point_table_from_wiring,
)
from aio.m4.obs_v2 import (
    build_obs_v2_from_public_obs,
    init_obs_v2_state,
)
from aio.m5_search.engine import (
    SearchDistillConfig,
    SearchTicket,
    build_batch_for_search_ticket,
    sample_search_ticket,
)
from aio.m5_search.fork_search import SearchConfig, search_at_fork
from aio.m5_search.policy_init import (
    FORBIDDEN_DEPLOY_KEY_SUBSTRINGS,
    apply_safe_near_zero_action_init,
)
from aio.m5_search.stage1_dagger import (
    M5Stage1DaggerTrainer,
    Stage1DaggerConfig,
)
from aio.m5_search.teacher_bank import (
    CausalTeacherBank,
    ComputeLedger,
    FrozenOmniPlanTeacher,
    OMNIPLAN_HF_REPO_ID,
    OMNIPLAN_HF_REVISION,
    compute_art3_identifiable_mask,
    compute_obs_clean_mask,
    resolve_omniplan_snapshot_dir,
)
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import (
    DMAX,
    FAULT_DRIFT,
    FAULT_FREEZE,
    FaultSpec,
    NSEG,
    ProcessBatch,
)
from hflash.plants import prior as hflash_prior


def _make_tiny_m5_policy(
    *,
    use_intent_memory: bool = True,
    seed: int = 5101,
    near_zero: bool = True,
    bias_val: float = 0.0,
) -> M5Policy:
    torch.manual_seed(seed)
    cfg = M5Config(
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        use_intent_memory=use_intent_memory,
    )
    pol = M5Policy(cfg)
    if near_zero:
        apply_safe_near_zero_action_init(pol, gain=3e-6)
    if abs(bias_val) > 0.0:
        with torch.no_grad():
            pol.mu_head.bias.fill_(float(bias_val))
    pol.eval()
    return pol


def _make_tiny_omniplan_net(seed: int = 1234) -> AIOM2Net:
    torch.manual_seed(seed)
    net = AIOM2Net(
        d=32,
        n_layers=2,
        n_heads=4,
        d_pair=8,
        n_plan_iters=2,
        window=32,
        lags=(1, 2, 4, 8),
        lag_bins=((1, 1), (2, 2), (3, 4), (5, 8)),
        max_lag=8,
        slew_coord_version=SLEW_COORD_CAPPED_V1,
    )
    net.eval()
    return net


def _set_P_field(batch: ProcessBatch, name: str, val: torch.Tensor) -> None:
    s, e, sh = batch.lay[name]
    batch.P[:, :, s:e] = val.reshape(batch.n, batch.nseg, *sh).reshape(batch.n, batch.nseg, e - s)


def _set_T_field(batch: ProcessBatch, name: str, val: torch.Tensor) -> None:
    s, e, sh = batch.tlay[name]
    batch.T[:, :, s:e] = val.reshape(batch.n, batch.nseg, *sh).reshape(batch.n, batch.nseg, e - s)


def _make_clean_linear_batch(
    *,
    n: int = 2,
    ncv: int = 6,
    nmv: int = 3,
    seed: int = 5201,
    dead: float = 1.0,
    gain_val: float = 1.0,
    p1r: float = -0.25,
    sp_step: float = 0.0,
    quiet: bool = True,
    trip_hi: float = 8.0,
    set_trip_bounds: bool = False,
    slew_val: float = 0.25,
    integrating: bool = False,
    tint_val: float = 10.0,
) -> tuple[ProcessBatch, Any]:
    """Build a deterministic, clean, noise-free diagonal linear ProcessBatch for crisp unit tests."""
    batch = hflash_prior.build(
        n,
        seed=seed,
        dims=(ncv, nmv, 1, 1),
        family="standard_v2",
        device="cpu",
        dtype=torch.float32,
        nseg=1,
        dmax=DMAX,
        permute_slots=False,
        quiet=quiet,
    )
    batch.faults = None
    n_pair = min(ncv, nmv)
    with torch.no_grad():
        c = batch.c
        c["trk"].zero_()
        c["trk"][:, :n_pair] = 1.0
        c["zon"].zero_()
        c["dvr"].zero_()
        c["prc"].zero_()
        c["prc"][:, :n_pair] = 1.0
        c["rowm"].zero_()
        c["rowm"][:, :n_pair] = 1.0
        c["mvm"].fill_(1.0)
        c["bandf"].fill_(0.05)
        c["slew"].fill_(float(slew_val))
        c["integ"].fill_(1.0 if integrating else 0.0)
        c["lam"].zero_()
        c["nlag"].zero_()
        c["tint"].fill_(float(tint_val))
        c["rst"].zero_()
        c["aa"].zero_()
        c["warp"].zero_()
        c["c_seat"].zero_()
        c["link"].zero_()
        if "psign" in c:
            c["psign"].zero_()
        for j in range(n_pair):
            c["link"][:, j, j] = 1.0
            if "psign" in c:
                c["psign"][:, j] = 1.0 if gain_val >= 0 else -1.0

        for fn in ("fs", "fd", "wa", "p1i", "p2i", "c0i", "c1i"):
            if fn in batch.lay:
                s_f, e_f, _ = batch.lay[fn]
                batch.P[:, :, s_f:e_f].zero_()
        for fn, fill_v in (
            ("gam", 1.0),
            ("dead", float(dead)),
            ("p1r", float(p1r)),
            ("p2r", float(p1r) * 2.0),
            ("c0r", 1.0),
            ("c1r", 0.0),
            ("tlag", 1.0),
        ):
            if fn in batch.lay:
                s_f, e_f, _ = batch.lay[fn]
                batch.P[:, :, s_f:e_f].fill_(fill_v)

        ks, ke, ksh = batch.lay["K"]
        K_mat = torch.zeros((n, 1, *ksh), dtype=torch.float32)
        for j in range(n_pair):
            K_mat[:, :, j, j] = float(gain_val)
        batch.P[:, :, ks:ke] = K_mat.reshape(n, 1, -1)

        u0 = torch.full((n, nmv), 0.5, dtype=torch.float32)
        v0 = torch.full((n, ncv), 0.5, dtype=torch.float32)
        batch.start["u"] = u0.clone()
        batch.start["un"] = u0.clone()
        batch.start["ue"] = u0.clone()
        batch.start["v"] = v0.clone()
        batch.start["tgt"] = v0.clone()

        d0 = batch.params(torch.zeros((n,), dtype=torch.long))["dlev"]
        w0 = torch.cat((u0, d0), dim=1) if batch.ndq > 0 else u0
        if integrating:
            # Integrating row: v_{t+1} = v_t + (K*w + bias) / tint => equilibrium dv=0 requires K*w0 + bias = 0.
            bias_eq = -(K_mat * w0[:, None, None, :]).sum(dim=-1)
        else:
            bias_eq = v0[:, None, :] - (K_mat * w0[:, None, None, :]).sum(dim=-1)
        _set_P_field(batch, "bias", bias_eq)
        c["bias"] = bias_eq[:, 0, :].clone()

        tgt_new = v0[:, None, :].clone()
        tgt_new[:, :, :n_pair] = 0.5 + float(sp_step)
        _set_T_field(batch, "tgt", tgt_new)
        _set_T_field(batch, "rtgt", tgt_new)
        _set_T_field(batch, "lo", torch.full((n, 1, ncv), 0.5 - float(trip_hi), dtype=torch.float32))
        _set_T_field(batch, "hi", torch.full((n, 1, ncv), 0.5 + float(trip_hi), dtype=torch.float32))
        if "alo" in batch.tlay:
            _set_T_field(batch, "alo", torch.full((n, 1, ncv), 0.5 - float(trip_hi), dtype=torch.float32))
        if "ahi" in batch.tlay:
            _set_T_field(batch, "ahi", torch.full((n, 1, ncv), 0.5 + float(trip_hi), dtype=torch.float32))
        _set_T_field(batch, "cvw", torch.ones((n, 1, ncv), dtype=torch.float32))
        _set_T_field(batch, "ulo", torch.zeros((n, 1, nmv), dtype=torch.float32))
        _set_T_field(batch, "uhi", torch.ones((n, 1, nmv), dtype=torch.float32))
        if "scale" in batch.tlay:
            _set_T_field(batch, "scale", torch.full((n, 1, ncv), 0.05, dtype=torch.float32))
        if set_trip_bounds:
            c["trip_lo"] = torch.full((n, ncv), 0.5 - float(trip_hi), dtype=torch.float32)
            c["trip_hi"] = torch.full((n, ncv), 0.5 + float(trip_hi), dtype=torch.float32)

    st = hflash_reset(batch, calm=True)
    return batch, st


def _has_cached_omniplan() -> bool:
    try:
        resolve_omniplan_snapshot_dir(allow_download=False)
        return True
    except FileNotFoundError:
        return False


# ==============================================================================
# TEST 1: FrozenOmniPlanTeacher nodual parity (0.00e+00 vs 4eee8807) & step == seq (< 1e-6)
# ==============================================================================
def test_omniplan_nodual_parity_and_step_vs_seq() -> None:
    """Verify:
      1) forward_step == forward_seq (< 1e-6 FP32) on both tiny net and cached 4eee8807 snapshot.
      2) Exact 0.00e+00 bit parity against snapshot 4eee8807's own modeling_aio.py nodual forward.
      3) warmup_prefix_state + forward_seq(..., dual_mv=None) runs cleanly with finite clipped outputs.
      4) CausalTeacherBank a priori structural routing satisfies every constitutional rule.
    """
    scfg = SearchDistillConfig(batch_size=2, max_prehistory=0, use_work_order=False, seed=5101)
    tkt = sample_search_ticket(0, scfg)
    batch, st, _wo = build_batch_for_search_ticket(tkt, steps=16, device="cpu")

    # 1a. Fast tiny AIOM2Net step vs seq parity + warmup_prefix_state check
    tiny_tea = FrozenOmniPlanTeacher.from_net(_make_tiny_omniplan_net(seed=77), device="cpu")
    assert tiny_tea.PRIVILEGED is False
    assert all(not p.requires_grad for p in tiny_tea.net.parameters())

    st_run = st.clone()
    obs_list: list[dict[str, Any]] = []
    pa_list: list[torch.Tensor] = []
    step_acts: list[torch.Tensor] = []
    step_raws: list[torch.Tensor] = []
    pa = torch.zeros((batch.n, batch.nmv), dtype=torch.float32)
    omni_st = None
    for k in range(12):
        obs_k = hflash_observe(batch, st_run, k, units="normalized", unpaired=False)
        obs_list.append(obs_k)
        pa_list.append(pa.clone())
        a_exec, _auth, omni_st, a_raw = tiny_tea.step(
            obs_k, prev_act=pa, state=omni_st, units="normalized", return_raw=True
        )
        step_acts.append(a_exec)
        step_raws.append(a_raw)
        st_run, _out = hflash_step(batch, st_run, a_exec, k, unpermute=True)
        pa = a_exec

    seq_acts, _seq_auth, seq_raws = tiny_tea.relabel_sequence(
        obs_list, pa_list, units="normalized", warmup_len=0, return_raw=True
    )
    diff_tiny_exec = float((torch.stack(step_acts, dim=1) - seq_acts).abs().max().item())
    diff_tiny_raw = float((torch.stack(step_raws, dim=1) - seq_raws).abs().max().item())
    assert diff_tiny_exec < 1e-6, f"Tiny AIOM2Net forward_step vs forward_seq exec diff={diff_tiny_exec}"
    assert diff_tiny_raw < 1e-6, f"Tiny AIOM2Net forward_step vs forward_seq raw diff={diff_tiny_raw}"

    # Verify warmup_prefix_state + forward_seq(..., dual_mv=None) path
    warm_acts, warm_auth = tiny_tea.relabel_sequence(
        obs_list, pa_list, units="normalized", warmup_len=4, warmup_chunk_len=2
    )
    assert warm_acts.shape == (batch.n, 8, batch.nmv)
    assert warm_auth.shape == (batch.n, 8, batch.nmv)
    assert bool(torch.isfinite(warm_acts).all().item())

    # 1b. Real cached snapshot 4eee8807: exact 0.00e+00 bit parity + step vs seq (< 1e-6)
    if _has_cached_omniplan():
        snap_dir = resolve_omniplan_snapshot_dir(allow_download=False)
        real_tea = FrozenOmniPlanTeacher.from_pretrained(snap_dir, device="cpu", allow_download=False)
        assert real_tea.net.slew_coord_version == SLEW_COORD_CAPPED_V1
        assert all(not p.requires_grad for p in real_tea.net.parameters())

        # Load snapshot's own isolated modeling_aio.py for exact 0.00e+00 bit parity verification
        spec = importlib.util.spec_from_file_location("_snap_modeling_4eee8807", str(snap_dir / "modeling_aio.py"))
        assert spec is not None and spec.loader is not None
        snap_mod = importlib.util.module_from_spec(spec)
        saved_aio = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "aio" or k.startswith("aio.")}
        try:
            spec.loader.exec_module(snap_mod)
            snap_net = snap_mod.load(snap_dir, device="cpu")
            snap_m2 = snap_mod._N
        finally:
            for k in list(sys.modules):
                if k == "aio" or k.startswith("aio."):
                    sys.modules.pop(k, None)
            sys.modules.update(saved_aio)

        st_r = st.clone()
        obs_r_list: list[dict[str, Any]] = []
        pa_r_list: list[torch.Tensor] = []
        real_step_acts: list[torch.Tensor] = []
        pa_r = torch.zeros((batch.n, batch.nmv), dtype=torch.float32)
        st_repo = None
        st_direct = None
        st_snap = None
        max_enc_bit_diff = 0.0
        max_nodual_bit_diff = 0.0
        max_snap_diff = 0.0

        for k in range(6):
            obs_k = hflash_observe(batch, st_r, k, units="normalized", unpaired=False)
            obs_r_list.append(obs_k)
            pa_r_list.append(pa_r.clone())

            a_exec_repo, _auth_r, st_repo, a_raw_repo = real_tea.step(
                obs_k, prev_act=pa_r, state=st_repo, units="normalized", return_raw=True
            )

            # Direct repo nodual check (must be exact 0.00e+00!)
            cv_d, mv_d, pr_d, cm_d, mm_d, ss_d = encode_public_obs_m2(
                obs_k, pa_r, device=torch.device("cpu"), units="normalized", use_nominal_slew=False
            )
            with torch.no_grad():
                mu_d, _, _, _, _, st_direct = real_tea.net.forward_step(
                    cv_d, mv_d, pr_d, cm_d, mm_d, st_direct, dual_mv=None, known_no_dual=True
                )
            a_raw_direct = (torch.tanh(mu_d.float()) * mm_d * ss_d).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
            max_nodual_bit_diff = max(max_nodual_bit_diff, float((a_raw_repo - a_raw_direct).abs().max().item()))

            # Isolated snapshot 4eee8807 encoder + network check (exact 0.00e+00 encoder, < 1e-6 FP32 forward!)
            cv_s, mv_s, pr_s, cm_s, mm_s, ss_s = snap_m2.encode_public_obs_m2(
                obs_k, pa_r, device=torch.device("cpu"), units="normalized"
            )
            enc_diff = max(
                float((cv_d - cv_s).abs().max().item()),
                float((mv_d - mv_s).abs().max().item()),
                float((pr_d - pr_s).abs().max().item()),
            )
            max_enc_bit_diff = max(max_enc_bit_diff, enc_diff)
            with torch.no_grad():
                mu_s, _, _, _, _, st_snap = snap_net.forward_step(cv_s, mv_s, pr_s, cm_s, mm_s, st_snap)
            a_raw_snap = (torch.tanh(mu_s.float()) * mm_s * ss_s).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
            max_snap_diff = max(max_snap_diff, float((a_raw_repo - a_raw_snap).abs().max().item()))

            real_step_acts.append(a_exec_repo)
            st_r, _out_r = hflash_step(batch, st_r, a_exec_repo, k, unpermute=True)
            pa_r = a_exec_repo

        assert max_enc_bit_diff == 0.0, f"Expected exact 0.00e+00 encoder parity vs 4eee8807, got {max_enc_bit_diff:.3e}"
        assert max_nodual_bit_diff == 0.0, f"Expected exact 0.00e+00 nodual parity, got {max_nodual_bit_diff:.3e}"
        assert max_snap_diff < 1e-6, (
            f"Expected < 1e-6 nodual parity vs isolated snapshot 4eee8807, got {max_snap_diff:.3e}"
        )

        real_seq_acts, _ = real_tea.relabel_sequence(obs_r_list, pa_r_list, units="normalized", warmup_len=0)
        diff_real_step_seq = float((torch.stack(real_step_acts, dim=1) - real_seq_acts).abs().max().item())
        assert diff_real_step_seq < 1e-6, (
            f"Real 4eee8807 forward_step vs forward_seq diff={diff_real_step_seq:.3e} >= 1e-6"
        )

    # 1c. Verify CausalTeacherBank strict a priori structural routing rules!
    bank = CausalTeacherBank(omniplan=tiny_tea, device="cpu", seed=5001, oracle_prob=0.50)

    # Blind -> 100% OmniPlan (0% privileged) across 50 episodes
    for ep in range(50):
        asg = bank.route_apriori(domain="hflash_linear", family="standard_v2", prior_mode="none", episode_key=ep)
        assert asg.teacher_kind == "omniplan" and (not asg.privileged)

    # Complex wired (outer_pi_sp / period>1 / delay>0 / auth_schedule) -> 100% OmniPlan
    for kw in (
        dict(use_work_order=True, wiring_roles=("outer_pi_sp", "direct_actuator")),
        dict(use_work_order=True, wiring_roles=("direct_actuator",), has_period_gt1=True),
        dict(use_work_order=True, wiring_roles=("built_in_sp",), has_delay_gt0=True),
        dict(use_work_order=True, wiring_roles=("direct_actuator",), has_auth_schedule=True),
    ):
        for ep in range(20):
            asg = bank.route_apriori(domain="hflash_linear", family="standard_v2", prior_mode="full", episode_key=ep, **kw)
            assert asg.teacher_kind == "omniplan" and (not asg.privileged)

    # Partial prior default -> 100% OmniPlan; optional allow_partial_oracle=True -> ~50/50 masked OracleM2
    for pm in ("mixed", "primary_only"):
        for ep in range(20):
            asg = bank.route_apriori(domain="hflash_linear", family="standard_v2", prior_mode=pm, episode_key=ep)
            assert asg.teacher_kind == "omniplan" and (not asg.privileged)
    bank_po = CausalTeacherBank(omniplan=tiny_tea, device="cpu", seed=5001, allow_partial_oracle=True)
    po_kinds = [
        bank_po.route_apriori(domain="hflash_linear", family="standard_v2", prior_mode="mixed", episode_key=ep)
        for ep in range(60)
    ]
    assert any(a.teacher_kind == "oracle_m2" and a.partial_oracle_masked for a in po_kinds)
    assert any(a.teacher_kind == "omniplan" for a in po_kinds)

    # Fault-heavy -> 100% public teachers (NEVER oracle_m2!), 80% OmniPlan / 20% StaticMPC when unwired
    fault_asgs = [
        bank.route_apriori(domain="hflash_linear", family="multi_fault_stress", prior_mode="full", episode_key=ep)
        for ep in range(200)
    ]
    assert all((not a.privileged) and a.teacher_kind in ("omniplan", "static_mpc") for a in fault_asgs)
    mpc_frac = sum(1 for a in fault_asgs if a.teacher_kind == "static_mpc") / len(fault_asgs)
    assert 0.10 <= mpc_frac <= 0.32, f"Expected ~20% StaticMPC on unwired fault_stress, got {mpc_frac:.3f}"

    # Known-prior unwired / pure direct / pure built_in_sp (period=1, delay=0) -> deterministic ~50/50 split!
    for dom, fam in (
        ("hflash_linear", "standard_v2"),
        ("hflash_linear", "long_delay_rhp"),
        ("hflash_mech", "cstr"),
        ("hflash_comp", "comp_2z"),
        ("hflash_mother", "mother:recycle"),
    ):
        asgs = [
            bank.route_apriori(
                domain=dom,
                family=fam,
                prior_mode="full",
                use_work_order=True,
                wiring_roles=("direct_actuator", "built_in_sp"),
                has_period_gt1=False,
                has_delay_gt0=False,
                has_auth_schedule=False,
                episode_key=ep,
            )
            for ep in range(100)
        ]
        # Deterministic: re-querying gives exact same decision!
        assert asgs[0] == bank.route_apriori(
            domain=dom,
            family=fam,
            prior_mode="full",
            use_work_order=True,
            wiring_roles=("direct_actuator", "built_in_sp"),
            has_period_gt1=False,
            has_delay_gt0=False,
            has_auth_schedule=False,
            episode_key=0,
        )
        orc_frac = sum(1 for a in asgs if a.teacher_kind == "oracle_m2") / len(asgs)
        assert 0.35 <= orc_frac <= 0.65, f"Expected ~50% OracleM2 on {dom}:{fam}, got {orc_frac:.3f}"


# ==============================================================================
# TEST 2: Handback rejects babysat expert that trips under student handback!
# ==============================================================================
def test_handback_rejects_babysat_expert() -> None:
    """Synthetic integrating plant near trip ceiling:
      - Expert +0.8 move at t=0 causes a ramp that TRIPS under near-zero student handback!
      - Only survives if expert keeps counter-braking on t >= 1 (babysat!).
      - Verify handback_consistent_eval=True cleanly rejects teacher_t0 (and vetoes babysat teacher_prefix
        when Branch P won't distill all M_P ticks).
    """
    # Integrating plant: v_{t+1} = v_t + (K / tint) * (u - u_0) -> with K=4.0, p1r=-1.2, tint=2.0,
    # slew=0.25, trip_hi=0.45 (ceiling 0.95):
    #   - Holding 0 stays safely at y=0.50 forever.
    #   - Babysat (+0.8 at t=0, -0.8 at t=1) peaks at y=0.90 < 0.95 and SURVIVES if babysat!
    #   - Handback (+0.8 at t=0, then near-zero student on t >= 1) ramps past 0.95 and TRIPS at k=2!
    batch, st = _make_clean_linear_batch(
        n=2,
        ncv=4,
        nmv=2,
        seed=5202,
        dead=1.0,
        gain_val=4.0,
        p1r=-1.2,
        sp_step=0.0,
        quiet=True,
        trip_hi=0.45,
        set_trip_bounds=True,
        slew_val=0.25,
        integrating=True,
        tint_val=2.0,
    )
    # Sanity-verify that the babysat plan (+0.8, -0.8) truly survives if babysat while +0.8 alone trips!
    st_bs = st.clone()
    for k_bs, a_bs in enumerate((0.8, -0.8, 0.0, 0.0, 0.0, 0.0)):
        st_bs, _ = hflash_step(batch, st_bs, torch.full((2, 2), a_bs), k_bs, calm=True, unpermute=True)
    assert not bool(st_bs.tripped.any().item()), "Babysat (+0.8, -0.8) plan must survive when counter-braked!"
    pol = _make_tiny_m5_policy(use_intent_memory=True, seed=5202, near_zero=True)

    teacher_act_0 = torch.full((2, 2), 0.8, dtype=torch.float32)
    # Babysat plan: push +0.8 at t=0, then immediately counter-brake -0.8 at t=1 so u returns to 0.5!
    teacher_plan = torch.zeros((2, 6, 2), dtype=torch.float32)
    teacher_plan[:, 0, :] = 0.8
    teacher_plan[:, 1, :] = -0.8

    # Case A: persist_revise_distill=False -> Tier-2 masked False, teacher_t0 MUST trip and be rejected!
    cfg_t1 = SearchConfig(
        n_candidates=10,
        cem_rounds=1,
        horizon_ticks=12,
        n_belief_worlds=1,
        resample_future_disturbances=False,
        persist_revise_distill=False,
        handback_consistent_eval=True,
        handback_t0_trip_veto=True,
        use_bf16=False,
    )
    res_t1 = search_at_fork(
        pol,
        batch,
        st,
        fork_tick=0,
        cfg=cfg_t1,
        search_seed=5202,
        calm=True,
        teacher_act_0=teacher_act_0,
        teacher_plan=teacher_plan,
        teacher_valid_u=torch.ones((2,), dtype=torch.bool),
        device="cpu",
    )
    idx_tea0 = res_t1.cand_kinds.index("teacher_t0")
    assert not bool(res_t1.cand_survived[:, idx_tea0].any().item()), (
        "Babysat teacher_t0 (+0.8) MUST trip under near-zero student handback!"
    )
    assert bool(res_t1.cand_survived[:, 0].all().item()), "student (near-zero) must survive!"
    assert bool(res_t1.cand_survived[:, 1].all().item()), "hold_1step must survive!"
    assert bool((res_t1.best_idx != idx_tea0).all().item()), "teacher_t0 MUST be rejected!"
    assert float(res_t1.best_action.abs().max().item()) < 0.25, (
        f"Best action should stay safe near 0, got {res_t1.best_action}"
    )

    # Case B: persist_revise_distill=True with a teacher_plan that ALSO fails (e.g. still drifts into trip)
    bad_plan = torch.zeros((2, 6, 2), dtype=torch.float32)
    bad_plan[:, 0, :] = 0.8
    bad_plan[:, 1, :] = 0.2
    cfg_t2 = SearchConfig(
        n_candidates=12,
        cem_rounds=1,
        horizon_ticks=12,
        n_belief_worlds=1,
        resample_future_disturbances=False,
        persist_revise_distill=True,
        persist_chunk_len=6,
        handback_consistent_eval=True,
        handback_t0_trip_veto=True,
        use_bf16=False,
    )
    res_t2 = search_at_fork(
        pol,
        batch,
        st,
        fork_tick=0,
        cfg=cfg_t2,
        search_seed=5202,
        calm=True,
        teacher_act_0=teacher_act_0,
        teacher_plan=bad_plan,
        teacher_valid_u=torch.ones((2,), dtype=torch.bool),
        device="cpu",
    )
    idx_teap = res_t2.cand_kinds.index("teacher_prefix")
    assert bool((res_t2.best_idx != idx_tea0).all().item())
    assert bool((res_t2.best_idx != idx_teap).all().item())
    assert res_t2.stats["handback_t0_veto_frac"] == 1.0


# ==============================================================================
# TEST 3: Handback Tier-1 preserves Branch P (M_P=6..10), Branch R, Branch W & intent_h parity!
# ==============================================================================
def test_handback_tier1_preserves_branch_p_r_w() -> None:
    """Verify:
      1) When a Tier-1 (`exec_len=1`) winner wins on an active non-blind unit, Branch P does NOT
         collapse to M_P=1 — it rolls M_P=6..10 ticks under closed-loop pi_theta, preserving
         Branch R + bit-exact intent_h prefix parity!
      2) When hold_1step / hold_prefix wins on a calm unit, Branch W fires cleanly with bit-exact
         intent_h prefix parity!
      3) All Tier-2 candidates strictly satisfy exec_len <= M_P.
    """
    # Unit 0: active setpoint step (+1.2) -> Tier-1 teacher_t0 beats near-zero student cleanly!
    # Unit 1: calm settled (sp=0, err=0) with slightly biased policy -> hold_1step / hold_prefix beats moving!
    batch_act, st_act = _make_clean_linear_batch(
        n=2, ncv=4, nmv=2, seed=5301, dead=1.0, gain_val=1.5, p1r=-0.35, sp_step=0.25, quiet=True, trip_hi=4.0, slew_val=0.08
    )
    pol_act = _make_tiny_m5_policy(use_intent_memory=True, seed=5301, near_zero=True)

    # Pass ONLY teacher_act_0 (no teacher_plan) so the strong Tier-1 teacher_t0 (+0.6) wins cleanly!
    # Also test WITH teacher_plan capped <= M_P separately below.
    cfg_pr = SearchConfig(
        n_candidates=12,
        cem_rounds=1,
        horizon_ticks=16,
        n_belief_worlds=1,
        resample_future_disturbances=False,
        persist_revise_distill=True,
        persist_chunk_len=6,
        persist_long_delay_chunk_len=10,
        persist_midpoint_check=True,
        revise_counterfactual_prob=1.0,
        wakeup_counterfactual_prob=1.0,
        revise_tail_len=3,
        handback_consistent_eval=True,
        handback_t0_trip_veto=True,
        use_bf16=False,
    )
    res_act = search_at_fork(
        pol_act,
        batch_act,
        st_act,
        fork_tick=0,
        cfg=cfg_pr,
        search_seed=5301,
        calm=True,
        teacher_act_0=torch.full((2, 2), 0.7, dtype=torch.float32),
        teacher_plan=None,
        teacher_valid_u=torch.ones((2,), dtype=torch.bool),
        device="cpu",
    )
    assert res_act.stats["handback_consistent_eval"] == 1.0
    assert res_act.stats["handback_cand_exec_len_max_tier2"] <= 6, (
        f"Tier-2 exec_len must be <= M_P=6, got {res_act.stats['handback_cand_exec_len_max_tier2']}"
    )
    assert res_act.chunk_valid_mask is not None and res_act.chunk_obs_v2 is not None
    mp_lens = res_act.chunk_valid_mask.sum(dim=-1)
    assert bool((mp_lens >= 6).all().item()), (
        f"Tier-1 winner MUST preserve Branch P M_P=6 (not collapse to 1!), got mp_lens={mp_lens.tolist()}, "
        f"best_idx={res_act.best_idx.tolist()}, kinds={[res_act.cand_kinds[i] for i in res_act.best_idx.tolist()]}"
    )
    # Branch R must trigger on active improving units!
    assert res_act.stats["revise_trigger_frac"] > 0.0
    assert res_act.rev_shock_tau is not None and res_act.rev_obs_v2 is not None

    # Verify bit-exact intent_h prefix parity between Branch P and Branch R at tau=0 (and tau=1 when tau_s==2)
    obs0 = hflash_observe(batch_act, st_act, 0, units="normalized", unpaired=False)
    prior_b = build_prior_v2_from_public_obs(obs0, is_paired=True, device=torch.device("cpu"), unbatched=False)
    dt_b = obs0["dt"].float().reshape(2)
    obs_v2_0, _ = build_obs_v2_from_public_obs(
        obs0,
        mv_req=torch.zeros((2, 2)),
        state=init_obs_v2_state(2, 4, 2, device=torch.device("cpu")),
        units="normalized",
        device=torch.device("cpu"),
    )
    with torch.no_grad():
        _, _, st_p0 = pol_act.step_act(obs_v2_0, prior_b, dt_b, pol_act.init_state(2, 4, 2, device=torch.device("cpu")))
        _, _, st_r0 = pol_act.step_act(obs_v2_0, prior_b, dt_b, pol_act.init_state(2, 4, 2, device=torch.device("cpu")))
    assert st_p0.intent_h is not None and st_r0.intent_h is not None
    assert float((st_p0.intent_h - st_r0.intent_h).abs().max().item()) == 0.0

    # If any unit won Branch R with tau_s == 2, verify tau=1 obs_v2 and intent_h match Branch P bit-for-bit!
    for u_i in range(2):
        ts_u = int(res_act.rev_shock_tau[u_i].item())
        if ts_u == 2:
            obs_p1 = res_act.chunk_obs_v2[0]
            obs_r1 = res_act.rev_obs_v2[0]
            assert float((obs_p1.cv_feat[u_i] - obs_r1.cv_feat[u_i]).abs().max().item()) < 1e-6
            assert float((obs_p1.mv_feat[u_i] - obs_r1.mv_feat[u_i]).abs().max().item()) < 1e-6
            with torch.no_grad():
                _, _, st_p1 = pol_act.step_act(obs_p1, prior_b, dt_b, st_p0.clone())
                _, _, st_r1 = pol_act.step_act(obs_r1, prior_b, dt_b, st_r0.clone())
            assert st_p1.intent_h is not None and st_r1.intent_h is not None
            assert float((st_p1.intent_h[u_i] - st_r1.intent_h[u_i]).abs().max().item()) < 1e-6

    # Calm/Hold root with moving policy -> hold_1step / hold_prefix wins -> Branch W fires cleanly!
    batch_calm, st_calm = _make_clean_linear_batch(
        n=2, ncv=4, nmv=2, seed=5302, dead=1.0, gain_val=1.5, p1r=-0.35, sp_step=0.0, quiet=True, trip_hi=4.0, slew_val=0.08
    )
    pol_noisy = _make_tiny_m5_policy(use_intent_memory=True, seed=5302, near_zero=True, bias_val=0.35)
    res_calm = search_at_fork(
        pol_noisy,
        batch_calm,
        st_calm,
        fork_tick=0,
        cfg=cfg_pr,
        search_seed=5302,
        calm=True,
        device="cpu",
    )
    assert res_calm.stats["hold_win_frac"] > 0.0, "hold_1step or hold_prefix must win on calm plant with biased policy!"
    assert res_calm.stats["wakeup_trigger_frac"] > 0.0, (
        "Branch W (wakeup) must trigger on hold_1step / hold_prefix winners!"
    )
    assert res_calm.chunk_valid_mask is not None
    assert bool((res_calm.chunk_valid_mask.sum(dim=-1) >= 6).all().item())


# ==============================================================================
# TEST 4: Art. 3 Blind Sign-Flip Invariance EVEN WITH Privileged Teacher Passed!
# ==============================================================================
def test_art3_blind_sign_flip_invariance_with_teacher() -> None:
    """Flip hidden unknown K -> -K on blind root while passing a privileged sign-flipping
    `teacher_act_0` & `teacher_plan` + `use_belief_grad_proposal=True` + `persist_revise_distill=True`:
      - Verify `< 1e-5` invariance on cand_q, best_action, cand_weights, sample_confidence!
      - Verify zero privileged sign leakage, M_P == 1, ZERO Branch R, ZERO Branch W!
    """
    b_pos, st_pos = _make_clean_linear_batch(
        n=2, ncv=4, nmv=2, seed=5401, dead=1.0, gain_val=1.5, p1r=-0.30, sp_step=0.20, quiet=True, slew_val=0.08
    )
    b_neg, st_neg = _make_clean_linear_batch(
        n=2, ncv=4, nmv=2, seed=5401, dead=1.0, gain_val=-1.5, p1r=-0.30, sp_step=0.20, quiet=True, slew_val=0.08
    )
    # Public obs at t=0 MUST be bit-identical when unpaired_obs=True!
    obs_p0 = hflash_observe(b_pos, st_pos, 0, units="normalized", unpaired=True)
    obs_n0 = hflash_observe(b_neg, st_neg, 0, units="normalized", unpaired=True)
    assert float((obs_p0["cv_value"] - obs_n0["cv_value"]).abs().max().item()) == 0.0
    assert float((obs_p0["gain_sign"] - obs_n0["gain_sign"]).abs().max().item()) == 0.0

    pol = _make_tiny_m5_policy(use_intent_memory=True, seed=5401, near_zero=True)
    cfg_hb = SearchConfig(
        n_candidates=14,
        cem_rounds=1,
        horizon_ticks=12,
        n_belief_worlds=2,
        resample_future_disturbances=True,
        use_belief_grad_proposal=True,
        diff_grad_horizon=8,
        diff_multi_knot=True,
        persist_revise_distill=True,
        persist_chunk_len=6,
        revise_counterfactual_prob=1.0,
        wakeup_counterfactual_prob=1.0,
        handback_consistent_eval=True,
        handback_t0_trip_veto=True,
        use_bf16=False,
    )

    # Deliberately pass a PRIVILEGED sign-flipping teacher action & plan!
    tea_pos = torch.full((2, 2), 0.85, dtype=torch.float32)
    tea_neg = torch.full((2, 2), -0.85, dtype=torch.float32)
    tplan_pos = torch.full((2, 6, 2), 0.85, dtype=torch.float32)
    tplan_neg = torch.full((2, 6, 2), -0.85, dtype=torch.float32)

    res_pos = search_at_fork(
        pol,
        b_pos,
        st_pos,
        fork_tick=0,
        cfg=cfg_hb,
        unpaired_obs=True,
        search_seed=5401,
        calm=True,
        teacher_act_0=tea_pos,
        teacher_plan=tplan_pos,
        teacher_valid_u=torch.ones((2,), dtype=torch.bool),
        device="cpu",
    )
    res_neg = search_at_fork(
        pol,
        b_neg,
        st_neg,
        fork_tick=0,
        cfg=cfg_hb,
        unpaired_obs=True,
        search_seed=5401,
        calm=True,
        teacher_act_0=tea_neg,
        teacher_plan=tplan_neg,
        teacher_valid_u=torch.ones((2,), dtype=torch.bool),
        device="cpu",
    )

    assert bool((res_pos.belief_entropy > 0.05).all().item())
    assert bool((res_neg.belief_entropy > 0.05).all().item())

    q_diff = float((res_pos.cand_q - res_neg.cand_q).abs().max().item())
    act_diff = float((res_pos.best_action - res_neg.best_action).abs().max().item())
    w_diff = float((res_pos.cand_weights - res_neg.cand_weights).abs().max().item())
    conf_diff = float((res_pos.sample_confidence - res_neg.sample_confidence).abs().max().item())

    assert q_diff < 1e-5, f"Art. 3 blind Q sign-flip diff={q_diff:.3e} >= 1e-5"
    assert act_diff < 1e-5, f"Art. 3 blind best_action sign-flip diff={act_diff:.3e} >= 1e-5"
    assert w_diff < 1e-5, f"Art. 3 blind cand_weights sign-flip diff={w_diff:.3e} >= 1e-5"
    assert conf_diff < 1e-5, f"Art. 3 blind sample_confidence sign-flip diff={conf_diff:.3e} >= 1e-5"

    # Zero privileged sign leakage: teacher_act_0 (+/-0.85) MUST be quarantined!
    assert float((res_pos.best_action - tea_pos).abs().max().item()) > 0.25
    assert float((res_neg.best_action - tea_neg).abs().max().item()) > 0.25

    # Strict M_P == 1, ZERO Branch R, ZERO Branch W on blind roots!
    assert res_pos.chunk_valid_mask is not None
    assert bool((res_pos.chunk_valid_mask.sum(dim=-1) == 1).all().item())
    assert res_pos.rev_valid_mask is None or (not bool(res_pos.rev_valid_mask.any().item()))
    assert res_pos.stats["revise_trigger_frac"] == 0.0
    assert res_pos.stats["wakeup_trigger_frac"] == 0.0


# ==============================================================================
# TEST 5: Silent Sensor Fault `obs_clean_mask` Blocks Privileged OracleM2!
# ==============================================================================
def test_silent_fault_obs_clean_mask_blocks_privileged_oracle() -> None:
    """Verify silent sensor freeze (`FAULT_FREEZE`) and drift (`FAULT_DRIFT`) with `cv_known == 1`
    strictly zero `obs_clean_mask` for `OracleM2` while keeping public `OmniPlan` & `StaticMPC` active.
    """
    batch, st = _make_clean_linear_batch(n=3, ncv=4, nmv=2, seed=5501, quiet=True)
    # Attach explicit FaultSpec:
    #   unit 0: clean (active=False)
    #   unit 1: FAULT_FREEZE on CV 0 during ticks [2, 10)
    #   unit 2: FAULT_DRIFT  on CV 1 during ticks [2, 10)
    active = torch.tensor([[False], [True], [True]], dtype=torch.bool)
    kind = torch.tensor([[0], [FAULT_FREEZE], [FAULT_DRIFT]], dtype=torch.long)
    k0 = torch.tensor([[0], [2], [2]], dtype=torch.long)
    dur = torch.tensor([[0], [8], [8]], dtype=torch.long)
    row_mask = torch.zeros((3, 1, 4), dtype=torch.bool)
    row_mask[1, 0, 0] = True
    row_mask[2, 0, 1] = True
    mv_mask = torch.zeros((3, 1, 2), dtype=torch.bool)
    param = torch.tensor([[0.0], [0.0], [1.5]], dtype=torch.float32)
    flagged = torch.zeros((3, 1), dtype=torch.bool)
    batch.faults = FaultSpec(
        active=active,
        kind=kind,
        k0=k0,
        dur=dur,
        row_mask=row_mask,
        mv_mask=mv_mask,
        param=param,
        flagged=flagged,
    )

    zero_act = torch.zeros((3, 2), dtype=torch.float32)
    # Step to k=4 (strictly inside [2, 10))
    for k in range(4):
        st, _ = hflash_step(batch, st, zero_act, k, unpermute=True)
    obs_k4 = hflash_observe(batch, st, 4, units="normalized", unpaired=False)
    # Silent faults keep cv_known == 1!
    assert float(obs_k4["cv_known"][1, 0].item()) == 1.0
    assert float(obs_k4["cv_known"][2, 1].item()) == 1.0

    m_orc = compute_obs_clean_mask(batch, st, obs_k4, 4, teacher_kind="oracle_m2")
    m_omni = compute_obs_clean_mask(batch, st, obs_k4, 4, teacher_kind="omniplan")
    m_mpc = compute_obs_clean_mask(batch, st, obs_k4, 4, teacher_kind="static_mpc")

    assert m_orc.tolist() == [True, False, False], f"Expected [True, False, False] for OracleM2, got {m_orc.tolist()}"
    assert m_omni.tolist() == [True, True, True], f"Public OmniPlan must stay active, got {m_omni.tolist()}"
    assert m_mpc.tolist() == [True, True, True], f"Public StaticMPC must stay active, got {m_mpc.tolist()}"

    # Step past fault expiry (k=12 > 2+8=10) -> OracleM2 clean mask recovers cleanly!
    for k in range(4, 12):
        st, _ = hflash_step(batch, st, zero_act, k, unpermute=True)
    obs_k12 = hflash_observe(batch, st, 12, units="normalized", unpaired=False)
    m_orc_after = compute_obs_clean_mask(batch, st, obs_k12, 12, teacher_kind="oracle_m2")
    assert m_orc_after.tolist() == [True, True, True]

    # Also verify Art. 3 identifiability mask zeroes unknown prior for OracleM2 while keeping OmniPlan active!
    prior_none = build_prior_v2_from_public_obs(obs_k4, is_paired=False, device=torch.device("cpu"), unbatched=False)
    art3_orc_blind = compute_art3_identifiable_mask(prior_none, teacher_kind="oracle_m2", prior_mode="none")
    art3_omni_blind = compute_art3_identifiable_mask(prior_none, teacher_kind="omniplan", prior_mode="none")
    assert not bool(art3_orc_blind.any().item())
    assert bool(art3_omni_blind.all().item())


# ==============================================================================
# TEST 6: V4.3 Bit-Exact Backward Compatibility & Pure-Neural Deploy Export!
# ==============================================================================
def test_v43_bit_exact_compat_and_deploy_export(tmp_path: Path) -> None:
    """Verify:
      1) Default SearchConfig().handback_consistent_eval is False and stays bit-exact even if
         optional teacher_act_0 is passed.
      2) Stage 1 default config builds 25.65M `AIO M.5.26M.PureNeural` (`medium` + intent memory).
      3) Stage 1 exported `actor.pt` loads via `load_m5_deploy_checkpoint` AND `M5ControlV1Adapter`
         with ZERO forbidden teacher/oracle/critic/aux keys!
    """
    # Default flags check
    sc_def = SearchConfig()
    assert sc_def.handback_consistent_eval is False
    assert sc_def.handback_t0_trip_veto is True

    # Stage 1 V5.1 default architecture check: medium + clean_readout=True + no intent/refine = 21.42M
    s1_def = Stage1DaggerConfig()
    m5_def = s1_def.to_m5_config()
    assert m5_def.clean_readout is True
    assert m5_def.use_intent_memory is False
    assert m5_def.dims[-1] == 0
    assert m5_model_name(m5_def) == "AIO M.5.21M.PureNeural"
    assert 20_500_000 <= m5_model_size(m5_def) <= 22_000_000
    # Legacy architecture remains 100% preserved via clean_readout=False + use_intent_memory=True
    m5_legacy = Stage1DaggerConfig(clean_readout=False, use_intent_memory=True).to_m5_config()
    assert m5_model_name(m5_legacy) == "AIO M.5.26M.PureNeural"
    assert m5_model_size(m5_legacy) == 25_649_796

    # Bit-exact compat check on legacy V4.3 path (handback_consistent_eval=False)
    batch, st = _make_clean_linear_batch(n=2, ncv=4, nmv=2, seed=5601, sp_step=0.6, quiet=True)
    pol = _make_tiny_m5_policy(use_intent_memory=True, seed=5601, near_zero=True)
    cfg_v43 = SearchConfig(
        n_candidates=12,
        cem_rounds=1,
        horizon_ticks=12,
        n_belief_worlds=1,
        resample_future_disturbances=False,
        compact_candidate_bank=True,
        persist_revise_distill=True,
        persist_chunk_len=6,
        handback_consistent_eval=False,
        use_bf16=False,
    )
    r_base = search_at_fork(pol, batch, st, fork_tick=0, cfg=cfg_v43, search_seed=5601, calm=True, device="cpu")
    r_with_t = search_at_fork(
        pol,
        batch,
        st,
        fork_tick=0,
        cfg=cfg_v43,
        search_seed=5601,
        calm=True,
        teacher_act_0=torch.full((2, 2), 0.9),
        teacher_plan=torch.full((2, 6, 2), 0.9),
        teacher_valid_u=torch.ones((2,), dtype=torch.bool),
        device="cpu",
    )
    assert float((r_base.cand_q - r_with_t.cand_q).abs().max().item()) == 0.0
    assert float((r_base.best_action - r_with_t.best_action).abs().max().item()) == 0.0
    assert float((r_base.cand_weights - r_with_t.cand_weights).abs().max().item()) == 0.0
    assert "handback_consistent_eval" not in r_base.stats

    # Stage 1 tiny export -> load_m5_deploy_checkpoint + M5ControlV1Adapter!
    tiny_tea = FrozenOmniPlanTeacher.from_net(_make_tiny_omniplan_net(seed=91), device="cpu")
    bank = CausalTeacherBank(omniplan=tiny_tea, device="cpu", seed=5601, oracle_prob=0.5)
    s1_cfg = Stage1DaggerConfig(
        out_dir=str(tmp_path / "stage1_export"),
        size="tiny",
        use_intent_memory=True,
        stage1a_iters=1,
        stage1b_iters=1,
        batch_size=2,
        episode_steps=8,
        max_prehistory=0,
        use_work_order=False,
        use_mother_graph=False,
        updates_per_iter=1,
        seq_chunk_len=8,
        use_aux_sysid=True,
        w_aux=0.05,
        w_val=0.25,
        eval_every=0,
        full_eval_every=0,
        save_every=1,
        device="cpu",
        seed=5601,
    )
    out = M5Stage1DaggerTrainer(s1_cfg, teacher_bank=bank).train()
    actor_path = Path(out["actor_ckpt"])
    assert actor_path.is_file()

    raw_ckpt = torch.load(actor_path, map_location="cpu", weights_only=True)
    for top_k in raw_ckpt.keys():
        lk = str(top_k).lower()
        for frag in FORBIDDEN_DEPLOY_KEY_SUBSTRINGS:
            assert frag not in lk, f"Forbidden top-level key {top_k!r} found in actor.pt!"
    for k in raw_ckpt["state_dict"].keys():
        lk = str(k).lower()
        for frag in FORBIDDEN_DEPLOY_KEY_SUBSTRINGS:
            assert frag not in lk, f"Forbidden state_dict key {k!r} found in actor.pt!"

    loaded_pol, loaded_meta = load_m5_deploy_checkpoint(actor_path, device="cpu")
    assert isinstance(loaded_pol, M5Policy)
    assert loaded_meta["params"] == m5_model_size(s1_cfg.to_m5_config())

    # Smoke live M5ControlV1Adapter.from_checkpoint on a real wired Hflash point_table!
    wired_tkt = SearchTicket(
        iter_idx=0,
        domain="hflash_linear",
        domain_draw_idx=0,
        family="standard_v2",
        shape="12x5",
        dims=(12, 5, 2, 2),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode="full",
        prehistory_steps=0,
        prehistory_mode="cold_start",
        quiet=True,
        use_work_order=True,
        batch_size=1,
        env_seed=156010,
        wo_seed=156010,
        search_seed=156010,
    )
    w_batch, w_st, _ = build_batch_for_search_ticket(wired_tkt, steps=8, device="cpu")
    obs0_p = hflash_observe(w_batch, w_st, 0, units="physical", unpaired=False)
    pt = build_v1_point_table_from_wiring("stage1_v5_test", w_batch, obs0_p, episode=0, units="physical")
    adapter = M5ControlV1Adapter.from_checkpoint(pt, actor_path, device="cpu", decision_mode="shadow")
    assert adapter.PRIVILEGED is False
    t0 = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    dt0_s = float(obs0_p["dt"].reshape(-1)[0].item())
    evs0 = build_v1_events_from_wiring(w_batch, obs0_p, w_st, episode=0, ts=t0, dt_s=dt0_s)
    adapter.ingest(evs0)
    dec0 = adapter.suggest(t0)
    assert isinstance(dec0, dict)
    assert dec0.get("interface_version") == "aio.control/v1"
    assert isinstance(dec0.get("moves"), dict) and len(dec0["moves"]) > 0
    # Verify ComputeLedger JSON/checkpoint serialization round-trip inside last.pt!
    last_ck = torch.load(Path(out["last_ckpt"]), map_location="cpu", weights_only=False)
    ledger_rt = ComputeLedger.from_dict(last_ck["compute_ledger"])
    assert ledger_rt.gpu_hours_teacher > 0.0
    assert ledger_rt.gpu_hours_train >= ledger_rt.gpu_hours_teacher


# ==============================================================================
# TEST 7: CPU `tiny` 10-Step Stage 1a + Stage 1b DAgger + Handback Search Smoke!
# ==============================================================================
def test_stage1_dagger_cpu_tiny_smoke(tmp_path: Path) -> None:
    """End-to-end 10-step Stage 1a (6 iters) + Stage 1b DAgger (4 iters) + handback search smoke:
      - Lowers real Hflash closed-loop loss by >= 15% with 0 trips!
      - Verifies ComputeLedger tracks `gpu_hours_teacher > 0` inside `gpu_hours_train`!
      - Verifies `--resume` restores step & ComputeLedger monotonically!
    """
    # Fixed held-out real Hflash 12x5 linear evaluation batch (64 ticks, strictly disjoint from train seeds!)
    eval_ticket = SearchTicket(
        iter_idx=999,
        domain="hflash_linear",
        domain_draw_idx=0,
        family="standard_v2",
        shape="12x5",
        dims=(12, 5, 2, 2),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode="full",
        prehistory_steps=0,
        prehistory_mode="cold_start",
        quiet=False,
        use_work_order=False,
        batch_size=4,
        env_seed=150037,
        wo_seed=150037,
        search_seed=150037,
    )
    eval_steps = 64
    eval_batch, eval_st0, _ = build_batch_for_search_ticket(eval_ticket, steps=eval_steps, device="cpu")

    @torch.no_grad()
    def _eval_closed_loop(pol: M5Policy) -> tuple[float, int]:
        pol.eval()
        st = eval_st0.clone()
        b_n, ncv, nmv = eval_batch.n, eval_batch.ncv, eval_batch.nmv
        obs0 = hflash_observe(eval_batch, st, 0, units="normalized", unpaired=False)
        prior = build_prior_v2_from_public_obs(obs0, is_paired=True, device=torch.device("cpu"), unbatched=False)
        dt = obs0["dt"].float().reshape(b_n)
        obs_st = init_obs_v2_state(b_n, ncv, nmv, device=torch.device("cpu"))
        m5_st = pol.init_state(b_n, ncv, nmv, device=torch.device("cpu"))
        prev_exec = torch.zeros((b_n, nmv), dtype=torch.float32)
        losses: list[torch.Tensor] = []
        for k in range(eval_steps):
            obs_k = hflash_observe(eval_batch, st, k, units="normalized", unpaired=False)
            ov2, obs_st = build_obs_v2_from_public_obs(
                obs_k, mv_req=prev_exec, state=obs_st, units="normalized", device=torch.device("cpu")
            )
            mu_k, _, m5_st = pol.step_act(ov2, prior, dt, m5_st)
            _, a_exec = compute_public_write_auth_and_clip(
                obs_k, mu_k.float().clamp(-1.0, 1.0), device=torch.device("cpu"), unbatched=False
            )
            st, out_k = hflash_step(eval_batch, st, a_exec, k, unpermute=True)
            losses.append(out_k.loss.float().clamp(0.0, 100.0))
            prev_exec = a_exec
        trips = int((st.fail | st.tripped).sum().item())
        mean_loss = float(torch.stack(losses, dim=1).mean().item())
        return mean_loss, trips

    # Use real cached 4eee8807 OmniPlan when present (50/50 with OracleM2!), else OracleM2 + tiny net
    if _has_cached_omniplan():
        omni_tea = FrozenOmniPlanTeacher.from_pretrained(device="cpu", allow_download=False)
        oracle_p = 0.50
    else:
        omni_tea = FrozenOmniPlanTeacher.from_net(_make_tiny_omniplan_net(seed=5701), device="cpu")
        oracle_p = 1.00

    bank = CausalTeacherBank(omniplan=omni_tea, device="cpu", seed=5701, oracle_prob=oracle_p)

    # Ticket sampler drawing fresh known-prior 12x5 standard_v2 linear episodes (strictly disjoint seeds!)
    def _smoke_ticket_sampler(iter_idx: int, _tcfg: SearchDistillConfig) -> SearchTicket:
        return SearchTicket(
            iter_idx=int(iter_idx),
            domain="hflash_linear",
            domain_draw_idx=int(iter_idx),
            family="standard_v2",
            shape="12x5",
            dims=(12, 5, 2, 2),
            comp_z=None,
            comp_topology=None,
            mother_topology=None,
            prior_mode="full",
            prehistory_steps=(4 if (iter_idx % 2 == 1) else 0),
            prehistory_mode=("prbs" if (iter_idx % 2 == 1) else "cold_start"),
            quiet=False,
            use_work_order=False,
            batch_size=8,
            env_seed=160000 + int(iter_idx) * 37,
            wo_seed=160000 + int(iter_idx) * 37,
            search_seed=160000 + int(iter_idx) * 37,
        )

    cfg = Stage1DaggerConfig(
        out_dir=str(tmp_path / "stage1_smoke"),
        size="tiny",
        use_intent_memory=True,
        window=32,
        patch=8,
        refresh=4,
        stage1a_iters=8,
        stage1b_iters=4,
        batch_size=8,
        episode_steps=32,
        max_prehistory=4,
        use_work_order=False,
        use_mother_graph=False,
        dagger_sigma_scale=0.05,
        replay_capacity_trajs=12,
        updates_per_iter=8,
        seq_chunk_len=32,
        lr=3e-4,
        huber_beta=0.05,
        ema_tau=0.35,
        use_aux_sysid=True,
        w_aux=0.05,
        w_val=0.25,
        eval_every=0,
        full_eval_every=0,
        save_every=5,
        log_every=0,
        device="cpu",
        seed=5701,
        stop_after=11,
    )
    trainer = M5Stage1DaggerTrainer(cfg, teacher_bank=bank, ticket_sampler=_smoke_ticket_sampler)
    loss_before, trips_before = _eval_closed_loop(trainer.ema_policy)
    assert trips_before == 0

    mid_summary = trainer.train()
    assert mid_summary["completed_step"] == 11
    mid_led = mid_summary["compute_ledger"]

    # Resume from last.pt via resume="AUTO" to complete step 12 and verify monotonic ComputeLedger!
    cfg_resume = Stage1DaggerConfig(
        out_dir=str(tmp_path / "stage1_smoke"),
        size="tiny",
        use_intent_memory=True,
        window=32,
        patch=8,
        refresh=4,
        stage1a_iters=8,
        stage1b_iters=4,
        batch_size=8,
        episode_steps=32,
        max_prehistory=4,
        use_work_order=False,
        use_mother_graph=False,
        dagger_sigma_scale=0.05,
        replay_capacity_trajs=12,
        updates_per_iter=8,
        seq_chunk_len=32,
        lr=3e-4,
        huber_beta=0.05,
        ema_tau=0.35,
        use_aux_sysid=True,
        w_aux=0.05,
        w_val=0.25,
        eval_every=0,
        full_eval_every=0,
        save_every=5,
        log_every=0,
        device="cpu",
        seed=5701,
        resume="AUTO",
        stop_after=None,
    )
    trainer_resumed = M5Stage1DaggerTrainer(cfg_resume, teacher_bank=bank, ticket_sampler=_smoke_ticket_sampler)
    summary = trainer_resumed.train()
    assert summary["completed_step"] == 12

    loss_after, trips_after = _eval_closed_loop(trainer_resumed.ema_policy)
    rel_drop = (loss_before - loss_after) / max(1e-9, loss_before)

    assert trips_after == 0, f"Expected 0 trips after Stage 1a+1b smoke, got {trips_after}"
    assert rel_drop >= 0.15, (
        f"Expected >= 15% real-Hflash closed-loop loss reduction after Stage 1a+1b smoke, "
        f"got before={loss_before:.4f}, after={loss_after:.4f} (drop={rel_drop:.2%})"
    )

    # Verify ComputeLedger tracks gpu_hours_teacher > 0 STRICTLY INSIDE gpu_hours_train & resumes monotonically!
    led = summary["compute_ledger"]
    assert led["gpu_hours_teacher"] > mid_led["gpu_hours_teacher"] > 0.0
    assert led["gpu_hours_student"] > mid_led["gpu_hours_student"] > 0.0
    assert led["gpu_hours_train"] > mid_led["gpu_hours_train"] > 0.0
    assert led["gpu_hours_train"] > led["gpu_hours_teacher"]
    assert abs(
        led["gpu_hours_train"]
        - (
            led["t_env_build_s"]
            + led["t_teacher_omniplan_s"]
            + led["t_teacher_hflash_s"]
            + led["t_student_rollout_s"]
            + led["t_fork_search_s"]
            + led["t_student_update_s"]
        )
        / 3600.0
    ) < 1e-12
    assert 0.0 < led["teacher_compute_frac"] < 1.0
    assert (led["cum_teacher_ticks_omniplan"] + led["cum_teacher_ticks_hflash"]) > 0
    assert led["cum_student_env_ticks"] > 0

    # Verify metrics.jsonl recorded both 1a and 1b phases + disagreement metrics on 1b
    rows = [json.loads(line) for line in (tmp_path / "stage1_smoke" / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 12
    assert [r["phase"] for r in rows] == ["1a"] * 8 + ["1b"] * 4
    assert any(r["disagreement_rms"] > 0.0 for r in rows[8:])

    # Verify Stage 2 handback-consistent fork search runs cleanly right on top of the Stage 1 student!
    obs_e0 = hflash_observe(eval_batch, eval_st0, 0, units="normalized", unpaired=False)
    oracle_ad = bank.make_oracle_adapter(eval_batch)
    tea_a0, _, tea_plan = oracle_ad.step(eval_batch, eval_st0, obs_e0, 0, device="cpu", plan_len=6)
    res_s2 = search_at_fork(
        trainer_resumed.ema_policy,
        eval_batch,
        eval_st0,
        fork_tick=0,
        cfg=SearchConfig(
            n_candidates=12,
            horizon_ticks=12,
            n_belief_worlds=1,
            persist_revise_distill=True,
            persist_chunk_len=6,
            handback_consistent_eval=True,
            handback_t0_trip_veto=True,
            use_bf16=False,
        ),
        search_seed=5701,
        teacher_act_0=tea_a0,
        teacher_plan=tea_plan,
        teacher_valid_u=torch.ones((eval_batch.n,), dtype=torch.bool),
        device="cpu",
    )
    assert bool(torch.isfinite(res_s2.best_action).all().item())
    assert res_s2.stats["handback_consistent_eval"] == 1.0
    assert res_s2.stats["best_surv_frac"] == 1.0
