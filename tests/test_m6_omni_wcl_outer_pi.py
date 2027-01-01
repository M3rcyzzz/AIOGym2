"""Unit & integration tests for `omni_wcl_outer_pi` hybrid Phase 1 supervision in `M6Trainer`.

Verifies:
  1. CLI `--omni-wcl-outer-pi` defaults to `False` and preserves bit-exact backward compatibility.
  2. On wired batches with both `direct_actuator` and `outer_pi_sp` ports (both `orc_idx` and
     `stu_idx` via `p_student > 0`, with and without `gauge_invariance_aug=True`, and with
     `aux_coef > 0`):
       - Non-`outer_pi_sp` ports keep `OmniPlan` targets and masks verbatim on BOTH `orc_idx` & `stu_idx`.
       - Trusted `outer_pi_sp` ports receive smooth `0.35 * tanh(a_wcl_pub / 0.35)` WCL-Oracle
         targets (properly scaled via `sim_action_to_gauge` under gauge augmentation).
       - Untrusted `outer_pi_sp` ports stay IN `action_mask` with exact `0.0` Hold targets.
       - A single `AdaptiveCausalOracleM2(wired_closed_loop=True)` instance is reused for both
         WCL queries and `aux_heads` step-response extraction without redundant `ensure_linearized`.
  3. Art. 3 & observability gates on `outer_pi_sp` (`unpaired and k_sim < BLIND_START`, silent
     sensor faults `~obs_clean`, unobserved actuator caps `cap_unobs`) never alter non-`outer_pi_sp`
     `OmniPlan` ports.
  4. Non-wired batches (`~outer_pi_bm.any()`) NEVER invoke `wcl_oracle.query` and remain
     bit-identical to `omni_wcl_outer_pi=False`.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m2_net import AIOM2Controller, AIOM2Net
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m6.curriculum_defs import SearchTicket
from aio.m6.gauge_aug import gauge_action_to_sim, sample_gauge_aug, sim_action_to_gauge
import aio.m6.trainer as m6_tr
from aio.m6.trainer import M6TrainConfig, M6Trainer
from hflash.core.step import reset, step_pure
from hflash.core.types import FAULT_FREEZE, FAULT_STICK, CapSpec, FaultSpec
from hflash.plants import prior as PR
from hflash.wiring import ChannelWiringSpec, compile_wiring_recipe, init_wiring_state
from scripts.train_m6 import build_arg_parser, build_m6_train_config_from_args
from tests.test_wired_linear import _make_smooth_linear_wired_batch


def _tiny_omni(seed: int = 8101) -> AIOM2Net:
    torch.manual_seed(seed)
    return AIOM2Net(d=32, n_layers=2, n_heads=2, d_pair=8, n_plan_iters=1, window=32).eval()


def _build_mixed_wired_4u(
    tkt: SearchTicket,
    *,
    steps: int,
    device: Any,
    silent_fault_u0: bool = False,
    hidden_cap_opi: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """4-unit wired batch: MV 0 = trusted outer_pi_sp, MV 1 = untrusted outer_pi_sp (stiction), MV 2 = direct."""
    wb2, st2 = _make_smooth_linear_wired_batch(
        seed=tkt.env_seed, dtype=torch.float32, permute_slots=False, delay_outer=(0, 0), delay_direct=0
    )
    # Put MV 1 (outer_pi_sp) in inner-PI stiction deadband -> auth=True yet tr_step=False!
    wb2.P[:, :, wb2.lay["fs"][0] + 1] = 0.05
    # Apply large CV setpoint error so WCL-Oracle wants strong moves on MV 0 (and OmniPlan on MV 2).
    st2 = st2.clone()
    st2.yt[:, 0] = st2.yt[:, 0] - 3.0
    st2.yt[:, 1] = st2.yt[:, 1] + 3.0
    st2.yt[:, 2] = st2.yt[:, 2] - 3.0
    idx4 = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    wb = wb2.select_units(idx4)
    st = st2.select_units(idx4)
    if silent_fault_u0:
        wb.faults = FaultSpec(
            active=torch.tensor([[True], [False], [False], [False]], dtype=torch.bool),
            kind=torch.tensor([[FAULT_FREEZE], [0], [0], [0]], dtype=torch.long),
            row_mask=torch.ones((4, 1, wb.ncv), dtype=torch.bool),
            mv_mask=torch.zeros((4, 1, wb.nmv), dtype=torch.bool),
            k0=torch.zeros((4, 1), dtype=torch.long),
            dur=torch.full((4, 1), 200, dtype=torch.long),
            param=torch.zeros((4, 1), dtype=torch.float32),
            flagged=torch.zeros((4, 1), dtype=torch.bool),
        )
    if hidden_cap_opi:
        cap_mask = torch.zeros((4, wb.nmv), dtype=torch.bool)
        cap_mask[:, 0] = True
        cap_mask[:, 1] = True
        wb.cap = CapSpec(
            active=cap_mask,
            k0=torch.zeros((4, wb.nmv), dtype=torch.long),
            dur=torch.full((4, wb.nmv), 200, dtype=torch.long),
            cap_lo=torch.full((4, wb.nmv), -0.5, dtype=torch.float32),
            cap_hi=torch.full((4, wb.nmv), 0.5, dtype=torch.float32),
            narrow_lim=torch.zeros(4, dtype=torch.bool),
            expose_obs=torch.zeros(4, dtype=torch.bool),
        )
    return wb.to(device=device), st.to(device=device), {"wired": True}


def _wired_ticket(*, prehistory_steps: int = 40, prior_mode: str = "full", batch_size: int = 4) -> SearchTicket:
    return SearchTicket(
        iter_idx=0, domain="hflash_linear", domain_draw_idx=0, family="standard_v2",
        shape="12x5", dims=(6, 3, 0, 0), comp_z=None, comp_topology=None, mother_topology=None,
        prior_mode=prior_mode, prehistory_steps=int(prehistory_steps), prehistory_mode="zero",  # type: ignore[arg-type]
        quiet=False, use_work_order=True, batch_size=int(batch_size),
        env_seed=930_720_901, wo_seed=930_720_902, search_seed=930_720_903,
    )


def _unwired_ticket(*, batch_size: int = 2) -> SearchTicket:
    return SearchTicket(
        iter_idx=0, domain="hflash_linear", domain_draw_idx=0, family="standard_v2",
        shape="12x5", dims=(6, 3, 1, 1), comp_z=None, comp_topology=None, mother_topology=None,
        prior_mode="full", prehistory_steps=4, prehistory_mode="pi",
        quiet=False, use_work_order=False, batch_size=int(batch_size),
        env_seed=930_720_911, wo_seed=930_720_912, search_seed=930_720_913,
    )


def _base_cfg(out_dir: Path, **overrides: Any) -> M6TrainConfig:
    kw: dict[str, Any] = dict(
        size="small", out_dir=str(out_dir), seed=7201, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase1", phase1_teacher="omniplan", phase1_teacher_ckpt="<mem>",
        aux_coef=0.25, exec_noise_std=0.0, exec_noise_prob=0.0,
        phase1_iters=1, phase1_batch_size=4, episode_steps=8, max_prehistory=40,
        updates_per_iter=1, update_micro_batch=4, oracle_horizon=32,
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    kw.update(overrides)
    return M6TrainConfig(**kw)


def test_omni_wcl_outer_pi_cli_and_backward_compat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Default `omni_wcl_outer_pi=False` parses cleanly and stays bit-exact with zero QP queries."""
    ap = build_arg_parser()
    assert build_m6_train_config_from_args(ap.parse_args([])).omni_wcl_outer_pi is False
    assert build_m6_train_config_from_args(ap.parse_args(["--omni-wcl-outer-pi"])).omni_wcl_outer_pi is True
    assert build_m6_train_config_from_args(ap.parse_args(["--no-omni-wcl-outer-pi"])).omni_wcl_outer_pi is False

    orig_cls = m6_tr.AdaptiveCausalOracleM2
    query_calls = 0

    class _NoQueryOracle(orig_cls):
        def query(self, *args: Any, **kwargs: Any) -> Any:
            nonlocal query_calls
            query_calls += 1
            return super().query(*args, **kwargs)

    monkeypatch.setattr(m6_tr, "AdaptiveCausalOracleM2", _NoQueryOracle)
    omni = _tiny_omni(8101)
    tkt = _wired_ticket(prehistory_steps=40)
    tr_a = M6Trainer(
        _base_cfg(tmp_path / "off_a", omni_wcl_outer_pi=False),
        ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_mixed_wired_4u, phase1_teacher_policy=omni,
    )
    tr_b = M6Trainer(
        _base_cfg(tmp_path / "off_b"),
        ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_mixed_wired_4u, phase1_teacher_policy=omni,
    )
    traj_a, _ = tr_a.phase1_collect(1, p_student=0.5)
    traj_b, _ = tr_b.phase1_collect(1, p_student=0.5)
    assert query_calls == 0, "omni_wcl_outer_pi=False MUST NEVER call oracle.query()"
    for k in ("cv_feat", "mv_feat", "oracle_a_can", "action_mask", "dir_known"):
        assert torch.equal(traj_a[k], traj_b[k]), f"Backward-compat mismatch on {k}"


def test_omni_wcl_outer_pi_wired_mixed_ports_orc_stu_and_gauge_aug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hybrid `omni_wcl_outer_pi=True`: OmniPlan on direct ports, smooth WCL <=0.35 + untrusted 0.0 Hold on outer_pi_sp (both orc & stu, with gauge aug & single reused oracle)."""
    orig_cls = m6_tr.AdaptiveCausalOracleM2
    spy_stats = {"inits": [], "query_calls": 0, "ensure_lin_calls": 0}

    class _SpyWclOracle(orig_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            spy_stats["inits"].append(bool(kwargs.get("wired_closed_loop", False)))
            super().__init__(*args, **kwargs)

        def query(self, *args: Any, **kwargs: Any) -> Any:
            spy_stats["query_calls"] += 1
            return super().query(*args, **kwargs)

        def ensure_linearized(self, *args: Any, **kwargs: Any) -> None:
            spy_stats["ensure_lin_calls"] += 1
            super().ensure_linearized(*args, **kwargs)

    # Also spy on AIOM2Controller.act so we verify exact OmniPlan targets on orc_idx direct MV 2!
    orig_act = AIOM2Controller.act
    orc_omni_raw: list[torch.Tensor] = []

    def _spy_act(self_ctl: AIOM2Controller, obs: Any) -> torch.Tensor:
        out = orig_act(self_ctl, obs)
        _, clipped = compute_public_write_auth_and_clip(
            obs, out.float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0),
            device=torch.device("cpu"), unbatched=False, use_fp64=True,
        )
        orc_omni_raw.append(clipped.detach().clone())
        return out

    monkeypatch.setattr(m6_tr, "AdaptiveCausalOracleM2", _SpyWclOracle)
    omni = _tiny_omni(8102)
    tkt = _wired_ticket(prehistory_steps=40, prior_mode="full", batch_size=4)

    # Determine the exact orc_idx / stu_idx split for seed=7201, step=1, p_student=0.5.
    gen_chk = torch.Generator(device="cpu").manual_seed(((7201 * 1000003) ^ (1 * 7919) ^ 0x6D61696E) & 0x7FFFFFFF)
    is_stu = torch.rand(4, generator=gen_chk) < 0.5
    stu_idx = is_stu.nonzero().flatten()
    orc_idx = (~is_stu).nonzero().flatten()
    assert int(stu_idx.numel()) > 0 and int(orc_idx.numel()) > 0, "Test requires BOTH orc_idx and stu_idx!"

    # --- A. Without gauge aug: verify exact OmniPlan parity on direct MV 2 and <=0.35 / 0.0 Hold on outer_pi_sp ---
    tr_pure = M6Trainer(
        _base_cfg(tmp_path / "pure", omni_wcl_outer_pi=False, gauge_invariance_aug=False),
        ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_mixed_wired_4u, phase1_teacher_policy=omni,
    )
    traj_pure, _ = tr_pure.phase1_collect(1, p_student=0.5)

    spy_stats["inits"].clear()
    spy_stats["query_calls"] = 0
    spy_stats["ensure_lin_calls"] = 0
    orc_omni_raw.clear()
    monkeypatch.setattr(AIOM2Controller, "act", _spy_act)
    tr_hyb = M6Trainer(
        _base_cfg(tmp_path / "hyb", omni_wcl_outer_pi=True, gauge_invariance_aug=False),
        ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_mixed_wired_4u, phase1_teacher_policy=omni,
    )
    traj_hyb, _ = tr_hyb.phase1_collect(1, p_student=0.5)
    monkeypatch.setattr(AIOM2Controller, "act", orig_act)

    # Single reused AdaptiveCausalOracleM2(wired_closed_loop=True), zero redundant ensure_linearized!
    assert spy_stats["inits"] == [True], f"Expected single wired_closed_loop=True oracle, got {spy_stats['inits']}"
    assert spy_stats["query_calls"] == 8
    assert spy_stats["ensure_lin_calls"] == 0, "aux_heads MUST reuse query()'s linearization without calling ensure_linearized!"
    assert "aux_trusted_mask" in traj_hyb and torch.isfinite(traj_hyb["aux_targets"]["keff"].float()).all()

    # Check port roles
    assert bool(traj_hyb["outer_pi_bm"][:, 0].all().item()) and bool(traj_hyb["outer_pi_bm"][:, 1].all().item())
    assert not bool(traj_hyb["outer_pi_bm"][:, 2].any().item())

    # On stu_idx: student drives rollout identically -> direct MV 2 MUST match pure OmniPlan bit-identically!
    assert torch.equal(traj_hyb["oracle_a_can"][stu_idx, :, 2], traj_pure["oracle_a_can"][stu_idx, :, 2])
    assert torch.equal(traj_hyb["action_mask"][stu_idx, :, 2], traj_pure["action_mask"][stu_idx, :, 2])

    # On orc_idx: direct MV 2 targets MUST match OmniPlan's clipped teacher_ctl output verbatim (not WCL-Oracle)!
    # (Skip 40 prehistory calls in orc_omni_raw -> last 8 entries correspond to control steps t_i=0..7.)
    omni_ctrl_mv2 = torch.stack([x[:, 2] for x in orc_omni_raw[40:]], dim=1)
    ss_orc_mv2 = traj_hyb["s_sign"][orc_idx, 40:, 2]
    assert torch.allclose(
        traj_hyb["oracle_a_can"][orc_idx, :, 2],
        (omni_ctrl_mv2 * ss_orc_mv2).clamp(-1.0, 1.0),
        atol=1e-6,
    )

    # On BOTH orc_idx and stu_idx:
    for tag, idx in (("orc", orc_idx), ("stu", stu_idx)):
        # Trusted outer_pi_sp (MV 0): active, smooth <= 0.35, and distinct from pure OmniPlan!
        assert bool(traj_hyb["action_mask"][idx, :, 0].all().item()), f"[{tag}] trusted outer_pi_sp must be in action_mask"
        mv0_abs = traj_hyb["oracle_a_can"][idx, :, 0].abs()
        assert float(mv0_abs.max().item()) <= 0.35 + 1e-6, f"[{tag}] trusted outer_pi_sp must be <= 0.35"
        assert float(mv0_abs.max().item()) > 0.05, f"[{tag}] trusted outer_pi_sp must be actively controlled"
        assert not torch.allclose(traj_hyb["oracle_a_can"][idx, :, 0], traj_pure["oracle_a_can"][idx, :, 0])
        # Untrusted outer_pi_sp (MV 1): IN action_mask with exact 0.0 Hold!
        assert bool(traj_hyb["action_mask"][idx, :, 1].all().item()), f"[{tag}] untrusted outer_pi_sp must stay in action_mask"
        assert float(traj_hyb["oracle_a_can"][idx, :, 1].abs().max().item()) == 0.0, f"[{tag}] untrusted outer_pi_sp must be 0.0 Hold"

    # --- B. With gauge_invariance_aug=True (prob=1.0): exact gauge scaling on BOTH orc_idx & stu_idx + finite update ---
    g_exp = sample_gauge_aug(4, 6, 3, prob=1.0, seed=((7201 * 1000003) ^ (1 * 31337) ^ 0x47415547), device="cpu")
    assert g_exp is not None and bool(g_exp.active_u.all().item())

    # B1. p_student=0.0: exact physical state parity -> oracle_a_can under gauge == sim_action_to_gauge(no_gauge)!
    tr_hyb_p0 = M6Trainer(
        _base_cfg(tmp_path / "hyb_p0", omni_wcl_outer_pi=True, gauge_invariance_aug=False),
        ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_mixed_wired_4u, phase1_teacher_policy=omni,
    )
    tr_hyb_p0_g = M6Trainer(
        _base_cfg(tmp_path / "hyb_p0_g", omni_wcl_outer_pi=True, gauge_invariance_aug=True, gauge_aug_prob=1.0),
        ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_mixed_wired_4u, phase1_teacher_policy=omni,
    )
    traj_p0, _ = tr_hyb_p0.phase1_collect(1, p_student=0.0)
    traj_p0_g, _ = tr_hyb_p0_g.phase1_collect(1, p_student=0.0)
    assert torch.allclose(traj_p0_g["oracle_a_can"], sim_action_to_gauge(traj_p0["oracle_a_can"], g_exp), atol=1e-5)

    # B2. p_student=0.5 with gauge_invariance_aug=True: direct MV 2 on stu_idx matches pure OmniPlan bit-identically,
    #     trusted outer_pi_sp stays <= 0.35 in sim units, untrusted outer_pi_sp stays exact 0.0 Hold, and phase1_update runs!
    tr_pure_g = M6Trainer(
        _base_cfg(tmp_path / "pure_g", omni_wcl_outer_pi=False, gauge_invariance_aug=True, gauge_aug_prob=1.0),
        ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_mixed_wired_4u, phase1_teacher_policy=omni,
    )
    tr_hyb_g = M6Trainer(
        _base_cfg(tmp_path / "hyb_g", omni_wcl_outer_pi=True, gauge_invariance_aug=True, gauge_aug_prob=1.0),
        ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_mixed_wired_4u, phase1_teacher_policy=omni,
    )
    traj_pure_g, _ = tr_pure_g.phase1_collect(1, p_student=0.5)
    traj_hyb_g, _ = tr_hyb_g.phase1_collect(1, p_student=0.5)
    assert torch.equal(traj_hyb_g["oracle_a_can"][stu_idx, :, 2], traj_pure_g["oracle_a_can"][stu_idx, :, 2])
    assert torch.equal(traj_hyb_g["action_mask"][stu_idx, :, 2], traj_pure_g["action_mask"][stu_idx, :, 2])
    # Convert trusted MV 0 back to physical sim units -> strictly <= 0.35!
    mv0_sim_back = gauge_action_to_sim(traj_hyb_g["oracle_a_can"], g_exp)[:, :, 0]
    assert float(mv0_sim_back.abs().max().item()) <= 0.35 + 1e-6
    assert bool(traj_hyb_g["action_mask"][:, :, 0].all().item())
    # Untrusted MV 1 stays exact 0.0 Hold (in action_mask) even under arbitrary k_slew!
    assert bool(traj_hyb_g["action_mask"][:, :, 1].all().item())
    assert float(traj_hyb_g["oracle_a_can"][:, :, 1].abs().max().item()) == 0.0

    tr_hyb_g.recent_ring.append(traj_hyb_g)
    upd = tr_hyb_g.phase1_update(lr_now=1e-4)
    assert math.isfinite(upd["loss_total"]) and upd["loss_aux"] > 0.0 and upd["grad_norm"] > 0.0


def test_omni_wcl_outer_pi_gates_unpaired_silent_fault_and_hidden_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Art. 3 & observability gates (`unpaired < BLIND_START`, `~obs_clean`, `cap_unobs`) mask ONLY `outer_pi_sp` while leaving direct `OmniPlan` untouched."""
    omni = _tiny_omni(8103)

    # 1. Unpaired & k_sim < BLIND_START: zero QP query calls, outer_pi_sp masked out, direct MV 2 still active!
    orig_cls = m6_tr.AdaptiveCausalOracleM2
    q_calls = 0

    class _SpyUnpaired(orig_cls):
        def query(self, *args: Any, **kwargs: Any) -> Any:
            nonlocal q_calls
            q_calls += 1
            return super().query(*args, **kwargs)

    monkeypatch.setattr(m6_tr, "AdaptiveCausalOracleM2", _SpyUnpaired)
    tkt_unp = _wired_ticket(prehistory_steps=0, prior_mode="none", batch_size=4)
    tr_unp = M6Trainer(
        _base_cfg(tmp_path / "unp", omni_wcl_outer_pi=True, max_prehistory=0, aux_coef=0.0),
        ticket_sampler=lambda _i, _c: tkt_unp, batch_builder=_build_mixed_wired_4u, phase1_teacher_policy=omni,
    )
    traj_unp, _ = tr_unp.phase1_collect(1, p_student=0.0)
    assert q_calls == 0, "unpaired & k_sim < BLIND_START MUST use ensure_linearized, NOT query()!"
    assert not bool(traj_unp["action_mask"][:, :, 0].any().item())
    assert not bool(traj_unp["action_mask"][:, :, 1].any().item())
    assert float(traj_unp["oracle_a_can"][:, :, :2].abs().max().item()) == 0.0
    assert bool(traj_unp["action_mask"][:, :, 2].all().item()), "Direct MV 2 MUST remain pure OmniPlan!"
    monkeypatch.setattr(m6_tr, "AdaptiveCausalOracleM2", orig_cls)

    # 2. Pre-BLIND_START with prior_mode="full" (not unpaired): untrusted MV 1 ALREADY gets 0.0 Hold,
    #    while uncertified trusted MV 0 never leaks non-zero actions!
    tkt_pre0 = _wired_ticket(prehistory_steps=0, prior_mode="full", batch_size=4)
    tr_pre0 = M6Trainer(
        _base_cfg(tmp_path / "pre0", omni_wcl_outer_pi=True, max_prehistory=0, aux_coef=0.0),
        ticket_sampler=lambda _i, _c: tkt_pre0, batch_builder=_build_mixed_wired_4u, phase1_teacher_policy=omni,
    )
    traj_pre0, _ = tr_pre0.phase1_collect(1, p_student=0.0)
    assert bool(traj_pre0["action_mask"][:, :, 1].all().item())
    assert float(traj_pre0["oracle_a_can"][:, :, 1].abs().max().item()) == 0.0
    mv0_m = traj_pre0["action_mask"][:, :, 0]
    if bool(mv0_m.any().item()):
        assert float(traj_pre0["oracle_a_can"][:, :, 0][mv0_m].abs().max().item()) == 0.0
    assert bool(traj_pre0["action_mask"][:, :, 2].all().item())

    # 3. Silent sensor fault on unit 0 (`~obs_clean[0]`): unit 0 outer_pi_sp masked out, unit 0 direct MV 2 untouched,
    #    and healthy unit 1 outer_pi_sp stays active!
    tkt_p40 = _wired_ticket(prehistory_steps=40, prior_mode="full", batch_size=4)
    tr_sf = M6Trainer(
        _base_cfg(tmp_path / "sf", omni_wcl_outer_pi=True, aux_coef=0.0),
        ticket_sampler=lambda _i, _c: tkt_p40,
        batch_builder=lambda t, **kw: _build_mixed_wired_4u(t, silent_fault_u0=True, **kw),
        phase1_teacher_policy=omni,
    )
    traj_sf, _ = tr_sf.phase1_collect(1, p_student=0.0)
    assert not bool(traj_sf["action_mask"][0, :, 0].any().item())
    assert not bool(traj_sf["action_mask"][0, :, 1].any().item())
    assert bool(traj_sf["action_mask"][0, :, 2].all().item()), "Direct OmniPlan port must NOT be masked by oracle obs_clean"
    assert bool(traj_sf["action_mask"][1, :, 0].all().item()) and bool(traj_sf["action_mask"][1, :, 1].all().item())

    # 4. Unobserved hidden cap on outer_pi_sp MV 0 & MV 1 (`cap_unobs=True`): outer_pi_sp masked out, direct MV 2 untouched!
    tr_cap = M6Trainer(
        _base_cfg(tmp_path / "cap", omni_wcl_outer_pi=True, aux_coef=0.0),
        ticket_sampler=lambda _i, _c: tkt_p40,
        batch_builder=lambda t, **kw: _build_mixed_wired_4u(t, hidden_cap_opi=True, **kw),
        phase1_teacher_policy=omni,
    )
    traj_cap, _ = tr_cap.phase1_collect(1, p_student=0.0)
    assert not bool(traj_cap["action_mask"][:, :, 0].any().item())
    assert not bool(traj_cap["action_mask"][:, :, 1].any().item())
    assert bool(traj_cap["action_mask"][:, :, 2].all().item()), "Direct OmniPlan port must NOT be masked by outer_pi cap_unobs"


def test_omni_wcl_outer_pi_non_wired_batch_zero_overhead(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-wired batches (`~outer_pi_bm.any()`) NEVER invoke `wcl_oracle.query` and stay bit-identical."""
    orig_cls = m6_tr.AdaptiveCausalOracleM2
    init_count = 0

    class _FailOnQueryOracle(orig_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            nonlocal init_count
            init_count += 1
            super().__init__(*args, **kwargs)

        def query(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Non-wired batch MUST NEVER invoke wcl_oracle.query()!")

    monkeypatch.setattr(m6_tr, "AdaptiveCausalOracleM2", _FailOnQueryOracle)
    omni = _tiny_omni(8104)
    tkt = _unwired_ticket(batch_size=2)

    # A. aux_coef=0.0: zero AdaptiveCausalOracleM2 instantiations at all!
    tr_noaux = M6Trainer(
        _base_cfg(tmp_path / "nw_noaux", omni_wcl_outer_pi=True, aux_coef=0.0, phase1_batch_size=2, max_prehistory=4),
        ticket_sampler=lambda _i, _c: tkt, phase1_teacher_policy=omni,
    )
    traj_on0, _ = tr_noaux.phase1_collect(1, p_student=0.5)
    assert init_count == 0, "Non-wired batch with aux_coef=0 MUST NOT instantiate AdaptiveCausalOracleM2!"

    # B. aux_coef=0.25: aux_oracle instantiated, query() NEVER called, bit-identical to omni_wcl_outer_pi=False!
    tr_on = M6Trainer(
        _base_cfg(tmp_path / "nw_on", omni_wcl_outer_pi=True, aux_coef=0.25, phase1_batch_size=2, max_prehistory=4),
        ticket_sampler=lambda _i, _c: tkt, phase1_teacher_policy=omni,
    )
    tr_off = M6Trainer(
        _base_cfg(tmp_path / "nw_off", omni_wcl_outer_pi=False, aux_coef=0.25, phase1_batch_size=2, max_prehistory=4),
        ticket_sampler=lambda _i, _c: tkt, phase1_teacher_policy=omni,
    )
    traj_on, _ = tr_on.phase1_collect(1, p_student=0.5)
    traj_off, _ = tr_off.phase1_collect(1, p_student=0.5)
    assert not bool(traj_on["outer_pi_bm"].any().item())
    for k in ("cv_feat", "mv_feat", "oracle_a_can", "action_mask", "dir_known"):
        assert torch.equal(traj_on[k], traj_off[k]), f"Non-wired mismatch on {k}"


def _build_hetero_wired_8u(
    tkt: SearchTicket,
    *,
    steps: int,
    device: Any,
    silent_fault_u0_and_u4: bool = False,
    hidden_cap_mv2_u0_and_u4: bool = False,
    stick_direct_mv2_u0: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """8-unit heterogeneous wired batch:
      - Units 0..3 (mixed, `outer_pi_u=True`): MV 0 = trusted `outer_pi_sp`, MV 1 = untrusted `outer_pi_sp` (stiction),
        MV 2 = co-located `direct_actuator` (u0, u2) or `built_in_sp` (u1, u3).
      - Units 4..7 (non-`outer_pi_sp`, `outer_pi_u=False`): u4, u6 all `direct_actuator`; u5, u7 `built_in_sp` + `direct`.
    """
    dtype = torch.float32
    base2 = PR.build(
        2, seed=tkt.env_seed, dims=(6, 3, 0, 0), family="standard_v2",
        faults=0.0, permute_slots=False, stock_p=0.0, dtype=dtype,
    )
    base = base2.select_units(torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long))
    base.c["mvm"][:] = 1.0
    base.c["warp"][:] = 0.0
    base.c["integ"][:] = 0.0
    base.P[:, :, base.lay["fs"][0] : base.lay["fs"][1]] = 0.0
    base.P[:, :, base.lay["fd"][0] : base.lay["fd"][1]] = 0.0
    base.P[:, :, base.lay["gam"][0] : base.lay["gam"][1]] = 1.0
    base.P[:, :, base.lay["wa"][0] : base.lay["wa"][1]] = 0.0
    if "mv_gain" in base.lay:
        base.P[:, :, base.lay["mv_gain"][0] : base.lay["mv_gain"][1]] = 1.0
    if "curve_kind" in base.c:
        base.c["curve_kind"][:] = 0
    k0_lo = base.lay["K"][0]
    for u in range(8):
        base.P[u, :, k0_lo + 0 * 3 + 0] = 1.1
        base.P[u, :, k0_lo + 0 * 3 + 2] = 0.55
        base.P[u, :, k0_lo + 1 * 3 + 1] = -1.2
        base.P[u, :, k0_lo + 1 * 3 + 2] = -0.45
        base.P[u, :, k0_lo + 2 * 3 + 2] = 0.9
        base.start["u"][u] = torch.tensor([0.5, 0.5, 0.5], dtype=dtype)
        base.start["un"][u] = torch.tensor([0.5, 0.5, 0.5], dtype=dtype)
        base.start["ue"][u] = torch.tensor([0.5, 0.5, 0.5], dtype=dtype)

    st_eq = reset(base, calm=True)
    za = torch.zeros(base.n, base.nmv, dtype=dtype)
    for _ in range(140):
        st_eq, _ = step_pure(base, st_eq, za, 0, guard_mode="fixed", calm=True, unpermute=False)

    specs: list[list[ChannelWiringSpec]] = []
    for u in range(8):
        if u < 4:
            mv2_role = "direct_actuator" if (u % 2 == 0) else "built_in_sp"
            specs.append([
                ChannelWiringSpec(
                    mv_idx=0, physical_device_id=f"u{u}:m0", write_tag="sp0", write_unit="u",
                    role="outer_pi_sp", inner_pv_idx=0, kp=0.22, ti=16.0, delay_ticks=0, sp_lo=-5.0, sp_hi=5.0,
                ),
                ChannelWiringSpec(
                    mv_idx=1, physical_device_id=f"u{u}:m1", write_tag="sp1", write_unit="u",
                    role="outer_pi_sp", inner_pv_idx=1, kp=-0.20, ti=18.0, delay_ticks=0, sp_lo=-5.0, sp_hi=5.0,
                ),
                ChannelWiringSpec(
                    mv_idx=2, physical_device_id=f"u{u}:m2", write_tag="mv2", write_unit="u",
                    role=mv2_role, delay_ticks=0,  # type: ignore[arg-type]
                ),
            ])
        else:
            r01 = "direct_actuator" if (u % 2 == 0) else "built_in_sp"
            specs.append([
                ChannelWiringSpec(mv_idx=0, physical_device_id=f"u{u}:m0", write_tag="mv0", write_unit="u", role=r01, delay_ticks=0),  # type: ignore[arg-type]
                ChannelWiringSpec(mv_idx=1, physical_device_id=f"u{u}:m1", write_tag="mv1", write_unit="u", role=r01, delay_ticks=0),  # type: ignore[arg-type]
                ChannelWiringSpec(mv_idx=2, physical_device_id=f"u{u}:m2", write_tag="mv2", write_unit="u", role="direct_actuator", delay_ticks=0),
            ])
    wb = compile_wiring_recipe(base, specs)
    # Put MV 1 (outer_pi_sp) on mixed units 0..3 into stiction deadband -> auth=True yet tr_step=False
    wb.P[:4, :, wb.lay["fs"][0] + 1] = 0.05
    st = st_eq.replace(wiring_state=init_wiring_state(wb, st_eq)).clone()
    # Strong CV errors so WCL wants |a| > 0.35 on BOTH MV 0 (outer_pi_sp) AND MV 2 (direct / built_in_sp)!
    st.yt[:, 0] = st.yt[:, 0] - 3.0
    st.yt[:, 1] = st.yt[:, 1] + 3.0
    st.yt[:, 2] = st.yt[:, 2] - 3.0

    if silent_fault_u0_and_u4:
        act_f = torch.zeros((8, 1), dtype=torch.bool)
        act_f[0, 0] = True
        act_f[4, 0] = True
        kind_f = torch.zeros((8, 1), dtype=torch.long)
        kind_f[0, 0] = FAULT_FREEZE
        kind_f[4, 0] = FAULT_FREEZE
        wb.faults = FaultSpec(
            active=act_f, kind=kind_f,
            row_mask=torch.ones((8, 1, wb.ncv), dtype=torch.bool),
            mv_mask=torch.zeros((8, 1, wb.nmv), dtype=torch.bool),
            k0=torch.zeros((8, 1), dtype=torch.long), dur=torch.full((8, 1), 200, dtype=torch.long),
            param=torch.zeros((8, 1), dtype=torch.float32), flagged=torch.zeros((8, 1), dtype=torch.bool),
        )
    elif stick_direct_mv2_u0:
        act_f = torch.zeros((8, 1), dtype=torch.bool)
        act_f[0, 0] = True
        kind_f = torch.zeros((8, 1), dtype=torch.long)
        kind_f[0, 0] = FAULT_STICK
        mv_m = torch.zeros((8, 1, wb.nmv), dtype=torch.bool)
        mv_m[0, 0, 2] = True
        wb.faults = FaultSpec(
            active=act_f, kind=kind_f,
            row_mask=torch.zeros((8, 1, wb.ncv), dtype=torch.bool),
            mv_mask=mv_m,
            k0=torch.zeros((8, 1), dtype=torch.long), dur=torch.full((8, 1), 200, dtype=torch.long),
            param=torch.zeros((8, 1), dtype=torch.float32), flagged=torch.zeros((8, 1), dtype=torch.bool),
        )

    if hidden_cap_mv2_u0_and_u4:
        cap_mask = torch.zeros((8, wb.nmv), dtype=torch.bool)
        cap_mask[0, 2] = True
        cap_mask[4, 2] = True
        wb.cap = CapSpec(
            active=cap_mask,
            k0=torch.zeros((8, wb.nmv), dtype=torch.long), dur=torch.full((8, wb.nmv), 200, dtype=torch.long),
            cap_lo=torch.full((8, wb.nmv), -0.5, dtype=torch.float32),
            cap_hi=torch.full((8, wb.nmv), 0.5, dtype=torch.float32),
            narrow_lim=torch.zeros(8, dtype=torch.bool), expose_obs=torch.zeros(8, dtype=torch.bool),
        )
    return wb.to(device=device), st.to(device=device), {"wired": True}


def test_omni_wcl_whole_unit_and_tanh_cap_cli_and_validation() -> None:
    """CLI parsing, auto-enable semantics, and validation for `--omni-wcl-whole-unit` & `--omni-wcl-tanh-cap`."""
    ap = build_arg_parser()
    cfg_def = build_m6_train_config_from_args(ap.parse_args([]))
    assert cfg_def.omni_wcl_outer_pi is False
    assert cfg_def.omni_wcl_whole_unit is False
    assert cfg_def.omni_wcl_tanh_cap == pytest.approx(0.35)

    # `--omni-wcl-whole-unit` implies `omni_wcl_outer_pi=True`
    cfg_wu = build_m6_train_config_from_args(ap.parse_args(["--omni-wcl-whole-unit", "--omni-wcl-tanh-cap", "0.0"]))
    assert cfg_wu.omni_wcl_whole_unit is True
    assert cfg_wu.omni_wcl_outer_pi is True
    assert cfg_wu.omni_wcl_tanh_cap == 0.0

    # Direct dataclass construction also auto-enables `omni_wcl_outer_pi`
    assert M6TrainConfig(omni_wcl_whole_unit=True).omni_wcl_outer_pi is True

    # Port-spliced with custom cap parses cleanly
    cfg_cap = build_m6_train_config_from_args(
        ap.parse_args(["--omni-wcl-outer-pi", "--no-omni-wcl-whole-unit", "--omni-wcl-tanh-cap", "0.75"])
    )
    assert cfg_cap.omni_wcl_outer_pi is True
    assert cfg_cap.omni_wcl_whole_unit is False
    assert cfg_cap.omni_wcl_tanh_cap == pytest.approx(0.75)

    # Invalid `omni_wcl_tanh_cap` rejected clearly
    for bad in (-0.01, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="omni_wcl_tanh_cap"):
            M6TrainConfig(omni_wcl_tanh_cap=bad)


def test_omni_wcl_whole_unit_uncompressed_mixed_vs_non_wired_orc_and_stu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whole-unit uncompressed (`3b`): routes ALL ports on mixed units to WCL (|a| > 0.35, no student relabel overwrite) and leaves non-outer_pi_sp units untouched on OmniPlan."""
    omni = _tiny_omni(8201)
    tkt = _wired_ticket(prehistory_steps=40, prior_mode="full", batch_size=8)

    # 1. Default backward-compat: explicit (whole_unit=False, tanh_cap=0.35) is 100% bit-identical to default!
    for p_stu in (0.0, 0.70):
        tr_def = M6Trainer(
            _base_cfg(tmp_path / f"def_{p_stu}", phase1_batch_size=8, update_micro_batch=8, omni_wcl_outer_pi=True),
            ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_hetero_wired_8u, phase1_teacher_policy=omni,
        )
        tr_exp = M6Trainer(
            _base_cfg(
                tmp_path / f"exp_{p_stu}", phase1_batch_size=8, update_micro_batch=8,
                omni_wcl_outer_pi=True, omni_wcl_whole_unit=False, omni_wcl_tanh_cap=0.35,
            ),
            ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_hetero_wired_8u, phase1_teacher_policy=omni,
        )
        t_def, _ = tr_def.phase1_collect(1, p_student=p_stu)
        t_exp, _ = tr_exp.phase1_collect(1, p_student=p_stu)
        for k in ("cv_feat", "mv_feat", "oracle_a_can", "action_mask", "dir_known", "aux_trusted_mask"):
            assert torch.equal(t_def[k], t_exp[k]), f"Default mismatch on {k} (p_stu={p_stu})"

    # 2. Verify whole-unit uncompressed (`3b`) at BOTH p_student=0.0 AND p_student=0.70!
    orig_cls = m6_tr.AdaptiveCausalOracleM2
    orig_act = AIOM2Controller.act

    for p_stu in (0.0, 0.70):
        seen_unit_masks: list[torch.Tensor] = []
        seen_wcl_raw: list[torch.Tensor] = []
        seen_tr_pub: list[torch.Tensor] = []

        class _SpyOracle(orig_cls):
            def query(self, batch: Any, state: Any, k: int, s_sign_pub: torch.Tensor, mv_mask_pub: torch.Tensor, *, unit_mask: Any = None) -> Any:
                if unit_mask is not None:
                    seen_unit_masks.append(unit_mask.detach().clone())
                a_c, a_p = super().query(batch, state, k, s_sign_pub, mv_mask_pub, unit_mask=unit_mask)
                assert self._wired_trusted_pub is not None
                seen_tr_pub.append(self._wired_trusted_pub.detach().clone())
                seen_wcl_raw.append(a_c.detach().clone())
                return a_c, a_p

        # Pure OmniPlan baseline on identical seed/batch
        tr_pure = M6Trainer(
            _base_cfg(tmp_path / f"pure_{p_stu}", phase1_batch_size=8, update_micro_batch=8, omni_wcl_outer_pi=False),
            ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_hetero_wired_8u, phase1_teacher_policy=omni,
        )
        traj_pure, _ = tr_pure.phase1_collect(1, p_student=p_stu)

        # Port-spliced compressed baseline (`2a`: whole_unit=False, tanh_cap=0.35)
        tr_2a = M6Trainer(
            _base_cfg(
                tmp_path / f"2a_{p_stu}", phase1_batch_size=8, update_micro_batch=8,
                omni_wcl_outer_pi=True, omni_wcl_whole_unit=False, omni_wcl_tanh_cap=0.35,
            ),
            ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_hetero_wired_8u, phase1_teacher_policy=omni,
        )
        traj_2a, _ = tr_2a.phase1_collect(1, p_student=p_stu)

        # Whole-unit uncompressed (`3b`: whole_unit=True, tanh_cap=0.0)
        monkeypatch.setattr(m6_tr, "AdaptiveCausalOracleM2", _SpyOracle)
        tr_3b = M6Trainer(
            _base_cfg(
                tmp_path / f"3b_{p_stu}", phase1_batch_size=8, update_micro_batch=8,
                omni_wcl_whole_unit=True, omni_wcl_tanh_cap=0.0,
            ),
            ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_hetero_wired_8u, phase1_teacher_policy=omni,
        )
        traj_3b, _ = tr_3b.phase1_collect(1, p_student=p_stu)
        monkeypatch.setattr(m6_tr, "AdaptiveCausalOracleM2", orig_cls)

        # Verify unit split for p_stu=0.70 hits BOTH mixed (0..3) and non-outer_pi_sp (4..7) in stu_idx!
        gen_chk = torch.Generator(device="cpu").manual_seed(((7201 * 1000003) ^ (1 * 7919) ^ 0x6D61696E) & 0x7FFFFFFF)
        is_stu = torch.zeros(8, dtype=torch.bool) if p_stu <= 0.0 else (torch.rand(8, generator=gen_chk) < float(p_stu))
        if p_stu > 0.0:
            assert bool(is_stu[:4].any().item()) and bool(is_stu[4:].any().item()), "Need BOTH mixed & non-wired in stu_idx"
            assert bool((~is_stu[:4]).any().item()) or bool((~is_stu[4:]).any().item())

        # Verify physical outer_pi_bm metadata is preserved (NOT overwritten by wcl_bm!)
        exp_opi = torch.tensor(
            [[True, True, False]] * 4 + [[False, False, False]] * 4, dtype=torch.bool
        )
        assert torch.equal(traj_3b["outer_pi_bm"], exp_opi)

        # Verify query() received exact unit_mask == outer_pi_u and trusted co-located direct/built_in_sp MV 2!
        assert len(seen_unit_masks) == 8
        exp_u = torch.tensor([True, True, True, True, False, False, False, False], dtype=torch.bool)
        for um in seen_unit_masks:
            assert torch.equal(um, exp_u)
        tr_stack = torch.stack(seen_tr_pub, dim=1)  # (8, 8, 3)
        assert bool(tr_stack[:4, :, 0].any(dim=1).all().item()), "Every mixed unit must have trusted outer_pi_sp MV 0 ticks"
        assert not bool(tr_stack[:4, :, 1].any().item()), "Stiction outer_pi_sp MV 1 must be untrusted"
        assert bool(tr_stack[:4, :, 2].all().item()), "Co-located direct/built_in_sp MV 2 on mixed units MUST be trusted in _wired_trusted_pub!"
        assert torch.equal(traj_3b["aux_trusted_mask"], tr_stack), "aux_trusted_mask must match _wired_trusted_pub"

        # Non-outer_pi_sp units (4..7): 100% bit-identical to Pure OmniPlan on ALL ports (both orc and stu)!
        assert torch.equal(traj_3b["oracle_a_can"][4:], traj_pure["oracle_a_can"][4:])
        assert torch.equal(traj_3b["action_mask"][4:], traj_pure["action_mask"][4:])
        assert torch.equal(traj_3b["dir_known"][4:], traj_pure["dir_known"][4:])

        # Mixed units (0..3):
        #  - MV 0 (trusted outer_pi_sp): uncompressed! |a| > 0.35 preserved (vs 2a capped <= 0.35)!
        assert float(traj_2a["oracle_a_can"][:4, :, 0].abs().max().item()) <= 0.35 + 1e-6
        assert float(traj_3b["oracle_a_can"][:4, :, 0].abs().max().item()) > 0.50, "Uncompressed 3b MUST preserve |a| > 0.35 on outer_pi_sp"
        assert bool(traj_3b["action_mask"][:4, :, 0].all().item())
        #  - MV 1 (untrusted outer_pi_sp): exact 0.0 Hold in action_mask!
        assert bool(traj_3b["action_mask"][:4, :, 1].all().item())
        assert float(traj_3b["oracle_a_can"][:4, :, 1].abs().max().item()) == 0.0
        #  - MV 2 (co-located direct on u0/u2, built_in_sp on u1/u3):
        #    MUST be routed to WCL-Oracle (uncompressed |a| > 0.35, matching WCL raw output, distinct from OmniPlan)
        #    even on stu_idx (student relabeling MUST NOT overwrite MV 2 back to OmniPlan)!
        wcl_raw_stack = torch.stack(seen_wcl_raw, dim=1)  # (8, 8, 3)
        assert bool(traj_3b["action_mask"][:4, :, 2].all().item())
        assert float(traj_3b["oracle_a_can"][:4, :, 2].abs().max().item()) > 0.50, "Uncompressed 3b MUST preserve |a| > 0.35 on co-located direct/built_in_sp"
        assert torch.allclose(traj_3b["oracle_a_can"][:4, :, 2], wcl_raw_stack[:4, :, 2], atol=1e-5)
        for u_m in range(4):
            assert not torch.allclose(traj_3b["oracle_a_can"][u_m, :, 2], traj_pure["oracle_a_can"][u_m, :, 2]), (
                f"Mixed unit {u_m} (is_stu={bool(is_stu[u_m])}) MV 2 must be WCL, NOT overwritten by OmniPlan!"
            )
            # In contrast, 2a keeps stu_idx mixed-unit MV 2 equal to pure OmniPlan!
            if bool(is_stu[u_m]):
                assert torch.equal(traj_2a["oracle_a_can"][u_m, :, 2], traj_pure["oracle_a_can"][u_m, :, 2])

        # Verify phase1_update succeeds with finite loss & grad
        tr_3b.recent_ring.append(traj_3b)
        upd = tr_3b.phase1_update(lr_now=1e-4)
        assert math.isfinite(upd["loss_total"]) and upd["loss_aux"] > 0.0 and upd["grad_norm"] > 0.0

    # 3. Custom positive tanh cap (e.g. 0.60): caps WCL ports <= 0.60 while preserving > 0.35!
    tr_cap60 = M6Trainer(
        _base_cfg(
            tmp_path / "cap60", phase1_batch_size=8, update_micro_batch=8,
            omni_wcl_whole_unit=True, omni_wcl_tanh_cap=0.60,
        ),
        ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_hetero_wired_8u, phase1_teacher_policy=omni,
    )
    traj_cap60, _ = tr_cap60.phase1_collect(1, p_student=0.0)
    mv0_60 = float(traj_cap60["oracle_a_can"][:4, :, 0].abs().max().item())
    mv2_60 = float(traj_cap60["oracle_a_can"][:4, :, 2].abs().max().item())
    assert 0.35 < mv0_60 <= 0.60 + 1e-6 and 0.35 < mv2_60 <= 0.60 + 1e-6
    monkeypatch.setattr(AIOM2Controller, "act", orig_act)


def test_omni_wcl_whole_unit_gates_exec_noise_and_all_wcl_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Art. 3/clean/cap gates + untrusted exec_noise masking apply to co-located ports on mixed units (leaving non-wired untouched), and all-WCL batches skip OmniPlan entirely."""
    omni = _tiny_omni(8202)
    tkt_8 = _wired_ticket(prehistory_steps=40, prior_mode="full", batch_size=8)

    # 1. Unpaired (< BLIND_START): mixed units 0..3 mask ALL 3 ports (incl. co-located MV 2) via art3_bm,
    #    while non-outer_pi_sp units 4..7 keep OmniPlan dir_known=True and active action_mask!
    tkt_unp = _wired_ticket(prehistory_steps=0, prior_mode="none", batch_size=8)
    tr_unp = M6Trainer(
        _base_cfg(
            tmp_path / "wu_unp", phase1_batch_size=8, update_micro_batch=8,
            max_prehistory=0, aux_coef=0.0, omni_wcl_whole_unit=True, omni_wcl_tanh_cap=0.0,
        ),
        ticket_sampler=lambda _i, _c: tkt_unp, batch_builder=_build_hetero_wired_8u, phase1_teacher_policy=omni,
    )
    traj_unp, _ = tr_unp.phase1_collect(1, p_student=0.0)
    assert not bool(traj_unp["dir_known"][:4].any().item()), "Mixed units must follow Oracle Art. 3 dir_known=False when unpaired"
    assert bool(traj_unp["dir_known"][4:].all().item()), "Non-outer_pi_sp units must keep OmniPlan dir_known=True"
    assert not bool(traj_unp["action_mask"][:4].any().item()), "All ports on mixed units masked pre-BLIND_START when unpaired"
    assert bool(traj_unp["action_mask"][4:].all().item()), "Non-outer_pi_sp units remain active under OmniPlan"

    # 2. Silent sensor fault on u0 (mixed) & u4 (non-wired): u0 ALL ports masked, u4 untouched!
    tr_sf = M6Trainer(
        _base_cfg(
            tmp_path / "wu_sf", phase1_batch_size=8, update_micro_batch=8,
            aux_coef=0.0, omni_wcl_whole_unit=True, omni_wcl_tanh_cap=0.0,
        ),
        ticket_sampler=lambda _i, _c: tkt_8,
        batch_builder=lambda t, **kw: _build_hetero_wired_8u(t, silent_fault_u0_and_u4=True, **kw),
        phase1_teacher_policy=omni,
    )
    traj_sf, _ = tr_sf.phase1_collect(1, p_student=0.0)
    assert not bool(traj_sf["action_mask"][0].any().item()), "Silent fault must mask ALL ports (incl. MV 2) on mixed unit u0"
    assert bool(traj_sf["action_mask"][1].all().item()), "Healthy mixed unit u1 stays active"
    assert bool(traj_sf["action_mask"][4].all().item()), "Non-outer_pi_sp unit u4 must NOT be masked by WCL obs_clean"

    # 3. Hidden cap on MV 2 of u0 (mixed) & u4 (non-wired): u0 MV 2 masked, u4 MV 2 untouched!
    tr_cap = M6Trainer(
        _base_cfg(
            tmp_path / "wu_cap", phase1_batch_size=8, update_micro_batch=8,
            aux_coef=0.0, omni_wcl_whole_unit=True, omni_wcl_tanh_cap=0.0,
        ),
        ticket_sampler=lambda _i, _c: tkt_8,
        batch_builder=lambda t, **kw: _build_hetero_wired_8u(t, hidden_cap_mv2_u0_and_u4=True, **kw),
        phase1_teacher_policy=omni,
    )
    traj_cap, _ = tr_cap.phase1_collect(1, p_student=0.0)
    assert not bool(traj_cap["action_mask"][0, :, 2].any().item()), "Hidden cap must mask co-located MV 2 on mixed unit u0"
    assert bool(traj_cap["action_mask"][0, :, 0].all().item()), "Uncapped MV 0 on u0 stays active"
    assert bool(traj_cap["action_mask"][4, :, 2].all().item()), "Non-outer_pi_sp unit u4 MV 2 stays untouched under OmniPlan"

    # 4. Stuck co-located direct MV 2 on u0 (`tr_step=False`) with strong exec_noise:
    #    exec_t on u0 MV 2 AND u0..3 MV 1 MUST remain exact 0.0 (never perturbed by exec_noise)!
    orig_hstep = m6_tr.hflash_step
    exec_ctrl: list[torch.Tensor] = []

    def _rec_step(b: Any, st: Any, a: torch.Tensor, k: int, **kw: Any) -> tuple[Any, Any]:
        if k >= 40:
            exec_ctrl.append(a.detach().to(torch.float32).clone())
        return orig_hstep(b, st, a, k, **kw)

    monkeypatch.setattr(m6_tr, "hflash_step", _rec_step)
    tr_stk = M6Trainer(
        _base_cfg(
            tmp_path / "wu_stk", phase1_batch_size=8, update_micro_batch=8, aux_coef=0.0,
            omni_wcl_whole_unit=True, omni_wcl_tanh_cap=0.0, exec_noise_std=0.30, exec_noise_prob=1.0,
        ),
        ticket_sampler=lambda _i, _c: tkt_8,
        batch_builder=lambda t, **kw: _build_hetero_wired_8u(t, stick_direct_mv2_u0=True, **kw),
        phase1_teacher_policy=omni,
    )
    traj_stk, _ = tr_stk.phase1_collect(1, p_student=0.0)
    monkeypatch.setattr(m6_tr, "hflash_step", orig_hstep)
    exec_t_all = torch.stack(exec_ctrl, dim=1)  # (8, 8, 3)
    assert float(exec_t_all[:4, :, 1].abs().max().item()) == 0.0, "Untrusted outer_pi_sp must NOT receive exec_noise"
    assert float(exec_t_all[0, :, 2].abs().max().item()) == 0.0, "Untrusted stuck co-located direct MV 2 must NOT receive exec_noise"
    assert float(traj_stk["oracle_a_can"][0, :, 2].abs().max().item()) == 0.0

    # 5. All-WCL batch (`outer_pi_u.all() == True` with `omni_wcl_whole_unit=True`):
    #    ZERO OmniPlan `AIOM2Controller.act` or `forward_seq` calls for both p_student=0.0 and p_student=0.70!
    orig_act = AIOM2Controller.act
    orig_fseq = AIOM2Net.forward_seq

    def _forbid_act(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("All-WCL whole-unit batch MUST skip AIOM2Controller.act!")

    def _forbid_fseq(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("All-WCL whole-unit batch MUST skip OmniPlan forward_seq relabeling!")

    monkeypatch.setattr(AIOM2Controller, "act", _forbid_act)
    monkeypatch.setattr(AIOM2Net, "forward_seq", _forbid_fseq)
    tkt_4 = _wired_ticket(prehistory_steps=40, prior_mode="full", batch_size=4)
    for p_stu in (0.0, 0.70):
        tr_all = M6Trainer(
            _base_cfg(
                tmp_path / f"all_wcl_{p_stu}", phase1_batch_size=4, update_micro_batch=4,
                omni_wcl_whole_unit=True, omni_wcl_tanh_cap=0.0,
            ),
            ticket_sampler=lambda _i, _c: tkt_4, batch_builder=_build_mixed_wired_4u, phase1_teacher_policy=omni,
        )
        traj_all, _ = tr_all.phase1_collect(1, p_student=p_stu)
        assert float(traj_all["oracle_a_can"][:, :, 0].abs().max().item()) > 0.35
        assert float(traj_all["oracle_a_can"][:, :, 2].abs().max().item()) > 0.35
        assert float(traj_all["oracle_a_can"][:, :, 1].abs().max().item()) == 0.0
    monkeypatch.setattr(AIOM2Controller, "act", orig_act)
    monkeypatch.setattr(AIOM2Net, "forward_seq", orig_fseq)
