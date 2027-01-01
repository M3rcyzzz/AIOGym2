"""Comprehensive tests for opt-in Single-Slot MV mode (`single_slot_mv=True`),
`AIOM6PublicController(..., delegate_unknown_dir_to_hold=True)`, W5<->W1 `mv_wp_dir_known`
alignment, Phase-1/Phase-2 trainers, `certify_release.py` Gate-1 purity, and
`scripts/bench_single_slot_wallclock.py`.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m4.dev_diag_720 import DEFAULT_SUITE_ORDER, build_dev_diag_batch
from aio.m6.controller import (
    AIOM6ControlV1Session,
    AIOM6PublicController,
    load_m6_controller,
    load_m6_or_m7_deep_checkpoint,
)
from aio.m6.model import (
    M6AuxPhysicsHeads,
    M6Config,
    M6Policy,
    compute_aux_physics_loss,
    compute_selective_edge_bce_loss,
    extract_m6_step_features,
    resolve_mv_wp_dir_known,
)
from aio.m6.rloo_v2_trainer import RLOOV2TrainConfig, RLOOV2Trainer
from aio.m6.step_fastpath import CUDAGraphM6Stepper, FusedObsFeaturePacker
from aio.m6.trainer import M6TrainConfig, M6Trainer
from aio.m7.deep_policy import M7DeepConfig, M7DeepPolicy, m7_deep_step_flops
from hflash.core.step import observe as hflash_observe, reset as hflash_reset
from hflash.plants import prior as PR
from hflash.protocol.obs import PublicSpec, build_obs
from hflash.wiring import ROLE_OUTER_PI_SP
from scripts import bench_single_slot_wallclock as bench_ss
from scripts import certify_release
from scripts import train_m6 as train_m6_cli
from scripts import train_m6_rloo_v2 as train_rloo_cli


def _make_synth_seq(
    B: int,
    T: int,
    C: int,
    M: int,
    *,
    obs_version: str = "clean_v2",
    seed: int = 123,
    all_dual: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    mf_dim = 20 if obs_version in ("clean_v2", "clean_v3") else 16
    cv_feat = torch.randn(B, T, C, 24, generator=g) * 0.5
    mv_feat = torch.randn(B, T, M, mf_dim, generator=g) * 0.5
    cv_mask = torch.ones(B, T, C)
    mv_mask = torch.ones(B, T, M)
    if C >= 4:
        cv_mask[:, :, -1] = 0.0
    if M >= 4:
        mv_mask[:, :, -1] = 0.0
    if all_dual:
        dual_mv = mv_mask > 0.5
        s_sign = torch.ones(B, T, M)
    else:
        dual_mv = torch.zeros(B, T, M, dtype=torch.bool)
        dual_mv[:, :, 0] = True
        if M >= 3:
            dual_mv[:, :, 2] = True
        dual_mv = dual_mv & (mv_mask > 0.5)
        s_sign = torch.ones(B, T, M)
        if M >= 2:
            s_sign[:, :, 1] = -1.0
    # Populate explicit sign_can channel cleanly
    sign_col = 8 if mf_dim == 20 else 6
    mv_feat[..., sign_col] = (~dual_mv).float() * mv_mask
    pair_prior = torch.zeros(B, T, C, M, 3)
    for j in range(min(C, M)):
        known_j = (~dual_mv[:, :, j]).float() * cv_mask[:, :, j] * mv_mask[:, :, j]
        pair_prior[:, :, j, j, 0] = known_j
        pair_prior[:, :, j, j, 1] = known_j
        pair_prior[:, :, j, j, 2] = cv_mask[:, :, j] * mv_mask[:, :, j]
    cv_feat = cv_feat * cv_mask[..., None]
    mv_feat = mv_feat * mv_mask[..., None]
    return cv_feat, mv_feat, pair_prior, cv_mask, mv_mask, s_sign, dual_mv


def _make_public_obs(
    B: int,
    C: int,
    M: int,
    *,
    gain_sign: torch.Tensor,
    mv_mask: torch.Tensor,
    mv_wp_dir_known: torch.Tensor | None = None,
    mv_pos: torch.Tensor | None = None,
) -> dict[str, Any]:
    y = torch.linspace(-0.4, 0.4, C).unsqueeze(0).expand(B, C).clone()
    u = torch.zeros(B, M) if mv_pos is None else mv_pos.clone()
    u_lo = torch.full((B, M), -1.0)
    u_hi = torch.full((B, M), 1.0)
    slew = torch.full((B, M), 0.1)
    cv_mask = torch.ones(B, C)
    pairing = torch.zeros(B, C, M)
    for j in range(min(C, M)):
        pairing[:, j, j] = 1.0
    obs = dict(
        build_obs(
            y=y,
            prev_y=y * 0.9,
            target=torch.zeros(B, C),
            prev_target=torch.zeros(B, C),
            lo=torch.full((B, C), -2.0),
            hi=torch.full((B, C), 2.0),
            scale=torch.ones(B, C),
            tol=torch.full((B, C), 0.5),
            cv_mask=cv_mask,
            cv_is_tracked=torch.ones(B, C),
            cv_is_zone=torch.zeros(B, C),
            cv_is_dv=torch.zeros(B, C),
            cv_known=torch.ones(B, C),
            cv_age=torch.zeros(B, C),
            cv_priority=torch.ones(B, C),
            u=u,
            prev_u=u,
            u_lo=u_lo,
            u_hi=u_hi,
            slew=slew,
            mv_mask=mv_mask,
            pairing=pairing,
            gain_sign=gain_sign,
            dt=torch.ones(B),
            units="physical",
        )
    )
    obs["mv_slew_nom"] = slew.clone()
    if mv_wp_dir_known is not None:
        obs["mv_wp_dir_known"] = mv_wp_dir_known.clone()
    return obs


# ==============================================================================
# 1. Legacy Parity (`single_slot_mv=False` Default)
# ==============================================================================
def test_default_single_slot_mv_false_preserves_legacy_dual_slot_parity() -> None:
    cfg_m6 = M6Config(size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=2, d_ff=64, obs_version="clean_v2", action_space="box_v2")
    cfg_m7 = M7DeepConfig(size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=2, d_ff=64)
    assert cfg_m6.single_slot_mv is False
    assert cfg_m7.single_slot_mv is False

    # Legacy checkpoints omitting `single_slot_mv` load with `single_slot_mv=False`
    d6 = cfg_m6.to_dict()
    d6.pop("single_slot_mv")
    assert M6Config.from_dict(d6).single_slot_mv is False
    d7 = cfg_m7.to_dict()
    d7.pop("single_slot_mv")
    assert M7DeepConfig.from_dict(d7).single_slot_mv is False

    # When `single_slot_mv=False` and `dual_mv` has True entries, both policies still use `Ms == 2*M`
    torch.manual_seed(7)
    pol6 = M6Policy(cfg_m6).eval()
    pol7 = M7DeepPolicy(cfg_m7).eval()
    inp = _make_synth_seq(2, 6, 4, 3, obs_version="clean_v2", all_dual=True)
    with torch.no_grad():
        o6 = pol6.forward_seq(*inp, compact_ms=False)
        o7 = pol7.forward_seq(*inp, compact_ms=False)
    assert o6["state"].gru_h.shape[1] == 4 + 2 * 3
    assert o6["state"].edge_ema.shape[2] == 2 * 3
    assert o7["state"].ms_slots == 2 * 3
    assert o7["state"].gru_h.shape[1] == 4 + 2 * 3


# ==============================================================================
# 2. Single-Slot (`Ms == M` Always, Zero 2x Expansion, No Odd Subtraction, Seq==Step)
# ==============================================================================
@pytest.mark.parametrize(
    "policy_kind",
    ["m6_gapless_slew", "m6_gapless_box_coordv2", "m6_bicausal_box", "m7_deep"],
)
def test_single_slot_mv_ms_equals_m_and_seq_step_parity(policy_kind: str) -> None:
    torch.manual_seed(42)
    B, T, C, M = 2, 10, 5, 4
    if policy_kind == "m6_gapless_slew":
        cfg = M6Config(
            size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=2, d_ff=64,
            selective_graph=True, obs_version="m2_legacy", action_space="slew_v1",
            edge_gate_mode="softmax_sink", single_slot_mv=True,
        )
        pol: M6Policy = M6Policy(cfg).eval()
        obs_v = "m2_legacy"
    elif policy_kind == "m6_gapless_box_coordv2":
        cfg = M6Config(
            size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=2, d_ff=64,
            selective_graph=True, obs_version="clean_v2", action_space="box_v2",
            edge_gate_mode="softmax_sink", use_latent_coord_v2=True, single_slot_mv=True,
        )
        pol = M6Policy(cfg).eval()
        obs_v = "clean_v2"
    elif policy_kind == "m6_bicausal_box":
        cfg = M6Config(
            size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=2, d_ff=64,
            selective_graph=True, obs_version="clean_v2", action_space="box_v2",
            edge_gate_mode="softmax_sink", edge_pipe_mode="bicausal", single_slot_mv=True,
        )
        pol = M6Policy(cfg).eval()
        obs_v = "clean_v2"
    else:
        cfg7 = M7DeepConfig(
            size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=2, d_ff=64,
            obs_version="clean_v2", action_space="box_v2", single_slot_mv=True,
        )
        pol = M7DeepPolicy(cfg7).eval()
        obs_v = "clean_v2"
        assert m7_deep_step_flops(cfg7, C, M, compact_ms=False)["total"] == m7_deep_step_flops(cfg7, C, M, compact_ms=True)["total"]

    inp = _make_synth_seq(B, T, C, M, obs_version=obs_v, seed=99, all_dual=False)
    cv_f, mv_f, pp, cm, mm, ss, dm = inp
    assert bool(dm.any().item()), "Test input must contain active gain_sign==0 (dual_mv) channels"

    with torch.no_grad():
        # Even when caller passes compact_ms=False AND dual_mv has True entries, Ms MUST stay == M!
        out_seq = pol.forward_seq(*inp, return_features=True, return_aux=True, compact_ms=False)
        st = out_seq["state"]
        assert st.gru_h.shape == (B, C + M, 32), f"Expected N=C+M={C+M}, got {st.gru_h.shape}"
        if isinstance(pol, M7DeepPolicy):
            assert st.ms_slots == M
            assert st.edge_state.k_mv_ring.shape[1] == M
        elif pol.cfg.edge_pipe_mode == "bicausal":
            assert st.bicausal_state is not None
            assert st.bicausal_state.k_mv_ring.shape[1] == M
        else:
            assert st.edge_ema.shape[2] == M
            assert st.k_ring.shape[1] == M
            assert st.pipe_ring.shape[1] == M

        assert out_seq["h_mv_phys"].shape == (B, T, M, 32)
        assert out_seq["e_cm_phys"].shape == (B, T, C, M, 16)
        assert out_seq["aux"]["sel_logits_pipe"].shape == (B, T, C, M)

        # Selective edge BCE & Aux physics heads work seamlessly with Ms == M + active dual_mv
        keff = torch.randn(B, T, C, M)
        sel_loss, _ = compute_selective_edge_bce_loss(
            out_seq["aux"], keff, cv_mask=cm, mv_mask=mm, dual_mv=dm, s_sign=ss,
            has_prior=pp[..., 2], edge_gate_mode="softmax_sink", policy=pol,
        )
        assert torch.isfinite(sel_loss)
        aux_heads = M6AuxPhysicsHeads(32, 16)
        ap = aux_heads(out_seq["h_cv"], out_seq["h_mv_phys"], out_seq["e_cm_phys"])
        assert ap["pair_pred"].shape == (B, T, C, M, 9)

        # Exact forward_seq == step parity (< 1e-5) for BOTH inplace_state=False and inplace_state=True
        for inplace in (False, True):
            st_run = None
            mu_steps, pub_steps = [], []
            for t in range(T):
                r = pol.step(
                    cv_f[:, t], mv_f[:, t], pp[:, t], cm[:, t], mm[:, t], ss[:, t], dm[:, t],
                    state=st_run, inplace_state=inplace, compact_ms=False,
                )
                st_run = r["state"]
                assert st_run.gru_h.shape[1] == C + M
                mu_steps.append(r["mu_phys"])
                pub_steps.append(r["a_pub"])
            mu_st = torch.stack(mu_steps, dim=1)
            pub_st = torch.stack(pub_steps, dim=1)
            diff_mu = (out_seq["mu_phys"] - mu_st).abs().max().item()
            diff_pub = (out_seq["a_pub"] - pub_st).abs().max().item()
            assert diff_mu < 1e-5, f"{policy_kind} (inplace={inplace}) mu_phys seq!=step diff={diff_mu:.3e}"
            assert diff_pub < 1e-5, f"{policy_kind} (inplace={inplace}) a_pub seq!=step diff={diff_pub:.3e}"

        # Passing an incompatible 2*M state to a single_slot_mv=True policy raises ValueError
        bad_st = pol.init_state(B, C, 2 * M, device="cpu")
        with pytest.raises(ValueError, match="single_slot_mv=True"):
            pol.step(cv_f[:, 0], mv_f[:, 0], pp[:, 0], cm[:, 0], mm[:, 0], ss[:, 0], dm[:, 0], state=bad_st)


def test_single_slot_has_no_odd_mirror_subtraction_and_stepper_stays_ms_eq_m() -> None:
    torch.manual_seed(11)
    cfg_dual = M6Config(size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=2, d_ff=64, obs_version="clean_v2", action_space="box_v2", single_slot_mv=False)
    cfg_ss = M6Config(size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=2, d_ff=64, obs_version="clean_v2", action_space="box_v2", single_slot_mv=True)
    pol_dual = M6Policy(cfg_dual).eval()
    pol_ss = M6Policy(cfg_ss).eval()
    pol_ss.load_state_dict(pol_dual.state_dict(), strict=True)
    # Set a non-zero bias on mu_head final linear to make odd-subtraction vs single-slot unambiguous
    with torch.no_grad():
        pol_dual.mu_head[3].bias.fill_(0.75)
        pol_ss.mu_head[3].bias.fill_(0.75)

    # All-zero symmetric MV input with gain_sign=0 (dual_mv=True):
    # Dual-slot computes 0.5*(mu_+ - mu_-) == 0.0 identically; single-slot preserves direct readout != 0!
    B, C, M = 2, 4, 3
    cv_f = torch.zeros(B, C, 24)
    mv_f = torch.zeros(B, M, 20)
    pp = torch.zeros(B, C, M, 3)
    cm = torch.ones(B, C)
    mm = torch.ones(B, M)
    ss = torch.ones(B, M)
    dm = torch.ones(B, M, dtype=torch.bool)
    with torch.no_grad():
        od = pol_dual.step(cv_f, mv_f, pp, cm, mm, ss, dm, compact_ms=False)
        os_ = pol_ss.step(cv_f, mv_f, pp, cm, mm, ss, dm, compact_ms=False)
        assert od["mu_phys"].abs().max().item() < 1e-6, "Dual-slot odd subtraction cancels symmetric input to 0"
        assert os_["mu_phys"].abs().min().item() > 0.25, "Single-slot must NOT apply 0.5*(mu_+ - mu_-) mirror subtraction"

        # CUDAGraphM6Stepper forces Ms == M on single_slot_mv=True even if compact_ms=False is passed
        stepper = CUDAGraphM6Stepper(pol_ss, backend="eager")
        st_out = stepper.step(cv_f, mv_f, pp, cm, mm, ss, dm, state=None, compact_ms=False)
        assert st_out["state"].edge_ema.shape[2] == M
        assert (st_out["mu_phys"] - os_["mu_phys"]).abs().max().item() < 1e-5


# ==============================================================================
# 3. W5 <-> W1 `mv_wp_dir_known` Interface Alignment
# ==============================================================================
@pytest.mark.parametrize("obs_version", ["clean_v2", "clean_v3", "m2_legacy"])
def test_mv_wp_dir_known_takes_precedence_and_matches_fused_packer(obs_version: str) -> None:
    B, C, M = 2, 4, 3
    mv_mask = torch.ones(B, M)
    gain_sign = torch.tensor([[1.0, -1.0, 0.0], [-1.0, 1.0, 1.0]])
    # Explicitly mark channel 1 on unit 0 and channel 0 on unit 1 as unknown via `mv_wp_dir_known`
    wp_dir_known = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])

    obs_with = _make_public_obs(B, C, M, gain_sign=gain_sign, mv_mask=mv_mask, mv_wp_dir_known=wp_dir_known)
    obs_without = _make_public_obs(B, C, M, gain_sign=gain_sign, mv_mask=mv_mask, mv_wp_dir_known=None)

    dk_with = resolve_mv_wp_dir_known(obs_with)
    dk_without = resolve_mv_wp_dir_known(obs_without)
    assert torch.equal(dk_with, wp_dir_known > 0.5)
    assert torch.equal(dk_without, gain_sign.abs() > 0.5)

    cf_w, mf_w, pp_w, cm_w, mm_w, ss_w, dm_w, _ = extract_m6_step_features(
        obs_with, units="physical", obs_version=obs_version, action_space="box_v2"
    )
    sign_col = 8 if obs_version in ("clean_v2", "clean_v3") else 6
    assert torch.equal(mf_w[..., sign_col] > 0.5, wp_dir_known > 0.5)
    assert torch.equal(dm_w, (~(wp_dir_known > 0.5)) & (mv_mask > 0.5))
    # Unconfirmed channel with gain_sign=-1 preserves physical sign (+1.0) instead of flipping!
    assert float(ss_w[0, 1].item()) == 1.0
    assert float(ss_w[1, 0].item()) == 1.0

    # FusedObsFeaturePacker matches extract_m6_step_features cleanly
    packer = FusedObsFeaturePacker(B, C, M, units="physical", obs_version=obs_version, action_space="box_v2", device="cpu")
    p_out = packer.pack(obs_with)
    assert (p_out[0] - cf_w).abs().max().item() < 1e-5
    assert (p_out[1] - mf_w).abs().max().item() < 1e-5
    assert (p_out[2] - pp_w).abs().max().item() < 1e-5
    assert torch.equal(p_out[5], ss_w)
    assert torch.equal(p_out[6], dm_w)

    # Also verify inconsistent `mv_wp_dir_known=1` with `gain_sign=0` NEVER forges `+1`!
    obs_forge = _make_public_obs(
        B, C, M,
        gain_sign=torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 1.0]]),
        mv_mask=mv_mask,
        mv_wp_dir_known=torch.ones(B, M),
    )
    dk_forge = resolve_mv_wp_dir_known(obs_forge)
    assert torch.equal(dk_forge, torch.tensor([[True, False, False], [True, False, True]]))
    _, _, _, _, _, _, dm_f, _ = extract_m6_step_features(
        obs_forge, units="physical", obs_version=obs_version, action_space="box_v2"
    )
    p_f = packer.pack(obs_forge)
    assert torch.equal(dm_f, ~dk_forge)
    assert torch.equal(p_f[6], dm_f)


# ==============================================================================
# 4. Controller Delegation (`delegate_unknown_dir_to_hold=True`) & Coverage %
# ==============================================================================
@pytest.mark.parametrize("arch", ["m6", "m7_deep"])
@pytest.mark.parametrize("action_space", ["slew_v1", "box_v2"])
@pytest.mark.parametrize("use_wp_flag", [False, True])
def test_controller_delegate_unknown_dir_to_hold_and_coverage_accounting(
    arch: str, action_space: str, use_wp_flag: bool
) -> None:
    torch.manual_seed(55)
    if arch == "m6":
        pol: M6Policy = M6Policy(
            M6Config(
                size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=2, d_ff=64,
                obs_version="clean_v2", action_space=action_space, single_slot_mv=True,
            )
        ).eval()
    else:
        pol = M7DeepPolicy(
            M7DeepConfig(
                size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=2, d_ff=64,
                obs_version="clean_v2", action_space=action_space, single_slot_mv=True,
            )
        ).eval()
    # Non-zero mu bias guarantees policy proposes non-zero moves on all active MVs before delegation
    with torch.no_grad():
        pol.mu_head[3].bias.fill_(1.2)

    # 4 units x 4 MVs (slot 3 inactive on unit 0):
    #   unit 0: active={0,1,2}, known={0,1,2} -> FULL takeover (3/3)
    #   unit 1: active={0,1,2,3}, known={0,1} -> PARTIAL takeover (2/4)
    #   unit 2: active={0,1,2,3}, known={}    -> ZERO takeover (0/4)
    #   unit 3: active={0,1,2,3}, known={0,1,2,3} -> FULL takeover (4/4)
    # Total active MVs per tick = 3 + 4 + 4 + 4 = 15; taken = 3 + 2 + 0 + 4 = 9 -> 60.0%
    # Unit breakdown: Full=2/4 (50%), Partial=1/4 (25%), Zero=1/4 (25%)
    B, C, M = 4, 4, 4
    mv_mask = torch.tensor(
        [
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )
    known_mask = torch.tensor(
        [
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )
    gain_sign = torch.where(known_mask > 0.5, torch.tensor([[1.0, -1.0, 1.0, 0.0], [1.0, -1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [-1.0, 1.0, -1.0, 1.0]]), torch.zeros(B, M))
    if use_wp_flag:
        # Even if gain_sign has non-zero stale values on unconfirmed channels, mv_wp_dir_known wins!
        obs_gs = torch.ones(B, M) * mv_mask
        obs_wp = known_mask.clone()
    else:
        obs_gs = gain_sign
        obs_wp = None

    # Intentionally place unit 2 slot 0 slightly below u_lo=-1.0 to verify exact 0.0 delegation even out-of-box!
    mv_pos = torch.zeros(B, M)
    mv_pos[2, 0] = -1.25
    obs = _make_public_obs(B, C, M, gain_sign=obs_gs, mv_mask=mv_mask, mv_wp_dir_known=obs_wp, mv_pos=mv_pos)

    ctl_del = AIOM6PublicController(pol, device="cpu", units="physical", delegate_unknown_dir_to_hold=True)
    ctl_del.reset(PublicSpec(ncv=C, nmv=M, dt=1.0, units="physical", paired=True))

    for _ in range(3):
        a = ctl_del.act(obs)
        assert ctl_del._episode_compact_ms is True
        assert ctl_del._m6_state is not None
        assert ctl_del._m6_state.gru_h.shape[1] == C + M
        # Every unconfirmed-direction MV MUST output exact 0.0!
        unk = (known_mask < 0.5)
        assert torch.all(a[unk] == 0.0), f"Non-zero action leaked on delegated MV: {a[unk]}"
        assert ctl_del.last_raw_action is not None
        assert torch.all(ctl_del.last_raw_action[unk] == 0.0)
        assert ctl_del._obs_tracker is not None
        assert torch.all(ctl_del._obs_tracker.prev_act[unk] == 0.0)
        # Confirmed active MVs remain active (non-zero because mu bias = 1.2)
        conf_act = (known_mask > 0.5) & (mv_mask > 0.5)
        assert (a[conf_act].abs() > 1e-4).all()

    stats = ctl_del.get_takeover_coverage_stats(whole_plant_cost=3.1415)
    assert stats["ticks"] == 3
    assert stats["n_units"] == 4
    assert stats["takeover_mv_coverage_pct"] == pytest.approx(60.0, abs=1e-4)
    assert stats["takeover_unit_full_pct"] == pytest.approx(50.0, abs=1e-4)
    assert stats["takeover_unit_partial_pct"] == pytest.approx(25.0, abs=1e-4)
    assert stats["takeover_unit_zero_pct"] == pytest.approx(25.0, abs=1e-4)
    assert stats["whole_plant_cost"] == pytest.approx(3.1415, abs=1e-6)
    assert len(stats["per_tick_mv_coverage_pct"]) == 3
    assert all(x == pytest.approx(60.0, abs=1e-4) for x in stats["per_tick_mv_coverage_pct"])

    # Also check single_slot_mv=True stays compact_ms=True even in blind mode (paired=False)
    ctl_blind = AIOM6PublicController(pol, device="cpu", units="physical", paired=False, delegate_unknown_dir_to_hold=True)
    ctl_blind.reset(PublicSpec(ncv=C, nmv=M, dt=1.0, units="physical", paired=False))
    a_b = ctl_blind.act(obs)
    assert ctl_blind._episode_compact_ms is True
    assert ctl_blind._m6_state is not None and ctl_blind._m6_state.gru_h.shape[1] == C + M
    assert torch.all(a_b == 0.0)
    b_stats = ctl_blind.get_takeover_coverage_stats()
    assert b_stats["takeover_mv_coverage_pct"] == 0.0
    assert b_stats["issuable_opportunity_coverage_pct"] == 0.0
    assert b_stats["takeover_unit_zero_pct"] == 100.0


def test_issuable_opportunity_coverage_strict_intersection_and_fallback() -> None:
    """Verify `issuable_opportunity_coverage_pct` strictly intersects `active & mv_write_auth & mv_issue_eligible`,
    falls back cleanly to `active & mv_write_auth` when `mv_issue_eligible` is absent, and NEVER uses
    non-zero action count as a proxy for opportunities (#827 #8272563189 / W1 contract)."""
    torch.manual_seed(61)
    pol = M6Policy(
        M6Config(
            size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=2, d_ff=64,
            obs_version="clean_v2", action_space="box_v2", single_slot_mv=True,
        )
    ).eval()
    # Zero out final mu_head weights & bias so policy emits exact 0.0 on EVERY channel!
    # Proves coverage counts true issuable opportunities owned, NOT non-zero action count!
    with torch.no_grad():
        pol.mu_head[3].weight.zero_()
        pol.mu_head[3].bias.zero_()

    B, C, M = 2, 4, 4
    # Active MVs: all 4 on unit 0, slots 0..2 on unit 1 -> 7 active MVs total
    mv_mask = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0]])
    # Confirmed direction: slots {0, 1} on unit 0, slot {0} on unit 1 -> 3/7 = 42.8571% assignment cov
    wp_known = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    gain_sign = torch.where(wp_known > 0.5, torch.ones(B, M), torch.zeros(B, M))
    # mv_write_auth: unit 0 {0, 2, 3} (slot 1 local-manual!), unit 1 {0, 1} -> 5 active & write_auth
    #   of which known = unit 0 {0}, unit 1 {0} -> 2/5 = 40.0%
    mv_write_auth = torch.tensor([[1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0]])
    # mv_issue_eligible: unit 0 {0, 3} (slot 2 write-window closed!), unit 1 {0} (slot 1 pending!) -> 3 issuable opps
    #   of which known = unit 0 {0}, unit 1 {0} -> 2/3 = 66.6667%
    mv_issue_eligible = torch.tensor([[1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 1.0]])

    # Case 1: Both `mv_write_auth` and `mv_issue_eligible` present
    obs_full = _make_public_obs(B, C, M, gain_sign=gain_sign, mv_mask=mv_mask, mv_wp_dir_known=wp_known)
    obs_full["mv_write_auth"] = mv_write_auth
    obs_full["mv_issue_eligible"] = mv_issue_eligible
    ctl_full = AIOM6PublicController(pol, device="cpu", units="physical", delegate_unknown_dir_to_hold=True)
    ctl_full.reset(PublicSpec(ncv=C, nmv=M, dt=1.0, units="physical", paired=True))
    a_zero = ctl_full.act(obs_full)
    assert torch.all(a_zero == 0.0), "Zero-head policy must emit exact 0.0 everywhere"
    st_full = ctl_full.get_takeover_coverage_stats()
    assert st_full["active_mv_ticks"] == 7
    assert st_full["taken_mv_ticks"] == 3
    assert st_full["takeover_mv_coverage_pct"] == pytest.approx(300.0 / 7.0, abs=1e-3)
    assert st_full["issuable_opportunity_ticks"] == 3
    assert st_full["issuable_taken_ticks"] == 2
    assert st_full["issuable_opportunity_coverage_pct"] == pytest.approx(200.0 / 3.0, abs=1e-3)
    assert st_full["per_unit_issuable_opportunity_ticks"] == [2, 1]
    assert st_full["per_unit_issuable_taken_ticks"] == [1, 1]
    assert st_full["per_unit_issuable_opportunity_coverage_pct"] == [50.0, 100.0]

    # Case 2: `mv_issue_eligible` absent -> falls back cleanly to `active & mv_write_auth` (2/5 = 40.0%)
    obs_no_elig = _make_public_obs(B, C, M, gain_sign=gain_sign, mv_mask=mv_mask, mv_wp_dir_known=wp_known)
    obs_no_elig["mv_write_auth"] = mv_write_auth
    ctl_fb = AIOM6PublicController(pol, device="cpu", units="physical", delegate_unknown_dir_to_hold=True)
    ctl_fb.reset(PublicSpec(ncv=C, nmv=M, dt=1.0, units="physical", paired=True))
    ctl_fb.act(obs_no_elig)
    st_fb = ctl_fb.get_takeover_coverage_stats()
    assert st_fb["issuable_opportunity_ticks"] == 5
    assert st_fb["issuable_taken_ticks"] == 2
    assert st_fb["issuable_opportunity_coverage_pct"] == pytest.approx(40.0, abs=1e-3)


# ==============================================================================
# 5. Checkpoint Reload (`weights_only=True`) & `certify_release.py` Gate-1 Purity
# ==============================================================================
@pytest.mark.parametrize("arch", ["m6", "m7_deep"])
def test_single_slot_checkpoint_roundtrip_and_gate1_purity(arch: str, tmp_path: Path) -> None:
    torch.manual_seed(17)
    if arch == "m6":
        pol: M6Policy = M6Policy(
            M6Config(
                size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=2, d_ff=64,
                selective_graph=True, obs_version="clean_v2", action_space="box_v2",
                edge_gate_mode="softmax_sink", single_slot_mv=True,
            )
        ).eval()
    else:
        pol = M7DeepPolicy(
            M7DeepConfig(
                size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=2, d_ff=64,
                single_slot_mv=True,
            )
        ).eval()

    ckpt = tmp_path / f"{arch}_single_slot.pt"
    pol.save_deploy_checkpoint(ckpt, checkpoint_step=7)

    reloaded, meta = load_m6_or_m7_deep_checkpoint(ckpt, device="cpu", weights_only=True)
    assert reloaded.cfg.single_slot_mv is True
    assert meta["config"]["single_slot_mv"] is True

    ctl, _ = load_m6_controller(ckpt, device="cpu", delegate_unknown_dir_to_hold=True)
    assert ctl.delegate_unknown_dir_to_hold is True
    assert ctl.cfg.single_slot_mv is True

    # Full scripts/certify_release.py Gate-1 check (weights_only=True + AST zero-formula + isolation + control/v1)
    g1 = certify_release.run_gate1_purity_and_contract(
        ckpt,
        controller_type=("m7_deep" if arch == "m7_deep" else "m6"),
        device="cpu",
    )
    assert g1["passed"] is True, f"Gate-1 failed for {arch}: {json.dumps(g1, indent=2)}"
    assert g1["checkpoint_purity"]["passed"] is True
    assert g1["ast_zero_formula"]["passed"] is True
    assert g1["controller_contract"]["passed"] is True


# ==============================================================================
# 6. CLI Wiring + Phase-1 `M6Trainer` & Phase-2 `RLOOV2Trainer` 1-Step CPU Smoke
# ==============================================================================
def test_cli_single_slot_mv_flags_default_false_and_opt_in_true() -> None:
    # train_m6.py
    args_def = train_m6_cli.build_arg_parser().parse_args([])
    cfg_def = train_m6_cli.build_m6_train_config_from_args(args_def)
    assert cfg_def.single_slot_mv is False
    assert cfg_def.to_m6_config().single_slot_mv is False
    assert cfg_def.to_m7_deep_config().single_slot_mv is False

    args_on = train_m6_cli.build_arg_parser().parse_args(["--single-slot-mv", "--arch", "m7_deep", "--m7-preset", "small"])
    cfg_on = train_m6_cli.build_m6_train_config_from_args(args_on)
    assert cfg_on.single_slot_mv is True
    assert cfg_on.to_m6_config().single_slot_mv is True
    assert cfg_on.to_m7_deep_config().single_slot_mv is True

    # train_m6_rloo_v2.py
    r_def = train_rloo_cli.build_config_from_args(train_rloo_cli.build_arg_parser().parse_args([]))
    assert r_def.single_slot_mv is False
    r_on = train_rloo_cli.build_config_from_args(train_rloo_cli.build_arg_parser().parse_args(["--single-slot-mv"]))
    assert r_on.single_slot_mv is True


@pytest.mark.parametrize("arch", ["m6", "m7_deep"])
def test_phase1_and_phase2_trainers_single_slot_1step_cpu_smoke(arch: str, tmp_path: Path) -> None:
    def _small_unpaired_builder(tkt: Any, *, steps: int, device: torch.device) -> tuple[Any, Any, dict[str, Any]]:
        b = PR.build(2, seed=10_000_123, dims=(4, 2, 0, 0), family="standard_v2", device=str(device), permute_slots=False)
        st = hflash_reset(b, calm=False)
        return b, st, {"domain": "hflash_linear", "family": "standard_v2"}

    # Phase 1: M6Trainer (1 step on blind prior=none batch where gain_sign == 0!)
    p1_dir = tmp_path / f"p1_{arch}"
    p1_cfg = M6TrainConfig(
        arch=arch,  # type: ignore[arg-type]
        size="small",
        m7_preset="small",
        obs_version="clean_v2",
        action_space="box_v2",
        selective_graph=True,
        edge_gate_mode="softmax_sink",
        single_slot_mv=True,
        compact_ms=True,
        stage="phase1",
        out_dir=str(p1_dir),
        seed=1234,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        phase1_iters=1,
        phase1_batch_size=2,
        episode_steps=16,
        max_prehistory=4,
        updates_per_iter=1,
        update_micro_batch=2,
        aux_coef=0.2,
        sel_bce_coef=0.1,
        eval_every=999,
        full_eval_steps=(),
        save_every=999,
        env_workers=0,
        resume=None,
    )
    # Shrink policy dims via tiny monkey-free init_from? M6 small is fast enough for 16 ticks on 4x2!
    t1 = M6Trainer(p1_cfg, batch_builder=_small_unpaired_builder)
    assert t1.m6_cfg.single_slot_mv is True
    # Force an unpaired ticket to verify single_slot_mv stays Ms == M even when gain_sign == 0
    tkt_orig = t1.ticket_sampler
    t1.ticket_sampler = lambda idx, c: type(tkt_orig(idx, c))(**{**tkt_orig(idx, c).__dict__, "prior_mode": "none", "use_work_order": False})
    traj, cs = t1.phase1_collect(1, 0.0)
    assert traj["compact_ms"] is True
    assert bool((traj["dual_mv"] > 0.5).any().item()), "Expected blind trajectory with active dual_mv"
    t1.recent_ring.append(traj)
    us = t1.phase1_update(1e-4)
    assert torch.isfinite(torch.tensor(us["loss_total"]))
    p1_ckpt = p1_dir / "actor.pt"
    t1.ema_policy.save_deploy_checkpoint(p1_ckpt, checkpoint_step=1)

    # Phase 2: RLOOV2Trainer (1 step warm-started from Phase-1 single_slot checkpoint on blind batch!)
    p2_dir = tmp_path / f"p2_{arch}"
    p2_cfg = RLOOV2TrainConfig(
        arch=arch,  # type: ignore[arg-type]
        init_from=str(p1_ckpt),
        out_dir=str(p2_dir),
        steps=1,
        seed=6210,
        device="cpu",
        batch_units=2,
        group_size=2,
        t_bptt=8,
        t_tail=4,
        microbatch_units=2,
        ppo_epochs=1,
        bf16=False,
        grad_ckpt=False,
        use_compact_ms=True,
        single_slot_mv=False,  # Intentionally False to verify init_from preserves single_slot_mv=True!
        use_handover_curriculum=False,
        prefix_choices=(0,),
        eval_every=999,
        eval_mode="none",
        full_eval_steps=(),
        save_every=999,
        env_workers=0,
        resume=None,
    )
    t2 = RLOOV2Trainer(p2_cfg, batch_builder=_small_unpaired_builder)
    assert t2.m6_cfg.single_slot_mv is True
    assert t2._is_single_slot is True
    t2_orig = t2.ticket_sampler
    t2.ticket_sampler = lambda idx, c: type(t2_orig(idx, c))(**{**t2_orig(idx, c).__dict__, "prior_mode": "none", "use_work_order": False})
    row = t2.train_step(1)
    assert row["compact_ms"] is True
    assert row["dual_mv_frac"] > 0.5
    assert torch.isfinite(torch.tensor(row["loss_total"]))


# ==============================================================================
# 7. `scripts/bench_single_slot_wallclock.py` Ultra-Slim Canonical Evaluator & Smoke
# ==============================================================================
def test_bench_uses_canonical_hflash_wiring_and_has_zero_adhoc_anchors() -> None:
    # Verify clean subtraction (#8272942340 + single-canonical-bench law): zero ad-hoc anchors or dual tables!
    for removed in (
        "_compute_wired_oracle_scored_losses",
        "build_wired_condition_anchors",
        "certify_batch_write_point_directions",
        "evaluate_table1_legacy_dev",
        "evaluate_table2_new_conditions",
    ):
        assert not hasattr(bench_ss, removed), f"Bloated/ad-hoc helper {removed!r} must be removed!"

    b_orig = build_dev_diag_batch("dev-wired-normal-12x5", n_scale=0.25, steps=32, device="cpu")
    assert b_orig.wiring_spec is not None
    w_orig = b_orig.wiring_spec
    is_outer = (w_orig.role_id == ROLE_OUTER_PI_SP) & (b_orig.c["mvm"] > 0.5)
    assert bool(is_outer.any().item()), "Expected at least one outer_pi_sp port in dev-wired-normal-12x5"
    assert not bool(w_orig.write_point_prior_known[is_outer].any().item())

    obs_orig = hflash_observe(b_orig, hflash_reset(b_orig, calm=True), 0, units="physical")
    b_cert = bench_ss._certify_wp_batch(b_orig)

    # Original batch MUST remain untouched!
    assert not bool(b_orig.wiring_spec.write_point_prior_known[is_outer].any().item())
    assert b_cert.wiring_spec is not None
    assert bool(b_cert.wiring_spec.write_point_prior_known[is_outer].all().item())
    assert bool((b_cert.wiring_spec.certified_gain_sign[is_outer].abs() == 1.0).all().item())

    obs_cert = hflash_observe(b_cert, hflash_reset(b_cert, calm=True), 0, units="physical")
    mvm_pub = obs_cert["mv_mask"] > 0.5
    assert bool((obs_cert["gain_sign"][mvm_pub].abs() > 0.5).all().item())
    assert bool((obs_orig["gain_sign"][mvm_pub].abs() <= 0.5).any().item())


def test_bench_single_slot_wallclock_end_to_end_cpu_smoke(tmp_path: Path) -> None:
    torch.manual_seed(2027)
    pol_d = M6Policy(
        M6Config(
            size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=2, d_ff=64,
            obs_version="clean_v2", action_space="box_v2", single_slot_mv=False,
        )
    ).eval()
    pol_s = M6Policy(
        M6Config(
            size="small", d_ch=32, d_edge=16, n_layers=2, n_heads=2, d_ff=64,
            obs_version="clean_v2", action_space="box_v2", single_slot_mv=True,
        )
    ).eval()
    pol_s.load_state_dict(pol_d.state_dict(), strict=True)
    ckpt_d = tmp_path / "dual.pt"
    ckpt_s = tmp_path / "single.pt"
    pol_d.save_deploy_checkpoint(ckpt_d, checkpoint_step=1)
    pol_s.save_deploy_checkpoint(ckpt_s, checkpoint_step=1)

    # (1) Default run on custom horizon: single canonical evaluator, NO invented ad-hoc 0-100 anchors
    out_eval = tmp_path / "bench_eval"
    args_eval = bench_ss.build_arg_parser().parse_args(
        [
            "--eval-only",
            "--dual-ckpt", str(ckpt_d),
            "--single-ckpt", str(ckpt_s),
            "--eval-mode", "custom",
            "--eval-steps", "12",
            "--eval-n-scale", "0.25",
            "--device", "cpu",
            "--out-dir", str(out_eval),
        ]
    )
    rep = bench_ss.run_benchmark(args_eval)
    assert rep["schema"] == bench_ss.SCHEMA_VERSION
    assert Path(rep["json_path"]).is_file()
    parsed = json.loads(Path(rep["json_path"]).read_text(encoding="utf-8"))
    assert parsed["env_version"]["batch_digest_mode"] == "auto"
    assert parsed["env_version"]["scorer"] == "dev_diag_720_whole_plant_0_100"
    assert "hflash-wiring-v1" in parsed["env_version"]["wiring_env_versions"]
    assert set(parsed["arms"].keys()) == {"dual_slot", "single_slot"}

    for arm in ("dual_slot", "single_slot"):
        ev = parsed["arms"][arm]["eval"]
        assert set(ev["suites"].keys()) == set(DEFAULT_SUITE_ORDER)
        assert ev["suites"]["dev-wired-normal-12x5"]["batch_digest_version"] == "hflash-batch-v3"
        assert ev["suites"]["dev-wired-normal-12x5"]["env_version"] == "hflash-wiring-v1"
        assert ev["suites"]["dev-linear-12x5"]["batch_digest_version"] == "hflash-batch-v2"

        wc = ev["wired_conditions"]
        for sn in bench_ss.WIRED_CONDITION_SUITES:
            row_d = wc["delegate_unconfirmed_to_hold"][sn]
            assert row_d["score_0_100"] is None
            assert row_d["anchor_status"] == "no_matching_ref_pack"
            assert row_d["execution_semantics"] == "partial_takeover_hold_write_point_du0"
            assert row_d["batch_digest_version"] == "hflash-batch-v3"
            assert row_d["env_version"] == "hflash-wiring-v1"
            assert row_d["whole_plant_cost"] is not None
            assert row_d["safe_pct"] is not None
            assert row_d["takeover_mv_coverage_pct"] < 100.0
            assert 0.0 <= row_d["issuable_opportunity_coverage_pct"] <= 100.0
            assert (
                row_d["takeover_unit_full_pct"]
                + row_d["takeover_unit_partial_pct"]
                + row_d["takeover_unit_zero_pct"]
            ) == pytest.approx(100.0, abs=1e-2)

            row_v = wc["verified_wp_direction"][sn]
            assert row_v["score_0_100"] is None
            assert row_v["anchor_status"] == "no_matching_ref_pack"
            assert row_v["execution_semantics"] == "pure_direction_disclosure_same_writable_set"
            assert row_v["batch_sha256_auto"] != row_d["batch_sha256_auto"]
            assert row_v["takeover_mv_coverage_pct"] == pytest.approx(100.0, abs=1e-4)
            assert row_v["issuable_opportunity_coverage_pct"] == pytest.approx(100.0, abs=1e-4)
            assert row_v["whole_plant_cost"] is not None

    txt = bench_ss.format_benchmark_report(parsed)
    assert "[Canonical Benchmark Evaluation]" in txt
    assert "Hold Write-Point (`du=0`)" in txt
    assert "IssCov%" in txt

    # (2) Canonical `--refs-json` exact `batch_sha256_auto` matching: matched slice scores 0-100; unmatched stays None
    dw_row_d = parsed["arms"]["single_slot"]["eval"]["wired_conditions"]["delegate_unconfirmed_to_hold"]["dev-wired-normal-12x5"]
    n_dw = int(dw_row_d["n_units"])
    refs_file = tmp_path / "canonical_refs.json"
    refs_file.write_text(
        json.dumps(
            {
                "modes": {
                    "custom_12_s0.25": {
                        "suites": {
                            "dev-wired-normal-12x5": {
                                "batch_sha256_auto": dw_row_d["batch_sha256_auto"],
                                "env_version": dw_row_d["env_version"],
                                "steps": 12,
                                "n_units": n_dw,
                                "normalizable": True,
                                "hold_losses": [10.0] * n_dw,
                                "oracle_losses": [1.0] * n_dw,
                                "tau_floor": 0.5,
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    rep_m = bench_ss.run_benchmark(
        bench_ss.build_arg_parser().parse_args(
            [
                "--eval-only",
                "--single-ckpt", str(ckpt_s),
                "--refs-json", str(refs_file),
                "--eval-mode", "custom",
                "--eval-steps", "12",
                "--eval-n-scale", "0.25",
                "--device", "cpu",
                "--out-dir", str(tmp_path / "bench_matched"),
            ]
        )
    )
    wcm = rep_m["arms"]["single_slot"]["eval"]["wired_conditions"]
    assert wcm["delegate_unconfirmed_to_hold"]["dev-wired-normal-12x5"]["anchor_status"] == "matched_ref_pack"
    assert wcm["delegate_unconfirmed_to_hold"]["dev-wired-normal-12x5"]["score_0_100"] is not None
    assert wcm["verified_wp_direction"]["dev-wired-normal-12x5"]["anchor_status"] == "no_matching_ref_pack"
    assert wcm["verified_wp_direction"]["dev-wired-normal-12x5"]["score_0_100"] is None

    # (3) Same-wall-clock training mode (1 step each)
    rep_tr = bench_ss.run_benchmark(
        bench_ss.build_arg_parser().parse_args(
            [
                "--trainer", "rloo_v2",
                "--arch", "m6",
                "--init-from", str(ckpt_d),
                "--wall-clock-seconds", "60",
                "--max-steps", "1",
                "--batch-units", "1",
                "--group-size", "2",
                "--t-bptt", "8",
                "--t-tail", "4",
                "--micro-batch", "2",
                "--no-bf16",
                "--no-grad-ckpt",
                "--no-handover-curriculum",
                "--eval-mode", "none",
                "--device", "cpu",
                "--out-dir", str(tmp_path / "bench_train"),
            ]
        )
    )
    for arm, ss_exp in (("dual_slot", False), ("single_slot", True)):
        tr = rep_tr["arms"][arm]["train"]
        assert tr["single_slot_mv"] is ss_exp
        assert tr["steps_completed"] == 1
        assert tr["steps_per_min"] > 0.0
        assert tr["ticks_per_sec"] > 0.0
        assert tr["wall_clock_s"] > 0.0
        assert Path(tr["checkpoint_path"]).is_file()
        pol_chk, _ = load_m6_or_m7_deep_checkpoint(tr["checkpoint_path"], device="cpu", weights_only=True)
        assert pol_chk.cfg.single_slot_mv is ss_exp
