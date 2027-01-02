"""Comprehensive unit & integration tests for opt-in `dual_mv_sigma_floor` in CRN-RLOO v2.

Covers:
  1. Config & CLI validation (`0.0 <= dual_mv_sigma_floor <= 0.5`, allowed to exceed `sigma_max`).
  2. Direct `apply_dual_mv_sigma_floor` + `sample_ar1_exploration_step` / `ar1_sequence_gaussian_log_prob`
     tensor `sigma` broadcasting (`scalar`, `(B, M)` including `B == T`, `(B, 1, M)`, `(B, T, M)`).
  3. Bit-exact legacy parity when `dual_mv_sigma_floor == 0.0` (rollout tensors & post-update weights).
  4. Exact PPO `ratio == 1.0` at epoch 0 (before first optimizer step!) when `dual_mv_sigma_floor == 0.12`
     on mixed known-sign + `dual_mv` (`outer_pi_sp` / `prior=none`) batches in both eager and
     fast-rollout (`cuda_graph_rollout=True, shape_bucketing=True`) modes, plus negative control
     proving unfloored PPO `sigma` breaks `ratio == 1.0`.
  5. Selective `sigma_eff == 0.12` ONLY on non-quiet active `dual_mv` (`outer_pi_sp`, `prior=none`),
     while known-sign (`direct_actuator`, `built_in_sp`, `long_delay_rhp` with `prior=full`) AND
     quiet `dual_mv` units remain strictly at `sigma_base` (`0.048`).
  6. End-to-end CPU `RLOOV2Trainer` smoke test with `sampling_profile="mainline_v2"`,
     `dual_mv_sigma_floor=0.12`, `event_centered_window_prob=0.5`, verifying finite grads,
     non-zero `dual_mv_boost_frac` in `metrics.jsonl`, and clean `actor.pt` deploy reload.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m6.model import M6Config, M6Policy, load_deploy_checkpoint
from aio.m6.rloo_v2 import (
    CRNRLOOV2Config,
    apply_dual_mv_sigma_floor,
    ar1_sequence_gaussian_log_prob,
    sample_ar1_exploration_step,
)
from aio.m6.rloo_v2_trainer import RLOOV2TrainConfig, RLOOV2Trainer
from hflash.core.step import observe as hflash_observe, reset as hflash_reset
from hflash.plants import prior as PR
from hflash.wiring import ChannelWiringSpec, compile_wiring_recipe, init_wiring_state
from scripts.train_m6_rloo_v2 import build_arg_parser, build_config_from_args

_SEQ_KEYS: tuple[str, ...] = ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv")


def _tiny_policy(seed: int = 1601) -> M6Policy:
    torch.manual_seed(seed)
    return M6Policy(
        M6Config(
            size="tiny_s16_dual_mv_sigma_test",
            d_ch=24,
            d_edge=12,
            n_layers=1,
            n_heads=2,
            d_ff=48,
            obs_version="clean_v2",
            action_space="box_v2",
            edge_gate_mode="softmax_sink",
            selective_graph=True,
        )
    )


def _make_mixed_roles_wired_batch(
    n_units: int = 4,
    *,
    seed: int = 10_160_001,
) -> tuple[Any, Any]:
    """Build a real HFlash wired batch with all three roles per unit:
    MV 0 = `outer_pi_sp` (gain_sign == 0 -> dual_mv=True),
    MV 1 = `direct_actuator` (|gain_sign| == 1 -> dual_mv=False),
    MV 2 = `built_in_sp` (|gain_sign| == 1 -> dual_mv=False).
    """
    base = PR.build(
        n_units,
        seed=seed,
        dims=(6, 3, 0, 0),
        family="standard_v2",
        faults=0.0,
        permute_slots=False,
        dtype=torch.float32,
    )
    base.c["mvm"][:] = 1.0
    base.c["psign"] = torch.where(
        base.c["psign"].abs() > 0.5, base.c["psign"], torch.ones_like(base.c["psign"])
    )
    bi_map = {(u, 2): "explicit_inner_pi" for u in range(n_units)}
    specs = [
        [
            ChannelWiringSpec(
                mv_idx=0,
                physical_device_id=f"u{u}:m0",
                write_tag="sp0",
                write_unit="u",
                role="outer_pi_sp",
                inner_pv_idx=0,
                kp=0.20,
                ti=16.0,
                delay_ticks=1,
                sp_lo=-5.0,
                sp_hi=5.0,
            ),
            ChannelWiringSpec(
                mv_idx=1,
                physical_device_id=f"u{u}:m1",
                write_tag="mv1",
                write_unit="u",
                role="direct_actuator",
                delay_ticks=1,
            ),
            ChannelWiringSpec(
                mv_idx=2,
                physical_device_id=f"u{u}:m2",
                write_tag="bi2",
                write_unit="u",
                role="built_in_sp",
                delay_ticks=0,
            ),
        ]
        for u in range(n_units)
    ]
    wb = compile_wiring_recipe(base, specs, builtin_regulators=bi_map)
    st = hflash_reset(wb, calm=False)
    st = st.replace(wiring_state=init_wiring_state(wb, st))
    return wb, st


def test_config_and_cli_validation(tmp_path: Path) -> None:
    """Validate defaults, CLI wiring, floor > sigma_max support, and bounds `[0.0, 0.5]`."""
    assert RLOOV2TrainConfig().dual_mv_sigma_floor == 0.0
    assert CRNRLOOV2Config().dual_mv_sigma_floor == 0.0

    # Default CLI parses to 0.0
    args_def = build_arg_parser().parse_args(["--out-dir", str(tmp_path / "cli_def")])
    cfg_def = build_config_from_args(args_def)
    assert cfg_def.dual_mv_sigma_floor == 0.0

    # Floor exceeding sigma_max is valid and must NOT be clamped down to sigma_max
    args_on = build_arg_parser().parse_args(
        [
            "--out-dir",
            str(tmp_path / "cli_on"),
            "--ar1-rho",
            "0.80",
            "--sigma-min",
            "0.04",
            "--sigma-init",
            "0.048",
            "--sigma-max",
            "0.06",
            "--dual-mv-sigma-floor",
            "0.12",
        ]
    )
    cfg_on = build_config_from_args(args_on)
    assert cfg_on.sigma_max == pytest.approx(0.06)
    assert cfg_on.dual_mv_sigma_floor == pytest.approx(0.12)
    assert CRNRLOOV2Config(std_min=0.04, std_max=0.06, dual_mv_sigma_floor=0.12).dual_mv_sigma_floor == pytest.approx(
        0.12
    )
    assert RLOOV2TrainConfig(dual_mv_sigma_floor=0.5).dual_mv_sigma_floor == pytest.approx(0.5)

    for bad in (-0.01, 0.501, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="dual_mv_sigma_floor"):
            RLOOV2TrainConfig(out_dir=str(tmp_path / "bad"), dual_mv_sigma_floor=bad)
        with pytest.raises(ValueError, match="dual_mv_sigma_floor"):
            CRNRLOOV2Config(dual_mv_sigma_floor=bad)


def test_apply_dual_mv_sigma_floor_and_ar1_tensor_sigma_broadcasting() -> None:
    """Verify selective floor semantics, gradient flow, and AR(1) scalar/(B,M)/(B,T,M) sigma parity."""
    # 1. Direct apply_dual_mv_sigma_floor semantics on (B, M) & (B, T, M)
    sigma_base = torch.tensor(
        [
            [0.048, 0.048, 0.048, 0.150],  # unit 0: non-quiet
            [0.048, 0.048, 0.048, 0.048],  # unit 1: quiet
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    dual_mv = torch.tensor(
        [
            [True, False, True, True],
            [True, False, True, True],
        ],
        dtype=torch.bool,
    )
    mv_mask = torch.tensor(
        [
            [1.0, 1.0, 0.0, 1.0],  # MV 2 inactive!
            [1.0, 1.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    quiet_mask = torch.tensor([False, True], dtype=torch.bool)

    # floor == 0.0 returns sigma_base untouched (exact object identity & all-False boost mask)
    sig0, bm0 = apply_dual_mv_sigma_floor(
        sigma_base, dual_mv=dual_mv, mv_mask=mv_mask, quiet_mask=quiet_mask, dual_mv_sigma_floor=0.0
    )
    assert sig0 is sigma_base
    assert not bool(bm0.any().item())

    # floor == 0.12 boosts ONLY active, non-quiet, dual_mv channels (and preserves sigma_base > floor!)
    sig_eff, bm = apply_dual_mv_sigma_floor(
        sigma_base, dual_mv=dual_mv, mv_mask=mv_mask, quiet_mask=quiet_mask, dual_mv_sigma_floor=0.12
    )
    expected_bm = torch.tensor(
        [
            [True, False, False, True],
            [False, False, False, False],
        ],
        dtype=torch.bool,
    )
    expected_sig = torch.tensor(
        [
            [0.120, 0.048, 0.048, 0.150],
            [0.048, 0.048, 0.048, 0.048],
        ],
        dtype=torch.float32,
    )
    assert torch.equal(bm, expected_bm)
    assert torch.allclose(sig_eff, expected_sig, atol=1e-7, rtol=0.0)

    # Finite gradients: 0.0 on clamped [0,0], 1.0 on every unclamped entry (incl. [0,3] where 0.15 > 0.12)
    sig_eff.sum().backward()
    assert sigma_base.grad is not None
    assert torch.isfinite(sigma_base.grad).all()
    assert float(sigma_base.grad[0, 0].item()) == 0.0
    assert float(sigma_base.grad[0, 1].item()) == 1.0
    assert float(sigma_base.grad[0, 3].item()) == 1.0
    assert float(sigma_base.grad[1, 0].item()) == 1.0

    # 2. AR(1) rollout vs sequence log-prob exact parity for scalar, (B, M) with B == T, (B, 1, M), and (B, T, M)
    B, T, M = 6, 6, 4  # Deliberately set B == T to test unambiguous (B, M) -> (B, 1, M) -> (B, T, M) broadcast!
    rho = 0.80
    gen = torch.Generator(device="cpu").manual_seed(1602)
    mu_seq = torch.randn((B, T, M), generator=gen) * 0.2
    sig_bm = torch.tensor([0.12, 0.048, 0.12, 0.048], dtype=torch.float32)[None, :].expand(B, M).clone()
    sig_bm[B // 2 :] = 0.048  # second half quiet -> all 0.048
    sig_btm = sig_bm[:, None, :].expand(B, T, M).clone()
    exp_mask = torch.tensor([[True, True, False, True]], dtype=torch.bool).expand(B, M)

    e_st = None
    u_l, lp_l = [], []
    rst_seq = torch.zeros((B, T), dtype=torch.bool)
    rst_seq[:, 0] = True
    for t in range(T):
        s = sample_ar1_exploration_step(
            mu_seq[:, t, :],
            sig_bm,
            e_st,
            rho=rho,
            is_reset=rst_seq[:, t],
            explore_mask=exp_mask,
            generator=gen,
            u_clip=6.0,
        )
        e_st = s.e_next
        u_l.append(s.u_raw)
        lp_l.append(s.log_prob)
    u_raw = torch.stack(u_l, dim=1)
    lp_roll = torch.stack(lp_l, dim=1)

    lp_from_bm = ar1_sequence_gaussian_log_prob(u_raw, mu_seq, sig_bm, rho=rho, is_reset=rst_seq, mask=exp_mask)
    lp_from_b1m = ar1_sequence_gaussian_log_prob(
        u_raw, mu_seq, sig_bm.unsqueeze(1), rho=rho, is_reset=rst_seq, mask=exp_mask
    )
    lp_from_btm = ar1_sequence_gaussian_log_prob(u_raw, mu_seq, sig_btm, rho=rho, is_reset=rst_seq, mask=exp_mask)
    assert float((lp_from_bm - lp_roll).abs().max().item()) < 1e-6
    assert float((lp_from_b1m - lp_roll).abs().max().item()) < 1e-6
    assert float((lp_from_btm - lp_roll).abs().max().item()) < 1e-6

    # Scalar sigma still works identically
    lp_scalar = ar1_sequence_gaussian_log_prob(u_raw, mu_seq, 0.048, rho=rho, is_reset=rst_seq, mask=exp_mask)
    lp_const_t = ar1_sequence_gaussian_log_prob(
        u_raw, mu_seq, torch.full_like(mu_seq, 0.048), rho=rho, is_reset=rst_seq, mask=exp_mask
    )
    assert float((lp_scalar - lp_const_t).abs().max().item()) == 0.0


def test_bit_exact_legacy_parity_when_floor_zero(tmp_path: Path) -> None:
    """`dual_mv_sigma_floor=0.0` is bit-for-bit identical to default legacy rollout and PPO updates."""
    pol_a = _tiny_policy(seed=1603)
    pol_b = copy.deepcopy(pol_a)
    batch, state = _make_mixed_roles_wired_batch(n_units=2, seed=10_160_003)

    cfg_a = RLOOV2TrainConfig(
        out_dir=str(tmp_path / "leg_default"),
        seed=6260,
        device="cpu",
        bf16=False,
        group_size=2,
        t_bptt=12,
        t_tail=6,
        ar1_rho=0.80,
        sigma_min=0.04,
        sigma_init=0.048,
        sigma_max=0.06,
        ppo_epochs=2,
        microbatch_units=2,
        use_handover_curriculum=False,
        eval_mode="none",
        resume=None,
    )
    cfg_b = RLOOV2TrainConfig(
        out_dir=str(tmp_path / "leg_zero"),
        seed=6260,
        device="cpu",
        bf16=False,
        group_size=2,
        t_bptt=12,
        t_tail=6,
        ar1_rho=0.80,
        sigma_min=0.04,
        sigma_init=0.048,
        sigma_max=0.06,
        dual_mv_sigma_floor=0.0,
        ppo_epochs=2,
        microbatch_units=2,
        use_handover_curriculum=False,
        eval_mode="none",
        resume=None,
    )
    tr_a = RLOOV2Trainer(cfg_a, model=pol_a)
    tr_b = RLOOV2Trainer(cfg_b, model=pol_b)

    ro_a, st_a = tr_a._rollout_crn_group(
        batch, state.clone(), step_idx=0, prehistory_steps=0, prior_mode="full", wired=True
    )
    ro_b, st_b = tr_b._rollout_crn_group(
        batch, state.clone(), step_idx=0, prehistory_steps=0, prior_mode="full", wired=True
    )

    assert st_a["dual_mv_sigma_floor"] == 0.0
    assert st_b["dual_mv_sigma_floor"] == 0.0
    assert st_a["dual_mv_boost_frac"] == 0.0
    assert st_b["dual_mv_boost_frac"] == 0.0
    assert st_a["dual_mv_frac"] > 0.0  # outer_pi_sp ports are present, yet 0% boosted when floor=0.0

    for k in ("u_raw", "y_taken", "mu_old", "logp_old", "adv", "explore_mask", "act_mask"):
        assert torch.equal(ro_a[k], ro_b[k]), f"Legacy parity broke on rollout tensor {k!r}"

    # Verify logp_old matches pure unfloored _resolve_std(log_std_phys) at epoch 0
    with torch.no_grad():
        hin = tuple(ro_b["obs_features"][k] for k in _SEQ_KEYS)
        out_seq = tr_b.model.forward_seq(*hin, state=None, grad_ckpt=False, compact_ms=bool(ro_b["compact_ms"]))
        sig_unfloored = tr_b._resolve_std(out_seq["log_std_phys"])
        lp_mv = ar1_sequence_gaussian_log_prob(
            ro_b["u_raw"],
            out_seq["mu_phys"].float(),
            sig_unfloored,
            rho=float(cfg_b.ar1_rho),
            is_reset=ro_b["ar1_is_reset"],
            mask=ro_b["mv_explore_mask"],
            reduce_mv=False,
        )
        exp_f = ro_b["explore_mask"].float()
        lp_chk = (lp_mv * exp_f).sum(dim=-1) / exp_f.sum(dim=-1).clamp_min(1.0)
        valid_vs = ro_b["alive_pre"] & ro_b["explore_mask"].any(dim=-1)
        assert float((lp_chk[valid_vs] - ro_b["logp_old"][valid_vs]).abs().max().item()) < 1e-6

    up_a = tr_a.step_update(ro_a)
    up_b = tr_b.step_update(ro_b)
    assert up_a["loss_total"] == pytest.approx(up_b["loss_total"], abs=0.0, rel=0.0)
    for (na, pa), (_, pb) in zip(tr_a.model.named_parameters(), tr_b.model.named_parameters()):
        assert torch.equal(pa, pb), f"Post-update weight mismatch on {na!r}"


@pytest.mark.parametrize("fast_rollout", [False, True])
def test_exact_ppo_ratio_one_at_epoch0_on_mixed_known_sign_and_dual_mv_batches(
    tmp_path: Path, fast_rollout: bool
) -> None:
    """Prove exact PPO `ratio == 1.0` at epoch 0 (before first optimizer step) with `dual_mv_sigma_floor=0.12`
    on BOTH mixed known-sign + `outer_pi_sp` wired batches AND `prior=none` blind batches (with mixed quiet units).
    """
    # Scenario A: wired batch with outer_pi_sp (dual_mv) + direct_actuator + built_in_sp (known-sign)
    #             AND mixed non-quiet (u=0,1) + quiet (u=2,3) units!
    wb, wst = _make_mixed_roles_wired_batch(n_units=4, seed=10_160_010)
    uqm_wired = torch.tensor([False, False, True, True], dtype=torch.bool)

    # Scenario B: unwired blind prior=none batch (100% dual_mv) with mixed active + quiet units!
    bb = PR.build(4, seed=10_160_011, dims=(4, 3, 0, 0), family="standard_v2", faults=0.0, permute_slots=False)
    bb.c["mvm"][:] = 1.0
    bst = hflash_reset(bb, calm=False)
    uqm_blind = torch.tensor([False, True, False, True], dtype=torch.bool)

    for tag, batch, state, prior_mode, wired, uqm in (
        ("wired_mixed", wb, wst, "full", True, uqm_wired),
        ("blind_prior_none", bb, bst, "none", False, uqm_blind),
    ):
        pol = _tiny_policy(seed=1610)
        cfg = RLOOV2TrainConfig(
            out_dir=str(tmp_path / f"ratio_{tag}_{int(fast_rollout)}"),
            seed=6261,
            device="cpu",
            bf16=False,
            group_size=2,
            t_bptt=16,
            t_tail=8,
            ar1_rho=0.80,
            sigma_min=0.04,
            sigma_init=0.048,
            sigma_max=0.06,
            dual_mv_sigma_floor=0.12,
            max_explore_mvs=3,
            ppo_epochs=1,
            microbatch_units=2,
            target_kl=0.0,
            use_handover_curriculum=False,
            shape_bucketing=fast_rollout,
            cuda_graph_rollout=fast_rollout,
            eval_mode="none",
            resume=None,
        )
        tr = RLOOV2Trainer(cfg, model=pol)
        rollout, rstats = tr._rollout_crn_group(
            batch,
            state.clone(),
            step_idx=0,
            prehistory_steps=4,
            prior_mode=prior_mode,
            quiet=False,
            unit_quiet_mask=uqm,
            wired=wired,
        )
        assert rstats["dual_mv_sigma_floor"] == pytest.approx(0.12)
        assert rstats["dual_mv_boost_frac"] > 0.0

        # 1. Exact epoch-0 ratio == 1.0 check BEFORE first optimizer step!
        with torch.no_grad():
            prefix = rollout["prefix"]
            u_base, G, k0 = int(rollout["B_u"]), int(rollout["G"]), int(rollout["k0"])
            obs_feats = rollout["obs_features"]
            T = int(obs_feats["cv_feat"].shape[1])
            st_u = tr._build_prefix_state(
                tr.model, prefix, u_base, k0, T, u_base * G, compact_ms=bool(rollout["compact_ms"]), use_batch_buckets=False
            )
            st_k0 = (
                M6Policy.select_state(st_u, torch.arange(u_base * G, dtype=torch.long) // G)
                if st_u is not None
                else None
            )
            hin = tuple(obs_feats[k] for k in _SEQ_KEYS)
            out_seq = tr._forward_seq_bucketed(
                tr.model,
                *hin,
                state=st_k0,
                grad_ckpt=False,
                compact_ms=bool(rollout["compact_ms"]),
                use_batch_buckets=False,
            )
            mu_seq = out_seq["mu_phys"].float()
            sig_eff, sig_base, boost_m = tr._resolve_effective_std(
                out_seq["log_std_phys"],
                dual_mv=hin[6],
                mv_mask=hin[4],
                quiet_mask=rollout["quiet_mask"],
            )
            assert bool(boost_m.any().item())
            lp_mv = ar1_sequence_gaussian_log_prob(
                rollout["u_raw"],
                mu_seq,
                sig_eff,
                rho=float(cfg.ar1_rho),
                is_reset=rollout["ar1_is_reset"],
                mask=rollout["mv_explore_mask"],
                reduce_mv=False,
            )
            exp_f = rollout["explore_mask"].float()
            lp_new = (lp_mv * exp_f).sum(dim=-1) / exp_f.sum(dim=-1).clamp_min(1.0)
            valid_vs = rollout["alive_pre"] & rollout["explore_mask"].any(dim=-1)
            assert bool(valid_vs.any().item())
            log_ratio = lp_new[valid_vs] - rollout["logp_old"][valid_vs]
            ratio = torch.exp(log_ratio)
            max_lp_diff = float(log_ratio.abs().max().item())
            max_ratio_err = float((ratio - 1.0).abs().max().item())
            assert max_lp_diff < 1e-5, f"{tag} (fast={fast_rollout}): max |lp_new - lp_old| = {max_lp_diff:.3e}"
            assert max_ratio_err < 1e-5, f"{tag} (fast={fast_rollout}): max |ratio - 1.0| = {max_ratio_err:.3e}"

            # Negative control: erroneously using unfloored sig_base in PPO breaks ratio == 1.0!
            lp_mv_bad = ar1_sequence_gaussian_log_prob(
                rollout["u_raw"],
                mu_seq,
                sig_base,
                rho=float(cfg.ar1_rho),
                is_reset=rollout["ar1_is_reset"],
                mask=rollout["mv_explore_mask"],
                reduce_mv=False,
            )
            lp_bad = (lp_mv_bad * exp_f).sum(dim=-1) / exp_f.sum(dim=-1).clamp_min(1.0)
            bad_ratio_err = float((torch.exp((lp_bad[valid_vs] - rollout["logp_old"][valid_vs]).clamp(-10, 10)) - 1.0).abs().max().item())
            assert bad_ratio_err > 0.25, f"Negative control expected huge mismatch, got {bad_ratio_err:.3e}"

        # 2. Trainer's own step_update at ppo_epochs=1 (epoch 0 only!) must report approx_kl ~ 0 and clip_frac == 0!
        ustats = tr.step_update(rollout)
        assert ustats["approx_kl"] < 1e-7, f"{tag} (fast={fast_rollout}): epoch-0 approx_kl={ustats['approx_kl']:.3e}"
        assert ustats["clip_frac"] == 0.0, f"{tag} (fast={fast_rollout}): epoch-0 clip_frac={ustats['clip_frac']:.3e}"
        assert math.isfinite(ustats["grad_norm"])


def test_selective_sigma_eff_boosting_across_port_roles_and_quiet_units(tmp_path: Path) -> None:
    """Verify `sigma_eff == 0.12` ONLY on non-quiet active `dual_mv` (`outer_pi_sp` or `prior=none`),
    while known-sign (`direct_actuator`, `built_in_sp`, `long_delay_rhp` with `prior=full`) AND
    quiet `dual_mv` units remain strictly at `sigma_base == 0.048`.
    """
    pol = _tiny_policy(seed=1620)
    cfg = RLOOV2TrainConfig(
        out_dir=str(tmp_path / "selective"),
        seed=6262,
        device="cpu",
        bf16=False,
        group_size=4,
        t_bptt=32,
        t_tail=0,
        ar1_rho=0.80,
        sigma_min=0.048,
        sigma_init=0.048,
        sigma_max=0.048,
        dual_mv_sigma_floor=0.12,
        max_explore_mvs=3,
        use_handover_curriculum=False,
        eval_mode="none",
        resume=None,
    )
    tr = RLOOV2Trainer(cfg, model=pol)

    # 1. Mixed-role wired batch: MV0=outer_pi_sp (dual_mv), MV1=direct_actuator (known), MV2=built_in_sp (known)
    #    Units 0, 1 non-quiet; Units 2, 3 quiet.
    wb, wst = _make_mixed_roles_wired_batch(n_units=4, seed=10_160_020)
    uqm_wired = torch.tensor([False, False, True, True], dtype=torch.bool)
    obs0_w = hflash_observe(wb, wst, 0, units="normalized", unpaired=False)
    assert torch.all(obs0_w["gain_sign"][:, 0].abs() <= 0.5), "outer_pi_sp must have gain_sign == 0"
    assert torch.all(obs0_w["gain_sign"][:, 1].abs() > 0.5), "direct_actuator must have |gain_sign| == 1"
    assert torch.all(obs0_w["gain_sign"][:, 2].abs() > 0.5), "built_in_sp must have |gain_sign| == 1"

    ro_w, st_w = tr._rollout_crn_group(
        wb, wst.clone(), step_idx=0, prehistory_steps=0, prior_mode="full", quiet=False, unit_quiet_mask=uqm_wired, wired=True
    )
    # Exact 1/3 MVs are dual_mv (outer_pi_sp) and 1/2 units are non-quiet => boost frac = 1/6!
    assert st_w["dual_mv_frac"] == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert st_w["dual_mv_boost_frac"] == pytest.approx(1.0 / 6.0, abs=1e-6)

    with torch.no_grad():
        hin_w = tuple(ro_w["obs_features"][k] for k in _SEQ_KEYS)
        out_w = tr.model.forward_seq(*hin_w, state=None, grad_ckpt=False, compact_ms=bool(ro_w["compact_ms"]))
        sig_eff_w, sig_base_w, boost_w = tr._resolve_effective_std(
            out_w["log_std_phys"], dual_mv=hin_w[6], mv_mask=hin_w[4], quiet_mask=ro_w["quiet_mask"]
        )
    # Reshape to (U=4, G=4, T=32, M=3)
    se_w = sig_eff_w.reshape(4, 4, 32, 3)
    sb_w = sig_base_w.reshape(4, 4, 32, 3)
    bm_w = boost_w.reshape(4, 4, 32, 3)
    assert torch.allclose(sb_w, torch.full_like(sb_w, 0.048), atol=1e-7)
    # Non-quiet outer_pi_sp (u in {0, 1}, mv=0) -> strictly 0.12
    assert torch.allclose(se_w[:2, :, :, 0], torch.full_like(se_w[:2, :, :, 0], 0.12), atol=1e-7)
    assert bool(bm_w[:2, :, :, 0].all().item())
    # Non-quiet direct_actuator (mv=1) & built_in_sp (mv=2) -> strictly 0.048
    assert torch.allclose(se_w[:2, :, :, 1:], torch.full_like(se_w[:2, :, :, 1:], 0.048), atol=1e-7)
    assert not bool(bm_w[:2, :, :, 1:].any().item())
    # Quiet units (u in {2, 3}) across ALL MVs (including outer_pi_sp mv=0!) -> strictly 0.048
    assert torch.allclose(se_w[2:, :, :, :], torch.full_like(se_w[2:, :, :, :], 0.048), atol=1e-7)
    assert not bool(bm_w[2:, :, :, :].any().item())

    # Empirically confirm rollout innovation amplitude on non-quiet outer_pi_sp is clearly boosted vs direct/quiet
    innov_w = (ro_w["u_raw"] - ro_w["mu_old"]).reshape(4, 4, 32, 3)
    std_active_opi = float(innov_w[:2, :, :, 0].std().item())
    std_active_direct = float(innov_w[:2, :, :, 1].std().item())
    std_quiet_opi = float(innov_w[2:, :, :, 0].std().item())
    assert std_active_opi > 1.7 * std_active_direct, (
        f"Expected boosted outer_pi_sp std ({std_active_opi:.4f}) >> direct_actuator std ({std_active_direct:.4f})"
    )
    assert std_active_opi > 1.7 * std_quiet_opi, (
        f"Expected boosted non-quiet outer_pi_sp std ({std_active_opi:.4f}) >> quiet outer_pi_sp std ({std_quiet_opi:.4f})"
    )

    # 2. Unwired long_delay_rhp with prior=full -> ZERO dual_mv, strictly sigma_base == 0.048
    b_rhp = PR.build(2, seed=10_160_021, dims=(4, 3, 0, 0), family="long_delay_rhp", faults=0.0, permute_slots=False)
    b_rhp.c["mvm"][:] = 1.0
    b_rhp.c["psign"] = torch.where(
        b_rhp.c["psign"].abs() > 0.5, b_rhp.c["psign"], torch.ones_like(b_rhp.c["psign"])
    )
    st_rhp = hflash_reset(b_rhp, calm=False)
    ro_rhp, stats_rhp = tr._rollout_crn_group(
        b_rhp, st_rhp.clone(), step_idx=1, prehistory_steps=0, prior_mode="full", quiet=False, wired=False
    )
    assert stats_rhp["dual_mv_frac"] == 0.0
    assert stats_rhp["dual_mv_boost_frac"] == 0.0
    assert stats_rhp["mean_std"] == pytest.approx(0.048, abs=1e-6)
    with torch.no_grad():
        hin_r = tuple(ro_rhp["obs_features"][k] for k in _SEQ_KEYS)
        out_r = tr.model.forward_seq(*hin_r, state=None, grad_ckpt=False, compact_ms=bool(ro_rhp["compact_ms"]))
        sig_eff_r, _, boost_r = tr._resolve_effective_std(
            out_r["log_std_phys"], dual_mv=hin_r[6], mv_mask=hin_r[4], quiet_mask=ro_rhp["quiet_mask"]
        )
    assert not bool(boost_r.any().item())
    assert torch.allclose(sig_eff_r, torch.full_like(sig_eff_r, 0.048), atol=1e-7)

    # 3. Unwired prior=none blind batch: active unit boosted to 0.12, quiet unit stays strictly at 0.048!
    ro_bn, stats_bn = tr._rollout_crn_group(
        b_rhp,
        st_rhp.clone(),
        step_idx=2,
        prehistory_steps=0,
        prior_mode="none",
        quiet=False,
        unit_quiet_mask=torch.tensor([False, True], dtype=torch.bool),
        wired=False,
    )
    assert stats_bn["dual_mv_frac"] == pytest.approx(1.0, abs=1e-6)
    assert stats_bn["dual_mv_boost_frac"] == pytest.approx(0.5, abs=1e-6)
    with torch.no_grad():
        hin_b = tuple(ro_bn["obs_features"][k] for k in _SEQ_KEYS)
        out_b = tr.model.forward_seq(*hin_b, state=None, grad_ckpt=False, compact_ms=bool(ro_bn["compact_ms"]))
        sig_eff_b, _, boost_b = tr._resolve_effective_std(
            out_b["log_std_phys"], dual_mv=hin_b[6], mv_mask=hin_b[4], quiet_mask=ro_bn["quiet_mask"]
        )
    se_b = sig_eff_b.reshape(2, 4, 32, 3)
    bm_b = boost_b.reshape(2, 4, 32, 3)
    assert torch.allclose(se_b[0], torch.full_like(se_b[0], 0.12), atol=1e-7)
    assert bool(bm_b[0].all().item())
    assert torch.allclose(se_b[1], torch.full_like(se_b[1], 0.048), atol=1e-7)
    assert not bool(bm_b[1].any().item())

    # 4. Fully quiet blind batch (`quiet=True`, `unit_quiet_mask=None`) -> ZERO boost everywhere!
    _, stats_bq = tr._rollout_crn_group(
        b_rhp, st_rhp.clone(), step_idx=3, prehistory_steps=0, prior_mode="none", quiet=True, wired=False
    )
    assert stats_bq["dual_mv_frac"] == pytest.approx(1.0, abs=1e-6)
    assert stats_bq["dual_mv_boost_frac"] == 0.0
    assert stats_bq["mean_std"] == pytest.approx(0.048, abs=1e-6)


def test_e2e_cpu_trainer_smoke_mainline_v2_dual_mv_sigma_floor_and_deploy_reload(tmp_path: Path) -> None:
    """End-to-end CPU smoke test with `sampling_profile='mainline_v2'`, `dual_mv_sigma_floor=0.12`,
    `event_centered_window_prob=0.5`, verifying finite grads, non-zero `dual_mv_boost_frac`,
    and clean `actor.pt` deploy reload.
    """
    out_dir = tmp_path / "e2e_s16_mainline_v2"
    cfg = RLOOV2TrainConfig(
        out_dir=str(out_dir),
        seed=6265,
        device="cpu",
        bf16=False,
        steps=2,
        batch_units=2,
        max_units_24=1,
        max_units_48=1,
        max_units_mech=1,
        group_size=2,
        grad_accum_batches=4,  # covers all 4 mainline_v2 slots (unwired, wired outer_pi_sp, broad MIMO, mech/blind)
        t_bptt=16,
        t_tail=8,
        prefix_choices=(0, 8),
        ar1_rho=0.80,
        sigma_min=0.04,
        sigma_init=0.048,
        sigma_max=0.06,
        dual_mv_sigma_floor=0.12,
        event_centered_window_prob=0.5,
        sampling_profile="mainline_v2",
        use_handover_curriculum=True,
        handover_continuous_prob=0.0,
        dual_control_blind_prob=0.0,
        use_mother_graph=False,
        ppo_epochs=1,
        microbatch_units=2,
        eval_mode="none",
        save_every=1,
        resume=None,
    )
    trainer = RLOOV2Trainer(cfg, model=_tiny_policy(seed=1630))
    summary = trainer.train()
    assert summary["completed_step"] == 2

    # Config JSON records dual_mv_sigma_floor
    cfg_doc = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_doc["train_cfg"]["dual_mv_sigma_floor"] == pytest.approx(0.12)

    # metrics.jsonl records finite losses/grads, dual_mv_sigma_floor=0.12, and non-zero dual_mv_boost_frac
    rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    max_boost_frac = 0.0
    for row in rows:
        assert math.isfinite(row["loss_total"])
        assert math.isfinite(row["ppo_loss"])
        assert math.isfinite(row["anchor_loss"])
        assert math.isfinite(row["grad_norm"]) and row["grad_norm"] > 0.0
        assert row["dual_mv_sigma_floor"] == pytest.approx(0.12)
        assert 0.0 <= row["dual_mv_boost_frac"] <= 1.0
        max_boost_frac = max(max_boost_frac, float(row["dual_mv_boost_frac"]))
    assert max_boost_frac > 0.0, f"Expected non-zero dual_mv_boost_frac across mainline_v2 steps, got rows={rows}"

    # Clean pure-neural deploy reload (`actor.pt`, weights_only=True, zero training/sigma artifacts)
    actor_path = out_dir / "actor.pt"
    assert actor_path.is_file()
    reloaded, meta = load_deploy_checkpoint(actor_path, device="cpu")
    assert isinstance(reloaded, M6Policy)
    assert int(meta["checkpoint_step"]) == 2
    raw_ckpt = torch.load(actor_path, map_location="cpu", weights_only=True)
    assert "state_dict" in raw_ckpt and "optimizer" not in raw_ckpt and "dual_mv_sigma_floor" not in raw_ckpt

    # Verify deterministic deploy forward works cleanly on reloaded actor
    with torch.no_grad():
        b_chk = PR.build(1, seed=10_160_099, dims=(4, 2, 0, 0), family="standard_v2", permute_slots=False)
        st_chk = hflash_reset(b_chk, calm=True)
        obs_chk = hflash_observe(b_chk, st_chk, 0, units="normalized", unpaired=False)
        from aio.m6.model import extract_m6_step_features

        f7 = extract_m6_step_features(
            obs_chk, None, units="normalized", use_nominal_slew=reloaded.cfg.use_nominal_slew,
            obs_version=reloaded.cfg.obs_version, action_space=reloaded.cfg.action_space, device=torch.device("cpu"),
        )[:7]
        out_dep = reloaded.step(*f7, None)
        assert torch.isfinite(out_dep["a_can"]).all()
