"""Verification suite for M.5 V5 PR-3a:
  - `M5TrainConfig(use_intent_memory=True)` wiring + chunked BPTT gradient flow through `intent_mem`
  - Strict on-policy PPO isolation (`rollout_source` guard + additive kickstart/DAgger hook)
  - Per-regime performance-gated teacher withdrawal tracker (`RegimeWithdrawalTracker`,
    hierarchical parent backoff, hard safety veto, hysteresis latch, Stage 3b hard lock,
    bit-exact checkpoint resume, and paired CRN fresh-train probe helper)
  - CPU `tiny` `12x5` synthetic closed-loop surpass-teacher learning proof (Stage 3a -> automatic
    withdrawal -> Stage 3b pure teacher-free PPO beating both frozen teacher and Stage 3b entry).
"""
from __future__ import annotations

import copy
from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m4.core_v5 import (
    M5Policy,
    M5TrainWrapper,
    apply_small_gain_action_head_init,
)
from aio.m4.m5_trainer import (
    PRIV_DIM_V5,
    M5Ticket,
    M5TrainConfig,
    build_hflash_batch_for_ticket,
    ppo_update_m5,
    rollout_m5_batch,
    sample_v50_ticket,
)
import aio.m4.m5_trainer as m5_trainer_mod
from aio.m5_search.regime_withdrawal import (
    RegimeWithdrawalConfig,
    RegimeWithdrawalTracker,
    compute_paired_win_margin,
    make_regime_key,
    normalize_shape_bucket,
    parent_regime_key,
    regime_key_from_ticket,
    run_paired_fresh_train_probe,
)
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.plants import prior as PR

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_12x5_ticket(
    step_idx: int,
    *,
    batch_size: int = 2,
    prior_mode: str = "full",
    prehistory_steps: int = 0,
    use_work_order: bool = False,
    seed: int = 5301,
) -> M5Ticket:
    return M5Ticket(
        step_idx=int(step_idx),
        domain="hflash_linear",
        domain_draw_idx=int(step_idx),
        family="standard_v2",
        shape="12x5",
        dims=(12, 5, 2, 2),
        comp_z=None,
        comp_topology=None,
        prior_mode=prior_mode,  # type: ignore[arg-type]
        prehistory_steps=int(prehistory_steps),
        prehistory_mode="cold_start" if prehistory_steps == 0 else "pi",
        quiet=False,
        use_work_order=bool(use_work_order),
        batch_size=int(batch_size),
        env_seed=10_000_000 + seed * 97 + step_idx * 13,
        wo_seed=20_000_000 + seed * 97 + step_idx * 17,
        action_seed=30_000_000 + seed * 97 + step_idx * 19,
    )


# ==============================================================================
# 1. `use_intent_memory` Wiring & Chunked BPTT Gradient Flow in `m5_trainer.py`
# ==============================================================================
def test_use_intent_memory_m5_trainer_bptt_grad() -> None:
    """Verify `M5TrainConfig(use_intent_memory=True)` flows finite non-zero grads through `intent_mem`
    and preserves exact chunked (`time_chunk < steps`) vs full-horizon BPTT parity via `make_carry_grad_state()`."""
    # A. Config default is False (100% backward compatible), True forwards cleanly into M5Config
    cfg_def = M5TrainConfig()
    assert cfg_def.use_intent_memory is False
    assert cfg_def.to_m5_config().use_intent_memory is False

    cfg_on = M5TrainConfig(
        size="tiny",
        device="cpu",
        batch=2,
        steps=32,
        groups=2,
        time_chunk=16,
        window=16,
        patch=4,
        refresh=4,
        use_intent_memory=True,
        use_work_order=True,
        ppo_epochs=1,
    )
    m5_cfg = cfg_on.to_m5_config()
    assert m5_cfg.use_intent_memory is True

    # B. CLI flag `--use-intent-memory` / `--no-use-intent-memory` in scripts/train_m5.py
    script_path = REPO_ROOT / "scripts" / "train_m5.py"
    spec = importlib.util.spec_from_file_location("train_m5_cli_pr3a", script_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)
    ap = cli_mod.build_arg_parser()
    assert cli_mod.args_to_train_config(ap.parse_args([])).use_intent_memory is False
    assert cli_mod.args_to_train_config(ap.parse_args(["--use-intent-memory"])).use_intent_memory is True
    assert cli_mod.args_to_train_config(ap.parse_args(["--no-use-intent-memory"])).use_intent_memory is False

    # C. Real Hflash rollout + chunked BPTT (time_chunk=16 < steps=32) vs single-chunk (time_chunk=32)
    torch.manual_seed(53001)
    ticket = _make_12x5_ticket(0, batch_size=2, use_work_order=True, prehistory_steps=8)
    batch, sim_state, _wo = build_hflash_batch_for_ticket(ticket, steps=32, device="cpu")

    w_chunk = M5TrainWrapper(m5_cfg, priv_dim=PRIV_DIM_V5, use_critic=True)
    assert w_chunk.policy.intent_mem is not None
    ema_chunk = M5Policy(m5_cfg)
    ema_chunk.load_state_dict(w_chunk.policy.state_dict(), strict=True)

    w_chunk.eval()
    ema_chunk.eval()
    buf = rollout_m5_batch(
        w_chunk, batch, sim_state, ticket, cfg_on, device=torch.device("cpu"), use_bf16=False
    )
    assert buf.init_m5_state.intent_h is not None
    assert buf.rollout_source == "autonomous_student"

    # Verify M5State.make_carry_grad_state() explicitly carries `intent_h` with requires_grad=True
    carry_st, carry_dict = buf.init_m5_state.make_carry_grad_state()
    assert "intent_h" in carry_dict
    assert carry_dict["intent_h"].requires_grad is True
    assert carry_st.intent_h is carry_dict["intent_h"]

    # Clone for single-chunk exact BPTT reference
    w_full = copy.deepcopy(w_chunk)
    ema_full = copy.deepcopy(ema_chunk)
    opt_chunk = torch.optim.AdamW(w_chunk.parameters(), lr=1e-4)
    opt_full = torch.optim.AdamW(w_full.parameters(), lr=1e-4)
    cfg_full = replace(cfg_on, time_chunk=32)

    w_chunk.train()
    w_full.train()
    m_chunk = ppo_update_m5(
        w_chunk, ema_chunk, opt_chunk, buf, cfg_on, device=torch.device("cpu"), use_bf16=False, step_optimizer=False
    )
    m_full = ppo_update_m5(
        w_full, ema_full, opt_full, buf, cfg_full, device=torch.device("cpu"), use_bf16=False, step_optimizer=False
    )

    assert m_chunk["replay_error"] < 1e-5
    assert m_full["replay_error"] < 1e-5
    assert math.isfinite(m_chunk["grad_norm"]) and m_chunk["grad_norm"] > 0.0
    assert abs(m_chunk["loss_total"] - m_full["loss_total"]) < 1e-5

    # Every `intent_mem` parameter must receive finite grads, strictly non-zero overall, and match unchunked BPTT!
    intent_grads_checked = 0
    intent_nonzero_count = 0
    max_intent_chunk_diff = 0.0
    for (n_c, p_c), (n_f, p_f) in zip(
        w_chunk.policy.intent_mem.named_parameters(),
        w_full.policy.intent_mem.named_parameters(),
    ):
        assert n_c == n_f
        assert p_c.grad is not None, f"Missing gradient on intent_mem.{n_c}"
        assert p_f.grad is not None, f"Missing full-BPTT gradient on intent_mem.{n_f}"
        assert torch.isfinite(p_c.grad).all(), f"Non-finite gradient on intent_mem.{n_c}"
        gnorm = float(p_c.grad.float().norm().item())
        if gnorm > 0.0:
            intent_nonzero_count += 1
        diff = float((p_c.grad.float() - p_f.grad.float()).abs().max().item())
        max_intent_chunk_diff = max(max_intent_chunk_diff, diff)
        intent_grads_checked += 1

    assert intent_grads_checked > 0
    assert intent_nonzero_count == intent_grads_checked, (
        f"Expected all {intent_grads_checked} intent_mem params to have non-zero grads, got {intent_nonzero_count}"
    )
    assert max_intent_chunk_diff < 1e-5, (
        f"Chunked vs unchunked intent_mem BPTT grad mismatch: {max_intent_chunk_diff:.3e}"
    )

    # Also verify a real optimizer step keeps every parameter finite
    m_step = ppo_update_m5(
        w_chunk, ema_chunk, opt_chunk, buf, cfg_on, device=torch.device("cpu"), use_bf16=False, step_optimizer=True
    )
    assert math.isfinite(m_step["loss_total"])
    for n, p in w_chunk.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite weight after step on {n}"


# ==============================================================================
# 2. Strict On-Policy PPO Isolation & Additive Kickstart Hook
# ==============================================================================
def test_strict_on_policy_ppo_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify:
      (1) Non-autonomous `rollout_source` (e.g. `'teacher_demo'`) raises `ValueError`.
      (2) Passing extreme `+-1e3` `kickstart_act` with `kickstart_alpha=0.25` at `ep=0` keeps
          `logp_old`, `ratio == 1.0` (`max |ratio - 1| < 1e-5`), `adv`, and PPO `policy_loss`
          BIT-IDENTICAL to `kickstart_alpha=0.0`, while `kickstart_loss > 0` cleanly updates policy params.
      (3) `kickstart_alpha=0.0` with extreme/NaN `kickstart_act` stays bit-exact with legacy default.
      (4) Multi-chunk (`time_chunk < steps`) gradient invariance holds with `kickstart_alpha > 0`.
    """
    torch.manual_seed(53002)
    cfg = M5TrainConfig(
        size="tiny",
        device="cpu",
        batch=2,
        steps=32,
        groups=2,
        time_chunk=16,
        window=16,
        patch=4,
        refresh=4,
        ppo_epochs=1,
        use_work_order=True,
    )
    m5_cfg = cfg.to_m5_config()
    ticket = _make_12x5_ticket(1, batch_size=2, use_work_order=True)
    batch, sim_state, _wo = build_hflash_batch_for_ticket(ticket, steps=32, device="cpu")

    w0 = M5TrainWrapper(m5_cfg, priv_dim=PRIV_DIM_V5, use_critic=True).eval()
    apply_small_gain_action_head_init(w0.policy, gain=cfg.small_gain_init_scale)
    ema0 = M5Policy(m5_cfg).eval()
    ema0.load_state_dict(w0.policy.state_dict(), strict=True)

    buf = rollout_m5_batch(w0, batch, sim_state, ticket, cfg, device=torch.device("cpu"), use_bf16=False)
    assert buf.rollout_source == "autonomous_student"

    # A. Strict on-policy guard rejects non-autonomous rollout sources
    for bad_src in ("teacher_demo", "offline_replay", "mixed_behavior"):
        buf_bad = replace(buf, rollout_source=bad_src)
        opt_bad = torch.optim.AdamW(w0.parameters(), lr=1e-4)
        with pytest.raises(ValueError, match="autonomous_student"):
            ppo_update_m5(
                w0, ema0, opt_bad, buf_bad, cfg, device=torch.device("cpu"), use_bf16=False, step_optimizer=False
            )

    # B. Extreme +-1e3 kickstart_act isolation at ep=0 (step_optimizer=False)
    ng, t_len, nmv = buf.raw_act.shape
    g = torch.Generator().manual_seed(777)
    signs = torch.where(torch.rand((ng, t_len, nmv), generator=g) > 0.5, 1.0, -1.0)
    extreme_ks_act = signs * 1e3
    ks_mask = (buf.act_mask > 0.5).float()

    orig_ppo_loss_fn = m5_trainer_mod.ppo_dual_clip_ema_kl_loss
    captured_runs: dict[str, list[dict[str, torch.Tensor]]] = {"base": [], "ks": []}
    active_tag = ["base"]

    def _spy_ppo_loss(logp, old_logp, adv, mu, std, ema_mu, ema_std, **kwargs):
        with torch.no_grad():
            m = kwargs["mask"]
            ratio = torch.exp((logp.float() - old_logp.float()).clamp(-20.0, 20.0))
            captured_runs[active_tag[0]].append(
                {
                    "logp": logp.detach().clone(),
                    "old_logp": old_logp.detach().clone(),
                    "adv": adv.detach().clone(),
                    "mask": m.detach().clone(),
                    "ratio": ratio.detach().clone(),
                }
            )
        return orig_ppo_loss_fn(logp, old_logp, adv, mu, std, ema_mu, ema_std, **kwargs)

    monkeypatch.setattr(m5_trainer_mod, "ppo_dual_clip_ema_kl_loss", _spy_ppo_loss)

    w_base = copy.deepcopy(w0).train()
    ema_base = copy.deepcopy(ema0).eval()
    opt_base = torch.optim.AdamW(w_base.parameters(), lr=1e-3)

    w_ks = copy.deepcopy(w0).train()
    ema_ks = copy.deepcopy(ema0).eval()
    opt_ks = torch.optim.AdamW(w_ks.parameters(), lr=1e-3)

    logp_old_before = buf.logp_old.clone()
    raw_act_before = buf.raw_act.clone()

    active_tag[0] = "base"
    upd_base = ppo_update_m5(
        w_base,
        ema_base,
        opt_base,
        buf,
        cfg,
        device=torch.device("cpu"),
        use_bf16=False,
        step_optimizer=False,
        kickstart_act=None,
        kickstart_mask=None,
        kickstart_alpha=0.0,
    )

    active_tag[0] = "ks"
    upd_ks = ppo_update_m5(
        w_ks,
        ema_ks,
        opt_ks,
        buf,
        cfg,
        device=torch.device("cpu"),
        use_bf16=False,
        step_optimizer=False,
        kickstart_act=extreme_ks_act,
        kickstart_mask=ks_mask,
        kickstart_alpha=0.25,
        kickstart_huber_beta=0.08,
    )

    monkeypatch.setattr(m5_trainer_mod, "ppo_dual_clip_ema_kl_loss", orig_ppo_loss_fn)

    # Buffer untouched
    assert torch.equal(buf.logp_old, logp_old_before)
    assert torch.equal(buf.raw_act, raw_act_before)

    # Every chunk's logp_old, logp_new, ratio, adv, and ppo_mask are BIT-IDENTICAL, and ratio == 1.0!
    assert len(captured_runs["base"]) == len(captured_runs["ks"]) > 0
    max_ratio_dev = 0.0
    for c_b, c_k in zip(captured_runs["base"], captured_runs["ks"]):
        assert torch.equal(c_b["old_logp"], c_k["old_logp"])
        assert torch.equal(c_b["logp"], c_k["logp"])
        assert torch.equal(c_b["adv"], c_k["adv"])
        assert torch.equal(c_b["mask"], c_k["mask"])
        assert torch.equal(c_b["ratio"], c_k["ratio"])
        active_m = c_k["mask"] > 0.5
        if bool(active_m.any()):
            dev = float((c_k["ratio"][active_m] - 1.0).abs().max().item())
            max_ratio_dev = max(max_ratio_dev, dev)
    assert max_ratio_dev < 1e-5, f"Expected on-policy ep=0 ratio==1.0, got max |ratio-1|={max_ratio_dev:.3e}"

    # All PPO metrics are BIT-IDENTICAL between kickstart_alpha=0.0 and kickstart_alpha=0.25 at ep=0!
    for key in ("policy_loss", "kl_ema", "entropy", "clip_frac", "critic_loss", "aux_loss", "adv_rms"):
        assert upd_ks[key] == upd_base[key], f"Mismatch on {key}: ks={upd_ks[key]} vs base={upd_base[key]}"

    assert upd_base["kickstart_loss"] == 0.0
    assert upd_base["kickstart_alpha"] == 0.0
    assert upd_ks["kickstart_alpha"] == pytest.approx(0.25)
    assert upd_ks["kickstart_loss"] > 100.0  # SmoothL1 against +-1e3 is ~1e3!
    assert upd_ks["loss_total"] == pytest.approx(
        upd_base["loss_total"] + 0.25 * upd_ks["kickstart_loss"], rel=1e-6, abs=1e-5
    )

    # Kickstart actually modifies policy gradients while keeping every gradient finite!
    grad_diffs = []
    for (nb, pb), (nk, pk) in zip(w_base.policy.named_parameters(), w_ks.policy.named_parameters()):
        assert nb == nk
        if pb.grad is not None and pk.grad is not None:
            assert torch.isfinite(pk.grad).all(), f"Non-finite kickstart grad on {nk}"
            grad_diffs.append(float((pk.grad - pb.grad).abs().max().item()))
    assert max(grad_diffs) > 1e-3, "Kickstart loss failed to produce non-trivial policy gradient!"

    # Actual optimizer step with extreme +-1e3 kickstart cleanly updates policy params without NaN/Inf
    w_step = copy.deepcopy(w0).train()
    ema_step = copy.deepcopy(ema0).eval()
    opt_step = torch.optim.AdamW(w_step.parameters(), lr=1e-3)
    params_before = {k: v.detach().clone() for k, v in w_step.policy.named_parameters()}
    upd_step = ppo_update_m5(
        w_step,
        ema_step,
        opt_step,
        buf,
        cfg,
        device=torch.device("cpu"),
        use_bf16=False,
        step_optimizer=True,
        kickstart_act=extreme_ks_act,
        kickstart_mask=ks_mask,
        kickstart_alpha=0.25,
    )
    assert math.isfinite(upd_step["loss_total"]) and upd_step["kickstart_loss"] > 0.0
    max_param_delta = 0.0
    for k, p in w_step.policy.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite policy weight on {k}"
        max_param_delta = max(max_param_delta, float((p.detach() - params_before[k]).abs().max().item()))
    assert max_param_delta > 0.0

    # C. Legacy bit-exact check: kickstart_alpha=0.0 ignores extreme/NaN kickstart_act completely!
    w_zero = copy.deepcopy(w0).train()
    ema_zero = copy.deepcopy(ema0).eval()
    opt_zero = torch.optim.AdamW(w_zero.parameters(), lr=1e-3)
    bad_nan_act = extreme_ks_act.clone()
    bad_nan_act[0, 0, 0] = float("nan")
    upd_zero = ppo_update_m5(
        w_zero,
        ema_zero,
        opt_zero,
        buf,
        cfg,
        device=torch.device("cpu"),
        use_bf16=False,
        step_optimizer=False,
        kickstart_act=bad_nan_act,
        kickstart_mask=ks_mask,
        kickstart_alpha=0.0,
    )
    assert upd_zero["loss_total"] == upd_base["loss_total"]
    for (_, pb), (_, pz) in zip(w_base.named_parameters(), w_zero.named_parameters()):
        if pb.grad is not None or pz.grad is not None:
            assert pb.grad is not None and pz.grad is not None
            assert torch.equal(pb.grad, pz.grad)

    # D. Chunked (time_chunk=16) vs unchunked (time_chunk=32) exact gradient invariance WITH kickstart_alpha=0.25
    w_ks_full = copy.deepcopy(w0).train()
    ema_ks_full = copy.deepcopy(ema0).eval()
    opt_ks_full = torch.optim.AdamW(w_ks_full.parameters(), lr=1e-3)
    cfg_full = replace(cfg, time_chunk=32)
    upd_ks_full = ppo_update_m5(
        w_ks_full,
        ema_ks_full,
        opt_ks_full,
        buf,
        cfg_full,
        device=torch.device("cpu"),
        use_bf16=False,
        step_optimizer=False,
        kickstart_act=extreme_ks_act,
        kickstart_mask=ks_mask,
        kickstart_alpha=0.25,
    )
    assert upd_ks["kickstart_loss"] == pytest.approx(upd_ks_full["kickstart_loss"], rel=1e-6, abs=1e-4)
    max_chunk_gdiff = 0.0
    for (_, pc), (_, pf) in zip(w_ks.policy.named_parameters(), w_ks_full.policy.named_parameters()):
        if pc.grad is not None and pf.grad is not None:
            max_chunk_gdiff = max(max_chunk_gdiff, float((pc.grad - pf.grad).abs().max().item()))
    assert max_chunk_gdiff < 1e-4, f"Chunked kickstart BPTT grad diff too large: {max_chunk_gdiff:.3e}"


# ==============================================================================
# 3. Regime Withdrawal Hysteresis, Safety Veto, Backoff, Lock & Resume
# ==============================================================================
def test_regime_withdrawal_hysteresis_safety_veto_and_resume() -> None:
    """Comprehensive verification of `RegimeWithdrawalTracker`, `compute_paired_win_margin`,
    hierarchical parent backoff, safety veto, hysteresis latch, Stage 3b hard lock,
    bit-exact `state_dict`/`load_state_dict` resume, and `run_paired_fresh_train_probe`."""
    # 0. Bounded lexicographic per-unit margin checks
    margins = compute_paired_win_margin(
        stu_loss=[1.0, 0.2, 5.0, 0.5, 0.01, 2.0, float("nan")],
        tea_loss=[2.0, 1.0, 1.0, 1.0, 0.02, 1.0, 1.0],
        stu_safe=[True, False, False, True, True, True, True],
        tea_safe=[False, True, False, True, True, True, True],
    )
    assert float(margins[0]) == pytest.approx(1.0)    # stu_safe & ~tea_safe -> +1.0
    assert float(margins[1]) == pytest.approx(-1.0)   # ~stu_safe & tea_safe -> -1.0
    assert float(margins[2]) == pytest.approx(0.0)    # ~stu_safe & ~tea_safe -> 0.0
    assert float(margins[3]) == pytest.approx(0.5)    # (1.0 - 0.5) / max(1.0, 0.5, 0.05) = +0.5
    assert float(margins[4]) == pytest.approx(0.2)    # (0.02 - 0.01) / 0.05 = +0.2 (floor 0.05!)
    assert float(margins[5]) == pytest.approx(-0.5)   # (1.0 - 2.0) / 2.0 = -0.5
    assert float(margins[6]) == pytest.approx(-1.0)   # non-finite stu_loss treated as unsafe

    # Hierarchical key normalization checks
    assert normalize_shape_bucket("comp_4z", "hflash_comp") == "comp"
    assert normalize_shape_bucket("mother_v1") == "mother"
    assert make_regime_key("hflash_linear", "12x5", True, prior_mode="none") == (
        "hflash_linear",
        "12x5",
        True,
        True,
    )
    assert make_regime_key("hflash_linear", "12x5", True, prior_mode="full") == (
        "hflash_linear",
        "12x5",
        True,
        False,
    )
    assert parent_regime_key(("hflash_linear", "12x5", True, True)) == ("hflash_linear", "12x5", True)

    cfg = RegimeWithdrawalConfig()
    assert cfg.alpha_max == 0.25
    assert cfg.min_probes == 5
    assert cfg.auto_lock_stage3b is False
    assert cfg.min_observed_regimes_for_auto_lock == 8
    assert cfg.require_cross_regime_coverage_for_auto_lock is True
    assert cfg.required_auto_lock_buckets == ("large_scale", "nonlinear", "wired", "blind")
    tracker = RegimeWithdrawalTracker(cfg)

    r_win = ("hflash_linear", "12x5", True, False)
    r_win_blind_sibling = ("hflash_linear", "12x5", True, True)
    r_lose = ("hflash_linear", "24x10", True, False)
    r_unsafe_delta = ("hflash_mech", "mech", True, False)
    r_unsafe_abs = ("hflash_comp", "comp", False, False)

    # First seed r_lose so multi-regime tracker remains in Stage 3a (weighted_mean_alpha > 0.05)
    for _ in range(5):
        tracker.record_probe(
            r_lose,
            stu_loss=[1.5] * 8,
            tea_loss=[1.0] * 8,
            stu_safe=[True] * 8,
            tea_safe=[True] * 8,
        )
    assert tracker.get_alpha(r_lose) == pytest.approx(0.25)

    # (a) n_probes < 5 holds alpha_max strictly on winning safe regime
    for p in range(1, 5):
        res = tracker.record_probe(
            r_win,
            stu_loss=[0.80] * 8,
            tea_loss=[1.00] * 8,
            stu_safe=[True] * 8,
            tea_safe=[True] * 8,
        )
        assert res["n_probes"] == p
        assert tracker.get_alpha(r_win) == pytest.approx(0.25)
        assert res["withdrawn"] is False

    # (b) Winning safe regime smoothly steps down <= 0.15 * alpha_max per probe, then snaps to 0.0 at beat_streak >= 3
    res5 = tracker.record_probe(r_win, [0.80] * 8, [1.00] * 8, [True] * 8, [True] * 8)
    assert res5["n_probes"] == 5
    assert res5["beat_streak"] == 1
    assert res5["withdrawn"] is False
    assert res5["alpha"] == pytest.approx(0.25 * (1.0 - 0.15))  # exact 0.15/probe downward cap!

    res6 = tracker.record_probe(r_win, [0.80] * 8, [1.00] * 8, [True] * 8, [True] * 8)
    assert res6["beat_streak"] == 2
    assert res6["withdrawn"] is False
    assert res6["alpha"] == pytest.approx(0.25 * (1.0 - 0.30))

    res7 = tracker.record_probe(r_win, [0.80] * 8, [1.00] * 8, [True] * 8, [True] * 8)
    assert res7["beat_streak"] == 3
    assert res7["withdrawn"] is True
    assert res7["alpha"] == 0.0
    assert tracker.get_alpha(r_win) == 0.0
    assert tracker.is_teacher_needed(r_win) is False

    # Hierarchical parent backoff: unseen blind sibling (n_probes=0 < 5) backs off to parent (alpha=0.0)
    assert tracker.get_state(r_win_blind_sibling) is None
    assert tracker.get_alpha(r_win_blind_sibling) == 0.0

    # (c) Losing regime stays at alpha_max across many probes
    for _ in range(8):
        tracker.record_probe(r_lose, [1.40] * 8, [1.00] * 8, [True] * 8, [True] * 8)
    assert tracker.get_alpha(r_lose) == pytest.approx(0.25)
    assert tracker.is_teacher_needed(r_lose) is True

    # (d1) Unsafe winning regime: safe_delta < -0.01 (stu_safe=0.98, tea_safe=1.0 -> safe_delta=-0.02)
    stu_s_d1 = [True] * 98 + [False] * 2
    tea_s_d1 = [True] * 100
    stu_l_d1 = [0.50] * 100  # huge win margin on safe units!
    tea_l_d1 = [1.00] * 100
    for _ in range(15):
        res_d1 = tracker.record_probe(r_unsafe_delta, stu_l_d1, tea_l_d1, stu_s_d1, tea_s_d1)
        assert res_d1["alpha"] >= 0.50 * cfg.alpha_max - 1e-12
        assert res_d1["withdrawn"] is False
    assert tracker.get_alpha(r_unsafe_delta) == pytest.approx(0.50 * cfg.alpha_max)

    # (d2) Unsafe winning regime: stu_safe < 0.97 (even when safe_delta == 0.0!)
    stu_s_d2 = [True] * 95 + [False] * 5
    tea_s_d2 = [True] * 95 + [False] * 5
    for _ in range(15):
        res_d2 = tracker.record_probe(r_unsafe_abs, stu_l_d1, tea_l_d1, stu_s_d2, tea_s_d2)
        assert res_d2["alpha"] >= 0.50 * cfg.alpha_max - 1e-12
        assert res_d2["withdrawn"] is False
    assert tracker.get_alpha(r_unsafe_abs) == pytest.approx(0.50 * cfg.alpha_max)

    # (g) Bit-exact checkpoint resume BEFORE catastrophic regression + Stage 3b lock
    sd = tracker.state_dict()
    sd_json_roundtrip = json.loads(json.dumps(sd, allow_nan=False))
    tracker_resumed = RegimeWithdrawalTracker(cfg)
    tracker_resumed.load_state_dict(sd_json_roundtrip)
    tracker_from_cls = RegimeWithdrawalTracker.from_state_dict(sd_json_roundtrip)
    assert tracker_resumed.state_dict() == sd
    assert tracker_from_cls.state_dict() == sd
    assert tracker_resumed.summary_dict() == tracker.summary_dict()
    # Verify JSON-clean summary_dict
    json.dumps(tracker.summary_dict(), allow_nan=False)

    # (e) Hysteresis latch holds on mild dip, re-enables ONLY on catastrophic regression during Stage 3a!
    assert tracker.force_teacher_free is False
    # Mild dip: margin=-0.02, safe -> margin_ema stays > -0.10 -> stays latched at 0.0!
    res_mild = tracker.record_probe(r_win, [1.02] * 8, [1.00] * 8, [True] * 8, [True] * 8)
    res_mild_r = tracker_resumed.record_probe(r_win, [1.02] * 8, [1.00] * 8, [True] * 8, [True] * 8)
    assert res_mild == res_mild_r  # bit-exact evolution after resume!
    assert res_mild["withdrawn"] is True
    assert tracker.get_alpha(r_win) == 0.0

    # Catastrophic regression: student crashes (safe_delta = -0.50, margin < -0.5) -> re-enables!
    res_cat = tracker.record_probe(
        r_win,
        stu_loss=[5.0] * 8,
        tea_loss=[1.0] * 8,
        stu_safe=[False] * 4 + [True] * 4,
        tea_safe=[True] * 8,
    )
    res_cat_r = tracker_resumed.record_probe(
        r_win,
        stu_loss=[5.0] * 8,
        tea_loss=[1.0] * 8,
        stu_safe=[False] * 4 + [True] * 4,
        tea_safe=[True] * 8,
    )
    assert res_cat == res_cat_r
    assert res_cat["withdrawn"] is False
    assert tracker.get_alpha(r_win) > 0.0
    assert tracker.is_teacher_needed(r_win) is True

    # (f) enter_teacher_free_phase() hard-locks alpha == 0.0 permanently across ALL regimes
    tracker.enter_teacher_free_phase()
    assert tracker.force_teacher_free is True
    assert tracker.weighted_mean_alpha() == 0.0
    for r in (r_win, r_lose, r_unsafe_delta, r_unsafe_abs, ("hflash_linear", "48x20", False, True)):
        assert tracker.get_alpha(r) == 0.0
        assert tracker.is_teacher_needed(r) is False
    assert tracker.is_teacher_needed() is False

    # Even catastrophic probes after Stage 3b lock CANNOT unlock force_teacher_free!
    tracker.record_probe(r_lose, [50.0] * 8, [1.0] * 8, [False] * 8, [True] * 8)
    assert tracker.force_teacher_free is True
    assert tracker.get_alpha(r_lose) == 0.0
    assert tracker.is_teacher_needed(r_lose) is False

    # Default auto_lock_stage3b=False: 1 or 2 fast winning 12x5 regimes withdraw ONLY themselves
    # and NEVER globally lock force_teacher_free for unobserved or losing regimes!
    default_tracker = RegimeWithdrawalTracker(RegimeWithdrawalConfig())
    r_fast_1 = ("hflash_linear", "12x5", False, False)
    r_fast_2 = ("hflash_linear", "12x5", True, False)
    r_unseen_large = ("hflash_linear", "48x20", True, True)
    r_unseen_mech = ("hflash_mech", "mech", True, False)
    r_losing_24 = ("hflash_linear", "24x10", False, False)
    for _ in range(7):
        default_tracker.record_probe(r_fast_1, [0.75] * 8, [1.00] * 8, [True] * 8, [True] * 8)
        default_tracker.record_probe(r_fast_2, [0.75] * 8, [1.00] * 8, [True] * 8, [True] * 8)
    assert default_tracker.force_teacher_free is False
    assert default_tracker.weighted_mean_alpha() == 0.0
    assert default_tracker.get_alpha(r_fast_1) == 0.0
    assert default_tracker.get_alpha(r_fast_2) == 0.0
    assert default_tracker.is_teacher_needed(r_fast_1) is False
    assert default_tracker.is_teacher_needed(r_fast_2) is False
    assert default_tracker.is_teacher_needed() is True
    assert default_tracker.get_alpha(r_unseen_large) == pytest.approx(cfg.alpha_max)
    assert default_tracker.get_alpha(r_unseen_mech) == pytest.approx(cfg.alpha_max)
    assert default_tracker.is_teacher_needed(r_unseen_large) is True
    assert default_tracker.is_teacher_needed(r_unseen_mech) is True
    for _ in range(6):
        default_tracker.record_probe(r_losing_24, [1.40] * 8, [1.00] * 8, [True] * 8, [True] * 8)
    assert default_tracker.force_teacher_free is False
    assert default_tracker.get_alpha(r_losing_24) == pytest.approx(cfg.alpha_max)
    # Explicit Stage 3b phase transition locks all regimes permanently
    default_tracker.enter_teacher_free_phase()
    assert default_tracker.force_teacher_free is True
    assert default_tracker.get_alpha(r_unseen_large) == 0.0
    assert default_tracker.get_alpha(r_losing_24) == 0.0
    assert default_tracker.is_teacher_needed() is False

    # Legacy #631 checkpoint compatibility: old premature auto-lock keys upgrade safely to False
    legacy_sd = default_tracker.state_dict()
    legacy_sd["force_teacher_free"] = False
    legacy_sd["config"].pop("auto_lock_stage3b", None)
    legacy_sd["config"].pop("min_observed_regimes_for_auto_lock", None)
    legacy_sd["config"].pop("require_cross_regime_coverage_for_auto_lock", None)
    legacy_sd["config"].pop("required_auto_lock_buckets", None)
    legacy_sd["config"]["auto_lock_teacher_free"] = True
    legacy_sd["config"]["min_regimes_for_auto_lock"] = 1
    migrated = RegimeWithdrawalTracker.from_state_dict(legacy_sd)
    assert migrated.cfg.auto_lock_stage3b is False
    assert migrated.cfg.min_observed_regimes_for_auto_lock == 8
    assert migrated.cfg.require_cross_regime_coverage_for_auto_lock is True
    assert migrated.force_teacher_free is False

    # Verify `run_paired_fresh_train_probe` CRN exact identity & non-mutation on real Hflash batch
    torch.manual_seed(53003)
    t_cfg = M5TrainConfig(size="tiny", window=16, patch=4, refresh=4, use_intent_memory=True)
    pol = M5Policy(t_cfg.to_m5_config()).eval()
    ticket = _make_12x5_ticket(2, batch_size=10, use_work_order=True)
    batch_p, state_p, wo_meta = build_hflash_batch_for_ticket(ticket, steps=24, device="cpu")
    assert regime_key_from_ticket(ticket, wired=bool(wo_meta["wired"])) == (
        "hflash_linear",
        "12x5",
        bool(wo_meta["wired"]),
        False,
    )
    u_before = state_p.u.clone()

    # Zero-action student vs zero-action teacher (after zeroing output heads) -> exact CRN identity!
    pol_zero = copy.deepcopy(pol).eval()
    apply_small_gain_action_head_init(pol_zero, gain=1e-9)

    def _zero_teacher(obs: dict[str, Any]) -> torch.Tensor:
        return torch.zeros_like(obs["mv_pos"], dtype=torch.float32)

    sl_p, tl_p, ss_p, ts_p = run_paired_fresh_train_probe(
        batch_p,
        state_p,
        pol_zero,
        _zero_teacher,
        ep_steps=16,
        max_probe_units=8,
        device="cpu",
    )
    assert sl_p.shape == (8,) and tl_p.shape == (8,)
    assert ss_p.shape == (8,) and ts_p.shape == (8,)
    assert torch.equal(state_p.u, u_before)  # caller state never mutated!
    assert torch.equal(ss_p, ts_p)
    assert float((sl_p - tl_p).abs().max().item()) < 1e-4


def test_regime_withdrawal_auto_lock_stage3b_guards() -> None:
    """Verify Issue #591 Comment #18 guards on global Stage 3b lock:
      1. Default `auto_lock_stage3b=False` NEVER auto-locks globally even when 10 diverse regimes win;
         per-regime withdrawal still drops winning regimes to `0.0` while unobserved regimes keep `alpha_max`.
      2. Explicit `enter_teacher_free_phase()` cleanly locks `force_teacher_free = True` across all regimes.
      3. Opt-in `auto_lock_stage3b=True` refuses to auto-lock on `12x5`-only regimes, on `< 8` mature
         regimes, when any required cross-regime bucket (`large_scale`, `nonlinear`, `wired`, `blind`) is
         missing or still losing, or when any mature regime is safety-vetoed — and ONLY auto-locks once
         BOTH `min_observed_regimes_for_auto_lock` AND full cross-regime coverage are satisfied.
    """
    def _win_regime(tr: RegimeWithdrawalTracker, r: tuple[str, str, bool, bool], n: int = 7) -> None:
        for _ in range(n):
            tr.record_probe(r, [0.75] * 8, [1.00] * 8, [True] * 8, [True] * 8)

    diverse_8: list[tuple[str, str, bool, bool]] = [
        ("hflash_linear", "12x5", False, False),
        ("hflash_linear", "12x5", True, False),
        ("hflash_linear", "12x5", False, True),
        ("hflash_linear", "12x5", True, True),
        ("hflash_linear", "24x10", False, False),
        ("hflash_linear", "48x20", True, True),
        ("hflash_mech", "mech", False, False),
        ("hflash_comp", "comp", True, True),
    ]
    unseen = ("hflash_mother", "mother", True, True)

    # 1. Default auto_lock_stage3b=False never globally locks even after all 8 diverse regimes win
    tr_def = RegimeWithdrawalTracker(RegimeWithdrawalConfig())
    for r in diverse_8:
        _win_regime(tr_def, r)
    assert tr_def.force_teacher_free is False
    assert tr_def.weighted_mean_alpha() == 0.0
    for r in diverse_8:
        assert tr_def.get_alpha(r) == 0.0
        assert tr_def.is_teacher_needed(r) is False
    assert tr_def.get_alpha(unseen) == pytest.approx(tr_def.cfg.alpha_max)
    assert tr_def.is_teacher_needed(unseen) is True
    assert tr_def.is_teacher_needed() is True

    # Explicit Stage 3b transition locks permanently
    tr_def.enter_teacher_free_phase()
    assert tr_def.force_teacher_free is True
    assert tr_def.get_alpha(unseen) == 0.0
    assert tr_def.is_teacher_needed(unseen) is False

    # 2. Opt-in auto_lock_stage3b=True refuses lock when only 12x5 regimes are observed (even 8 distinct 12x5!)
    tr_12_only = RegimeWithdrawalTracker(RegimeWithdrawalConfig(auto_lock_stage3b=True))
    regimes_12_only: list[tuple[str, str, bool, bool]] = [
        ("hflash_linear", "12x5", False, False),
        ("hflash_linear", "12x5", True, False),
        ("hflash_linear", "12x5", False, True),
        ("hflash_linear", "12x5", True, True),
        ("hflash_linear_aux", "12x5", False, False),
        ("hflash_linear_aux", "12x5", True, False),
        ("hflash_linear_aux", "12x5", False, True),
        ("hflash_linear_aux", "12x5", True, True),
    ]
    for r in regimes_12_only:
        _win_regime(tr_12_only, r)
        assert tr_12_only.get_alpha(r) == 0.0
    assert tr_12_only.force_teacher_free is False
    assert len(tr_12_only.mature_regimes()) == 8
    assert tr_12_only.missing_auto_lock_buckets() == ("large_scale", "nonlinear")
    assert tr_12_only.get_alpha(("hflash_linear", "48x20", True, True)) == pytest.approx(0.25)

    # 3. Opt-in auto_lock_stage3b=True refuses lock when < 8 mature regimes even if all 4 buckets are covered
    tr_few = RegimeWithdrawalTracker(RegimeWithdrawalConfig(auto_lock_stage3b=True))
    few_full_cov = [
        ("hflash_linear", "12x5", False, False),
        ("hflash_linear", "24x10", True, False),
        ("hflash_mech", "mech", False, True),
        ("hflash_comp", "comp", True, True),
    ]
    for r in few_full_cov:
        _win_regime(tr_few, r)
    assert tr_few.missing_auto_lock_buckets() == ()
    assert len(tr_few.mature_regimes()) == 4
    assert tr_few.force_teacher_free is False

    # 4. Missing each required bucket individually blocks auto-lock even with 8 mature winning regimes,
    #    and adding a winning mature regime covering the missing bucket unlocks Stage 3b!
    # 4a. Missing `large_scale` (12x5 x4 + mech x4)
    tr_no_large = RegimeWithdrawalTracker(RegimeWithdrawalConfig(auto_lock_stage3b=True))
    for w in (False, True):
        for b in (False, True):
            _win_regime(tr_no_large, ("hflash_linear", "12x5", w, b))
            _win_regime(tr_no_large, ("hflash_mech", "mech", w, b))
    assert len(tr_no_large.mature_regimes()) == 8
    assert tr_no_large.missing_auto_lock_buckets() == ("large_scale",)
    assert tr_no_large.force_teacher_free is False
    # Immature (< min_probes) large-scale regime does NOT unlock
    for _ in range(4):
        tr_no_large.record_probe(("hflash_linear", "48x20", False, False), [0.75] * 8, [1.00] * 8, [True] * 8, [True] * 8)
    assert tr_no_large.force_teacher_free is False
    # A mature LOSING large-scale regime (even swamped in probe count by 12x5) must NOT unlock!
    tr_no_large_lose = copy.deepcopy(tr_no_large)
    for _ in range(6):
        tr_no_large_lose.record_probe(("hflash_linear", "24x10", False, False), [1.50] * 8, [1.00] * 8, [True] * 8, [True] * 8)
    assert tr_no_large_lose.force_teacher_free is False
    assert "large_scale" in tr_no_large_lose.missing_auto_lock_buckets()
    # Completing withdrawal on the winning 48x20 regime satisfies coverage -> auto-locks!
    for _ in range(3):
        tr_no_large.record_probe(("hflash_linear", "48x20", False, False), [0.75] * 8, [1.00] * 8, [True] * 8, [True] * 8)
    assert tr_no_large.force_teacher_free is True

    # 4b. Missing `nonlinear` (12x5 x4 + 24x10 x4)
    tr_no_nl = RegimeWithdrawalTracker(RegimeWithdrawalConfig(auto_lock_stage3b=True))
    for w in (False, True):
        for b in (False, True):
            _win_regime(tr_no_nl, ("hflash_linear", "12x5", w, b))
            _win_regime(tr_no_nl, ("hflash_linear", "24x10", w, b))
    assert tr_no_nl.missing_auto_lock_buckets() == ("nonlinear",)
    assert tr_no_nl.force_teacher_free is False
    _win_regime(tr_no_nl, ("hflash_mother", "mother", False, False))
    assert tr_no_nl.force_teacher_free is True

    # 4c. Missing `wired` (8 non-wired regimes spanning 12x5, 24x10, 48x20, mech x blind={False, True})
    tr_no_wired = RegimeWithdrawalTracker(RegimeWithdrawalConfig(auto_lock_stage3b=True))
    for dom, sh in (("hflash_linear", "12x5"), ("hflash_linear", "24x10"), ("hflash_linear", "48x20"), ("hflash_mech", "mech")):
        for b in (False, True):
            _win_regime(tr_no_wired, (dom, sh, False, b))
    assert tr_no_wired.missing_auto_lock_buckets() == ("wired",)
    assert tr_no_wired.force_teacher_free is False
    _win_regime(tr_no_wired, ("hflash_linear", "12x5", True, False))
    assert tr_no_wired.force_teacher_free is True

    # 4d. Missing `blind` (8 non-blind regimes spanning 12x5, 24x10, 48x20, mech x wired={False, True})
    tr_no_blind = RegimeWithdrawalTracker(RegimeWithdrawalConfig(auto_lock_stage3b=True))
    for dom, sh in (("hflash_linear", "12x5"), ("hflash_linear", "24x10"), ("hflash_linear", "48x20"), ("hflash_mech", "mech")):
        for w in (False, True):
            _win_regime(tr_no_blind, (dom, sh, w, False))
    assert tr_no_blind.missing_auto_lock_buckets() == ("blind",)
    assert tr_no_blind.force_teacher_free is False
    _win_regime(tr_no_blind, ("hflash_comp", "comp", False, True))
    assert tr_no_blind.force_teacher_free is True

    # 5. Full coverage + 8 mature regimes auto-locks cleanly; safety-vetoed mature regime blocks auto-lock
    tr_veto = RegimeWithdrawalTracker(RegimeWithdrawalConfig(auto_lock_stage3b=True))
    for r in diverse_8[:-1]:
        _win_regime(tr_veto, r, n=20)
    # 8th regime is unsafe (stu_safe=0.90 < 0.97 -> safety veto active!)
    for _ in range(5):
        tr_veto.record_probe(
            diverse_8[-1],
            stu_loss=[0.50] * 10,
            tea_loss=[1.00] * 10,
            stu_safe=[True] * 9 + [False],
            tea_safe=[True] * 10,
        )
    assert tr_veto.force_teacher_free is False
    assert tr_veto.get_alpha(diverse_8[-1]) >= 0.50 * tr_veto.cfg.alpha_max - 1e-12

    # Clean 8 diverse safe regimes auto-lock immediately on the 8th regime's withdrawal
    tr_ok = RegimeWithdrawalTracker(RegimeWithdrawalConfig(auto_lock_stage3b=True))
    for r in diverse_8[:-1]:
        _win_regime(tr_ok, r)
        assert tr_ok.force_teacher_free is False
    _win_regime(tr_ok, diverse_8[-1])
    assert tr_ok.force_teacher_free is True
    assert tr_ok.get_alpha(unseen) == 0.0

    # 6. Disabling cross-regime coverage respects min_observed_regimes_for_auto_lock
    tr_nocov = RegimeWithdrawalTracker(
        RegimeWithdrawalConfig(
            auto_lock_stage3b=True,
            min_observed_regimes_for_auto_lock=2,
            require_cross_regime_coverage_for_auto_lock=False,
        )
    )
    _win_regime(tr_nocov, ("hflash_linear", "12x5", False, False))
    assert tr_nocov.force_teacher_free is False
    _win_regime(tr_nocov, ("hflash_linear", "12x5", True, False))
    assert tr_nocov.force_teacher_free is True


# ==============================================================================
# 4. Synthetic Surpass-Teacher Closed-Loop Learning Proof (CPU `tiny` `12x5`)
# ==============================================================================
class _SuboptimalFrozenTeacher:
    """Deliberately under-gained & slightly biased safe proportional teacher on `12x5`.

    Better than zero-action cold start (so Stage 3a kickstart provides real directional signal),
    yet deliberately under-gained / miscalibrated so pure teacher-free PPO in Stage 3b can
    decisively surpass BOTH the frozen teacher AND the Stage 3b entry checkpoint.
    """

    def __init__(self, *, gain: float = 0.05, cap: float = 0.08, bias: float = 0.025) -> None:
        self.gain = float(gain)
        self.cap = float(cap)
        self.bias = float(bias)
        self.call_count: int = 0

    def act(self, obs_v2: Any, prior: torch.Tensor) -> torch.Tensor:
        self.call_count += 1
        err = obs_v2.err_eff.float() * obs_v2.cv_mask.float() * (1.0 - obs_v2.is_dv.float())
        w_cm = prior[..., 0].float() * prior[..., 1].float()
        denom = prior[..., 0].float().sum(dim=1).clamp_min(1.0)
        mv_err = torch.einsum("bc,bcm->bm", err, w_cm) / denom
        return (self.gain * mv_err + self.bias).clamp(-self.cap, self.cap)

    def label_obs_seq(self, obs_seq: Any, prior: torch.Tensor) -> torch.Tensor:
        """Compute detached teacher actions on student-visited rollout states `(NG, T, M)`."""
        self.call_count += 1
        err = obs_seq.err_eff.float() * obs_seq.cv_mask.float() * (1.0 - obs_seq.is_dv.float())
        w_cm = prior[:, None, :, :, 0].float() * prior[:, None, :, :, 1].float()
        denom = prior[:, None, :, :, 0].float().sum(dim=2).clamp_min(1.0)
        mv_err = torch.einsum("btc,btcm->btm", err, w_cm) / denom
        return (self.gain * mv_err + self.bias).clamp(-self.cap, self.cap).detach()


def test_synthetic_surpass_teacher_learning_proof() -> None:
    """End-to-end CPU `tiny` `12x5` closed-loop proof:
      - Stage 3a (`ppo_update_m5` + `kickstart_alpha` managed by `RegimeWithdrawalTracker`)
        matches & beats the deliberately suboptimal/miscalibrated frozen teacher;
      - Tracker automatically withdraws per-regime `alpha(regime) -> 0.0` WITHOUT prematurely
        triggering global `force_teacher_free` (unobserved regimes keep `alpha_max`);
      - Explicit Stage 3b transition (`enter_teacher_free_phase()`) locks `force_teacher_free = True`;
      - Stage 3b pure teacher-free PPO (`kickstart_alpha == 0.0`, teacher `call_count == 0`)
        strictly outperforms BOTH the frozen teacher AND the Stage 3b entry checkpoint!
    """
    torch.manual_seed(53004)
    device = torch.device("cpu")

    batch = PR.build(
        4,
        seed=5300401,
        dims=(12, 5, 2, 2),
        family="standard_v2",
        device="cpu",
        dtype=torch.float32,
        nseg=2,
        quiet=False,
        dmax=2,
    )
    state0 = hflash_reset(batch, calm=True)

    train_cfg = M5TrainConfig(
        size="tiny",
        device="cpu",
        batch=4,
        steps=16,
        groups=4,
        micro_batch=16,
        time_chunk=16,
        window=16,
        patch=4,
        refresh=4,
        use_temporal_transformer=False,
        use_intent_memory=True,
        use_critic=True,
        use_aux_sysid=False,
        use_work_order=False,
        ppo_epochs=2,
        tail_mask_steps=2,
        sigma_min=0.10,
        sigma_max=0.22,
        lr=8e-4,
        beta_kl=0.01,
        ent_coef=0.0,
        ema_tau=0.25,
        cost_scale=1.0,
        gamma=0.95,
        gae_mix=0.3,
        guard_mode="fixed",
        small_gain_init=True,
        small_gain_init_scale=0.02,
    )
    m5_cfg = train_cfg.to_m5_config()
    wrapper = M5TrainWrapper(m5_cfg, priv_dim=PRIV_DIM_V5, use_critic=True).to(device)
    apply_small_gain_action_head_init(wrapper.policy, gain=train_cfg.small_gain_init_scale)
    ema_policy = M5Policy(m5_cfg).to(device)
    ema_policy.load_state_dict(wrapper.policy.state_dict(), strict=True)
    optimizer = torch.optim.AdamW(wrapper.parameters(), lr=train_cfg.lr, weight_decay=0.0)

    teacher = _SuboptimalFrozenTeacher(gain=0.05, cap=0.08, bias=0.025)
    tracker = RegimeWithdrawalTracker(
        RegimeWithdrawalConfig(
            alpha_max=0.25,
            min_probes=5,
            ema_beta=0.5,
            latch_streak=3,
        )
    )
    regime = make_regime_key("hflash_linear", "12x5", False, prior_mode="full")

    # Sanity check: at step 0 (cold small-gain init), frozen teacher beats cold-start student!
    sl_0, tl_0, ss_0, ts_0 = run_paired_fresh_train_probe(
        batch,
        state0,
        ema_policy,
        teacher.act,
        ep_steps=16,
        max_probe_units=4,
        guard_mode="fixed",
        calm=True,
        device=device,
    )
    assert bool(ss_0.all()) and bool(ts_0.all())
    assert float(tl_0.mean()) < float(sl_0.mean()), (
        f"Expected frozen teacher ({float(tl_0.mean()):.4f}) to beat cold-start student ({float(sl_0.mean()):.4f})"
    )

    stage3a_steps = 0
    alpha_history: list[float] = []
    stage3b_entry_policy: M5Policy | None = None
    max_stage3a_iters = 22

    # ---- Stage 3a: On-policy PPO + Tracker-Gated Kickstart until automatic withdrawal ----
    for it in range(max_stage3a_iters):
        alpha = tracker.get_alpha(regime)
        alpha_history.append(alpha)
        ticket = _make_12x5_ticket(it, batch_size=batch.n, use_work_order=False)

        wrapper.eval()
        buf = rollout_m5_batch(
            wrapper,
            batch,
            state0.clone(),
            ticket,
            train_cfg,
            device=device,
            use_bf16=False,
        )
        assert buf.rollout_source == "autonomous_student"

        if tracker.is_teacher_needed(regime) and alpha > 0.0:
            ks_act = teacher.label_obs_seq(buf.obs_seq, buf.prior)
            ks_mask = buf.act_mask
        else:
            ks_act = None
            ks_mask = None

        wrapper.train()
        upd = ppo_update_m5(
            wrapper,
            ema_policy,
            optimizer,
            buf,
            train_cfg,
            device=device,
            use_bf16=False,
            kickstart_act=ks_act,
            kickstart_mask=ks_mask,
            kickstart_alpha=alpha,
        )
        assert math.isfinite(upd["loss_total"])
        stage3a_steps += 1

        # Paired CRN fresh-train probe on EMA deploy actor drives automatic withdrawal
        sl_p, tl_p, ss_p, ts_p = run_paired_fresh_train_probe(
            batch,
            state0,
            ema_policy,
            teacher.act,
            ep_steps=16,
            max_probe_units=4,
            guard_mode="fixed",
            calm=True,
            device=device,
        )
        tracker.record_probe(regime, sl_p, tl_p, ss_p, ts_p)

        if not tracker.is_teacher_needed(regime):
            stage3b_entry_policy = copy.deepcopy(ema_policy).eval()
            break

    assert tracker.get_alpha(regime) == 0.0, (
        f"Tracker did not automatically withdraw teacher for {regime} within {max_stage3a_iters} Stage 3a iters! "
        f"summary={tracker.summary_dict()}"
    )
    assert tracker.is_teacher_needed(regime) is False
    # Single 12x5 regime winning must NOT globally lock force_teacher_free under safe default config!
    assert tracker.force_teacher_free is False
    assert tracker.get_alpha(("hflash_linear", "48x20", True, True)) == pytest.approx(tracker.cfg.alpha_max)
    assert stage3b_entry_policy is not None
    assert stage3a_steps >= tracker.cfg.min_probes + tracker.cfg.latch_streak - 1
    assert any(0.0 < a < tracker.cfg.alpha_max for a in alpha_history), (
        f"Expected smooth step-down before lock, got alpha_history={alpha_history}"
    )

    # Explicit Stage 3b pure-RL phase transition permanently locks global teacher-free mode
    tracker.enter_teacher_free_phase()
    assert tracker.force_teacher_free is True
    assert tracker.get_alpha(regime) == 0.0
    assert tracker.get_alpha(("hflash_linear", "48x20", True, True)) == 0.0
    assert tracker.is_teacher_needed(regime) is False

    # Evaluate Stage 3b entry checkpoint vs frozen teacher BEFORE entering Stage 3b
    entry_loss_t, tea_loss_t, entry_safe_t, tea_safe_t = run_paired_fresh_train_probe(
        batch,
        state0,
        stage3b_entry_policy,
        teacher.act,
        ep_steps=16,
        max_probe_units=4,
        guard_mode="fixed",
        calm=True,
        device=device,
    )
    entry_loss_mean = float(entry_loss_t.mean().item())
    tea_loss_mean = float(tea_loss_t.mean().item())
    assert bool(entry_safe_t.all()) and bool(tea_safe_t.all())
    assert entry_loss_mean < tea_loss_mean, (
        f"Stage 3b entry ({entry_loss_mean:.4f}) should already beat frozen teacher ({tea_loss_mean:.4f})"
    )

    # ---- Stage 3b: Pure Teacher-Free PPO (ZERO teacher calls, kickstart_alpha == 0.0!) ----
    for pg in optimizer.param_groups:
        pg["lr"] = 5e-4
    teacher.call_count = 0
    stage3b_iters = 8
    for j in range(stage3b_iters):
        assert tracker.get_alpha(regime) == 0.0
        assert tracker.is_teacher_needed(regime) is False

        ticket = _make_12x5_ticket(100 + j, batch_size=batch.n, use_work_order=False)
        wrapper.eval()
        buf = rollout_m5_batch(
            wrapper,
            batch,
            state0.clone(),
            ticket,
            train_cfg,
            device=device,
            use_bf16=False,
        )
        wrapper.train()
        upd = ppo_update_m5(
            wrapper,
            ema_policy,
            optimizer,
            buf,
            train_cfg,
            device=device,
            use_bf16=False,
            kickstart_act=None,
            kickstart_mask=None,
            kickstart_alpha=tracker.get_alpha(regime),
        )
        assert upd["kickstart_alpha"] == 0.0
        assert upd["kickstart_loss"] == 0.0
        assert math.isfinite(upd["loss_total"])

    # HARD PROOF 1: ZERO teacher invocations during Stage 3b!
    assert teacher.call_count == 0, f"Teacher was invoked {teacher.call_count} times during Stage 3b!"

    # Evaluate final Stage 3b EMA deploy policy on identical CRN batch against a separate teacher copy
    eval_teacher = _SuboptimalFrozenTeacher(gain=0.05, cap=0.08, bias=0.025)
    final_loss_t, eval_tea_loss_t, final_safe_t, eval_tea_safe_t = run_paired_fresh_train_probe(
        batch,
        state0,
        ema_policy,
        eval_teacher.act,
        ep_steps=16,
        max_probe_units=4,
        guard_mode="fixed",
        calm=True,
        device=device,
    )
    assert teacher.call_count == 0
    assert torch.allclose(eval_tea_loss_t, tea_loss_t, atol=1e-6)
    assert bool(final_safe_t.all()) and bool(eval_tea_safe_t.all())

    final_loss_mean = float(final_loss_t.mean().item())
    # HARD PROOF 2: Final Stage 3b student strictly outperforms BOTH frozen teacher AND Stage 3b entry!
    assert final_loss_mean < tea_loss_mean * 0.80, (
        f"Final Stage 3b student ({final_loss_mean:.4f}) failed to decisively beat frozen teacher ({tea_loss_mean:.4f})"
    )
    assert final_loss_mean < entry_loss_mean * 0.85, (
        f"Final Stage 3b student ({final_loss_mean:.4f}) failed to decisively improve over Stage 3b entry ({entry_loss_mean:.4f})"
    )
