"""Tests for #591 #8267710161:
  1. Event-timing augmentation active-BPTT window alignment (`t_ctrl=t_bptt`, `calm_horizon=t_bptt+t_tail`)
     so 100% of `early` & `late` shocks land strictly inside `[pre + 4, pre + t_bptt - 48]` while
     100% of `calm` shocks clear `pre + calm_horizon + 64`.
  2. Training-side event-centered prefix selector (`--event-centered-window-prob`, default `0.0`):
     - On real `long_delay_rhp` batches with `prob=1.0`, straddles real regime transitions inside
       `[k0_used, k0_used + t_bptt)` with real causal policy prefix `0..k0_used-1` and full `t_tail`.
     - Respects `total_sim_steps` / `batch.steps` horizon bounds and falls back cleanly on quiet batches.
     - Bit-for-bit legacy parity when `event_centered_window_prob=0.0`.
  3. End-to-end CPU `RLOOV2Trainer` smoke test with `event_timing_aug_prob=0.35`,
     `event_centered_window_prob=0.50`, and `sampling_profile="mainline_v2"`.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
import json
import math
from pathlib import Path

import pytest
import torch

from aio.m6.curriculum_defs import SearchTicket, build_batch_for_search_ticket
from aio.m6.model import M6Config, M6Policy, load_deploy_checkpoint
from aio.m6.rloo_v2_trainer import (
    RLOOV2TrainConfig,
    RLOOV2Trainer,
    select_event_centered_prefix,
)
from aio.m6.trainer import _EVENT_TIMING_BIG_SENTINEL, apply_event_timing_augmentation
from hflash.core.step import reset as hflash_reset, step as hflash_step
from hflash.core.types import BIG, DMAX
from hflash.plants import prior as PR
from scripts.train_m6_rloo_v2 import build_arg_parser, build_config_from_args


def _tiny_policy(seed: int = 1301) -> M6Policy:
    torch.manual_seed(seed)
    return M6Policy(
        M6Config(
            size="tiny_s13_decision_window_test",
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


def test_apply_event_timing_augmentation_bptt_window_and_calm_horizon(tmp_path: Path) -> None:
    """Verify `t_ctrl=192, calm_horizon=448` keeps 100% of early/late in `[pre+4, pre+144]` & calm >= `pre+512`."""
    t_bptt = 192
    t_tail = 256
    calm_h = t_bptt + t_tail  # 448

    with pytest.raises(ValueError, match="calm_horizon"):
        b_bad = PR.build(4, seed=10_000_001, dims=(4, 2), family="standard_v2", permute_slots=False)
        apply_event_timing_augmentation(b_bad, pre_steps=0, t_ctrl=192, calm_horizon=-1, prob=1.0, seed=1)

    for pre in (0, 32, 64, 128):
        batch = PR.build(64, seed=10_000_100 + pre, dims=(4, 2), family="standard_v2", permute_slots=False)
        orig_seg = batch.seg_k.clone()
        orig_hold = batch.hold_k.clone()
        orig_settled = batch.settled_k.clone()

        st = apply_event_timing_augmentation(
            batch,
            pre_steps=pre,
            t_ctrl=t_bptt,
            calm_horizon=calm_h,
            prob=1.0,
            seed=777 + pre,
            quiet=False,
        )
        assert st["n_early"] >= 10 and st["n_late"] >= 10 and st["n_calm"] >= 10
        assert sum(st.values()) == batch.n

        assert torch.equal(batch.seg_k[:, 0], orig_seg[:, 0])
        assert torch.equal(batch.hold_k - batch.seg_k, orig_hold - orig_seg)
        assert torch.equal(batch.settled_k - batch.seg_k, orig_settled - orig_seg)

        n_active_win = 0
        n_calm_win = 0
        for u in range(batch.n):
            s1 = int(batch.seg_k[u, 1].item())
            if s1 >= pre + calm_h + 64:
                # Calm bucket clears the full t_bptt + t_tail horizon by >= 64 ticks
                assert s1 == pre + calm_h + 64
                assert int(batch.k_first[u].item()) == pre + calm_h
                n_calm_win += 1
            else:
                # Early & late buckets land strictly inside [pre + 4, pre + t_bptt - 48] (never in detached T_tail!)
                assert (pre + 4) <= s1 <= (pre + t_bptt - 48), (
                    f"pre={pre}: non-calm shock s1={s1} escaped active BPTT window [{pre + 4}, {pre + t_bptt - 48}]"
                )
                assert int(batch.k_first[u].item()) == s1
                n_active_win += 1
            # Strictly monotonic finite transitions and preserved BIG sentinels
            prev = 0
            for j in range(1, batch.nseg):
                osj = int(orig_seg[u, j].item())
                nsj = int(batch.seg_k[u, j].item())
                if osj >= _EVENT_TIMING_BIG_SENTINEL:
                    assert nsj == osj
                else:
                    assert nsj > prev
                    prev = nsj

        assert n_active_win == st["n_early"] + st["n_late"]
        assert n_calm_win == st["n_calm"]

    # Legacy parity: calm_horizon=None is bit-exact identical to calm_horizon=t_ctrl
    b_a = PR.build(16, seed=10_000_202, dims=(4, 2), family="standard_v2", permute_slots=False)
    b_b = PR.build(16, seed=10_000_202, dims=(4, 2), family="standard_v2", permute_slots=False)
    st_a = apply_event_timing_augmentation(b_a, pre_steps=32, t_ctrl=224, prob=1.0, seed=99, quiet=False)
    st_b = apply_event_timing_augmentation(
        b_b, pre_steps=32, t_ctrl=224, calm_horizon=224, prob=1.0, seed=99, quiet=False
    )
    assert st_a == st_b
    assert torch.equal(b_a.seg_k, b_b.seg_k)
    assert torch.equal(b_a.hold_k, b_b.hold_k)
    assert torch.equal(b_a.settled_k, b_b.settled_k)
    assert torch.equal(b_a.k_first, b_b.k_first)

    # Verify RLOOV2Trainer._sample_and_build_batch passes t_ctrl=t_bptt and calm_horizon=t_bptt+t_tail
    def _fixed_linear_ticket(step_idx: int, _cfg: RLOOV2TrainConfig) -> SearchTicket:
        return SearchTicket(
            iter_idx=2_000_000 + step_idx,
            domain="hflash_linear",
            domain_draw_idx=step_idx,
            family="standard_v2",
            shape="12x5",
            dims=(4, 2, 1, 0),
            comp_z=None,
            comp_topology=None,
            mother_topology=None,
            prior_mode="full",
            prehistory_steps=64,
            prehistory_mode="policy",
            quiet=False,
            use_work_order=False,
            batch_size=32,
            env_seed=10_123_456 + step_idx,
            wo_seed=10_223_456 + step_idx,
            search_seed=10_323_456 + step_idx,
        )

    tr = RLOOV2Trainer(
        RLOOV2TrainConfig(
            out_dir=str(tmp_path / "rloo_ev_align"),
            seed=6250,
            device="cpu",
            bf16=False,
            batch_units=32,
            t_bptt=192,
            t_tail=256,
            event_timing_aug_prob=1.0,
            event_centered_window_prob=0.0,
            use_handover_curriculum=False,
            eval_mode="none",
            resume=None,
        ),
        model=_tiny_policy(seed=11),
        ticket_sampler=_fixed_linear_ticket,
    )
    b_tr, _, meta_tr = tr._sample_and_build_batch(0)
    k0 = int(meta_tr["prehistory_steps"])
    assert k0 == 64
    ev_st = meta_tr["event_timing_aug"]
    assert ev_st["n_early"] >= 3 and ev_st["n_late"] >= 3 and ev_st["n_calm"] >= 3
    for u in range(b_tr.n):
        s1 = int(b_tr.seg_k[u, 1].item())
        assert ((k0 + 4) <= s1 <= (k0 + 192 - 48)) or (s1 >= k0 + 448 + 64), (
            f"RLOOV2Trainer placed shock s1={s1} in detached T_tail [{k0 + 192}, {k0 + 448})!"
        )


def test_event_centered_window_cli_bounds_long_delay_rhp_and_legacy_parity(tmp_path: Path) -> None:
    """Verify CLI parsing, horizon bounds, real long_delay_rhp event-centered prefix, and bit-exact prob=0 parity."""
    # 1. CLI default & custom parsing + validation
    args_def = build_arg_parser().parse_args(["--out-dir", str(tmp_path / "cli_def")])
    cfg_def = build_config_from_args(args_def)
    assert cfg_def.event_centered_window_prob == pytest.approx(0.0)

    args_on = build_arg_parser().parse_args(
        ["--out-dir", str(tmp_path / "cli_on"), "--event-centered-window-prob", "0.50"]
    )
    cfg_on = build_config_from_args(args_on)
    assert cfg_on.event_centered_window_prob == pytest.approx(0.50)

    for bad in (-0.05, 1.05, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="event_centered_window_prob"):
            RLOOV2TrainConfig(out_dir=str(tmp_path / "bad"), event_centered_window_prob=bad)

    # 2. Direct select_event_centered_prefix checks: late 200-350 transition, tight batch.steps cap, and quiet BIG fallback
    b_late = PR.build(4, seed=10_050_001, dims=(4, 2, 1, 0), family="long_delay_rhp", nseg=4, dmax=DMAX, episode_horizon=900)
    b_late.seg_k = torch.tensor(
        [
            [0, 240, 560, BIG],
            [0, 260, 590, BIG],
            [0, 280, 620, BIG],
            [0, 300, 650, BIG],
        ],
        dtype=torch.long,
    )
    b_late.k_first = b_late.seg_k[:, 1].clone()
    k0_late, used_late, k_ev_late = select_event_centered_prefix(
        b_late, t_bptt=192, t_tail=256, total_sim_steps=832, fallback_k0=0, seed=42
    )
    assert used_late is True
    assert k_ev_late == 260
    assert k0_late % 32 == 0
    assert 16 <= (k_ev_late - k0_late) <= 48
    assert k0_late <= k_ev_late < (k0_late + 192)
    assert k0_late + 192 + 256 <= 832

    # Respects tight batch.steps bound (k0_ev + t_bptt + t_tail NEVER exceeds batch.steps!)
    b_late.steps = 600  # type: ignore[attr-defined]
    k0_cap, used_cap, _ = select_event_centered_prefix(
        b_late, t_bptt=192, t_tail=256, total_sim_steps=832, fallback_k0=0, seed=42
    )
    assert used_cap is True
    assert k0_cap + 192 + 256 <= 600
    assert k0_cap <= 260 < (k0_cap + 192)

    # Quiet / all-BIG transitions cleanly fall back to fallback_k0
    b_quiet = PR.build(4, seed=10_050_002, dims=(4, 2, 1, 0), family="long_delay_rhp", nseg=1, quiet=True)
    k0_q, used_q, k_ev_q = select_event_centered_prefix(
        b_quiet, t_bptt=192, t_tail=256, total_sim_steps=832, fallback_k0=64, seed=42
    )
    assert (k0_q, used_q, k_ev_q) == (64, False, None)

    # 3. Real long_delay_rhp batch (unwired & wired) in RLOOV2Trainer with event_centered_window_prob=1.0
    def _long_delay_ticket(step_idx: int, _cfg: RLOOV2TrainConfig) -> SearchTicket:
        return SearchTicket(
            iter_idx=2_000_000 + step_idx,
            domain="hflash_linear",
            domain_draw_idx=step_idx,
            family="long_delay_rhp",
            shape="12x5",
            dims=(4, 2, 1, 0),
            comp_z=None,
            comp_topology=None,
            mother_topology=None,
            prior_mode="full",
            prehistory_steps=128,
            prehistory_mode="policy",
            quiet=False,
            use_work_order=bool(step_idx % 2 == 1),
            batch_size=4,
            env_seed=10_400_000 + step_idx,
            wo_seed=10_500_000 + step_idx,
            search_seed=10_600_000 + step_idx,
        )

    pol_base = _tiny_policy(seed=22)
    tr_ev = RLOOV2Trainer(
        RLOOV2TrainConfig(
            out_dir=str(tmp_path / "ld_ev"),
            seed=6260,
            device="cpu",
            bf16=False,
            batch_units=4,
            group_size=2,
            t_bptt=192,
            t_tail=256,
            event_timing_aug_prob=0.0,
            event_centered_window_prob=1.0,
            use_handover_curriculum=False,
            eval_mode="none",
            resume=None,
        ),
        model=copy.deepcopy(pol_base),
        ticket_sampler=_long_delay_ticket,
    )

    saw_nonzero_prefix = False
    for draw_i in range(6):
        b_ld, st_ld, meta_ld = tr_ev._sample_and_build_batch(draw_i)
        assert meta_ld["event_centered_window"] is True
        k0_u = int(meta_ld["k0_used"])
        k_ev = int(meta_ld["event_centered_target_tick"])
        assert k0_u == int(meta_ld["prehistory_steps"])
        assert 0 <= k0_u <= 384
        assert k0_u <= k_ev <= (k0_u + 192 - 48)
        # Majority of units have an actual transition strictly inside [k0_u, k0_u + t_bptt)
        seg_post = b_ld.seg_k[:, 1:]
        in_win = ((seg_post >= k0_u) & (seg_post < k0_u + 192)).any(dim=1)
        assert int(in_win.sum().item()) >= 2
        if k0_u > 0:
            saw_nonzero_prefix = True
            # Execute one real policy prefix + active BPTT + full t_tail rollout to prove end-to-end validity
            if draw_i == 0 or (saw_nonzero_prefix and draw_i <= 3):
                # Run rollout once on the first nonzero-prefix draw
                rollout_ev, rstats_ev = tr_ev._rollout_crn_group(
                    b_ld,
                    st_ld,
                    step_idx=draw_i,
                    prehistory_steps=k0_u,
                    prior_mode=str(meta_ld["prior_mode"]),
                    quiet=bool(meta_ld["quiet"]),
                    domain=str(meta_ld["domain"]),
                    family=str(meta_ld["family"]),
                    env_seed=int(meta_ld["env_seed"]),
                    wired=bool(meta_ld["wired"]),
                    event_centered_window=True,
                )
                assert rollout_ev["k0_used"] == k0_u
                assert rollout_ev["event_centered_window"] is True
                assert rstats_ev["k0_used"] == k0_u
                assert rstats_ev["event_centered_window"] is True
                assert rollout_ev["prefix"] is not None
                assert int(rollout_ev["prefix"]["cv_feat"].shape[1]) == k0_u
                assert int(rollout_ev["obs_features"]["cv_feat"].shape[1]) == 192
                assert rstats_ev["tail_cost"] is not None and math.isfinite(float(rstats_ev["tail_cost"]))
                assert math.isfinite(float(rstats_ev["op_cost"]))
                # Verify physical stepping stays finite through full k0_u + t_bptt + t_tail
                st_chk = hflash_reset(b_ld, calm=False)
                z_a = torch.zeros((b_ld.n, b_ld.nmv), dtype=b_ld.dtype)
                _, out_end = hflash_step(b_ld, st_chk, z_a, k0_u + 192 + 256 - 1)
                assert bool(torch.isfinite(out_end.loss).all().item())
                break
    assert saw_nonzero_prefix

    # Combined check: when BOTH event_centered_window_prob=1.0 AND event_timing_aug_prob=1.0 fire,
    # augmented shocks still align strictly to k0_used (never stranded in detached T_tail).
    tr_both = RLOOV2Trainer(
        RLOOV2TrainConfig(
            out_dir=str(tmp_path / "ld_both"),
            seed=6262,
            device="cpu",
            bf16=False,
            batch_units=16,
            t_bptt=192,
            t_tail=256,
            event_timing_aug_prob=1.0,
            event_centered_window_prob=1.0,
            use_handover_curriculum=False,
            eval_mode="none",
            resume=None,
        ),
        model=copy.deepcopy(pol_base),
        ticket_sampler=lambda step_idx, _cfg: SearchTicket(
            **{**_long_delay_ticket(step_idx, _cfg).__dict__, "batch_size": 16, "use_work_order": False}
        ),
    )
    b_both, _, m_both = tr_both._sample_and_build_batch(0)
    assert m_both["event_centered_window"] is True
    k0_b = int(m_both["k0_used"])
    assert sum(m_both["event_timing_aug"].values()) == b_both.n
    for u in range(b_both.n):
        s1 = int(b_both.seg_k[u, 1].item())
        assert ((k0_b + 4) <= s1 <= (k0_b + 192 - 48)) or (s1 >= k0_b + 448 + 64)

    # Quiet linear & non-linear mech tickets never activate event_centered_window
    tr_quiet = RLOOV2Trainer(
        RLOOV2TrainConfig(
            out_dir=str(tmp_path / "ld_quiet"),
            seed=6263,
            device="cpu",
            bf16=False,
            batch_units=2,
            t_bptt=16,
            t_tail=8,
            event_centered_window_prob=1.0,
            use_handover_curriculum=False,
            eval_mode="none",
            resume=None,
        ),
        model=copy.deepcopy(pol_base),
        ticket_sampler=lambda step_idx, _cfg: SearchTicket(
            **{**_long_delay_ticket(step_idx, _cfg).__dict__, "batch_size": 2, "quiet": True, "prehistory_steps": 8}
        ),
    )
    _, _, m_q = tr_quiet._sample_and_build_batch(0)
    assert m_q["event_centered_window"] is False and m_q["k0_used"] == 8

    # 4. Bit-for-bit legacy parity when event_centered_window_prob=0.0
    def _small_ld_ticket(step_idx: int, _cfg: RLOOV2TrainConfig) -> SearchTicket:
        t = _long_delay_ticket(step_idx, _cfg)
        return SearchTicket(**{**asdict(t), "batch_size": 2, "prehistory_steps": 8})

    tr_leg_a = RLOOV2Trainer(
        RLOOV2TrainConfig(
            out_dir=str(tmp_path / "leg_a"),
            seed=6261,
            device="cpu",
            bf16=False,
            batch_units=2,
            group_size=2,
            t_bptt=16,
            t_tail=8,
            event_timing_aug_prob=0.0,
            use_handover_curriculum=False,
            eval_mode="none",
            resume=None,
        ),
        model=copy.deepcopy(pol_base),
        ticket_sampler=_small_ld_ticket,
    )
    tr_leg_b = RLOOV2Trainer(
        RLOOV2TrainConfig(
            out_dir=str(tmp_path / "leg_b"),
            seed=6261,
            device="cpu",
            bf16=False,
            batch_units=2,
            group_size=2,
            t_bptt=16,
            t_tail=8,
            event_timing_aug_prob=0.0,
            event_centered_window_prob=0.0,
            use_handover_curriculum=False,
            eval_mode="none",
            resume=None,
        ),
        model=copy.deepcopy(pol_base),
        ticket_sampler=_small_ld_ticket,
    )
    ba, sa, ma = tr_leg_a._sample_and_build_batch(0)
    bb, sb, mb = tr_leg_b._sample_and_build_batch(0)
    assert ma["event_centered_window"] is False and mb["event_centered_window"] is False
    assert ma["k0_used"] == 8 and mb["k0_used"] == 8
    assert torch.equal(ba.seg_k, bb.seg_k)
    assert torch.equal(sa.y, sb.y)

    ra, sta = tr_leg_a._rollout_crn_group(
        ba, sa, step_idx=0, prehistory_steps=ma["prehistory_steps"], prior_mode=ma["prior_mode"], env_seed=ma["env_seed"]
    )
    rb, stb = tr_leg_b._rollout_crn_group(
        bb, sb, step_idx=0, prehistory_steps=mb["prehistory_steps"], prior_mode=mb["prior_mode"], env_seed=mb["env_seed"]
    )
    for key in ("u_raw", "y_taken", "mu_old", "cost_t", "adv", "r_op", "r_surv"):
        assert torch.equal(ra[key], rb[key]), f"Mismatch on rollout[{key!r}] at event_centered_window_prob=0.0"
    assert sta["op_cost"] == stb["op_cost"]
    assert sta["k0_used"] == stb["k0_used"] == 8


def test_rloo_v2_cpu_smoke_event_timing_and_event_centered_window(tmp_path: Path) -> None:
    """End-to-end CPU RLOOV2Trainer smoke test with event_timing_aug_prob=0.35, event_centered_window_prob=0.50, mainline_v2."""
    out_dir = tmp_path / "s13_smoke_mainline_v2"
    pol = _tiny_policy(seed=303)
    w_before = {k: v.detach().clone() for k, v in pol.state_dict().items()}

    # Use compact dims on linear tickets so CPU smoke stays fast while running full t_bptt=96 + t_tail=64
    from aio.m6.rloo_v2_trainer import sample_rloo_v2_ticket

    def _compact_mainline_v2_ticket(step_idx: int, cfg: RLOOV2TrainConfig) -> SearchTicket:
        t = sample_rloo_v2_ticket(step_idx, cfg)
        if t.domain == "hflash_linear":
            return SearchTicket(**{**asdict(t), "shape": "2x2", "dims": (2, 2, 1, 0), "batch_size": 2})
        return SearchTicket(**{**asdict(t), "batch_size": 1})

    cfg = RLOOV2TrainConfig(
        out_dir=str(out_dir),
        seed=6270,
        steps=2,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        batch_units=2,
        max_units_24=2,
        max_units_48=1,
        max_units_mech=1,
        group_size=2,
        microbatch_units=2,
        grad_accum_batches=4,
        t_bptt=96,
        t_tail=64,
        ppo_epochs=1,
        lr=1e-4,
        sampling_profile="mainline_v2",
        event_timing_aug_prob=0.35,
        event_centered_window_prob=0.50,
        use_handover_curriculum=False,
        use_mother_graph=False,
        prefix_choices=(0, 32),
        eval_mode="none",
        save_every=2,
        resume=None,
    )
    trainer = RLOOV2Trainer(cfg, model=pol, ticket_sampler=_compact_mainline_v2_ticket)
    summary = trainer.train()

    assert summary["completed_step"] == 2
    metrics_lines = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert len(metrics_lines) == 2

    any_ev_centered = False
    for row in metrics_lines:
        assert math.isfinite(float(row["ppo_loss"]))
        assert math.isfinite(float(row["anchor_loss"]))
        assert math.isfinite(float(row["grad_norm"]))
        assert "k0_used" in row and float(row["k0_used"]) >= 0.0
        assert "event_centered_window" in row and isinstance(row["event_centered_window"], bool)
        assert "event_centered_window_frac" in row and 0.0 <= float(row["event_centered_window_frac"]) <= 1.0
        if row["event_centered_window"]:
            any_ev_centered = True
    assert any_ev_centered, "Expected at least one mainline_v2 draw to use event_centered_window at prob=0.50"

    # Weights actually updated and deploy checkpoint reloads cleanly with weights_only=True
    assert any(not torch.equal(w_before[k], v.detach()) for k, v in trainer.model.state_dict().items())
    reloaded, _ = load_deploy_checkpoint(out_dir / "actor.pt", device="cpu")
    assert isinstance(reloaded, M6Policy)
