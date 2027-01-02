#!/usr/bin/env python3
"""Clean CLI for Pure Black-Box, Teacher-Free, Zero-Critic Phase 2 `CRN-RLOO v2` (AIO M.6 / M.7-Deep).

Example (`s6210` Blackwell G4 Phase 2 from a warm-started Phase 1 `best_full720.pt`, with Swarm N Dual-Control + G4 Roof-Line Fast Paths):
  python scripts/train_m6_rloo_v2.py \
    --init-from runs/s6209/best_full720.pt \
    --out-dir runs/s6210_rloo_v2 \
    --steps 500 --batch-units 8 --group-size 8 \
    --t-bptt 192 --t-tail 192 --lr 1e-5 \
    --anchor-weight 0.25 --ar1-rho 0.88 --max-explore-mvs 4 \
    --target-kl 0.015 --shape-bucketing --cuda-graph-rollout --compile \
    --dual-control-blind-prob 0.15 --op-std-floor 0.5 \
    --eval-every 25 --eval-mode screen_384 --device cuda
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m4.dev_diag_720 import DEFAULT_SUITE_ORDER as DEV_DIAG_SUITE_ORDER, DEV_DIAG_SUITES
from aio.m6.rloo_v2_trainer import RLOOV2TrainConfig, RLOOV2Trainer


def _parse_int_csv(raw: Optional[str], *, flag_name: str, allow_zero: bool = False) -> tuple[int, ...]:
    if raw is None or str(raw).strip() == "":
        return ()
    out = [int(tok.strip()) for tok in str(raw).split(",") if tok.strip()]
    for v in out:
        if v < 0 or ((not allow_zero) and v == 0):
            raise ValueError(f"{flag_name} entries must be {'>= 0' if allow_zero else '> 0'}, got {v!r}")
    return tuple(out)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Pure Black-Box, Teacher-Free, Zero-Critic Phase 2 CRN-RLOO v2 Trainer CLI"
    )
    ap.add_argument("--init-from", type=str, default=None, help="Path to Phase 1 deploy or training checkpoint (.pt; autoloads M6Policy or M7DeepPolicy)")
    ap.add_argument(
        "--arch",
        type=str,
        default="auto",
        choices=("auto", "m6", "m7_deep"),
        help="Policy architecture ('auto' detects from --init-from/resume or defaults to 'm6'; 'm7_deep' selects M7DeepPolicy)",
    )
    ap.add_argument("--model-size", type=str, default="small", help="Fallback M6/M7Deep size when --init-from is omitted")
    ap.add_argument("--out-dir", "--out", dest="out_dir", type=str, default="runs/m6_rloo_v2")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=6210)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--resume", nargs="?", const="AUTO", default="AUTO")

    # Core CRN-RLOO v2 algorithmic flags
    ap.add_argument("--batch-units", type=int, default=8)
    ap.add_argument("--max-units-24", type=int, default=4)
    ap.add_argument("--max-units-48", type=int, default=2)
    ap.add_argument("--max-units-mech", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--t-bptt", type=int, default=192)
    ap.add_argument("--t-tail", type=int, default=192)
    ap.add_argument("--gamma", type=float, default=0.996)
    ap.add_argument("--ar1-rho", type=float, default=0.88)
    ap.add_argument("--sigma-min", type=float, default=0.08)
    ap.add_argument("--sigma-max", type=float, default=0.16)
    ap.add_argument("--sigma-init", type=float, default=0.12)
    ap.add_argument(
        "--dual-mv-sigma-floor",
        type=float,
        default=0.0,
        help="Opt-in exploration std floor in [0.0, 0.5] applied strictly on active, non-quiet, sign-unknown (dual_mv) MV channels (default 0.0=bit-exact legacy parity; e.g. 0.12)",
    )
    ap.add_argument("--max-explore-mvs", type=int, default=4)
    ap.add_argument(
        "--share-mv-mask-across-group",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    ap.add_argument("--ppo-clip", type=float, default=0.15)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument(
        "--target-kl",
        type=float,
        default=0.015,
        help="PPO approximate KL early-stop threshold per step (0.0 disables; recommended 0.015)",
    )
    ap.add_argument("--microbatch-units", type=int, default=2)
    ap.add_argument(
        "--grad-accum-batches",
        type=int,
        default=1,
        help="Accumulate closed-loop CRN-RLOO gradients across K distinct domain rollouts per optimizer step (default 1; recommended 4 with --sampling-profile mainline)",
    )
    ap.add_argument("--anchor-weight", type=float, default=0.25)
    ap.add_argument("--anchor-beta", type=float, default=0.05)
    ap.add_argument(
        "--anchor-space",
        type=str,
        default="delta_box",
        choices=("delta_box", "y_tanh"),
        help="SmoothL1 trust-region anchor coordinate space: 'delta_box' (legacy physical box_v2 stroke) or 'y_tanh' (canonical y=tanh(mu) with unit slope at y=0, eliminating 625x near-zero gradient deadzone)",
    )
    ap.add_argument(
        "--anchor-active-mode",
        type=str,
        default="frozen",
        choices=("frozen", "ema"),
        help="Active-plant (`~unit_quiet_mask`) anchor target: 'frozen' (default 100%% legacy permanent Step-0 anchor) or 'ema' (moving EMA snapshot refreshed every --anchor-ema-refresh-steps while quiet plants ALWAYS stay permanently anchored to Step-0 frozen model)",
    )
    ap.add_argument(
        "--anchor-ema-refresh-steps",
        type=int,
        default=10,
        help="Refresh cadence in optimizer steps for the active-plant EMA reference when --anchor-active-mode ema (default 10)",
    )
    ap.add_argument("--anchor-outer-pi-mult", type=float, default=2.0)
    ap.add_argument("--anchor-quiet-mult", type=float, default=3.0)
    ap.add_argument("--anchor-quiet-thresh", type=float, default=0.02)
    ap.add_argument(
        "--defer-cf-weight",
        type=float,
        default=0.0,
        help="Weight on counterfactual defer-vs-move restraint SmoothL1 loss (default 0.0=OFF; e.g. 0.25 when enabled)",
    )
    ap.add_argument(
        "--defer-cf-window",
        type=int,
        default=1,
        help="Number of intervention ticks W <= t_bptt where det_defer holds zero supervisory delta while inner PI / in-flight writes run normally (default 1 = exact single-tick common decision point s_0; W > 1 evaluates restraint strictly on det_defer's own [0, W) trajectory)",
    )
    ap.add_argument(
        "--defer-cf-margin",
        type=float,
        default=0.02,
        help="Relative return margin (R_defer - R_move) > margin * max(1, |R_defer|) required for defer to win (default 0.02)",
    )
    ap.add_argument(
        "--defer-cf-scale",
        type=float,
        default=5.0,
        help="Smooth scaling denominator for counterfactual defer restraint weights (default 5.0)",
    )
    ap.add_argument("--log-std-anchor-weight", type=float, default=0.0)
    ap.add_argument("--surv-weight", type=float, default=4.0)
    ap.add_argument(
        "--surv-std-floor",
        type=float,
        default=0.0,
        help="Optional return-scale floor applied to adv_surv LOO standardization to damp tiny all-tripped survival spread (default 0.0=legacy parity; recommended 0.15)",
    )
    ap.add_argument("--op-std-floor", type=float, default=0.5)
    ap.add_argument(
        "--quiet-op-std-floor",
        type=float,
        default=None,
        help="Optional lower op_std_floor applied strictly on quiet=True units (default None falls back to --op-std-floor; recommended 0.05 so quiet anti-chatter RL signal is not crushed by active-plant op_std_floor=0.5)",
    )
    ap.add_argument("--adv-clip", type=float, default=4.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lr-min-ratio", type=float, default=0.15)
    ap.add_argument("--lr-warmup-steps", type=int, default=5)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-tau", type=float, default=0.05)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--optimizer", type=str, default="adamw", choices=("adamw", "muon_adamw"))
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument(
        "--grad-ckpt-auto",
        action="store_true",
        default=False,
        help="Auto-select grad checkpointing per batch from --grad-ckpt-min-nodes / --grad-ckpt-max-edges (`grad_ckpt=None`)",
    )
    ap.add_argument("--grad-ckpt-min-nodes", type=int, default=None)
    ap.add_argument(
        "--grad-ckpt-max-edges",
        type=int,
        default=None,
        help="Optional edge-count threshold `C * Ms > max_edges` for auto grad checkpointing (implies auto mode unless --grad-ckpt/--no-grad-ckpt is explicit)",
    )

    # Curriculum, compact fast-path & HFlash environment options
    ap.add_argument("--use-handover-curriculum", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--handover-continuous-prob", type=float, default=0.20)
    ap.add_argument("--handover-max-loops", type=int, default=48)
    ap.add_argument(
        "--dual-control-blind-prob",
        type=float,
        default=0.0,
        help="Probability of sampling Swarm N quiet-then-step cold-blind & incumbent-PI handover dual-control batches (0.0=OFF parity; recommended 0.15 for s6210)",
    )
    ap.add_argument(
        "--event-timing-aug-prob",
        type=float,
        default=0.0,
        help="Probability of applying #591 decoupled early/late regime-switch timing augmentation to non-quiet hflash_linear batches (default 0.0; recommended 0.35)",
    )
    ap.add_argument(
        "--event-centered-window-prob",
        type=float,
        default=0.0,
        help="Probability of selecting a training-side event-centered prefix k0_ev straddling a real regime transition on non-quiet hflash_linear batches (default 0.0=legacy parity; e.g. 0.50)",
    )
    ap.add_argument("--use-compact-ms", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--single-slot-mv",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Single-Slot MV mode (1 write-point = 1 MV slot, Ms == M always, zero dual_mv 2x expansion; default: False=100%% legacy parity)",
    )
    ap.add_argument(
        "--shape-bucketing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pad rollout step() & forward_seq() to static (C_b, M_b) buckets (default False; recommended True on Blackwell G4 s6210)",
    )
    ap.add_argument(
        "--cuda-graph-rollout",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run rollout via CUDAGraphM6Stepper + PreallocatedRolloutFrameBuffer + FusedObsFeaturePacker (default False; recommended True on Blackwell G4 s6210)",
    )
    ap.add_argument(
        "--compile",
        dest="compile_model",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Compile forward_seq on static-bucketed shapes (policy + anchor_model) and rollout stepper (default False; recommended True on Blackwell G4 s6210)",
    )
    ap.add_argument("--prefix-choices", type=str, default="0,32,64,128")
    ap.add_argument("--use-work-order", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-mother-graph", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--include-siso", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--sampling-profile",
        type=str,
        default="legacy",
        choices=("legacy", "balanced", "mainline", "mainline_v2", "day1_wired_rich"),
        help="Ticket domain/prior balance: 'legacy' (default 100%% parity), 'balanced', 'mainline', 'mainline_v2', or 'day1_wired_rich' (Day-1 mixed-wiring w/ certified+uncertified outer_pi_sp, short-lag majority + full slow>48..128/RHP/fast+slow preservation, natural warm history, gamma=0.996)",
    )
    ap.add_argument(
        "--warm-history-mode",
        type=str,
        default="auto",
        choices=("auto", "legacy", "natural_rich"),
        help="Pre-handover warm-history generator ('auto' -> natural_rich for day1_wired_rich else legacy; 'natural_rich' enables hflash.warm_history.WarmHistoryGenerator with zero quiet contamination)",
    )
    ap.add_argument(
        "--exclude-unstable-trip",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Filter 'safety_trip_unstable' out of linear family sampling decks across all profiles (default False; always excluded in --sampling-profile mainline_v2)",
    )
    ap.add_argument(
        "--mainline-quiet-prob",
        type=float,
        default=None,
        help="Optional quiet calm-preservation sampling probability override across mainline Slots 0-3 (default None preserves legacy 0.12/0.0/0.15/0.10-0.12; recommended 0.30)",
    )
    ap.add_argument(
        "--guard-mode",
        type=str,
        default="adaptive_fast",
        choices=("adaptive", "adaptive_fast", "static_guarded", "fixed"),
    )

    # Eval, checkpointing & workers
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-mode", type=str, default="screen_384", choices=("full_720", "screen_384", "none"))
    ap.add_argument("--full-eval-steps", type=str, default="50,100,200,350,500")
    ap.add_argument("--eval-suites", type=str, default=",".join(DEV_DIAG_SUITE_ORDER))
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--env-workers", type=int, default=0)
    ap.add_argument("--env-prefetch", type=int, default=8)
    return ap


def build_config_from_args(args: argparse.Namespace) -> RLOOV2TrainConfig:
    suites = tuple(s.strip() for s in str(args.eval_suites).split(",") if s.strip())
    for s in suites:
        if s not in DEV_DIAG_SUITES:
            raise ValueError(f"Unknown --eval-suites entry {s!r}; valid: {tuple(DEV_DIAG_SUITES.keys())}")
    prefixes = _parse_int_csv(args.prefix_choices, flag_name="--prefix-choices", allow_zero=True) or (0,)
    full_steps = _parse_int_csv(args.full_eval_steps, flag_name="--full-eval-steps")

    if bool(args.grad_ckpt_auto) and args.grad_ckpt is not None:
        raise ValueError("Cannot combine --grad-ckpt-auto with --grad-ckpt / --no-grad-ckpt")
    if args.grad_ckpt is not None:
        grad_ckpt_eff: Optional[bool] = bool(args.grad_ckpt)
    elif bool(args.grad_ckpt_auto) or (args.grad_ckpt_min_nodes is not None) or (args.grad_ckpt_max_edges is not None):
        grad_ckpt_eff = None
    else:
        grad_ckpt_eff = True
    grad_ckpt_min_nodes_eff = 48 if args.grad_ckpt_min_nodes is None else int(args.grad_ckpt_min_nodes)
    grad_ckpt_max_edges_eff = None if args.grad_ckpt_max_edges is None else int(args.grad_ckpt_max_edges)

    return RLOOV2TrainConfig(
        group_size=int(args.group_size),
        t_bptt=int(args.t_bptt),
        t_tail=int(args.t_tail),
        gamma=float(args.gamma),
        ar1_rho=float(args.ar1_rho),
        sigma_min=float(args.sigma_min),
        sigma_max=float(args.sigma_max),
        sigma_init=float(args.sigma_init),
        dual_mv_sigma_floor=float(args.dual_mv_sigma_floor),
        max_explore_mvs=int(args.max_explore_mvs),
        share_mv_mask_across_group=bool(args.share_mv_mask_across_group),
        ppo_clip=float(args.ppo_clip),
        ppo_epochs=int(args.ppo_epochs),
        target_kl=float(args.target_kl),
        microbatch_units=int(args.microbatch_units),
        grad_accum_batches=int(args.grad_accum_batches),
        anchor_weight=float(args.anchor_weight),
        anchor_beta=float(args.anchor_beta),
        anchor_space=str(args.anchor_space),  # type: ignore[arg-type]
        anchor_active_mode=str(args.anchor_active_mode),  # type: ignore[arg-type]
        anchor_ema_refresh_steps=int(args.anchor_ema_refresh_steps),
        anchor_outer_pi_mult=float(args.anchor_outer_pi_mult),
        anchor_quiet_mult=float(args.anchor_quiet_mult),
        anchor_quiet_thresh=float(args.anchor_quiet_thresh),
        defer_cf_weight=float(args.defer_cf_weight),
        defer_cf_window=int(args.defer_cf_window),
        defer_cf_margin=float(args.defer_cf_margin),
        defer_cf_scale=float(args.defer_cf_scale),
        log_std_anchor_weight=float(args.log_std_anchor_weight),
        surv_weight=float(args.surv_weight),
        surv_std_floor=float(args.surv_std_floor),
        op_std_floor=float(args.op_std_floor),
        quiet_op_std_floor=(None if args.quiet_op_std_floor is None else float(args.quiet_op_std_floor)),
        adv_clip=float(args.adv_clip),
        lr=float(args.lr),
        lr_min_ratio=float(args.lr_min_ratio),
        lr_warmup_steps=int(args.lr_warmup_steps),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        ema_tau=float(args.ema_tau),
        ent_coef=float(args.ent_coef),
        bf16=bool(args.bf16),
        grad_ckpt=grad_ckpt_eff,
        grad_ckpt_min_nodes=grad_ckpt_min_nodes_eff,
        grad_ckpt_max_edges=grad_ckpt_max_edges_eff,
        use_handover_curriculum=bool(args.use_handover_curriculum),
        handover_continuous_prob=float(args.handover_continuous_prob),
        handover_max_loops=int(args.handover_max_loops),
        dual_control_blind_prob=float(args.dual_control_blind_prob),
        event_timing_aug_prob=float(args.event_timing_aug_prob),
        event_centered_window_prob=float(args.event_centered_window_prob),
        use_compact_ms=bool(args.use_compact_ms),
        single_slot_mv=bool(getattr(args, "single_slot_mv", False)),
        shape_bucketing=bool(args.shape_bucketing),
        cuda_graph_rollout=bool(args.cuda_graph_rollout),
        compile_model=bool(args.compile_model),
        out_dir=str(args.out_dir),
        init_from=args.init_from,
        arch=str(args.arch),  # type: ignore[arg-type]
        steps=int(args.steps),
        seed=int(args.seed),
        device=str(args.device),
        batch_units=int(args.batch_units),
        max_units_24=int(args.max_units_24),
        max_units_48=int(args.max_units_48),
        max_units_mech=int(args.max_units_mech),
        prefix_choices=prefixes,
        use_work_order=bool(args.use_work_order),
        use_mother_graph=bool(args.use_mother_graph),
        include_siso=bool(args.include_siso),
        sampling_profile=str(args.sampling_profile),  # type: ignore[arg-type]
        warm_history_mode=str(getattr(args, "warm_history_mode", "auto")),  # type: ignore[arg-type]
        exclude_unstable_trip=bool(args.exclude_unstable_trip),
        mainline_quiet_prob=(None if args.mainline_quiet_prob is None else float(args.mainline_quiet_prob)),
        guard_mode=str(args.guard_mode),  # type: ignore[arg-type]
        optimizer=str(args.optimizer),  # type: ignore[arg-type]
        eval_every=int(args.eval_every),
        eval_mode=str(args.eval_mode),  # type: ignore[arg-type]
        full_eval_steps=full_steps,
        eval_suites=suites or DEV_DIAG_SUITE_ORDER,
        save_every=int(args.save_every),
        env_workers=int(args.env_workers),
        env_prefetch=int(args.env_prefetch),
        resume=args.resume,
        model_size=str(args.model_size),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = build_config_from_args(args)
    summary = RLOOV2Trainer(cfg).train()
    if summary.get("preempted"):
        print(
            f"[m6:rloo-v2] preempted cleanly (signal={summary.get('stop_signal')}): "
            f"step={summary['completed_step']}/{cfg.steps} "
            f"best_screen={summary['best_screen_score']}@{summary['best_screen_step']} "
            f"best_full720={summary['best_full720_score']}@{summary['best_full720_step']}",
            flush=True,
        )
        return 0 if int(summary["completed_step"]) >= int(cfg.steps) else 143
    print(
        f"[m6:rloo-v2] done: step={summary['completed_step']} "
        f"best_screen={summary['best_screen_score']}@{summary['best_screen_step']} "
        f"best_full720={summary['best_full720_score']}@{summary['best_full720_step']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
