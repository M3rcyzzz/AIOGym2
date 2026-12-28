#!/usr/bin/env python3
"""CLI for AIO M.7 (`OmniGrow`) — Function-Preserving Residual Expansion + Same-Start Base-Contrastive RLOO/PPO RL.

Examples:
  # Pilot (~55M total, ~25M grow; <12 GB VRAM on RTX 5090):
  python scripts/train_m7.py --base-ckpt checkpoints/omniplan_30m_best.pt --size pilot \
      --out runs/m7_pilot55m_s7001 --eval-step0 --device cuda

  # Flagship (~250M total, ~220M grow; Blackwell G4 96 GB):
  python scripts/train_m7.py --m7-flagship --base-ckpt checkpoints/omniplan_30m_best.pt \
      --out runs/m7_flagship250m_s7001 --eval-step0 --device cuda
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m4.dev_diag_720 import DEFAULT_SUITE_ORDER as DEV_DIAG_SUITE_ORDER, DEV_DIAG_SUITES
from aio.m7.model import M7_SIZES
from aio.m7.trainer import M7TrainConfig, M7Trainer


def _pick(explicit: Any, flagship_val: Any, default_val: Any, *, flagship: bool) -> Any:
    return explicit if explicit is not None else (flagship_val if flagship else default_val)


def _parse_int_csv(raw: Optional[str], *, flag_name: str, allow_zero: bool = False) -> tuple[int, ...]:
    if raw is None or str(raw).strip() == "":
        return ()
    out = [int(tok.strip()) for tok in str(raw).split(",") if tok.strip()]
    for v in out:
        if v < 0 or ((not allow_zero) and v == 0):
            raise ValueError(f"{flag_name} entries must be {'>= 0' if allow_zero else '> 0'}, got {v!r}")
    return tuple(out)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="AIO M.7 (OmniGrow) Base-Contrastive RLOO/PPO RL Trainer CLI")
    ap.add_argument(
        "--m7-flagship", action="store_true", default=False,
        help="Blackwell G4 flagship preset (size=flagship ~250M, iters=500, batch_units=16, groups=4, bf16, grad_ckpt, workers=4)",
    )
    ap.add_argument("--base-ckpt", type=str, default=None, help="Path to AIO M.2.30M.OmniPlan .pt or HF snapshot dir")
    ap.add_argument("--size", type=str, default=None, choices=tuple(M7_SIZES.keys()))
    ap.add_argument("--freeze-base", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--unfreeze-base-after", type=int, default=None)
    ap.add_argument("--temp-window", type=int, default=128)
    ap.add_argument("--max-lag", type=int, default=128)
    ap.add_argument("--out", "--out-dir", dest="out_dir", type=str, default="runs/m7")
    ap.add_argument("--seed", type=int, default=7001)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--grad-ckpt-min-nodes", type=int, default=32)
    ap.add_argument("--resume", nargs="?", const="AUTO", default="AUTO")
    ap.add_argument("--stop-after", type=int, default=None)

    # RL Rollout & PPO
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--batch-units", type=int, default=None)
    ap.add_argument("--max-units-24", type=int, default=6)
    ap.add_argument("--max-units-48", type=int, default=4)
    ap.add_argument("--max-units-stitch", type=int, default=6)
    ap.add_argument("--max-units-mech", type=int, default=6)
    ap.add_argument("--max-units-comp", type=int, default=6)
    ap.add_argument("--max-units-mother", type=int, default=4)
    ap.add_argument("--groups", type=int, default=4)
    ap.add_argument("--prehistory-choices", type=str, default="32,48,64")
    ap.add_argument("--episode-steps", type=int, default=160)
    ap.add_argument("--gamma", type=float, default=0.985)
    ap.add_argument("--base-adv-mode", type=str, default="blend", choices=("blend", "union"))
    ap.add_argument("--base-adv-blend", type=float, default=0.5)
    ap.add_argument("--min-explore-std", type=float, default=0.04)
    ap.add_argument("--max-explore-std", type=float, default=0.20)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--clip-eps", type=float, default=0.15)
    ap.add_argument("--update-micro-batch", type=int, default=8)
    ap.add_argument("--update-micro-batch-24", type=int, default=4)
    ap.add_argument("--update-micro-batch-48", type=int, default=2)

    # Trust Region & Regularization
    ap.add_argument("--kl-base-coef", type=float, default=0.02)
    ap.add_argument("--kl-quiet-mult", type=float, default=2.5)
    ap.add_argument("--kl-outer-pi-mult", type=float, default=0.25)
    ap.add_argument("--res-l2-coef", type=float, default=1e-3)
    ap.add_argument("--rail-coef", type=float, default=1e-2)
    ap.add_argument("--rail-thresh", type=float, default=2.2)
    ap.add_argument("--ent-coef", type=float, default=1e-3)

    # Optimizer & EMA
    ap.add_argument("--opt-type", type=str, default="muon", choices=("muon", "adamw"))
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--lr-min-ratio", type=float, default=0.10)
    ap.add_argument("--lr-warmup-steps", type=int, default=10)
    ap.add_argument("--muon-lr-mult", type=float, default=2.0)
    ap.add_argument("--base-lr-mult", type=float, default=0.10)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-tau", type=float, default=0.02)

    # Task Mix & Gauge Aug
    ap.add_argument("--frac-wired", type=float, default=0.30)
    ap.add_argument("--frac-stitch", type=float, default=0.15)
    ap.add_argument("--frac-siso", type=float, default=0.10)
    ap.add_argument("--frac-blind", type=float, default=0.10)
    ap.add_argument("--frac-retention", type=float, default=0.35)
    ap.add_argument("--use-mother-graph", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gauge-invariance-aug", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gauge-aug-prob", type=float, default=0.25)
    ap.add_argument("--guard-mode", type=str, default="adaptive_fast", choices=("adaptive", "adaptive_fast", "static_guarded", "fixed"))

    # Eval, Checkpointing & Workers
    ap.add_argument("--eval-step0", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-steps", type=int, default=384)
    ap.add_argument("--eval-n-scale", type=float, default=0.5)
    ap.add_argument("--eval-suites", type=str, default=",".join(DEV_DIAG_SUITE_ORDER))
    ap.add_argument("--full-eval-steps", type=str, default=None)
    ap.add_argument("--full-eval-horizon", type=int, default=720)
    ap.add_argument("--full-eval-n-scale", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--env-workers", type=int, default=None)
    ap.add_argument("--env-prefetch", type=int, default=8)
    return ap


def build_m7_train_config_from_args(args: argparse.Namespace) -> M7TrainConfig:
    fl = bool(args.m7_flagship)
    suites = tuple(s.strip() for s in str(args.eval_suites).split(",") if s.strip())
    for s in suites:
        if s not in DEV_DIAG_SUITES:
            raise ValueError(f"Unknown --eval-suites entry {s!r}; valid: {tuple(DEV_DIAG_SUITES.keys())}")
    full_steps = (
        _parse_int_csv(args.full_eval_steps, flag_name="--full-eval-steps")
        if args.full_eval_steps is not None
        else ((50, 100, 200, 350, 500) if fl else (50, 100, 200, 300, 400))
    )
    pre_choices = _parse_int_csv(args.prehistory_choices, flag_name="--prehistory-choices", allow_zero=True) or (32, 48, 64)

    return M7TrainConfig(
        size=str(_pick(args.size, "flagship", "pilot", flagship=fl)),
        base_ckpt=args.base_ckpt,
        freeze_base=bool(args.freeze_base),
        unfreeze_base_after=args.unfreeze_base_after,
        temp_window=int(args.temp_window),
        max_lag=int(args.max_lag),
        out_dir=str(args.out_dir),
        seed=int(args.seed),
        device=str(args.device),
        bf16=bool(args.bf16),
        grad_ckpt=bool(args.grad_ckpt),
        grad_ckpt_min_nodes=int(args.grad_ckpt_min_nodes),
        iters=int(_pick(args.iters, 500, 400, flagship=fl)),
        batch_units=int(_pick(args.batch_units, 16, 12, flagship=fl)),
        max_units_24=int(args.max_units_24),
        max_units_48=int(args.max_units_48),
        max_units_stitch=int(args.max_units_stitch),
        max_units_mech=int(args.max_units_mech),
        max_units_comp=int(args.max_units_comp),
        max_units_mother=int(args.max_units_mother),
        groups=int(args.groups),
        prehistory_choices=pre_choices,
        episode_steps=int(args.episode_steps),
        gamma=float(args.gamma),
        base_adv_mode=str(args.base_adv_mode),  # type: ignore[arg-type]
        base_adv_blend=float(args.base_adv_blend),
        min_explore_std=float(args.min_explore_std),
        max_explore_std=float(args.max_explore_std),
        ppo_epochs=int(args.ppo_epochs),
        clip_eps=float(args.clip_eps),
        update_micro_batch=int(args.update_micro_batch),
        update_micro_batch_24=int(args.update_micro_batch_24),
        update_micro_batch_48=int(args.update_micro_batch_48),
        kl_base_coef=float(args.kl_base_coef),
        kl_quiet_mult=float(args.kl_quiet_mult),
        kl_outer_pi_mult=float(args.kl_outer_pi_mult),
        res_l2_coef=float(args.res_l2_coef),
        rail_coef=float(args.rail_coef),
        rail_thresh=float(args.rail_thresh),
        ent_coef=float(args.ent_coef),
        opt_type=str(args.opt_type),  # type: ignore[arg-type]
        lr=float(args.lr),
        lr_min_ratio=float(args.lr_min_ratio),
        lr_warmup_steps=int(args.lr_warmup_steps),
        muon_lr_mult=float(args.muon_lr_mult),
        base_lr_mult=float(args.base_lr_mult),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        ema_tau=float(args.ema_tau),
        frac_wired=float(args.frac_wired),
        frac_stitch=float(args.frac_stitch),
        frac_siso=float(args.frac_siso),
        frac_blind=float(args.frac_blind),
        frac_retention=float(args.frac_retention),
        use_mother_graph=bool(args.use_mother_graph),
        gauge_invariance_aug=bool(args.gauge_invariance_aug),
        gauge_aug_prob=float(args.gauge_aug_prob),
        guard_mode=str(args.guard_mode),  # type: ignore[arg-type]
        eval_step0=bool(args.eval_step0),
        eval_every=int(args.eval_every),
        eval_steps=int(args.eval_steps),
        eval_n_scale=float(args.eval_n_scale),
        eval_suites=suites or DEV_DIAG_SUITE_ORDER,
        full_eval_steps=full_steps,
        full_eval_horizon=int(args.full_eval_horizon),
        full_eval_n_scale=float(args.full_eval_n_scale),
        save_every=int(args.save_every),
        env_workers=int(_pick(args.env_workers, 4, 4, flagship=fl)),
        env_prefetch=int(args.env_prefetch),
        resume=args.resume,
        stop_after=args.stop_after,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = M7Trainer(build_m7_train_config_from_args(args)).train()
    print(
        f"[m7] done: {summary['model_name']} step={summary['completed_step']} "
        f"best_screen={summary['best_screen_score']}@{summary['best_screen_step']} "
        f"best_full720={summary['best_full720_score']}@{summary['best_full720_step']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
