#!/usr/bin/env python3
"""Clean CLI for Two-Phase AIO M.6 Training:
  Phase 1 (Causal Oracle + Edge Physics Aux Heads + Smooth DAgger + MuonAdamW)
  -> Phase 2 (100% Teacher-Free, 100% Aux-Free Black-Box Cloned-Fork-Tree RLOO)

Example (Blackwell G4 flagship `AIO M.6.250M`, 250.12M params):
  python scripts/train_m6.py --m6-flagship --out runs/m6_flagship250m_s6001 --seed 6001 --device cuda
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
from aio.m6.model import M6_SIZES, VALID_EDGE_PIPE_MODES, VALID_OBS_VERSIONS
from aio.m6.trainer import M6TrainConfig, M6Trainer, parse_handover_prior_mix
from aio.m7.deep_policy import M7_DEEP_SIZES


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
    ap = argparse.ArgumentParser(description="AIO M.6 Clean Two-Phase Trainer CLI")
    ap.add_argument(
        "--m6-flagship", action="store_true", default=False,
        help="Blackwell G4 flagship preset (size=flagship ~250M, p1=500 lr=1.5e-4 muon=2.0 route=3.0 aux=0.20 ring=12, p2=160 lr=2e-5, bs=64, mb=16/8/4, grad_ckpt=True, eval=25, full=50,120,200,350,500,580,660, p2_prefix=0,32,64,128, bf16, workers=4, resume=AUTO)",
    )
    ap.add_argument("--stage", type=str, default="all", choices=("all", "phase1", "phase2"))
    ap.add_argument(
        "--arch", type=str, default="m6", choices=("m6", "m7_deep"),
        help="Policy architecture ('m6' default legacy M6Policy; 'm7_deep' clean-slate M7DeepPolicy)",
    )
    ap.add_argument("--size", type=str, default=None, choices=tuple(M6_SIZES.keys()))
    ap.add_argument(
        "--m7-preset", type=str, default=None, choices=tuple(M7_DEEP_SIZES.keys()),
        help="M7DeepPolicy size preset when --arch m7_deep (choices: small, base, medium, lean, deep; default: deep)",
    )
    ap.add_argument(
        "--max-lag", type=int, default=128,
        help="Maximum causal lag for edge memory bins (default 128; >128 extends gapless bins beyond 128, e.g. 192)",
    )
    ap.add_argument(
        "--temp-window", type=int, default=128,
        help="Sliding causal temporal attention KV window length (default 128)",
    )
    ap.add_argument(
        "--box-v2-linear", type=float, default=None,
        help="Optional override for M7DeepConfig box_v2 linear slope (default 0.04; e.g. 0.12)",
    )
    ap.add_argument(
        "--box-v2-cubic", type=float, default=None,
        help="Optional override for M7DeepConfig box_v2 cubic coeff (defaults to 0.50 - box_v2_linear when linear is set)",
    )
    ap.add_argument(
        "--selective-graph", action=argparse.BooleanOptionalAction, default=None,
        help="Enable AIO M.6.1 selective null-slot cross-loop edge aggregation and SDPA zero-value sink key (default: False for m6, True for m7_deep)",
    )
    ap.add_argument(
        "--obs-version", type=str, default=None, choices=VALID_OBS_VERSIONS,
        help="Public feature extractor version ('m2_legacy' 16-D MV, 'clean_v2' 20-D MV, or 'clean_v3' 20-D MV w/ outer_pi_sp SP readback; default: m2_legacy for m6, clean_v2 for m7_deep)",
    )
    ap.add_argument(
        "--action-space", type=str, default=None, choices=("slew_v1", "box_v2"),
        help="Policy action parameterization ('slew_v1' slew units or 'box_v2' physical box-fraction cubic; default: slew_v1 for m6, box_v2 for m7_deep)",
    )
    ap.add_argument(
        "--edge-gate-mode", type=str, default=None, choices=("sigmoid_sq", "softmax_sink"),
        help="Selective edge gate mode ('sigmoid_sq' or scale-invariant 'softmax_sink'; default: sigmoid_sq for m6, softmax_sink for m7_deep)",
    )
    ap.add_argument(
        "--edge-prior-mode", type=str, default=None, choices=("soft_or", "additive"),
        help="Prior logit mode for softmax_sink ('soft_or' saturating floor or legacy 'additive'; default: soft_or for softmax_sink)",
    )
    ap.add_argument(
        "--edge-log-n-margin", action=argparse.BooleanOptionalAction, default=False,
        help="Enable M.6.3 learned-null log(N) margin selective edge BCE + softmax_sink NLL loss",
    )
    ap.add_argument(
        "--edge-log-n-margin-coef", type=float, default=1.0,
        help="Weight on softmax_sink log(N)-margin positive-set NLL term when --edge-log-n-margin is enabled",
    )
    ap.add_argument(
        "--edge-phys-log-n", action=argparse.BooleanOptionalAction, default=None,
        help="Enable M.6.3 M3 fix: count physical active nodes (w_all.sum()) instead of dual slots in log_n (default: False for m6, True for m7_deep)",
    )
    ap.add_argument(
        "--compact-ms", "--use-compact-ms", dest="compact_ms", action=argparse.BooleanOptionalAction, default=None,
        help="Enable PR #756 zero-sync compact Ms=M fast-path on known-sign batches/episodes (default: True)",
    )
    ap.add_argument(
        "--single-slot-mv", action=argparse.BooleanOptionalAction, default=False,
        help="Opt-in Single-Slot MV mode (1 write-point = 1 MV slot, Ms == M always, zero dual_mv 2x expansion; default: False=100%% legacy parity)",
    )
    ap.add_argument(
        "--shape-bucketing", action=argparse.BooleanOptionalAction, default=None,
        help="Enable PR #776 static 9-bucket shape padding in Phase 1 rollouts & updates (zero recompiles across N=2..48)",
    )
    ap.add_argument(
        "--cuda-graph-rollout", action=argparse.BooleanOptionalAction, default=None,
        help="Enable PR #777 CUDAGraphM6Stepper + ZeroSyncAIOM2Stepper + PreallocatedRolloutFrameBuffer in Phase 1 rollouts",
    )
    ap.add_argument(
        "--b3-fastpath", action=argparse.BooleanOptionalAction, default=None,
        help="Enable PR #778 Best-of-3 1x shared prehistory + sparse 2B+K Oracle compaction + cached WCL-Oracle QP fast-path",
    )
    ap.add_argument(
        "--b3-allow-cold-dual-oracle", action=argparse.BooleanOptionalAction, default=False,
        help="Opt-in Phase-1 Best-of-3 strictly causal commissioning probe + post-excitation WCL-Oracle supervision on non-quiet cold-start dual_mv/blind units (default False=100%% legacy parity; NEVER enabled on quiet plants)",
    )
    ap.add_argument(
        "--b3-strict-cascade-visibility", action=argparse.BooleanOptionalAction, default=False,
        help="Opt-in Phase-1 Best-of-3 strict cascade (outer_pi_sp) visibility guard: exclude privileged WCL-Oracle on outer_pi_sp units with uncertified direction (dir_known==0) or inactive/unconfirmed write auth so only public policies compete (default False=100%% legacy parity)",
    )
    ap.add_argument(
        "--g4-roofline-fastpath", action="store_true", default=False,
        help="Blackwell G4 Roof-Line preset enabling --shape-bucketing --cuda-graph-rollout --b3-fastpath --compile --compact-ms (explicit --no-* overrides respected)",
    )
    ap.add_argument(
        "--use-latent-coord-v2", action=argparse.BooleanOptionalAction, default=False,
        help="Enable M.6.4 zero-init warm-startable latent coordination v2 (CascadedMSVelocityEMA, TwoHopSharedNeighborBias, MidEdgeRefiner, TwoIterLatentReadout)",
    )
    ap.add_argument(
        "--edge-pipe-mode", type=str, default="gapless", choices=VALID_EDGE_PIPE_MODES,
        help="Edge memory / in-flight pipe architecture ('gapless' default, 'bicausal_bridge' zero-init warm-start residual, or 'bicausal' clean-slate BiCausalNormEdgePipe)",
    )
    ap.add_argument("--out", "--out-dir", dest="out_dir", type=str, default="runs/m6")
    ap.add_argument("--seed", type=int, default=6001)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--compile", dest="compile_model", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument(
        "--grad-ckpt-auto", action="store_true", default=False,
        help="Auto-select grad checkpointing per batch (`grad_ckpt=None`): enable when `C + Ms >= --grad-ckpt-min-nodes` (`Ms=M` compact, `2*M` dual) or activation cost exceeds `--update-mem-budget-units-nogc`",
    )
    ap.add_argument(
        "--grad-ckpt-min-nodes", type=int, default=48,
        help="Active node threshold `C + Ms` for auto grad checkpointing when `--grad-ckpt-auto` is enabled (default: 48)",
    )
    ap.add_argument("--init-from", type=str, default=None)
    ap.add_argument("--resume", nargs="?", const="AUTO", default=None)
    ap.add_argument("--stop-after", type=int, default=None)

    # Phase 1
    ap.add_argument("--phase1-teacher", type=str, default="oracle", choices=("oracle", "omniplan", "priv_teacher"))
    ap.add_argument("--phase1-teacher-ckpt", type=str, default=None)
    ap.add_argument("--phase1-readout-lr-mult", type=float, default=0.5)
    ap.add_argument("--phase1-p-stu-max", type=float, default=0.60)
    ap.add_argument("--phase1-p-stu-ramp", type=int, default=70)
    ap.add_argument("--phase1-quiet-weight", type=float, default=1.5)
    ap.add_argument(
        "--phase1-dual-rollout", action=argparse.BooleanOptionalAction, default=False,
        help="Enable outcome-verified closed-loop dual-rollout winner-guided Phase 1 training",
    )
    ap.add_argument("--phase1-dual-w-min", type=float, default=0.15)
    ap.add_argument("--phase1-dual-w-max", type=float, default=3.0)
    ap.add_argument("--phase1-dual-self-anchor", type=float, default=0.15)
    ap.add_argument("--phase1-dual-dagger-mult", type=float, default=0.50)
    ap.add_argument(
        "--phase1-best-of-3", action=argparse.BooleanOptionalAction, default=False,
        help="Enable M.6.3 outcome-verified Best-of-3 CRN Phase 1 training: argmin(Student, OmniPlan, Damped-WCL-Oracle)",
    )
    ap.add_argument(
        "--phase1-best-of-3-ora-margin", type=float, default=0.02,
        help="Relative cost improvement margin required for Damped-WCL-Oracle to beat min(Student, OmniPlan)",
    )
    ap.add_argument(
        "--phase1-best-of-3-damping", type=float, default=0.85,
        help="Gentle command damping multiplier in (0, 1] applied to Damped-WCL-Oracle actions in Best-of-3 CRN",
    )
    ap.add_argument(
        "--phase1-frozen-ref-ckpt", type=str, default=None,
        help="Optional path to a frozen deploy M6Policy reference sharing the Best-of-3 Branch-1 teacher seat (zero 4th branch)",
    )
    ap.add_argument(
        "--phase1-frozen-ref-prob", type=float, default=0.0,
        help="Probability in [0, 1] per Best-of-3 step of assigning Branch 1 to --phase1-frozen-ref-ckpt instead of OmniPlan",
    )
    ap.add_argument(
        "--phase1-b3-balanced", action=argparse.BooleanOptionalAction, default=False,
        help="Eliminate squared unit_w x regret_score domain starvation in Best-of-3/dual updates (uniform ring sampling + unit_w-normalized am_denom)",
    )
    ap.add_argument(
        "--b3-profile", type=str, default="legacy", choices=("legacy", "day1_wired_rich"),
        help="Phase 1 ticket/wiring curriculum profile ('legacy' default 100%% parity; 'day1_wired_rich' Day-1 mixed-wiring + short-lag-majority with full slow/RHP/fast+slow preservation & natural warm history)",
    )
    ap.add_argument(
        "--matched-wiring-swap-prob", type=float, default=0.0,
        help="Probability in [0, 1] of compiling wired linear Day-1 batches as same-plant matched (direct, outer_pi_sp, mixed) triplets under identical batch budget",
    )
    ap.add_argument(
        "--b3-all-trip-survival-tiebreak", action=argparse.BooleanOptionalAction, default=False,
        help="When all 3 Best-of-3 branches trip, supervise on the healthy pre-crash prefix of a meaningfully longer-surviving eligible branch",
    )
    ap.add_argument("--b3-survival-margin-steps", type=int, default=16)
    ap.add_argument("--b3-survival-min-steps", type=int, default=32)
    ap.add_argument("--b3-survival-crash-tail-steps", type=int, default=16)
    ap.add_argument("--b3-survival-weight-cap", type=float, default=0.25)
    ap.add_argument(
        "--warm-history-mode", type=str, default="auto", choices=("auto", "legacy", "natural_rich"),
        help="Pre-handover warm-history excitation generator ('auto' -> natural_rich for day1_wired_rich else legacy; 'natural_rich' enables hflash.warm_history.WarmHistoryGenerator with zero quiet contamination)",
    )
    ap.add_argument(
        "--phase1-event-timing-aug-prob", type=float, default=0.0,
        help="Probability per hflash_linear unit of decoupling regime-switch timing into early-post-handover, late-post-steady, or extended-calm buckets",
    )
    ap.add_argument(
        "--handover-curriculum", action=argparse.BooleanOptionalAction, default=False,
        help="Enable M.6.3 generalized 5-mode independent partial-prior & continuous-scale (N=2..48) handover curriculum",
    )
    ap.add_argument(
        "--handover-prior-mix", type=str, default=None,
        help="Optional mode:weight CSV or JSON override for handover curriculum prior mix (full,sign_only,pair_only,partial_both,none)",
    )
    ap.add_argument(
        "--handover-continuous-scale-prob", type=float, default=0.35,
        help="Probability of sampling a continuous mixed-scale N=2..48 pack when --handover-curriculum is enabled",
    )
    ap.add_argument(
        "--handover-max-loops", type=int, default=48,
        help="Maximum loop/CV count N for continuous mixed-scale packs under --handover-curriculum",
    )
    ap.add_argument("--rma-align-coef", type=float, default=0.0)
    ap.add_argument("--phase1-iters", type=int, default=None)
    ap.add_argument("--phase1-lr", type=float, default=None)
    ap.add_argument("--muon-lr-mult", type=float, default=None)
    ap.add_argument("--routing-lr-mult", type=float, default=None)
    ap.add_argument("--lr-warmup-steps", type=int, default=10)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-tau", type=float, default=0.015)
    ap.add_argument("--phase1-batch-size", type=int, default=None)
    ap.add_argument("--max-batch-24", type=int, default=32)
    ap.add_argument("--max-batch-48", type=int, default=16)
    ap.add_argument("--max-batch-mech", type=int, default=32)
    ap.add_argument("--max-batch-mech-heavy", type=int, default=16)
    ap.add_argument("--max-batch-comp", type=int, default=24)
    ap.add_argument("--max-batch-mother", type=int, default=16)
    ap.add_argument("--episode-steps", type=int, default=192)
    ap.add_argument(
        "--phase1-long-horizon-every", type=int, default=0,
        help="Run continuous multi-segment Truncated-BPTT long-horizon rollouts every K Phase-1 steps (0 disables=100%% legacy parity; e.g. 4)",
    )
    ap.add_argument(
        "--phase1-long-horizon-segments", type=int, default=2,
        help="Number of continuous episode_steps segments per Phase-1 long-horizon rollout (default 2 -> 2*192=384 ticks)",
    )
    ap.add_argument(
        "--phase1-long-horizon-batch-scale", type=float, default=0.5,
        help="Batch size multiplier in (0, 1] on Phase-1 long-horizon steps to keep control ticks/step ~constant (default 0.5)",
    )
    ap.add_argument("--max-prehistory", type=int, default=None)
    ap.add_argument("--updates-per-iter", type=int, default=6)
    ap.add_argument("--update-micro-batch", type=int, default=16)
    ap.add_argument("--update-micro-batch-24", type=int, default=8)
    ap.add_argument("--update-micro-batch-48", type=int, default=4)
    ap.add_argument(
        "--update-mem-budget-units", type=float, default=145000.0,
        help="Activation memory budget (flagship-scaled units) for micro-batch sizing when grad_ckpt=True (0 disables; default: 145000)",
    )
    ap.add_argument(
        "--update-mem-budget-units-nogc", type=float, default=60000.0,
        help="Activation memory budget (flagship-scaled units) for micro-batch sizing and `--grad-ckpt-auto` threshold when grad_ckpt=False (0 disables; default: 60000)",
    )
    ap.add_argument("--recent-ring-size", type=int, default=12)
    ap.add_argument("--aux-coef", type=float, default=None)
    ap.add_argument(
        "--aux-coef-final", type=float, default=None,
        help="Optional Phase 1 final aux_coef for linear decay from --aux-coef (step 1) to --aux-coef-final (phase1_iters); None keeps constant --aux-coef",
    )
    ap.add_argument(
        "--aux-sprof-symlog", action=argparse.BooleanOptionalAction, default=True,
        help="Apply odd-symmetric symlog() transform to aux step-response profile targets (l_sprof) so box_v2 stroke scaling stays O(1)",
    )
    ap.add_argument("--sel-bce-coef", type=float, default=0.25, help="Selective-graph softmax_sink edge routing BCE weight (default 0.25)")
    ap.add_argument(
        "--sel-bce-coef-final", type=float, default=None,
        help="Optional Phase 1 final sel_bce_coef for linear decay from --sel-bce-coef (step 1) to --sel-bce-coef-final (phase1_iters); None keeps constant --sel-bce-coef",
    )
    ap.add_argument(
        "--grad-share-every", type=int, default=10,
        help="Measure shared policy-backbone gradient-norm decomposition (g_pi_share, g_norm_pi/aux/sel) on step 1 and every K Phase 1 steps (0 disables; default 10)",
    )
    ap.add_argument("--oracle-replan-every", type=int, default=2)
    ap.add_argument("--oracle-replan-every-stu", type=int, default=1)
    ap.add_argument("--oracle-stu-dev-tol", type=float, default=0.35)
    ap.add_argument("--oracle-horizon", type=int, default=80)
    ap.add_argument("--wired-closed-loop-aux", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--wired-closed-loop-oracle", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument(
        "--omni-wcl-outer-pi", action=argparse.BooleanOptionalAction, default=False,
        help="When phase1_teacher='omniplan', supervise outer_pi_sp ports with WCL-Oracle & untrusted Hold",
    )
    ap.add_argument(
        "--omni-wcl-whole-unit", action=argparse.BooleanOptionalAction, default=False,
        help="Whole-unit WCL routing (implies --omni-wcl-outer-pi): route ALL ports on any unit with >=1 outer_pi_sp port to WCL-Oracle",
    )
    ap.add_argument(
        "--omni-wcl-tanh-cap", type=float, default=0.35,
        help="Smooth tanh cap `cap * tanh(a / cap)` for omni_wcl actions; <= 0 disables compression (full [-1, 1] authority)",
    )
    ap.add_argument("--use-work-order", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-mother-graph", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--include-siso", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--gauge-invariance-aug", action=argparse.BooleanOptionalAction, default=False,
        help="Enable training-only representation-invariance gauge augmentation (cv_band & mv_slew_nom scaling; #591 #104)",
    )
    ap.add_argument("--gauge-aug-prob", type=float, default=0.35)
    ap.add_argument("--paired-recovery-prob", type=float, default=0.0)
    ap.add_argument("--paired-recovery-horizon", type=int, default=48)
    ap.add_argument("--paired-recovery-max-units", type=int, default=8)
    ap.add_argument("--paired-recovery-diff-coef", type=float, default=0.50)
    ap.add_argument("--paired-recovery-id-ticks", type=int, default=6)
    ap.add_argument("--guard-mode", type=str, default="adaptive_fast", choices=("adaptive", "adaptive_fast", "static_guarded", "fixed"))

    # Phase 2
    ap.add_argument("--phase2-algo", type=str, default="rloo", choices=("rloo", "aac"))
    ap.add_argument("--phase2-gae-lambda", type=float, default=0.95)
    ap.add_argument("--phase2-critic-lr", type=float, default=3e-4)
    ap.add_argument("--phase2-critic-coef", type=float, default=0.5)
    ap.add_argument("--phase2-critic-warmup", type=int, default=15)
    ap.add_argument("--phase2-critic-epochs", type=int, default=3)
    ap.add_argument("--phase2-critic-d", type=int, default=256)
    ap.add_argument("--phase2-critic-layers", type=int, default=3)
    ap.add_argument("--phase2-iters", type=int, default=None)
    ap.add_argument("--phase2-lr", type=float, default=None)
    ap.add_argument("--phase2-kl-coef", type=float, default=0.02)
    ap.add_argument("--phase2-ppo-clip", type=float, default=0.15)
    ap.add_argument("--phase2-ppo-epochs", type=int, default=2)
    ap.add_argument("--phase2-groups", type=int, default=4)
    ap.add_argument("--phase2-batch-units", type=int, default=16)
    ap.add_argument("--phase2-max-units-48", type=int, default=4)
    ap.add_argument("--phase2-max-units-mech", type=int, default=8)
    ap.add_argument("--phase2-horizon", type=int, default=192)
    ap.add_argument("--phase2-tail-horizon", type=int, default=0)
    ap.add_argument("--phase2-tail-choices", type=str, default=None)
    ap.add_argument("--phase2-late-fork-prob", type=float, default=0.0)
    ap.add_argument("--phase2-amp-burst-steps", type=int, default=0)
    ap.add_argument("--phase2-amp-burst-corr", type=float, default=0.0)
    ap.add_argument("--phase2-anchor-fork", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--phase2-explore-window", type=int, default=0)
    ap.add_argument("--phase2-gamma", type=float, default=0.99)
    ap.add_argument("--phase2-ent-coef", type=float, default=1e-3)
    ap.add_argument("--phase2-std-min", type=float, default=0.04)
    ap.add_argument("--phase2-std-max", type=float, default=0.15)
    ap.add_argument("--phase2-prefix-choices", type=str, default="0,32,64,128")
    ap.add_argument("--phase2-outer-pi-kl-mult", type=float, default=1.0)
    ap.add_argument("--phase2-quiet-kl-mult", type=float, default=1.0)
    ap.add_argument("--phase2-aux-coef", type=float, default=0.0)
    ap.add_argument("--phase2-teacher-anneal-from", type=float, default=0.7)
    ap.add_argument("--phase2-teacher-anneal-to", type=float, default=0.0)

    # Eval, Checkpointing & Workers
    ap.add_argument("--eval-every", type=int, default=None)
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


def build_m6_train_config_from_args(args: argparse.Namespace) -> M6TrainConfig:
    """Resolve `M6TrainConfig` applying `--m6-flagship` with any explicit CLI flag overriding."""
    fl = bool(args.m6_flagship)
    suites = tuple(s.strip() for s in str(args.eval_suites).split(",") if s.strip())
    for s in suites:
        if s not in DEV_DIAG_SUITES:
            raise ValueError(f"Unknown --eval-suites entry {s!r}; valid: {tuple(DEV_DIAG_SUITES.keys())}")
    full_steps = _parse_int_csv(args.full_eval_steps, flag_name="--full-eval-steps") if args.full_eval_steps is not None else (50, 120, 200, 350, 500, 580, 660)
    prefixes = _parse_int_csv(args.phase2_prefix_choices, flag_name="--phase2-prefix-choices", allow_zero=True) or (0, 32, 64, 128)
    tail_choices = _parse_int_csv(args.phase2_tail_choices, flag_name="--phase2-tail-choices", allow_zero=True) or None

    if bool(args.grad_ckpt_auto) and args.grad_ckpt is not None:
        raise ValueError("Cannot combine --grad-ckpt-auto with --grad-ckpt / --no-grad-ckpt")
    grad_ckpt_eff = None if bool(args.grad_ckpt_auto) else _pick(args.grad_ckpt, True, True, flagship=fl)

    g4_rf = bool(getattr(args, "g4_roofline_fastpath", False))
    shape_bucketing = bool(args.shape_bucketing) if args.shape_bucketing is not None else g4_rf
    cuda_graph_rollout = bool(args.cuda_graph_rollout) if args.cuda_graph_rollout is not None else g4_rf
    b3_fastpath = bool(args.b3_fastpath) if args.b3_fastpath is not None else g4_rf
    compile_model = bool(args.compile_model) if args.compile_model is not None else g4_rf
    compact_ms = bool(args.compact_ms) if args.compact_ms is not None else True

    arch = str(getattr(args, "arch", "m6"))
    m7_preset_raw = getattr(args, "m7_preset", None)
    if m7_preset_raw is not None:
        m7_preset = str(m7_preset_raw)
    elif args.size in M7_DEEP_SIZES:
        m7_preset = str(args.size)
    else:
        m7_preset = "deep"

    return M6TrainConfig(
        arch=arch,  # type: ignore[arg-type]
        size=str(_pick(args.size, "flagship", "flagship", flagship=fl)),
        m7_preset=m7_preset,
        max_lag=int(getattr(args, "max_lag", 128)),
        temp_window=int(getattr(args, "temp_window", 128)),
        box_v2_linear=(float(args.box_v2_linear) if getattr(args, "box_v2_linear", None) is not None else None),
        box_v2_cubic=(float(args.box_v2_cubic) if getattr(args, "box_v2_cubic", None) is not None else None),
        selective_graph=args.selective_graph,
        obs_version=args.obs_version,  # type: ignore[arg-type]
        action_space=args.action_space,  # type: ignore[arg-type]
        edge_gate_mode=args.edge_gate_mode,  # type: ignore[arg-type]
        edge_prior_mode=getattr(args, "edge_prior_mode", None),  # type: ignore[arg-type]
        use_latent_coord_v2=bool(args.use_latent_coord_v2), edge_pipe_mode=str(args.edge_pipe_mode),  # type: ignore[arg-type]
        single_slot_mv=bool(getattr(args, "single_slot_mv", False)),
        out_dir=str(args.out_dir), seed=int(args.seed),
        device=str(args.device), bf16=bool(_pick(args.bf16, True, True, flagship=fl)), compile_model=compile_model,
        grad_ckpt=grad_ckpt_eff, grad_ckpt_min_nodes=int(args.grad_ckpt_min_nodes),
        stage=str(args.stage), init_from=args.init_from,  # type: ignore[arg-type]
        phase1_teacher=str(args.phase1_teacher),  # type: ignore[arg-type]
        phase1_teacher_ckpt=args.phase1_teacher_ckpt,
        phase1_readout_lr_mult=float(args.phase1_readout_lr_mult),
        phase1_p_stu_max=float(args.phase1_p_stu_max),
        phase1_p_stu_ramp=int(args.phase1_p_stu_ramp),
        phase1_quiet_weight=float(args.phase1_quiet_weight),
        phase1_dual_rollout=bool(args.phase1_dual_rollout),
        phase1_dual_w_min=float(args.phase1_dual_w_min),
        phase1_dual_w_max=float(args.phase1_dual_w_max),
        phase1_dual_self_anchor=float(args.phase1_dual_self_anchor),
        phase1_dual_dagger_mult=float(args.phase1_dual_dagger_mult),
        phase1_best_of_3=bool(args.phase1_best_of_3),
        phase1_best_of_3_ora_margin=float(args.phase1_best_of_3_ora_margin),
        phase1_best_of_3_damping=float(args.phase1_best_of_3_damping),
        phase1_frozen_ref_ckpt=args.phase1_frozen_ref_ckpt,
        phase1_frozen_ref_prob=float(args.phase1_frozen_ref_prob),
        phase1_b3_balanced=bool(args.phase1_b3_balanced),
        b3_profile=str(getattr(args, "b3_profile", "legacy")),  # type: ignore[arg-type]
        warm_history_mode=str(getattr(args, "warm_history_mode", "auto")),  # type: ignore[arg-type]
        phase1_event_timing_aug_prob=float(args.phase1_event_timing_aug_prob),
        handover_curriculum=bool(args.handover_curriculum),
        handover_prior_mix=(
            parse_handover_prior_mix(args.handover_prior_mix)
            if (args.handover_prior_mix is not None and str(args.handover_prior_mix).strip())
            else None
        ),
        handover_continuous_scale_prob=float(args.handover_continuous_scale_prob),
        handover_max_loops=int(args.handover_max_loops),
        edge_log_n_margin=bool(args.edge_log_n_margin),
        edge_log_n_margin_coef=float(args.edge_log_n_margin_coef),
        edge_phys_log_n=args.edge_phys_log_n,
        compact_ms=compact_ms,
        shape_bucketing=shape_bucketing,
        cuda_graph_rollout=cuda_graph_rollout,
        b3_fastpath=b3_fastpath,
        b3_allow_cold_dual_oracle=bool(getattr(args, "b3_allow_cold_dual_oracle", False)),
        b3_strict_cascade_visibility=bool(getattr(args, "b3_strict_cascade_visibility", False)),
        b3_all_trip_survival_tiebreak=bool(getattr(args, "b3_all_trip_survival_tiebreak", False)),
        b3_survival_margin_steps=int(getattr(args, "b3_survival_margin_steps", 16)),
        b3_survival_min_steps=int(getattr(args, "b3_survival_min_steps", 32)),
        b3_survival_crash_tail_steps=int(getattr(args, "b3_survival_crash_tail_steps", 16)),
        b3_survival_weight_cap=float(getattr(args, "b3_survival_weight_cap", 0.25)),
        matched_wiring_swap_prob=float(getattr(args, "matched_wiring_swap_prob", 0.0)),
        rma_align_coef=float(args.rma_align_coef),
        phase1_iters=int(_pick(args.phase1_iters, 500, 500, flagship=fl)),
        phase1_lr=float(_pick(args.phase1_lr, 1.5e-4, 1.5e-4, flagship=fl)),
        muon_lr_mult=float(_pick(args.muon_lr_mult, 2.0, 2.0, flagship=fl)),
        routing_lr_mult=float(_pick(args.routing_lr_mult, 3.0, 3.0, flagship=fl)),
        lr_warmup_steps=int(args.lr_warmup_steps),
        weight_decay=float(args.weight_decay), grad_clip=float(args.grad_clip),
        ema_tau=float(args.ema_tau), phase1_batch_size=int(_pick(args.phase1_batch_size, 64, 64, flagship=fl)),
        max_batch_24=int(args.max_batch_24), max_batch_48=int(args.max_batch_48), max_batch_mech=int(args.max_batch_mech),
        max_batch_mech_heavy=int(args.max_batch_mech_heavy), max_batch_comp=int(args.max_batch_comp),
        max_batch_mother=int(args.max_batch_mother), episode_steps=int(args.episode_steps),
        phase1_long_horizon_every=int(getattr(args, "phase1_long_horizon_every", 0)),
        phase1_long_horizon_segments=int(getattr(args, "phase1_long_horizon_segments", 2)),
        phase1_long_horizon_batch_scale=float(getattr(args, "phase1_long_horizon_batch_scale", 0.5)),
        max_prehistory=(
            int(args.max_prehistory)
            if args.max_prehistory is not None
            else (128 if str(getattr(args, "b3_profile", "legacy")) == "day1_wired_rich" else 96)
        ),
        updates_per_iter=int(args.updates_per_iter),
        update_micro_batch=int(args.update_micro_batch), update_micro_batch_24=int(args.update_micro_batch_24),
        update_micro_batch_48=int(args.update_micro_batch_48),
        update_mem_budget_units=float(args.update_mem_budget_units),
        update_mem_budget_units_nogc=float(args.update_mem_budget_units_nogc),
        recent_ring_size=int(args.recent_ring_size),
        aux_coef=float(_pick(args.aux_coef, 0.20, 0.20, flagship=fl)),
        aux_coef_final=(float(args.aux_coef_final) if getattr(args, "aux_coef_final", None) is not None else None),
        aux_sprof_symlog=bool(getattr(args, "aux_sprof_symlog", True)),
        sel_bce_coef=float(args.sel_bce_coef),
        sel_bce_coef_final=(float(args.sel_bce_coef_final) if getattr(args, "sel_bce_coef_final", None) is not None else None),
        grad_share_every=int(getattr(args, "grad_share_every", 10)),
        oracle_replan_every=int(args.oracle_replan_every),
        oracle_replan_every_stu=int(args.oracle_replan_every_stu), oracle_stu_dev_tol=float(args.oracle_stu_dev_tol),
        oracle_horizon=int(args.oracle_horizon), wired_closed_loop_aux=bool(args.wired_closed_loop_aux),
        wired_closed_loop_oracle=bool(args.wired_closed_loop_oracle),
        omni_wcl_outer_pi=bool(args.omni_wcl_outer_pi),
        omni_wcl_whole_unit=bool(args.omni_wcl_whole_unit),
        omni_wcl_tanh_cap=float(args.omni_wcl_tanh_cap),
        use_work_order=bool(args.use_work_order),
        use_mother_graph=bool(args.use_mother_graph), include_siso=bool(args.include_siso),
        gauge_invariance_aug=bool(args.gauge_invariance_aug), gauge_aug_prob=float(args.gauge_aug_prob),
        paired_recovery_prob=float(args.paired_recovery_prob),
        paired_recovery_horizon=int(args.paired_recovery_horizon),
        paired_recovery_max_units=int(args.paired_recovery_max_units),
        paired_recovery_diff_coef=float(args.paired_recovery_diff_coef),
        paired_recovery_id_ticks=int(args.paired_recovery_id_ticks),
        guard_mode=str(args.guard_mode),  # type: ignore[arg-type]
        phase2_algo=str(args.phase2_algo),  # type: ignore[arg-type]
        phase2_gae_lambda=float(args.phase2_gae_lambda),
        phase2_critic_lr=float(args.phase2_critic_lr),
        phase2_critic_coef=float(args.phase2_critic_coef),
        phase2_critic_warmup=int(args.phase2_critic_warmup),
        phase2_critic_epochs=int(args.phase2_critic_epochs),
        phase2_critic_d=int(args.phase2_critic_d),
        phase2_critic_layers=int(args.phase2_critic_layers),
        phase2_iters=int(_pick(args.phase2_iters, 160, 160, flagship=fl)),
        phase2_lr=float(_pick(args.phase2_lr, 2e-5, 2e-5, flagship=fl)),
        phase2_kl_coef=float(args.phase2_kl_coef), phase2_ppo_clip=float(args.phase2_ppo_clip),
        phase2_ppo_epochs=int(args.phase2_ppo_epochs), phase2_groups=int(args.phase2_groups),
        phase2_batch_units=int(args.phase2_batch_units), phase2_max_units_48=int(args.phase2_max_units_48),
        phase2_max_units_mech=int(args.phase2_max_units_mech), phase2_horizon=int(args.phase2_horizon),
        phase2_tail_horizon=int(args.phase2_tail_horizon), phase2_tail_choices=tail_choices,
        phase2_late_fork_prob=float(args.phase2_late_fork_prob),
        phase2_amp_burst_steps=int(args.phase2_amp_burst_steps), phase2_amp_burst_corr=float(args.phase2_amp_burst_corr),
        phase2_anchor_fork=bool(args.phase2_anchor_fork), phase2_explore_window=int(args.phase2_explore_window),
        phase2_gamma=float(args.phase2_gamma), phase2_ent_coef=float(args.phase2_ent_coef),
        phase2_std_min=float(args.phase2_std_min), phase2_std_max=float(args.phase2_std_max),
        phase2_prefix_choices=prefixes, phase2_outer_pi_kl_mult=float(args.phase2_outer_pi_kl_mult),
        phase2_quiet_kl_mult=float(args.phase2_quiet_kl_mult),
        phase2_aux_coef=float(args.phase2_aux_coef),
        phase2_teacher_anneal_from=float(args.phase2_teacher_anneal_from),
        phase2_teacher_anneal_to=float(args.phase2_teacher_anneal_to),
        eval_every=int(_pick(args.eval_every, 25, 25, flagship=fl)),
        eval_steps=int(args.eval_steps), eval_n_scale=float(args.eval_n_scale), eval_suites=suites or DEV_DIAG_SUITE_ORDER,
        full_eval_steps=full_steps, full_eval_horizon=int(args.full_eval_horizon),
        full_eval_n_scale=float(args.full_eval_n_scale), save_every=int(args.save_every),
        env_workers=int(_pick(args.env_workers, 4, 4, flagship=fl)), env_prefetch=int(args.env_prefetch),
        resume=_pick(args.resume, "AUTO", "AUTO", flagship=fl), stop_after=args.stop_after,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = M6Trainer(build_m6_train_config_from_args(args)).train()
    print(
        f"[m6] done: step={summary['completed_step']} phase={summary['phase']} "
        f"best_screen={summary['best_screen_score']}@{summary['best_screen_step']} "
        f"best_full720={summary['best_full720_score']}@{summary['best_full720_step']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
