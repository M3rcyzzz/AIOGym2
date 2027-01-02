"""W44 Verification Suite: 30M-50M Pure-Policy M7Deep-Medium, Phase 1 Coef Decay & Shared-Backbone Grad-Share.

Verifies:
  1. Tensor-Core-optimal `M7DeepConfig.from_preset("medium")`:
     - dims `(d_ch=512, d_edge=128, n_layers=10, n_heads=8, d_ff=1152)` (`head_dim=64, H_kv=2, n_temp=5`)
     - exact param count in `[30M, 50M]` (`37,966,635` = `37.97M`, `AIO M.7.38M.Deep`)
     - `forward_seq` vs step-by-step `step()` parity (`< 1e-4` FP32) on both compact and dual slots
     - deploy checkpoint save/load roundtrip via both `save_m7_deep_checkpoint` and `save_deploy_checkpoint`
     - CLI/config acceptance in `train_m6.py`, `M6TrainConfig`, and `RLOOV2TrainConfig`
  2. Phase 1 `_phase1_scheduled_coef` boundary, `final=None` legacy parity, and monotonicity, plus
     config/CLI validation for `--aux-coef-final`, `--sel-bce-coef-final`, and `--grad-share-every`.
  3. Exact shared-backbone gradient-norm decomposition (`g_norm_pi`, `g_norm_aux`, `g_norm_sel`, `g_pi_share`)
     on a real mini Phase 1 `M7Deep` update:
     - exact numerical match (`rel_err < 1e-4`) against standalone per-term `backward()` over `policy.parameters()`
       ONLY (strictly excluding `aux_heads` parameters!),
     - bit-identical policy gradients & post-step weights vs `grad_share_every=0` for both `grad_ckpt=False`
       and `grad_ckpt=True`,
     - lowering `aux_coef` & `sel_bce_coef` directly raises measured `g_pi_share` cleanly above `0.85`
       (and to `~1.0` when `aux_coef=0, sel_bce_coef=0`),
     - end-to-end `M6Trainer.train()` logs `aux_coef_now`, `sel_bce_coef_now`, `g_norm_pi`, `g_norm_aux`,
       `g_norm_sel`, `g_pi_share` in `metrics.jsonl` and prints `gpi=...%` on cadence steps.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

import hflash
from aio.m6.controller import load_m6_or_m7_deep_checkpoint
from aio.m6.curriculum_defs import SearchTicket
from aio.m6.model import (
    compute_aux_physics_loss,
    compute_selective_edge_bce_loss,
    save_deploy_checkpoint,
)
from aio.m6.rloo_v2_trainer import RLOOV2TrainConfig
from aio.m6.trainer import (
    BLIND_WEIGHT,
    M6TrainConfig,
    M6Trainer,
    _SEQ_KEYS,
    _phase1_scheduled_coef,
)
from aio.m7.deep_policy import (
    M7_DEEP_SIZES,
    M7DeepConfig,
    M7DeepPolicy,
    load_m7_deep_checkpoint,
    m7_deep_model_name,
    m7_deep_param_count,
    save_m7_deep_checkpoint,
)
from scripts.train_m6 import build_arg_parser, build_m6_train_config_from_args


def _mini_linear_ticket(iter_idx: int, *, batch_size: int = 2, pre: int = 2) -> SearchTicket:
    return SearchTicket(
        iter_idx=int(iter_idx),
        domain="hflash_linear",
        domain_draw_idx=int(iter_idx),
        family="standard_v2",
        shape="3x2",
        dims=(3, 2, 0, 0),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode="full",
        prehistory_steps=int(pre),
        prehistory_mode="pi",
        quiet=False,
        use_work_order=False,
        batch_size=int(batch_size),
        env_seed=44001 + int(iter_idx) * 29,
        wo_seed=44101 + int(iter_idx) * 31,
        search_seed=44201 + int(iter_idx) * 37,
    )


def _build_mini_linear_batch(
    ticket: SearchTicket, *, steps: int = 8, device: str | torch.device = "cpu"
) -> tuple[Any, Any, dict[str, Any]]:
    assert ticket.dims is not None
    c, m, _, _ = ticket.dims
    batch = hflash.build(
        int(ticket.batch_size),
        dims=(int(c), int(m), 0, 0),
        family=str(ticket.family),
        seed=int(ticket.env_seed),
        device=device,
        dtype=torch.float32,
        quiet=bool(ticket.quiet),
        permute_slots=True,
    )
    state = hflash.reset(batch, calm=bool(ticket.quiet))
    if not bool(ticket.quiet):
        g = torch.Generator(device="cpu").manual_seed(int(ticket.env_seed) ^ 0x1357)
        shift = (0.35 + 0.15 * torch.rand((batch.n, batch.ncv), generator=g)).to(
            device=state.yt.device, dtype=state.yt.dtype
        )
        state.yt = state.yt + shift
        state.y = state.y + shift
    return batch, state, {"family": str(ticket.family)}


def _make_mini_m7_trainer(
    out_dir: Path,
    *,
    aux_coef: float = 0.20,
    aux_coef_final: float | None = None,
    sel_bce_coef: float = 0.25,
    sel_bce_coef_final: float | None = None,
    grad_share_every: int = 1,
    grad_ckpt: bool = False,
    phase1_iters: int = 4,
    updates_per_iter: int = 1,
    batch_size: int = 2,
    micro_batch: int = 2,
    seed: int = 4401,
) -> M6Trainer:
    cfg = M6TrainConfig(
        arch="m7_deep",
        m7_preset="small",
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        out_dir=str(out_dir),
        seed=int(seed),
        device="cpu",
        bf16=False,
        compile_model=False,
        grad_ckpt=bool(grad_ckpt),
        stage="phase1",
        phase1_teacher="oracle",
        phase1_iters=int(phase1_iters),
        phase1_batch_size=int(batch_size),
        episode_steps=8,
        max_prehistory=2,
        updates_per_iter=int(updates_per_iter),
        update_micro_batch=int(micro_batch),
        update_mem_budget_units=0.0,
        aux_coef=float(aux_coef),
        aux_coef_final=aux_coef_final,
        sel_bce_coef=float(sel_bce_coef),
        sel_bce_coef_final=sel_bce_coef_final,
        grad_share_every=int(grad_share_every),
        eval_every=0,
        full_eval_steps=(),
        save_every=0,
        env_workers=0,
        resume=None,
        use_work_order=False,
        use_mother_graph=False,
    )
    return M6Trainer(
        cfg,
        ticket_sampler=lambda i, c: _mini_linear_ticket(i, batch_size=int(c.batch_size), pre=2),
        batch_builder=_build_mini_linear_batch,
    )


# ==============================================================================
# 1. M7Deep-Medium Preset (30M-50M): Geometry, Parity & Deploy Roundtrip
# ==============================================================================
def test_m7_deep_medium_preset_params_parity_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    assert "medium" in M7_DEEP_SIZES
    assert M7_DEEP_SIZES["medium"] == (512, 128, 10, 8, 1152)

    cfg = M7DeepConfig.from_preset("medium")
    assert (cfg.d_ch, cfg.d_edge, cfg.n_layers, cfg.n_heads, cfg.d_ff) == (512, 128, 10, 8, 1152)
    assert cfg.head_dim == 64
    assert cfg.n_kv_heads == 2
    assert cfg.n_temp_layers == 5

    torch.manual_seed(4400)
    pol = M7DeepPolicy(cfg).eval()
    n_params = m7_deep_param_count(pol)
    assert n_params == m7_deep_param_count(cfg) == 37_966_635
    assert 30_000_000 <= n_params <= 50_000_000, f"medium params {n_params:,} outside [30M, 50M]"
    assert m7_deep_model_name(pol) == "AIO M.7.38M.Deep"

    # forward_seq == step-by-step step() parity on both compact_ms=True and compact_ms=False
    B, T, C, M = 1, 4, 2, 2
    g = torch.Generator().manual_seed(4402)
    cv_f = torch.randn(B, T, C, cfg.cf_dim, generator=g)
    mv_f = torch.randn(B, T, M, cfg.mf_dim, generator=g)
    pair_pr = torch.zeros(B, T, C, M, 3)
    pair_pr[..., 0] = torch.randn(B, T, C, M, generator=g) * 0.5
    pair_pr[..., 2] = 1.0
    cm = torch.ones(B, T, C)
    mm = torch.ones(B, T, M)
    ss = torch.ones(B, T, M)

    with torch.no_grad():
        for compact_ms, is_dual in ((True, False), (False, True)):
            dm = torch.full((B, T, M), is_dual, dtype=torch.bool)
            out_seq = pol.forward_seq(
                cv_f, mv_f, pair_pr, cm, mm, ss, dm, state=None, compact_ms=compact_ms
            )
            st = None
            step_a_list = []
            step_mu_list = []
            for t in range(T):
                out_t = pol.step(
                    cv_f[:, t], mv_f[:, t], pair_pr[:, t], cm[:, t], mm[:, t], ss[:, t], dm[:, t],
                    state=st, inplace_state=False, compact_ms=compact_ms,
                )
                st = out_t["state"]
                step_a_list.append(out_t["a_can"])
                step_mu_list.append(out_t["mu_phys"])
            step_a = torch.stack(step_a_list, dim=1)
            step_mu = torch.stack(step_mu_list, dim=1)
            diff_a = float((out_seq["a_can"] - step_a).abs().max().item())
            diff_mu = float((out_seq["mu_phys"] - step_mu).abs().max().item())
            assert diff_a < 1e-4, f"compact_ms={compact_ms}: a_can seq vs step max diff={diff_a:.3e}"
            assert diff_mu < 1e-4, f"compact_ms={compact_ms}: mu_phys seq vs step max diff={diff_mu:.3e}"

        # Deploy checkpoint save/load roundtrip via both M7Deep and generic M6/M7 loader
        ckpt1 = tmp_path / "m7_medium_direct.pt"
        ckpt2 = tmp_path / "m7_medium_deploy.pt"
        save_m7_deep_checkpoint(pol, ckpt1, checkpoint_step=7)
        save_deploy_checkpoint(pol, ckpt2, checkpoint_step=7)

        pol_l1, meta1 = load_m7_deep_checkpoint(ckpt1, device="cpu")
        pol_l2, meta2 = load_m6_or_m7_deep_checkpoint(ckpt2, device="cpu")
        assert isinstance(pol_l1, M7DeepPolicy) and isinstance(pol_l2, M7DeepPolicy)
        assert meta1["params"] == n_params and meta2["params"] == n_params
        assert pol_l1.cfg.size == "medium" and pol_l2.cfg.size == "medium"

        dm0 = torch.zeros(B, T, M, dtype=torch.bool)
        ref_out = pol.forward_seq(cv_f, mv_f, pair_pr, cm, mm, ss, dm0, state=None, compact_ms=True)
        for loaded in (pol_l1, pol_l2):
            l_out = loaded.forward_seq(cv_f, mv_f, pair_pr, cm, mm, ss, dm0, state=None, compact_ms=True)
            assert float((l_out["a_can"] - ref_out["a_can"]).abs().max().item()) == 0.0


def test_cli_and_config_wiring_for_medium_and_w44_flags() -> None:
    parser = build_arg_parser()
    args = parser.parse_args([
        "--arch", "m7_deep",
        "--m7-preset", "medium",
        "--aux-coef", "0.05",
        "--aux-coef-final", "0.0",
        "--sel-bce-coef", "0.08",
        "--sel-bce-coef-final", "0.01",
        "--grad-share-every", "5",
    ])
    cfg = build_m6_train_config_from_args(args)
    assert cfg.arch == "m7_deep"
    assert cfg.m7_preset == "medium"
    assert cfg.aux_coef == pytest.approx(0.05)
    assert cfg.aux_coef_final == pytest.approx(0.0)
    assert cfg.sel_bce_coef == pytest.approx(0.08)
    assert cfg.sel_bce_coef_final == pytest.approx(0.01)
    assert cfg.grad_share_every == 5
    m7_cfg = cfg.to_m7_deep_config()
    assert m7_cfg.size == "medium" and m7_cfg.d_ch == 512 and m7_cfg.n_layers == 10

    # Defaults preserve 100% legacy constant behavior
    args_def = parser.parse_args(["--arch", "m7_deep", "--m7-preset", "medium"])
    cfg_def = build_m6_train_config_from_args(args_def)
    assert cfg_def.aux_coef_final is None
    assert cfg_def.sel_bce_coef_final is None
    assert cfg_def.grad_share_every == 10

    # RLOO v2 config accepts model_size="medium" with arch="m7_deep"
    rloo_cfg = RLOOV2TrainConfig(arch="m7_deep", model_size="medium")
    assert rloo_cfg.arch == "m7_deep" and rloo_cfg.model_size == "medium"

    # Negative validation checks
    with pytest.raises(ValueError, match="aux_coef_final"):
        M6TrainConfig(aux_coef_final=-0.01)
    with pytest.raises(ValueError, match="sel_bce_coef_final"):
        M6TrainConfig(sel_bce_coef_final=-0.01)
    with pytest.raises(ValueError, match="grad_share_every"):
        M6TrainConfig(grad_share_every=-1)


# ==============================================================================
# 2. Phase 1 Scheduled Coef Helper: Boundary, Legacy Parity & Monotonicity
# ==============================================================================
def test_phase1_scheduled_coef_boundary_and_monotonicity() -> None:
    # final=None -> exact constant legacy behavior for all steps
    for s in (0, 1, 5, 50, 100, 150):
        assert _phase1_scheduled_coef(0.20, None, s, 100) == 0.20
        assert _phase1_scheduled_coef(0.0, None, s, 1) == 0.0

    # Linear decay endpoints & midpoint
    assert _phase1_scheduled_coef(0.20, 0.0, 1, 101) == pytest.approx(0.20)
    assert _phase1_scheduled_coef(0.20, 0.0, 51, 101) == pytest.approx(0.10)
    assert _phase1_scheduled_coef(0.20, 0.0, 101, 101) == pytest.approx(0.0)
    # Clamping outside [1, total_steps]
    assert _phase1_scheduled_coef(0.20, 0.02, 0, 10) == pytest.approx(0.20)
    assert _phase1_scheduled_coef(0.20, 0.02, 25, 10) == pytest.approx(0.02)
    # Degenerate single-step run returns final
    assert _phase1_scheduled_coef(0.20, 0.05, 1, 1) == pytest.approx(0.05)

    # Strict monotonicity for decay and ramp
    dec = [_phase1_scheduled_coef(0.25, 0.01, s, 25) for s in range(1, 26)]
    assert dec[0] == pytest.approx(0.25) and dec[-1] == pytest.approx(0.01)
    assert all(dec[i] > dec[i + 1] for i in range(len(dec) - 1))

    inc = [_phase1_scheduled_coef(0.01, 0.25, s, 25) for s in range(1, 26)]
    assert inc[0] == pytest.approx(0.01) and inc[-1] == pytest.approx(0.25)
    assert all(inc[i] < inc[i + 1] for i in range(len(inc) - 1))


# ==============================================================================
# 3. Shared-Backbone Gradient-Norm Decomposition: Exactness, Parity & Dominance
# ==============================================================================
def _standalone_policy_grad_norms(
    trainer: M6Trainer,
    traj: dict[str, Any],
    *,
    aux_coef_now: float,
    sel_bce_coef_now: float,
    grad_ckpt: bool,
) -> tuple[float, float, float]:
    """Compute reference ||∇_policy term||_2 via 3 independent forward+backward passes."""
    dev = trainer.device
    cfg = trainer.cfg
    B, T, pre = int(traj["cv_feat"].shape[0]), int(traj["cv_feat"].shape[1]), int(traj["pre_steps"])
    mb = min(B, int(cfg.update_micro_batch))
    sl, w = slice(0, mb), float(mb) / float(B)
    batch_compact_ms = bool(traj.get("compact_ms", False)) and bool(cfg.compact_ms)
    am_denom = (
        traj["action_mask"].float()
        * torch.where(traj["oracle_a_can"].abs() < 0.02, float(cfg.phase1_quiet_weight), 1.0)
    ).sum().clamp_min(1.0).to(dev)

    def _run_one(which: str) -> float:
        trainer.policy.zero_grad(set_to_none=True)
        if trainer.aux_heads is not None:
            trainer.aux_heads.zero_grad(set_to_none=True)
        seq_in = tuple(traj[k][sl].to(dev) for k in _SEQ_KEYS)
        pair_pr, cm, mm = seq_in[2], seq_in[3], seq_in[4]
        ora = traj["oracle_a_can"][sl].to(dev)
        am = traj["action_mask"][sl].to(dev)
        alive_c = traj["alive_ctrl"][sl].to(dev)
        hlin = traj["has_linear"][sl].to(dev)
        out = trainer.policy.forward_seq(
            *seq_in, state=None, return_features=(which == "aux"), return_aux=(which == "sel"),
            grad_ckpt=grad_ckpt, compact_ms=batch_compact_ms,
        )
        t_rel_c = torch.arange(pre, T, device=dev, dtype=torch.long)
        if which == "pi":
            a_can = out["a_can"][:, pre:].float()
            mu_c = out["mu_phys"][:, pre:].float()
            quiet_w = torch.where(ora.abs() < 0.02, float(cfg.phase1_quiet_weight), 1.0)
            am_f = am.float() * torch.where(traj["dir_known"][sl].to(dev)[:, None, :], 1.0, BLIND_WEIGHT) * quiet_w
            l_pi = (F.smooth_l1_loss(a_can, ora.float(), beta=0.03, reduction="none") * am_f).sum() / am_denom
            l_rail = (1e-2 * F.relu(mu_c.abs() - 1.65).square() * am_f).sum() / am_denom
            loss = l_pi + l_rail
        elif which == "aux":
            if trainer.aux_heads is None or aux_coef_now <= 0.0:
                return 0.0
            ap = trainer.aux_heads(out["h_cv"][:, pre:], out["h_mv_phys"][:, pre:], out["e_cm_phys"][:, pre:])
            aux_t = {k: v[sl].to(dev, dtype=torch.float32) for k, v in traj["aux_targets"].items()}
            outer_pi = traj.get("outer_pi_bm")
            mm_aux = mm[:, pre:] * (~outer_pi[sl].to(dev)[:, None, :]).float() if outer_pi is not None else mm[:, pre:]
            l_aux, _ = compute_aux_physics_loss(
                ap, aux_t,
                {"alive": alive_c, "cv_mask": cm[:, pre:], "mv_mask": mm_aux,
                 "t_rel": t_rel_c, "is_unpub": ~(pair_pr[:, pre:, :, :, 1] > 0.5),
                 "has_linear": hlin, "plan_mask": am},
                plan_coef=0.8, sprof_symlog=bool(cfg.aux_sprof_symlog), return_metrics=False,
            )
            loss = aux_coef_now * w * l_aux
        else:
            if (not trainer.m6_cfg.selective_graph) or sel_bce_coef_now <= 0.0 or ("aux" not in out):
                return 0.0
            keff_sel = traj["aux_targets"]["keff"][sl].to(dev, dtype=torch.float32)
            outer_pi = traj.get("outer_pi_bm")
            mm_aux = mm[:, pre:] * (~outer_pi[sl].to(dev)[:, None, :]).float() if outer_pi is not None else mm[:, pre:]
            l_sel, _ = compute_selective_edge_bce_loss(
                out["aux"], keff_sel,
                cv_mask=cm[:, pre:], mv_mask=mm_aux,
                dual_mv=seq_in[6][:, pre:], s_sign=seq_in[5][:, pre:],
                alive=alive_c, has_prior=pair_pr[:, pre:, :, :, 2],
                t_rel=t_rel_c, pre=pre,
                edge_gate_mode=trainer.m6_cfg.edge_gate_mode,
                policy=None, log_n_margin=False, return_metrics=False,
            )
            loss = sel_bce_coef_now * w * l_sel
        loss.backward()
        # Strictly sum over policy.parameters() ONLY (never aux_heads!)
        sq = sum(
            float(p.grad.detach().float().square().sum().item())
            for p in trainer.policy.parameters()
            if p.grad is not None
        )
        trainer.policy.zero_grad(set_to_none=True)
        if trainer.aux_heads is not None:
            trainer.aux_heads.zero_grad(set_to_none=True)
        return math.sqrt(sq)

    return _run_one("pi"), _run_one("aux"), _run_one("sel")


@pytest.mark.parametrize("grad_ckpt", [False, True], ids=["nogc", "gc"])
def test_grad_share_exact_match_and_bit_identical_grads_vs_disabled(
    tmp_path: Path, grad_ckpt: bool
) -> None:
    torch.manual_seed(4410)
    tr_on = _make_mini_m7_trainer(
        tmp_path / f"gs_on_{grad_ckpt}",
        aux_coef=0.20,
        sel_bce_coef=0.25,
        grad_share_every=1,
        grad_ckpt=grad_ckpt,
        updates_per_iter=1,
        batch_size=2,
        micro_batch=2,
    )
    traj, _ = tr_on.phase1_collect(1, p_student=0.0)

    # Clone identical initial policy + aux_heads for off-baseline & standalone reference
    tr_off = _make_mini_m7_trainer(
        tmp_path / f"gs_off_{grad_ckpt}",
        aux_coef=0.20,
        sel_bce_coef=0.25,
        grad_share_every=0,
        grad_ckpt=grad_ckpt,
        updates_per_iter=1,
        batch_size=2,
        micro_batch=2,
    )
    tr_off.policy.load_state_dict(copy.deepcopy(tr_on.policy.state_dict()))
    tr_off.ema_policy.load_state_dict(copy.deepcopy(tr_on.ema_policy.state_dict()))
    assert tr_on.aux_heads is not None and tr_off.aux_heads is not None
    tr_off.aux_heads.load_state_dict(copy.deepcopy(tr_on.aux_heads.state_dict()))

    # 1. Exact standalone backward() reference BEFORE any weights move
    ref_pi, ref_aux, ref_sel = _standalone_policy_grad_norms(
        tr_off, traj, aux_coef_now=0.20, sel_bce_coef_now=0.25, grad_ckpt=grad_ckpt
    )
    assert ref_pi > 0.0 and ref_aux > 0.0 and ref_sel > 0.0

    # 2. Capture gradients right before optimizer.step() on BOTH trainers
    tr_on.recent_ring.append(traj)
    tr_off.recent_ring.append(traj)

    grads_on: dict[str, torch.Tensor] = {}
    grads_off: dict[str, torch.Tensor] = {}
    orig_step_on = tr_on.optimizer.step
    orig_step_off = tr_off.optimizer.step

    def _cap_on(*a: Any, **kw: Any) -> Any:
        for n, p in tr_on.policy.named_parameters():
            if p.grad is not None:
                grads_on[n] = p.grad.detach().clone()
        return orig_step_on(*a, **kw)

    def _cap_off(*a: Any, **kw: Any) -> Any:
        for n, p in tr_off.policy.named_parameters():
            if p.grad is not None:
                grads_off[n] = p.grad.detach().clone()
        return orig_step_off(*a, **kw)

    tr_on.optimizer.step = _cap_on  # type: ignore[method-assign]
    tr_off.optimizer.step = _cap_off  # type: ignore[method-assign]
    try:
        us_on = tr_on.phase1_update(lr_now=1e-4, step=1)
        us_off = tr_off.phase1_update(lr_now=1e-4, step=1)
    finally:
        tr_on.optimizer.step = orig_step_on  # type: ignore[method-assign]
        tr_off.optimizer.step = orig_step_off  # type: ignore[method-assign]

    # Disabled baseline returns None for grad_share fields
    assert us_off["g_pi_share"] is None
    assert us_off["g_norm_pi"] is None
    assert us_off["g_norm_aux"] is None
    assert us_off["g_norm_sel"] is None

    # Exact numerical match against standalone backward() (< 1e-4 rel error)
    assert us_on["g_norm_pi"] is not None
    assert us_on["g_norm_aux"] is not None
    assert us_on["g_norm_sel"] is not None
    assert us_on["g_pi_share"] is not None
    rel_pi = abs(float(us_on["g_norm_pi"]) - ref_pi) / max(ref_pi, 1e-12)
    rel_aux = abs(float(us_on["g_norm_aux"]) - ref_aux) / max(ref_aux, 1e-12)
    rel_sel = abs(float(us_on["g_norm_sel"]) - ref_sel) / max(ref_sel, 1e-12)
    assert rel_pi < 1e-4, f"g_norm_pi mismatch: got={us_on['g_norm_pi']:.6e} ref={ref_pi:.6e} rel={rel_pi:.3e}"
    assert rel_aux < 1e-4, f"g_norm_aux mismatch: got={us_on['g_norm_aux']:.6e} ref={ref_aux:.6e} rel={rel_aux:.3e}"
    assert rel_sel < 1e-4, f"g_norm_sel mismatch: got={us_on['g_norm_sel']:.6e} ref={ref_sel:.6e} rel={rel_sel:.3e}"

    exp_share = ref_pi / (ref_pi + ref_aux + ref_sel + 1e-12)
    assert abs(float(us_on["g_pi_share"]) - exp_share) < 1e-4

    # Bit-identical policy gradients & post-step weights vs grad_share_every=0
    assert set(grads_on.keys()) == set(grads_off.keys()) and len(grads_on) > 0
    max_g_diff = max(float((grads_on[k] - grads_off[k]).abs().max().item()) for k in grads_on)
    assert max_g_diff < 1e-6, f"grad_share altered policy gradients: max |diff|={max_g_diff:.3e}"
    max_p_diff = max(
        float((p_on.detach() - p_off.detach()).abs().max().item())
        for p_on, p_off in zip(tr_on.policy.parameters(), tr_off.policy.parameters())
    )
    assert max_p_diff < 1e-6, f"grad_share altered post-step weights: max |diff|={max_p_diff:.3e}"


def test_lowering_aux_and_sel_coefs_raises_g_pi_share_above_085(tmp_path: Path) -> None:
    """Directly verify that reducing aux_coef & sel_bce_coef lifts shared-backbone g_pi_share from <0.70 to >0.85."""
    torch.manual_seed(4420)
    tr_hi = _make_mini_m7_trainer(
        tmp_path / "hi_aux",
        aux_coef=5.0,
        sel_bce_coef=5.0,
        grad_share_every=1,
        updates_per_iter=1,
        batch_size=2,
        micro_batch=2,
    )
    traj, _ = tr_hi.phase1_collect(1, p_student=0.0)
    init_pol_sd = copy.deepcopy(tr_hi.policy.state_dict())
    assert tr_hi.aux_heads is not None
    init_aux_sd = copy.deepcopy(tr_hi.aux_heads.state_dict())

    tr_hi.recent_ring.append(traj)
    us_hi = tr_hi.phase1_update(lr_now=0.0, step=1)
    share_hi = float(us_hi["g_pi_share"])
    assert share_hi < 0.70, f"Expected aux-dominated regime (<0.70) at high coefs, got {share_hi:.4f}"

    # Lowering aux_coef & sel_bce_coef lifts policy backbone grad share cleanly above 0.85
    tr_lo = _make_mini_m7_trainer(
        tmp_path / "lo_aux",
        aux_coef=0.05,
        sel_bce_coef=0.05,
        grad_share_every=1,
        updates_per_iter=1,
        batch_size=2,
        micro_batch=2,
    )
    tr_lo.policy.load_state_dict(copy.deepcopy(init_pol_sd))
    assert tr_lo.aux_heads is not None
    tr_lo.aux_heads.load_state_dict(copy.deepcopy(init_aux_sd))
    tr_lo.recent_ring.append(traj)
    us_lo = tr_lo.phase1_update(lr_now=0.0, step=1)
    share_lo = float(us_lo["g_pi_share"])

    # Pure policy (aux_coef=0, sel_bce_coef=0) reaches ~1.0
    tr_pure = _make_mini_m7_trainer(
        tmp_path / "pure_pi",
        aux_coef=0.0,
        sel_bce_coef=0.0,
        grad_share_every=1,
        updates_per_iter=1,
        batch_size=2,
        micro_batch=2,
    )
    tr_pure.policy.load_state_dict(copy.deepcopy(init_pol_sd))
    tr_pure.recent_ring.append(traj)
    us_pure = tr_pure.phase1_update(lr_now=0.0, step=1)
    share_pure = float(us_pure["g_pi_share"])

    assert share_lo > share_hi, f"Expected lowering aux/sel coefs to raise g_pi_share: lo={share_lo:.4f} vs hi={share_hi:.4f}"
    assert share_lo > 0.85, f"Expected g_pi_share > 0.85 at low aux/sel coefs, got {share_lo:.4f} (us_lo={us_lo})"
    assert share_pure > 0.999 and us_pure["g_norm_aux"] == 0.0 and us_pure["g_norm_sel"] == 0.0


def test_phase1_train_logs_scheduled_coefs_and_grad_share_in_metrics_jsonl(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    torch.manual_seed(4430)
    tr = _make_mini_m7_trainer(
        tmp_path / "run_sched",
        aux_coef=0.20,
        aux_coef_final=0.0,
        sel_bce_coef=0.20,
        sel_bce_coef_final=0.02,
        grad_share_every=2,
        phase1_iters=3,
        updates_per_iter=1,
        batch_size=2,
        micro_batch=2,
    )
    tr.train()
    captured = capsys.readouterr().out

    rows = [
        json.loads(line)
        for line in (tmp_path / "run_sched" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 3

    # Scheduled coefficients logged on every step and linearly decay across steps 1 -> 2 -> 3
    assert rows[0]["aux_coef_now"] == pytest.approx(0.20)
    assert rows[1]["aux_coef_now"] == pytest.approx(0.10)
    assert rows[2]["aux_coef_now"] == pytest.approx(0.0)
    assert rows[0]["sel_bce_coef_now"] == pytest.approx(0.20)
    assert rows[1]["sel_bce_coef_now"] == pytest.approx(0.11)
    assert rows[2]["sel_bce_coef_now"] == pytest.approx(0.02)

    # grad_share_every=2 -> measured on steps 1 and 2, NOT step 3
    for idx in (0, 1):
        for k in ("g_norm_pi", "g_norm_aux", "g_norm_sel", "g_pi_share"):
            assert k in rows[idx] and math.isfinite(float(rows[idx][k]))
        assert 0.0 <= float(rows[idx]["g_pi_share"]) <= 1.0
    assert "g_pi_share" not in rows[2]

    # Step 3 has aux_coef_now == 0.0 -> aux loss inactive (0.0)
    assert rows[2]["loss_aux"] == 0.0

    # Compact `gpi=...%` printed on measured steps (step 1 & step 2)
    p1_lines = [ln for ln in captured.splitlines() if ln.startswith("[m6:p1 ")]
    assert len(p1_lines) == 3
    assert " gpi=" in p1_lines[0] and "%" in p1_lines[0]
    assert " gpi=" in p1_lines[1] and "%" in p1_lines[1]
    assert " gpi=" not in p1_lines[2]
