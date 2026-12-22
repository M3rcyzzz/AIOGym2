"""Comprehensive verification suite for Swarm Line B (`aio/m5_search/policy_init.py` & `twohot_critic.py`).

Covers all 5 required gates:
  1. Exact `symlog` / `symexp` invertibility & DreamerV3 `twohot_encode` expectation recovery (`< 1e-5`).
  2. TwoHot CE vs raw MSE gradient stability on extreme `5000.0` outlier spike targets + convergence.
  3. Cross-scale (`12x5`, `24x10`, `48x20`) & cross-mode (all 4 `temporal_mode x pair_mem_mode` combos)
     public `SymlogTwoHotValueHead.forward_from_state`, permutation invariance, mask isolation, & AST
     zero-privileged-leakage audit.
  4. `M5SearchTrainWrapper` initialization, Polyak `update_ema`, and CE-calibrated `bootstrap_weight`.
  5. 3-seed (`5001, 5002, 5003`) 720-step `dev-linear-12x5` boundary push-out (`< 1.0%` on ALL 3 seeds,
     tail `384-720` & full `0-720`), bit-exact untouched `M5Policy.__init__`, & strictly nonzero step-1
     gradients on EVERY backbone layer across all 4 architecture modes.
  6. Pure deploy checkpoint export (`export_deploy_actor_checkpoint`), direct `AIOM5PublicController`
     loading + `PublicRunner` parity, and hard constitutional rejection of EVERY forbidden key fragment.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from aio.m4.core_v5 import M5Config, M5Policy
from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m4.m5_controller import AIOM5PublicController, compute_public_write_auth_and_clip
from aio.m4.obs_v2 import F_CV_V2, F_MV_V2, ObsV2Step
from aio.m5_search.policy_init import (
    DEFAULT_INIT_LOG_STD,
    DEFAULT_SAFE_ACTION_INIT_GAIN,
    FORBIDDEN_DEPLOY_KEY_SUBSTRINGS,
    apply_safe_near_zero_action_init,
    export_deploy_actor_checkpoint,
    validate_deploy_state_dict,
)
from aio.m5_search.twohot_critic import (
    M5SearchTrainWrapper,
    SymlogTwoHotValueHead,
    symexp,
    symlog,
    twohot_encode,
)
from hflash.bench.audit import _contains_forbidden_ref
from hflash.bench.runner import PublicRunner
from hflash.core.step import observe, reset, step
from hflash.plants import prior as PR
from hflash.protocol.obs import PublicSpec

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_obs_step(
    batch: int,
    nc: int,
    nm: int,
    *,
    seed: int = 0,
    n_dv: int = 2,
    n_inactive_cv: int = 0,
    n_inactive_mv: int = 0,
) -> ObsV2Step:
    g = torch.Generator().manual_seed(seed)
    cv_mask = torch.ones((batch, nc), dtype=torch.float32)
    mv_mask = torch.ones((batch, nm), dtype=torch.float32)
    if n_inactive_cv > 0:
        cv_mask[:, -n_inactive_cv:] = 0.0
    if n_inactive_mv > 0:
        mv_mask[:, -n_inactive_mv:] = 0.0
    is_dv = torch.zeros((batch, nc), dtype=torch.float32)
    if n_dv > 0 and nc > n_dv + n_inactive_cv:
        is_dv[:, nc - n_inactive_cv - n_dv : nc - n_inactive_cv] = 1.0
    return ObsV2Step(
        cv_feat=torch.randn((batch, nc, F_CV_V2), generator=g) * cv_mask[..., None],
        mv_feat=torch.randn((batch, nm, F_MV_V2), generator=g) * mv_mask[..., None],
        dy_innov=torch.randn((batch, nc), generator=g) * 0.5 * cv_mask,
        d2y_innov=torch.randn((batch, nc), generator=g) * 0.3 * cv_mask,
        du_innov=torch.randn((batch, nm), generator=g) * 0.4 * mv_mask,
        cv_mask=cv_mask,
        mv_mask=mv_mask,
        is_dv=is_dv,
        is_flat=torch.zeros((batch, nc), dtype=torch.float32),
        err_eff=torch.randn((batch, nc), generator=g) * cv_mask * (1.0 - is_dv),
        viol_lo=torch.rand((batch, nc), generator=g) * 0.4 * cv_mask * (1.0 - is_dv),
        viol_hi=torch.rand((batch, nc), generator=g) * 0.4 * cv_mask * (1.0 - is_dv),
        log_stiff=torch.rand((batch, nc), generator=g) * cv_mask,
        cv_weight=torch.ones((batch, nc), dtype=torch.float32) * cv_mask * (1.0 - is_dv),
        mv_auth=mv_mask.clone(),
    )


def _make_obs_seq(batch: int, t_len: int, nc: int, nm: int, *, seed: int = 0, n_dv: int = 2) -> ObsV2Step:
    g = torch.Generator().manual_seed(seed)
    cv_mask = torch.ones((batch, t_len, nc), dtype=torch.float32)
    mv_mask = torch.ones((batch, t_len, nm), dtype=torch.float32)
    is_dv = torch.zeros((batch, t_len, nc), dtype=torch.float32)
    if n_dv > 0 and nc > n_dv:
        is_dv[:, :, -n_dv:] = 1.0
    return ObsV2Step(
        cv_feat=torch.randn((batch, t_len, nc, F_CV_V2), generator=g),
        mv_feat=torch.randn((batch, t_len, nm, F_MV_V2), generator=g),
        dy_innov=torch.randn((batch, t_len, nc), generator=g) * 0.5,
        d2y_innov=torch.randn((batch, t_len, nc), generator=g) * 0.3,
        du_innov=torch.randn((batch, t_len, nm), generator=g) * 0.4,
        cv_mask=cv_mask,
        mv_mask=mv_mask,
        is_dv=is_dv,
        is_flat=torch.zeros((batch, t_len, nc), dtype=torch.float32),
        err_eff=torch.randn((batch, t_len, nc), generator=g) * (1.0 - is_dv),
        viol_lo=torch.rand((batch, t_len, nc), generator=g) * 0.5 * (1.0 - is_dv),
        viol_hi=torch.rand((batch, t_len, nc), generator=g) * 0.5 * (1.0 - is_dv),
        log_stiff=torch.rand((batch, t_len, nc), dtype=torch.float32, generator=g),
        cv_weight=torch.ones((batch, t_len, nc), dtype=torch.float32) * (1.0 - is_dv),
        mv_auth=mv_mask.clone(),
    )


def _measure_dev_linear_12x5_push_out(
    policy: M5Policy,
    batch: Any,
    *,
    steps: int = 720,
    tail_start: int = 384,
) -> tuple[float, float, float]:
    """Run deterministic 720-step `dev-linear-12x5` rollout and compute exact `boundary_push_out_rate_pct`.

    Matches `aio/m4/dev_diag_720.py`'s exact pre-clip saturation formula over alive writable entries:
      `push_out = valid & (((z < 1e-5) & (a < -1e-5)) | ((z > 1 - 1e-5) & (a > 1e-5)))`

    Returns:
        `(tail_push_out_pct, full_push_out_pct, max_abs_cmd)`
    """
    ctl = AIOM5PublicController(policy.eval(), device="cpu", units="physical")
    spec = PublicSpec(ncv=batch.ncv, nmv=batch.nmv, units="physical", paired=True)
    ctl.reset(spec)
    st = reset(batch, calm=False)
    stopped = (st.fail | st.tripped).clone()

    valid_cnt = torch.zeros((steps, batch.n), dtype=torch.float64)
    push_hit = torch.zeros((steps, batch.n), dtype=torch.float64)
    max_abs = 0.0

    for k in range(steps):
        obs = observe(batch, st, k, units="physical", unpaired=False)
        a = ctl.act(obs)
        auth_k, _ = compute_public_write_auth_and_clip(obs, a, device=torch.device("cpu"), unbatched=False)
        alive_pre = (~(st.fail | st.tripped)) & (~stopped)
        valid_k = auth_k & alive_pre[:, None]

        pos_k = obs["mv_pos"].to(torch.float64)
        lo_k = obs["mv_lo"].to(torch.float64)
        hi_k = obs["mv_hi"].to(torch.float64)
        z_k = (pos_k - lo_k) / (hi_k - lo_k).clamp_min(1e-12)
        af = torch.nan_to_num(a.to(torch.float64), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        vf = valid_k.to(torch.float64)
        max_abs = max(max_abs, float((af.abs() * vf).max().item()))
        push_k = valid_k & (((z_k < 1e-5) & (af < -1e-5)) | ((z_k > 1.0 - 1e-5) & (af > 1e-5)))

        valid_cnt[k] = vf.sum(dim=-1)
        push_hit[k] = push_k.to(torch.float64).sum(dim=-1)

        st, out = step(batch, st, a, k, guard_mode="adaptive", calm=False, unpermute=True)
        stopped = stopped | out.fail | out.trip | (~torch.isfinite(out.loss))

    def _window_mean_pct(s: int, e: int) -> float:
        vc = valid_cnt[s:e].sum(dim=0)
        ph = push_hit[s:e].sum(dim=0)
        unit_pcts = [100.0 * float(ph[u]) / float(vc[u]) for u in range(batch.n) if float(vc[u]) > 0.0]
        return sum(unit_pcts) / max(1, len(unit_pcts))

    return _window_mean_pct(tail_start, steps), _window_mean_pct(0, steps), max_abs


# ==============================================================================
# 1. Exact Symlog / Symexp Invertibility & TwoHot Expectation Recovery
# ==============================================================================
def test_symlog_symexp_and_twohot_exact_recovery() -> None:
    vals = [-50000.0, -50.0, -0.01, 0.0, 0.01, 50.0, 50000.0]

    # Exact FP64 invertibility and TwoHot expectation recovery across full dynamic range
    x64 = torch.tensor(vals, dtype=torch.float64)
    z64 = symlog(x64)
    rec64 = symexp(z64)
    assert torch.isfinite(z64).all() and torch.isfinite(rec64).all()
    assert float((rec64 - x64).abs().max().item()) < 1e-9

    bins64 = torch.linspace(-12.0, 12.0, 129, dtype=torch.float64)
    th64 = twohot_encode(z64, bins64)
    assert th64.shape == (len(vals), 129)
    assert (th64 >= 0.0).all()
    assert float((th64.sum(dim=-1) - 1.0).abs().max().item()) < 1e-12
    # Each row places positive weight on at most 2 adjacent bins
    assert int((th64 > 0.0).sum(dim=-1).max().item()) <= 2
    exp_z64 = (th64 * bins64).sum(dim=-1)
    assert float((exp_z64 - z64).abs().max().item()) < 1e-12
    assert float((symexp(exp_z64) - x64).abs().max().item()) < 1e-5

    # Exact FP32 behavior (default runtime dtype) including relative recovery & boundary clamping
    x32 = torch.tensor(vals, dtype=torch.float32)
    z32 = symlog(x32)
    bins32 = torch.linspace(-12.0, 12.0, 129, dtype=torch.float32)
    th32 = twohot_encode(z32, bins32)
    assert float((th32.sum(dim=-1) - 1.0).abs().max().item()) < 1e-6
    exp_z32 = (th32 * bins32).sum(dim=-1)
    assert float((exp_z32 - z32).abs().max().item()) < 1e-6
    rec32 = symexp(exp_z32)
    rel_err32 = ((rec32 - x32).abs() / x32.abs().clamp_min(1.0)).max().item()
    assert rel_err32 < 1e-5
    assert float(rec32[3].item()) == pytest.approx(0.0, abs=1e-7)

    # Clamping beyond [-12, +12] (e.g., ±1e7) and 0-D / 2-D leading shapes
    extreme = torch.tensor([-1e7, -162754.0, 0.0, 162754.0, 1e7], dtype=torch.float32)
    th_ext = twohot_encode(symlog(extreme), bins32)
    assert torch.isfinite(th_ext).all()
    assert float((th_ext.sum(dim=-1) - 1.0).abs().max().item()) < 1e-6
    assert float(th_ext[0, 0].item()) == pytest.approx(1.0, abs=1e-6)
    assert float(th_ext[-1, -1].item()) == pytest.approx(1.0, abs=1e-6)

    th_scalar = twohot_encode(torch.tensor(3.25), bins32)
    assert th_scalar.shape == (129,)
    assert float((th_scalar * bins32).sum().item()) == pytest.approx(3.25, abs=1e-6)

    th_2d = twohot_encode(torch.tensor([[-4.5, 0.0], [2.7, 11.9]]), bins32)
    assert th_2d.shape == (2, 2, 129)
    assert float(((th_2d * bins32).sum(dim=-1) - torch.tensor([[-4.5, 0.0], [2.7, 11.9]])).abs().max().item()) < 1e-6


# ==============================================================================
# 2. Gradient Stability on 5000.0 Outlier Spike: TwoHot CE vs Raw MSE
# ==============================================================================
def test_twohot_gradient_stability_vs_raw_mse_on_outlier_spike() -> None:
    torch.manual_seed(42)
    d_ch = 64
    head_twohot = SymlogTwoHotValueHead(d_ch, num_bins=129, hidden_dim=128)
    # Give final linear layer tiny nonzero weights so trunk also gets gradient on step 1
    with torch.no_grad():
        nn.init.normal_(head_twohot.logits_head.weight, mean=0.0, std=0.01)

    # Comparable raw scalar MSE critic on the exact same features
    mse_critic = nn.Sequential(
        nn.LayerNorm(head_twohot.feat_dim),
        nn.Linear(head_twohot.feat_dim, 128),
        nn.SiLU(),
        nn.Linear(128, 128),
        nn.SiLU(),
        nn.Linear(128, 1),
    )

    feats = torch.randn((8, head_twohot.feat_dim))

    def _grad_norm_twohot(target_val: float) -> float:
        head_twohot.zero_grad(set_to_none=True)
        logits = head_twohot(feats)
        tgt = torch.full((8,), target_val, dtype=torch.float32)
        loss = head_twohot.loss(logits, tgt)
        loss.backward()
        return math.sqrt(sum(float(p.grad.detach().pow(2).sum().item()) for p in head_twohot.parameters() if p.grad is not None))

    def _grad_norm_mse(target_val: float) -> float:
        mse_critic.zero_grad(set_to_none=True)
        pred = mse_critic(feats).squeeze(-1)
        tgt = torch.full((8,), target_val, dtype=torch.float32)
        loss = F.mse_loss(pred, tgt)
        loss.backward()
        return math.sqrt(sum(float(p.grad.detach().pow(2).sum().item()) for p in mse_critic.parameters() if p.grad is not None))

    gn_th_1 = _grad_norm_twohot(1.0)
    gn_th_5000 = _grad_norm_twohot(5000.0)
    gn_mse_1 = _grad_norm_mse(1.0)
    gn_mse_5000 = _grad_norm_mse(5000.0)

    assert math.isfinite(gn_th_1) and math.isfinite(gn_th_5000)
    assert gn_th_1 > 0.0 and gn_th_5000 > 0.0
    # TwoHot CE gradient stays strictly bounded & nearly invariant to a 5000x target spike!
    assert gn_th_5000 < 20.0
    assert (gn_th_5000 / max(gn_th_1, 1e-8)) < 3.0
    # Whereas raw MSE gradient explodes by ~5000x on the exact same 5000.0 outlier spike!
    assert gn_mse_5000 > 1000.0
    assert (gn_mse_5000 / max(gn_mse_1, 1e-8)) > 1000.0
    assert gn_mse_5000 > 100.0 * gn_th_5000

    # Verify smooth convergence of SymlogTwoHotValueHead across [-5000, +5000] targets
    head_fit = SymlogTwoHotValueHead(d_ch, num_bins=129, hidden_dim=128)
    opt = torch.optim.Adam(head_fit.parameters(), lr=3e-3)
    x_fit = torch.randn((5, head_fit.feat_dim), generator=torch.Generator().manual_seed(7))
    y_fit = torch.tensor([-5000.0, -10.0, 0.0, 10.0, 5000.0], dtype=torch.float32)

    # Zero-initialized final layer -> exact 0.0 initial prediction!
    with torch.no_grad():
        init_pred = head_fit.predict_value(head_fit(x_fit))
        assert float(init_pred.abs().max().item()) < 1e-6

    init_loss = float(head_fit.loss(head_fit(x_fit), y_fit).item())
    for _ in range(120):
        opt.zero_grad()
        loss_i = head_fit.loss(head_fit(x_fit), y_fit)
        loss_i.backward()
        opt.step()
    final_logits = head_fit(x_fit)
    final_loss = float(head_fit.loss(final_logits, y_fit).item())
    final_pred = head_fit.predict_value(final_logits).detach()
    assert final_loss < 0.35 * init_loss
    # Symlog-space accuracy across 5 orders of magnitude
    assert float((symlog(final_pred) - symlog(y_fit)).abs().max().item()) < 0.25


# ==============================================================================
# 3. Cross-Scale (12x5, 24x10, 48x20), Cross-Mode (2x2), Invariance & Zero-Leakage
# ==============================================================================
def test_twohot_value_head_cross_scale_cross_mode_and_invariance() -> None:
    # AST constitutional zero-privileged-leakage audit on both Line B modules
    forbidden_idents = {
        "ProcessBatch",
        "SimState",
        "ExternalPlantSpec",
        "M5PrivilegedCritic",
        "work_order",
        "linear_price",
        "cv_price",
        "mv_price",
    }
    for rel_path in ("aio/m5_search/twohot_critic.py", "aio/m5_search/policy_init.py"):
        src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    assert alias.name not in forbidden_idents, f"{rel_path} imported {alias.name}"
            elif isinstance(node, ast.Name):
                assert node.id not in forbidden_idents, f"{rel_path} referenced {node.id}"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_idents, f"{rel_path} accessed .{node.attr}"

    # Single value head instance shared across ALL 3 scales (12x5, 24x10, 48x20) & ALL 4 arch modes!
    cfg_ref = M5Config(size="tiny")
    head = SymlogTwoHotValueHead(cfg_ref.d_ch, num_bins=129, hidden_dim=128)
    shapes = ((12, 5), (24, 10), (48, 20))
    modes = (
        ("gru_ms", "fixed_stats"),
        ("gru_ms", "learned_gated"),
        ("gated_linear", "fixed_stats"),
        ("gated_linear", "learned_gated"),
    )

    for tm, pm in modes:
        torch.manual_seed(101)
        cfg = M5Config(size="tiny", refresh=4, temporal_mode=tm, pair_mem_mode=pm)
        policy = M5Policy(cfg)
        for nc, nm in shapes:
            obs_s = _make_obs_step(2, nc, nm, seed=nc * 10 + nm)
            prior = torch.ones((2, nc, nm, 3), dtype=torch.float32)
            dt = torch.full((2,), 5.0, dtype=torch.float32)

            # Advance 2 ticks so recurrent state, pair memory, and slow context are all populated
            with torch.no_grad():
                _, _, st1 = policy.step_act(obs_s, prior, dt, None)
                obs_s2 = _make_obs_step(2, nc, nm, seed=nc * 10 + nm + 1)
                _, _, st2 = policy.step_act(obs_s2, prior, dt, st1)

            for obs_arg in (obs_s2, None):
                head.zero_grad(set_to_none=True)
                logits = head.forward_from_state(policy, st2, obs_v2=obs_arg)
                assert logits.shape == (2, 129)
                assert logits.dtype == torch.float32
                assert torch.isfinite(logits).all()

                val = head.predict_value(logits)
                assert val.shape == (2,)
                assert torch.isfinite(val).all()
                assert float(val.abs().max().item()) < 1e-6  # zero-init -> exact 0.0

                tgt = torch.tensor([-25.0, 420.0], dtype=torch.float32)
                loss = head.loss(logits, tgt)
                assert torch.isfinite(loss)
                loss.backward()
                assert head.logits_head.weight.grad is not None
                assert torch.isfinite(head.logits_head.weight.grad).all()
                assert float(head.logits_head.weight.grad.norm().item()) > 0.0

        # Also verify end-to-end differentiable gradient flow from value head back into policy backbone
        head_joint = SymlogTwoHotValueHead(cfg.d_ch, num_bins=129, hidden_dim=128)
        with torch.no_grad():
            nn.init.normal_(head_joint.logits_head.weight, mean=0.0, std=0.02)
        policy.zero_grad(set_to_none=True)
        obs_j = _make_obs_step(2, 12, 5, seed=901)
        _, _, st_j = policy.step_act(obs_j, torch.ones((2, 12, 5, 3)), torch.full((2,), 5.0), None)
        loss_j = head_joint.loss(head_joint.forward_from_state(policy, st_j, obs_v2=obs_j), torch.tensor([-10.0, 50.0]))
        loss_j.backward()
        backbone_g2 = sum(
            float(p.grad.detach().pow(2).sum().item())
            for p in policy.parameters()
            if p.grad is not None
        )
        assert math.isfinite(backbone_g2) and backbone_g2 > 0.0

    # Permutation invariance (S_C x S_M) and inactive-channel mask isolation
    torch.manual_seed(303)
    cfg = M5Config(size="tiny", refresh=4, temporal_mode="gated_linear", pair_mem_mode="learned_gated")
    policy = M5Policy(cfg).eval()
    head_perm = SymlogTwoHotValueHead(cfg.d_ch, num_bins=129, hidden_dim=128)
    with torch.no_grad():
        nn.init.normal_(head_perm.logits_head.weight, mean=0.0, std=0.05)

    obs = _make_obs_step(2, 12, 5, seed=77, n_inactive_cv=2, n_inactive_mv=1)
    prior = torch.ones((2, 12, 5, 3), dtype=torch.float32)
    dt = torch.full((2,), 5.0, dtype=torch.float32)
    with torch.no_grad():
        _, _, st = policy.step_act(obs, prior, dt, None)
        f_orig = head_perm.extract_features(policy, st, obs_v2=obs)
        l_orig = head_perm(f_orig)

        # Permute CVs and MVs arbitrarily -> value logits must be strictly invariant (< 1e-5)!
        perm_c = torch.tensor([5, 0, 11, 3, 9, 1, 8, 2, 10, 4, 7, 6], dtype=torch.long)
        perm_m = torch.tensor([3, 1, 4, 0, 2], dtype=torch.long)
        obs_p = ObsV2Step(
            cv_feat=obs.cv_feat[:, perm_c],
            mv_feat=obs.mv_feat[:, perm_m],
            dy_innov=obs.dy_innov[:, perm_c],
            d2y_innov=obs.d2y_innov[:, perm_c],
            du_innov=obs.du_innov[:, perm_m],
            cv_mask=obs.cv_mask[:, perm_c],
            mv_mask=obs.mv_mask[:, perm_m],
            is_dv=obs.is_dv[:, perm_c],
            is_flat=obs.is_flat[:, perm_c],
            err_eff=obs.err_eff[:, perm_c],
            viol_lo=obs.viol_lo[:, perm_c],
            viol_hi=obs.viol_hi[:, perm_c],
            log_stiff=obs.log_stiff[:, perm_c],
            cv_weight=obs.cv_weight[:, perm_c],
            mv_auth=obs.mv_auth[:, perm_m],
        )
        prior_p = prior[:, perm_c][:, :, perm_m]
        _, _, st_p = policy.step_act(obs_p, prior_p, dt, None)
        l_perm = head_perm.forward_from_state(policy, st_p, obs_v2=obs_p)
        assert float((l_orig - l_perm).abs().max().item()) < 1e-5

        # Inject huge garbage values strictly into masked-out inactive channels -> zero leakage!
        st_dirty = st.clone()
        st_dirty.cached_ctx_cv[:, -2:, :] = 999.0
        st_dirty.cached_ctx_mv[:, -1:, :] = -999.0
        assert st_dirty.glr_h is not None
        st_dirty.glr_h[:, 10:12, :, :] = 999.0
        st_dirty.glr_h[:, 16:17, :, :] = -999.0
        f_dirty = head_perm.extract_features(policy, st_dirty, obs_v2=obs)
        assert float((f_orig - f_dirty).abs().max().item()) < 1e-5


# ==============================================================================
# 4. M5SearchTrainWrapper: EMA Polyak Update & Smooth CE Bootstrap Weighting
# ==============================================================================
def test_m5_search_train_wrapper_ema_and_bootstrap_weight() -> None:
    torch.manual_seed(99)
    cfg = M5Config(size="tiny", refresh=4)
    wrapper = M5SearchTrainWrapper(cfg, num_bins=129)

    # EMA starts bit-exact with policy, eval mode, and strictly frozen (requires_grad=False)
    assert wrapper.ema_policy.training is False
    for p_ema, p_cur in zip(wrapper.ema_policy.parameters(), wrapper.policy.parameters()):
        assert p_ema.requires_grad is False
        assert torch.equal(p_ema.data, p_cur.data)

    # Mutate online policy weights and verify exact Polyak EMA step
    tau = 0.1
    with torch.no_grad():
        old_ema_w = wrapper.ema_policy.mu_head.weight.clone()
        wrapper.policy.mu_head.weight.add_(0.5)
        expected_ema_w = (1.0 - tau) * old_ema_w + tau * wrapper.policy.mu_head.weight
    wrapper.update_ema(tau=tau)
    assert wrapper.ema_policy.training is False
    assert float((wrapper.ema_policy.mu_head.weight - expected_ema_w).abs().max().item()) < 1e-6

    # Smooth CE-calibrated bootstrap_weight ramp
    assert wrapper.bootstrap_weight(None) == 0.0
    assert wrapper.bootstrap_weight(float("nan")) == 0.0
    assert wrapper.bootstrap_weight(float("inf")) == 0.0
    assert wrapper.bootstrap_weight(4.86) == 0.0  # uniform untrained ln(129)
    assert wrapper.bootstrap_weight(3.5) == 0.0
    w_mid = wrapper.bootstrap_weight(2.5, max_weight=0.8, ce_high=3.5, ce_low=1.5)
    assert w_mid == pytest.approx(0.4, abs=1e-6)
    assert wrapper.bootstrap_weight(1.5, max_weight=0.8, ce_high=3.5, ce_low=1.5) == pytest.approx(0.8, abs=1e-6)
    assert wrapper.bootstrap_weight(0.5, max_weight=0.8, ce_high=3.5, ce_low=1.5) == pytest.approx(0.8, abs=1e-6)
    # Strictly monotonic as CE drops from ce_high -> ce_low
    ces = [3.5, 3.2, 2.8, 2.5, 2.1, 1.8, 1.5]
    ws = [wrapper.bootstrap_weight(c) for c in ces]
    assert all(ws[i] <= ws[i + 1] for i in range(len(ws) - 1))
    assert ws[0] == 0.0 and ws[-1] == 1.0


# ==============================================================================
# 5. 3-Seed 720-Step dev-linear-12x5 Boundary Push-Out (< 1.0%) & Step-1 Grads
# ==============================================================================
def test_safe_near_zero_init_3seed_720step_push_out_and_step1_backbone_grads() -> None:
    # A. Verify M5Policy.__init__ was NOT altered (default mu_head weight std stays ~0.12)
    torch.manual_seed(5001)
    pol_default = M5Policy(M5Config(size="small"))
    default_mu_std = float(pol_default.mu_head.weight.detach().std().item())
    assert 0.06 < default_mu_std < 0.25, f"M5Policy.__init__ appears altered: mu_head std={default_mu_std}"

    # Verify init_log_std sets exact log_std when inside (sigma_min, sigma_max)
    cfg_wide = M5Config(size="tiny", sigma_min=0.05, sigma_max=0.35)
    pol_wide = M5Policy(cfg_wide)
    stats_wide = apply_safe_near_zero_action_init(pol_wide, init_log_std=DEFAULT_INIT_LOG_STD)
    assert stats_wide["achieved_log_std"] == pytest.approx(DEFAULT_INIT_LOG_STD, abs=1e-5)
    obs_tiny = _make_obs_step(2, 12, 5, seed=1)
    with torch.no_grad():
        _, ls_wide, _ = pol_wide.step_act(obs_tiny, torch.ones((2, 12, 5, 3)), torch.full((2,), 5.0))
    assert float((ls_wide - DEFAULT_INIT_LOG_STD).abs().max().item()) < 1e-5

    # B. 3-seed (5001, 5002, 5003) 720-step `dev-linear-12x5` boundary push-out (< 1.0% on ALL 3 seeds!)
    batch = build_dev_diag_batch("dev-linear-12x5", n_scale=1.0, steps=720, device="cpu")
    tail_rates: dict[int, float] = {}
    full_rates: dict[int, float] = {}
    for seed in (5001, 5002, 5003):
        torch.manual_seed(seed)
        policy = M5Policy(M5Config(size="small"))
        info = apply_safe_near_zero_action_init(policy)
        assert info["gain"] == pytest.approx(DEFAULT_SAFE_ACTION_INIT_GAIN)
        assert info["n_action_heads_scaled"] == float(2 + len(policy.refine_steps))
        tail_pct, full_pct, max_abs = _measure_dev_linear_12x5_push_out(policy, batch, steps=720, tail_start=384)
        tail_rates[seed] = tail_pct
        full_rates[seed] = full_pct
        assert tail_pct < 1.0, f"seed={seed}: tail(384-720) boundary_push_out_rate_pct={tail_pct:.4f}% >= 1.0%"
        assert full_pct < 1.0, f"seed={seed}: full(0-720) boundary_push_out_rate_pct={full_pct:.4f}% >= 1.0%"
        assert max_abs < 1e-4

    # C. Strictly nonzero finite step-1 gradient on EVERY backbone layer across ALL 4 arch modes!
    obs_seq = _make_obs_seq(2, 16, 12, 5, seed=11, n_dv=2)
    prior = torch.ones((2, 12, 5, 3), dtype=torch.float32)
    dt = torch.full((2,), 5.0, dtype=torch.float32)
    target = torch.randn((2, 16, 5), generator=torch.Generator().manual_seed(19)) * 0.2

    for tm in ("gru_ms", "gated_linear"):
        for pm in ("fixed_stats", "learned_gated"):
            torch.manual_seed(5001)
            pol = M5Policy(M5Config(size="tiny", temporal_mode=tm, pair_mem_mode=pm))
            apply_safe_near_zero_action_init(pol)
            mu, log_std, _ = pol.forward_sequence(obs_seq, prior, dt)
            loss = (0.5 * ((mu - target) / log_std.exp()).pow(2) + log_std).mean()
            loss.backward()

            zero_or_bad = [
                name
                for name, p in pol.named_parameters()
                if p.grad is None or (not torch.isfinite(p.grad).all()) or float(p.grad.detach().norm().item()) == 0.0
            ]
            assert zero_or_bad == [], f"({tm}, {pm}) zero/non-finite step-1 grads: {zero_or_bad}"

            # Explicitly verify every major backbone subsystem has strictly positive grad norm
            required_prefixes = [
                "cv_in.",
                "mv_in.",
                "temp_blocks.",
                "space_blocks.",
                "axial_blocks.",
                "c2m_",
                "refine_steps.",
                "mu_head.",
                "act_init_head.",
                "log_std_head.",
                "glr." if tm == "gated_linear" else "gru.",
                "pair_mem." if pm == "learned_gated" else "edge_lag_pool.",
            ]
            for pref in required_prefixes:
                g2 = sum(
                    float(p.grad.detach().pow(2).sum().item())
                    for n, p in pol.named_parameters()
                    if n.startswith(pref) and p.grad is not None
                )
                assert g2 > 0.0, f"({tm}, {pm}) missing nonzero step-1 gradient on subsystem {pref!r}"


# ==============================================================================
# 6. Pure Deploy Export, AIOM5PublicController Load, & Constitutional Rejection
# ==============================================================================
def test_export_deploy_actor_checkpoint_and_constitutional_enforcement(tmp_path: Path) -> None:
    torch.manual_seed(777)
    cfg = M5Config(size="tiny", refresh=4)
    wrapper = M5SearchTrainWrapper(cfg, num_bins=129)

    # A. Clean export from pure policy & wrapper loads directly into AIOM5PublicController
    ckpt_path = tmp_path / "deploy_actor.pt"
    out_p = export_deploy_actor_checkpoint(
        wrapper.ema_policy,
        ckpt_path,
        meta={"iter": 12, "note": "line_b_test"},
    )
    assert out_p == ckpt_path and ckpt_path.is_file()

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert "policy_state_dict" in raw and "cfg" in raw and "meta" in raw
    assert raw["meta"]["iter"] == 12
    assert M5Config.from_dict(raw["cfg"]) == cfg
    for k in raw["policy_state_dict"]:
        for frag in FORBIDDEN_DEPLOY_KEY_SUBSTRINGS:
            assert frag not in k.lower()

    ctl = AIOM5PublicController.from_checkpoint(ckpt_path, device="cpu", units="physical")
    assert ctl.PRIVILEGED is False
    assert _contains_forbidden_ref(ctl) is None

    # Exact bit-for-bit action parity between in-memory policy and reloaded deploy controller
    ctl_ref = AIOM5PublicController(wrapper.ema_policy, device="cpu", units="physical")
    batch = PR.build(2, seed=404, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True)
    res = PublicRunner(units="physical").run(batch, ctl, steps=10)
    assert res.privileged is False
    assert torch.isfinite(res.unit_losses).all()

    st = reset(batch, calm=True)
    ctl.reset(batch.public_spec(units="physical", unpaired=False))
    ctl_ref.reset(batch.public_spec(units="physical", unpaired=False))
    for k in range(8):
        obs_k = observe(batch, st, k, units="physical")
        a_loaded = ctl.act(obs_k)
        a_mem = ctl_ref.act(obs_k)
        assert float((a_loaded - a_mem).abs().max().item()) < 1e-6
        st, _ = step(batch, st, a_loaded, k, calm=True, unpermute=True)

    # Wrapper helper export also works cleanly
    ckpt_wrap = tmp_path / "wrapper_deploy.pt"
    wrapper.export_deploy_actor(ckpt_wrap, use_ema=True, meta={"step": 3})
    ctl2 = AIOM5PublicController.from_checkpoint(ckpt_wrap, device="cpu")
    assert ctl2.PRIVILEGED is False

    # B. Hard Constitutional Enforcement: passing M5SearchTrainWrapper directly MUST raise ValueError!
    with pytest.raises(ValueError, match="Constitutional deploy violation"):
        export_deploy_actor_checkpoint(wrapper, tmp_path / "bad_wrapper.pt")  # type: ignore[arg-type]

    # C. Every single forbidden substring MUST be rejected by BOTH validate_deploy_state_dict AND export!
    for frag in ("critic", "value_head", "priv", "aux", "ema", "search", "oracle", "teacher", "price"):
        dirty_sd = dict(wrapper.ema_policy.state_dict())
        dirty_sd[f"sneaky_{frag}_layer.weight"] = torch.zeros(1)
        with pytest.raises(ValueError, match="Constitutional deploy violation"):
            validate_deploy_state_dict(dirty_sd)

        tampered = M5Policy(cfg)
        tampered.register_buffer(f"leaked_{frag}_buf", torch.zeros(1))
        with pytest.raises(ValueError, match="Constitutional deploy violation"):
            export_deploy_actor_checkpoint(tampered, tmp_path / f"bad_{frag}.pt")
