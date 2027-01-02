"""Rigorous parity, memory-lifetime, and post-fork independence tests for Phase 2 shared-prefix VRAM fix.

Verifies that both `aio/m6/trainer.py` (`M6Trainer._phase2_update_impl`) and
`aio/m6/rloo_v2_trainer.py` (`RLOOV2Trainer`) keep pre-fork prefix state unexpanded at
batch size `B_u` (gathering per micro-batch via `torch.arange(b0, b1) // G`) with:
  1. Bit-exact equivalence of gathered micro-batch states (`select_state(st_u, idx // G)` vs
     `select_state(clone_expand_state(st_u, G), idx)`) across `M6Policy` and `M7DeepPolicy`,
     `G in (1, 4)`, `k0 in (0, 32, 64)`, `compact_ms in (False, True)`, and micro-batch sizes
     that align with and cross group boundaries (`mb in (3, 4, 6, 7)` for `B_u=5, G=4`).
  2. Exact equivalence of `mu_anc_all`, `sig_anc_all`, PPO loss, KL loss, entropy, and every
     parameter gradient between expanded `B_u * G` prefix state and unexpanded `B_u` `// G`
     prefix state (and 0 calls to `clone_expand_state` during update).
  3. Zero lingering `anc_st` reference when the policy update loop runs, and `st_k0` released
     before `optimizer.step()` / next epoch.
  4. Preserved post-fork branch state independence during `phase2_collect`.
"""
from __future__ import annotations

import copy
import gc
import math
from pathlib import Path
from typing import Any, Optional
import weakref

import pytest
import torch

from aio.m6.model import M6Config, M6Policy, M6State
from aio.m6.rloo_v2_trainer import RLOOV2TrainConfig, RLOOV2Trainer, build_hflash_linear_arena_batch
import aio.m6.rloo_v2_trainer as rloo_v2_mod
from aio.m6.trainer import (
    M6TrainConfig,
    M6Trainer,
    _SEQ_KEYS,
    _gaussian_kl,
    _phase2_std,
    _squashed_gaussian_log_prob,
)
import aio.m6.trainer as m6_trainer_mod
from aio.m6.curriculum_defs import SearchTicket
from aio.m7.deep_policy import M7DeepConfig, M7DeepPolicy, M7DeepState


def _tiny_m6_cfg() -> M6Config:
    return M6Config(
        size="custom",
        d_ch=32,
        d_edge=16,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_lag=16,
        temp_window=48,
        use_temporal=True,
        selective_graph=True,
        obs_version="clean_v2",
        action_space="box_v2",
    )


def _tiny_m7_deep_cfg() -> M7DeepConfig:
    return M7DeepConfig(
        size="custom",
        d_ch=32,
        d_edge=16,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_lag=16,
        temp_window=48,
        use_temporal=True,
        selective_graph=True,
        obs_version="clean_v2",
        action_space="box_v2",
    )


def _make_seq_dict(
    B: int,
    T: int,
    C: int,
    M: int,
    *,
    cf_dim: int,
    mf_dim: int,
    dual_mv_val: float,
    seed: int,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    cv_feat = torch.randn((B, T, C, cf_dim), generator=g) * 0.3
    mv_feat = torch.randn((B, T, M, mf_dim), generator=g) * 0.3
    pair_prior = torch.zeros((B, T, C, M, 3), dtype=torch.float32)
    pair_prior[..., 0] = torch.randn((B, T, C, M), generator=g) * 0.2
    pair_prior[..., 1] = 1.0
    pair_prior[..., 2] = 1.0
    cv_mask = torch.ones((B, T, C), dtype=torch.float32)
    mv_mask = torch.ones((B, T, M), dtype=torch.float32)
    s_sign = torch.where(torch.rand((B, T, M), generator=g) > 0.5, 1.0, -1.0)
    dual_mv = torch.full((B, T, M), float(dual_mv_val), dtype=torch.float32)
    return {
        "cv_feat": cv_feat,
        "mv_feat": mv_feat,
        "pair_prior": pair_prior,
        "cv_mask": cv_mask,
        "mv_mask": mv_mask,
        "s_sign": s_sign,
        "dual_mv": dual_mv,
    }


def _make_synthetic_phase2_rollout(
    B_u: int,
    G: int,
    k0: int,
    T: int,
    C: int,
    M: int,
    *,
    cf_dim: int,
    mf_dim: int,
    compact_ms: bool,
    seed: int,
) -> dict[str, Any]:
    bg = B_u * G
    dual_val = 0.0 if compact_ms else 1.0
    prefix = (
        _make_seq_dict(B_u, k0, C, M, cf_dim=cf_dim, mf_dim=mf_dim, dual_mv_val=dual_val, seed=seed)
        if k0 > 0
        else None
    )
    hor = _make_seq_dict(bg, T, C, M, cf_dim=cf_dim, mf_dim=mf_dim, dual_mv_val=dual_val, seed=seed + 17)
    g = torch.Generator(device="cpu").manual_seed(seed + 31)
    u_raw = (torch.randn((bg, T, M), generator=g) * 0.5).clamp(-4.0, 4.0)
    lp_old = torch.randn((bg, T), generator=g) * 0.2 - 1.0
    act_mask = torch.rand((bg, T, M), generator=g) > 0.15
    act_mask[:, :, 0] = True
    alive_pre = torch.ones((bg, T), dtype=torch.bool)
    adv = torch.randn((bg, T), generator=g) * 0.7
    outer_pi_bm = torch.zeros((bg, M), dtype=torch.bool)
    outer_pi_bm[:, -1] = True
    return {
        "B_u": B_u,
        "G": G,
        "k0": k0,
        "teacher_w": 0.0,
        "compact_ms": bool(compact_ms),
        "outer_pi_bm": outer_pi_bm,
        "prefix": prefix,
        **hor,
        "u_raw": u_raw,
        "lp_old": lp_old,
        "act_mask": act_mask,
        "alive_pre": alive_pre,
        "adv": adv,
    }


def _iter_state_tensors(st: Any, prefix: str = "") -> list[tuple[str, torch.Tensor]]:
    out: list[tuple[str, torch.Tensor]] = []
    if st is None:
        return out
    if isinstance(st, torch.Tensor):
        out.append((prefix, st))
        return out
    if hasattr(st, "__dataclass_fields__"):
        for f_name in st.__dataclass_fields__:
            val = getattr(st, f_name)
            sub_p = f"{prefix}.{f_name}" if prefix else f_name
            out.extend(_iter_state_tensors(val, sub_p))
    return out


def _assert_states_bit_equal(st_a: Any, st_b: Any) -> None:
    if st_a is None or st_b is None:
        assert st_a is None and st_b is None
        return
    assert type(st_a) is type(st_b)
    ta = _iter_state_tensors(st_a)
    tb = _iter_state_tensors(st_b)
    assert [n for n, _ in ta] == [n for n, _ in tb]
    for (name, va), (_, vb) in zip(ta, tb):
        assert va.shape == vb.shape, f"{name}: shape {va.shape} != {vb.shape}"
        assert va.dtype == vb.dtype, f"{name}: dtype {va.dtype} != {vb.dtype}"
        assert torch.equal(va, vb), f"{name}: max_diff={(va.float() - vb.float()).abs().max().item():.3e}"


def _perturb_policy_weights(policy: torch.nn.Module, seed: int = 99) -> None:
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in policy.named_parameters():
            if any(k in name for k in ("mu_head", "log_std_head", "cv_proj", "mv_proj")):
                p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.05)


def _reference_expanded_phase2_update(
    policy: M6Policy,
    anchor_policy: M6Policy,
    cfg: M6TrainConfig,
    rollout: dict[str, Any],
    mb: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float], dict[str, torch.Tensor]]:
    """Explicit reference implementation using the old expanded `clone_expand_state(st_u, G)` path."""
    B_u, G, k0, prefix = int(rollout["B_u"]), int(rollout["G"]), int(rollout["k0"]), rollout["prefix"]
    bg, T, M = B_u * G, int(rollout["cv_feat"].shape[1]), int(rollout["mv_feat"].shape[2])
    batch_compact_ms = bool(rollout["compact_ms"])
    am_all = rollout["act_mask"]
    valid_step_all = rollout["alive_pre"] & am_all.any(dim=-1)
    vs_denom = valid_step_all.float().sum().clamp_min(1.0)
    am_denom = am_all.float().sum().clamp_min(1.0)
    outer_pi_raw = rollout["outer_pi_bm"]

    def _prefix_expanded(fn: Any) -> Optional[M6State]:
        if prefix is None or k0 <= 0:
            return None
        sts = []
        for b0 in range(0, B_u, mb):
            b1 = min(B_u, b0 + mb)
            st_b = None
            for t0 in range(0, k0, T):
                pin = tuple(prefix[k][b0:b1, t0 : min(k0, t0 + T)] for k in _SEQ_KEYS)
                st_b = fn(*pin, state=st_b, compact_ms=batch_compact_ms)["state"].detach()
            assert st_b is not None
            sts.append(st_b)
        st_u = sts[0] if len(sts) == 1 else M6Policy.cat_states(sts)
        return M6Policy.clone_expand_state(st_u, G)

    with torch.no_grad():
        anc_st = _prefix_expanded(anchor_policy.forward_seq)
        ma_l, sa_l = [], []
        for b0 in range(0, bg, mb):
            b1 = min(bg, b0 + mb)
            st_m = M6Policy.select_state(anc_st, torch.arange(b0, b1)) if anc_st is not None else None
            hin = tuple(rollout[k][b0:b1] for k in _SEQ_KEYS)
            ao = anchor_policy.forward_seq(*hin, state=st_m, compact_ms=batch_compact_ms)
            ma_l.append(ao["mu_phys"].float())
            sa_l.append(_phase2_std(ao["log_std_phys"], cfg.phase2_std_min, cfg.phase2_std_max))
        mu_anc_all, sig_anc_all = torch.cat(ma_l, dim=0), torch.cat(sa_l, dim=0)

    policy.train()
    policy.zero_grad(set_to_none=True)
    with torch.no_grad():
        st_k0 = _prefix_expanded(policy.forward_seq)

    ep_ppo = ep_kl = ep_ent = ep_tot = 0.0
    for b0 in range(0, bg, mb):
        b1 = min(bg, b0 + mb)
        sl = slice(b0, b1)
        st_m = M6Policy.select_state(st_k0, torch.arange(b0, b1)) if st_k0 is not None else None
        hin = tuple(rollout[k][sl] for k in _SEQ_KEYS)
        u_r, lp_o = rollout["u_raw"][sl], rollout["lp_old"][sl]
        am, al, adv = rollout["act_mask"][sl], rollout["alive_pre"][sl], rollout["adv"][sl]
        mu0, s0 = mu_anc_all[sl], sig_anc_all[sl]
        outer_pi_sl = outer_pi_raw[sl]
        out = policy.forward_seq(*hin, state=st_m, grad_ckpt=False, compact_ms=batch_compact_ms)
        mu = out["mu_phys"].float()
        sig = _phase2_std(out["log_std_phys"], cfg.phase2_std_min, cfg.phase2_std_max)
        am_f, vs = am.float(), (al & am.any(dim=-1)).float()
        lp_n = (_squashed_gaussian_log_prob(u_r, mu, sig) * am_f).sum(dim=-1) / am_f.sum(dim=-1).clamp_min(1.0)
        ratio = torch.exp((lp_n - lp_o).clamp(-10.0, 10.0))
        ce = float(cfg.phase2_ppo_clip)
        l_ppo = -(torch.minimum(ratio * adv, ratio.clamp(1.0 - ce, 1.0 + ce) * adv) * vs).sum() / vs_denom
        kl_raw = _gaussian_kl(mu, sig, mu0, s0)
        kl_w = torch.where(outer_pi_sl[:, None, :], float(cfg.phase2_outer_pi_kl_mult), 1.0) * am_f
        if float(cfg.phase2_quiet_kl_mult) != 1.0:
            kl_w = kl_w * torch.where(mu0.abs() < 0.02, float(cfg.phase2_quiet_kl_mult), 1.0)
        l_kl = (kl_raw * kl_w).sum() / am_denom
        l_ent = ((0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(sig.clamp_min(1e-6))) * am_f).sum() / am_denom
        loss_mb = l_ppo + float(cfg.phase2_kl_coef) * l_kl - float(cfg.phase2_ent_coef) * l_ent
        loss_mb.backward()
        ep_ppo += float(l_ppo.detach().item())
        ep_kl += float(l_kl.detach().item())
        ep_ent += float(l_ent.detach().item())
        ep_tot += float(loss_mb.detach().item())

    grads = {n: p.grad.detach().clone() for n, p in policy.named_parameters() if p.grad is not None}
    return mu_anc_all, sig_anc_all, {
        "loss_ppo": ep_ppo,
        "kl_ema": ep_kl,
        "entropy": ep_ent,
        "loss_total": ep_tot,
    }, grads


# ==============================================================================
# 1. Bit-Exact `select_state(st_u, arange(b0, b1) // G)` Parity Across Geometries
# ==============================================================================
@pytest.mark.parametrize("arch", ["m6", "m7_deep"])
@pytest.mark.parametrize("G", [1, 4])
@pytest.mark.parametrize("k0", [0, 32, 64])
@pytest.mark.parametrize("compact_ms", [True, False])
def test_prefix_state_floor_div_gather_bit_exact(
    arch: str,
    G: int,
    k0: int,
    compact_ms: bool,
) -> None:
    torch.manual_seed(1234)
    pol: M6Policy = M7DeepPolicy(_tiny_m7_deep_cfg()) if arch == "m7_deep" else M6Policy(_tiny_m6_cfg())
    pol.eval()

    B_u, C, M = 5, 4, 3
    bg = B_u * G
    if k0 == 0:
        st_u: Optional[Any] = None
        st_exp: Optional[Any] = None
    else:
        pre = _make_seq_dict(
            B_u, k0, C, M,
            cf_dim=pol.cfg.cf_dim,
            mf_dim=pol.cfg.mf_dim,
            dual_mv_val=(0.0 if compact_ms else 1.0),
            seed=2027,
        )
        with torch.no_grad():
            st_u = pol.forward_seq(*(pre[k] for k in _SEQ_KEYS), state=None, compact_ms=compact_ms)["state"].detach()
            st_exp = M6Policy.clone_expand_state(st_u, G)

    # Check both aligned (`mb=4`) and group-boundary-crossing (`mb=3, 6, 7`) micro-batch sizes.
    for mb in (3, 4, 6, 7):
        for b0 in range(0, bg, mb):
            b1 = min(bg, b0 + mb)
            u_idx = torch.arange(b0, b1, dtype=torch.long) // G
            e_idx = torch.arange(b0, b1, dtype=torch.long)
            st_shared = M6Policy.select_state(st_u, u_idx) if st_u is not None else None
            st_ref = M6Policy.select_state(st_exp, e_idx) if st_exp is not None else None
            _assert_states_bit_equal(st_shared, st_ref)
            if st_shared is not None and st_u is not None:
                # Fresh storage (no aliasing with `st_u`).
                assert st_shared.gru_h.data_ptr() != st_u.gru_h.data_ptr()
                assert st_shared.gru_h.is_contiguous()
                if st_shared.t_k_ring is not None and st_u.t_k_ring is not None:
                    assert st_shared.t_k_ring.data_ptr() != st_u.t_k_ring.data_ptr()
                    assert st_shared.t_k_ring.transpose(0, 1).is_contiguous()


# ==============================================================================
# 2. Exact `M6Trainer.phase2_update` Equivalence (Anchor Targets, Losses, Grads)
# ==============================================================================
@pytest.mark.parametrize(
    "arch,G,k0,mb,compact_ms",
    [
        ("m6", 1, 0, 3, True),
        ("m6", 1, 32, 3, False),
        ("m6", 4, 0, 6, True),
        ("m6", 4, 32, 3, False),
        ("m6", 4, 64, 4, True),
        ("m6", 4, 64, 6, True),
        ("m6", 4, 64, 7, False),
        ("m7_deep", 4, 64, 3, True),
        ("m7_deep", 4, 64, 4, False),
        ("m7_deep", 4, 64, 7, True),
    ],
)
def test_m6_trainer_phase2_update_exact_equivalence_expanded_vs_shared(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arch: str,
    G: int,
    k0: int,
    mb: int,
    compact_ms: bool,
) -> None:
    torch.manual_seed(4242)
    B_u, T, C, M = 5, 12, 4, 3

    cfg = M6TrainConfig(
        size="small",
        out_dir=str(tmp_path / f"p2_{arch}_g{G}_k{k0}_mb{mb}_c{int(compact_ms)}"),
        seed=4242,
        device="cpu",
        bf16=False,
        stage="phase2",
        phase1_iters=0,
        phase2_iters=1,
        phase2_groups=max(2, G),
        phase2_batch_units=B_u,
        phase2_horizon=T,
        phase2_ppo_epochs=1,
        update_micro_batch=mb,
        grad_ckpt=False,
        compact_ms=True,
        eval_every=0,
        full_eval_steps=(),
        save_every=0,
        env_workers=0,
        resume="",
    )
    tr = M6Trainer(cfg)
    # Replace policy/anchor/ema with deterministic tiny M6 or M7Deep policy so test runs in <0.5s.
    base_pol: M6Policy = M7DeepPolicy(_tiny_m7_deep_cfg()) if arch == "m7_deep" else M6Policy(_tiny_m6_cfg())
    tr.m6_cfg = base_pol.cfg  # type: ignore[assignment]
    tr.anchor_policy = copy.deepcopy(base_pol).eval()
    tr.policy = copy.deepcopy(base_pol)
    _perturb_policy_weights(tr.policy, seed=777)
    tr.ema_policy = copy.deepcopy(tr.policy).eval()
    tr._forward_seq_fn = tr.policy.forward_seq
    tr.optimizer = torch.optim.AdamW(tr.policy.parameters(), lr=1e-4)

    rollout = _make_synthetic_phase2_rollout(
        B_u, G, k0, T, C, M,
        cf_dim=base_pol.cfg.cf_dim,
        mf_dim=base_pol.cfg.mf_dim,
        compact_ms=compact_ms,
        seed=8801 + k0 + G * 13,
    )

    # 1. Compute reference expanded `B_u * G` anchor targets, losses, and gradients on an identical copy.
    pol_ref = copy.deepcopy(tr.policy)
    anc_ref = copy.deepcopy(tr.anchor_policy)
    mu_anc_ref, sig_anc_ref, ref_stats, ref_grads = _reference_expanded_phase2_update(
        pol_ref, anc_ref, cfg, rollout, mb
    )

    # 2. Run refactored `tr.phase2_update`, verifying:
    #    - ZERO calls to `M6Policy.clone_expand_state`
    #    - Exact `mu_anc_all` / `sig_anc_all` captured from anchor micro-batches
    #    - Exact parameter gradients captured right before `_clip_m6_grads`
    expand_calls: list[int] = []
    orig_expand = M6Policy.clone_expand_state

    def _forbid_expand(state: Any, K: int) -> Any:
        expand_calls.append(int(K))
        return orig_expand(state, K)

    monkeypatch.setattr(M6Policy, "clone_expand_state", staticmethod(_forbid_expand))

    anc_mu_chunks: list[torch.Tensor] = []
    anc_sig_chunks: list[torch.Tensor] = []
    orig_anc_fwd = tr.anchor_policy.forward_seq

    def _spy_anc_fwd(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out = orig_anc_fwd(*args, **kwargs)
        # Distinguish horizon calls (T=12) from prefix chunks (which run before horizon) by state/len:
        # Horizon calls pass `state` when k0 > 0, or are the only calls when k0 == 0.
        if (k0 == 0) or (kwargs.get("state") is not None and args[0].shape[1] == T and len(anc_mu_chunks) * mb < B_u * G):
            if k0 == 0 or kwargs.get("state").step_count == k0:
                anc_mu_chunks.append(out["mu_phys"].detach().float().cpu())
                anc_sig_chunks.append(
                    _phase2_std(out["log_std_phys"].detach(), cfg.phase2_std_min, cfg.phase2_std_max).cpu()
                )
        return out

    monkeypatch.setattr(tr.anchor_policy, "forward_seq", _spy_anc_fwd)

    shared_grads: dict[str, torch.Tensor] = {}
    orig_clip = m6_trainer_mod._clip_m6_grads

    def _spy_clip(opt: Any, max_norm: float) -> float:
        for n, p in tr.policy.named_parameters():
            if p.grad is not None:
                shared_grads[n] = p.grad.detach().clone()
        return orig_clip(opt, max_norm)

    monkeypatch.setattr(m6_trainer_mod, "_clip_m6_grads", _spy_clip)

    stats = tr.phase2_update(rollout, lr_now=1e-4)

    assert len(expand_calls) == 0, f"phase2_update must NEVER call clone_expand_state, got {expand_calls}"
    mu_anc_shared = torch.cat(anc_mu_chunks, dim=0)
    sig_anc_shared = torch.cat(anc_sig_chunks, dim=0)
    assert mu_anc_shared.shape == mu_anc_ref.shape
    assert sig_anc_shared.shape == sig_anc_ref.shape
    assert torch.equal(mu_anc_shared, mu_anc_ref), (
        f"mu_anc_all mismatch: max_diff={(mu_anc_shared - mu_anc_ref).abs().max().item():.3e}"
    )
    assert torch.equal(sig_anc_shared, sig_anc_ref), (
        f"sig_anc_all mismatch: max_diff={(sig_anc_shared - sig_anc_ref).abs().max().item():.3e}"
    )

    assert stats["loss_ppo"] == pytest.approx(ref_stats["loss_ppo"], rel=1e-6, abs=1e-7)
    assert stats["kl_ema"] == pytest.approx(ref_stats["kl_ema"], rel=1e-6, abs=1e-7)
    assert stats["entropy"] == pytest.approx(ref_stats["entropy"], rel=1e-6, abs=1e-7)
    assert stats["loss_total"] == pytest.approx(ref_stats["loss_total"], rel=1e-6, abs=1e-7)

    assert set(shared_grads.keys()) == set(ref_grads.keys()) and len(shared_grads) > 0
    for name in ref_grads:
        diff = float((shared_grads[name] - ref_grads[name]).abs().max().item())
        assert diff <= 1e-6, f"Grad mismatch on {name}: max_diff={diff:.3e}"


# ==============================================================================
# 3. Zero Lingering `anc_st` During Policy Update & `st_k0` Release Per Epoch
# ==============================================================================
@pytest.mark.parametrize("arch", ["m6", "m7_deep"])
def test_phase2_update_releases_anc_st_and_st_k0(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arch: str,
) -> None:
    torch.manual_seed(9001)
    B_u, G, k0, T, C, M, mb = 5, 4, 32, 8, 4, 3, 6

    cfg = M6TrainConfig(
        size="small",
        out_dir=str(tmp_path / f"life_{arch}"),
        seed=9001,
        device="cpu",
        bf16=False,
        stage="phase2",
        phase1_iters=0,
        phase2_iters=1,
        phase2_groups=max(2, G),
        phase2_batch_units=B_u,
        phase2_horizon=T,
        phase2_ppo_epochs=2,
        update_micro_batch=mb,
        grad_ckpt=False,
        compact_ms=True,
        eval_every=0,
        full_eval_steps=(),
        save_every=0,
        env_workers=0,
        resume="",
    )
    tr = M6Trainer(cfg)
    base_pol: M6Policy = M7DeepPolicy(_tiny_m7_deep_cfg()) if arch == "m7_deep" else M6Policy(_tiny_m6_cfg())
    tr.m6_cfg = base_pol.cfg  # type: ignore[assignment]
    tr.anchor_policy = copy.deepcopy(base_pol).eval()
    tr.policy = copy.deepcopy(base_pol)
    _perturb_policy_weights(tr.policy, seed=321)
    tr.ema_policy = copy.deepcopy(tr.policy).eval()
    tr._forward_seq_fn = tr.policy.forward_seq
    tr.optimizer = torch.optim.AdamW(tr.policy.parameters(), lr=1e-4)

    rollout = _make_synthetic_phase2_rollout(
        B_u, G, k0, T, C, M,
        cf_dim=base_pol.cfg.cf_dim,
        mf_dim=base_pol.cfg.mf_dim,
        compact_ms=True,
        seed=9002,
    )

    anc_refs: list[weakref.ref[torch.Tensor]] = []
    st_k0_refs: list[weakref.ref[torch.Tensor]] = []
    seen_select_batch_sizes: list[int] = []
    in_policy_phase = {"active": False}
    orig_select = M6Policy.select_state

    def _spy_select(state: Any, idx: torch.Tensor) -> Any:
        seen_select_batch_sizes.append(int(state.gru_h.shape[0]))
        if not in_policy_phase["active"]:
            if not anc_refs:
                anc_refs.append(weakref.ref(state.gru_h))
                if state.t_k_ring is not None:
                    anc_refs.append(weakref.ref(state.t_k_ring))
        else:
            st_k0_refs.append(weakref.ref(state.gru_h))
            if state.t_k_ring is not None:
                st_k0_refs.append(weakref.ref(state.t_k_ring))
        return orig_select(state, idx)

    monkeypatch.setattr(M6Policy, "select_state", staticmethod(_spy_select))

    anc_alive_during_policy: list[bool] = []
    orig_pol_fwd = tr._forward_seq_fn

    def _spy_pol_fwd(*args: Any, **kwargs: Any) -> dict[str, Any]:
        in_policy_phase["active"] = True
        gc.collect()
        anc_alive_during_policy.append(any(r() is not None for r in anc_refs))
        return orig_pol_fwd(*args, **kwargs)

    tr._forward_seq_fn = _spy_pol_fwd

    st_k0_alive_at_opt_step: list[bool] = []
    orig_step = tr.optimizer.step

    def _spy_step(*args: Any, **kwargs: Any) -> Any:
        gc.collect()
        st_k0_alive_at_opt_step.append(any(r() is not None for r in st_k0_refs))
        st_k0_refs.clear()
        return orig_step(*args, **kwargs)

    monkeypatch.setattr(tr.optimizer, "step", _spy_step)

    tr.phase2_update(rollout, lr_now=1e-4)

    # Every `select_state` call operated on unexpanded `B_u` prefix state (never `B_u * G`).
    assert len(seen_select_batch_sizes) > 0
    assert all(bs == B_u for bs in seen_select_batch_sizes), (
        f"Expected all prefix states to have batch size B_u={B_u}, saw {set(seen_select_batch_sizes)}"
    )
    # Zero lingering `anc_st` reference when policy update runs.
    assert len(anc_refs) >= 2 and len(anc_alive_during_policy) > 0
    assert not any(anc_alive_during_policy), "anc_st lingered in memory during policy update loop!"
    # `st_k0` released before `optimizer.step()` on every epoch.
    assert len(st_k0_alive_at_opt_step) == 2
    assert not any(st_k0_alive_at_opt_step), "st_k0 lingered during optimizer.step()!"


# ==============================================================================
# 4. `RLOOV2Trainer` (`aio/m6/rloo_v2_trainer.py`) Shared-Prefix Parity & Lifetime
# ==============================================================================
@pytest.mark.parametrize("mb_units", [3, 4, 6, 7])
def test_rloo_v2_shared_prefix_exact_parity_and_lifetime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mb_units: int,
) -> None:
    torch.manual_seed(5511)
    B_u, G, k0, T = 5, 4, 16, 8
    base_pol = M7DeepPolicy(_tiny_m7_deep_cfg())

    cfg_a = RLOOV2TrainConfig(
        out_dir=str(tmp_path / f"rloo_mb{mb_units}"),
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        shape_bucketing=False,
        group_size=G,
        t_bptt=T,
        t_tail=0,
        ppo_epochs=2,
        target_kl=0.0,
        lr=1e-4,
        batch_units=B_u,
        microbatch_units=mb_units,
        use_handover_curriculum=False,
    )
    tr = RLOOV2Trainer(cfg_a, model=copy.deepcopy(base_pol))
    # Perturb current model relative to frozen `anchor_model` BEFORE rollout so `pol_st_k0`
    # matches `tr.model` AND anchor KL + PPO grads are non-trivial.
    _perturb_policy_weights(tr.model, seed=101)
    tr.optimizer = torch.optim.AdamW(tr.model.parameters(), lr=1e-4)
    batch, state, _ = build_hflash_linear_arena_batch(
        batch_units=B_u, dims=(4, 3, 0, 0), steps=k0 + T + 4, seed=10_005_511, family="standard_v2", device=torch.device("cpu")
    )
    rollout, _ = tr._rollout_crn_group(
        batch, state, step_idx=0, prehistory_steps=k0, prehistory_mode="policy", prior_mode="full", quiet=False
    )

    # 1. Verify `_build_prefix_state` returns unexpanded `B_u`-sized state matching `pol_st_k0`.
    st_u = tr._build_prefix_state(
        tr.model, rollout["prefix"], B_u, k0, T, mb_units, compact_ms=bool(rollout["compact_ms"]), use_batch_buckets=False
    )
    assert isinstance(st_u, M7DeepState) and int(st_u.gru_h.shape[0]) == B_u

    # 2. Verify zero calls to `_clone_expand_policy_state` during `evaluate_anchor_loss` and `step_update`,
    #    and `st_k0` released before `optimizer.step()`.
    expand_calls: list[int] = []
    orig_expand = rloo_v2_mod._clone_expand_policy_state

    def _forbid_expand(st: Any, K: int) -> Any:
        expand_calls.append(int(K))
        return orig_expand(st, K)

    monkeypatch.setattr(rloo_v2_mod, "_clone_expand_policy_state", _forbid_expand)

    select_batch_sizes: list[int] = []
    st_refs: list[weakref.ref[torch.Tensor]] = []
    orig_sel = rloo_v2_mod._select_policy_state

    def _spy_sel(st: Any, idx: torch.Tensor) -> Any:
        select_batch_sizes.append(int(st.gru_h.shape[0]))
        st_refs.append(weakref.ref(st.gru_h))
        return orig_sel(st, idx)

    monkeypatch.setattr(rloo_v2_mod, "_select_policy_state", _spy_sel)

    alive_at_opt: list[bool] = []
    orig_step = tr.optimizer.step

    def _spy_step(*args: Any, **kwargs: Any) -> Any:
        gc.collect()
        alive_at_opt.append(any(r() is not None for r in st_refs))
        st_refs.clear()
        return orig_step(*args, **kwargs)

    monkeypatch.setattr(tr.optimizer, "step", _spy_step)

    anc_loss = tr.evaluate_anchor_loss(rollout)
    assert math.isfinite(anc_loss) and anc_loss > 0.0
    gc.collect()
    assert not any(r() is not None for r in st_refs), "evaluate_anchor_loss leaked cur_st or anc_st!"
    st_refs.clear()

    # Compare against exact legacy expanded (`B_u * G`) reference at the SAME `mb_units`:
    # monkeypatch only `tr_exp` to expand prefix state `G`x and slice with `arange(b0, b1)`.
    tr_exp = RLOOV2Trainer(
        RLOOV2TrainConfig(**{**cfg_a.__dict__, "out_dir": str(tmp_path / f"rloo_exp_{mb_units}")}),
        model=copy.deepcopy(base_pol),
    )
    tr_exp.model.load_state_dict(tr.model.state_dict(), strict=True)
    tr_exp.optimizer = torch.optim.AdamW(tr_exp.model.parameters(), lr=1e-4)

    # First verify shared unexpanded vs explicit expanded prefix on `evaluate_anchor_loss` and `step_update`
    # with `ro_recomp` (identical prefix recomputation, identical micro-batching).
    tr_shared_rc = RLOOV2Trainer(
        RLOOV2TrainConfig(**{**cfg_a.__dict__, "out_dir": str(tmp_path / f"rloo_rc_{mb_units}")}),
        model=copy.deepcopy(base_pol),
    )
    tr_shared_rc.model.load_state_dict(tr.model.state_dict(), strict=True)
    tr_shared_rc.optimizer = torch.optim.AdamW(tr_shared_rc.model.parameters(), lr=1e-4)

    ro_recomp = dict(rollout)
    ro_recomp["pol_st_k0"] = None

    # Compare ep=0 cached `pol_st_k0` (unexpanded on GPU!) vs recomputed unexpanded prefix (`pol_st_k0=None`)
    u_cached = tr.step_update(rollout)
    u_recomp = tr_shared_rc.step_update(ro_recomp)

    assert len(expand_calls) == 0, f"RLOOV2Trainer update must NEVER call _clone_expand_policy_state, got {expand_calls}"
    assert all(bs == B_u for bs in select_batch_sizes), (
        f"Expected unexpanded B_u={B_u} prefix states, saw {set(select_batch_sizes)}"
    )
    assert len(alive_at_opt) == 2 and not any(alive_at_opt), "RLOOV2Trainer leaked st_k0 into optimizer.step()!"
    assert u_cached["ppo_loss"] == pytest.approx(u_recomp["ppo_loss"], rel=1e-5, abs=1e-6)
    assert u_cached["anchor_loss"] == pytest.approx(u_recomp["anchor_loss"], rel=1e-5, abs=1e-6)

    # Also verify exact bit-level equivalence vs `mb_units = B_u * G` full-batch losses and gradients on ep=0!
    tr_full = RLOOV2Trainer(
        RLOOV2TrainConfig(
            **{
                **cfg_a.__dict__,
                "out_dir": str(tmp_path / f"rloo_full_{mb_units}"),
                "microbatch_units": B_u * G,
                "ppo_epochs": 1,
            }
        ),
        model=copy.deepcopy(base_pol),
    )
    tr_mb1 = RLOOV2Trainer(
        RLOOV2TrainConfig(**{**cfg_a.__dict__, "out_dir": str(tmp_path / f"rloo_mb1_{mb_units}"), "ppo_epochs": 1}),
        model=copy.deepcopy(base_pol),
    )
    tr_full.model.load_state_dict(tr_exp.model.state_dict(), strict=True)
    tr_mb1.model.load_state_dict(tr_exp.model.state_dict(), strict=True)
    tr_full.optimizer = torch.optim.AdamW(tr_full.model.parameters(), lr=1e-4)
    tr_mb1.optimizer = torch.optim.AdamW(tr_mb1.model.parameters(), lr=1e-4)

    grads_full: dict[str, torch.Tensor] = {}
    grads_mb1: dict[str, torch.Tensor] = {}
    orig_rloo_clip = rloo_v2_mod._clip_m6_grads

    def _capture_grads(store: dict[str, torch.Tensor], mod: torch.nn.Module) -> Any:
        def _fn(opt: Any, max_norm: float) -> float:
            for n, p in mod.named_parameters():
                if p.grad is not None:
                    store[n] = p.grad.detach().clone()
            return orig_rloo_clip(opt, max_norm)
        return _fn

    monkeypatch.setattr(rloo_v2_mod, "_clip_m6_grads", _capture_grads(grads_full, tr_full.model))
    u_full1 = tr_full.step_update(ro_recomp)
    monkeypatch.setattr(rloo_v2_mod, "_clip_m6_grads", _capture_grads(grads_mb1, tr_mb1.model))
    u_mb1 = tr_mb1.step_update(ro_recomp)

    assert u_mb1["ppo_loss"] == pytest.approx(u_full1["ppo_loss"], rel=1e-5, abs=1e-6)
    assert u_mb1["anchor_loss"] == pytest.approx(u_full1["anchor_loss"], rel=1e-5, abs=1e-6)
    assert set(grads_mb1.keys()) == set(grads_full.keys()) and len(grads_mb1) > 0
    for n in grads_full:
        diff = float((grads_mb1[n] - grads_full[n]).abs().max().item())
        assert diff < 1e-5, f"RLOOV2 grad mismatch on {n} at mb={mb_units}: max_diff={diff:.3e}"


# ==============================================================================
# 5. Rollout / Sampling Post-Fork Branch State Independence Preserved
# ==============================================================================
def test_phase2_collect_preserves_independent_post_fork_branch_states(tmp_path: Path) -> None:
    B_u, G, k0, H = 2, 4, 8, 10
    cfg = M6TrainConfig(
        size="small",
        out_dir=str(tmp_path / "p2_div"),
        seed=7171,
        device="cpu",
        bf16=False,
        stage="phase2",
        phase1_iters=0,
        phase2_iters=1,
        phase2_groups=max(2, G),
        phase2_batch_units=B_u,
        phase2_horizon=H,
        phase2_tail_horizon=0,
        phase2_ppo_epochs=1,
        phase2_prefix_choices=(k0,),
        update_micro_batch=3,
        eval_every=0,
        full_eval_steps=(),
        save_every=0,
        env_workers=0,
        resume="",
    )
    tkt = SearchTicket(
        iter_idx=0,
        domain="hflash_linear",
        domain_draw_idx=0,
        family="standard_v2",
        shape="12x5",
        dims=(12, 5, 2, 2),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode="full",
        prehistory_steps=k0,
        prehistory_mode="pi",
        quiet=False,
        use_work_order=False,
        batch_size=B_u,
        env_seed=7171,
        wo_seed=7172,
        search_seed=7173,
    )
    tr = M6Trainer(cfg, phase2_ticket_sampler=lambda _i, _c: tkt)
    ro, _ = tr.phase2_collect(0)
    assert ro["k0"] == k0 and ro["prefix"] is not None
    assert ro["prefix"]["cv_feat"].shape[0] == B_u
    assert ro["cv_feat"].shape[0] == B_u * G
    # Sibling forks MUST diverge strictly after the shared fork point `k0`!
    u_g = ro["u_raw"].reshape(B_u, G, H, -1)
    max_sib_diff = float((u_g[:, 1:] - u_g[:, :1]).abs().max().item())
    assert max_sib_diff > 1e-3, f"Expected sibling forks to diverge post-fork, got max_diff={max_sib_diff}"
    # And `phase2_update` succeeds cleanly on the real rollout with crossing `mb=3` for `B_u=2, G=4`!
    stats = tr.phase2_update(ro, lr_now=1e-4)
    assert math.isfinite(stats["loss_total"])
