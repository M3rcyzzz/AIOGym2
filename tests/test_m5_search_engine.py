"""Unit & integration tests for Swarm Line C (`aio/m5_search/replay_reanalyze.py`,
`aio/m5_search/engine.py`, `scripts/train_m5_search.py`).

Provides self-contained test-only mocks for Line A (`fork_search`) and Line B
(`policy_init`, `twohot_critic`) whenever those modules are not yet merged into the
worktree, so tests run 100% green both pre-merge and post-merge with ZERO dummy files
in `aio/m5_search/`.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import importlib.util
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import types
from typing import Any, Mapping, Optional, Sequence, Union

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from aio.m4.core_v5 import M5Config, M5Policy, M5State, m5_model_name, m5_model_size
from aio.m4.m5_controller import (
    build_prior_v2_from_public_obs,
    compute_public_write_auth_and_clip,
    load_m5_deploy_checkpoint,
)
from aio.m4.m5_trainer import (
    M5_FROZEN_EVAL_MECH_PLANTS,
    M5_TRAIN_SEED_MAX,
    M5_TRAIN_SEED_MIN,
    save_torch_atomic,
)
from aio.m4.obs_v2 import (
    OBS_CONTRACT_V2_VERSION,
    ObsV2State,
    ObsV2Step,
    build_obs_v2_from_public_obs,
    init_obs_v2_state,
)
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.plants import prior as PR
from hflash.work_order import WorkOrderRecipe, compile_work_order
from monitoring.train_status import _downsample_train_metrics


# ==============================================================================
# Local Test-Only Fakes for Line A & Line B (Registered ONLY if Pre-Merge)
# ==============================================================================
def _fake_symlog(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return torch.sign(xf) * torch.log1p(xf.abs())


def _fake_symexp(z: torch.Tensor) -> torch.Tensor:
    zf = z.float()
    return torch.sign(zf) * torch.expm1(zf.abs())


def _fake_apply_safe_near_zero_action_init(
    policy: M5Policy,
    *,
    gain: float = 0.001,
    init_log_std: float = -2.0,
) -> dict[str, float]:
    heads = [policy.mu_head, policy.act_init_head] + [rb.act_proj for rb in policy.refine_steps]
    with torch.no_grad():
        for h in heads:
            d_in = max(1, int(h.in_features))
            nn.init.normal_(h.weight, mean=0.0, std=float(gain) / math.sqrt(float(d_in)))
            if h.bias is not None:
                nn.init.zeros_(h.bias)
    return {"gain": float(gain), "init_log_std": float(init_log_std)}


def _fake_export_deploy_actor_checkpoint(
    policy: M5Policy,
    path: Union[str, Path],
    *,
    meta: Optional[dict[str, Any]] = None,
) -> Path:
    banned = ("critic", "value_head", "priv", "aux", "ema", "search", "oracle", "teacher", "price", "sysid")
    sd = {}
    for k, v in policy.state_dict().items():
        lk = k.lower()
        for b in banned:
            if b in lk:
                raise ValueError(f"Forbidden key in deploy export: {k}")
        sd[k] = v.detach().cpu().clone()
    cfg_dict = policy.cfg.to_dict()
    payload = {
        "policy_state_dict": sd,
        "state_dict": sd,
        "cfg": cfg_dict,
        "config": cfg_dict,
        "obs_contract": OBS_CONTRACT_V2_VERSION,
        "model_name": m5_model_name(policy.cfg),
        "params": m5_model_size(policy.cfg),
        "meta": dict(meta or {}),
    }
    out_p = Path(path).expanduser()
    save_torch_atomic(out_p, payload)
    return out_p


class _FakeSymlogTwoHotValueHead(nn.Module):
    def __init__(self, d_ch: int, *, num_bins: int = 33, min_symlog: float = -10.0, max_symlog: float = 10.0) -> None:
        super().__init__()
        self.d_ch = int(d_ch)
        self.num_bins = int(num_bins)
        self.register_buffer("bins", torch.linspace(min_symlog, max_symlog, self.num_bins, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(2 * self.d_ch + 2, 64),
            nn.SiLU(),
            nn.Linear(64, self.num_bins),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward_from_state(self, policy: M5Policy, state: M5State, obs_v2: Optional[ObsV2Step] = None) -> torch.Tensor:
        ctx_cv = state.cached_ctx_cv.float().mean(dim=1)
        ctx_mv = state.cached_ctx_mv.float().mean(dim=1)
        if obs_v2 is not None:
            e_m = obs_v2.err_eff.float().abs().mean(dim=1, keepdim=True)
            v_m = (obs_v2.viol_lo.float().clamp_min(0.0) + obs_v2.viol_hi.float().clamp_min(0.0)).mean(
                dim=1, keepdim=True
            )
        else:
            e_m = ctx_cv.new_zeros((ctx_cv.shape[0], 1))
            v_m = ctx_cv.new_zeros((ctx_cv.shape[0], 1))
        feat = torch.cat((ctx_cv, ctx_mv, e_m, v_m), dim=-1)
        return self.net(feat)

    def predict_value(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        return _fake_symexp((probs * self.bins.to(probs.device)).sum(dim=-1))

    def loss(self, logits: torch.Tensor, target_raw: torch.Tensor) -> torch.Tensor:
        bins = self.bins.to(device=logits.device, dtype=torch.float32)
        z = _fake_symlog(target_raw.float()).clamp(bins[0], bins[-1])
        idx_lo = (torch.searchsorted(bins, z, right=True) - 1).clamp(0, self.num_bins - 2)
        idx_hi = idx_lo + 1
        w_hi = ((z - bins[idx_lo]) / (bins[idx_hi] - bins[idx_lo]).clamp_min(1e-8)).clamp(0.0, 1.0)
        w_lo = 1.0 - w_hi
        twohot = torch.zeros_like(logits.float())
        twohot.scatter_(-1, idx_lo.unsqueeze(-1), w_lo.unsqueeze(-1))
        twohot.scatter_(-1, idx_hi.unsqueeze(-1), w_hi.unsqueeze(-1))
        logp = F.log_softmax(logits.float(), dim=-1)
        return -(twohot.detach() * logp).sum(dim=-1).mean()


class _FakeM5SearchTrainWrapper(nn.Module):
    def __init__(self, cfg: M5Config, *, num_bins: int = 33, safe_init_gain: float = 0.001) -> None:
        super().__init__()
        self.cfg = cfg
        self.policy = M5Policy(cfg)
        _fake_apply_safe_near_zero_action_init(self.policy, gain=safe_init_gain)
        self.value_head = _FakeSymlogTwoHotValueHead(cfg.d_ch, num_bins=num_bins)
        self.ema_policy = copy.deepcopy(self.policy).eval()
        for p in self.ema_policy.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update_ema(self, tau: float = 0.05) -> None:
        for pe, pc in zip(self.ema_policy.parameters(), self.policy.parameters()):
            pe.data.lerp_(pc.data, float(tau))
        self.ema_policy.eval()

    def bootstrap_weight(self, recent_val_ce: Optional[float], max_weight: float = 0.5) -> float:
        if recent_val_ce is None or not math.isfinite(float(recent_val_ce)):
            return 0.0
        ce = float(recent_val_ce)
        if ce >= 3.5:
            return 0.0
        if ce <= 1.5:
            return float(max_weight)
        t = (3.5 - ce) / 2.0
        return float(max_weight) * (t * t * (3.0 - 2.0 * t))


@dataclass
class _FakeSearchConfig:
    n_candidates: int = 8
    cem_rounds: int = 1
    macro_len: int = 4
    horizon_ticks: int = 16
    gamma: float = 0.985
    n_belief_worlds: int = 2
    bootstrap_weight: float = 0.0
    guard_mode: str = "adaptive_fast"
    use_bf16: bool = False


@dataclass
class _FakeForkSearchResult:
    cand_actions_t0: torch.Tensor
    cand_macro: torch.Tensor
    cand_q: torch.Tensor
    cand_rollout_cost: torch.Tensor
    cand_tail_value: torch.Tensor
    cand_survived: torch.Tensor
    cand_survival_ticks: torch.Tensor
    cand_weights: torch.Tensor
    sample_confidence: torch.Tensor
    best_idx: torch.Tensor
    best_action: torch.Tensor
    orig_q: torch.Tensor
    best_q: torch.Tensor
    improvement_over_orig: torch.Tensor
    target_value: torch.Tensor
    elite_macro: torch.Tensor
    belief_weights: torch.Tensor
    belief_entropy: torch.Tensor
    cand_kinds: tuple[str, ...]
    stats: dict[str, float]


def _make_fake_search_fn(
    *,
    target_action_val: float = 0.45,
    improv_val: float = 1.25,
    conf_val: float = 0.9,
    call_log: Optional[list[dict[str, Any]]] = None,
):
    """Build a deterministic fake `search_at_fork` matching the exact locked Line A signature."""

    def _fake_search_at_fork(
        policy: M5Policy,
        batch: Any,
        sim_state: Any,
        obs_state: Optional[ObsV2State] = None,
        m5_state: Optional[M5State] = None,
        prev_req: Optional[torch.Tensor] = None,
        prior: Optional[torch.Tensor] = None,
        dt: Optional[torch.Tensor] = None,
        *,
        fork_tick: int = 0,
        cfg: Optional[Any] = None,
        unpaired_obs: bool = False,
        search_seed: int = 0,
        calm: bool = False,
        value_head: Optional[Any] = None,
        elite_macro_prev: Optional[torch.Tensor] = None,
        prefix_exec_actions: Optional[torch.Tensor] = None,
        prefix_true_obs_y: Optional[torch.Tensor] = None,
        prefix_valid_cv: Optional[torch.Tensor] = None,
        device: Optional[Union[str, torch.device]] = None,
        max_parallel_envs: int = 4096,
    ) -> _FakeForkSearchResult:
        dev = torch.device(device) if device is not None else torch.device("cpu")
        b = int(batch.n)
        nmv = int(batch.nmv)
        k = int(getattr(cfg, "n_candidates", 6)) if cfg is not None else 6
        l_mac = int(getattr(cfg, "macro_len", 4)) if cfg is not None else 4
        w = int(getattr(cfg, "n_belief_worlds", 2)) if cfg is not None else 2
        h_ticks = int(getattr(cfg, "horizon_ticks", 16)) if cfg is not None else 16

        if call_log is not None:
            call_log.append(
                {
                    "b": b,
                    "ncv": int(batch.ncv),
                    "nmv": nmv,
                    "fork_tick": int(fork_tick),
                    "unpaired_obs": bool(unpaired_obs),
                    "search_seed": int(search_seed),
                    "bootstrap_weight": float(getattr(cfg, "bootstrap_weight", 0.0)),
                    "has_elite_prev": elite_macro_prev is not None,
                    "elite_prev_clone": elite_macro_prev.detach().cpu().clone() if elite_macro_prev is not None else None,
                    "m5_tick": int(m5_state.tick) if m5_state is not None else -1,
                    "m5_ctx_cv": m5_state.cached_ctx_cv.detach().cpu().clone() if m5_state is not None else None,
                    "prefix_act_shape": tuple(prefix_exec_actions.shape) if prefix_exec_actions is not None else None,
                    "prefix_y_shape": tuple(prefix_true_obs_y.shape) if prefix_true_obs_y is not None else None,
                    "prefix_v_shape": tuple(prefix_valid_cv.shape) if prefix_valid_cv is not None else None,
                }
            )

        cand_t0 = torch.zeros((b, k, nmv), device=dev, dtype=torch.float32)
        cand_t0[:, 0, :] = -0.35
        cand_t0[:, 1, :] = float(target_action_val)
        for j in range(2, k):
            cand_t0[:, j, :] = -0.2 + 0.05 * float(j)

        cand_macro = cand_t0.unsqueeze(2).expand(b, k, l_mac, nmv).clone()
        cand_q = torch.full((b, k), -5.0, device=dev, dtype=torch.float32)
        cand_q[:, 0] = -4.0
        cand_q[:, 1] = -4.0 + float(improv_val)

        cand_w = torch.zeros((b, k), device=dev, dtype=torch.float32)
        cand_w[:, 1] = 0.85
        cand_w[:, 0] = 0.15

        best_idx = torch.ones((b,), device=dev, dtype=torch.long)
        orig_q = cand_q[:, 0].clone()
        best_q = cand_q[:, 1].clone()
        improv = best_q - orig_q
        conf = torch.full((b,), float(conf_val), device=dev, dtype=torch.float32)
        tval = best_q.clone()
        elite_macro = cand_macro[:, 1].clone()
        bw_t = torch.full((b, w), 1.0 / float(max(1, w)), device=dev, dtype=torch.float32)
        bent = torch.full((b,), math.log(float(max(1, w))), device=dev, dtype=torch.float32)
        kinds = tuple(["original", "winner"] + [f"cand_{j}" for j in range(2, k)])

        return _FakeForkSearchResult(
            cand_actions_t0=cand_t0,
            cand_macro=cand_macro,
            cand_q=cand_q,
            cand_rollout_cost=-cand_q,
            cand_tail_value=torch.zeros_like(cand_q),
            cand_survived=torch.ones((b, k), device=dev, dtype=torch.bool),
            cand_survival_ticks=torch.full((b, k), h_ticks, device=dev, dtype=torch.long),
            cand_weights=cand_w,
            sample_confidence=conf,
            best_idx=best_idx,
            best_action=cand_t0[:, 1].clone(),
            orig_q=orig_q,
            best_q=best_q,
            improvement_over_orig=improv,
            target_value=tval,
            elite_macro=elite_macro,
            belief_weights=bw_t,
            belief_entropy=bent,
            cand_kinds=kinds,
            stats={"mean_improv": float(improv_val)},
        )

    return _fake_search_at_fork


def _ensure_fake_search_modules_if_missing() -> None:
    """Register test-only fakes in `sys.modules` ONLY when Lines A/B aren't merged yet."""
    if importlib.util.find_spec("aio.m5_search.policy_init") is None and "aio.m5_search.policy_init" not in sys.modules:
        mod_pi = types.ModuleType("aio.m5_search.policy_init")
        mod_pi.apply_safe_near_zero_action_init = _fake_apply_safe_near_zero_action_init  # type: ignore[attr-defined]
        mod_pi.export_deploy_actor_checkpoint = _fake_export_deploy_actor_checkpoint  # type: ignore[attr-defined]
        sys.modules["aio.m5_search.policy_init"] = mod_pi

    if (
        importlib.util.find_spec("aio.m5_search.twohot_critic") is None
        and "aio.m5_search.twohot_critic" not in sys.modules
    ):
        mod_tc = types.ModuleType("aio.m5_search.twohot_critic")
        mod_tc.SymlogTwoHotValueHead = _FakeSymlogTwoHotValueHead  # type: ignore[attr-defined]
        mod_tc.M5SearchTrainWrapper = _FakeM5SearchTrainWrapper  # type: ignore[attr-defined]
        mod_tc.symlog = _fake_symlog  # type: ignore[attr-defined]
        mod_tc.symexp = _fake_symexp  # type: ignore[attr-defined]
        sys.modules["aio.m5_search.twohot_critic"] = mod_tc

    if importlib.util.find_spec("aio.m5_search.fork_search") is None and "aio.m5_search.fork_search" not in sys.modules:
        mod_fs = types.ModuleType("aio.m5_search.fork_search")
        mod_fs.SearchConfig = _FakeSearchConfig  # type: ignore[attr-defined]
        mod_fs.ForkSearchResult = _FakeForkSearchResult  # type: ignore[attr-defined]
        mod_fs.search_at_fork = _make_fake_search_fn()  # type: ignore[attr-defined]
        sys.modules["aio.m5_search.fork_search"] = mod_fs


_ensure_fake_search_modules_if_missing()

from aio.m5_search.engine import (  # noqa: E402
    M5SearchDistillEngine,
    SearchDistillConfig,
    sample_search_ticket,
)
from aio.m5_search.replay_reanalyze import (  # noqa: E402
    SearchReplayBuffer,
    SearchReplayItem,
    obs_v2_step_to_cpu,
    reconstruct_m5_states_for_items,
    select_obs_v2_state,
    select_obs_v2_step,
)


# ==============================================================================
# Helper: Generate Real Hflash Replay Items with Causal Prefix & Snapshots
# ==============================================================================
def _build_real_hflash_replay_items(
    *,
    n_units: int = 2,
    dims: tuple[int, int, int, int] = (12, 5, 2, 2),
    prefix_ticks: int = 20,
    seed: int = 12_345_678,
    wired: bool = False,
    unpaired: bool = False,
    domain: str = "hflash_linear",
    shape: str = "12x5",
    prior_mode: str = "full",
    created_iter: int = 1,
    improvement: float = 1.5,
    confidence: float = 0.9,
    target_action_val: float = 0.55,
    target_value: float = -3.0,
    store_snapshot: bool = True,
) -> list[SearchReplayItem]:
    batch = PR.build(n_units, seed=seed, dims=dims, family="standard_v2", device="cpu", permute_slots=True)
    if wired:
        recipe = WorkOrderRecipe(
            partition_family="test_wired",
            partition_topology=shape,
            split="train",
            wiring_modes=("mixed_direct_sp",),
            period_ticks_choices=(1,),
            delay_ticks_choices=(0,),
            plan_steps=max(32, prefix_ticks + 16),
            fixed_nseg=int(batch.nseg),
        )
        wo = compile_work_order(batch, recipe, seed=seed + 17, calm_reset=False)
        batch = wo.batch
        state = wo.initial_state
    else:
        state = hflash_reset(batch, calm=False)

    ncv, nmv = int(batch.ncv), int(batch.nmv)
    obs0 = hflash_observe(batch, state, 0, units="normalized", unpaired=unpaired)
    prior_b = build_prior_v2_from_public_obs(obs0, is_paired=(not unpaired), device="cpu", unbatched=False)
    dt_b = obs0["dt"].float().reshape(n_units)

    obs_state = init_obs_v2_state(n_units, ncv, nmv, device="cpu", dtype=torch.float32)
    prev_req = torch.zeros((n_units, nmv), dtype=torch.float32)

    obs_ring: list[ObsV2Step] = []
    act_hist: list[torch.Tensor] = []
    y_hist: list[torch.Tensor] = []
    v_hist: list[torch.Tensor] = []

    gen = torch.Generator(device="cpu").manual_seed(seed ^ 0x13579)
    for k in range(prefix_ticks):
        obs_k = hflash_observe(batch, state, k, units="normalized", unpaired=unpaired)
        obs_v2_k, obs_state = build_obs_v2_from_public_obs(
            obs_k, mv_req=prev_req, state=obs_state, units="normalized", device="cpu"
        )
        a_raw = (0.3 * torch.randn((n_units, nmv), generator=gen)).clamp(-0.6, 0.6)
        auth_k, clip_k = compute_public_write_auth_and_clip(obs_k, a_raw, device="cpu", unbatched=False)
        a_send = clip_k if wired else (a_raw * auth_k.float())
        state, _ = hflash_step(batch, state, a_send, k, guard_mode="adaptive_fast", calm=False, unpermute=True)

        obs_ring.append(obs_v2_step_to_cpu(obs_v2_k))
        act_hist.append(a_send.detach().clone())
        y_hist.append(obs_k["cv_value"].detach().float().clone())
        v_hist.append(((obs_k["cv_known"] > 0.5) & (obs_k["cv_mask"] > 0.5) & (obs_k["cv_is_dv"] <= 0.5)).bool())
        prev_req = clip_k

    obs_state_pre = obs_state.clone()
    obs_fork = hflash_observe(batch, state, prefix_ticks, units="normalized", unpaired=unpaired)
    obs_v2_fork, _ = build_obs_v2_from_public_obs(
        obs_fork, mv_req=prev_req, state=obs_state_pre, units="normalized", device="cpu"
    )
    auth_fork, _ = compute_public_write_auth_and_clip(
        obs_fork, torch.zeros((n_units, nmv)), device="cpu", unbatched=False
    )

    p_act = torch.stack(act_hist, dim=1) if act_hist else torch.zeros((n_units, 0, nmv))
    p_y = torch.stack(y_hist, dim=1) if y_hist else torch.zeros((n_units, 0, ncv))
    p_v = torch.stack(v_hist, dim=1) if v_hist else torch.zeros((n_units, 0, ncv), dtype=torch.bool)

    items: list[SearchReplayItem] = []
    for u in range(n_units):
        k_cand = 4
        cand_t0 = torch.zeros((k_cand, nmv), dtype=torch.float32)
        cand_t0[0] = -0.3
        cand_t0[1] = float(target_action_val)
        cand_t0[2] = -0.1
        cand_t0[3] = 0.2
        cand_w = torch.tensor([0.05, 0.90, 0.025, 0.025], dtype=torch.float32)
        elite_m = cand_t0[1].unsqueeze(0).repeat(4, 1)

        items.append(
            SearchReplayItem(
                obs_prefix=[select_obs_v2_step(s, u, device="cpu") for s in obs_ring],
                obs_v2_at_fork=select_obs_v2_step(obs_v2_fork, u, device="cpu"),
                prefix_exec_actions=p_act[u].clone(),
                prefix_true_obs_y=p_y[u].clone(),
                prefix_valid_cv=p_v[u].clone(),
                prior=prior_b[u].clone(),
                dt=float(dt_b[u].item()),
                auth_mask=auth_fork[u].clone(),
                cand_actions_t0=cand_t0,
                cand_weights=cand_w,
                sample_confidence=float(confidence),
                target_value=float(target_value),
                elite_macro=elite_m,
                orig_q=float(target_value - improvement),
                best_q=float(target_value),
                improvement_over_orig=float(improvement),
                plant_batch_unit=batch.select_units([u]) if store_snapshot else None,
                sim_state_unit=state.select_units([u]) if store_snapshot else None,
                obs_state_unit=select_obs_v2_state(obs_state_pre, u, device="cpu") if store_snapshot else None,
                prev_req_unit=prev_req[u].clone(),
                fork_tick=int(prefix_ticks),
                unpaired_obs=unpaired,
                domain=domain,
                family="standard_v2",
                shape=shape,
                prior_mode=prior_mode,
                created_iter=created_iter,
                reanalyzed_iter=created_iter,
                wired=wired,
            )
        )
    return items


# ==============================================================================
# 1. Replay Buffer Insertion, Domain-Balanced Eviction & Shape-Grouped Sampling
# ==============================================================================
def test_replay_buffer_insertion_eviction_and_shape_grouped_prioritized_sampling() -> None:
    buf = SearchReplayBuffer(max_items=12, priority_floor=0.15)

    # Insert 10 calm (0-improvement, 0-confidence) 12x5 items, 4 high-improvement 12x5 items, and 4 24x10 items
    calm_12 = _build_real_hflash_replay_items(
        n_units=6, dims=(12, 5, 2, 2), prefix_ticks=4, seed=11_000_001,
        shape="12x5", improvement=0.0, confidence=0.0, created_iter=1, store_snapshot=False,
    )
    high_12 = _build_real_hflash_replay_items(
        n_units=4, dims=(12, 5, 2, 2), prefix_ticks=4, seed=11_000_002,
        shape="12x5", improvement=12.0, confidence=1.0, created_iter=2, store_snapshot=False,
    )
    large_24 = _build_real_hflash_replay_items(
        n_units=4, dims=(24, 10, 4, 4), prefix_ticks=4, seed=11_000_003,
        shape="24x10", domain="hflash_linear", improvement=3.0, confidence=0.8, created_iter=2, store_snapshot=False,
    )

    buf.add_many(calm_12)
    buf.add_many(high_12)
    buf.add_many(large_24)

    # Bounded ring capacity strictly respected, AND rare 24x10 shape preserved by domain-balanced eviction!
    assert len(buf) == 12
    assert buf.shape_counts().get((24, 10), 0) == 4
    assert buf.shape_counts().get((12, 5), 0) == 8

    # Verify shape grouping AND prioritized vs floor sampling distribution
    rng = random.Random(42)
    high_draws = 0
    calm_draws = 0
    high_ids = {it.item_id for it in high_12}
    calm_ids = {it.item_id for it in calm_12}

    for _ in range(300):
        grouped = buf.sample_grouped_by_shape(6, rng=rng, current_iter=3)
        total_drawn = sum(len(v) for v in grouped.values())
        assert total_drawn == 6
        for (ncv, nmv), grp in grouped.items():
            for it in grp:
                assert (it.ncv, it.nmv) == (ncv, nmv)
                if it.item_id in high_ids:
                    high_draws += 1
                elif it.item_id in calm_ids:
                    calm_draws += 1

    # High-improvement items must be favored substantially over calm items...
    assert high_draws > calm_draws * 2
    # ...yet calm/normal states retain strictly nonzero representation (floor probability prevents forgetting!)
    assert calm_draws > 20


# ==============================================================================
# 2. Exact Causal Prefix Gradient Flow (Both Architecture Modes!)
# ==============================================================================
@pytest.mark.parametrize(
    ("temporal_mode", "pair_mem_mode"),
    [
        ("gated_linear", "learned_gated"),
        ("gru_ms", "fixed_stats"),
    ],
)
def test_causal_prefix_gradient_flow_into_temporal_and_channel_trunks(
    tmp_path: Path,
    temporal_mode: str,
    pair_mem_mode: str,
) -> None:
    cfg = SearchDistillConfig(
        out_dir=str(tmp_path / f"grad_{temporal_mode}_{pair_mem_mode}"),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        temporal_mode=temporal_mode,  # type: ignore[arg-type]
        pair_mem_mode=pair_mem_mode,  # type: ignore[arg-type]
        prefix_grad_len=8,
        w_val=0.25,
        beta_ema=0.02,
        device="cpu",
        seed=7001,
    )
    engine = M5SearchDistillEngine(cfg, search_fn=_make_fake_search_fn())
    items = _build_real_hflash_replay_items(
        n_units=2,
        dims=(12, 5, 2, 2),
        prefix_ticks=14,  # 6 early detached ticks + 8 grad ticks + 1 fork tick!
        seed=12_000_010,
        improvement=2.0,
        confidence=1.0,
        target_action_val=0.5,
        store_snapshot=False,
    )

    stats = engine.distill_update(items, step_optimizer=False)
    assert math.isfinite(stats["distill_loss"]) and stats["distill_loss"] > 0.0
    assert math.isfinite(stats["policy_loss"]) and stats["policy_loss"] > 0.0
    assert math.isfinite(stats["val_twohot_ce"]) and stats["val_twohot_ce"] > 0.0
    assert stats["grad_norm"] > 0.0

    pol = engine.wrapper.policy

    def _module_grad_norm(mod: nn.Module) -> float:
        sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in mod.parameters() if p.grad is not None)
        return math.sqrt(sq)

    # Channel embedding trunk MUST get nonzero gradient
    assert _module_grad_norm(pol.cv_in) > 0.0
    assert _module_grad_norm(pol.mv_in) > 0.0
    # Action readout & refinement MUST get nonzero gradient
    assert _module_grad_norm(pol.mu_head) > 0.0
    assert _module_grad_norm(pol.refine_steps) > 0.0
    # Value head MUST get nonzero gradient
    assert _module_grad_norm(engine.wrapper.value_head) > 0.0

    # Temporal backbone MUST get nonzero gradient across the causal prefix tail!
    if temporal_mode == "gated_linear":
        assert pol.glr is not None
        assert _module_grad_norm(pol.glr) > 0.0
    else:
        assert pol.ms_mem is not None and pol.gru is not None
        assert _module_grad_norm(pol.ms_mem) > 0.0
        assert _module_grad_norm(pol.gru) > 0.0

    # Learned pair memory MUST get nonzero gradient in learned_gated mode!
    if pair_mem_mode == "learned_gated":
        assert pol.pair_mem is not None
        assert _module_grad_norm(pol.pair_mem) > 0.0

    # Slow context (Temporal Transformer / AxialPairMix) MUST get nonzero gradient (prefix_grad_len >= refresh)
    assert _module_grad_norm(pol.axial_blocks) > 0.0


# ==============================================================================
# 3. Improvement-Weighted Distillation Reduces Action Error Toward Winners
# ==============================================================================
def test_improvement_weighted_distillation_reduces_action_error_and_value_loss(tmp_path: Path) -> None:
    cfg = SearchDistillConfig(
        out_dir=str(tmp_path / "distill_converge"),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        prefix_grad_len=8,
        lr=3e-3,
        w_val=0.25,
        beta_ema=0.01,
        ema_tau=0.2,
        device="cpu",
        seed=7002,
    )
    engine = M5SearchDistillEngine(cfg, search_fn=_make_fake_search_fn())

    # Mix two distinct shapes (12x5 and 24x10) to verify multi-shape vectorized accumulation!
    items_12 = _build_real_hflash_replay_items(
        n_units=2, dims=(12, 5, 2, 2), prefix_ticks=8, seed=12_000_020,
        shape="12x5", target_action_val=0.60, target_value=-2.5, confidence=1.0, store_snapshot=False,
    )
    items_24 = _build_real_hflash_replay_items(
        n_units=2, dims=(24, 10, 4, 4), prefix_ticks=8, seed=12_000_021,
        shape="24x10", target_action_val=0.60, target_value=-2.5, confidence=1.0, store_snapshot=False,
    )
    mixed_batch = items_12 + items_24

    ema_before = [p.detach().clone() for p in engine.ema_policy.parameters()]
    first_stats = engine.distill_update(mixed_batch, step_optimizer=True)
    last_stats = first_stats
    for _ in range(14):
        last_stats = engine.distill_update(mixed_batch, step_optimizer=True)

    # Policy distillation loss toward the winning candidate (0.60) MUST decrease substantially!
    assert last_stats["policy_loss"] < first_stats["policy_loss"] * 0.45
    # DreamerV3 TwoHot value loss MUST decrease substantially!
    assert last_stats["val_twohot_ce"] < first_stats["val_twohot_ce"] * 0.65
    # EMA policy MUST have tracked policy updates smoothly
    ema_moved = any(
        float((p1 - p0).abs().max().item()) > 1e-6 for p0, p1 in zip(ema_before, engine.ema_policy.parameters())
    )
    assert ema_moved


# ==============================================================================
# 4. Zero Update When `sample_confidence == 0` (Noise Tie)
# ==============================================================================
def test_zero_update_when_sample_confidence_is_zero_noise_tie(tmp_path: Path) -> None:
    # Case A: w_val=0.0, sample_confidence=0.0 -> BIT-EXACT ZERO update across every policy weight (no AdamW decay!)
    cfg_a = SearchDistillConfig(
        out_dir=str(tmp_path / "zero_conf_a"),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        prefix_grad_len=8,
        w_val=0.0,
        beta_ema=0.02,
        weight_decay=0.05,
        device="cpu",
        seed=7003,
    )
    engine_a = M5SearchDistillEngine(cfg_a, search_fn=_make_fake_search_fn())
    tie_items = _build_real_hflash_replay_items(
        n_units=2, dims=(12, 5, 2, 2), prefix_ticks=8, seed=12_000_030,
        improvement=0.0, confidence=0.0, target_action_val=0.8, store_snapshot=False,
    )
    before_a = [p.detach().clone() for p in engine_a.wrapper.policy.parameters()]
    stats_a = engine_a.distill_update(tie_items, step_optimizer=True)
    assert stats_a["policy_loss"] == 0.0
    assert stats_a["grad_norm"] == 0.0
    assert stats_a["stepped"] == 0.0
    for p0, p1 in zip(before_a, engine_a.wrapper.policy.parameters()):
        assert torch.equal(p0, p1.detach()), "Policy weights must NOT change on pure sample_confidence==0 tie!"

    # Case B: w_val=0.25, sample_confidence=0.0 -> value head learns, but action heads get EXACT 0.0 policy gradient!
    cfg_b = SearchDistillConfig(
        out_dir=str(tmp_path / "zero_conf_b"),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        prefix_grad_len=8,
        w_val=0.25,
        beta_ema=0.02,
        device="cpu",
        seed=7004,
    )
    engine_b = M5SearchDistillEngine(cfg_b, search_fn=_make_fake_search_fn())
    stats_b = engine_b.distill_update(tie_items, step_optimizer=False)
    assert stats_b["policy_loss"] == 0.0
    assert stats_b["val_twohot_ce"] > 0.0
    for head in (engine_b.wrapper.policy.mu_head, engine_b.wrapper.policy.act_init_head):
        for p in head.parameters():
            assert p.grad is None or float(p.grad.abs().max().item()) == 0.0


# ==============================================================================
# 5. Reanalyze Selects Stale Records, Reconstructs Fresh M5State & Updates In-Place
# ==============================================================================
def test_reanalyze_updates_stale_records_with_fresh_policy_state() -> None:
    m5_cfg = M5Config(
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
    )
    policy = M5Policy(m5_cfg)
    value_head = _FakeSymlogTwoHotValueHead(m5_cfg.d_ch)
    search_cfg = _FakeSearchConfig(n_candidates=6, macro_len=4, horizon_ticks=12, n_belief_worlds=2)

    buf = SearchReplayBuffer(max_items=32)
    unwired_items = _build_real_hflash_replay_items(
        n_units=2, dims=(12, 5, 2, 2), prefix_ticks=10, seed=12_000_040,
        wired=False, created_iter=1, improvement=0.5, confidence=0.6, target_action_val=0.20, store_snapshot=True,
    )
    wired_items = _build_real_hflash_replay_items(
        n_units=2, dims=(12, 5, 2, 2), prefix_ticks=10, seed=12_000_041,
        wired=True, created_iter=1, improvement=0.7, confidence=0.7, target_action_val=0.25, store_snapshot=True,
    )
    no_snap_items = _build_real_hflash_replay_items(
        n_units=2, dims=(12, 5, 2, 2), prefix_ticks=10, seed=12_000_042,
        wired=False, created_iter=1, improvement=5.0, confidence=1.0, store_snapshot=False,
    )
    buf.add_many(unwired_items + wired_items + no_snap_items)

    # Not stale yet at iter 3 with min_age=3
    assert buf.select_for_reanalyze(10, current_iter=3, min_age=3) == {}

    # At iter 5, only the 4 snapshot-bearing items are selected (grouped by (12, 5))
    stale_groups = buf.select_for_reanalyze(10, current_iter=5, min_age=3)
    assert list(stale_groups.keys()) == [(12, 5)]
    selected = stale_groups[(12, 5)]
    assert len(selected) == 4
    assert all(it.has_reanalyze_snapshot for it in selected)

    # Mutate policy weights to verify fresh zero-staleness M5State reconstruction under NEW weights!
    with torch.no_grad():
        for p in policy.cv_in.parameters():
            p.add_(0.15)

    expected_states = reconstruct_m5_states_for_items(policy, selected, device="cpu")
    old_elites = {it.item_id: it.elite_macro.clone() for it in selected}

    call_log: list[dict[str, Any]] = []
    search_fn = _make_fake_search_fn(target_action_val=0.77, improv_val=2.4, conf_val=0.95, call_log=call_log)
    stats = buf.reanalyze_items(
        stale_groups,
        policy=policy,
        value_head=value_head,
        search_fn=search_fn,
        search_cfg=search_cfg,
        device="cpu",
        seed=9001,
        current_iter=5,
        bootstrap_weight=0.35,
    )

    assert stats["reanalyze_n"] == 4
    assert math.isclose(stats["reanalyze_mean_improv"], 2.4, rel_tol=1e-5)
    assert math.isclose(stats["reanalyze_improved_frac"], 1.0, rel_tol=1e-5)
    # 2 vectorized subgroups: 2 unwired together + 2 wired together!
    assert len(call_log) == 2
    assert sorted(c["b"] for c in call_log) == [2, 2]
    for call in call_log:
        assert call["has_elite_prev"] is True
        assert call["m5_tick"] == 10
        assert math.isclose(call["bootstrap_weight"], 0.35, rel_tol=1e-5)
        assert call["prefix_act_shape"] == (2, 10, 5)
        assert call["prefix_y_shape"] == (2, 10, 12)
        assert call["prefix_v_shape"] == (2, 10, 12)

    # Verify reconstructed state matched fresh replay under new policy (non-stale!)
    expected_ctx_by_wired = {}
    for it, st_exp in zip(selected, expected_states):
        expected_ctx_by_wired.setdefault(it.wired, []).append(st_exp.cached_ctx_cv[0])
    for call in call_log:
        assert call["m5_ctx_cv"] is not None
        # Check exact match against one of the two wired/unwired groups
        matched = any(
            torch.allclose(call["m5_ctx_cv"], torch.stack(v, dim=0), atol=1e-5)
            for v in expected_ctx_by_wired.values()
        )
        assert matched, "Reanalyze must reconstruct exact fresh M5State from obs_prefix under new policy!"

    # Verify in-place updates on all 4 items
    for it in selected:
        assert it.reanalyzed_iter == 5
        assert it.reanalyze_count == 1
        assert math.isclose(it.improvement_over_orig, 2.4, rel_tol=1e-5)
        assert math.isclose(it.sample_confidence, 0.95, rel_tol=1e-5)
        assert torch.allclose(it.cand_actions_t0[1], torch.full((5,), 0.77), atol=1e-5)
        assert not torch.allclose(it.elite_macro, old_elites[it.item_id])


# ==============================================================================
# 6. Multi-Domain Hflash Ticket Sampler Coverage & Zero-Leakage Audit
# ==============================================================================
def test_multi_domain_sampler_coverage_and_zero_frozen_eval_leakage() -> None:
    cfg = SearchDistillConfig(seed=5001, batch_size=48, episode_steps=192, max_prehistory=96)
    domains: set[str] = set()
    shapes: set[str] = set()
    priors: set[str] = set()
    wired_flags: set[bool] = set()
    families: set[str] = set()

    for idx in range(120):
        t = sample_search_ticket(idx, cfg)
        domains.add(t.domain)
        shapes.add(t.shape)
        priors.add(t.prior_mode)
        wired_flags.add(t.use_work_order)
        families.add(t.family)
        assert M5_TRAIN_SEED_MIN <= t.env_seed <= M5_TRAIN_SEED_MAX
        if t.domain == "hflash_mech":
            assert t.family not in M5_FROZEN_EVAL_MECH_PLANTS
        if t.domain == "hflash_linear" and t.shape == "48x20":
            assert t.batch_size == cfg.max_batch_48

    assert {"hflash_linear", "hflash_mech", "hflash_comp"}.issubset(domains)
    assert {"12x5", "24x10", "48x20"}.issubset(shapes)
    assert {"full", "primary_only", "mixed", "none"} == priors
    assert {True, False} == wired_flags
    assert "multi_fault_stress" in families
    assert "standard_v2" in families


# ==============================================================================
# 7. End-to-End Engine Train: Telemetry, Checkpoint-Before-Eval, Deploy Export & Resume
# ==============================================================================
def test_end_to_end_engine_train_telemetry_deploy_export_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_e2e"
    eval_calls: list[dict[str, Any]] = []
    dev_scores = [0.25, 0.80, 0.50]

    def _fake_eval(ema_policy: M5Policy, **kwargs: Any) -> dict[str, Any]:
        # Checkpoint-before-eval safety invariant: last.pt & actor.pt MUST already exist before eval runs!
        assert (out_dir / "last.pt").is_file(), "last.pt must be saved BEFORE periodic DEV eval!"
        assert (out_dir / "actor.pt").is_file(), "actor.pt must be saved BEFORE periodic DEV eval!"
        idx = len(eval_calls)
        score = dev_scores[min(idx, len(dev_scores) - 1)]
        eval_calls.append({"idx": idx, "score": score, "eval_mode": kwargs.get("eval_mode")})
        res = {
            "pure_dev_only": True,
            "frozen_eval_touched": False,
            "eval_mode": kwargs.get("eval_mode", "screen"),
            "steps": int(kwargs.get("steps", 64)),
            "n_scale": float(kwargs.get("n_scale", 0.5)),
            "dev_score": float(score),
            "dev_screen_score": float(score) if kwargs.get("eval_mode") == "screen" else None,
            "dev_full720_score": float(score) if kwargs.get("eval_mode") == "full_720" else None,
            "mean_loss": 1.23,
            "mean_in_band_pct": 88.5,
            "mean_safe_pct": 100.0,
            "suite_losses": {"dev-linear-12x5": 1.23},
        }
        if kwargs.get("return_full_report"):
            res["full_report"] = {"schema": "fake"}
        return res

    cfg = SearchDistillConfig(
        out_dir=str(out_dir),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        batch_size=2,
        max_batch_24=2,
        max_batch_48=2,
        max_batch_mech=2,
        max_batch_mech_heavy=2,
        max_batch_comp=2,
        max_batch_mother=2,
        episode_steps=10,
        max_prehistory=4,
        use_work_order=False,
        use_mother_graph=False,
        n_candidates=4,
        cem_rounds=1,
        macro_len=2,
        horizon_ticks=8,
        n_forks_per_ep=2,
        distill_updates=2,
        distill_batch_size=4,
        prefix_grad_len=4,
        replay_capacity=64,
        reanalyze_store_frac=1.0,
        reanalyze_every=2,
        reanalyze_batch_size=4,
        reanalyze_min_age=1,
        iters=2,
        seed=5055,
        device="cpu",
        log_every=1,
        save_every=1,
        eval_every=1,
        full_eval_every=0,
        final_full_eval=False,
    )

    search_log: list[dict[str, Any]] = []
    engine = M5SearchDistillEngine(
        cfg,
        search_fn=_make_fake_search_fn(target_action_val=0.4, improv_val=1.5, conf_val=0.9, call_log=search_log),
        eval_fn=_fake_eval,
    )
    summary = engine.train()

    assert summary["completed_step"] == 2
    assert summary["best_step"] == 2
    assert math.isclose(summary["best_dev_score"], 0.80, rel_tol=1e-6)
    assert len(eval_calls) == 2

    # 1. Verify config.json
    cfg_json = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_json["trainer"] == "m5_search_distill"
    assert cfg_json["m5_cfg"]["temporal_mode"] == "gated_linear"
    assert cfg_json["m5_cfg"]["pair_mem_mode"] == "learned_gated"

    # 2. Verify metrics.jsonl schema & compatibility with monitoring/train_status.py live curve extractor!
    metric_lines = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(metric_lines) == 2
    required_keys = {
        "step", "iter", "domain", "family", "shape", "prior", "wired",
        "mean_raw_op", "search_orig_q", "search_best_q", "search_improv_pct", "search_win_rate",
        "distill_loss", "loss_total", "policy_loss", "val_twohot_ce", "ema_loss",
        "grad_norm", "trip_rate", "belief_entropy", "bootstrap_w", "buffer_size",
        "reanalyze_improv", "step_s", "peak_vram_gb", "elapsed_s",
    }
    for row in metric_lines:
        assert required_keys.issubset(set(row.keys()))
    # Reanalyze fired on iter 2 (min_age=1, iter 1 items had age 1)
    assert metric_lines[1]["reanalyze_n"] > 0

    curve_pts = _downsample_train_metrics(metric_lines)
    assert len(curve_pts) == 2
    assert curve_pts[0]["op_cost"] is not None and curve_pts[0]["loss_total"] is not None

    # 3. Verify eval_history.jsonl and best_eval.json
    eval_lines = [json.loads(line) for line in (out_dir / "eval_history.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(eval_lines) == 2
    best_eval = json.loads((out_dir / "best_eval.json").read_text(encoding="utf-8"))
    assert best_eval["step"] == 2

    # 4. Verify deploy checkpoints (`actor.pt`, `best.pt`, `best_actor.pt`) load cleanly in deploy loader!
    for ckpt_name in ("actor.pt", "best.pt", "best_actor.pt"):
        ckpt_p = out_dir / ckpt_name
        assert ckpt_p.is_file()
        loaded_pol, meta = load_m5_deploy_checkpoint(ckpt_p, device="cpu")
        assert isinstance(loaded_pol, M5Policy)
        assert meta["obs_contract"] == OBS_CONTRACT_V2_VERSION

    # 5. Verify --resume from last.pt advances cleanly from step 2 -> step 3
    cfg_resume = copy.deepcopy(cfg)
    cfg_resume.iters = 3
    cfg_resume.resume = str(out_dir / "last.pt")
    engine_res = M5SearchDistillEngine(
        cfg_resume,
        search_fn=_make_fake_search_fn(target_action_val=0.4, improv_val=1.5, conf_val=0.9),
        eval_fn=_fake_eval,
    )
    summary_res = engine_res.train()
    assert summary_res["completed_step"] == 3
    # Step 3 eval scored 0.50 < 0.80, so best_step MUST stay at 2!
    assert summary_res["best_step"] == 2
    metric_lines_after = [
        json.loads(line) for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert [r["step"] for r in metric_lines_after] == [1, 2, 3]


# ==============================================================================
# 8. CLI Parser Defaults (Zero-Compromise Blackwell G4) & `--help` Verification
# ==============================================================================
def test_train_m5_search_cli_defaults_and_help() -> None:
    from scripts.train_m5_search import args_to_search_distill_config, build_arg_parser

    ap = build_arg_parser()
    cfg = args_to_search_distill_config(ap.parse_args([]))

    assert cfg.size == "small"
    assert cfg.temporal_mode == "gated_linear"
    assert cfg.pair_mem_mode == "learned_gated"
    assert cfg.batch_size == 48
    assert cfg.n_candidates == 24
    assert cfg.cem_rounds == 1
    assert cfg.macro_len == 4
    assert cfg.horizon_ticks == 48
    assert cfg.n_forks_per_ep == 6
    assert cfg.distill_updates == 12
    assert cfg.persistent_shift is True
    assert math.isclose(cfg.guided_rollout_prob, 0.75)
    assert cfg.distill_batch_size == 32
    assert cfg.replay_capacity == 2048
    assert cfg.reanalyze_every == 10
    assert cfg.reanalyze_batch_size == 24
    assert cfg.n_belief_worlds == 2
    assert math.isclose(cfg.lr, 2e-4)
    assert math.isclose(cfg.w_val, 0.25)
    assert math.isclose(cfg.beta_ema, 0.02)
    assert math.isclose(cfg.safe_init_gain, 3e-6)
    assert cfg.grad_ckpt is False
    assert cfg.bf16 is None  # auto True on CUDA, False on CPU
    assert cfg.eval_every == 25
    assert cfg.full_eval_every == 100
    assert cfg.save_every == 25
    assert cfg.save_milestones is True
    assert cfg.priority_floor >= 0.20
    assert cfg.cuda_empty_cache_every == 0
    assert cfg.resume is None

    # Verify both `--resume` (bare) and `--resume path/to/last.pt`, plus `--no-save-milestones` & `--cuda-empty-cache-every`
    assert args_to_search_distill_config(ap.parse_args(["--resume"])).resume == "AUTO"
    assert args_to_search_distill_config(ap.parse_args(["--resume", "/tmp/x.pt"])).resume == "/tmp/x.pt"
    assert args_to_search_distill_config(ap.parse_args(["--no-save-milestones"])).save_milestones is False
    assert args_to_search_distill_config(ap.parse_args(["--cuda-empty-cache-every", "1"])).cuda_empty_cache_every == 1

    # Verify `scripts/train_m5_search.py --help` runs cleanly in a fresh subprocess with exit code 0!
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "train_m5_search.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"--help failed: {proc.stderr}"
    assert "--n-candidates" in proc.stdout
    assert "--reanalyze-every" in proc.stdout
    assert "--safe-init-gain" in proc.stdout
    assert "--save-milestones" in proc.stdout
    assert "--cuda-empty-cache-every" in proc.stdout


# ==============================================================================
# 9. Scale-Invariant Replay Priority & Reanalyze Selection (Delicate vs High-Cost)
# ==============================================================================
def test_scale_invariant_replay_priority_and_reanalyze_selection() -> None:
    """Delicate low-cost plant (`0.13 -> 0.01`, -92%) competes on equal footing with high-cost (`1000 -> 80`)."""
    buf = SearchReplayBuffer(max_items=16)
    assert buf.priority_floor >= 0.20

    delicate = _build_real_hflash_replay_items(
        n_units=1, dims=(12, 5, 2, 2), prefix_ticks=4, seed=13_000_001,
        domain="hflash_mech", shape="mech", created_iter=1,
        improvement=0.12, confidence=0.923, target_value=0.01, store_snapshot=True,
    )[0]
    delicate.orig_q = 0.13
    delicate.best_q = 0.01
    delicate.improvement_over_orig = 0.12

    high_cost = _build_real_hflash_replay_items(
        n_units=1, dims=(12, 5, 2, 2), prefix_ticks=4, seed=13_000_002,
        domain="hflash_linear", shape="12x5", created_iter=1,
        improvement=920.0, confidence=0.920, target_value=80.0, store_snapshot=True,
    )[0]
    high_cost.orig_q = 1000.0
    high_cost.best_q = 80.0
    high_cost.improvement_over_orig = 920.0

    high_cost_modest = _build_real_hflash_replay_items(
        n_units=1, dims=(12, 5, 2, 2), prefix_ticks=4, seed=13_000_003,
        domain="hflash_linear", shape="12x5", created_iter=1,
        improvement=200.0, confidence=0.20, target_value=800.0, store_snapshot=True,
    )[0]
    high_cost_modest.orig_q = 1000.0
    high_cost_modest.best_q = 800.0
    high_cost_modest.improvement_over_orig = 200.0

    calm_confirm = _build_real_hflash_replay_items(
        n_units=1, dims=(12, 5, 2, 2), prefix_ticks=4, seed=13_000_004,
        domain="hflash_mech", shape="mech", created_iter=1,
        improvement=0.0, confidence=0.50, target_value=0.02, store_snapshot=False,
    )[0]
    calm_confirm.orig_q = 0.02
    calm_confirm.best_q = 0.02
    calm_confirm.improvement_over_orig = 0.0

    p_delicate = buf.item_priority(delicate, current_iter=2)
    p_high = buf.item_priority(high_cost, current_iter=2)
    p_calm = buf.item_priority(calm_confirm, current_iter=2)

    assert math.isclose(delicate.rel_improvement, 0.12 / 0.13, rel_tol=1e-6)
    assert math.isclose(high_cost.rel_improvement, 920.0 / 1000.0, rel_tol=1e-6)
    # Within 2x (in fact ~1.00x!), eliminating the old ~80x bias against delicate plants!
    ratio = max(p_delicate, p_high) / max(1e-9, min(p_delicate, p_high))
    assert ratio < 2.0, f"Replay priority ratio {ratio:.2f}x (delicate={p_delicate:.4f}, high={p_high:.4f})"
    assert ratio < 1.05
    # Calm confirmation items remain well-represented above floor!
    assert p_calm >= buf.priority_floor + 0.25

    # Reanalyze selection must rank -92% delicate plant ABOVE -20% high-cost plant (even though 0.12 << 200)!
    buf.add_many([high_cost_modest, delicate])
    sel = buf.select_for_reanalyze(1, current_iter=6, min_age=3)
    picked = [it for grp in sel.values() for it in grp]
    assert len(picked) == 1
    assert picked[0].item_id == delicate.item_id


# ==============================================================================
# 10. Auto-Save Lightweight Milestone Deploy Actors (`save_milestones`)
# ==============================================================================
def test_save_milestones_writes_deploy_only_actors_and_respects_disable_flag(tmp_path: Path) -> None:
    """Verify `save_milestones=True` writes deploy-only `milestones/actor_iterXXXX.pt` passing deploy loader."""
    from aio.m5_search.flywheel_eval import discover_run_checkpoints

    def _stub_eval(ema_policy: M5Policy, **kwargs: Any) -> dict[str, Any]:
        return {
            "pure_dev_only": True,
            "frozen_eval_touched": False,
            "eval_mode": kwargs.get("eval_mode", "screen"),
            "steps": int(kwargs.get("steps", 16)),
            "n_scale": float(kwargs.get("n_scale", 0.5)),
            "dev_score": 0.5,
            "dev_screen_score": 0.5,
            "dev_full720_score": None,
            "mean_loss": 1.0,
            "mean_in_band_pct": 90.0,
            "mean_safe_pct": 100.0,
            "suite_losses": {"dev-linear-12x5": 1.0},
        }

    out_on = tmp_path / "run_milestones_on"
    cfg_on = SearchDistillConfig(
        out_dir=str(out_on),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        batch_size=2,
        max_batch_24=2,
        max_batch_48=2,
        max_batch_mech=2,
        max_batch_mech_heavy=2,
        max_batch_comp=2,
        max_batch_mother=2,
        episode_steps=8,
        max_prehistory=0,
        use_work_order=False,
        use_mother_graph=False,
        n_candidates=4,
        macro_len=2,
        horizon_ticks=6,
        n_forks_per_ep=1,
        distill_updates=1,
        distill_batch_size=2,
        prefix_grad_len=4,
        replay_capacity=16,
        reanalyze_every=0,
        iters=2,
        seed=5099,
        device="cpu",
        save_every=1,
        save_milestones=True,
        eval_every=1,
        full_eval_every=0,
        final_full_eval=False,
    )
    engine_on = M5SearchDistillEngine(cfg_on, search_fn=_make_fake_search_fn(), eval_fn=_stub_eval)
    engine_on.train()

    ms_dir = out_on / "milestones"
    assert ms_dir.is_dir()
    discovered = discover_run_checkpoints(ms_dir)
    assert [p.name for p in discovered] == ["actor_iter0001.pt", "actor_iter0002.pt"]

    last_size = (out_on / "last.pt").stat().st_size
    for ms_path in discovered:
        loaded_pol, meta = load_m5_deploy_checkpoint(ms_path, device="cpu")
        assert isinstance(loaded_pol, M5Policy)
        assert meta["obs_contract"] == OBS_CONTRACT_V2_VERSION
        # Lightweight deploy-only checkpoint: NO optimizer/wrapper/value_head states!
        raw = torch.load(ms_path, map_location="cpu", weights_only=True)
        assert "optimizer_state_dict" not in raw
        assert "wrapper_state_dict" not in raw
        assert "value_head_state_dict" not in raw
        assert ms_path.stat().st_size < last_size

    # Verify save_milestones=False creates no milestones directory
    out_off = tmp_path / "run_milestones_off"
    cfg_off = copy.deepcopy(cfg_on)
    cfg_off.out_dir = str(out_off)
    cfg_off.save_milestones = False
    engine_off = M5SearchDistillEngine(cfg_off, search_fn=_make_fake_search_fn(), eval_fn=_stub_eval)
    engine_off.train()
    assert not (out_off / "milestones").exists()


# ==============================================================================
# 11. G4 Peak-Throughput Optimizations: Zero-Clone Replay, Anchor Align & Shared EMA Prep
# ==============================================================================
def test_g4_throughput_zero_clone_replay_anchor_align_and_shared_ema_parity(tmp_path: Path) -> None:
    from aio.m4.obs_v2 import stack_obs_v2_steps
    from aio.m5_search.engine import _compute_ema_mu_at_fork, select_fork_anchor_ticks
    from aio.m5_search.replay_reanalyze import (
        forward_items_with_prefix_grad,
        prepare_obs_prefix_groups,
        split_obs_v2_full_seq,
    )

    # 1. Anchor tick alignment: unique, sorted, in-bounds, anchor 0 near handover, anchors 1..k-1 aligned to 8
    seen_anchor_positions: list[set[int]] = [set() for _ in range(6)]
    for ep in range(60):
        ticks = select_fork_anchor_ticks(192, 6, seed=5001 + ep, align=8)
        assert len(ticks) == 6
        assert len(set(ticks)) == 6
        assert ticks == sorted(ticks)
        assert all(0 <= t < 192 for t in ticks)
        assert 0 <= ticks[0] <= 8
        assert all(t % 8 == 0 for t in ticks[1:])
        for idx_a, t in enumerate(ticks):
            seen_anchor_positions[idx_a].add(t)
    # Jitter diversity preserved across episodes (every anchor moves across multiple distinct positions!)
    for idx_a, pos_set in enumerate(seen_anchor_positions):
        assert len(pos_set) >= 2, f"Anchor {idx_a} lost jitter diversity: {pos_set}"

    # Edge cases: tiny episode_steps and n_forks
    for steps in (1, 4, 8, 10, 16, 32):
        for n_f in (1, 2, 4, 6):
            ticks = select_fork_anchor_ticks(steps, n_f, seed=123, align=8)
            assert len(ticks) == min(steps, n_f)
            assert len(set(ticks)) == len(ticks)
            assert ticks == sorted(ticks)
            assert all(0 <= t < steps for t in ticks)

    # 2. SearchReplayItem copy_obs=True (safe isolation) vs copy_obs=False (zero redundant clones)
    base_items = _build_real_hflash_replay_items(
        n_units=2, dims=(12, 5, 2, 2), prefix_ticks=16, seed=14_000_001, store_snapshot=False
    )
    src_it = base_items[0]
    src_prefix = [obs_v2_step_to_cpu(s) for s in src_it.obs_prefix]
    src_fork = obs_v2_step_to_cpu(src_it.obs_v2_at_fork)

    isolated = SearchReplayItem(
        obs_prefix=src_prefix,
        obs_v2_at_fork=src_fork,
        prefix_exec_actions=src_it.prefix_exec_actions,
        prefix_true_obs_y=src_it.prefix_true_obs_y,
        prefix_valid_cv=src_it.prefix_valid_cv,
        prior=src_it.prior,
        dt=src_it.dt,
        auth_mask=src_it.auth_mask,
        cand_actions_t0=src_it.cand_actions_t0,
        cand_weights=src_it.cand_weights,
        sample_confidence=src_it.sample_confidence,
        target_value=src_it.target_value,
        elite_macro=src_it.elite_macro,
        orig_q=src_it.orig_q,
        best_q=src_it.best_q,
        improvement_over_orig=src_it.improvement_over_orig,
    )
    # Default copy_obs=True must NOT alias caller tensors
    assert isolated.obs_prefix[0].cv_feat.data_ptr() != src_prefix[0].cv_feat.data_ptr()
    assert isolated.obs_v2_at_fork.cv_feat.data_ptr() != src_fork.cv_feat.data_ptr()

    zero_clone = SearchReplayItem(
        obs_prefix=src_prefix,
        obs_v2_at_fork=src_fork,
        prefix_exec_actions=src_it.prefix_exec_actions,
        prefix_true_obs_y=src_it.prefix_true_obs_y,
        prefix_valid_cv=src_it.prefix_valid_cv,
        prior=src_it.prior,
        dt=src_it.dt,
        auth_mask=src_it.auth_mask,
        cand_actions_t0=src_it.cand_actions_t0,
        cand_weights=src_it.cand_weights,
        sample_confidence=src_it.sample_confidence,
        target_value=src_it.target_value,
        elite_macro=src_it.elite_macro,
        orig_q=src_it.orig_q,
        best_q=src_it.best_q,
        improvement_over_orig=src_it.improvement_over_orig,
        copy_obs=False,
    )
    # copy_obs=False reuses already detached float32 CPU 1-batch tensors with ZERO clones!
    assert zero_clone.obs_prefix[0].cv_feat.data_ptr() == src_prefix[0].cv_feat.data_ptr()
    assert zero_clone.obs_v2_at_fork.cv_feat.data_ptr() == src_fork.cv_feat.data_ptr()

    # Fast pre-stacked full sequence view (`split_obs_v2_full_seq`) + deepcopy + indexing/slicing parity
    full_seq = stack_obs_v2_steps(src_prefix + [src_fork], dim=1)
    pre_view, fk_view = split_obs_v2_full_seq(full_seq)
    fast_item = SearchReplayItem(
        obs_prefix=pre_view,
        obs_v2_at_fork=fk_view,
        prefix_exec_actions=src_it.prefix_exec_actions,
        prefix_true_obs_y=src_it.prefix_true_obs_y,
        prefix_valid_cv=src_it.prefix_valid_cv,
        prior=src_it.prior,
        dt=src_it.dt,
        auth_mask=src_it.auth_mask,
        cand_actions_t0=src_it.cand_actions_t0,
        cand_weights=src_it.cand_weights,
        sample_confidence=src_it.sample_confidence,
        target_value=src_it.target_value,
        elite_macro=src_it.elite_macro,
        orig_q=src_it.orig_q,
        best_q=src_it.best_q,
        improvement_over_orig=src_it.improvement_over_orig,
        copy_obs=False,
    )
    assert len(fast_item.obs_prefix) == len(src_prefix)
    assert fast_item.get_obs_full_seq_cpu().cv_feat.data_ptr() == full_seq.cv_feat.data_ptr()
    assert torch.equal(fast_item.obs_prefix[0].cv_feat, src_prefix[0].cv_feat)
    assert torch.equal(fast_item.obs_prefix[-1].cv_feat, src_prefix[-1].cv_feat)
    assert len(fast_item.obs_prefix[4:12]) == 8
    assert torch.equal(fast_item.obs_v2_at_fork.cv_feat, src_fork.cv_feat)
    deep = copy.deepcopy(fast_item)
    assert torch.equal(deep.get_obs_full_seq_cpu().cv_feat, full_seq.cv_feat)

    # 3. Shared `prepare_obs_prefix_groups` exact numerical parity between policy & EMA paths
    items_mix = (
        _build_real_hflash_replay_items(n_units=2, prefix_ticks=0, seed=14_000_002, store_snapshot=False)
        + _build_real_hflash_replay_items(n_units=2, prefix_ticks=8, seed=14_000_003, store_snapshot=False)
        + _build_real_hflash_replay_items(n_units=2, prefix_ticks=24, seed=14_000_004, store_snapshot=False)
    )
    m5_cfg = M5Config(
        size="tiny", window=32, patch=8, refresh=8, temporal_mode="gated_linear", pair_mem_mode="learned_gated"
    )
    pol = M5Policy(m5_cfg).eval()
    ema_pol = copy.deepcopy(pol).eval()
    with torch.no_grad():
        for p in ema_pol.parameters():
            p.mul_(0.95)

    prep = prepare_obs_prefix_groups(items_mix, device="cpu")
    mu_ema_shared = _compute_ema_mu_at_fork(
        ema_pol, items_mix, device=torch.device("cpu"), use_bf16=False, prepared_groups=prep
    )
    mu_ema_direct = _compute_ema_mu_at_fork(
        ema_pol, items_mix, device=torch.device("cpu"), use_bf16=False, prepared_groups=None
    )
    assert torch.allclose(mu_ema_shared, mu_ema_direct, atol=1e-6)

    subs_shared = forward_items_with_prefix_grad(
        pol, items_mix, device="cpu", use_bf16=False, prefix_grad_len=16, prepared_groups=prep
    )
    subs_direct = forward_items_with_prefix_grad(
        pol, items_mix, device="cpu", use_bf16=False, prefix_grad_len=16, prepared_groups=None
    )
    mu_shared = torch.empty((len(items_mix), 5))
    mu_direct = torch.empty((len(items_mix), 5))
    for idxs, mu_g, _, _ in subs_shared:
        for j, oi in enumerate(idxs):
            mu_shared[oi] = mu_g[j].detach()
    for idxs, mu_g, _, _ in subs_direct:
        for j, oi in enumerate(idxs):
            mu_direct[oi] = mu_g[j].detach()
    assert torch.allclose(mu_shared, mu_direct, atol=1e-6)

    # 4. Negative cuda_empty_cache_every rejected cleanly
    with pytest.raises(ValueError, match="cuda_empty_cache_every"):
        SearchDistillConfig(out_dir=str(tmp_path / "bad_ec"), cuda_empty_cache_every=-1)
