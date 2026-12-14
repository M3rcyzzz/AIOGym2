"""Regression tests for `--sim-device hybrid` routing, recipe pinning, and dev-val consistency."""
from __future__ import annotations

from types import SimpleNamespace

import torch

from aio import m2_train as train
from aio.dev_val import (
    DEV_VAL_SPECS,
    DevValCache,
    bind_dev_val_cache,
    dev_eval_id,
    evaluate_dev_validation,
    resolve_sim_device_tag,
    resolve_track_sim_device,
)
from aio.m2_env import OmniPathologyEnvFactory
from aio.m3_net import AIOM3Controller, AIOM3Net


def _fake_train_args(sim_device: str) -> SimpleNamespace:
    return SimpleNamespace(
        amp=True,
        sim_device=sim_device,
        opt="muon",
        lr=2e-4,
        muon_lr_mult=3.5,
        routing_lr_mult=6.0,
        lr_min_frac=0.1,
        lr_decay_iters=2000,
        warmup_iters=16,
        rl_lr_mult=0.45,
        tau_ema=0.025,
        phase1_base_steps=16,
        phase1_oracle_prob=0.45,
        phase1_prbs_prob=0.15,
        phase2_min_iter=70,
        phase2_max_iter=180,
        phase2_score_thresh=38.0,
        tree_start_iter=16,
        tree_every=2,
        skip_easy_tree_thresh=88.0,
        replay_cap=28,
        replay_priority=0.5,
        base_steps=10,
        rl_epochs=2,
        chunk_len=128,
        mb_4=16,
        mb_12=8,
        mb_24=4,
        mb_48=1,
        tb_4=16,
        tb_12=12,
        tb_24=6,
        tb_48=3,
        max_branch_chunk=0,
        gamma=0.992,
        oracle_coef=1.0,
        oracle_floor=0.22,
        oracle_decay_iters=650,
        world_coef=0.55,
        plan_coef=0.85,
        tr_coef=0.16,
        ppo_coef=0.45,
        awr_coef=0.65,
        kl_coef=0.22,
        kl_stop=0.05,
        target_std=0.15,
        std_anchor_coef=0.06,
        tail_weight_max=4.0,
        blind_dag_start=120,
        blind_dag_mult=1.5,
        steps=360,
        long_steps=720,
        long_rollout_prob=0.55,
        carry_prob=0.2,
        carry_steps=48,
        pair_drop_prob=0.25,
        pair_sign_prob=0.35,
        base_noise_scale=0.25,
        blind_probe_std=0.25,
        replan_every=4,
        relinearize_every=48,
        calm_sync_every=32,
        move_suppression=0.9,
        damped_move_suppression=2.8,
        n_forks=2,
        fork_batch_4=12,
        fork_batch_12=8,
        fork_batch_24=4,
        fork_batch_48=2,
        fork_k=8,
        fork_horizon=224,
        fork_horizon_48=192,
        tail_mask_steps=64,
        turbo_oracle_skip_pol=True,
        active_branches_only=True,
    )


def test_resolve_sim_device_helpers() -> None:
    cpu = torch.device("cpu")
    cuda = torch.device("cuda")
    mps = torch.device("mps")

    # Legacy modes stay bit-identical to prior behavior
    assert resolve_sim_device_tag("auto", cuda) == "cuda"
    assert resolve_sim_device_tag("cuda", cuda) == "cuda"
    assert resolve_sim_device_tag("cpu", cuda) == "cpu"
    assert resolve_sim_device_tag("auto", cpu) == "cpu"
    assert resolve_sim_device_tag("auto", mps) == "mps"

    # Hybrid pins distinct tag on CUDA and falls back to cpu on non-CUDA
    assert resolve_sim_device_tag("hybrid", cuda) == "hybrid"
    assert resolve_sim_device_tag("hybrid", cpu) == "cpu"
    assert resolve_sim_device_tag("hybrid", mps) == "cpu"

    # Track-level routing under hybrid: mech -> CUDA (Triton DAG VM), synth -> CPU (fast FP64 DMC)
    assert resolve_track_sim_device("hybrid", cuda, is_mech=True) == cuda
    assert resolve_track_sim_device("hybrid", cuda, is_mech=False) == cpu
    assert resolve_track_sim_device("hybrid", cpu, is_mech=True) == cpu
    assert resolve_track_sim_device("hybrid", cpu, is_mech=False) == cpu
    assert resolve_track_sim_device("auto", cuda, is_mech=False) == cuda
    assert resolve_track_sim_device("cpu", cuda, is_mech=True) == cpu


def test_hybrid_train_recipe_pinning_and_legacy_compat() -> None:
    pcfg = {"d": 48, "n_layers": 2, "n_heads": 4, "d_pair": 16}
    cuda = torch.device("cuda")
    cpu = torch.device("cpu")

    r_auto = train.build_train_recipe(_fake_train_args("auto"), arch="m3", policy_cfg=pcfg, factory_cfg_sha256="abc", device=cuda)
    r_cuda = train.build_train_recipe(_fake_train_args("cuda"), arch="m3", policy_cfg=pcfg, factory_cfg_sha256="abc", device=cuda)
    r_cpu = train.build_train_recipe(_fake_train_args("cpu"), arch="m3", policy_cfg=pcfg, factory_cfg_sha256="abc", device=cuda)
    r_hyb = train.build_train_recipe(_fake_train_args("hybrid"), arch="m3", policy_cfg=pcfg, factory_cfg_sha256="abc", device=cuda)
    r_hyb_cpu = train.build_train_recipe(_fake_train_args("hybrid"), arch="m3", policy_cfg=pcfg, factory_cfg_sha256="abc", device=cpu)

    assert r_auto["sim_device_effective"] == "cuda"
    assert train.train_recipe_sha256(r_auto) == train.train_recipe_sha256(r_cuda)
    assert r_cpu["sim_device_effective"] == "cpu"
    assert r_hyb["sim_device_effective"] == "hybrid"
    assert train.train_recipe_sha256(r_hyb) != train.train_recipe_sha256(r_auto)
    assert train.train_recipe_sha256(r_hyb) != train.train_recipe_sha256(r_cpu)
    assert r_hyb_cpu["sim_device_effective"] == "cpu"


def test_hybrid_rollout_and_dev_val_smoke() -> None:
    dev = torch.device("cpu")
    net = AIOM3Net(d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=3, use_belief=True).eval()
    fac = OmniPathologyEnvFactory(
        base_seed=12345,
        mech_batch=2,
        batch_by_size={(4, 2): 2},
        size_weights=[(4, 2, 1.0)],
        mech_size_weights=[(4, 2, 1.0)],
    )
    ready = fac.build_one(force_mech=False, force_dims=(4, 2))
    ep = train.collect_base_and_tree_m2(
        ready,
        net,
        steps=24,
        device=dev,
        amp=False,
        mode="oracle_noisy",
        do_tree=False,
        sim_device="hybrid",
        rng=torch.Generator(device="cpu").manual_seed(7),
    )
    assert int(ep["B"]) == 2
    assert ep["cv_obs"].shape[:2] == (2, 24)

    # Dev-val cache binding & evaluation IDs agree under sim_device="hybrid"
    mini_specs = (dict(DEV_VAL_SPECS[0], n_units=2),)
    cache = DevValCache(steps=16)
    bound_id, b_dig, r_dig = bind_dev_val_cache(
        cache,
        dev,
        steps=16,
        specs=mini_specs,
        sim_device="hybrid",
        amp=False,
    )
    res, dev_main = evaluate_dev_validation(
        lambda: AIOM3Controller(net, device=dev, amp=False),
        dev,
        steps=16,
        cache=cache,
        specs=mini_specs,
        sim_device="hybrid",
        amp=False,
        verbose=False,
    )
    assert bound_id == cache.bound_dev_id
    assert bound_id == cache.last_audit["best_dev_id"]
    assert bound_id == dev_eval_id(
        steps=16,
        specs=mini_specs,
        sim_device="cpu",
        eval_device="cpu",
        amp=False,
        batch_digests=b_dig,
        ref_digests=r_dig,
    )
    assert mini_specs[0]["name"] in res and isinstance(dev_main, float)
