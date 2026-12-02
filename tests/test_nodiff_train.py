"""Unit & integration tests for the zero-differentiable black-box two-stage trainer
(`aio.nodiff_env` + `aio.nodiff_train`):
  1. Strict zero-leakage isolation (18 MIT mech-dev allowed; 14 mech-heldout + 6 contrib + eval seeds blocked).
  2. PublicMPCTeacher zero peeking at unmeasured loads & full coverage of synthetic + mech-dev.
  3. BeliefPrivCritic sensitivity to DeltaNet belief/uncertainty (`k_var`, `rel_feat`, `unpaired`).
  4. Stage A Online DAgger: blind episodes receive ZERO teacher action loss; told episodes train via steps_parallel.
  5. Stage B Belief-Aware Asymmetric PPO & GRPO: undistorted H5 cost + L_FAIL=500 cliff + KL anchor + BeliefPrivCritic.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

import hflash
from aio import net as N
from aio import seqnet as SQ
from aio.hflash_adapter import HflashPolicyAdapter, physics_state_to_priv_features
from aio.nodiff_env import (
    ALLOWED_MECH_DEV,
    ALLOWED_MECH_DEV_SET,
    FORBIDDEN_EVAL_FAMILIES,
    BeliefPrivCritic,
    NoDiffEnvFactory,
    PublicMPCTeacher,
    SequenceReplayBuffer,
    _permute_priv_to_public,
    assert_train_seed_disjoint,
    assert_zero_leakage,
    collect_rollout_chunk,
    extract_belief_features,
    sanitize_train_seed,
)
from aio.nodiff_train import RunningScale, dagger_update_step, train
from hflash.bench.suites import MECH_HELDOUT_FAMILIES, MECH_INDUSTRIAL_FAMILIES


def test_zero_leakage_guards_reject_heldout_contrib_and_eval_seeds():
    assert len(ALLOWED_MECH_DEV) == 18
    assert len(MECH_HELDOUT_FAMILIES) == 14
    assert len(MECH_INDUSTRIAL_FAMILIES) == 6
    assert ALLOWED_MECH_DEV_SET.isdisjoint(FORBIDDEN_EVAL_FAMILIES)

    # Every single heldout & contrib plant must be hard-rejected
    for forbidden in list(MECH_HELDOUT_FAMILIES) + list(MECH_INDUSTRIAL_FAMILIES):
        with pytest.raises(RuntimeError, match="Zero-leakage violation"):
            assert_zero_leakage(plant_names=[forbidden], check_imports=False)

    # All 18 mech-dev plants pass cleanly
    assert_zero_leakage(plant_names=ALLOWED_MECH_DEV, check_imports=False)

    # Reserved H5 eval seeds & val_slices_v2 seeds must be rejected
    for bad_seed in (501001, 505000, 509001, 2_000_000, 2_005_000):
        with pytest.raises(ValueError, match="reserved eval range"):
            assert_train_seed_disjoint(bad_seed)
        safe = sanitize_train_seed(bad_seed)
        assert safe >= 10_000_000
        assert_train_seed_disjoint(safe)


def test_public_mpc_teacher_zero_unmeasured_load_peeking_and_mech_dev_support():
    # 1. Synthetic step_load_shock: scrambling st.d (unmeasured load truth) must NOT change teacher action!
    b = hflash.build(4, seed=10_000_101, dims="12x5", family="step_load_shock", permute_slots=True)
    teacher_a = PublicMPCTeacher(b, mode="public_mpc", horizon=40, move_suppression=0.65)
    teacher_b = PublicMPCTeacher(b, mode="public_mpc", horizon=40, move_suppression=0.65)
    st = hflash.reset(b)
    obs0 = hflash.observe(b, st, 0)
    a0 = teacher_a.act(obs0, batch=b, state=st, k=0)
    st_scrambled = st.clone()
    if st_scrambled.d is not None:
        st_scrambled.d = st_scrambled.d + 50.0  # massive unmeasured load scramble NOT yet visible in obs0
    b0 = teacher_b.act(obs0, batch=b, state=st_scrambled, k=0)
    assert torch.equal(a0, b0), "PublicMPCTeacher leaked unmeasured load truth from SimState!"
    assert torch.isfinite(a0).all()

    # 2. Mechanistic mech-dev coverage + multi-window resume
    bm = hflash.build_mech(4, seed=10_000_202, plants=ALLOWED_MECH_DEV[:4], dims="12x5", include_contrib=False)
    assert_zero_leakage(bm, seed=10_000_202)
    tm = PublicMPCTeacher(bm, mode="public_mpc", horizon=40, move_suppression=0.65)
    stm = hflash.reset(bm)
    obsm = hflash.observe(bm, stm, 0)
    am = tm.act(obsm, batch=bm, state=stm, k=0)
    assert am.shape == (4, 5) and torch.isfinite(am).all()


def test_belief_priv_critic_sensitive_to_deltanet_uncertainty():
    torch.manual_seed(0)
    b = hflash.build(4, seed=10_000_303, dims="12x5", mixture="nodiff_curriculum")
    st = hflash.reset(b)
    p_cv, p_mv, p_ed, p_cm, p_mm, p_g = physics_state_to_priv_features(b, st, 0)

    critic = BeliefPrivCritic(d=64, layers=1, nheads=4).eval()
    # Low-certainty blind belief (unpaired=True, k_var=0) vs high-certainty probed belief (k_var>0, strong rel_feat)
    rf_unprobed = torch.zeros(4, 12, 5, 24)
    rf_probed = torch.zeros(4, 12, 5, 24)
    rf_probed[..., 19] = 2.5  # log1p(k_var) elevated after active probing
    rf_probed[..., 18] = 1.2  # identified coupling magnitude
    rf_probed[..., 16] = 0.8

    unp = torch.ones(4, dtype=torch.bool)
    b_cv0, b_mv0, b_g0 = extract_belief_features(rf_unprobed, p_cm, p_mm, unp)
    b_cv1, b_mv1, b_g1 = extract_belief_features(rf_probed, p_cm, p_mm, unp)

    v0 = critic(p_cv, p_mv, p_ed, p_cm, p_mm, p_g, b_cv0, b_mv0, b_g0)
    v1 = critic(p_cv, p_mv, p_ed, p_cm, p_mm, p_g, b_cv1, b_mv1, b_g1)
    assert v0.shape == (4,) and torch.isfinite(v0).all() and torch.isfinite(v1).all()
    assert float((v1 - v0).abs().max().item()) > 1e-4, "BeliefPrivCritic ignored actor DeltaNet uncertainty!"


def test_dagger_blind_episodes_get_zero_teacher_supervision_and_told_trains(tmp_path: Path):
    torch.manual_seed(42)
    net = SQ.SeqAIO("d64,l2,h4,m8,g2,q,u,f1,r2", w=16)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)

    # Pure blind batch (unpaired_prob=1.0): DAgger MUST produce exact 0 teacher action loss!
    fac_blind = NoDiffEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 4},
        mech_prob=0.0,
        unpaired_prob=1.0,
        teacher_mode="static",
        teacher_horizon=32,
        base_seed=10_000_404,
    )
    ready_b = fac_blind.build_one(force_mech=False)
    ch_b, _ = collect_rollout_chunk(
        net, ready_b, device=torch.device("cpu"), rollout_steps=24, snap_stride=8, teacher_mix=0.15
    )
    assert not bool(ch_b.told_mask.any())
    buf_b = SequenceReplayBuffer(max_chunks_per_size=4)
    buf_b.add(ch_b)
    mb_b = buf_b.sample_subwindow(ahead=8, win_len=16, batch_size=4, device=torch.device("cpu"))
    st_b = dagger_update_step(net, opt, mb_b, rel_probe=None, rel_id_coef=0.0, grad_ckpt=False)
    assert st_b["loss_act"] == 0.0 and st_b["grad_norm"] == 0.0

    # End-to-end Stage A CLI smoke mixing synthetic nodiff_curriculum + mech-dev + rel_probe
    out_dir = tmp_path / "dagger_run"
    res = train(
        [
            "--mode", "dagger",
            "--out", str(out_dir),
            "--seq", "d64,l2,h4,m8,g2,q,u,f1,r2",
            "--w", "16",
            "--device", "cpu",
            "--no-grad-ckpt",
            "--sizes", "12x5:1.0",
            "--batch-12", "4",
            "--mech-prob", "0.5",
            "--mech-batch", "4",
            "--unpaired", "0.25",
            "--stay-min", "2",
            "--stay-max", "2",
            "--prefetch-workers", "0",
            "--teacher", "static",
            "--teacher-horizon", "32",
            "--rollout-steps", "24",
            "--ahead", "8",
            "--win-len", "16",
            "--snap-stride", "8",
            "--train-batch", "4",
            "--updates-per-chunk", "2",
            "--rows", "2",
            "--save-every", "1",
            "--eval-snap-every", "2",
            "--opt", "muon",
            "--lr", "1e-3",
            "--rel-id-coef", "0.02",
        ]
    )
    assert res["iter"] == 2
    assert math.isfinite(res["loss_act"]) and res["act_rms"] >= 0.0
    assert (out_dir / "last.pt").exists()
    assert (out_dir / "eval" / "row2.pt").exists()
    assert (out_dir / "metrics.jsonl").exists()
    # Verify checkpoint loads cleanly into aio.net.load + HflashPolicyAdapter
    loaded, ck = N.load(out_dir / "last.pt", device="cpu")
    adapter = HflashPolicyAdapter(loaded, device="cpu")
    assert adapter is not None and ck["iter"] == 2


def test_stage_b_ppo_and_grpo_end_to_end_smokes(tmp_path: Path):
    # Create tiny Stage A anchor checkpoint first
    init_dir = tmp_path / "stage_a"
    train(
        [
            "--mode", "dagger",
            "--out", str(init_dir),
            "--seq", "d64,l2,h4,m8,g2,q,u,f1,r2",
            "--w", "16",
            "--device", "cpu",
            "--no-grad-ckpt",
            "--sizes", "12x5:1.0",
            "--batch-12", "4",
            "--mech-prob", "0.0",
            "--prefetch-workers", "0",
            "--teacher", "static",
            "--teacher-horizon", "24",
            "--rollout-steps", "24",
            "--ahead", "8",
            "--win-len", "16",
            "--snap-stride", "8",
            "--train-batch", "4",
            "--updates-per-chunk", "1",
            "--rows", "1",
        ]
    )
    stage_a_pt = init_dir / "last.pt"

    # 1. Stage B Belief-Aware Asymmetric PPO smoke (with KL anchor + told DAgger aux + BeliefPrivCritic)
    ppo_dir = tmp_path / "stage_b_ppo"
    res_ppo = train(
        [
            "--mode", "ppo",
            "--init", str(stage_a_pt),
            "--out", str(ppo_dir),
            "--device", "cpu",
            "--no-grad-ckpt",
            "--sizes", "12x5:1.0",
            "--batch-12", "4",
            "--mech-prob", "0.0",
            "--unpaired", "0.25",
            "--prefetch-workers", "0",
            "--teacher", "static",
            "--teacher-horizon", "24",
            "--rollout-steps", "24",
            "--ahead", "8",
            "--win-len", "16",
            "--snap-stride", "8",
            "--train-batch", "4",
            "--ppo-epochs", "2",
            "--gamma", "0.995",
            "--kl-coef", "0.02",
            "--dagger-aux", "0.10",
            "--critic-d", "64",
            "--rows", "2",
            "--opt", "muon",
            "--lr", "5e-4",
        ]
    )
    assert res_ppo["iter"] == 2
    assert math.isfinite(res_ppo["loss_pg"]) and math.isfinite(res_ppo["loss_v"]) and math.isfinite(res_ppo["loss_kl"])
    assert (ppo_dir / "last.pt").exists()
    loaded_ppo, _ = N.load(ppo_dir / "last.pt", device="cpu")
    assert loaded_ppo is not None

    # 2. Stage B GRPO smoke (group=2 identical plant batches + KL anchor)
    grpo_dir = tmp_path / "stage_b_grpo"
    res_grpo = train(
        [
            "--mode", "grpo",
            "--init", str(stage_a_pt),
            "--out", str(grpo_dir),
            "--device", "cpu",
            "--no-grad-ckpt",
            "--sizes", "12x5:1.0",
            "--batch-12", "3",
            "--mech-prob", "0.0",
            "--unpaired", "0.33",
            "--prefetch-workers", "0",
            "--rollout-steps", "24",
            "--ahead", "8",
            "--win-len", "16",
            "--snap-stride", "8",
            "--train-batch", "4",
            "--ppo-epochs", "2",
            "--grpo-group", "2",
            "--gamma", "0.995",
            "--kl-coef", "0.02",
            "--dagger-aux", "0.0",
            "--rows", "1",
            "--opt", "adamw",
            "--lr", "5e-4",
        ]
    )
    assert res_grpo["iter"] == 1
    assert math.isfinite(res_grpo["loss_pg"]) and math.isfinite(res_grpo["grpo_std"])
    assert (grpo_dir / "last.pt").exists()
    meta = json.loads((grpo_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["trainer"] == "nodiff" and meta["mode"] == "grpo"


def test_dagger_smooth_act_and_blind_anchor_zero_teacher_peeking(tmp_path: Path):
    """Verify Stage A smooth-act chatter damping + blind-episode anchor (strictly zero teacher supervision on blind)."""
    net = SQ.SeqAIO("d32,l1,h2,m4,g1,q,u,f1,r2", w=16)
    ref_net = SQ.SeqAIO("d32,l1,h2,m4,g1,q,u,f1,r2", w=16)
    ref_net.load_state_dict(net.state_dict())
    # Perturb net slightly away from ref_net so blind anchor loss is strictly positive
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05)

    factory = NoDiffEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 4},
        mixture="nodiff_curriculum",
        mech_prob=0.0,
        unpaired_prob=1.0,  # 100% blind episodes
        faults_prob=0.0,
        stay_min=1,
        stay_max=1,
        teacher_mode="public_mpc",
        teacher_horizon=24,
        teacher_move_suppression=1.05,
        teacher_relin_every=10,
        teacher_relin_delay=4,
        base_seed=40_000_000,
    )
    ready = factory.build_one(force_mech=False)
    chunk, _ = collect_rollout_chunk(
        net,
        ready,
        device=torch.device("cpu"),
        rollout_steps=24,
        snap_stride=8,
        stochastic=False,
        need_teacher=True,
        ref_net=ref_net,
    )
    assert chunk.ref_mean is not None
    assert not bool(chunk.told_mask.any())
    assert float(chunk.shock_weight.max().item()) <= 2.5 + 1e-6

    buf = SequenceReplayBuffer(max_chunks_per_size=4)
    buf.add(chunk)
    mb = buf.sample_subwindow(ahead=8, win_len=16, batch_size=4, dims=(12, 5), device=torch.device("cpu"))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    st = dagger_update_step(
        net,
        opt,
        mb,
        smooth_act=0.02,
        blind_anchor_coef=0.15,
        rel_id_coef=0.0,
        grad_ckpt=False,
    )
    # 100% blind -> ZERO teacher action loss, strictly positive blind anchor loss & grad
    assert st["loss_act"] == 0.0
    assert st["mae"] == 0.0
    assert st["loss_blind_anc"] > 0.0
    assert st["grad_norm"] > 0.0


def test_priv_features_public_slot_alignment_under_permute_slots():
    """Verify `_permute_priv_to_public` aligns `physics_state_to_priv_features` 1-to-1 with public
    `obs_raw` masks & Actor `rel_feat_last` slots on both synthetic & mech-dev `permute_slots=True` batches."""
    for is_mech in (False, True):
        if is_mech:
            b = hflash.build_mech(4, seed=41_000_001, plants=ALLOWED_MECH_DEV[:2], dims="12x5", permute_slots=True, include_contrib=False)
        else:
            b = hflash.build(4, seed=41_000_002, dims="12x5", family="step_load_shock", permute_slots=True)
        st = hflash.reset(b)
        obs_pub = hflash.observe(b, st, 0, units="normalized", unpaired=False)
        p_cv, p_mv, p_ed, p_cm, p_mm, _ = physics_state_to_priv_features(b, st, 0)
        p_cv_p, p_mv_p, p_ed_p, p_cm_p, p_mm_p = _permute_priv_to_public(b, p_cv, p_mv, p_ed, p_cm, p_mm)
        assert torch.equal(p_cm_p, obs_pub["cv_mask"].float())
        assert torch.equal(p_mm_p, obs_pub["mv_mask"].float())
        # Inactive public slots must have zero priv features
        assert float((p_cv_p.abs().sum(-1) * (1.0 - p_cm_p)).max().item()) == 0.0
        assert float((p_mv_p.abs().sum(-1) * (1.0 - p_mm_p)).max().item()) == 0.0


def test_stage_b_ppo_critic_warm_and_ret_scale_persistence(tmp_path: Path):
    """Verify `--critic-warm` freezes Actor on warmup rows while calibrating BeliefPrivCritic & `ret_scale`,
    and `--resume` restores `ret_scale` and transitions cleanly into Actor PPO updates."""
    rs = RunningScale(init_scale=15.0)
    s1 = rs.update(torch.full((16,), 120.0))
    assert abs(s1 - 120.0) < 1e-4 and rs.n == 1

    init_dir = tmp_path / "stage_a"
    train(
        [
            "--mode", "dagger",
            "--out", str(init_dir),
            "--seq", "d32,l1,h2,m4,g1,q,u,f1,r2",
            "--w", "16",
            "--device", "cpu",
            "--no-grad-ckpt",
            "--sizes", "12x5:1.0",
            "--batch-12", "4",
            "--mech-prob", "0.0",
            "--prefetch-workers", "0",
            "--teacher", "static",
            "--teacher-horizon", "24",
            "--rollout-steps", "24",
            "--ahead", "8",
            "--win-len", "16",
            "--snap-stride", "8",
            "--train-batch", "4",
            "--updates-per-chunk", "1",
            "--rows", "1",
        ]
    )
    init_pt = init_dir / "last.pt"
    init_actor = N.safe_torch_load(init_pt, map_location="cpu")["model"]["actor"]

    ppo_dir = tmp_path / "stage_b_warm"
    base_args = [
        "--mode", "ppo",
        "--init", str(init_pt),
        "--out", str(ppo_dir),
        "--device", "cpu",
        "--no-grad-ckpt",
        "--sizes", "12x5:1.0",
        "--batch-12", "4",
        "--mech-prob", "0.5",
        "--mech-batch", "4",
        "--unpaired", "0.25",
        "--prefetch-workers", "0",
        "--teacher", "static",
        "--teacher-horizon", "24",
        "--rollout-steps", "24",
        "--ahead", "8",
        "--win-len", "16",
        "--snap-stride", "8",
        "--train-batch", "4",
        "--ppo-epochs", "2",
        "--gamma", "0.995",
        "--kl-coef", "0.02",
        "--dagger-aux", "0.08",
        "--smooth-act", "0.005",
        "--critic-warm", "1",
        "--critic-d", "64",
        "--opt", "muon",
        "--lr", "5e-4",
        "--save-every", "1",
    ]
    # Row 1: critic-only warmup -> Actor weights MUST stay bit-exact, updates == 0, finite loss_v & ev
    r1 = train(base_args + ["--rows", "1"])
    assert r1["iter"] == 1 and r1["updates"] == 0
    assert r1["grad_norm"] == 0.0 and math.isfinite(r1["loss_v"]) and math.isfinite(r1["ev"])
    ck1 = N.safe_torch_load(ppo_dir / "last.pt", map_location="cpu")
    assert "ret_scale" in ck1 and ck1["ret_scale"]["n"] == 1
    for k, v in init_actor.items():
        assert torch.equal(ck1["raw"]["actor"][k].float(), v.float()), f"Actor weight {k} moved during --critic-warm!"

    # Row 2 via --resume: Actor now trains, updates > 0, ret_scale persists (n == 2)
    r2 = train(base_args + ["--resume", "--rows", "1"])
    assert r2["iter"] == 2 and r2["updates"] > 0
    assert math.isfinite(r2["loss_pg"]) and math.isfinite(r2["ev"]) and math.isfinite(r2["loss_smooth"])
    ck2 = N.safe_torch_load(ppo_dir / "last.pt", map_location="cpu")
    assert ck2["ret_scale"]["n"] == 2


def test_ppo_per_mv_exact_epoch0_ratio_and_bounded_kl(tmp_path: Path):
    """Verify steps_parallel old_logp_mv anchoring yields exact ratio=1 (kl=0, clip_frac=0) on epoch 0
    and keeps per-MV approx_kl strictly bounded across multi-epoch PPO updates."""
    from aio.nodiff_env import slice_deterministic_subwindows, squashed_gaussian_log_prob_per_mv
    from aio.nodiff_train import compute_gae_for_chunk, rl_update_step

    torch.manual_seed(7)
    net = SQ.SeqAIO("d32,l1,h2,m4,g1,q,u,f1,r2", w=16)
    critic = BeliefPrivCritic(d=32, layers=1, nheads=2)
    log_std = torch.nn.Parameter(torch.full((1,), math.log(0.16)))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    std_opt = torch.optim.Adam([log_std], lr=3e-4)
    copt = torch.optim.AdamW(critic.parameters(), lr=3e-4)

    fac = NoDiffEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 4},
        mixture="nodiff_curriculum",
        mech_prob=0.0,
        unpaired_prob=0.25,
        faults_prob=0.0,
        stay_min=1,
        stay_max=1,
        teacher_mode=None,
        base_seed=42_000_000,
    )
    ready = fac.build_one(force_mech=False)
    chunk, cinfo = collect_rollout_chunk(
        net,
        ready,
        device=torch.device("cpu"),
        rollout_steps=40,
        snap_stride=8,
        stochastic=True,
        log_std=log_std,
        collect_priv=True,
        need_teacher=False,
        need_rel_labels=False,
    )
    rs = RunningScale(init_scale=15.0)
    compute_gae_for_chunk(chunk, cinfo["bootstrap_feats"], critic, device=torch.device("cpu"), ret_scale=rs)
    mbs = slice_deterministic_subwindows([chunk], ahead=8, win_len=16, batch_size=8)
    assert len(mbs) == 1  # 4 eps * 2 non-overlapping active windows = 8 samples in 1 minibatch
    mb = mbs[0]

    # Anchor exact per-MV old_logp_mv via steps_parallel
    net.eval()
    with torch.no_grad():
        mean_p, _, mask_p, _ = net.steps_parallel(
            mb["obs"], mb["prev"], mem_in=mb["mem_in"], rel0=mb["rel0"], ahead=mb["ahead"], need_read=False, grad_ckpt=False
        )
        ls_p = log_std.detach().view(1, 1, 1).expand_as(mean_p)
        mb["old_logp_mv"], _ = squashed_gaussian_log_prob_per_mv(mean_p, ls_p, mb["act_raw"], mask_p)

    # First PPO update (epoch 0): ratio MUST be exactly 1.0 -> approx_kl == 0, clip_frac == 0!
    st0 = rl_update_step(net, log_std, opt, std_opt, mb, critic=critic, copt=copt, rel_id_coef=0.0, grad_ckpt=False)
    assert st0["approx_kl"] < 1e-6 and st0["clip_frac"] == 0.0
    # Second PPO update (epoch 1): small bounded KL & clip_frac
    st1 = rl_update_step(net, log_std, opt, std_opt, mb, critic=critic, copt=copt, rel_id_coef=0.0, grad_ckpt=False)
    assert math.isfinite(st1["approx_kl"]) and st1["approx_kl"] < 0.05 and st1["clip_frac"] < 0.25


def test_absorbing_trip_penalty_prevents_suicide_hack():
    """Tripping at any step must be strictly worse than surviving a hard episode and not pollute RunningScale."""
    import torch
    from aio import net as N
    from aio.nodiff_env import BELIEF_CV, BELIEF_G, BELIEF_MV, TrajectoryChunk
    from aio.nodiff_train import BeliefPrivCritic, RunningScale, compute_gae_for_chunk

    B, L, ncv, nmv = 3, 64, 4, 2
    gamma = 0.995
    # Ep 0: hard surviving episode (loss=40/step -> discounted return ~ -40*(1-gamma^64)/(1-gamma) ~ -2190)
    # Ep 1: trips early at t=10 with exact absorbing penalty -500/(1-gamma) = -100,000
    # Ep 2: trips on final step t=L-1 with exact absorbing penalty -500/(1-gamma) = -100,000
    rew = torch.full((B, L), -40.0)
    done = torch.zeros((B, L), dtype=torch.bool)
    valid = torch.ones((B, L), dtype=torch.bool)
    abs_pen = -500.0 / (1.0 - gamma)
    rew[1, 10] = abs_pen
    done[1, 10] = True
    valid[1, 11:] = False
    rew[1, 11:] = 0.0
    rew[2, L - 1] = abs_pen
    done[2, L - 1] = True

    ch = TrajectoryChunk(
        dims=(ncv, nmv),
        is_mech=False,
        snap_stride=8,
        obs=torch.zeros(B, L, 1),
        prev=torch.zeros(B, L, nmv),
        mem_in=None,
        rel_snaps=None,
        act_exec=torch.zeros(B, L, nmv),
        act_raw=torch.zeros(B, L, nmv),
        old_logp=torch.zeros(B, L),
        act_teacher=None,
        told_mask=torch.ones(B, dtype=torch.bool),
        mv_mask=torch.ones(B, nmv),
        rows_mask=torch.ones(B, ncv),
        link=torch.zeros(B, ncv, nmv),
        step_valid=valid,
        reward=rew,
        done=done,
        shock_weight=torch.ones(B, L),
        priv_cv=torch.zeros(B, L, ncv, N.PRIV_CV),
        priv_mv=torch.zeros(B, L, nmv, N.PRIV_MV),
        priv_edge=torch.zeros(B, L, ncv, nmv, N.PRIV_EDGE),
        priv_g=torch.zeros(B, L, N.PRIV_G),
        belief_cv=torch.zeros(B, L, ncv, BELIEF_CV),
        belief_mv=torch.zeros(B, L, nmv, BELIEF_MV),
        belief_g=torch.zeros(B, L, BELIEF_G),
    )
    critic = BeliefPrivCritic(d=16, layers=1, nheads=2)
    rs = RunningScale(init_scale=15.0)
    st = compute_gae_for_chunk(ch, None, critic, device=torch.device("cpu"), gamma=gamma, ret_scale=rs)
    # RunningScale calibrated on surviving ep 0 (~1400 RMS), NOT blown up to 100,000 by tripped eps!
    assert 500.0 < st["ret_scale"] < 4000.0
    # Tripping at t=10 OR t=L-1 yields strictly negative advantage vs surviving ep 0
    assert float(ch.advantages[1, 10].item()) < -2.0
    assert float(ch.advantages[2, L - 1].item()) < -2.0
    assert float(ch.advantages[0, 10].item()) > float(ch.advantages[1, 10].item())
    assert float(ch.advantages[0, L - 1].item()) > float(ch.advantages[2, L - 1].item())
    # Clamped cleanly within [-6, 6]
    assert float(ch.advantages.abs().max().item()) <= 6.0 + 1e-6


def test_truncation_free_act_eps_ref_parallel_and_dual_clip():
    """Verify act_eps re-centering, ref_net.steps_parallel zero-KL init, and dual-clip PPO cap."""
    import copy
    import math
    import torch
    from aio import seqnet as SQ
    from aio.nodiff_env import (
        NoDiffEnvFactory,
        collect_rollout_chunk,
        slice_deterministic_subwindows,
        squashed_gaussian_log_prob_per_mv,
    )
    from aio.nodiff_train import RunningScale, BeliefPrivCritic, compute_gae_for_chunk, rl_update_step

    torch.manual_seed(99)
    net = SQ.SeqAIO("d32,l1,h2,m4,g1,q,u,f1,r2", w=16)
    ref_net = copy.deepcopy(net)
    ref_net.eval()
    log_std = torch.nn.Parameter(torch.full((5,), math.log(0.16)))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    std_opt = torch.optim.Adam([log_std], lr=1e-4)
    critic = BeliefPrivCritic(d=16, layers=1, nheads=2)

    fac = NoDiffEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 2},
        mixture="nodiff_curriculum",
        mech_prob=0.0,
        unpaired_prob=0.0,
        faults_prob=0.0,
        stay_min=1,
        stay_max=1,
        teacher_mode=None,
        base_seed=42_100_000,
    )
    ready = fac.build_one(force_mech=False)
    chunk, cinfo = collect_rollout_chunk(
        net,
        ready,
        device=torch.device("cpu"),
        rollout_steps=32,
        snap_stride=8,
        stochastic=True,
        log_std=log_std,
        ref_net=None,
        collect_priv=True,
        need_teacher=False,
        need_rel_labels=False,
        gamma=0.995,
        absorbing_fail=True,
    )
    assert chunk.act_eps is not None
    rs = RunningScale(init_scale=15.0)
    compute_gae_for_chunk(chunk, cinfo["bootstrap_feats"], critic, device=torch.device("cpu"), ret_scale=rs)
    mbs = slice_deterministic_subwindows([chunk], ahead=8, win_len=16, batch_size=4)
    mb = mbs[0]
    assert mb["act_eps"] is not None

    # Truncation-free anchoring via act_eps + ref_net.steps_parallel
    net.eval()
    with torch.no_grad():
        mean_p, _, mask_p, _ = net.steps_parallel(
            mb["obs"], mb["prev"], mem_in=mb["mem_in"], rel0=mb["rel0"], ahead=mb["ahead"], need_read=False, grad_ckpt=False
        )
        rmean_p, _, _, _ = ref_net.steps_parallel(
            mb["obs"], mb["prev"], mem_in=mb["mem_in"], rel0=mb["rel0"], ahead=mb["ahead"], need_read=False, grad_ckpt=False
        )
        ls_p = log_std.detach().view(1, 1, -1).expand_as(mean_p)
        z_anc = mean_p + ls_p.exp().clamp(0.02, 0.75) * mb["act_eps"]
        mb["act_raw"] = z_anc
        mb["old_logp_mv"], _ = squashed_gaussian_log_prob_per_mv(mean_p, ls_p, z_anc, mask_p)
        mb["ref_mean"] = rmean_p

    st0 = rl_update_step(
        net, log_std, opt, std_opt, mb, kl_coef=0.05, dual_clip_c=3.0, rel_id_coef=0.0, grad_ckpt=False
    )
    assert st0["approx_kl"] < 1e-6 and st0["clip_frac"] == 0.0
    assert st0["loss_kl"] < 1e-8  # exact truncation-matched ref_net -> zero KL bias at init!

    # Dual-clip PPO verification: force ratio >> dual_clip_c=3.0 with strictly negative advantages -> zero PG grad!
    mb_dc = dict(mb)
    mb_dc["advantages"] = torch.full_like(mb["advantages"], -2.0)
    mb_dc["old_logp_mv"] = mb["old_logp_mv"] - 1.8  # ratio = exp(+1.8) = 6.05 > 3.0
    st_dc = rl_update_step(
        net, log_std, opt, std_opt, mb_dc, kl_coef=0.0, ent_coef=0.0, dual_clip_c=3.0, rel_id_coef=0.0, grad_ckpt=False
    )
    # Surrogate hits constant 3.0 * (-2.0) = -6.0 -> loss_pg == +6.0, grad_norm == 0.0!
    assert abs(st_dc["loss_pg"] - 6.0) < 1e-4
    assert st_dc["grad_norm"] < 1e-5


def test_stage13_adv_gate_teacher_and_hold_norm_and_kl_told_only():
    from aio.nodiff_env import compute_hold_and_teacher_baseline, slice_deterministic_subwindows, squashed_gaussian_log_prob_per_mv
    from aio.nodiff_train import compute_gae_for_chunk, rl_update_step

    torch.manual_seed(77)
    net = SQ.SeqAIO("d64,l2,h4,m8,g2,q,u,f1,r2", w=16)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)

    # 1. Precomputed Hold+Teacher baseline & Advantage-Gated DAgger
    fac = NoDiffEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 4},
        mixture="stage13_h5",
        mech_prob=0.0,
        unpaired_prob=0.0,
        faults_prob=0.0,
        stay_min=1,
        stay_max=1,
        teacher_mode="static",
        teacher_horizon=32,
        precompute_baselines=True,
        precompute_teacher_baseline=True,
        baseline_steps=24,
        base_seed=43_100_000,
    )
    ready = fac.build_one(force_mech=False)
    assert ready.hold_loss is not None and ready.hold_loss.shape == (4,)
    assert ready.teacher_loss is not None and ready.teacher_ok is not None
    assert ready.tau_floor is not None and ready.tau_floor >= 1.0

    # Force episode 0..1 to be bad teacher (teacher_ok=False) and 2..3 good teacher -> verify exact gating!
    ready.teacher_ok = torch.tensor([False, False, True, True], dtype=torch.bool)
    ready.teacher_loss = torch.tensor([999.0, 999.0, 0.0, 0.0], dtype=torch.float32)
    ch, cinfo = collect_rollout_chunk(
        net,
        ready,
        device=torch.device("cpu"),
        rollout_steps=24,
        snap_stride=8,
        teacher_mix=0.0,
        reward_mode="hold_norm",
        adv_gate_teacher=True,
        collect_priv=True,
    )
    assert ch.teacher_gate is not None and ch.unit_scale is not None
    assert ch.teacher_gate.tolist() == [0.0, 0.0, 1.0, 1.0]
    assert abs(cinfo["teacher_gate_frac"] - 0.5) < 1e-6
    assert ch.belief_g is not None and ch.belief_g.shape[-1] == 5

    # Verify all-gated-out minibatch gives EXACT zero DAgger loss & zero grad!
    buf = SequenceReplayBuffer(max_chunks_per_size=2)
    ch_zero = ch
    ch_zero.teacher_gate = torch.zeros(4, dtype=torch.float32)
    buf.add(ch_zero)
    mb_z = buf.sample_subwindow(ahead=8, win_len=16, batch_size=4, device=torch.device("cpu"))
    st_z = dagger_update_step(net, opt, mb_z, rel_probe=None, rel_id_coef=0.0, grad_ckpt=False)
    assert st_z["loss_act"] == 0.0 and st_z["grad_norm"] == 0.0

    # 2. Verify --kl-told-only gives EXACT zero KL loss on blind episodes + --split-std works cleanly!
    log_std = torch.nn.Parameter(torch.tensor([math.log(0.16), math.log(0.10)], dtype=torch.float32))
    std_opt = torch.optim.Adam([log_std], lr=3e-4)
    critic = BeliefPrivCritic(d=64, layers=1, nheads=4)
    ready_blind = fac.build_one(force_mech=False)
    ready_blind.unpaired = torch.ones(4, dtype=torch.bool)
    ch_b, ci_b = collect_rollout_chunk(
        net,
        ready_blind,
        device=torch.device("cpu"),
        rollout_steps=24,
        snap_stride=8,
        stochastic=True,
        log_std=log_std,
        collect_priv=True,
        need_teacher=False,
        need_rel_labels=False,
        reward_mode="hold_norm",
        split_std=True,
    )
    rs = RunningScale(init_scale=10.0)
    compute_gae_for_chunk(ch_b, ci_b["bootstrap_feats"], critic, device=torch.device("cpu"), ret_scale=rs)
    mb_b = slice_deterministic_subwindows([ch_b], ahead=8, win_len=16, batch_size=4)[0]
    # Give a HUGE ref_mean mismatch on blind episodes -> with kl_told_only=True, loss_kl MUST stay 0.0!
    mb_b["ref_mean"] = torch.full_like(mb_b["act_raw"], 5.0)
    st_kl = rl_update_step(
        net,
        log_std,
        opt,
        std_opt,
        mb_b,
        kl_coef=1.0,
        kl_told_only=True,
        split_std=True,
        rel_id_coef=0.0,
        grad_ckpt=False,
    )
    assert st_kl["loss_kl"] == 0.0
    assert "std_blind" in st_kl and abs(st_kl["std"] - 0.16) < 0.02 and abs(st_kl["std_blind"] - 0.10) < 0.02
    # Verify hold_norm surviving rewards stay smoothly bounded (<= 12.0 per step)
    assert float(ch_b.reward.min().item()) >= -12.01 or bool(ch_b.done.any())


def test_stage13c_dim_scale_std_and_onpolicy_teacher_bc(tmp_path):
    from aio.nodiff_env import slice_deterministic_subwindows, squashed_gaussian_log_prob_per_mv
    from aio.nodiff_train import _expand_log_std, compute_gae_for_chunk, rl_update_step, train

    # 1. Verify --dim-scale-std keeps nmv * std_eff**2 strictly invariant across 12x5, 24x10, 48x20
    ls = torch.tensor([math.log(0.14), math.log(0.12)], dtype=torch.float32)
    told = torch.tensor([True, False], dtype=torch.bool)
    e5 = _expand_log_std(ls, told, 2, 4, 5, split_std=True, dim_scale_std=True).exp()
    e10 = _expand_log_std(ls, told, 2, 4, 10, split_std=True, dim_scale_std=True).exp()
    e20 = _expand_log_std(ls, told, 2, 4, 20, split_std=True, dim_scale_std=True).exp()
    assert abs(float(e5[0, 0, 0]) - 0.14) < 1e-5
    assert abs(float(e10[0, 0, 0]) - 0.14 / math.sqrt(2.0)) < 1e-5
    assert abs(float(e20[0, 0, 0]) - 0.14 / 2.0) < 1e-5
    assert abs(float(e20[1, 0, 0]) - 0.12 / 2.0) < 1e-5
    assert abs(5.0 * float(e5[0, 0, 0]) ** 2 - 20.0 * float(e20[0, 0, 0]) ** 2) < 1e-6

    # 2. Verify epoch-0 ratio == 1.0000 on 24x10 under dim_scale_std=True
    torch.manual_seed(88)
    net = SQ.SeqAIO("d64,l2,h4,m8,g2,q,u,f1,r2", w=16)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    log_std = torch.nn.Parameter(ls.clone())
    std_opt = torch.optim.Adam([log_std], lr=3e-4)
    critic = BeliefPrivCritic(d=64, layers=1, nheads=4)
    fac = NoDiffEnvFactory(
        size_weights=((24, 10, 1.0),),
        batch_by_size={(24, 10): 2},
        mixture="stage13_h5",
        mech_prob=0.0,
        unpaired_prob=0.5,
        faults_prob=0.0,
        stay_min=1,
        stay_max=1,
        teacher_mode=None,
        precompute_baselines=True,
        precompute_teacher_baseline=False,
        baseline_steps=24,
        base_seed=43_200_000,
    )
    ready = fac.build_one(force_mech=False)
    ch, ci = collect_rollout_chunk(
        net,
        ready,
        device=torch.device("cpu"),
        rollout_steps=24,
        snap_stride=8,
        stochastic=True,
        log_std=log_std,
        collect_priv=True,
        need_teacher=False,
        need_rel_labels=False,
        reward_mode="hold_norm",
        split_std=True,
        dim_scale_std=True,
    )
    rs = RunningScale(init_scale=10.0)
    compute_gae_for_chunk(ch, ci["bootstrap_feats"], critic, device=torch.device("cpu"), ret_scale=rs)
    mb = slice_deterministic_subwindows([ch], ahead=8, win_len=16, batch_size=2)[0]
    net.eval()
    with torch.no_grad():
        mp, _, mk, _ = net.steps_parallel(mb["obs"], mb["prev"], mem_in=mb["mem_in"], rel0=mb["rel0"], ahead=mb["ahead"], need_read=False, grad_ckpt=False)
        lsp = _expand_log_std(log_std.detach(), mb["told_mask"], mp.shape[0], mp.shape[1], mp.shape[2], split_std=True, dim_scale_std=True)
        z_anc = mp + lsp.exp().clamp(0.02, 0.75) * mb["act_eps"]
        mb["act_raw"] = z_anc
        mb["old_logp_mv"], _ = squashed_gaussian_log_prob_per_mv(mp, lsp, z_anc, mk)
    st0 = rl_update_step(
        net, log_std, opt, std_opt, mb, kl_coef=0.0, ent_coef=0.0, split_std=True, dim_scale_std=True, rel_id_coef=0.0, grad_ckpt=False
    )
    assert st0["approx_kl"] < 1e-6 and st0["clip_frac"] == 0.0

    # 3. End-to-end smoke test of Stage B PPO with --dim-scale-std and --teacher-bc-prob 1.0
    out_dir = tmp_path / "ppo_onpolicy_bc"
    last = train(
        [
            "--mode", "ppo",
            "--out", str(out_dir),
            "--seq", "d64,l2,h4,m8,g2,q,u,f1,r2",
            "--w", "16",
            "--device", "cpu",
            "--no-grad-ckpt",
            "--mixture", "stage13_h5",
            "--sizes", "12x5:1.0",
            "--batch-12", "4",
            "--mech-prob", "0.0",
            "--unpaired", "0.25",
            "--faults", "0.0",
            "--prefetch-workers", "0",
            "--rollout-steps", "24",
            "--ahead", "8",
            "--win-len", "16",
            "--snap-stride", "8",
            "--baseline-steps", "24",
            "--train-batch", "4",
            "--teacher-horizon", "24",
            "--reward-mode", "hold_norm",
            "--kl-told-only",
            "--split-std",
            "--dim-scale-std",
            "--teacher-bc-prob", "1.0",
            "--teacher-bc-epochs", "1",
            "--teacher-bc-noise", "0.02",
            "--dagger-aux", "0.0",
            "--rows", "1",
            "--save-every", "1",
            "--eval-snap-every", "0",
            "--seed", "43300000",
        ]
    )
    assert last["is_bc"] == 1.0
    assert "bc_t_rms" in last and "bc_t_sat" in last
    assert last["bc_t_sat"] < 0.15
    assert math.isfinite(last["loss_act"]) and math.isfinite(last["grad_norm"])


def test_stage13d_h5_score_reward(tmp_path):
    from aio.nodiff_train import train

    # Verify h5_score surviving rewards stay strictly in [-1.5, +1.0], Hold=0, and end-to-end PPO runs cleanly
    torch.manual_seed(91)
    net = SQ.SeqAIO("d64,l2,h4,m8,g2,q,u,f1,r2", w=16)
    fac = NoDiffEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 4},
        mixture="stage13_h5",
        mech_prob=0.0,
        unpaired_prob=0.25,
        faults_prob=0.0,
        stay_min=1,
        stay_max=1,
        teacher_mode=None,
        precompute_baselines=True,
        precompute_teacher_baseline=False,
        baseline_steps=24,
        base_seed=43_400_000,
    )
    ready = fac.build_one(force_mech=False)
    log_std = torch.nn.Parameter(torch.tensor([math.log(0.14), math.log(0.12)], dtype=torch.float32))
    ch, ci = collect_rollout_chunk(
        net,
        ready,
        device=torch.device("cpu"),
        rollout_steps=24,
        snap_stride=8,
        stochastic=True,
        log_std=log_std,
        collect_priv=True,
        need_teacher=False,
        need_rel_labels=False,
        reward_mode="h5_score",
        split_std=True,
        dim_scale_std=True,
    )
    surv = ch.step_valid & (~ch.done)
    assert bool(surv.any())
    assert float(ch.reward[surv].min().item()) >= -1.5001
    assert float(ch.reward[surv].max().item()) <= 1.0001
    assert ch.belief_g is not None and ch.belief_g.shape[-1] == 5

    out_dir = tmp_path / "ppo_h5_score"
    last = train(
        [
            "--mode", "ppo",
            "--out", str(out_dir),
            "--seq", "d64,l2,h4,m8,g2,q,u,f1,r2",
            "--w", "16",
            "--device", "cpu",
            "--no-grad-ckpt",
            "--mixture", "stage13_h5",
            "--sizes", "12x5:1.0",
            "--batch-12", "4",
            "--mech-prob", "0.0",
            "--unpaired", "0.25",
            "--faults", "0.0",
            "--prefetch-workers", "0",
            "--rollout-steps", "24",
            "--ahead", "8",
            "--win-len", "16",
            "--snap-stride", "8",
            "--baseline-steps", "24",
            "--train-batch", "4",
            "--reward-mode", "h5_score",
            "--kl-told-only",
            "--split-std",
            "--dim-scale-std",
            "--teacher-bc-prob", "0.0",
            "--dagger-aux", "0.0",
            "--rows", "1",
            "--save-every", "1",
            "--eval-snap-every", "0",
            "--seed", "43500000",
        ]
    )
    assert math.isfinite(last["mean_raw_return"]) and math.isfinite(last["grad_norm"])


def test_stage13e_cover_start_ahead128_and_h5_log(tmp_path):
    """Verify full-trajectory cold-start + ahead=128 tiling (100% step coverage, bit-exact steps_parallel),
    drift-batch BC gating, and h5_log non-saturating H5 reward."""
    from aio.nodiff_env import TrajectoryChunk, slice_deterministic_subwindows
    from aio.nodiff_train import train

    # 1. Exact 100% step coverage [0..383] with ahead=128, win_len=64, stride=32
    B, L = 2, 384
    step_ids = torch.arange(L, dtype=torch.float32)[None, :, None].expand(B, L, 1)
    ch_syn = TrajectoryChunk(
        dims=(12, 5),
        is_mech=False,
        snap_stride=32,
        obs=step_ids.clone(),
        prev=torch.zeros(B, L, 5),
        mem_in=None,
        rel_snaps=torch.arange(L // 32, dtype=torch.float32)[None, :, None].expand(B, L // 32, 1),
        act_exec=step_ids.expand(B, L, 5).clone(),
        act_raw=torch.zeros(B, L, 5),
        old_logp=torch.zeros(B, L),
        act_teacher=None,
        told_mask=torch.ones(B, dtype=torch.bool),
        mv_mask=torch.ones(B, 5),
        rows_mask=torch.ones(B, 12),
        link=torch.zeros(B, 12, 5),
        step_valid=torch.ones(B, L, dtype=torch.bool),
        reward=torch.zeros(B, L),
        done=torch.zeros(B, L, dtype=torch.bool),
        shock_weight=torch.ones(B, L),
    )
    rng = torch.Generator().manual_seed(135)
    mbs = slice_deterministic_subwindows([ch_syn], ahead=128, win_len=64, batch_size=4, rng=rng, cover_start=True)
    aheads = sorted({mb["ahead"] for mb in mbs})
    assert aheads == [0, 64, 128], f"Expected exact ahead ramp [0, 64, 128], got {aheads}"
    # Every active step 0..383 must appear exactly B=2 times across mbs!
    counts = torch.zeros(L, dtype=torch.long)
    for mb in mbs:
        assert mb["obs"].shape[1] == mb["ahead"] + mb["win_len"]
        assert mb["act_exec"].shape[1] == 64
        # Verify alignment between obs[:, ahead:] and act_exec
        assert torch.equal(mb["obs"][:, mb["ahead"] :, 0], mb["act_exec"][:, :, 0])
        if mb["ahead"] == 0:
            assert float(mb["rel0"].abs().max().item()) == 0.0
        for s_val in mb["act_exec"][:, :, 0].reshape(-1).long().tolist():
            counts[s_val] += 1
    assert bool((counts == B).all()), f"Incomplete/uneven coverage: min={counts.min()}, max={counts.max()}"

    # 2. Verify h5_log reward values + end-to-end PPO with cover_start=True and ahead=w
    torch.manual_seed(95)
    net = SQ.SeqAIO("d64,l2,h4,m8,g2,q,u,f1,r2", w=16)
    fac = NoDiffEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 4},
        mixture="stage13_h5",
        mech_prob=0.0,
        unpaired_prob=0.25,
        faults_prob=0.0,
        stay_min=1,
        stay_max=1,
        teacher_mode=None,
        precompute_baselines=True,
        precompute_teacher_baseline=False,
        baseline_steps=24,
        base_seed=43_600_000,
    )
    ready = fac.build_one(force_mech=False)
    log_std = torch.nn.Parameter(torch.tensor([math.log(0.14), math.log(0.12)], dtype=torch.float32))
    ch, _ = collect_rollout_chunk(
        net,
        ready,
        device=torch.device("cpu"),
        rollout_steps=32,
        snap_stride=8,
        stochastic=True,
        log_std=log_std,
        collect_priv=True,
        need_teacher=False,
        need_rel_labels=False,
        reward_mode="h5_log",
        split_std=True,
        dim_scale_std=True,
    )
    surv = ch.step_valid & (~ch.done)
    assert bool(surv.any())
    assert float(ch.reward[surv].max().item()) <= 1.0001
    assert torch.isfinite(ch.reward).all()

    out_dir = tmp_path / "ppo_h5_log"
    last = train(
        [
            "--mode", "ppo",
            "--out", str(out_dir),
            "--seq", "d64,l2,h4,m8,g2,q,u,f1,r2",
            "--w", "16",
            "--device", "cpu",
            "--no-grad-ckpt",
            "--mixture", "stage13_h5",
            "--sizes", "12x5:1.0",
            "--batch-12", "4",
            "--mech-prob", "0.0",
            "--unpaired", "0.25",
            "--faults", "0.0",
            "--prefetch-workers", "0",
            "--rollout-steps", "32",
            "--ahead", "16",
            "--win-len", "16",
            "--snap-stride", "8",
            "--baseline-steps", "24",
            "--train-batch", "4",
            "--reward-mode", "h5_log",
            "--kl-told-only",
            "--split-std",
            "--dim-scale-std",
            "--teacher-bc-prob", "0.0",
            "--dagger-aux", "0.0",
            "--rows", "1",
            "--save-every", "1",
            "--eval-snap-every", "0",
            "--seed", "43700000",
        ]
    )
    assert math.isfinite(last["mean_raw_return"]) and math.isfinite(last["grad_norm"])


def test_stage13f_dart_onpolicy_bc_and_anchor_rejected(tmp_path):
    """Verify clean Stage A DART on-teacher-policy BC (`--onpolicy-teacher-gate --anchor-rejected`):
    - Accepts low-sat winning StaticMPC episodes (including multi_fault_stress)
    - Routes blind, drift, and weak-teacher episodes to frozen ref_net self-distillation anchor
    - Tiles full t = 0..L-1 with cover_start=True and exact ahead=w context."""
    from aio.nodiff_train import train

    out_dir = tmp_path / "stage13f_dart_bc"
    last = train(
        [
            "--mode", "dagger",
            "--out", str(out_dir),
            "--seq", "d64,l2,h4,m8,g2,q,u,f1,r2",
            "--w", "16",
            "--device", "cpu",
            "--no-grad-ckpt",
            "--mixture", "stage13_h5",
            "--sizes", "12x5:1.0",
            "--batch-12", "4",
            "--mech-prob", "0.0",
            "--unpaired", "0.25",
            "--faults", "0.25",
            "--stay-min", "1",
            "--stay-max", "1",
            "--prefetch-workers", "0",
            "--teacher", "static",
            "--teacher-horizon", "24",
            "--teacher-relin", "0",
            "--teacher-mix", "1.0",
            "--teacher-noise", "0.03",
            "--onpolicy-teacher-gate",
            "--anchor-rejected",
            "--blind-anchor-coef", "0.35",
            "--dagger-epochs", "1",
            "--rollout-steps", "32",
            "--ahead", "16",
            "--win-len", "16",
            "--snap-stride", "8",
            "--baseline-steps", "24",
            "--train-batch", "4",
            "--rows", "2",
            "--save-every", "1",
            "--eval-snap-every", "0",
            "--seed", "43800000",
        ]
    )
    assert last["iter"] == 2 and last["updates"] > 0
    assert math.isfinite(last["loss_act"]) and math.isfinite(last["loss_blind_anc"])
    assert math.isfinite(last["grad_norm"]) and "bc_t_rms" in last and "bc_t_sat" in last
    assert last["bc_t_sat"] < 0.15


def test_stage14_crn_grpo_valid_masked_and_scale_invariant(tmp_path):
    """Verify CRN-GRPO advantages:
    1. Post-trip dead (step_valid=False) slots never corrupt surviving rollouts' mean/std.
    2. Plants differing by 1000x raw loss scale (H=0.2 vs H=200) get identical O(1) advantage scale.
    3. End-to-end --mode grpo with cover_start=True, ahead=w, split_std, dim_scale_std runs cleanly."""
    from aio.nodiff_env import TrajectoryChunk
    from aio.nodiff_train import RunningScale, compute_grpo_group_advantages, train

    B, L = 2, 16
    gamma = 0.995
    # Plant 0: small scale [-0.2, -0.4, -0.6, -0.8]; Plant 1: 1000x larger [-200, -400, -600, -800]
    # Plus rollout 0 trips at t=5 on Plant 0 (so t>5 has step_valid=False on rollout 0!)
    def _mk(r0, r1, trip0=False):
        rew = torch.zeros(B, L)
        rew[0] = r0
        rew[1] = r1
        done = torch.zeros(B, L, dtype=torch.bool)
        valid = torch.ones(B, L, dtype=torch.bool)
        if trip0:
            rew[0, 5] = -500.0 / (1.0 - gamma)
            done[0, 5] = True
            valid[0, 6:] = False
            rew[0, 6:] = 0.0
        return TrajectoryChunk(
            dims=(12, 5), is_mech=False, snap_stride=8,
            obs=torch.zeros(B, L, 1), prev=torch.zeros(B, L, 5),
            mem_in=None, rel_snaps=None,
            act_exec=torch.zeros(B, L, 5), act_raw=torch.zeros(B, L, 5),
            old_logp=torch.zeros(B, L), act_teacher=None,
            told_mask=torch.ones(B, dtype=torch.bool),
            mv_mask=torch.ones(B, 5), rows_mask=torch.ones(B, 12), link=torch.zeros(B, 12, 5),
            step_valid=valid, reward=rew, done=done, shock_weight=torch.ones(B, L),
        )

    chs = [
        _mk(-0.2, -200.0, trip0=True),
        _mk(-0.4, -400.0, trip0=False),
        _mk(-0.6, -600.0, trip0=False),
        _mk(-0.8, -800.0, trip0=False),
    ]
    rs = RunningScale(init_scale=10.0)
    st = compute_grpo_group_advantages(chs, gamma=gamma, ret_scale=rs)
    assert math.isfinite(st["grpo_std"]) and st["grpo_std"] > 0.0
    # After t=5 on Plant 0, rollout 0 is dead (A=0), and surviving rollouts 1,2,3 MUST have zero-mean
    # advantages centered on {-0.4, -0.6, -0.8} (so rollout 1 > 0, rollout 2 ~ 0, rollout 3 < 0)!
    assert float(chs[0].advantages[0, 8].item()) == 0.0
    assert float(chs[1].advantages[0, 8].item()) > 0.5
    assert abs(float(chs[2].advantages[0, 8].item())) < 1e-4
    assert float(chs[3].advantages[0, 8].item()) < -0.5
    # Before trip (t=3 on Plant 0), tripped rollout 0 is strongly negative, surviving rollouts > 0
    assert float(chs[0].advantages[0, 3].item()) < -1.0
    assert float(chs[1].advantages[0, 3].item()) > 0.3
    # Scale invariance on Plant 1 (1000x larger): rollout 0 (-200) > 1.0, rollout 3 (-800) < -1.0
    assert float(chs[0].advantages[1, 8].item()) > 1.0
    assert float(chs[3].advantages[1, 8].item()) < -1.0

    # End-to-end --mode grpo smoke test with cover_start=True + ahead=16
    out_dir = tmp_path / "stage14_crn_grpo"
    last = train(
        [
            "--mode", "grpo",
            "--grpo-group", "2",
            "--out", str(out_dir),
            "--seq", "d64,l2,h4,m8,g2,q,u,f1,r2",
            "--w", "16",
            "--device", "cpu",
            "--no-grad-ckpt",
            "--mixture", "stage13_h5",
            "--sizes", "12x5:1.0",
            "--batch-12", "2",
            "--mech-prob", "0.0",
            "--unpaired", "0.5",
            "--faults", "0.25",
            "--prefetch-workers", "0",
            "--rollout-steps", "32",
            "--ahead", "16",
            "--win-len", "16",
            "--snap-stride", "8",
            "--train-batch", "4",
            "--ppo-epochs", "2",
            "--reward-mode", "raw",
            "--kl-coef", "0.015",
            "--kl-told-only",
            "--split-std",
            "--dim-scale-std",
            "--init-std", "0.07",
            "--blind-init-std", "0.09",
            "--smooth-act", "0.0",
            "--dagger-aux", "0.0",
            "--rows", "1",
            "--save-every", "1",
            "--eval-snap-every", "0",
            "--seed", "44000000",
        ]
    )
    assert last["iter"] == 1 and last["updates"] > 0
    assert math.isfinite(last["loss_pg"]) and math.isfinite(last["grad_norm"]) and math.isfinite(last["grpo_std"])

    # Teacher-less mechanistic batches must skip rel_probe supervision rather than training on fake all-zero gain labels
    fac_m = NoDiffEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 2},
        mech_prob=1.0,
        mech_batch=2,
        mech_fams_per_batch=1,
        unpaired_prob=0.5,
        faults_prob=0.0,
        stay_min=1,
        stay_max=1,
        teacher_mode=None,
        base_seed=44_001_000,
    )
    ready_m = fac_m.build_one(force_mech=True)
    net_m = SQ.SeqAIO("d64,l2,h4,m8,g2,q,u,f1,r2", w=16)
    ch_m, _ = collect_rollout_chunk(
        net_m,
        ready_m,
        device=torch.device("cpu"),
        rollout_steps=16,
        snap_stride=8,
        stochastic=False,
        need_teacher=False,
        need_rel_labels=True,
    )
    assert ch_m.rel_true_snaps is None


def test_stage15_block_exploration_and_ref_ema(tmp_path):
    """Verify multi-scale piecewise-constant block exploration (--noise-blocks) and mirror-descent --ref-ema:
    1. act_eps is strictly constant within each K-step block and independent across blocks.
    2. Epoch-0 block PPO importance ratio == 1.0000 exactly (zero approx_kl / zero clip_frac at ppo_epochs=1).
    3. End-to-end --mode grpo --noise-blocks 4:0.5,8:0.5 --ref-ema 0.99 runs cleanly and updates."""
    from aio.nodiff_train import RunningScale, compute_grpo_group_advantages, parse_noise_blocks, train

    nbs = parse_noise_blocks("1:0.25,4:0.35,8:0.40")
    assert [k for k, _ in nbs] == [1, 4, 8]
    assert abs(sum(w for _, w in nbs) - 1.0) < 1e-6

    torch.manual_seed(151)
    net = SQ.SeqAIO("d64,l2,h4,m8,g2,q,u,f1,r2", w=16)
    fac = NoDiffEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 4},
        mixture="stage13_h5",
        mech_prob=0.0,
        unpaired_prob=0.25,
        faults_prob=0.0,
        stay_min=1,
        stay_max=1,
        teacher_mode=None,
        base_seed=45_000_000,
    )
    ready = fac.build_one(force_mech=False)
    log_std = torch.nn.Parameter(torch.tensor([math.log(0.08), math.log(0.12)], dtype=torch.float32))

    # Compare K=1 white noise vs K=8 block noise on IDENTICAL plants
    chs_k1, chs_k8 = [], []
    for gi in range(4):
        c1, _ = collect_rollout_chunk(
            net, ready, device=torch.device("cpu"), rollout_steps=64, snap_stride=8,
            stochastic=True, log_std=log_std, need_teacher=False, need_rel_labels=False,
            split_std=True, dim_scale_std=True, noise_block=1, rng_seed=ready.seed + gi * 10007,
        )
        c8, _ = collect_rollout_chunk(
            net, ready, device=torch.device("cpu"), rollout_steps=64, snap_stride=8,
            stochastic=True, log_std=log_std, need_teacher=False, need_rel_labels=False,
            split_std=True, dim_scale_std=True, noise_block=8, rng_seed=ready.seed + gi * 10007,
        )
        chs_k1.append(c1)
        chs_k8.append(c8)

    # Verify strict block constancy within [0..7] and independence across [0] vs [8]
    e8 = chs_k8[0].act_eps.float()
    assert torch.allclose(e8[:, 0:1].expand(-1, 8, -1), e8[:, 0:8], atol=1e-4)
    assert torch.allclose(e8[:, 8:9].expand(-1, 8, -1), e8[:, 8:16], atol=1e-4)
    assert not torch.allclose(e8[:, 0], e8[:, 8], atol=1e-2)

    st1 = compute_grpo_group_advantages(chs_k1, gamma=0.995, ret_scale=RunningScale(10.0))
    st8 = compute_grpo_group_advantages(chs_k8, gamma=0.995, ret_scale=RunningScale(10.0))
    assert st8["grpo_std"] > st1["grpo_std"], f"Expected K=8 grpo_std ({st8['grpo_std']}) > K=1 ({st1['grpo_std']})"

    # End-to-end --mode grpo with --noise-blocks 8 --ref-ema 0.99 (ppo_epochs=1 proves exact ratio=1.0 at epoch 0!)
    out_dir = tmp_path / "stage15_block_grpo"
    last = train(
        [
            "--mode", "grpo",
            "--grpo-group", "2",
            "--noise-blocks", "8:1.0",
            "--ref-ema", "0.99",
            "--out", str(out_dir),
            "--seq", "d64,l2,h4,m8,g2,q,u,f1,r2",
            "--w", "16",
            "--device", "cpu",
            "--no-grad-ckpt",
            "--mixture", "stage13_h5",
            "--sizes", "12x5:1.0",
            "--batch-12", "2",
            "--mech-prob", "0.0",
            "--unpaired", "0.5",
            "--faults", "0.0",
            "--prefetch-workers", "0",
            "--rollout-steps", "32",
            "--ahead", "16",
            "--win-len", "16",
            "--snap-stride", "8",
            "--train-batch", "4",
            "--ppo-epochs", "2",
            "--reward-mode", "raw",
            "--kl-coef", "0.006",
            "--kl-told-only",
            "--split-std",
            "--dim-scale-std",
            "--init-std", "0.08",
            "--blind-init-std", "0.12",
            "--smooth-act", "0.0",
            "--dagger-aux", "0.0",
            "--rows", "1",
            "--save-every", "1",
            "--eval-snap-every", "0",
            "--seed", "45000000",
        ]
    )
    assert last["iter"] == 1 and last["updates"] > 0 and last["noise_block"] == 8.0
    assert math.isfinite(last["loss_pg"]) and math.isfinite(last["grad_norm"]) and math.isfinite(last["grpo_std"])
    assert last["approx_kl"] < 0.25


def test_batched_crn_grpo_equivalence_synth_and_mech():
    """Verify batched `(G * B)` CRN-GRPO rollout matches sequential `G` rollouts bit-closely on BOTH
    synthetic (including crossing HORIZON=360 continuation window + faults + blind!) and MIT `mech-dev`."""
    from aio.nodiff_env import collect_grpo_group_chunks
    from aio.nodiff_train import RunningScale, compute_grpo_group_advantages

    torch.manual_seed(167)
    net = SQ.SeqAIO("d64,l2,h4,m8,g2,q,u,f1,r2", w=16)
    log_std = torch.nn.Parameter(torch.tensor([math.log(0.08), math.log(0.12)], dtype=torch.float32))

    # 1. Synthetic batch with faults + blind + crossing HORIZON=360 (start_k=350, L=20 -> crosses k=360!)
    fac_s = NoDiffEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 3},
        mixture="stage13_h5",
        mech_prob=0.0,
        unpaired_prob=0.35,
        faults_prob=0.35,
        stay_min=1,
        stay_max=1,
        teacher_mode=None,
        base_seed=46_000_000,
    )
    ready_s = fac_s.build_one(force_mech=False)
    seq_s = []
    for gi in range(3):
        ch, _ = collect_rollout_chunk(
            net, ready_s, device=torch.device("cpu"), rollout_steps=20, snap_stride=8,
            stochastic=True, log_std=log_std, need_teacher=False, need_rel_labels=True,
            split_std=True, dim_scale_std=True, noise_block=4,
            rng_seed=ready_s.seed + gi * 10007, start_k=350,
        )
        seq_s.append(ch)
    bat_s, ci_s = collect_grpo_group_chunks(
        net, ready_s, group_size=3, device=torch.device("cpu"), rollout_steps=20, snap_stride=8,
        stochastic=True, log_std=log_std, need_teacher=False, need_rel_labels=True,
        split_std=True, dim_scale_std=True, noise_block=4, start_k=350, clear_rooms_after=True,
    )
    assert len(bat_s) == 3 and ci_s["env_steps"] == 3 * 3 * 20
    assert len(net.rooms) == 0, "Expected Room KV cache to be freed after clear_rooms_after=True"
    for gi in range(3):
        assert torch.allclose(seq_s[gi].obs, bat_s[gi].obs, atol=1e-4, rtol=1e-4)
        assert torch.allclose(seq_s[gi].act_exec, bat_s[gi].act_exec, atol=1e-4, rtol=1e-4)
        assert torch.allclose(seq_s[gi].act_eps.float(), bat_s[gi].act_eps.float(), atol=1e-4)
        assert torch.allclose(seq_s[gi].reward, bat_s[gi].reward, atol=1e-4, rtol=1e-4)
        assert torch.allclose(seq_s[gi].old_logp, bat_s[gi].old_logp, atol=1e-4, rtol=1e-4)
        assert seq_s[gi].rel_true_snaps is not None and bat_s[gi].rel_true_snaps is not None
        assert torch.allclose(seq_s[gi].rel_true_snaps.float(), bat_s[gi].rel_true_snaps.float(), atol=1e-3)
    st_seq = compute_grpo_group_advantages(seq_s, gamma=0.995, ret_scale=RunningScale(10.0))
    st_bat = compute_grpo_group_advantages(bat_s, gamma=0.995, ret_scale=RunningScale(10.0))
    assert abs(st_seq["grpo_std"] - st_bat["grpo_std"]) < 1e-3
    for gi in range(3):
        assert torch.allclose(seq_s[gi].advantages, bat_s[gi].advantages, atol=1e-3)

    # 2. Mechanistic (mech-dev) batch: exact CRN equivalence + teacher-less rel_true_snaps stays None
    fac_m = NoDiffEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 2},
        mixture="stage13_h5",
        mech_prob=1.0,
        mech_batch=2,
        mech_fams_per_batch=2,
        unpaired_prob=0.0,
        faults_prob=0.0,
        stay_min=1,
        stay_max=1,
        teacher_mode=None,
        base_seed=46_100_000,
    )
    ready_m = fac_m.build_one(force_mech=True)
    seq_m = []
    for gi in range(3):
        ch, _ = collect_rollout_chunk(
            net, ready_m, device=torch.device("cpu"), rollout_steps=16, snap_stride=8,
            stochastic=True, log_std=log_std, need_teacher=False, need_rel_labels=True,
            split_std=True, dim_scale_std=True, noise_block=4, rng_seed=ready_m.seed + gi * 10007,
        )
        seq_m.append(ch)
    bat_m, _ = collect_grpo_group_chunks(
        net, ready_m, group_size=3, device=torch.device("cpu"), rollout_steps=16, snap_stride=8,
        stochastic=True, log_std=log_std, need_teacher=False, need_rel_labels=True,
        split_std=True, dim_scale_std=True, noise_block=4, clear_rooms_after=True,
    )
    for gi in range(3):
        assert bat_m[gi].rel_true_snaps is None
        assert torch.allclose(seq_m[gi].obs, bat_m[gi].obs, atol=1e-4, rtol=1e-4)
        assert torch.allclose(seq_m[gi].act_exec, bat_m[gi].act_exec, atol=1e-4, rtol=1e-4)
        assert torch.allclose(seq_m[gi].reward, bat_m[gi].reward, atol=1e-4, rtol=1e-4)


def test_stage15b_grad_accum_and_adamw_lr_mult(tmp_path):
    """Verify --grad-accum 2, --adamw-lr-mult 0.35, and --ref-sync-blend 0.04 work cleanly end-to-end."""
    from aio.nodiff_train import train

    out_dir = tmp_path / "stage15b_ga"
    last = train(
        [
            "--mode", "grpo",
            "--grpo-group", "2",
            "--noise-blocks", "4:1.0",
            "--ref-ema", "0.9995",
            "--ref-sync-blend", "0.04",
            "--adamw-lr-mult", "0.35",
            "--grad-accum", "2",
            "--out", str(out_dir),
            "--seq", "d64,l2,h4,m8,g2,q,u,f1,r2",
            "--w", "16",
            "--device", "cpu",
            "--no-grad-ckpt",
            "--mixture", "stage13_h5",
            "--sizes", "12x5:1.0",
            "--batch-12", "4",
            "--mech-prob", "0.0",
            "--unpaired", "0.25",
            "--faults", "0.0",
            "--prefetch-workers", "0",
            "--rollout-steps", "32",
            "--ahead", "16",
            "--win-len", "16",
            "--snap-stride", "8",
            "--train-batch", "4",
            "--ppo-epochs", "1",
            "--reward-mode", "raw",
            "--kl-coef", "0.012",
            "--kl-told-only",
            "--split-std",
            "--dim-scale-std",
            "--init-std", "0.08",
            "--blind-init-std", "0.12",
            "--smooth-act", "0.0",
            "--dagger-aux", "0.0",
            "--rows", "1",
            "--save-every", "1",
            "--eval-snap-every", "0",
            "--seed", "47000000",
        ]
    )
    assert last["iter"] == 1 and last["updates"] >= 1
    assert math.isfinite(last["loss_pg"]) and math.isfinite(last["grad_norm"]) and last["grad_norm"] > 0.0


def test_stage16_stock_iz_and_k16_block_grpo(tmp_path):
    """Stage 16: verify --stock-p / --iz-p inject integrating-zone loops into fault/shock families
    and K=16 block exploration aligns cleanly with win_len=32/64 GRPO updates."""
    from aio.nodiff_train import train

    # 1. multi_fault_stress defaults to iz_eff=0.0; overriding stock_p=0.45, iz_p=0.50 produces integrating zone CVs
    fac_def = NoDiffEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 16},
        mixture="multi_fault_stress",
        mech_prob=0.0,
        faults_prob=0.20,
        teacher_mode=None,
        base_seed=48000000,
    )
    fac_iz = NoDiffEnvFactory(
        size_weights=((12, 5, 1.0),),
        batch_by_size={(12, 5): 16},
        mixture="multi_fault_stress",
        mech_prob=0.0,
        faults_prob=0.20,
        stock_p=0.45,
        iz_p=0.50,
        teacher_mode=None,
        base_seed=48000000,
    )
    b_def = fac_def.build_one(force_mech=False).batch
    b_iz = fac_iz.build_one(force_mech=False).batch
    iz_def = int(((b_def.c["integ"] > 0) & (b_def.c["zon"] > 0)).any(-1).sum().item())
    iz_new = int(((b_iz.c["integ"] > 0) & (b_iz.c["zon"] > 0)).any(-1).sum().item())
    assert iz_def == 0 and iz_new > 0

    # 2. End-to-end K=16 block GRPO + --stock-p/--iz-p + --gamma 0.99 smoke test
    out_dir = tmp_path / "stage16_k16"
    last = train(
        [
            "--mode", "grpo",
            "--grpo-group", "2",
            "--noise-blocks", "16:1.0",
            "--gamma", "0.99",
            "--ref-ema", "0.9995",
            "--ref-sync-blend", "0.04",
            "--adamw-lr-mult", "0.35",
            "--grad-accum", "2",
            "--stock-p", "0.42",
            "--iz-p", "0.50",
            "--out", str(out_dir),
            "--seq", "d64,l2,h4,m8,g2,q,u,f1,r2",
            "--w", "16",
            "--device", "cpu",
            "--no-grad-ckpt",
            "--mixture", "stage13_h5",
            "--sizes", "12x5:1.0",
            "--batch-12", "4",
            "--mech-prob", "0.0",
            "--unpaired", "0.25",
            "--faults", "0.20",
            "--prefetch-workers", "0",
            "--rollout-steps", "64",
            "--ahead", "16",
            "--win-len", "32",
            "--snap-stride", "16",
            "--train-batch", "4",
            "--ppo-epochs", "1",
            "--reward-mode", "raw",
            "--kl-coef", "0.012",
            "--kl-told-only",
            "--split-std",
            "--dim-scale-std",
            "--init-std", "0.075",
            "--blind-init-std", "0.12",
            "--smooth-act", "0.0",
            "--dagger-aux", "0.0",
            "--rows", "1",
            "--save-every", "1",
            "--eval-snap-every", "0",
            "--seed", "48000010",
        ]
    )
    assert last["iter"] == 1 and last["updates"] >= 1
    assert abs(float(last["noise_block"]) - 16.0) < 1e-6
    assert math.isfinite(last["loss_pg"]) and math.isfinite(last["grad_norm"]) and last["grad_norm"] > 0.0










