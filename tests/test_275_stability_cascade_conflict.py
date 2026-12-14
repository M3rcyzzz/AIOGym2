"""Regression tests for Issue #275 upgrades:
  1. Optional `Obs` realized readback (`mv_achieved`), inner-loop saturation (`mv_sat`), and
     confirmation (`mv_confirmed`) across normalized/physical units, permutations, and HF `modeling_aio`.
  2. `AIOM3Net` 16-D MV encoder with exact #274 dual-orientation MV flip equivariance and 100%
     backward compatibility with legacy 12-D M.3 checkpoints and 12-D recorded FieldEpisodes.
  3. Synthetic hard safety trip interlocks (`trip_lo`/`trip_hi`) and declarative `CapSpec`
     inner-loop curtailment + recovery (with strictly causal `freeze_at` and safe `concat_batches`).
  4. Upgraded `safety_trip_unstable` (true open-loop unstable tracked & zone modes) and new
     `constraint_conflict_cascade` family with `DMCSolver` integrating-zone target shedding.
  5. End-to-end M.3 training rollout and gradient step on mixed batches containing both families.
"""
from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import hflash
from aio.m2_env import AdaptiveCausalOracleM2
from aio.m2_net import AuxWorldHeadsM2, MF_M2, MF_M3, encode_public_obs_m2, encode_public_obs_m2_dual
from aio.m2_train import collect_base_and_tree_m2, train_base_step_m2, train_tree_rl_step_m2
from aio.m3_net import (
    AIOM3Controller,
    AIOM3Net,
    load_aio_m3_policy,
    resolve_aio_m3_policy_cfg,
    save_aio_m3_ckpt,
)
from aio.nodiff_env import ReadyBatch
from hflash.plants.prior import concat_batches
from hflash.protocol.obs import PublicSpec, apply_permutation, build_obs


def test_obs_optional_readback_sat_confirmed_units_and_permutation() -> None:
    """build_obs + apply_permutation handle optional mv_achieved/mv_sat/mv_confirmed without altering legacy keys."""
    y = np.array([10.0, 20.0], np.float32)
    z2 = np.zeros(2, np.float32)
    e2 = np.ones(2, np.float32)
    u = np.array([50.0, 8.0], np.float32)
    u_ach = np.array([10.0, 8.0], np.float32)
    u_lo = np.array([0.0, 0.0], np.float32)
    u_hi = np.array([60.0, 20.0], np.float32)
    slew = np.array([3.0, 1.0], np.float32)
    mv_sat = np.array([1.0, -1.0], np.float32)
    mv_conf = np.array([1.0, 0.0], np.float32)

    base_kw = dict(
        y=y, prev_y=y, target=y, prev_target=y, lo=y - 5.0, hi=y + 5.0, scale=e2, tol=e2,
        cv_mask=e2, cv_is_tracked=e2, cv_is_zone=z2, cv_is_dv=z2, cv_known=e2, cv_age=z2, cv_priority=e2,
        u=u, prev_u=u, u_lo=u_lo, u_hi=u_hi, slew=slew, mv_mask=e2,
        pairing=np.eye(2, dtype=np.float32), gain_sign=np.array([1.0, -1.0], np.float32), dt=np.float32(30.0),
    )
    obs_legacy = build_obs(**base_kw, units="physical")
    assert "mv_achieved" not in obs_legacy and "mv_sat" not in obs_legacy and "mv_confirmed" not in obs_legacy

    obs_phys = build_obs(**base_kw, units="physical", mv_achieved=u_ach, mv_sat=mv_sat, mv_confirmed=mv_conf)
    obs_norm = build_obs(**base_kw, units="normalized", mv_achieved=u_ach, mv_sat=mv_sat, mv_confirmed=mv_conf)
    assert np.allclose(obs_phys["mv_achieved"], u_ach)
    assert np.allclose(obs_norm["mv_achieved"], 2.0 * (u_ach - u_lo) / (u_hi - u_lo) - 1.0, atol=1e-6)
    assert np.array_equal(obs_phys["mv_sat"], mv_sat)
    assert np.array_equal(obs_phys["mv_confirmed"], mv_conf)

    # Physical & normalized encodings produce bit-matching 16-D MV features
    _, mv_p, _, _, _, _ = encode_public_obs_m2(obs_phys, units="physical", mv_dim=MF_M3)
    _, mv_n, _, _, _, _ = encode_public_obs_m2(obs_norm, units="normalized", mv_dim=MF_M3)
    assert mv_p.shape == (2, MF_M3)
    assert torch.allclose(mv_p, mv_n, atol=1e-5)

    # Permutation reorders optional MV fields jointly with mv_pos
    obs_perm = apply_permutation(obs_phys, row_perm=[1, 0], mv_perm=[1, 0])
    assert np.allclose(obs_perm["mv_achieved"], u_ach[[1, 0]])
    assert np.array_equal(obs_perm["mv_sat"], mv_sat[[1, 0]])
    assert np.array_equal(obs_perm["mv_confirmed"], mv_conf[[1, 0]])


def test_m3_16d_mv_mirror_equivariance_and_legacy_12d_compat(tmp_path: Path) -> None:
    """AIOM3Net (d_mv_in=16) preserves exact #274 odd symmetry with mv_achieved/mv_sat & loads legacy 12-D ckpts."""
    torch.manual_seed(17)
    net16 = AIOM3Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=16, lags=(1, 2, 4, 8), max_lag=8).eval()
    assert net16.d_mv_in == MF_M3
    with torch.no_grad():
        net16.planner.mu_init[-1].weight.normal_(0.0, 0.25)
        net16.pair_mem0.out_proj[-1].weight.normal_(0.0, 0.20)

    def _obs(flip: bool, with_primary: bool) -> dict[str, torch.Tensor]:
        s = -1.0 if flip else 1.0
        u = torch.tensor([[0.75 * s]], dtype=torch.float32)
        u_prev = torch.tensor([[0.65 * s]], dtype=torch.float32)
        u_ach = torch.tensor([[0.25 * s]], dtype=torch.float32)
        u_lo = torch.tensor([[-1.0]], dtype=torch.float32)
        u_hi = torch.tensor([[1.0]], dtype=torch.float32)
        gs = torch.tensor([[s if with_primary else 0.0]], dtype=torch.float32)
        e2 = torch.ones(1, 2)
        z2 = torch.zeros(1, 2)
        o = build_obs(
            y=torch.tensor([[0.4, -0.3]]), prev_y=torch.tensor([[0.3, -0.2]]),
            target=z2, prev_target=z2, lo=-2.0 * e2, hi=2.0 * e2, scale=e2, tol=e2,
            cv_mask=e2, cv_is_tracked=e2, cv_is_zone=z2, cv_is_dv=z2, cv_known=e2, cv_age=z2, cv_priority=e2,
            u=u, prev_u=u_prev, u_lo=u_lo, u_hi=u_hi, slew=torch.tensor([[0.1]]),
            mv_mask=torch.ones(1, 1), pairing=torch.ones(1, 2, 1), gain_sign=gs,
            dt=torch.tensor([30.0]), units="physical",
            mv_achieved=u_ach, mv_sat=torch.tensor([[s]]), mv_confirmed=torch.ones(1, 1),
        )
        o["pair_sign"] = torch.tensor([[[s], [-s]]], dtype=torch.float32)
        return o

    for with_primary in (False, True):
        c_pos = AIOM3Controller(net16, device=torch.device("cpu"), amp=False)
        c_neg = AIOM3Controller(net16, device=torch.device("cpu"), amp=False)
        c_pos.reset(PublicSpec(ncv=2, nmv=1, dt=30.0, units="physical"))
        c_neg.reset(PublicSpec(ncv=2, nmv=1, dt=30.0, units="physical"))
        a_pos = c_pos.act(_obs(False, with_primary))
        a_neg = c_neg.act(_obs(True, with_primary))
        assert float((a_pos + a_neg).abs().max().item()) < 1e-5, f"with_primary={with_primary}: {a_pos} vs {a_neg}"

    # Legacy 12-D mv_feat input pads cleanly into 16-D AIOM3Net (e.g. legacy FieldEpisode NPZ)
    cv_f, mv_f12, pr, cm, mm, _ = encode_public_obs_m2(_obs(False, True), units="physical", mv_dim=MF_M2)
    with torch.no_grad():
        mu12, *_ = net16.forward_step(cv_f, mv_f12, pr, cm, mm)
        assert torch.isfinite(mu12).all()

    # Legacy checkpoint missing `d_mv_in` resolves cleanly to MF_M2=12 and round-trips
    net12 = AIOM3Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=16, lags=(1, 2, 4, 8), max_lag=8, d_mv_in=MF_M2).eval()
    ck_path = tmp_path / "legacy_m3_12d.pt"
    save_aio_m3_ckpt(str(ck_path), net12)
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
    ck["policy_cfg"].pop("d_mv_in", None)
    torch.save(ck, str(ck_path))
    assert resolve_aio_m3_policy_cfg(ck["policy_cfg"], from_checkpoint=True)["d_mv_in"] == MF_M2
    loaded12, _ = load_aio_m3_policy(str(ck_path), device="cpu")
    assert loaded12.d_mv_in == MF_M2


def test_concat_batches_preserves_trip_and_cap_without_false_trips() -> None:
    """concat_batches safely merges trip_lo/trip_hi (-inf/+inf defaults) and CapSpec across mixed families."""
    b_std = hflash.build(n=4, dims=(12, 5, 2, 2), family="standard_v2", seed=101, device="cpu", faults=0.0)
    b_con = hflash.build(n=4, dims=(12, 5, 2, 2), family="constraint_conflict_cascade", seed=202, device="cpu", faults=0.0)
    b_uns = hflash.build(n=4, dims=(12, 5, 2, 2), family="safety_trip_unstable", seed=303, device="cpu", faults=0.0)
    bm = concat_batches([b_std, b_con, b_uns])

    # Standard units must have -inf/+inf trip limits and inactive CapSpec
    assert torch.isneginf(bm.c["trip_lo"][:4]).all()
    assert torch.isposinf(bm.c["trip_hi"][:4]).all()
    assert bm.cap is not None and not bool(bm.cap.active[:4].any())
    assert bool(bm.cap.active[4:8].any())

    # Strictly causal freeze_at drops future curtailment and locks active curtailment
    k0_first = int(b_con.cap.k0[0, 0].item())
    fz_before = b_con.freeze_at(max(0, k0_first - 1))
    fz_during = b_con.freeze_at(k0_first + 2)
    assert not bool(fz_before.cap.active[0, 0])
    assert bool(fz_during.cap.active[0, 0])


def test_oracle_solves_constraint_conflict_cascade_zero_trips_and_m3_trains() -> None:
    """Oracle achieves 0/8 trips on constraint_conflict_cascade (where Hold trips heavily), and M.3 trains cleanly."""
    torch.set_num_threads(1)
    b_con = hflash.build(n=8, dims=(12, 5, 2, 2), family="constraint_conflict_cascade", seed=4242, device="cpu", faults=0.0)
    st_h = hflash.reset(b_con)
    zero_a = torch.zeros(8, 5)
    for k in range(260):
        st_h, _ = hflash.step(b_con, st_h, zero_a, k)
    hold_trips = int((st_h.tripped | st_h.fail).sum().item())
    assert hold_trips >= 4, f"Expected supply curtailment to cause Hold trips, got {hold_trips}/8"

    st_o = hflash.reset(b_con)
    orc = AdaptiveCausalOracleM2()
    orc.reset(b_con)
    saw_sat = False
    for k in range(260):
        obs = hflash.observe(b_con, st_o, k)
        if "mv_sat" in obs and float(obs["mv_sat"].abs().sum().item()) > 0:
            saw_sat = True
        s_sign = torch.where(obs["gain_sign"] < 0, -torch.ones_like(obs["gain_sign"]), torch.ones_like(obs["gain_sign"]))
        a_can, _ = orc.query(b_con, st_o, k, s_sign, obs["mv_mask"])
        st_o, _ = hflash.step(b_con, st_o, a_can * s_sign, k)
    orc_trips = int((st_o.tripped | st_o.fail).sum().item())
    assert orc_trips == 0, f"Expected Oracle to shed tracking and survive curtailment with 0 trips, got {orc_trips}/8"
    assert saw_sat, "Expected observe() to expose non-zero mv_sat during curtailment"

    # End-to-end M.3 (16-D MV) rollout + base/RL update on mixed unstable + cascade conflict batch
    b_uns = hflash.build(n=2, dims=(12, 5, 2, 2), family="safety_trip_unstable", seed=5151, device="cpu", faults=0.0)
    b_mix = concat_batches([b_con.select_units([0, 1]), b_uns])
    ready = ReadyBatch(
        batch=b_mix, teacher=None, dims=(12, 5), is_mech=False, seed=5151,
        stay_windows=1, unpaired=torch.zeros(4, dtype=torch.bool),
    )
    torch.manual_seed(7)
    pol = AIOM3Net(d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12)
    aux = AuxWorldHeadsM2(d=48, d_pair_in=16)
    cpu = torch.device("cpu")
    ep = collect_base_and_tree_m2(
        ready, pol, steps=64, device=cpu, amp=False, mode="policy",
        pair_drop_prob=0.0, pair_sign_prob=0.5, do_tree=True,
        n_forks=1, fork_batch=2, fork_k=6, fork_horizon=24, tail_mask_steps=8,
        rng=torch.Generator().manual_seed(11), sim_device="cpu",
    )
    assert ep["mv_obs"].shape[-1] == MF_M3
    opt = torch.optim.AdamW([*pol.parameters(), *aux.parameters()], lr=1e-4)
    st_b = train_base_step_m2(
        pol, copy.deepcopy(pol), aux, opt, ep,
        chunk_len=32, micro_batch=2, oracle_coef=1.0, world_coef=0.5, tr_coef=0.1,
        amp=False, device=cpu,
    )
    st_r = train_tree_rl_step_m2(
        pol, copy.deepcopy(pol), opt, ep, ep["tree_records"],
        ppo_coef=0.45, awr_coef=0.65, kl_coef=0.22, amp=False, device=cpu,
    )
    assert np.isfinite(st_b["l_orc"]) and np.isfinite(st_b["l_world"])
    assert np.isfinite(st_r["l_ppo"]) and np.isfinite(st_r["l_awr"])


def test_release_modeling_aio_optional_achieved_and_mv_sat(tmp_path: Path) -> None:
    """Standalone HF modeling_aio.py exports 16-D AIOM3Net and accepts achieved/mv_sat/confirmed."""
    pytest.importorskip("safetensors")
    root = Path(__file__).resolve().parents[1]
    torch.manual_seed(9)
    net = AIOM3Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=16, lags=(1, 2, 4, 8), max_lag=8).eval()
    ck = tmp_path / "m3_16d.pt"
    out = tmp_path / "hf_m3"
    save_aio_m3_ckpt(str(ck), net)
    env = {**os.environ, "PYTHONPATH": str(root)}
    subprocess.run(
        (sys.executable, str(root / "release/huggingface/export.py"), "--ckpt", str(ck), "--out", str(out), "--name", "test-m3-16d"),
        check=True,
        cwd=tmp_path,
        env=env,
    )
    script = """
import importlib.util, sys
from pathlib import Path
import numpy as np
out = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("modeling_aio_m3_16d", str(out / "modeling_aio.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
loaded = M.load(str(out), device="cpu")
pkt = M.encode(
    values=np.array([0.5, -0.3], np.float32),
    previous=np.array([0.4, -0.2], np.float32),
    target=np.zeros(2, np.float32),
    last_target=np.zeros(2, np.float32),
    scale=np.ones(2, np.float32),
    lower=np.full(2, -2.0, np.float32),
    upper=np.full(2, 2.0, np.float32),
    tracking=np.ones(2, np.float32),
    command=np.array([50.0], np.float32),
    last_command=np.array([48.0], np.float32),
    u_low=np.array([0.0], np.float32),
    u_high=np.array([60.0], np.float32),
    slew=np.array([3.0], np.float32),
    dt=30.0,
    pairing=[0],
    sign=[1.0],
    achieved=np.array([10.0], np.float32),
    mv_sat=np.array([1.0], np.float32),
    confirmed=np.array([1.0], np.float32),
)
assert np.allclose(pkt["mv_achieved"], [10.0])
assert np.allclose(pkt["mv_sat"], [1.0])
assert np.allclose(pkt["mv_confirmed"], [1.0])
move = M.Controller(loaded).step(pkt)
assert np.isfinite(move).all() and move.shape == (1,)
"""
    subprocess.run((sys.executable, "-I", "-c", script, str(out)), check=True, cwd=tmp_path)
