"""Tests for 2-D signed qualitative coupling prior (`pair_sign` / 2-D `sign` in {-1, 0, +1}^{ncv x nmv}).

Verifies:
  1. Same-MV opposing-sign representation (+1 on CV0, -1 on CV1) across obs protocol,
     encode_public_obs_m2, AIOM2Net, AIOM3Net, and release/huggingface/modeling_aio.py.
  2. Exact MV sign-mirror equivariance and CV/MV slot permutation equivariance.
  3. Structural attention symmetry (`_build_pair_sym` uses |pair|) alongside signed `z_pair` sensitivity.
  4. End-to-end causal commissioning `pair_sign_prob` augmentation in `collect_base_and_tree_m2`
     (both main rollout and Tree-RL forks) + finite base/RL gradients on M.2 and M.3.
"""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

import hflash
from hflash.bench.suites import build_suite_batches
from hflash.protocol.obs import PublicSpec, apply_permutation, apply_unpaired, build_obs, unpermute_action
from aio.m2_net import AIOM2Controller, AIOM2Net, AuxWorldHeadsM2, encode_public_obs_m2
from aio.m3_net import AIOM3Controller, AIOM3Net
from aio.m2_train import collect_base_and_tree_m2, train_base_step_m2, train_tree_rl_step_m2
from aio.nodiff_env import ReadyBatch


def _make_2cv_1mv_obs(
    *,
    u_val: float = 0.25,
    prev_u: float = 0.15,
    gain_sign: float = 0.0,
    pair_sign: list[list[float]] | None = None,
    pairing: list[list[float]] | None = None,
) -> dict[str, torch.Tensor]:
    y = torch.tensor([[0.6, -0.4]], dtype=torch.float32)
    py = torch.tensor([[0.5, -0.3]], dtype=torch.float32)
    z2 = torch.zeros(1, 2, dtype=torch.float32)
    e2 = torch.ones(1, 2, dtype=torch.float32)
    e1 = torch.ones(1, 1, dtype=torch.float32)
    pair_t = (
        torch.tensor([pairing], dtype=torch.float32)
        if pairing is not None
        else torch.tensor([[[1.0], [0.0]]], dtype=torch.float32)
    )
    obs = build_obs(
        y=y,
        prev_y=py,
        target=z2,
        prev_target=z2,
        lo=-2.0 * e2,
        hi=2.0 * e2,
        scale=e2,
        tol=e2,
        cv_mask=e2,
        cv_is_tracked=e2,
        cv_is_zone=z2,
        cv_is_dv=z2,
        cv_known=e2,
        cv_age=z2,
        cv_priority=e2,
        u=torch.tensor([[u_val]], dtype=torch.float32),
        prev_u=torch.tensor([[prev_u]], dtype=torch.float32),
        u_lo=-e1,
        u_hi=e1,
        slew=0.1 * e1,
        mv_mask=e1,
        pairing=pair_t,
        gain_sign=torch.tensor([[gain_sign]], dtype=torch.float32),
        dt=torch.tensor([1.0], dtype=torch.float32),
        units="normalized",
    )
    if pair_sign is not None:
        obs["pair_sign"] = torch.tensor([pair_sign], dtype=torch.float32)
    return obs


def test_signed_pair_prior_opposing_signs_and_mv_mirror_equivariance() -> None:
    """Single MV pushing CV0 (+1) and CV1 (-1) must preserve exact MV sign-mirror equivariance."""
    torch.manual_seed(11)
    obs_a = _make_2cv_1mv_obs(
        u_val=0.30, prev_u=0.20, gain_sign=0.0, pairing=[[0.0], [0.0]], pair_sign=[[1.0], [-1.0]]
    )
    cv_a, mv_a, pair_a, cm_a, mm_a, s_a = encode_public_obs_m2(
        obs_a, prev_act=torch.tensor([[0.4]]), units="normalized"
    )
    assert torch.equal(pair_a, torch.tensor([[[1.0], [-1.0]]]))
    assert float(mv_a[0, 0, 6].item()) == 1.0  # sign_can=1 because MV0 has signed prior(s)
    assert float(cv_a[0, 0, 21].item()) == 1.0 and float(cv_a[0, 1, 21].item()) == 1.0  # both CVs have pub pair

    # Physically mirror MV0 (u -> -u, prev_act -> -prev_act, pair_sign -> [[-1], [+1]], gain_sign = -1)
    obs_b = _make_2cv_1mv_obs(
        u_val=-0.30, prev_u=-0.20, gain_sign=-1.0, pairing=[[1.0], [0.0]], pair_sign=[[-1.0], [1.0]]
    )
    cv_b, mv_b, pair_b, cm_b, mm_b, s_b = encode_public_obs_m2(
        obs_b, prev_act=torch.tensor([[-0.4]]), units="normalized"
    )
    assert torch.allclose(cv_a, cv_b, atol=1e-6)
    assert torch.allclose(mv_a, mv_b, atol=1e-6)
    assert torch.allclose(pair_a, pair_b, atol=1e-6)
    assert float(s_a.item()) == 1.0 and float(s_b.item()) == -1.0

    # Verify BOTH AIOM2Net and AIOM3Net controllers flip physical action sign bit-exact under MV mirror
    for net_cls, ctl_cls in ((AIOM2Net, AIOM2Controller), (AIOM3Net, AIOM3Controller)):
        torch.manual_seed(29)
        net = net_cls(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=32, lags=(1, 2, 4, 8), max_lag=8).eval()
        with torch.no_grad():
            net.planner.mu_init[-1].weight.normal_(0.0, 0.25)
            net.pair_mem0.out_proj[-1].weight.normal_(0.0, 0.25)
        c_a = ctl_cls(net, device=torch.device("cpu"), amp=False)
        c_b = ctl_cls(net, device=torch.device("cpu"), amp=False)
        c_a.reset(PublicSpec(ncv=2, nmv=1, dt=1.0, units="normalized"))
        c_b.reset(PublicSpec(ncv=2, nmv=1, dt=1.0, units="normalized"))
        act_a = c_a.act(obs_a)
        act_b = c_b.act(obs_b)
        assert float((act_a + act_b).abs().max().item()) < 1e-5

        # _build_pair_sym uses |pair| so -1 edges receive the same structural connectivity as +1 edges,
        # while z_pair & mu cleanly distinguish opposing signs [[+1], [-1]] vs same signs [[+1], [+1]]!
        p_opp = torch.tensor([[[[1.0], [-1.0]]]])
        p_pos = torch.tensor([[[[1.0], [1.0]]]])
        assert torch.equal(net._build_pair_sym(p_opp), net._build_pair_sym(p_pos))
        with torch.no_grad():
            mu_opp, _, _, _, zp_opp, *_ = net.forward_seq(cv_a[:, None], mv_a[:, None], p_opp, cm_a[:, None], mm_a[:, None])
            mu_pos, _, _, _, zp_pos, *_ = net.forward_seq(cv_a[:, None], mv_a[:, None], p_pos, cm_a[:, None], mm_a[:, None])
        assert float((zp_opp - zp_pos).abs().max().item()) > 1e-3
        assert float((mu_opp - mu_pos).abs().max().item()) > 1e-4


def test_obs_protocol_pair_sign_permutation_and_unpaired() -> None:
    """apply_permutation jointly permutes pair_sign along (-2, -1); apply_unpaired zeroes pair_sign."""
    torch.manual_seed(41)
    y = torch.randn(2, 4)
    z4 = torch.zeros(2, 4)
    e4 = torch.ones(2, 4)
    e2 = torch.ones(2, 2)
    ps = torch.tensor(
        [
            [[1.0, 0.0], [-1.0, 1.0], [0.0, -1.0], [1.0, -1.0]],
            [[-1.0, 1.0], [1.0, 0.0], [-1.0, -1.0], [0.0, 1.0]],
        ],
        dtype=torch.float32,
    )
    obs = build_obs(
        y=y, prev_y=y - 0.1, target=z4, prev_target=z4, lo=-2.0 * e4, hi=2.0 * e4,
        scale=e4, tol=e4, cv_mask=e4, cv_is_tracked=e4, cv_is_zone=z4, cv_is_dv=z4,
        cv_known=e4, cv_age=z4, cv_priority=e4,
        u=torch.tensor([[0.1, -0.2], [0.3, 0.4]]), prev_u=torch.zeros(2, 2),
        u_lo=-e2, u_hi=e2, slew=0.1 * e2, mv_mask=e2,
        pairing=torch.zeros(2, 4, 2), gain_sign=torch.zeros(2, 2), dt=torch.ones(2), units="normalized",
    )
    obs["pair_sign"] = ps

    rperm = [2, 0, 3, 1]
    mperm = [1, 0]
    obs_p = apply_permutation(obs, row_perm=rperm, mv_perm=mperm)
    assert torch.equal(obs_p["pair_sign"], ps[:, rperm, :][:, :, mperm])

    # End-to-end controller permutation equivariance with signed opposing-sign pair_sign
    net = AIOM3Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=32, lags=(1, 2, 4, 8), max_lag=8).eval()
    with torch.no_grad():
        net.planner.mu_init[-1].weight.normal_(0.0, 0.20)
        net.pair_mem0.out_proj[-1].weight.normal_(0.0, 0.20)
    c0 = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
    c1 = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
    c0.reset(PublicSpec(ncv=4, nmv=2, dt=1.0, units="normalized"))
    c1.reset(PublicSpec(ncv=4, nmv=2, dt=1.0, units="normalized"))
    a0 = c0.act(obs)
    a1 = unpermute_action(c1.act(obs_p), mperm)
    assert float((a0 - a1).abs().max().item()) < 1e-5

    obs_u = apply_unpaired(obs)
    assert float(obs_u["pair_sign"].abs().max().item()) == 0.0
    assert float(obs_u["pairing"].abs().max().item()) == 0.0
    assert float(obs_u["gain_sign"].abs().max().item()) == 0.0


def test_collect_and_train_with_signed_pair_prior_m2_and_m3() -> None:
    """collect_base_and_tree_m2(pair_sign_prob=1.0) exposes same-MV opposing signs in main & Tree-RL rollouts."""
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    q, = build_suite_batches("synth-12x5", n_units=4, n_windows=1, seed=507711, device="cpu")
    ready = ReadyBatch(
        batch=q, teacher=None, dims=(12, 5), is_mech=False, seed=507711,
        stay_windows=1, unpaired=torch.zeros(4, dtype=torch.bool),
    )

    for net_cls in (AIOM2Net, AIOM3Net):
        torch.manual_seed(77)
        pol = net_cls(d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12)
        aux = AuxWorldHeadsM2(d=48, d_pair_in=16)
        ep = collect_base_and_tree_m2(
            ready, pol, steps=64, device=cpu, amp=False, mode="policy",
            pair_drop_prob=0.0, pair_sign_prob=1.0, do_tree=True,
            n_forks=1, fork_batch=2, fork_k=6, fork_horizon=24, tail_mask_steps=8,
            rng=torch.Generator().manual_seed(909), sim_device="cpu",
        )
        pair_seq = ep["pair"].float()  # (B, T, ncv, nmv)
        # Same MV column must exhibit BOTH +1 and -1 across different CVs in real MIMO batches!
        has_pos_col = (pair_seq > 0.5).any(dim=-2)
        has_neg_col = (pair_seq < -0.5).any(dim=-2)
        assert bool((has_pos_col & has_neg_col).any().item()), "Expected opposing (+1 and -1) entries in same MV column"
        assert ep["tree_records"], "Expected Tree-RL records"
        rec_pair = ep["tree_records"][0]["pair"].float()
        assert bool(((rec_pair > 0.5).any(dim=-2) & (rec_pair < -0.5).any(dim=-2)).any().item())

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


def test_release_modeling_aio_2d_signed_matrix(tmp_path: Path) -> None:
    """release/huggingface/modeling_aio.py M.encode accepts 2-D signed matrix via `sign` or negative `pairing`."""
    pytest.importorskip("safetensors")
    from aio.m2_net import save_aio_m2_ckpt
    import subprocess, sys

    root = Path(__file__).resolve().parents[1]
    torch.manual_seed(5)
    net = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=32, lags=(1, 2, 4, 8), max_lag=8).eval()
    with torch.no_grad():
        net.planner.mu_init[-1].weight.normal_(0.0, 0.20)
        net.pair_mem0.out_proj[-1].weight.normal_(0.0, 0.20)
    ck = tmp_path / "m2_sign2d.pt"
    out = tmp_path / "hf_out"
    save_aio_m2_ckpt(str(ck), net)
    subprocess.run(
        (sys.executable, str(root / "release/huggingface/export.py"), "--ckpt", str(ck), "--out", str(out), "--name", "test-sign2d"),
        check=True,
        cwd=tmp_path,
    )

    spec = importlib.util.spec_from_file_location("modeling_aio_sign2d", str(out / "modeling_aio.py"))
    assert spec is not None and spec.loader is not None
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    loaded = M.load(str(out), device="cpu")

    # 1. Explicit 2-D `sign=[[+1], [-1]]` with no primary pairing
    base_kw = dict(
        values=np.array([0.6, -0.4], np.float32),
        previous=np.array([0.5, -0.3], np.float32),
        target=np.zeros(2, np.float32),
        last_target=np.zeros(2, np.float32),
        scale=np.ones(2, np.float32),
        lower=np.full(2, -2.0, np.float32),
        upper=np.full(2, 2.0, np.float32),
        tracking=np.ones(2, np.float32),
        command=np.array([0.6], np.float32),
        last_command=np.array([0.55], np.float32),
        u_low=np.zeros(1, np.float32),
        u_high=np.ones(1, np.float32),
        slew=np.array([0.05], np.float32),
        dt=15.0,
    )
    p_2d = M.encode(**base_kw, sign=[[1.0], [-1.0]])
    assert "pair_sign" in p_2d and np.array_equal(p_2d["pair_sign"], np.array([[1.0], [-1.0]], np.float32))
    assert np.array_equal(p_2d["gain_sign"], np.array([0.0], np.float32))

    # 2. Negative 2-D `pairing` shorthand with `sign=None` matches explicit 2-D `sign`
    p_neg = M.encode(**base_kw, pairing=[[1.0], [-1.0]], sign=None)
    assert np.array_equal(p_neg["pair_sign"], p_2d["pair_sign"])
    c1, c2 = M.Controller(loaded), M.Controller(loaded)
    m1, m2 = c1.step(p_2d), c2.step(p_neg)
    assert np.allclose(m1, m2, atol=1e-6)

    # 3. 2-D `sign` + 1-to-1 primary `pairing` derives consistent `gain_sign` and mirrors cleanly
    p_mir = M.encode(
        **{**base_kw, "command": np.array([0.4], np.float32), "last_command": np.array([0.45], np.float32)},
        pairing=[0],
        sign=[[-1.0], [1.0]],
    )
    assert np.array_equal(p_mir["gain_sign"], np.array([-1.0], np.float32))
    m_mir = M.Controller(loaded).step(p_mir)
    assert np.allclose(m1, -m_mir, atol=1e-5)

    # 4. Conflicting negative 2-D `pairing` + 1-D `sign` raises ValueError
    with pytest.raises(ValueError, match="2-D coupling matrix"):
        M.encode(**base_kw, pairing=[[1.0], [-1.0]], sign=[1.0])
