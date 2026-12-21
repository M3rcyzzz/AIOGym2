"""Unit & integration tests for AIO M.4 RLOO engine, trainer, Colab resume, and benchmark suite."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
import torch

from aio.m4.arena import Field, ThermalNetwork
from aio.m4.bench_suite import main as bench_main
from aio.m4.core import DirectPolicy, M4Config, load_m4_actor, model_name, model_size
from aio.m4.rl import _score_coeff, advantages, digest, roll, shared_update, update
from aio.m4.train import (
    _in_quiet_window,
    _select_noise_hold,
    effective_batch_micro,
    parse_args,
    train,
)
from monitoring.colab_job import _inspect_trusted_ckpt


def _tiny_cfg(window: int = 32, archive: int = 1) -> M4Config:
    return M4Config(size="tiny", window=window, patch=8, refresh=8, fast=5, deadband=0.10, archive=archive)


def _flat_grad(net: torch.nn.Module) -> torch.Tensor:
    return torch.cat(
        [
            p.grad.detach().float().flatten() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32).flatten()
            for p in net.parameters()
        ]
    )


def _flat_params(net: torch.nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().float().flatten() for p in net.parameters()])


@pytest.mark.parametrize("kind", ["field_1x1", "field_4x3", "thermal_2z"])
def test_fp32_gradient_parity_update_vs_shared_update(kind: str) -> None:
    """Exact FP32 gradient & parameter parity between `update` and `shared_update` (<1e-5)."""
    torch.manual_seed(1234)
    cfg = _tiny_cfg(window=32, archive=1)
    net = DirectPolicy(cfg)
    if kind == "field_1x1":
        env = Field(cfg, b=3, c=1, m=1, seed=101, device="cpu", regime="cascade", steps=16, prior="mixed", history="random")
    elif kind == "field_4x3":
        env = Field(cfg, b=2, c=4, m=3, seed=102, device="cpu", regime="coupled", steps=16, prior="mixed", history="random")
    else:
        env = ThermalNetwork(cfg, b=2, z=2, seed=103, device="cpu", steps=16, topology="line", mode="mixed", prior="mixed", stress=True)

    ep = roll(net, env, steps=16, groups=3, seed=555, sigma=0.25, amp=False)

    n0 = copy.deepcopy(net)
    n1 = copy.deepcopy(net)
    n2 = copy.deepcopy(net)
    o0 = torch.optim.AdamW(n0.parameters(), lr=3e-4, betas=(0.9, 0.98), weight_decay=0.006)
    o1 = torch.optim.AdamW(n1.parameters(), lr=3e-4, betas=(0.9, 0.98), weight_decay=0.006)
    o2 = torch.optim.AdamW(n2.parameters(), lr=3e-4, betas=(0.9, 0.98), weight_decay=0.006)

    m0 = update(n0, ep, o0, amp=False, clip=1e10, micro=6)
    m1 = shared_update(n1, ep, o1, amp=False, clip=1e10, micro=6)
    m2 = shared_update(n2, ep, o2, amp=False, clip=1e10, micro=2)  # micro-batch partition invariance

    g0, g1, g2 = _flat_grad(n0), _flat_grad(n1), _flat_grad(n2)
    p0, p1 = _flat_params(n0), _flat_params(n1)

    rel_grad = float((g0 - g1).norm() / g0.norm().clamp_min(1e-12))
    rel_micro = float((g1 - g2).norm() / g1.norm().clamp_min(1e-12))
    max_param = float((p0 - p1).abs().max().item())

    assert rel_grad < 1e-5, f"{kind}: rel_grad={rel_grad}"
    assert rel_micro < 1e-5, f"{kind}: rel_micro={rel_micro}"
    assert max_param < 1e-6, f"{kind}: max_param={max_param}"
    assert float(m0[-1]) < 1e-4, f"{kind}: update replay err={float(m0[-1])}"
    assert float(m1[-1]) < 1e-4, f"{kind}: shared replay err={float(m1[-1])}"


def test_roll_replay_consistency_and_divergence_guard() -> None:
    """`roll` vs replay matches to <1e-4 in FP32, and corrupted replay aborts without mutating weights."""
    torch.manual_seed(42)
    cfg = _tiny_cfg(window=32, archive=1)
    net = DirectPolicy(cfg)
    env = Field(cfg, b=2, c=2, m=2, seed=77, device="cpu", regime="ordinary", steps=16, prior="full", history="random")
    ep = roll(net, env, steps=16, groups=2, seed=88, sigma=0.22, amp=False)

    # Confirm digest returns all 11 original + 8 physical-time/order-invariant finite metrics with exact shape
    d = digest(ep)
    assert set(d.keys()) == {
        "J",
        "iae",
        "travel",
        "trip",
        "live",
        "in_band",
        "cmd_travel",
        "max_viol",
        "max_viol_dur",
        "recovery_steps",
        "econ_cost",
        "J_total",
        "J_per_phys_s",
        "J_per_nom_tick",
        "econ_total",
        "econ_per_phys_s",
        "econ_per_nom_tick",
        "viol_phys_s",
        "recover_phys_s",
        "started_live",
        "pre_dead",
    }
    for k, v in d.items():
        assert v.shape == (4,), f"{k}: unexpected shape {v.shape}"
        assert torch.isfinite(v).all(), f"{k}: non-finite values"

    # Verify exact shared-archive rollout vs naive unshared archive encoding
    env_ref = Field(cfg, b=2, c=2, m=2, seed=77, device="cpu", regime="ordinary", steps=16, prior="full", history="random")
    ep_ref = roll(net, env_ref, steps=16, groups=2, seed=88, sigma=0.22, amp=False)
    assert torch.equal(ep["mu"], ep_ref["mu"])
    assert torch.equal(ep["scores"], ep_ref["scores"])

    # Corrupt recorded mu to trigger divergence guard and confirm weights remain untouched
    before = _flat_params(net).clone()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    bad_ep = dict(ep, mu=ep["mu"] + 0.05)
    with pytest.raises(RuntimeError, match="rollout/replay divergence"):
        shared_update(net, bad_ep, opt, amp=False, micro=4)
    assert torch.equal(before, _flat_params(net))


def test_noise_hold_1_and_4_parity_and_unbiased_scaling() -> None:
    """`noise_hold=1` and `noise_hold=4` are finite, exact across update/shared_update, and unbiased (no Hx over-count)."""
    torch.manual_seed(99)
    cfg = _tiny_cfg(window=32, archive=1)
    net = DirectPolicy(cfg)

    for hold in (1, 4):
        env = Field(cfg, b=2, c=2, m=2, seed=201 + hold, device="cpu", regime="slow", steps=16, prior="full", history="random")
        ep = roll(net, env, steps=16, groups=3, seed=301 + hold, sigma=0.25, amp=False, noise_hold=hold)
        assert ep["noise_hold"] == hold
        if hold == 4:
            # Noise is identical within each 4-tick block and mask marks block starts only
            assert torch.equal(ep["noise"][:, 0], ep["noise"][:, 3])
            assert not torch.equal(ep["noise"][:, 0], ep["noise"][:, 4])
            expected_mask = torch.zeros(16, dtype=torch.bool)
            expected_mask[::4] = True
            assert torch.equal(ep["noise_mask"][0], expected_mask)

        n0, n1 = copy.deepcopy(net), copy.deepcopy(net)
        o0 = torch.optim.AdamW(n0.parameters(), lr=3e-4)
        o1 = torch.optim.AdamW(n1.parameters(), lr=3e-4)
        m0 = update(n0, ep, o0, amp=False, clip=1e10, micro=4)
        m1 = shared_update(n1, ep, o1, amp=False, clip=1e10, micro=4)
        assert torch.isfinite(m0).all() and torch.isfinite(m1).all()
        g0, g1 = _flat_grad(n0), _flat_grad(n1)
        rel = float((g0 - g1).norm() / g0.norm().clamp_min(1e-12))
        assert rel < 1e-5, f"noise_hold={hold}: update vs shared_update rel_grad={rel}"

    # Direct Stein-lemma unbiasedness check for noise_hold=4 on quadratic cost J(theta) = (theta - y)^2 + sigma^2
    # True dJ/dtheta = 2 * (theta - y) = -1.4 for theta=0.3, y=1.0
    rng = torch.Generator().manual_seed(2026)
    b, g, t, hold = 2000, 4, 8, 4
    sigma = 0.25
    theta, y_star = 0.3, 1.0
    block_eps = torch.randn(b * g, t // hold, 1, generator=rng)
    eps = block_eps.repeat_interleave(hold, dim=1)
    z = theta + sigma * eps
    cost = (z[..., 0] - y_star).square()
    scores = torch.zeros(b * g, t, 7)
    scores[:, :, 0] = cost
    ep_toy = dict(
        scores=scores,
        noise=eps,
        ok=torch.ones(b * g, t, 1),
        groups=g,
        sigma=sigma,
        noise_hold=hold,
    )
    adv = advantages(ep_toy)
    coeff = _score_coeff(ep_toy, adv)
    # Gradient of loss = sum(coeff * mu) wrt shared theta (dmu/dtheta = 1) is coeff.sum()
    est_grad = float(coeff.sum().item())
    true_grad = 2.0 * (theta - y_star)
    assert abs(est_grad - true_grad) < 0.08, f"Biased noise_hold=4 estimator: got {est_grad:.4f}, expected {true_grad:.4f}"


def test_issue_417_noise_hold_exact_block_policy_unbiasedness_and_parity() -> None:
    """Issue #417 regression: exact block-held policy matches finite differences for all b, delayed/last-tick, mid-block authority changes, early trip, and update==shared_update."""
    from aio.m4.core import decode

    # 1. Exact #417 counterexample: H in (1, 2), 1-tick delay, dmu_0/dtheta=1, dmu_1/dtheta=b in (1, -1, -3)
    n, g, sigma = 32768, 4, 0.30
    h_fd = 1e-5
    for hold in (1, 2):
        eps = torch.randn(
            n, 2 // hold, 1, generator=torch.Generator().manual_seed(109), dtype=torch.float64
        ).repeat_interleave(hold, dim=1)

        def _last(th: float) -> torch.Tensor:
            return (decode(th + sigma * eps[:, 0, 0], 0.10) - 0.5).square()

        c = torch.zeros(n, 2, 7, dtype=torch.float64)
        c[:, 1, 0] = _last(0.0)
        ep = dict(scores=c, groups=g, sigma=sigma, noise=eps, ok=torch.ones_like(eps), noise_hold=hold)
        k = _score_coeff(ep, advantages(ep))
        fd = float(((_last(h_fd) - _last(-h_fd)).mean() / (4.0 * h_fd)).item())
        for b_slope in (1.0, -1.0, -3.0):
            trainer_g = float((k[:, 0, 0] + b_slope * k[:, 1, 0]).sum().item())
            assert abs(trainer_g - fd) < 0.01, f"H={hold}, b={b_slope}: trainer={trainer_g:.5f} vs fd={fd:.5f}"
        if hold == 2:
            assert torch.equal(k[:, 1, :], torch.zeros_like(k[:, 1, :]))

    # 2. Last-tick-only effect (T=4, H=2, only block 1 tick 3 incurs cost from held action z_1 = mu_2 + sigma*eps_1)
    eps4 = torch.randn(
        n, 2, 1, generator=torch.Generator().manual_seed(211), dtype=torch.float64
    ).repeat_interleave(2, dim=1)
    slopes = torch.tensor([1.0, -5.0, 2.0, -7.0], dtype=torch.float64)

    def _cost_last_tick(th: float) -> torch.Tensor:
        # Block 1 starts at tick 2 with slope 2.0; action held into tick 3
        return (decode(2.0 * th + sigma * eps4[:, 2, 0], 0.10) - 0.4).square()

    c4 = torch.zeros(n, 4, 7, dtype=torch.float64)
    c4[:, 3, 0] = _cost_last_tick(0.0)
    ep4 = dict(scores=c4, groups=g, sigma=sigma, noise=eps4, ok=torch.ones_like(eps4), noise_hold=2)
    k4 = _score_coeff(ep4, advantages(ep4))
    fd4 = float(((_cost_last_tick(h_fd) - _cost_last_tick(-h_fd)).mean() / (8.0 * h_fd)).item())
    est4 = float((k4[:, :, 0] * slopes[None, :]).sum().item())
    assert abs(est4 - fd4) < 0.02, f"last-tick-only mismatch: est={est4:.5f} vs fd={fd4:.5f}"

    # 3. Mid-block authority loss (ok=[1, 0]) AND mid-block authority gain (ok=[0, 1])
    for ok_pat in ([1.0, 0.0], [0.0, 1.0]):
        eps_m = torch.randn(
            n, 1, 1, generator=torch.Generator().manual_seed(313), dtype=torch.float64
        ).repeat_interleave(2, dim=1)
        ok_m = torch.tensor(ok_pat, dtype=torch.float64)[None, :, None].expand(n, 2, 1).clone()

        def _cost_auth(th: float) -> torch.Tensor:
            a_blk = decode(th + sigma * eps_m[:, 0, 0], 0.10)
            # Active tick applies a_blk; blocked tick applies 0
            c0 = (a_blk * ok_pat[0] - 0.5).square()
            c1 = (a_blk * ok_pat[1] - 0.5).square()
            return c0, c1

        c_m = torch.zeros(n, 2, 7, dtype=torch.float64)
        c_m[:, 0, 0], c_m[:, 1, 0] = _cost_auth(0.0)
        ep_m = dict(scores=c_m, groups=g, sigma=sigma, noise=eps_m, ok=ok_m, noise_hold=2)
        k_m = _score_coeff(ep_m, advantages(ep_m))
        p0, p1 = _cost_auth(h_fd)
        m0, m1 = _cost_auth(-h_fd)
        fd_m = float((((p0 + p1) - (m0 + m1)).mean() / (4.0 * h_fd)).item())
        for b_slope in (1.0, -3.0):
            est_m = float((k_m[:, 0, 0] + b_slope * k_m[:, 1, 0]).sum().item())
            assert abs(est_m - fd_m) < 0.015, f"ok={ok_pat}, b={b_slope}: est={est_m:.5f} vs fd={fd_m:.5f}"

    # 4. State-dependent early termination (trip mid-block zeros ok for rest of episode)
    eps_t = torch.randn(
        n, 2, 1, generator=torch.Generator().manual_seed(419), dtype=torch.float64
    ).repeat_interleave(2, dim=1)

    def _sim_trip(th: float) -> tuple[torch.Tensor, torch.Tensor]:
        z0 = th + sigma * eps_t[:, 0, 0]
        a0 = decode(z0, 0.10)
        tripped = a0 > 0.25  # discontinuous state-dependent trip on block 0 tick 0
        z1 = th + sigma * eps_t[:, 2, 0]
        a1 = decode(z1, 0.10)
        c_t = torch.zeros(n, 4, dtype=torch.float64)
        c_t[:, 0] = (a0 - 0.1).square() + 3.5 * tripped.double()
        c_t[:, 1] = torch.where(tripped, torch.full_like(a0, 3.0), (a0 - 0.1).square())
        c_t[:, 2] = torch.where(tripped, torch.full_like(a1, 3.0), (a1 - 0.2).square())
        c_t[:, 3] = torch.where(tripped, torch.full_like(a1, 3.0), (a1 - 0.2).square())
        ok_t = torch.ones(n, 4, 1, dtype=torch.float64)
        ok_t[tripped, 1:, :] = 0.0
        return c_t, ok_t

    c_trip, ok_trip = _sim_trip(0.0)
    sc_trip = torch.zeros(n, 4, 7, dtype=torch.float64)
    sc_trip[:, :, 0] = c_trip
    ep_trip = dict(scores=sc_trip, groups=g, sigma=sigma, noise=eps_t, ok=ok_trip, noise_hold=2)
    k_trip = _score_coeff(ep_trip, advantages(ep_trip))
    est_trip = float(k_trip.sum().item())
    # Exact split-domain integral derivative of E[mean(c_t)] across the discontinuous trip threshold z_star
    z_star = math.atanh(0.10 + 0.90 * 0.25)

    def _exact_trip_j(th: float) -> torch.Tensor:
        g1 = torch.linspace(-8.0, z_star, 2001, dtype=torch.float64)
        g2 = torch.linspace(z_star, 8.0, 2001, dtype=torch.float64)
        g_all = torch.linspace(-8.0, 8.0, 2001, dtype=torch.float64)
        norm_c = sigma * math.sqrt(2.0 * math.pi)
        p1 = torch.exp(-0.5 * ((g1 - th) / sigma).square()) / norm_c
        p2 = torch.exp(-0.5 * ((g2 - th) / sigma).square()) / norm_c
        pa = torch.exp(-0.5 * ((g_all - th) / sigma).square()) / norm_c
        e_a1_sq = torch.trapezoid((decode(g_all, 0.10) - 0.2).square() * pa, g_all)
        j_safe = (2.0 * (decode(g1, 0.10) - 0.1).square() + 2.0 * e_a1_sq) / 4.0
        j_trip = ((decode(g2, 0.10) - 0.1).square() + 12.5) / 4.0
        return torch.trapezoid(j_safe * p1, g1) + torch.trapezoid(j_trip * p2, g2)

    exact_trip_grad = float(((_exact_trip_j(h_fd) - _exact_trip_j(-h_fd)) / (2.0 * h_fd)).item())
    assert abs(est_trip - exact_trip_grad) < 0.03, (
        f"early-trip mismatch: est={est_trip:.5f} vs exact={exact_trip_grad:.5f}"
    )

    # 5. End-to-end `roll` + `update == shared_update` parity for H=2, 3 (non-divisor of refresh=8), and 12 (H > refresh)
    torch.manual_seed(417)
    cfg = _tiny_cfg(window=32, archive=1)  # refresh=8
    net = DirectPolicy(cfg)
    for hold in (2, 3, 12):
        env = Field(cfg, b=2, c=2, m=2, seed=417 + hold, device="cpu", regime="outage", steps=16, prior="mixed", history="random")
        ep_r = roll(net, env, steps=16, groups=3, seed=517 + hold, sigma=0.25, amp=False, noise_hold=hold)
        # Held mu within each block
        for b0 in range(0, 16, hold):
            b1 = min(16, b0 + hold)
            for tk in range(b0 + 1, b1):
                assert torch.equal(ep_r["mu"][:, tk], ep_r["mu"][:, b0])
        n0, n1 = copy.deepcopy(net), copy.deepcopy(net)
        o0 = torch.optim.AdamW(n0.parameters(), lr=3e-4)
        o1 = torch.optim.AdamW(n1.parameters(), lr=3e-4)
        m0 = update(n0, ep_r, o0, amp=False, clip=1e10, micro=4)
        m1 = shared_update(n1, ep_r, o1, amp=False, clip=1e10, micro=4)
        assert torch.isfinite(m0).all() and torch.isfinite(m1).all()
        assert float(m0[-1]) < 1e-4 and float(m1[-1]) < 1e-4
        g0, g1 = _flat_grad(n0), _flat_grad(n1)
        rel = float((g0 - g1).norm() / g0.norm().clamp_min(1e-12))
        assert rel < 1e-5, f"hold={hold}: update vs shared_update rel_grad={rel}"


def test_effective_batch_micro_scaling() -> None:
    """Memory-aware batch/micro scaling caps large 24x10 & 48x20 shapes deterministically."""
    args = parse_args(["--batch", "32", "--micro", "128", "--max-batch-24", "24", "--max-batch-48", "16", "--max-micro-48", "32"])
    assert effective_batch_micro(args, {"c": 1, "m": 1}) == (32, 128)
    assert effective_batch_micro(args, {"c": 12, "m": 5}) == (32, 128)
    assert effective_batch_micro(args, {"c": 24, "m": 10}) == (24, 64)
    assert effective_batch_micro(args, {"c": 48, "m": 20}) == (16, 32)


def test_train_tiny_cpu_end_to_end_and_colab_resume(tmp_path: Path) -> None:
    """End-to-end tiny CPU run (steps 1..2 -> --resume -> steps 3..4) + Colab checkpoint verification."""
    out_dir = tmp_path / "m4_tiny_run"

    # Stage 1: --resume on empty dir MUST start cleanly at step 0 (Colab VM #1 contract!)
    base_argv = [
        "--out", str(out_dir),
        "--device", "cpu",
        "--size", "tiny",
        "--window", "32",
        "--patch", "8",
        "--refresh", "8",
        "--fast", "5",
        "--steps", "16",
        "--batch", "2",
        "--groups", "2",
        "--micro", "8",
        "--iters", "4",
        "--save", "2",
        "--log", "2",
        "--eval-every", "2",
        "--eval-batch", "2",
        "--eval-steps", "16",
        "--shapes", "micro",
        "--seed", "81",
        "--shared",
        "--resume",
    ]
    res1 = train(parse_args(base_argv + ["--stop-after", "2"]))
    assert res1["step"] == 2
    assert (out_dir / "last.pt").is_file()
    assert (out_dir / "best.pt").is_file()
    assert (out_dir / "actor.pt").is_file()
    assert (out_dir / "recipe.json").is_file()
    assert (out_dir / "metrics.jsonl").is_file()
    assert (out_dir / "eval_history.jsonl").is_file()

    # Verify Colab stdlib checkpoint inspection at step 2
    info2 = _inspect_trusted_ckpt(out_dir / "last.pt")
    assert info2 is not None
    assert info2["verified_format"] is True
    assert info2["iter"] == 2
    assert info2["consumed_ticket"] == 2
    assert info2["replay_sha"] == ""
    assert len(info2["recipe_sha"]) == 64

    # Stage 2: Resume to completion (step 4)
    res2 = train(parse_args(base_argv))
    assert res2["step"] == 4

    info4 = _inspect_trusted_ckpt(out_dir / "last.pt")
    assert info4 is not None
    assert info4["iter"] == 4
    assert info4["consumed_ticket"] == 4
    assert info4["recipe_sha"] == info2["recipe_sha"]

    # Verify metrics.jsonl has strictly valid JSON, exact steps 1..4, finite values, zero divergence
    rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["step"] for r in rows] == [1, 2, 3, 4]
    for r in rows:
        assert math.isfinite(r["loss"])
        assert math.isfinite(r["grad_norm"])
        assert r["replay_error"] < 5e-4

    # Verify 6-pillar dev-val summaries logged at steps 2 and 4
    eval_rows = [json.loads(line) for line in (out_dir / "eval_history.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["step"] for r in eval_rows] == [2, 4]
    for er in eval_rows:
        for pillar in ("dev_single", "dev_pair_sign", "dev_pair_delay", "dev_ood_thermal", "dev_ood_tanks", "dev_mimo"):
            assert pillar in er
        assert math.isfinite(er["dev_score"])

    # Verify load_m4_actor loads both best.pt and actor.pt cleanly with weights_only=True
    best_net = load_m4_actor(out_dir / "best.pt", device="cpu")
    actor_net = load_m4_actor(out_dir / "actor.pt", device="cpu")
    assert best_net.cfg == actor_net.cfg == _tiny_cfg(window=32, archive=1)
    assert model_name(best_net.cfg) == res2["model_name"]
    assert model_size(best_net.cfg) == res2["params"]

    # Smoke test bench_suite `eval` (including BumplessPI dev tuning + latency) and `eval-hflash` on saved best.pt
    eval_out = tmp_path / "bench_eval"
    rc_ev = bench_main(
        [
            "eval",
            "--actor", str(out_dir / "best.pt"),
            "--out", str(eval_out),
            "--b", "2",
            "--steps", "16",
            "--pair-n", "2",
            "--pair-steps", "16",
            "--pi-dev-b", "2",
            "--only", "single,pair_sign_recent,transfer_direct",
            "--latency-shapes", "1x1",
        ]
    )
    assert rc_ev == 0
    assert (eval_out / "bench.json").is_file()
    assert (eval_out / "paired.json").is_file()
    assert (eval_out / "units.csv").is_file()
    assert (eval_out / "paired.csv").is_file()
    bench_data = json.loads((eval_out / "bench.json").read_text(encoding="utf-8"))
    assert "pi" in bench_data["bench"]["single"]["methods"]
    assert "vs_pi" in bench_data["bench"]["single"]
    assert "1x1" in bench_data["latency_cpu_ms"]

    hf_out = tmp_path / "hflash_eval.json"
    rc_hf = bench_main(
        [
            "eval-hflash",
            "--actor", str(out_dir / "best.pt"),
            "--suites", "synth-12x5",
            "--n", "2",
            "--windows", "1",
            "--steps", "16",
            "--out", str(hf_out),
        ]
    )
    assert rc_hf == 0
    hf_data = json.loads(hf_out.read_text(encoding="utf-8"))
    assert "synth-12x5" in hf_data["tracks"]
    assert math.isfinite(hf_data["tracks"]["synth-12x5"]["loss"])


def test_exact_resume_equivalence_and_crash_truncation(tmp_path: Path) -> None:
    """Staged `--stop-after 2` + `--resume` matches uninterrupted 4-step run bit-for-bit, and truncates crash rows."""
    common = [
        "--device", "cpu",
        "--size", "tiny",
        "--window", "32",
        "--patch", "8",
        "--refresh", "8",
        "--fast", "5",
        "--steps", "16",
        "--batch", "2",
        "--groups", "2",
        "--micro", "8",
        "--iters", "4",
        "--save", "2",
        "--log", "4",
        "--eval-every", "0",
        "--shapes", "micro",
        "--seed", "99",
        "--shared",
    ]
    full_dir = tmp_path / "full"
    resumed_dir = tmp_path / "resumed"

    train(parse_args(["--out", str(full_dir)] + common))
    train(parse_args(["--out", str(resumed_dir), "--stop-after", "2", "--resume"] + common))

    # Simulate an uncommitted step-3 row + half-written trailing garbage before crash
    with (resumed_dir / "metrics.jsonl").open("a", encoding="utf-8") as mf:
        mf.write(json.dumps({"step": 3, "loss": 999.0}) + "\n")
        mf.write('{"step": 4, "truncated\n')

    train(parse_args(["--out", str(resumed_dir), "--resume"] + common))

    net_full = load_m4_actor(full_dir / "actor.pt", device="cpu")
    net_res = load_m4_actor(resumed_dir / "actor.pt", device="cpu")
    delta = (_flat_params(net_full) - _flat_params(net_res)).abs().max().item()
    assert delta == 0.0, f"Resume diverged from uninterrupted run: max delta={delta}"

    rows_full = [json.loads(x) for x in (full_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    rows_res = [json.loads(x) for x in (resumed_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert [r["step"] for r in rows_res] == [1, 2, 3, 4]
    for a_r, b_r in zip(rows_full, rows_res):
        assert a_r["loss"] == b_r["loss"]
        assert a_r["grad_norm"] == b_r["grad_norm"]


def test_archive_zero_fallback() -> None:
    """`archive=0` works cleanly through `roll` and `shared_update` fallback."""
    torch.manual_seed(7)
    cfg = _tiny_cfg(window=32, archive=0)
    net = DirectPolicy(cfg)
    env = Field(cfg, b=2, c=2, m=1, seed=11, device="cpu", regime="ordinary", steps=16, prior="full", history="random")
    ep = roll(net, env, steps=16, groups=2, seed=22, sigma=0.25, amp=False)
    assert ep["archive"] is None
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
    m = shared_update(net, ep, opt, amp=False, micro=4)
    assert torch.isfinite(m).all()
    assert float(m[-1]) < 1e-4


def test_bench_suite_compare_update_and_profile_smoke(tmp_path: Path) -> None:
    """`bench_suite.py compare-update` and `profile` run cleanly on CPU with exact parity."""
    cmp_out = tmp_path / "compare.json"
    rc = bench_main(
        [
            "compare-update",
            "--size", "tiny",
            "--window", "32",
            "--steps", "16",
            "--groups", "2",
            "--cases", "1x1:2:4,4x3:2:4",
            "--reps", "1",
            "--device", "cpu",
            "--out", str(cmp_out),
        ]
    )
    assert rc == 0
    cmp_data = json.loads(cmp_out.read_text(encoding="utf-8"))
    for shape in ("1x1", "4x3"):
        assert cmp_data["comparison"][shape]["max_relative_gradient"] < 1e-5
        assert cmp_data["comparison"][shape]["micro_relative"] < 1e-5

    prof_out = tmp_path / "profile.json"
    rc_p = bench_main(
        [
            "profile",
            "--size", "tiny",
            "--window", "32",
            "--steps", "16",
            "--groups", "2",
            "--cases", "1x1:2:4,thermal_2z:2:4",
            "--warmup", "1",
            "--timed", "1",
            "--device", "cpu",
            "--shared",
            "--out", str(prof_out),
        ]
    )
    assert rc_p == 0
    prof_data = json.loads(prof_out.read_text(encoding="utf-8"))
    assert len(prof_data["rows"]) == 2
    assert all(r["status"] == "ok" and r["max_replay"] < 5e-4 for r in prof_data["rows"])


def test_digest_11_metrics_exact_values_and_roll_extra_capture() -> None:
    """Verify exact math of `max_viol`, `max_viol_dur`, `recovery_steps`, `econ_cost`, and `roll` extra capture."""
    # 1) Exact synthetic check on 5 units across T=16 ticks (mid=8)
    t = 16
    scores = torch.zeros(5, t, 7, dtype=torch.float32)
    extra = torch.zeros(5, t, 3, dtype=torch.float32)

    # Unit 0: always in band -> recovery=0, no viol, econ=1.5/tick
    scores[0, :, 5] = 1.0
    extra[0, :, 2] = 1.5

    # Unit 1: out of band 0..4, enters & stays in band 5..15 -> recovery=5; two viol streaks (len 2 and len 4) -> dur=4
    scores[1, 5:, 5] = 1.0
    extra[1, 1:3, 0] = torch.tensor([0.2, 0.9])
    extra[1, 1:3, 1] = 1.0
    extra[1, 6:10, 0] = torch.tensor([0.1, 0.3, 0.4, 0.2])
    extra[1, 6:10, 1] = 1.0
    extra[1, :, 2] = torch.arange(t, dtype=torch.float32)

    # Unit 2: settled before mid (0..7 in band), upset at mid (8..10 out), recovers at 11..15 -> recovery=3
    scores[2, :8, 5] = 1.0
    scores[2, 11:, 5] = 1.0
    extra[2, 8:11, 1] = 1.0  # any_viol only (max_viol=0) -> dur=3

    # Unit 3: only 3 consecutive in-band ticks (never 4) -> unrecovered -> recovery=T=16
    scores[3, 4:7, 5] = 1.0
    scores[3, 10:13, 5] = 1.0

    # Unit 4: never settles before mid, enters band at 10..15 -> recovery=10 (from start, NOT 2 from mid!)
    scores[4, 10:, 5] = 1.0

    d = digest({"scores": scores, "extra": extra})
    assert len(d) == 21
    assert torch.allclose(d["max_viol"], torch.tensor([0.0, 0.9, 0.0, 0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(d["max_viol_dur"], torch.tensor([0.0, 4.0, 3.0, 0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(d["recovery_steps"], torch.tensor([0.0, 5.0, 3.0, 16.0, 10.0], dtype=torch.float64))
    assert torch.allclose(d["econ_cost"], torch.tensor([1.5, 7.5, 0.0, 0.0, 0.0], dtype=torch.float64))
    # Fallback dt=1, dt_nom=1: viol_phys_s == total violating ticks, recover_phys_s == recovery_steps
    assert torch.allclose(d["viol_phys_s"], torch.tensor([0.0, 6.0, 3.0, 0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(d["recover_phys_s"], d["recovery_steps"])
    assert torch.allclose(d["econ_total"], torch.tensor([24.0, 120.0, 0.0, 0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(d["econ_per_phys_s"], d["econ_cost"])
    assert torch.allclose(d["econ_per_nom_tick"], d["econ_cost"])

    # 2) Verify `roll()` captures env.last_max_viol / last_any_viol / last_econ_cost with zero syncs
    torch.manual_seed(17)
    cfg = _tiny_cfg(window=32, archive=1)
    net = DirectPolicy(cfg)
    env = Field(cfg, b=2, c=2, m=1, seed=33, device="cpu", regime="ordinary", steps=8, prior="full", history="random")
    orig_step = env.step

    def _wrapped_step(a: torch.Tensor):
        cost, metrics = orig_step(a)
        mask = torch.tensor([True, False, True, False][: cost.shape[0]])
        env.last_max_viol = torch.where(mask, torch.full_like(cost, 0.42), torch.zeros_like(cost))
        env.last_any_viol = mask
        env.last_econ_cost = torch.full((cost.shape[0],), 0.25, dtype=torch.float32)
        return cost, metrics

    env.step = _wrapped_step  # type: ignore[method-assign]
    ep = roll(net, env, steps=8, groups=2, seed=44, sigma=0.2, amp=False)
    assert ep["extra"].shape == (4, 8, 3)
    d_env = digest(ep)
    assert torch.allclose(d_env["max_viol"], torch.tensor([0.42, 0.0, 0.42, 0.0], dtype=torch.float64), atol=1e-6)
    assert torch.allclose(d_env["max_viol_dur"], torch.tensor([8.0, 0.0, 8.0, 0.0], dtype=torch.float64))
    assert torch.allclose(d_env["econ_cost"], torch.full((4,), 0.25, dtype=torch.float64), atol=1e-6)


def test_cvar_rloo_advantages_sign_unbiasedness_and_shared_parity() -> None:
    """Frozen-threshold CVaR advantages preserve exact LOO zero-sum, correct tail sign, Stein unbiasedness, and shared_update parity."""
    # 1) Exact LOO zero-sum and sign check on a 1-plant, G=4 group where fork 0 exceeds cvar_q
    g, t = 4, 8
    scores = torch.zeros(g, t, 7)
    scores[0, :, 0] = 2.0  # episode_J = 2.0 > q=1.0 (tail offender)
    scores[1, :, 0] = 0.5  # episode_J = 0.5 <= q=1.0
    scores[2, :, 0] = 0.5
    scores[3, :, 0] = 0.5
    ep_s = {"scores": scores, "groups": g}

    adv_base = advantages(ep_s)
    adv_cvar = advantages(ep_s, cvar_q=1.0, cvar_coef=0.5)
    # Exact zero-sum across siblings at every tick
    assert torch.allclose(adv_cvar.sum(dim=0), torch.zeros(t), atol=1e-6)
    # Offending fork 0 becomes strictly MORE negative; safe siblings become strictly MORE positive
    assert (adv_cvar[0] < adv_base[0]).all()
    assert (adv_cvar[1:] > adv_base[1:]).all()
    # Exact analytical delta at every tick: tail_pen_0 = 0.5 * (2.0 - 1.0) * 8 = 4.0
    # LOO delta for fork 0: -4.0 - 0 = -4.0; for each safe fork: 0 - (-4.0 / 3) = +4.0 / 3
    assert torch.allclose(adv_cvar[0] - adv_base[0], torch.full((t,), -4.0), atol=1e-6)
    assert torch.allclose(adv_cvar[1] - adv_base[1], torch.full((t,), 4.0 / 3.0), atol=1e-6)

    # Disabled when cvar_q is None or cvar_coef == 0
    assert torch.equal(advantages(ep_s, cvar_q=None, cvar_coef=0.5), adv_base)
    assert torch.equal(advantages(ep_s, cvar_q=1.0, cvar_coef=0.0), adv_base)

    # 2) Direct Monte Carlo Stein-lemma unbiasedness check on L(theta) = E[J + coef * relu(J - q)]
    rng = torch.Generator().manual_seed(2027)
    b, g_mc, t_mc = 3000, 4, 8
    sigma, theta, y_star, q_thr, coef = 0.30, 0.25, 1.0, 0.65, 0.75
    eps = torch.randn(b * g_mc, t_mc, 1, generator=rng)
    z = theta + sigma * eps
    c_tick = (z[..., 0] - y_star).square()
    ep_j = c_tick.mean(dim=1)
    # Exact pathwise derivative d/dtheta [J + coef * relu(J - q)] averaged over same samples
    true_grad_mc = float(((1.0 + coef * (ep_j > q_thr).float())[:, None] * 2.0 * (z[..., 0] - y_star)).mean().item())

    scores_mc = torch.zeros(b * g_mc, t_mc, 7)
    scores_mc[:, :, 0] = c_tick
    ep_mc = dict(scores=scores_mc, noise=eps, ok=torch.ones(b * g_mc, t_mc, 1), groups=g_mc, sigma=sigma, noise_hold=1)
    adv_mc = advantages(ep_mc, cvar_q=q_thr, cvar_coef=coef)
    est_grad = float(_score_coeff(ep_mc, adv_mc).sum().item())
    assert abs(est_grad - true_grad_mc) < 0.12, f"CVaR Stein mismatch: est={est_grad:.4f} vs true={true_grad_mc:.4f}"

    # 3) Exact FP32 gradient parity between `update` and `shared_update` with CVaR + grad_ckpt enabled
    torch.manual_seed(777)
    cfg_gc = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, deadband=0.10, archive=1, grad_ckpt=True)
    net = DirectPolicy(cfg_gc)
    env = Field(cfg_gc, b=2, c=2, m=2, seed=808, device="cpu", regime="ordinary", steps=16, prior="mixed", history="random")
    ep = roll(net, env, steps=16, groups=3, seed=909, sigma=0.25, amp=False)
    # Pick a frozen threshold guaranteed to trigger on part of the batch
    q_fixed = float(digest(ep)["J"].median().item())

    n0, n1 = copy.deepcopy(net), copy.deepcopy(net)
    o0 = torch.optim.AdamW(n0.parameters(), lr=3e-4)
    o1 = torch.optim.AdamW(n1.parameters(), lr=3e-4)
    m0 = update(n0, ep, o0, amp=False, clip=1e10, micro=4, cvar_q=q_fixed, cvar_coef=0.5)
    m1 = shared_update(n1, ep, o1, amp=False, clip=1e10, micro=4, cvar_q=q_fixed, cvar_coef=0.5)
    assert torch.isfinite(m0).all() and torch.isfinite(m1).all()
    g0, g1 = _flat_grad(n0), _flat_grad(n1)
    rel = float((g0 - g1).norm() / g0.norm().clamp_min(1e-12))
    assert rel < 1e-5, f"CVaR + grad_ckpt update vs shared_update rel_grad={rel}"


def test_quiet_hours_window_logic_and_train_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Test `_in_quiet_window` across inside/outside/boundary/midnight-wrap AND train-loop checkpoint+sleep hook."""
    # Empty spec disables quiet hours
    assert _in_quiet_window((3, 0), "") is False
    assert _in_quiet_window("03:00", "   ") is False

    # Standard guomao quiet window "00:00-10:30"
    assert _in_quiet_window((0, 0), "00:00-10:30") is True
    assert _in_quiet_window("00:01", "00:00-10:30") is True
    assert _in_quiet_window((5, 45), "00:00-10:30") is True
    assert _in_quiet_window((10, 29), "00:00-10:30") is True
    assert _in_quiet_window((10, 30), "00:00-10:30") is False
    assert _in_quiet_window("15:00", "00:00-10:30") is False
    assert _in_quiet_window((23, 59), "00:00-10:30") is False

    # Midnight-wrapping window "23:00-10:30"
    assert _in_quiet_window((22, 59), "23:00-10:30") is False
    assert _in_quiet_window((23, 0), "23:00-10:30") is True
    assert _in_quiet_window("23:59", "23:00-10:30") is True
    assert _in_quiet_window((0, 0), "23:00-10:30") is True
    assert _in_quiet_window("04:20", "23:00-10:30") is True
    assert _in_quiet_window((10, 29), "23:00-10:30") is True
    assert _in_quiet_window((10, 30), "23:00-10:30") is False
    assert _in_quiet_window("18:00", "23:00-10:30") is False

    # Malformed specs rejected
    with pytest.raises(ValueError):
        _in_quiet_window((1, 0), "bad-window-spec")
    with pytest.raises(ValueError):
        _in_quiet_window((25, 0), "00:00-10:30")

    # Mocked quiet-hours trigger inside `train()` (zero real sleep!)
    from datetime import datetime, timedelta, timezone
    import aio.m4.train as train_mod

    cst = timezone(timedelta(hours=8))
    # Step 1: outside quiet window (12:00 CST) -> runs step 1
    # Step 2: inside quiet window (02:15 CST) -> checkpoints step 1, sleeps once, wakes at 10:31 CST -> finishes step 2
    clock_seq = iter([
        datetime(2026, 12, 20, 12, 0, tzinfo=cst),
        datetime(2026, 12, 20, 2, 15, tzinfo=cst),
        datetime(2026, 12, 20, 10, 31, tzinfo=cst),
    ])
    sleep_calls: list[float] = []
    monkeypatch.setattr(train_mod, "_now_cst", lambda: next(clock_seq))
    monkeypatch.setattr(train_mod.time, "sleep", lambda sec: sleep_calls.append(float(sec)))

    out_dir = tmp_path / "quiet_run"
    res = train(
        parse_args(
            [
                "--out", str(out_dir),
                "--device", "cpu",
                "--size", "tiny",
                "--window", "32",
                "--patch", "8",
                "--refresh", "8",
                "--fast", "5",
                "--steps", "16",
                "--batch", "2",
                "--groups", "2",
                "--micro", "8",
                "--iters", "2",
                "--save", "10",
                "--log", "2",
                "--eval-every", "0",
                "--shapes", "micro",
                "--seed", "41",
                "--quiet-hours", "00:00-10:30",
            ]
        )
    )
    assert res["step"] == 2
    assert sleep_calls == [60.0]
    assert (out_dir / "last.pt").is_file()
    stdout = capsys.readouterr().out
    assert "[quiet-hours]" in stdout and "10:30 CST (0% GPU)" in stdout


def test_v42_max_batch_16_and_noise_hold_choices() -> None:
    """`--max-batch-16` / `--max-micro-16` caps N>=16, z>=4 compositional, and hflash_mech without affecting small shapes."""
    args = parse_args(
        [
            "--batch", "32",
            "--micro", "128",
            "--max-batch-16", "16",
            "--max-micro-16", "48",
            "--max-batch-24", "12",
            "--max-micro-24", "32",
            "--max-batch-48", "8",
            "--max-micro-48", "16",
        ]
    )
    assert effective_batch_micro(args, {"c": 1, "m": 1}) == (32, 128)
    assert effective_batch_micro(args, {"c": 8, "m": 5}) == (32, 128)  # N=13 < 16
    assert effective_batch_micro(args, {"c": 12, "m": 5}) == (16, 48)  # N=17 >= 16
    assert effective_batch_micro(args, {"family": "thermal", "z": 4}) == (16, 48)  # z>=4
    assert effective_batch_micro(args, {"family": "hflash_mech", "c": 12, "m": 5}) == (16, 48)
    assert effective_batch_micro(args, {"c": 24, "m": 10}) == (12, 32)
    assert effective_batch_micro(args, {"c": 48, "m": 20}) == (8, 16)

    # `_select_noise_hold` is deterministic and biases longer holds on long_deadtime vs quiet
    choices = (1, 2, 4)
    assert _select_noise_hold(77, 5, {"regime": "long_deadtime"}, 1, choices) == _select_noise_hold(
        77, 5, {"regime": "long_deadtime"}, 1, choices
    )
    slow_mean = sum(_select_noise_hold(77, k, {"regime": "long_deadtime"}, 1, choices) for k in range(200)) / 200.0
    quiet_mean = sum(_select_noise_hold(77, k, {"regime": "quiet"}, 1, choices) for k in range(200)) / 200.0
    assert slow_mean > quiet_mean + 0.5


def test_v42_grad_ckpt_noise_hold_choices_archive_k2_train_and_resume(tmp_path: Path) -> None:
    """Tiny CPU train + `--resume` with `--grad-ckpt --noise-hold-choices 1,2 --archive-k 2 --cvar-coef 0.25`."""
    common = [
        "--device", "cpu",
        "--size", "tiny",
        "--r-dim", "64",
        "--grad-ckpt",
        "--archive-k", "2",
        "--noise-hold-choices", "1,2",
        "--cvar-coef", "0.25",
        "--window", "32",
        "--patch", "8",
        "--refresh", "8",
        "--fast", "5",
        "--steps", "16",
        "--batch", "2",
        "--groups", "2",
        "--micro", "8",
        "--iters", "4",
        "--save", "2",
        "--log", "2",
        "--eval-every", "2",
        "--eval-batch", "2",
        "--eval-steps", "16",
        "--shapes", "micro",
        "--seed", "123",
        "--shared",
    ]

    full_dir = tmp_path / "v42_full"
    res_dir = tmp_path / "v42_resumed"

    res_full = train(parse_args(["--out", str(full_dir)] + common))
    assert res_full["step"] == 4

    res1 = train(parse_args(["--out", str(res_dir), "--stop-after", "2", "--resume"] + common))
    assert res1["step"] == 2
    res2 = train(parse_args(["--out", str(res_dir), "--resume"] + common))
    assert res2["step"] == 4

    # Exact bit-for-bit resume equivalence with grad_ckpt + noise_hold_choices + archive_k=2 + frozen-dev CVaR
    net_full = load_m4_actor(full_dir / "actor.pt", device="cpu")
    net_res = load_m4_actor(res_dir / "actor.pt", device="cpu")
    assert net_full.cfg.r_dim == 64
    assert net_full.cfg.archive == 2
    assert net_full.cfg.grad_ckpt is True
    assert float((_flat_params(net_full) - _flat_params(net_res)).abs().max().item()) == 0.0

    # Verify metrics.jsonl contains v4.2 fields (archive_k, noise_hold in {1,2}, max_viol, recovery_steps, cvar_q after dev-val)
    rows = [json.loads(x) for x in (res_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert [r["step"] for r in rows] == [1, 2, 3, 4]
    assert all(r["archive_k"] == 2 for r in rows)
    assert all(r["noise_hold"] in (1, 2) for r in rows)
    for key in ("max_viol", "max_viol_dur", "recovery_steps", "econ_cost", "in_band"):
        assert all(key in r and math.isfinite(r[key]) for r in rows)
    # Frozen-dev CVaR threshold activates ONLY after independent dev-val at step 2
    assert "cvar_q" not in rows[0] and "cvar_q" not in rows[1]
    assert "cvar_q" in rows[2] and "cvar_q" in rows[3]
    assert rows[2]["cvar_q"] == rows[3]["cvar_q"]  # frozen between dev-val intervals!

    # Also verify --sizes-only --r-dim 256 reports 20M Base / 60M Large / 155M XL cleanly
    sizes_tbl = train(parse_args(["--sizes-only", "--r-dim", "256"]))
    assert sizes_tbl["base"]["name"] == "AIO M.4.20M.DirectRL"
    assert sizes_tbl["large"]["name"] == "AIO M.4.60M.DirectRL"
    assert sizes_tbl["xl"]["name"] == "AIO M.4.155M.DirectRL"


def test_v42_archive_k_choices_build_env_compat_and_ood_comp_dev_val(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `--archive-k-choices`, `build_env(..., archive_k=...)` forwarding, v4.0 `--init`, and OOD comp tree dev-val."""
    import aio.m4.train as train_mod

    # 1) `_build_env_with_archive` forwards `archive_k=` when `build_env` accepts it
    seen_archive_ks: list[int] = []
    orig_build_env = train_mod.build_env

    def _v42_build_env(cfg, desc, batch, steps, device, *, archive_k: int = 1):
        seen_archive_ks.append(int(archive_k))
        return orig_build_env(cfg, desc, batch, steps, device)

    monkeypatch.setattr(train_mod, "build_env", _v42_build_env)

    # Save a v4.0-format actor checkpoint and warm-start a v4.2 `--grad-ckpt --archive-k-choices 0,1,2` run
    torch.manual_seed(55)
    v40_cfg = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, deadband=0.10, archive=1)
    v40_net = DirectPolicy(v40_cfg).eval()
    v40_ckpt = tmp_path / "v40_init.pt"
    v40_dict = {k: getattr(v40_cfg, k) for k in ("size", "window", "patch", "refresh", "fast", "deadband", "archive")}
    torch.save({"config": v40_dict, "policy": v40_net.state_dict(), "step": 100}, v40_ckpt)

    out_dir = tmp_path / "archive_choices_run"
    res = train(
        parse_args(
            [
                "--out", str(out_dir),
                "--init", str(v40_ckpt),
                "--device", "cpu",
                "--size", "tiny",
                "--grad-ckpt",
                "--archive-k", "2",
                "--archive-k-choices", "0,1,2",
                "--window", "32",
                "--patch", "8",
                "--refresh", "8",
                "--fast", "5",
                "--steps", "16",
                "--batch", "2",
                "--groups", "2",
                "--micro", "8",
                "--iters", "4",
                "--save", "4",
                "--log", "4",
                "--eval-every", "0",
                "--shapes", "micro",
                "--seed", "202",
                "--shared",
            ]
        )
    )
    assert res["step"] == 4
    assert len(seen_archive_ks) == 4
    assert all(k in (0, 1, 2) for k in seen_archive_ks)

    # 2) `run_dev_val` automatically evaluates `hx_tree_5z_stress`, `utility_tree_5z_stress`, `quality_tree_5z_stress` if present
    fake_map = dict(train_mod.DEV_CASE_MAP)
    th_case = fake_map["thermal_tree_5z_stress"]
    for extra_name in ("hx_tree_5z_stress", "utility_tree_5z_stress", "quality_tree_5z_stress"):
        fake_map[extra_name] = th_case
    monkeypatch.setattr(train_mod, "DEV_CASE_MAP", fake_map)

    dev_out = train_mod.run_dev_val(v40_net, v40_cfg, dev="cpu", eval_batch=2, eval_steps=16, amp=False)
    assert "dev_ood_comp" in dev_out
    assert set(dev_out["dev_ood_comp"]["cases"].keys()) == {
        "thermal_tree_5z_stress",
        "hx_tree_5z_stress",
        "utility_tree_5z_stress",
        "quality_tree_5z_stress",
    }
    assert math.isfinite(dev_out["dev_cvar_q"])
    assert math.isfinite(dev_out["dev_score"])


def test_issue_423_digest_physical_time_invariance_and_roll_dt_capture() -> None:
    """Issue #423 regression: physical-time/order-invariant digest metrics match across 1x vs 2x dt_override."""
    from hflash.plants.physical_field import PhysicalField

    cfg = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, deadband=0.10, archive=0)
    e1 = PhysicalField(
        cfg, b=2, c=2, m=2, seed=909, device="cpu", regime="econ_dispatch", steps=64, history="quiet"
    )
    e2 = PhysicalField(
        cfg,
        b=2,
        c=2,
        m=2,
        seed=909,
        device="cpu",
        regime="econ_dispatch",
        steps=32,
        history="quiet",
        dt_override=2.0 * e1.dt_nom,
    )
    net = DirectPolicy(cfg).eval()
    zero_baseline = lambda env, tick: torch.zeros_like(env.q)  # noqa: E731
    ep1 = roll(net, e1, steps=64, groups=1, seed=11, sigma=0.0, baseline=zero_baseline)
    ep2 = roll(net, e2, steps=32, groups=1, seed=11, sigma=0.0, baseline=zero_baseline)

    # roll() captures dt, dt_nom, and episode_phys_s cleanly from PhysicalField
    assert ep1["dt_nom"] is not None and ep2["dt_nom"] is not None
    assert torch.allclose(ep1["dt_nom"], ep2["dt_nom"])
    assert torch.allclose(ep2["dt"], 2.0 * ep1["dt"])

    d1, d2 = digest(ep1), digest(ep2)
    # Per-tick J and econ_cost remain backward-compatible (double at 2x slower sampling)
    assert torch.allclose(d2["J"], 2.0 * d1["J"], rtol=1e-5, atol=1e-6)
    assert torch.allclose(d2["econ_cost"], 2.0 * d1["econ_cost"], rtol=1e-5, atol=1e-6)
    # Physical-time / order-invariant metrics are IDENTICAL across 1x and 2x dt!
    for key in (
        "J_total",
        "J_per_phys_s",
        "J_per_nom_tick",
        "econ_total",
        "econ_per_phys_s",
        "econ_per_nom_tick",
    ):
        assert torch.allclose(d1[key], d2[key], rtol=1e-5, atol=1e-6), f"{key}: {d1[key]} vs {d2[key]}"

    # Direct dt/dt_nom overrides on digest() match explicit scaling for viol_phys_s and recover_phys_s
    d_explicit = digest({"scores": ep2["scores"], "extra": ep2["extra"]}, dt=ep2["dt"], dt_nom=ep2["dt_nom"])
    assert torch.allclose(d_explicit["J_per_phys_s"], d2["J_per_phys_s"], atol=1e-12)
    assert torch.allclose(d_explicit["viol_phys_s"], d2["viol_phys_s"], atol=1e-12)
    assert torch.allclose(d_explicit["recover_phys_s"], d2["recover_phys_s"], atol=1e-12)


def test_issue_433_split_resume_exact_parity_and_eval_recipe_key(tmp_path: Path) -> None:
    """#433: splitting with --stop-after (before, on, or after eval_every) must match an
    uninterrupted run on eval steps, cvar_q activation, grad norms, best.pt, and final weights;
    and changing eval_every/eval_batch/eval_steps must invalidate recipe_key on resume.
    """
    import pytest

    torch.set_num_threads(1)
    common = [
        "--device", "cpu", "--threads", "1", "--size", "tiny", "--r-dim", "64",
        "--grad-ckpt", "--archive", "2", "--noise-hold-choices", "1,2",
        "--window", "32", "--patch", "8", "--refresh", "8", "--fast", "5", "--steps", "16",
        "--fixed", "1x1", "--batch", "8", "--groups", "2", "--micro", "8",
        "--iters", "4", "--save", "2", "--log", "2",
        "--eval-every", "2", "--eval-batch", "2", "--eval-steps", "16",
        "--shapes", "micro", "--seed", "123", "--shared",
    ]

    def _run_case(folder: Path, coef: float, split: int = 0):
        if split:
            train(parse_args(["--out", str(folder), "--cvar-coef", str(coef), *common, "--resume", "--stop-after", str(split)]))
            train(parse_args(["--out", str(folder), "--cvar-coef", str(coef), *common, "--resume"]))
        else:
            train(parse_args(["--out", str(folder), "--cvar-coef", str(coef), *common]))
        last_ck = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        best_ck = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        metrics = [json.loads(x) for x in (folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        evals = [json.loads(x) for x in (folder / "eval_history.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        return last_ck, best_ck, metrics, evals

    for coef in (0.25, 0.0):
        full_last, full_best, full_m, full_ev = _run_case(tmp_path / f"full_{coef}", coef, split=0)
        assert [x["step"] for x in full_ev] == [2, 4]
        for split in (1, 2, 3):  # before, on, and after eval_every=2!
            sp_last, sp_best, sp_m, sp_ev = _run_case(tmp_path / f"split_{coef}_{split}", coef, split=split)
            assert [x["step"] for x in sp_ev] == [2, 4], f"coef={coef} split={split}"
            assert [r.get("cvar_q") for r in sp_m] == [r.get("cvar_q") for r in full_m]
            assert [r.get("grad_norm") for r in sp_m] == [r.get("grad_norm") for r in full_m]
            assert sp_last["best_step"] == full_last["best_step"]
            assert sp_last["recipe_key"] == full_last["recipe_key"]
            max_best_diff = max(float((v - sp_best["policy"][k]).abs().max()) for k, v in full_best["policy"].items())
            max_last_diff = max(float((v - sp_last["policy"][k]).abs().max()) for k, v in full_last["policy"].items())
            assert max_best_diff == 0.0, f"coef={coef} split={split} max_best_diff={max_best_diff}"
            assert max_last_diff == 0.0, f"coef={coef} split={split} max_last_diff={max_last_diff}"

    # Changing eval_every / eval_batch / eval_steps must be detected by recipe_key on resume.
    dir_chk = tmp_path / "eval_recipe_check"
    train(parse_args(["--out", str(dir_chk), "--cvar-coef", "0.25", *common, "--resume", "--stop-after", "2"]))
    for bad_flag in (["--eval-every", "4"], ["--eval-batch", "4"], ["--eval-steps", "8"]):
        with pytest.raises(ValueError, match="Resume recipe mismatch"):
            train(parse_args(["--out", str(dir_chk), "--cvar-coef", "0.25", *common, *bad_flag, "--resume"]))


def test_issue_437_event_taxonomy_and_mixed_fork_diagnostics() -> None:
    """#437: summarize_fork_events must separate pre_dead, process_trip, numeric_fail,
    auth_safe_exit, and survived, and accurately count mixed-group ranking inversions.
    """
    from aio.m4.rl import check_family_risk_budgets, summarize_fork_events

    # 3 fork groups x 4 branches x 10 ticks:
    #   Group 0 (mixed, inversion + costlier pre-trip):
    #     branch 0: process_trip at t=4; pre-trip cost=20/tick (sum 80), post=3/tick (sum 18) -> J=9.8
    #     branch 1: survived; cost=12/tick throughout (t<4 sum=48 < 80, total=120) -> J=12.0
    #     branch 2: numeric_fail at t=6; pre-trip cost=10/tick (sum 60), post=3/tick (sum 12) -> J=7.2
    #     branch 3: auth_safe_exit at t=5 (explicit authorized shutdown, NOT unplanned event!) -> J=15.0
    #   Group 1 (pre_dead): started_live=False -> excluded from unplanned event counts & mixed groups.
    #   Group 2 (all_live): all 4 survive with cost=1.0/tick.
    b, g, t = 3, 4, 10
    ng = b * g
    scores = torch.zeros(ng, t, 7)
    events = torch.zeros(ng, t, 3)
    cost_parts = torch.zeros(ng, t, 2)
    started_live = torch.ones(ng, dtype=torch.bool)
    scores[:, :, 4] = 1.0  # active

    # Group 0, branch 0: process_trip at t=4
    scores[0, :4, 0] = 20.0
    cost_parts[0, :4, 0] = 20.0
    scores[0, 4:, 0] = 3.0
    cost_parts[0, 4:, 1] = 3.0
    scores[0, 4, 3] = 1.0
    scores[0, 5:, 4] = 0.0
    events[0, 4, 0] = 1.0

    # Group 0, branch 1: survived with 12.0/tick
    scores[1, :, 0] = 12.0
    cost_parts[1, :, 0] = 12.0

    # Group 0, branch 2: numeric_fail at t=6
    scores[2, :6, 0] = 10.0
    cost_parts[2, :6, 0] = 10.0
    scores[2, 6:, 0] = 3.0
    cost_parts[2, 6:, 1] = 3.0
    scores[2, 6, 3] = 1.0
    scores[2, 7:, 4] = 0.0
    events[2, 6, 1] = 1.0

    # Group 0, branch 3: authorized safe exit at t=5
    scores[3, :, 0] = 15.0
    cost_parts[3, :, 0] = 15.0
    events[3, 5, 2] = 1.0

    # Group 1: pre_dead
    started_live[4:8] = False
    scores[4:8, :, 0] = 3.0
    scores[4:8, :, 4] = 0.0
    cost_parts[4:8, :, 1] = 3.0

    # Group 2: all_live
    scores[8:12, :, 0] = 1.0
    cost_parts[8:12, :, 0] = 1.0

    ep = dict(scores=scores, events=events, cost_parts=cost_parts, started_live=started_live, groups=g)

    s_scalar = summarize_fork_events(ep, objective_mode="scalar")
    assert s_scalar["groups_total"] == 3
    assert s_scalar["groups_started_live"] == 2
    assert s_scalar["groups_pre_dead"] == 1
    assert s_scalar["groups_all_live"] == 1
    assert s_scalar["groups_all_ended"] == 0
    assert s_scalar["groups_mixed"] == 1
    assert s_scalar["events_process_trip"] == 1
    assert s_scalar["events_numeric_fail"] == 1
    assert s_scalar["events_auth_safe_exit"] == 1
    assert s_scalar["events_pre_dead"] == 4
    assert s_scalar["events_survived"] == 5  # branch 1 + group 2 (4)
    assert s_scalar["mixed_ended_lowest_J"] == 1
    assert s_scalar["mixed_ended_lowest_obj"] == 1

    # Under bounded_lex, inversion must be strictly 0 while raw J inversion remains honestly 1!
    s_lex = summarize_fork_events(ep, objective_mode="bounded_lex", bounded_bmax=2.0)
    assert s_lex["mixed_ended_lowest_J"] == 1
    assert s_lex["mixed_ended_lowest_obj"] == 0
    assert abs(s_lex["raw_J_started_live"] - s_scalar["raw_J_started_live"]) < 1e-12

    # Pre-specified risk budget gate must catch 2/8 = 25% > 5% failure.
    chk = check_family_risk_budgets({"hflash_mech": s_scalar})
    assert not chk["passed"]
    assert chk["failed_families"] == ["hflash_mech"]


def test_issue_437_bounded_lex_and_constrained_zero_inversion_every_tick() -> None:
    """#437: bounded_lex guarantees strictly worse return-to-go for ANY unplanned failure than
    ANY surviving sibling at EVERY pre-failure tick t <= t_ev, even for extreme operating costs
    (1000/tick) and non-unit dt_scale; constrained mode gives exact LOO event credit strictly on
    pre-failure valid ticks and matches update == shared_update across all 3 objective modes.
    """
    from aio.m4.rl import advantages, objective_episode_costs

    b, g, t = 2, 4, 24
    ng = b * g
    scores = torch.zeros(ng, t, 7)
    events = torch.zeros(ng, t, 3)
    cost_parts = torch.zeros(ng, t, 2)
    started_live = torch.ones(ng, dtype=torch.bool)
    scores[:, :, 4] = 1.0

    # Extreme operating cost 1000.0/tick on survivors, while branch 0 trips at t=10 with 0 pre-trip cost.
    for gi in range(b):
        base = gi * g
        scores[base + 1 : base + g, :, 0] = 1000.0
        cost_parts[base + 1 : base + g, :, 0] = 1000.0
        # Branch 0: 0 operating cost before trip, trips at t=10.
        scores[base, 10, 3] = 1.0
        scores[base, 10:, 0] = 3.0
        cost_parts[base, 10:, 1] = 3.0
        scores[base, 11:, 4] = 0.0
        events[base, 10, 0] = 1.0

    for dt_scale in (0.5, 1.0, 2.0):
        ep = dict(
            scores=scores,
            events=events,
            cost_parts=cost_parts,
            started_live=started_live,
            groups=g,
            dt=torch.full((ng,), 2.0 * dt_scale),
            dt_nom=torch.full((ng,), 2.0),
        )
        j_lex = objective_episode_costs(ep, objective_mode="bounded_lex", bounded_bmax=2.0).view(b, g)
        assert (j_lex[:, 0] > j_lex[:, 1:].amax(dim=1)).all()
        adv_lex = advantages(ep, objective_mode="bounded_lex", bounded_bmax=2.0).view(b, g, t)
        # Strictly negative advantage for tripped branch 0 at EVERY pre-trip tick t=0..10!
        assert (adv_lex[:, 0, :11] < 0.0).all()
        assert (adv_lex[:, 1:, :11] > 0.0).all()

    # Constrained event-only advantage check (zero business cost): exact LOO on E_g = [1, 0, 0, 0]
    ep_zero_bus = dict(
        scores=scores.clone(),
        events=events.clone(),
        cost_parts=torch.zeros_like(cost_parts),
        started_live=started_live,
        groups=g,
    )
    ep_zero_bus["scores"][:, :, 0] = 0.0
    adv_con = advantages(ep_zero_bus, objective_mode="constrained", event_lambda=5.0).view(b, g, t)
    # Branch 0 (tripped at t=10): adv = -1.0 * (5 * T) for t <= 10, and exact 0.0 for t > 10!
    assert torch.allclose(adv_con[:, 0, :11], torch.full((b, 11), -5.0 * t))
    assert torch.allclose(adv_con[:, 0, 11:], torch.zeros((b, t - 11)))
    # Survivors (branches 1..3): adv = +(1/3) * (5 * T) at every tick!
    assert torch.allclose(adv_con[:, 1:, :], torch.full((b, g - 1, t), (5.0 * t) / 3.0))

    # Parity check: update == shared_update for all 3 objective modes (including noise_hold=2).
    torch.set_num_threads(1)
    cfg = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=2, r_dim=32)
    for mode, extra_kw in (
        ("scalar", {}),
        ("constrained", dict(event_lambda=6.0)),
        ("bounded_lex", dict(bounded_bmax=2.0)),
    ):
        torch.manual_seed(42)
        net1 = DirectPolicy(cfg)
        net2 = DirectPolicy(cfg)
        net2.load_state_dict(net1.state_dict())
        opt1 = torch.optim.AdamW(net1.parameters(), lr=1e-3)
        opt2 = torch.optim.AdamW(net2.parameters(), lr=1e-3)
        env = Field(cfg, 4, 2, 2, 1001, "cpu", regime="ordinary", steps=16)
        ep_r = roll(net1, env, 16, 2, 2002, 0.25, noise_hold=2)
        update(net1, ep_r, opt1, micro=4, objective_mode=mode, **extra_kw)
        shared_update(net2, ep_r, opt2, micro=4, objective_mode=mode, **extra_kw)
        max_diff = max(float((p1.detach() - p2.detach()).abs().max()) for p1, p2 in zip(net1.parameters(), net2.parameters()))
        assert max_diff < 1e-6, f"mode={mode} update vs shared_update diff={max_diff}"


def test_issue_437_petlyuk_dwcol_inversion_eliminated_and_constrained_resume(tmp_path: Path) -> None:
    """#437: verify petlyuk_dwcol seed 170900 reproduces scalar inversion (10/25) while
    bounded_lex and sufficiently weighted constrained eliminate objective inversion (0/25),
    and verify constrained dual_lambdas persist with exact split-resume parity.
    """
    from aio.m4.hflash_arena import HflashPretrainArena
    from aio.m4.rl import summarize_fork_events

    torch.set_num_threads(1)
    cfg = M4Config(size="tiny", window=128, archive=1)
    pol = DirectPolicy(cfg).eval()
    with torch.no_grad():
        for p in pol.parameters():
            p.zero_()
    env = HflashPretrainArena(cfg, 32, "petlyuk_dwcol", 170900, "cpu", 192, history="mixed", prior="none", guard_mode="adaptive_fast")
    ep = roll(pol, env, 192, 4, 170900 + 121, 0.3)

    s_sc = summarize_fork_events(ep, objective_mode="scalar")
    s_con = summarize_fork_events(ep, objective_mode="constrained", event_lambda=12.0)
    s_lex = summarize_fork_events(ep, objective_mode="bounded_lex", bounded_bmax=2.0)

    assert s_sc["groups_mixed"] >= 16
    assert s_sc["mixed_ended_lowest_J"] >= 3
    assert s_sc["mixed_ended_costlier_pre_event"] >= 2
    assert s_sc["events_process_trip"] > 0
    assert s_sc["events_numeric_fail"] == 0
    assert s_sc["events_auth_safe_exit"] == 0
    assert s_con["mixed_ended_lowest_obj"] == 0
    assert s_lex["mixed_ended_lowest_obj"] == 0

    # Split-resume parity for --objective-mode constrained with live dual-ascent updates.
    common = [
        "--device", "cpu", "--threads", "1", "--size", "tiny", "--r-dim", "32",
        "--archive", "1", "--window", "32", "--patch", "8", "--refresh", "8", "--fast", "5",
        "--steps", "16", "--fixed", "1x1", "--batch", "4", "--groups", "2", "--micro", "4",
        "--iters", "4", "--save", "2", "--log", "2", "--eval-every", "0",
        "--shapes", "micro", "--seed", "77", "--shared",
        "--objective-mode", "constrained", "--event-lambda", "3.0", "--event-lambda-lr", "2.5",
        "--risk-budget", "0.02",
    ]
    d_full = tmp_path / "con_full"
    d_split = tmp_path / "con_split"
    train(parse_args(["--out", str(d_full), *common]))
    train(parse_args(["--out", str(d_split), *common, "--resume", "--stop-after", "2"]))
    train(parse_args(["--out", str(d_split), *common, "--resume"]))

    ck_full = torch.load(d_full / "last.pt", map_location="cpu", weights_only=True)
    ck_split = torch.load(d_split / "last.pt", map_location="cpu", weights_only=True)
    assert ck_full["dual_lambdas"] == ck_split["dual_lambdas"]
    max_w_diff = max(float((v - ck_split["policy"][k]).abs().max()) for k, v in ck_full["policy"].items())
    assert max_w_diff == 0.0
    assert (d_full / "family_risk_summary.json").is_file()
    frs = json.loads((d_full / "family_risk_summary.json").read_text(encoding="utf-8"))
    assert frs["objective_mode"] == "constrained"
    assert "risk_budget_check" in frs


def test_issue_441_replay_divergence_diagnostics_and_chunk_aligned_replay(tmp_path: Path) -> None:
    """#441: verify chunk-aligned roll/replay matches exactly (<1e-6), offline_layer_replay_audit
    works on frozen tapes, and ReplayDivergenceError preserves the 0.045/0.0005 gate without
    mutating weights while saving pre-update diagnostics in <out>/diagnostics/.
    """
    import pytest
    from aio.m4.rl import ReplayDivergenceError, offline_layer_replay_audit

    torch.set_num_threads(1)
    torch.manual_seed(11)
    cfg = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=1, r_dim=32)
    net = DirectPolicy(cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    env = Field(cfg, 4, 2, 2, 1001, "cpu", regime="ordinary", steps=16)

    # 1) Chunk-aligned rollout (ctx_chunk=3 < ng=8) matches shared_update(micro=3) to < 1e-6!
    ep = roll(net, env, 16, 2, 2002, 0.25, ctx_chunk=3)
    audit = offline_layer_replay_audit(net, ep, micro=3, amp=False)
    assert audit["fp32_full_s1_vs_micro_s"] < 1e-5
    assert audit["fp32_micro_s_vs_roll"]["max_err_all"] < 1e-5
    vals = shared_update(net, ep, opt, amp=False, micro=3)
    assert float(vals[-1]) < 1e-5
    assert "_last_replay_err_auth" in ep and ep["_last_replay_err_auth"] < 1e-5

    # 2) Injected divergence > 0.0005 must raise ReplayDivergenceError with full argmax forensics
    #    and MUST NOT mutate weights.
    env2 = Field(cfg, 4, 2, 2, 1002, "cpu", regime="ordinary", steps=16)
    ep2 = roll(net, env2, 16, 2, 2003, 0.25, ctx_chunk=3)
    w_before = {k: v.detach().clone() for k, v in net.state_dict().items()}
    ep_bad = dict(ep2)
    ep_bad["mu"] = ep2["mu"].clone()
    ep_bad["mu"][1, 5, 0] += 0.25  # inject deterministic divergence at traj=1, tick=5, mv=0
    with pytest.raises(ReplayDivergenceError) as exc_info:
        shared_update(net, ep_bad, opt, amp=False, micro=3)
    rep = exc_info.value.report
    assert rep["path"] == "shared_update"
    assert rep["thresh"] == 0.0005
    assert rep["max_err_all"] >= 0.24
    assert rep["argmax_all"]["traj"] == 1
    assert rep["argmax_all"]["tick"] == 5
    assert rep["argmax_all"]["mv"] == 0
    assert "is_dead_at_tick" in rep["argmax_all"]
    assert "has_authority" in rep["argmax_all"]
    # Weights strictly untouched after abort!
    for k, v in net.state_dict().items():
        assert torch.equal(v, w_before[k]), f"weight {k} mutated after ReplayDivergenceError!"

    # 3) noise_hold > 1 offline_layer_replay_audit matches trainer decision-tick semantics (<1e-6)
    #    and explicitly exposes both segment_major (current) and traj_major (legacy) layouts.
    cfg_h = M4Config(size="tiny", window=64, archive=0)
    net_h = DirectPolicy(cfg_h).eval()
    opt_h = torch.optim.SGD(net_h.parameters(), lr=0.0)
    env_h = Field(cfg_h, 4, 1, 1, 7654, "cpu", regime="long_deadtime", steps=48)
    ep_h = roll(net_h, env_h, 48, 4, 93, 0.29, noise_hold=4, ctx_chunk=16)
    aud_h = offline_layer_replay_audit(net_h, ep_h, micro=16, amp=False)
    out_h = update(net_h, ep_h, opt_h, micro=16)
    assert aud_h["noise_hold"] == 4
    assert aud_h["fp32_segment_major_micro_s_vs_roll"]["layout"] == "segment_major"
    assert aud_h["fp32_traj_major_micro_s_vs_roll"]["layout"] == "traj_major"
    assert aud_h["fp32_micro_s_vs_roll"]["max_err_all"] < 1e-6
    assert aud_h["fp32_traj_major_micro_s_vs_roll"]["max_err_all"] < 1e-6
    assert float(out_h[-1]) < 1e-6


def test_issue_441_train_exit_path_saves_policy_batch_and_handles_nan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#441: verify real train() exit handler on both finite (+0.25) and non-finite (NaN)
    fault injections blocks optimizer step, saves strict RFC-8259 JSON (null + non_finite_fields),
    saves pre-update policy weights with matching SHA-256, and saves group + full-batch replay packs.
    """
    import hashlib
    import aio.m4.train as train_mod
    from aio.m4.rl import ReplayDivergenceError, offline_layer_replay_audit

    torch.set_num_threads(1)

    def _refuse_step(*_a, **_kw):
        raise AssertionError("AdamW.step must never be called after ReplayDivergenceError")

    monkeypatch.setattr(torch.optim.AdamW, "step", _refuse_step)
    orig_roll = train_mod.roll

    for tag, inject_val in (("finite", 0.25), ("nan", float("nan"))):
        def _faulty_roll(*a, _v=inject_val, **kw):
            ep = orig_roll(*a, **kw)
            ep["mu"][1, 4, 0] = ep["mu"][1, 4, 0] + _v
            return ep

        monkeypatch.setattr(train_mod, "roll", _faulty_roll)
        run_dir = tmp_path / f"diag_{tag}"
        args = parse_args(
            [
                "--out", str(run_dir),
                "--device", "cpu",
                "--size", "tiny",
                "--steps", "16",
                "--batch", "4",
                "--micro", "3",
                "--iters", "1",
                "--archive", "1",
                "--window", "64",
                "--shapes", "siso",
                "--groups", "2",
                "--eval-every", "0",
            ]
        )
        with pytest.raises(ReplayDivergenceError):
            train(args)

        diag_dir = run_dir / "diagnostics"
        jpath = diag_dir / "replay_divergence_step_00001.json"
        pol_path = diag_dir / "replay_divergence_step_00001_policy.pt"
        grp_path = diag_dir / "replay_divergence_step_00001_group.pt"
        bat_path = diag_dir / "replay_divergence_step_00001_batch.pt"
        assert jpath.is_file() and pol_path.is_file() and grp_path.is_file() and bat_path.is_file()

        # Strict JSON parse (no NaN/Infinity tokens allowed)
        payload = json.loads(jpath.read_text(encoding="utf-8"))
        assert payload["chunk_layout"] == "segment_major"
        assert payload["chunk_size"] == 3
        assert payload["source_hash"]
        assert payload["divergence"]["argmax_all"]["traj"] == 1
        assert payload["divergence"]["argmax_all"]["tick"] == 4
        assert payload["divergence"]["argmax_all"]["mv"] == 0
        if tag == "nan":
            assert payload["divergence"]["max_err_all"] is None
            assert payload["non_finite_fields"]["divergence.max_err_all"] == "NaN"
            assert payload["non_finite_fields"]["divergence.argmax_all.mu_roll"] == "NaN"
        else:
            assert payload["non_finite_fields"] == {}
            assert payload["divergence"]["max_err_all"] >= 0.24

        # Standalone verification of saved pre-update weights SHA-256 + full-batch replay pack
        pol_blob = torch.load(pol_path, map_location="cpu", weights_only=True)
        h = hashlib.sha256()
        for k_w in sorted(pol_blob["policy"].keys()):
            h.update(k_w.encode("utf-8"))
            h.update(pol_blob["policy"][k_w].contiguous().numpy().tobytes())
        assert h.hexdigest() == payload["pre_update_weight_sha256"] == pol_blob["pre_update_weight_sha256"]

        grp_blob = torch.load(grp_path, map_location="cpu", weights_only=True)
        assert grp_blob["mu_replay"] is not None
        bat_blob = torch.load(bat_path, map_location="cpu", weights_only=True)
        assert bat_blob["mu_replay"] is not None
        assert tuple(bat_blob["tape"].shape[:2]) == (8, 64 + 1 + 16)

        # Standalone fresh-policy offline audit on the saved original-shape batch tape
        fresh = DirectPolicy(M4Config(**pol_blob["config"])).eval()
        fresh.load_state_dict(pol_blob["policy"], strict=True)
        arch_b = bat_blob["archive_base"]
        ep_repro = dict(
            tape=bat_blob["tape"],
            spec=bat_blob["spec"],
            prior=bat_blob["prior"],
            dt=bat_blob["dt"],
            archive=None if arch_b is None else arch_b.repeat_interleave(int(bat_blob["groups"]), dim=0),
            mu=bat_blob["mu_replay"],
            ok=bat_blob["ok"],
            scores=bat_blob["scores"],
            groups=int(bat_blob["groups"]),
            noise_hold=int(bat_blob["noise_hold"]),
        )
        aud = offline_layer_replay_audit(fresh, ep_repro, micro=int(bat_blob["eff_micro"]), amp=False)
        assert aud["fp32_segment_major_micro_s_vs_roll"]["max_err_all"] < 1e-6


def test_545_run_dev_val_real_horizons_missing_baseline_and_sidecar_ledger(tmp_path: Path) -> None:
    """#545: run_dev_val records true pair_steps vs eval_steps horizons, rejects missing baselines, & writes sidecar ledgers."""
    import subprocess
    import sys

    from aio.m4.train import run_dev_val
    from hflash.bench.progress import compare_progress_ledgers, load_progress_ledger

    cfg = _tiny_cfg(window=32, archive=1)
    torch.manual_seed(11)
    net_a = DirectPolicy(cfg).eval()
    torch.manual_seed(22)
    net_b = DirectPolicy(cfg).eval()

    ref_cache: dict = {}
    led_dir = tmp_path / "progress_ledgers"
    out_a = run_dev_val(
        net_a,
        cfg,
        dev="cpu",
        eval_batch=2,
        eval_steps=48,
        amp=False,
        ref_cache=ref_cache,
        ledger_out_dir=led_dir,
        checkpoint_ref="step_000100",
        step=100,
    )
    out_b = run_dev_val(
        net_b,
        cfg,
        dev="cpu",
        eval_batch=2,
        eval_steps=48,
        amp=False,
        ref_cache=ref_cache,
        ledger_out_dir=led_dir,
        checkpoint_ref="step_000200",
        step=200,
    )

    p_a = led_dir / "step_000100.json"
    p_b = led_dir / "step_000200.json"
    assert p_a.is_file() and p_b.is_file()

    # Main summary stays compact (no per_unit) while pointing to the persisted sidecar ledger
    assert "per_unit" not in out_a["dev_progress"]
    assert out_a["dev_progress"]["ledger_file"] == "progress_ledgers/step_000100.json"
    assert out_a["dev_progress"]["contract_sha256"] == out_b["dev_progress"]["contract_sha256"]
    assert out_a["dev_progress"]["eligibility"]["complete"] is True
    assert out_a["dev_progress"]["eligibility"]["settlement_verified"] is True

    # Real per-task horizons (pair tasks capped at 40, full dev tasks at 48) and true permissions
    la = load_progress_ledger(p_a)
    pu_a = la["report"]["per_unit"]
    assert pu_a["single:single:u0"]["horizon"] == 48
    assert pu_a["single:single:u0"]["settled_steps"] == 48
    assert pu_a["pair_sign:recent:u0"]["horizon"] == 40
    assert pu_a["pair_sign:recent:u0"]["settled_steps"] == 40
    assert pu_a["pair_sign:recent:u0"]["permissions"] == "unpaired"

    # Independent 2nd Python subprocess reads ONLY the two ledger JSON files without re-running any policy
    in_proc = compare_progress_ledgers(la, load_progress_ledger(p_b), n_bootstrap=300)
    code = (
        "import json, sys; "
        "from hflash.bench.progress import load_progress_ledger, compare_progress_ledgers; "
        "print(json.dumps(compare_progress_ledgers(load_progress_ledger(sys.argv[1]), "
        "load_progress_ledger(sys.argv[2]), n_bootstrap=300)))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(p_a), str(p_b)],
        check=True,
        capture_output=True,
        text=True,
    )
    sub_cmp = json.loads(proc.stdout)
    assert sub_cmp["complete_pair"] is True
    assert sub_cmp["paired_available"] is True
    assert sub_cmp["delta_p"] == in_proc["delta_p"]
    assert sub_cmp["ci95"] == in_proc["ci95"]
    assert sub_cmp["new_disqualifying_count"] == in_proc["new_disqualifying_count"]
    assert sub_cmp["verdict"] == in_proc["verdict"]
    assert sub_cmp["promote"] == in_proc["promote"]

    # Missing baseline cost MUST mark incomplete & block eligibility (NEVER substitute candidate cost!)
    poisoned_cache = {
        k: {
            **v,
            "progress_base_costs": {
                uk: uv for uk, uv in v["progress_base_costs"].items() if uk != "single:single:u0"
            },
        }
        for k, v in ref_cache.items()
    }
    out_miss = run_dev_val(
        net_b,
        cfg,
        dev="cpu",
        eval_batch=2,
        eval_steps=48,
        amp=False,
        ref_cache=poisoned_cache,
    )
    dp_m = out_miss["dev_progress"]
    assert dp_m["full_score"] is None
    assert dp_m["eligibility"]["complete"] is False
    assert dp_m["eligibility"]["eligible"] is False
    assert "single:single:u0" in dp_m["eligibility"]["missing_baseline_units"]


def test_547_pairrig_parent_origins_permissions_row_permute_and_v2_remap() -> None:
    """#547: PairRig emits true physical parent origins & actual prior visibility; row permute is invariant; v2 remap works & unknown versions fail."""
    from dataclasses import replace

    from aio.m4.eval_envs import DEV_CASE_MAP, PairRig
    from aio.m4.rl import digest, roll
    from aio.m4.train import recompute_m4_dev_v2_ledger, run_dev_val
    from hflash.bench.progress import (
        ProgressBaselineSpec,
        ProgressObservation,
        compare_progress_ledgers,
        compare_progress_reports,
        score_progress_run,
    )

    torch.manual_seed(5)
    cfg = _tiny_cfg(window=32, archive=1)
    net = DirectPolicy(cfg).eval()
    b = 8
    d = run_dev_val(net, cfg, dev="cpu", eval_batch=b, eval_steps=48, amp=False)
    panel = ProgressBaselineSpec.from_dict(d["dev_progress_ledger"]["spec"])
    assert panel.version == "v3-b8-s48-ps40"

    # 1) Exact #547 generator-to-ledger physical draw audit
    for task in ("sign", "delay"):
        rigs = []
        for where in ("recent", "archive"):
            c = DEV_CASE_MAP[f"pair_{task}_{where}"]
            e = PairRig(cfg, n=b // 2, steps=40, seed=c.seed, task=task, where=where, view="right", device="cpu", lag_pair=c.lag_pair)
            rows = [u for u in panel.units if u.group == f"pair_{task}" and u.family == where]
            assert len(rows) == e.b == b
            key = torch.stack((e.gain.abs(), e.dt, e.target[:, 0]), 1)
            # Every twin pair shares physical draw AND shares ledger origin_id (4/4)
            assert int((key[::2] == key[1::2]).all(1).sum()) == b // 2
            assert sum(rows[k].origin_id == rows[k + 1].origin_id for k in range(0, b, 2)) == b // 2
            assert all(rows[k].origin_id == e.parent_ids[k] for k in range(b))
            assert all(rows[k].variant_name == e.variant_names[k] for k in range(b))
            # Permissions match actual prior visibility: sign -> unpaired (0 known), delay -> public (8 known)
            expected_perm = "public" if task == "delay" else "unpaired"
            assert int(e.prior[:, 0, 0, 2].sum()) == (b if task == "delay" else 0)
            assert all(u.permissions == expected_perm for u in rows)
            rigs.append((key, rows, c.seed))
        (x, xr, xs), (y, yr, ys) = rigs
        assert xs != ys
        assert int((x == y).all(1).sum()) == 0
        # Zero unrelated rows across recent & archive falsely share origin_id!
        assert sum(a.origin_id == b_.origin_id for a, b_ in zip(xr, yr)) == 0

    # 2) Exact #547 synthetic +0.0375P opposite-sign test MUST stay inconclusive/False on BOTH aligned & opposite!
    for align in (False, True):
        pa = []
        pb = []
        for u in panel.units:
            idx = int(u.unit_id.rsplit("u", 1)[1])
            shift = 0.0
            if u.group == "pair_sign":
                high = (idx // 2) % 2 == 0
                if u.family == "archive" and not align:
                    high = not high
                shift = 2.5 if high else -1.5
            x = u.base_cost
            pa.append(ProgressObservation(u.unit_id, x, settled_steps=u.horizon, executed_steps=u.horizon))
            pb.append(
                ProgressObservation(
                    u.unit_id,
                    (x + u.epsilon) * math.exp(-shift / 100.0) - u.epsilon if shift else x,
                    settled_steps=u.horizon,
                    executed_steps=u.horizon,
                )
            )
        q = compare_progress_reports(
            panel,
            score_progress_run(panel, pa, candidate_name="A"),
            score_progress_run(panel, pb, candidate_name="B"),
        )
        assert abs(q["delta_p"] - 0.0375) < 1e-4
        assert abs(q["ci95"]["ci_lo"] - (-0.075)) < 1e-4
        assert abs(q["ci95"]["ci_hi"] - 0.15) < 1e-4
        assert q["verdict"] == "inconclusive" and q["promote"] is False

    # 3) PairRig.permute_rows moves physical tensors AND parent_ids/variant_names/unit_permissions in lockstep!
    c_sr = DEV_CASE_MAP["pair_sign_recent"]
    e0 = PairRig(cfg, n=4, steps=24, seed=c_sr.seed, task="sign", where="recent", view="right", device="cpu")
    e1 = PairRig(cfg, n=4, steps=24, seed=c_sr.seed, task="sign", where="recent", view="right", device="cpu")
    perm = [5, 4, 1, 0, 7, 6, 3, 2]
    e1.permute_rows(perm)
    assert [e0.parent_ids[i] for i in perm] == list(e1.parent_ids)
    assert [e0.variant_names[i] for i in perm] == list(e1.variant_names)
    assert [e0.unit_permissions[i] for i in perm] == list(e1.unit_permissions)
    j0 = digest(roll(net, e0, 24, 1, c_sr.seed + 1, 0.0))["J"].tolist()
    j1 = digest(roll(net, e1, 24, 1, c_sr.seed + 1, 0.0))["J"].tolist()
    for pos, src_idx in enumerate(perm):
        assert abs(j1[pos] - j0[src_idx]) < 1e-5

    # 4) Confirmed v2 ledger offline remap reproduces exact v3 origins & permissions; unknown version is refused!
    v2_units = tuple(
        replace(
            u,
            origin_id=f"{u.group}:u{u.unit_id.rsplit('u', 1)[1]}" if u.group.startswith("pair_") else u.origin_id,
            permissions="unpaired" if u.group.startswith("pair_") else u.permissions,
            variant_name="",
        )
        for u in panel.units
    )
    v2_spec = replace(panel, version="v2-b8-s48-ps40", units=v2_units)
    v2_obs = [
        ProgressObservation(
            u.unit_id,
            d["dev_progress_ledger"]["report"]["per_unit"][u.unit_id]["cost"],
            travel=d["dev_progress_ledger"]["report"]["per_unit"][u.unit_id]["travel"],
            drift=d["dev_progress_ledger"]["report"]["per_unit"][u.unit_id]["drift"],
            executed_steps=u.horizon,
            settled_steps=u.horizon,
        )
        for u in v2_spec.units
    ]
    from hflash.bench.progress import build_progress_ledger

    v2_ledger = build_progress_ledger(
        v2_spec, score_progress_run(v2_spec, v2_obs, candidate_name="v2_old", require_settled_steps=True), checkpoint_ref="old", step=10
    )
    remapped = recompute_m4_dev_v2_ledger(v2_ledger)
    rem_spec = ProgressBaselineSpec.from_dict(remapped["spec"])
    assert rem_spec.version == "v3-b8-s48-ps40-remapped"
    assert [(u.unit_id, u.origin_id, u.permissions, u.variant_name) for u in rem_spec.units] == [
        (u.unit_id, u.origin_id, u.permissions, u.variant_name) for u in panel.units
    ]
    # Unknown generator version MUST raise ValueError instead of silently rewriting
    unknown_ledger = {**v2_ledger, "spec": {**v2_ledger["spec"], "version": "v99-unknown"}}
    with pytest.raises(ValueError, match="confirmed 'm4_dev_val' v2-\\*"):
        recompute_m4_dev_v2_ledger(unknown_ledger)


def test_v45_control_pure_profile_and_env_prefetcher(tmp_path: Path) -> None:
    """Pure control optimizer profile `v45_control` must make Hflash native (14-family linear MIMO +
    ALL 34 split='train' mechanistic ODE/DAE plants) the primary backbone (>=65%), exclude
    econ_dispatch / econ_pricing and commercial strict_delivery work_order modes, cap large-state
    ODE/DAE plants cleanly in `effective_batch_micro`, and train cleanly with `--env-workers 2`."""
    from aio.m4.arena import sample_ticket
    from aio.m4.hflash_arena import HFLASH_TRAIN_MECH_PLANTS
    from aio.m4.train import effective_batch_micro

    fam_counts: dict[str, int] = {}
    mech_seen: set[str] = set()
    lin_shapes_seen: set[tuple[int, int]] = set()
    n_sample = 1200
    for step in range(1, n_sample + 1):
        desc, _ = sample_ticket(871, step, 12000, shapes_mode="mixed", mix_profile="v45_control", fixed=False)
        fam = str(desc.get("family"))
        fam_counts[fam] = fam_counts.get(fam, 0) + 1
        if fam == "hflash_mech":
            mech_seen.add(str(desc["plant_name"]))
        elif fam == "hflash_linear":
            lin_shapes_seen.add((int(desc["c"]), int(desc["m"])))
        assert desc.get("regime") != "econ_dispatch"
        assert not bool(desc.get("econ_pricing", False))
        assert desc.get("work_order") != "strict_delivery"
        assert desc.get("work_order") != "mixed"

    hflash_share = (fam_counts.get("hflash_linear", 0) + fam_counts.get("hflash_mech", 0)) / float(n_sample)
    assert hflash_share >= 0.68, f"Expected Hflash native >=68% in v45_control, got {hflash_share:.3f}: {fam_counts}"
    assert mech_seen == set(HFLASH_TRAIN_MECH_PLANTS), f"Missing train mech plants: {set(HFLASH_TRAIN_MECH_PLANTS) - mech_seen}"
    assert (1, 1) in lin_shapes_seen and (48, 20) in lin_shapes_seen

    # Large-state ODE (`nx>=40`) and DAE (`ph`) mechanistic plants cap batch cleanly (`amm`/`heater` <= 32 for CPU warmup,
    # others <= `max_batch_24`), while preserving full GPU micro occupancy on small-channel high-nx plants.
    a_g4 = parse_args(["--batch", "128", "--micro", "512", "--max-batch-16", "96", "--max-micro-16", "256", "--max-batch-24", "64", "--max-micro-24", "128"])
    for heavy_p in ("column", "multidelay_col", "rsr", "ph"):
        b_h, m_h = effective_batch_micro(a_g4, {"family": "hflash_mech", "plant_name": heavy_p, "c": 4, "m": 3})
        assert b_h == 64 and m_h == 256, f"Expected (64, 256) for heavy {heavy_p}, got ({b_h}, {m_h})"
    for ultra_heavy_p in ("amm", "heater"):
        b_u, m_u = effective_batch_micro(a_g4, {"family": "hflash_mech", "plant_name": ultra_heavy_p, "c": 4, "m": 3})
        assert b_u == 32 and m_u == 128, f"Expected (32, 128) for ultra-heavy {ultra_heavy_p}, got ({b_u}, {m_u})"
    b_light, _ = effective_batch_micro(a_g4, {"family": "hflash_mech", "plant_name": "qtank", "c": 4, "m": 2})
    assert b_light == 128

    # Clean layered benchmark facade sanity
    import aio.m4.issue_probes as ip
    import aio.m4.release_bench as rb

    assert len(rb.CORE_RELEASE_GATES) >= 7 and len(ip.ISSUE_PROBE_REGISTRY) >= 9

    out_dir = tmp_path / "prefetch_v45_control"
    res = train(
        parse_args(
            [
                "--out",
                str(out_dir),
                "--size",
                "tiny",
                "--window",
                "16",
                "--patch",
                "8",
                "--refresh",
                "8",
                "--fast",
                "3",
                "--archive",
                "1",
                "--steps",
                "16",
                "--groups",
                "2",
                "--batch",
                "2",
                "--micro",
                "4",
                "--iters",
                "6",
                "--seed",
                "871",
                "--mix-profile",
                "v45_control",
                "--shapes",
                "mixed",
                "--shared",
                "--eval-every",
                "0",
                "--save",
                "6",
                "--log",
                "6",
                "--env-workers",
                "2",
                "--env-prefetch",
                "4",
                "--device",
                "cpu",
            ]
        )
    )
    assert res["step"] == 6
    assert (out_dir / "last.pt").is_file() and (out_dir / "metrics.jsonl").is_file()
    rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 6
    assert all(math.isfinite(r["loss"]) and r["replay_error"] < 1e-4 for r in rows)



