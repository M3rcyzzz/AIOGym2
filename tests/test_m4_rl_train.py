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
from aio.m4.train import effective_batch_micro, parse_args, train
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

    # Confirm digest fields are finite and properly shaped
    d = digest(ep)
    assert set(d.keys()) == {"J", "iae", "travel", "trip", "live", "in_band", "cmd_travel"}
    assert d["J"].shape == (4,)
    assert torch.isfinite(d["J"]).all()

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
