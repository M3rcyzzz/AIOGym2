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

    # Confirm digest returns all 11 finite metrics with exact shape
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
    assert len(d) == 11
    assert torch.allclose(d["max_viol"], torch.tensor([0.0, 0.9, 0.0, 0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(d["max_viol_dur"], torch.tensor([0.0, 4.0, 3.0, 0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(d["recovery_steps"], torch.tensor([0.0, 5.0, 3.0, 16.0, 10.0], dtype=torch.float64))
    assert torch.allclose(d["econ_cost"], torch.tensor([1.5, 7.5, 0.0, 0.0, 0.0], dtype=torch.float64))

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
