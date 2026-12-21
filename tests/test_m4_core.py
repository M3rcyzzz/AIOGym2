"""Comprehensive unit and integration tests for AIO M.4 (`core`, `handoff`, `hflash_controller`)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from aio.m4 import (
    AIO,
    AIOM4PublicController,
    Channel,
    DirectPolicy,
    Event,
    F_REC,
    F_SPEC,
    M4Config,
    SIZES,
    SignalRecord,
    SignalState,
    decode,
    fast_inputs,
    load_m4_actor,
    model_name,
    model_size,
)
from aio.m4.handoff import asof, bounded, first_actions, manifest
from hflash.bench.audit import _build_audit_linear_batch, _contains_forbidden_ref
from hflash.bench.plugin import build_controller
from hflash.bench.runner import PublicController, PublicRunner
from hflash.core.step import observe, reset
from hflash.core.types import ProcessBatch
from hflash.protocol.obs import (
    PublicSpec,
    apply_permutation,
    apply_unpaired,
    build_obs,
    unpermute_action,
)


# ---------------------------------------------------------------------------
# 1. Core architecture, parameter counts, naming, checkpointing
# ---------------------------------------------------------------------------
def test_exact_param_counts_and_model_names() -> None:
    expected = {
        "tiny": (96_721, "AIO M.4.97K.DirectRL"),
        "pilot": (1_022_081, "AIO M.4.1M.DirectRL"),
        "small": (4_994_305, "AIO M.4.5M.DirectRL"),
        "base": (19_608_001, "AIO M.4.20M.DirectRL"),
        "large": (59_405_953, "AIO M.4.59M.DirectRL"),
        "xl": (154_685_825, "AIO M.4.155M.DirectRL"),
    }
    assert tuple(SIZES) == tuple(expected)
    for size, (exp_n, exp_name) in expected.items():
        cfg = M4Config(size=size, window=128)
        assert model_size(cfg) == exp_n
        assert model_name(cfg) == exp_name

    # Real instantiation parity on tiny & pilot (meta == materialized)
    for size in ("tiny", "pilot"):
        cfg = M4Config(size=size, window=128)
        net = DirectPolicy(cfg)
        assert model_size(net) == model_size(cfg)
        assert model_name(net) == model_name(cfg)


def test_v42_r_dim_scaling_param_counts_and_model_names() -> None:
    """`r_dim=256` scales edge/readout capacity cleanly for 20M Base, 60M Large, 155M XL."""
    expected_r256 = {
        "base": (20_225_985, "AIO M.4.20M.DirectRL"),
        "large": (60_048_513, "AIO M.4.60M.DirectRL"),
        "xl": (155_361_153, "AIO M.4.155M.DirectRL"),
    }
    for size, (exp_n, exp_name) in expected_r256.items():
        cfg = M4Config(size=size, window=128, r_dim=256)
        assert cfg.effective_r == 256
        assert model_size(cfg) == exp_n
        assert model_name(cfg) == exp_name
        # grad_ckpt never alters parameter count or model name
        cfg_gc = M4Config(size=size, window=128, r_dim=256, grad_ckpt=True)
        assert model_size(cfg_gc) == exp_n
        assert model_name(cfg_gc) == exp_name

    # Materialized parity for custom r_dim on tiny
    cfg_custom = M4Config(size="tiny", window=32, r_dim=64)
    net_custom = DirectPolicy(cfg_custom)
    assert net_custom.r == 64
    assert model_size(net_custom) == model_size(cfg_custom)
    assert model_name(net_custom) == model_name(cfg_custom)


def test_config_validation_and_serialization() -> None:
    cfg = M4Config(size="tiny", window=32, patch=8, refresh=4, fast=5, deadband=0.12, archive=3)
    d = cfg.to_dict()
    assert M4Config.from_dict(d) == cfg
    assert M4Config.from_dict(cfg) == cfg
    assert cfg.r_dim is None and cfg.grad_ckpt is False

    # v4.2 fields round-trip
    cfg42 = M4Config(
        size="base", window=128, patch=8, refresh=8, fast=5, deadband=0.10, archive=4, r_dim=256, grad_ckpt=True
    )
    assert M4Config.from_dict(cfg42.to_dict()) == cfg42

    # 100% v4.0 dict backward compatibility (missing r_dim & grad_ckpt)
    v40_dict = {
        "size": "pilot",
        "window": 128,
        "patch": 8,
        "refresh": 8,
        "fast": 5,
        "deadband": 0.10,
        "archive": 1,
    }
    cfg_v40 = M4Config.from_dict(v40_dict)
    assert cfg_v40 == M4Config(size="pilot", window=128, r_dim=None, grad_ckpt=False)
    assert cfg_v40.effective_r == 128
    assert model_name(cfg_v40) == "AIO M.4.1M.DirectRL"

    with pytest.raises(ValueError):
        M4Config(size="nonexistent")
    with pytest.raises(ValueError):
        M4Config(window=12, patch=4)  # window < 16
    with pytest.raises(ValueError):
        M4Config(window=30, patch=8)  # not divisible
    with pytest.raises(ValueError):
        M4Config(window=16, fast=20)  # fast > window
    with pytest.raises(ValueError):
        M4Config(deadband=0.85)  # deadband >= 0.8
    with pytest.raises(ValueError):
        M4Config(archive=-1)
    with pytest.raises(ValueError):
        M4Config(r_dim=0)
    with pytest.raises(ValueError):
        M4Config(r_dim=-16)
    with pytest.raises(ValueError):
        M4Config(r_dim=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        M4Config(grad_ckpt=1)  # type: ignore[arg-type]


def test_load_m4_actor_variants(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=4, fast=5, deadband=0.1, archive=1)
    net = DirectPolicy(cfg).eval()

    # Standard actor.pt / best.pt / last.pt format
    for fname in ("actor.pt", "best.pt", "last.pt"):
        p = tmp_path / fname
        payload = {"config": cfg.to_dict(), "policy": net.state_dict(), "step": 10}
        if fname == "last.pt":
            payload["extra"] = 123
        torch.save(payload, p)
        loaded = load_m4_actor(p, device="cpu")
        assert loaded.cfg == cfg
        assert not loaded.training
        for k, v in net.state_dict().items():
            assert torch.equal(loaded.state_dict()[k], v)

    # Legacy v4.0 checkpoint dict (only the 7 original config keys, no r_dim/grad_ckpt)
    v40_only_cfg = {
        "size": cfg.size,
        "window": cfg.window,
        "patch": cfg.patch,
        "refresh": cfg.refresh,
        "fast": cfg.fast,
        "deadband": cfg.deadband,
        "archive": cfg.archive,
    }
    p_v40 = tmp_path / "legacy_v40_actor.pt"
    torch.save({"config": v40_only_cfg, "policy": net.state_dict(), "step": 500}, p_v40)
    loaded_v40 = load_m4_actor(p_v40, device="cpu")
    assert loaded_v40.cfg == cfg
    assert loaded_v40.cfg.r_dim is None and loaded_v40.cfg.grad_ckpt is False
    for k, v in net.state_dict().items():
        assert torch.equal(loaded_v40.state_dict()[k], v)

    # v4.2 checkpoint with explicit r_dim + grad_ckpt loads cleanly in eval mode
    cfg_v42 = M4Config(size="tiny", window=16, patch=8, refresh=4, fast=5, deadband=0.1, archive=2, r_dim=64, grad_ckpt=True)
    net_v42 = DirectPolicy(cfg_v42).eval()
    p_v42 = tmp_path / "v42_actor.pt"
    torch.save({"config": cfg_v42.to_dict(), "policy": net_v42.state_dict(), "step": 20}, p_v42)
    loaded_v42 = load_m4_actor(p_v42, device="cpu")
    assert loaded_v42.cfg == cfg_v42
    assert loaded_v42.r == 64 and not loaded_v42.training
    for k, v in net_v42.state_dict().items():
        assert torch.equal(loaded_v42.state_dict()[k], v)

    # Compiled checkpoint with `_orig_mod.` prefix
    p_comp = tmp_path / "compiled_best.pt"
    compiled_sd = {f"_orig_mod.{k}": v for k, v in net.state_dict().items()}
    torch.save({"config": cfg.to_dict(), "policy": compiled_sd}, p_comp)
    loaded_c = load_m4_actor(p_comp, device="cpu")
    for k, v in net.state_dict().items():
        assert torch.equal(loaded_c.state_dict()[k], v)


@pytest.mark.parametrize("k_arc", [0, 1, 2, 4])
def test_grad_ckpt_forward_and_backward_parity(k_arc: int) -> None:
    """`grad_ckpt=True` matches `grad_ckpt=False` bit-for-bit on forward and `< 1e-5` on FP32 gradients."""
    torch.manual_seed(314 + k_arc)
    cfg_off = M4Config(size="tiny", window=16, patch=8, refresh=4, fast=5, deadband=0.1, archive=k_arc, r_dim=64, grad_ckpt=False)
    cfg_on = M4Config(size="tiny", window=16, patch=8, refresh=4, fast=5, deadband=0.1, archive=k_arc, r_dim=64, grad_ckpt=True)
    net_off = DirectPolicy(cfg_off).train()
    net_on = DirectPolicy(cfg_on).train()
    net_on.load_state_dict(net_off.state_dict(), strict=True)

    b, c, m, s_ticks = 2, 4, 3, 4
    hist, spec, prior, dt, arc = _make_random_m4_inputs(cfg_off, b, c, m, k_arc, seed=512 + k_arc)
    fast_seq = torch.stack(
        [fast_inputs(hist[:, -cfg_off.fast - 1 :], spec, c) for _ in range(s_ticks)], dim=1
    )

    mu_off = net_off(hist, dt, prior, fast_seq, arc)
    mu_on = net_on(hist, dt, prior, fast_seq, arc)
    fwd_err = float((mu_off - mu_on).abs().max().item())
    assert fwd_err < 1e-6, f"K={k_arc}: grad_ckpt forward mismatch {fwd_err:.2e}"

    # Non-trivial weighted loss to exercise every parameter gradient (including recall/recent/edge/blocks)
    w_loss = torch.randn_like(mu_off)
    (mu_off * w_loss).sum().backward()
    (mu_on * w_loss).sum().backward()

    g_off = torch.cat([p.grad.detach().float().flatten() for p in net_off.parameters() if p.grad is not None])
    g_on = torch.cat([p.grad.detach().float().flatten() for p in net_on.parameters() if p.grad is not None])
    assert g_off.shape == g_on.shape
    rel_err = float((g_off - g_on).norm() / g_off.norm().clamp_min(1e-12))
    assert rel_err < 1e-5, f"K={k_arc}: grad_ckpt backward rel_err={rel_err:.2e}"


# ---------------------------------------------------------------------------
# 2. Decode deadband & saturation
# ---------------------------------------------------------------------------
def test_decode_deadband_symmetry_and_saturation() -> None:
    d = 0.15
    # Inside deadband: |tanh(z)| <= d -> exact 0.0
    z_edge = float(np.arctanh(d))
    inside = torch.tensor([-z_edge * 0.999, -0.05, 0.0, 0.05, z_edge * 0.999], dtype=torch.float64)
    out_in = decode(inside, d)
    assert torch.equal(out_in, torch.zeros_like(inside))

    # Outside deadband: strictly nonzero, bounded in [-1, 1], odd symmetric
    z_out = torch.tensor([-100.0, -2.5, -0.8, 0.8, 2.5, 100.0], dtype=torch.float64)
    a = decode(z_out, d)
    assert float(a[0]) == pytest.approx(-1.0, abs=1e-12)
    assert float(a[-1]) == pytest.approx(1.0, abs=1e-12)
    assert torch.allclose(decode(-z_out, d), -a, atol=1e-12)
    assert float(a[3]) > 0.0 and float(a[4]) > float(a[3])

    # Deadband = 0 collapses exactly to tanh
    z_any = torch.linspace(-3.0, 3.0, 17)
    assert torch.allclose(decode(z_any, 0.0), z_any.tanh(), atol=1e-7)


# ---------------------------------------------------------------------------
# 3. Causal fast_inputs, permutation equivariance, multi-archive K=1 & K=3
# ---------------------------------------------------------------------------
def _make_random_m4_inputs(
    cfg: M4Config,
    b: int,
    c: int,
    m: int,
    k_arc: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    gen = torch.Generator().manual_seed(seed)
    w = cfg.window
    n = c + m
    hist = torch.randn(b, w + 1, n, F_REC, generator=gen)
    hist[..., 1] = (torch.rand(b, w + 1, n, generator=gen) > 0.1).float()
    hist[..., 2] = torch.rand(b, w + 1, n, generator=gen) * 20.0
    spec = torch.randn(b, n, F_SPEC, generator=gen)
    choices = torch.tensor([[1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    idx = torch.randint(0, 4, (b, c, m), generator=gen)
    prior = choices[idx]
    dt = torch.exp(torch.rand(b, generator=gen) * 3.0)
    arc = None
    if k_arc > 0:
        arc = torch.randn(b, k_arc, w + 1, n, F_REC, generator=gen)
        arc[..., 1] = (torch.rand(b, k_arc, w + 1, n, generator=gen) > 0.1).float()
        arc[..., 2] = torch.rand(b, k_arc, w + 1, n, generator=gen) * 20.0
    return hist, spec, prior, dt, arc


def test_fast_inputs_causality_and_validity_mask() -> None:
    torch.manual_seed(13)
    b, f_len, c, m = 2, 5, 3, 2
    hist = torch.randn(b, f_len + 1, c + m, F_REC)
    hist[..., 1] = 1.0
    hist[..., 2] = hist[..., 2].abs()
    spec = torch.randn(b, c + m, F_SPEC)

    out0 = fast_inputs(hist, spec, c)
    assert out0.shape == (b, c + m, f_len * (F_REC + 1) + F_SPEC)
    assert float(out0.abs().max()) <= 16.0

    # Zeroing validity on predecessor tick zeros diff on tick 1 without altering later ticks
    hist_bad = hist.clone()
    hist_bad[:, 0, 0, 1] = 0.0
    out_bad = fast_inputs(hist_bad, spec, c)
    # First tick's diff feature for channel 0 is at index 1 in the flattened fast suffix
    assert float(out_bad[0, 0, 1]) == 0.0
    # Ticks 2..f_len for channel 0 are unaffected by tick 0 validity
    assert torch.equal(out_bad[:, 0, (F_REC + 1) :], out0[:, 0, (F_REC + 1) :])

    # Verify CV tracking error = ref - val and MV slot 3 = prev_req
    last_cv = out0[:, :c, -F_SPEC - (F_REC + 1) : -F_SPEC]
    expected_err = (hist[:, -1, :c, 3] - hist[:, -1, :c, 0]).clamp(-16.0, 16.0)
    assert torch.allclose(last_cv[..., 2], expected_err, atol=1e-6)
    last_mv = out0[:, c:, -F_SPEC - (F_REC + 1) : -F_SPEC]
    assert torch.allclose(last_mv[..., 2], hist[:, -1, c:, 3].clamp(-16.0, 16.0), atol=1e-6)


@pytest.mark.parametrize("k_arc", [0, 1, 2, 3, 4])
def test_direct_policy_permutation_equivariance_and_multi_archive(k_arc: int) -> None:
    torch.manual_seed(101 + k_arc)
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=4, fast=5, deadband=0.1, archive=max(k_arc, 0))
    net = DirectPolicy(cfg).eval()
    b, c, m, s_ticks = 2, 4, 3, 4
    hist, spec, prior, dt, arc = _make_random_m4_inputs(cfg, b, c, m, k_arc, seed=202 + k_arc)

    fast_seq = torch.stack(
        [fast_inputs(hist[:, -cfg.fast - 1 :], spec, c) for _ in range(s_ticks)], dim=1
    )

    with torch.no_grad():
        if arc is not None:
            ae = net.archive_edges(arc, dt, prior)
            assert ae is not None
            assert ae.shape == (b, k_arc, c, m, net.r)
        mu1 = net(hist, dt, prior, fast_seq, arc)
        mu2 = net(hist, dt, prior, fast_seq, arc)
    assert mu1.shape == (b, s_ticks, m)
    assert torch.equal(mu1, mu2)
    assert float(mu1.abs().max()) < 2.5

    # Multi-archive K=3 chunk-order invariance (softmax over K is symmetric)
    if k_arc == 3 and arc is not None:
        arc_rev = arc.flip(1)
        with torch.no_grad():
            mu_rev = net(hist, dt, prior, fast_seq, arc_rev)
        assert torch.allclose(mu1, mu_rev, atol=1e-5)

    # Strict S_C x S_M permutation equivariance
    pc = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    pm = torch.tensor([1, 2, 0], dtype=torch.long)
    ch_perm = torch.cat((pc, c + pm), dim=0)

    hist_p = hist.index_select(2, ch_perm)
    spec_p = spec.index_select(1, ch_perm)
    prior_p = prior.index_select(1, pc).index_select(2, pm)
    arc_p = arc.index_select(3, ch_perm) if arc is not None else None
    fast_p = torch.stack(
        [fast_inputs(hist_p[:, -cfg.fast - 1 :], spec_p, c) for _ in range(s_ticks)], dim=1
    )

    with torch.no_grad():
        mu_p = net(hist_p, dt, prior_p, fast_p, arc_p)
    mu_unperm = unpermute_action(mu_p, pm)
    max_err = float((mu1 - mu_unperm).abs().max().item())
    assert max_err < 1e-5, f"S_C x S_M equivariance error {max_err:.2e} >= 1e-5 (K={k_arc})"

    # Empty archive K=0 edge case returns None cleanly
    empty_arc = torch.zeros(b, 0, cfg.window + 1, c + m, F_REC)
    assert net.archive_edges(empty_arc, dt, prior) is None


# ---------------------------------------------------------------------------
# 4. Offline handoff (`asof`, `bounded`, `first_actions`, `AIO` facade)
# ---------------------------------------------------------------------------
def _make_site_manifest() -> dict:
    return {
        "revision": "rev-2026-12-19",
        "dt": 10.0,
        "fields": [
            {
                "name": "TI101",
                "units": "degC",
                "role": "cv",
                "lo": 80.0,
                "hi": 120.0,
                "seconds_stale": 25.0,
                "center": 100.0,
                "half": 20.0,
                "step": 1.0,
                "weight": 1.0,
            },
            {
                "name": "FV101",
                "units": "pct",
                "role": "direct",
                "lo": 0.0,
                "hi": 100.0,
                "seconds_stale": 25.0,
                "center": 50.0,
                "half": 50.0,
                "step": 5.0,
                "weight": 1.0,
                "quantum": 0.5,
            },
        ],
        "edges": [[[1.0, 1.0, 1.0]]],
    }


def _make_healthy_events(n_ticks: int, dt: float = 10.0, start: float = 0.0) -> list[Event]:
    evs: list[Event] = []
    for k in range(n_ticks):
        t = start + k * dt
        pv = 100.0 + 2.0 * np.sin(0.2 * k)
        q = 50.0 + 0.5 * ((k % 5) - 2)
        evs.extend(
            [
                Event("TI101", "pv", t, t, float(pv), True),
                Event("TI101", "ref", t, t, 102.0, True),
                Event("FV101", "accepted", t, t, float(q), True),
                Event("FV101", "actual", t, t, float(q), True),
                Event("FV101", "requested_fraction", t, t, 0.0, True),
                Event("FV101", "authority", t, t, 1.0, True),
                Event("FV101", "ack", t, t, 1.0, True),
            ]
        )
    return evs


def test_handoff_asof_late_arrival_no_backfill_and_bounded() -> None:
    site = _make_site_manifest()
    fields, nc, dt, _, _ = manifest(site)
    assert nc == 1 and dt == 10.0

    # Base events for ticks 0..4 (t = 0, 10, 20, 30, 40)
    evs = _make_healthy_events(5, dt=10.0, start=0.0)
    # Late lab reading sampled at t=10 but arriving at t=35 -> MUST NOT backfill t=10/20/30
    # and MUST NOT overwrite newer sample (sample=30 already recorded at t=30)!
    evs_late = list(evs) + [Event("TI101", "pv", sample=10.0, arrival=35.0, v=115.0, good=True)]
    z_base, g_base = asof(site, evs, 0.0, 5)
    z_late, g_late = asof(site, evs_late, 0.0, 5)
    assert torch.equal(z_base, z_late)
    assert g_base == g_late == [[] for _ in range(5)]

    # Delayed arrival of a NEW sample (sample=25, arrival=35) must only appear at t>=40, NEVER earlier
    evs_only_early = [e for e in evs if not (e.tag == "TI101" and e.kind == "pv" and e.sample >= 20.0)]
    evs_delayed = list(evs_only_early) + [Event("TI101", "pv", sample=25.0, arrival=35.0, v=110.0, good=True)]
    z_no, _ = asof(site, evs_only_early, 0.0, 5)
    z_del, _ = asof(site, evs_delayed, 0.0, 5)
    # Ticks 0..3 (t=0,10,20,30) are strictly before arrival=35 -> bit-identical!
    assert torch.equal(z_no[:4], z_del[:4])
    # Tick 4 (t=40 >= arrival=35) observes the delayed sample 110.0 -> norm (110-100)/20 = 0.5
    assert float(z_del[4, 0, 0]) == pytest.approx(0.5, abs=1e-6)

    # Invalid clocks rejected
    with pytest.raises(ValueError):
        asof(site, [Event("TI101", "pv", sample=20.0, arrival=10.0, v=100.0)], 0.0, 2)

    # bounded() quantization & safety rejections
    mv_ch = fields[1]
    assert bounded(mv_ch, 50.0, 0.5) == pytest.approx(52.5, abs=1e-9)
    assert bounded(mv_ch, 50.123, 0.5) is None  # off-grid q
    assert bounded(mv_ch, 50.0, 1.5) is None    # |a| > 1
    assert bounded(mv_ch, 105.0, 0.0) is None   # out of bounds q
    assert bounded(mv_ch, float("nan"), 0.0) is None


def test_handoff_first_actions_gates_and_aio_facade(tmp_path: Path) -> None:
    torch.manual_seed(55)
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=4, fast=5, deadband=0.1, archive=1)
    net = DirectPolicy(cfg).eval()
    ckpt = tmp_path / "actor.pt"
    torch.save({"config": cfg.to_dict(), "policy": net.state_dict(), "step": 1}, ckpt)

    site = _make_site_manifest()
    n_ticks = 2 * cfg.window + 1  # 33 ticks (archive + current window)
    evs = _make_healthy_events(n_ticks, dt=10.0, start=0.0)
    z, gates = asof(site, evs, 0.0, n_ticks)
    assert gates[-1] == []

    # 1. Valid history -> SHADOW
    res_ok = first_actions(net, site, z[None], [gates[-1]])[0]
    assert res_ok["status"] == "SHADOW"
    assert len(res_ok["fraction"]) == 1 and -1.0 <= res_ok["fraction"][0] <= 1.0
    assert 0.0 <= res_ok["candidate"][0] <= 100.0

    # 2. Stale CV / revoked authority / unconfirmed ack -> NO_ACTION
    evs_revoked = list(evs) + [Event("FV101", "authority", 320.0, 320.0, 0.0, True)]
    z_rev, g_rev = asof(site, evs_revoked, 0.0, n_ticks)
    res_rev = first_actions(net, site, z_rev[None], [g_rev[-1]])[0]
    assert res_rev["status"] == "NO_ACTION"
    assert "FV101:command" in res_rev["reason"] and "FV101:unconfirmed" in res_rev["reason"]

    evs_unack = list(evs) + [Event("FV101", "ack", 320.0, 320.0, 0.0, True)]
    z_unack, g_unack = asof(site, evs_unack, 0.0, n_ticks)
    res_unack = first_actions(net, site, z_unack[None], [g_unack[-1]])[0]
    assert res_unack["status"] == "NO_ACTION"
    assert "FV101:unconfirmed" in res_unack["reason"]

    evs_stale = [e for e in evs if not (e.tag == "TI101" and e.kind == "pv" and e.sample >= 290.0)]
    z_stale, g_stale = asof(site, evs_stale, 0.0, n_ticks)
    res_stale = first_actions(net, site, z_stale[None], [g_stale[-1]])[0]
    assert res_stale["status"] == "NO_ACTION"
    assert "TI101:pv_ref" in res_stale["reason"] and "invalid CV" in res_stale["reason"]

    # 3. High-level AIO facade: load -> initialize -> act
    aio = AIO.load(ckpt, device="cpu")
    with pytest.raises(RuntimeError):
        aio.act(None)

    aio.initialize(site, evs, start=0.0, n_ticks=n_ticks)
    assert aio.has_archive is True
    # First-action probe right after initialize matches first_actions() bit-for-bit!
    probe = aio.act(None)
    assert probe == res_ok

    # Streaming ticks: slow context refreshes every cfg.refresh=4 ticks, archive stays cached
    arc_ref = aio._archive_edges
    ctx_after_tick0 = aio._ctx
    for step_idx in range(1, 7):
        t_now = 320.0 + step_idx * 10.0
        new_evs = [
            Event("TI101", "pv", t_now, t_now, 101.0 + 0.1 * step_idx, True),
            Event("TI101", "ref", t_now, t_now, 102.0, True),
            Event("FV101", "accepted", t_now, t_now, 50.0, True),
            Event("FV101", "actual", t_now, t_now, 50.0, True),
            Event("FV101", "authority", t_now, t_now, 1.0, True),
            Event("FV101", "ack", t_now, t_now, 1.0, True),
            # Future event (arrival > t_now) MUST be ignored!
            Event("FV101", "authority", t_now, t_now + 5.0, 0.0, True),
        ]
        out = aio.act(new_evs, now_s=t_now)
        assert out["status"] == "SHADOW"
        assert aio._archive_edges is arc_ref
        if step_idx < cfg.refresh:
            assert aio._ctx is ctx_after_tick0
        elif step_idx == cfg.refresh:
            assert aio._ctx is not ctx_after_tick0

    # Revoke authority mid-stream -> immediate NO_ACTION
    t_rev = 390.0
    out_rev = aio.act([Event("FV101", "authority", t_rev, t_rev, 0.0, True)], now_s=t_rev)
    assert out_rev["status"] == "NO_ACTION"
    assert "FV101:command" in out_rev["reason"]

    # Non-monotonic (backward) timestamp rejected cleanly without mutating tick or cached decision
    tick_before_back = aio.tick
    last_before_back = aio.last_decision()
    out_back = aio.act([], now_s=380.0)
    assert out_back == {"status": "NO_ACTION", "reason": ["clock:backward"]}
    assert aio.tick == tick_before_back
    assert aio.last_decision() == last_before_back

    # Alternate initialize(channels=..., edges=..., dt=..., history=tensor) clears prior context
    fields, _, dt_f, _, prior = manifest(site)
    aio.initialize(channels=fields, edges=prior.tolist(), dt=dt_f, history=z)
    assert aio.tick == 0
    assert aio._ctx is None
    assert aio.has_archive is True
    out_reinit = aio.act(None)
    assert out_reinit == res_ok

    # Pre-materialized tensor and NumPy row stepping + bad-quality / NaN event -> NO_ACTION
    out_tensor_row = aio.act(z[-1])
    assert out_tensor_row["status"] == "SHADOW"
    out_np_row = aio.act(z[-1].numpy())
    assert out_np_row["status"] == "SHADOW"
    out_nan = aio.act([Event("TI101", "pv", 400.0, 400.0, float("nan"), True)], now_s=400.0)
    assert out_nan["status"] == "NO_ACTION"
    assert "TI101:pv_ref" in out_nan["reason"]


def test_issue_419_unified_handoff_eligibility_idempotency_and_clock_contract() -> None:
    """Issue #419 regression: exact table reproduction across None/events/tensors, idempotent re-read, and backward clock."""
    torch.manual_seed(7)
    net = DirectPolicy(M4Config(size="tiny", window=16)).eval()
    site = dict(
        revision="one",
        dt=1.0,
        edges=[[[1, 1, 1]]],
        fields=[
            Channel("Y", "pct", "cv", 0, 100, 1.5, 50, 50, 1),
            Channel("U", "pct", "direct", 0, 100, 1.5, 50, 50, 5),
        ],
    )

    def row(i: float, y: float = 40.0, ack: bool = True) -> list[Event]:
        vals = [("Y", "pv", y), ("Y", "ref", 75.0), ("U", "accepted", 50.0), ("U", "authority", 1.0)]
        if ack:
            vals.append(("U", "ack", 1.0))
        return [Event(tag, k, i, i, v, True) for tag, k, v in vals]

    history = sum([row(i) for i in range(17)], [])

    def fresh() -> AIO:
        a_obj = AIO(net)
        a_obj.initialize(site, history, n_ticks=17)
        return a_obj

    # 1. t=20 no data: act(None, now_s=20) MUST match act([], now_s=20) -> stale NO_ACTION
    r_none_20 = fresh().act(None, now_s=20)
    r_empty_20 = fresh().act([], now_s=20)
    assert r_none_20["status"] == "NO_ACTION"
    assert r_none_20 == r_empty_20
    assert "Y:pv_ref" in r_none_20["reason"] and "U:command" in r_none_20["reason"]

    # 2. t=17 outlier PV=110: rejected with Y:pv_ref, and re-reading same frame stays NO_ACTION
    a = fresh()
    assert a.last_decision() is None
    r_outlier = a.act(row(17, 110), now_s=17)
    assert r_outlier == {"status": "NO_ACTION", "reason": ["Y:pv_ref"]}
    assert a.last_decision() == r_outlier
    r_reread = a.act(None, now_s=17)
    assert r_reread == r_outlier

    # 3. Same outlier tensor from asof -> act(z[-1], now_s=17) AND first_actions(empty blocked) MUST match
    b = fresh()
    z, g = asof(site, history + row(17, 110), 0.0, 18)
    assert g[-1] == ["Y:pv_ref"]
    r_tensor = b.act(z[-1], now_s=17)
    assert r_tensor == r_outlier
    r_fa_empty = first_actions(net, site, z[None], [[]], archive=False)[0]
    r_fa_with_g = first_actions(net, site, z[None], [g[-1]], archive=False)[0]
    assert r_fa_empty == r_fa_with_g == r_outlier
    # Initializing directly from outlier tensor also rejects on act(None)
    c_init = AIO(net)
    c_init.initialize(site, z)
    assert c_init.act(None) == r_outlier

    # 4. Repeating current frame is strictly idempotent and does NOT advance a.tick
    tick_before = a.tick
    assert a.act(None, now_s=17) == r_outlier
    assert a.act(None) == r_outlier
    assert a.last_decision() == r_outlier
    assert a.tick == tick_before

    # 5. Late / backward clock rejected with clock:backward without advancing tick or overwriting last_decision
    r_late = a.act(None, now_s=2)
    assert r_late == {"status": "NO_ACTION", "reason": ["clock:backward"]}
    assert a.tick == tick_before
    assert a.last_decision() == r_outlier
    assert a.act(row(2, 40), now_s=2) == {"status": "NO_ACTION", "reason": ["clock:backward"]}
    assert a.act(z[-1], now_s=2) == {"status": "NO_ACTION", "reason": ["clock:backward"]}
    assert a.tick == tick_before

    # 6. Fresh healthy frame at t=18 recovers cleanly to SHADOW
    r_rec = a.act(row(18, 40), now_s=18)
    assert r_rec["status"] == "SHADOW"
    assert a.tick == tick_before + 1
    assert a.last_decision() == r_rec

    # 7. First act(None) right after initialize evaluates once, then repeated act(None) is idempotent
    d_obj = fresh()
    assert d_obj.tick == 0
    r0 = d_obj.act(None)
    assert r0["status"] == "SHADOW" and d_obj.tick == 1
    assert d_obj.act(None) == r0 and d_obj.tick == 1
    assert d_obj.act(None, now_s=16) == r0 and d_obj.tick == 1
    assert d_obj.last_decision() == r0 and d_obj.tick == 1


def test_issue_427_tensor_revocation_never_resurrects_event_authority() -> None:
    """Issue #427 comment regression: tensor revocation updates live state so None/[] never resurrects older event auth."""
    torch.manual_seed(7)
    net = DirectPolicy(M4Config(size="tiny", window=16)).eval()
    site = dict(
        revision="one",
        dt=1.0,
        edges=[[[1, 1, 1]]],
        fields=[
            Channel("Y", "pct", "cv", 0, 100, 5.0, 50, 50, 1),
            Channel("U", "pct", "direct", 0, 100, 5.0, 50, 50, 5),
        ],
    )

    def row(i: float, y: float = 40.0, ack: bool = True) -> list[Event]:
        vals = [("Y", "pv", y), ("Y", "ref", 75.0), ("U", "accepted", 50.0), ("U", "authority", 1.0)]
        if ack:
            vals.append(("U", "ack", 1.0))
        return [Event(tag, k, i, i, v, True) for tag, k, v in vals]

    history = sum([row(i) for i in range(17)], [])

    def fresh() -> AIO:
        a_obj = AIO(net)
        a_obj.initialize(site, history, n_ticks=17)
        return a_obj

    def rec_auth(i: float, b: int) -> list[Event]:
        return [x for x in row(i) if x.kind != "authority"] + [Event("U", "authority", i, i, float(b), True)]

    # 1. Exact #427 comment table: BOTH event and tensor paths match for revoked=False and revoked=True.
    for revoked in (False, True):
        events = rec_auth(17, int(not revoked))
        r_tape, _ = asof(site, history + events, 0.0, 18)
        decisions_by_mode: dict[str, list[dict[str, object]]] = {}
        for code, obs_17 in (("event", events), ("tensor", r_tape[-1])):
            s = fresh()
            decs = [
                s.act(None, now_s=16),
                s.act(obs_17, now_s=17),
                s.act(None, now_s=18),
                s.act([], now_s=19),
                s.act(rec_auth(20, 1), now_s=20),
            ]
            decisions_by_mode[code] = decs
            statuses = [d["status"] for d in decs]
            expected = (
                ["SHADOW", "NO_ACTION", "NO_ACTION", "NO_ACTION", "SHADOW"]
                if revoked
                else ["SHADOW", "SHADOW", "SHADOW", "SHADOW", "SHADOW"]
            )
            assert statuses == expected, f"revoked={revoked} mode={code}: got {statuses}"
        # Even the rejection reasons match identically between event and tensor modes!
        for k_idx in range(5):
            assert decisions_by_mode["event"][k_idx]["status"] == decisions_by_mode["tensor"][k_idx]["status"]
            if decisions_by_mode["event"][k_idx]["status"] == "NO_ACTION":
                assert decisions_by_mode["event"][k_idx]["reason"] == decisions_by_mode["tensor"][k_idx]["reason"]

    # 2. Late pre-revocation event (sample=16.5 < 17) arriving at t=18 MUST NOT resurrect revoked tensor authority.
    rev_events = rec_auth(17, 0)
    r_rev, _ = asof(site, history + rev_events, 0.0, 18)
    s_late = fresh()
    assert s_late.act(None, now_s=16)["status"] == "SHADOW"
    assert s_late.act(r_rev[-1], now_s=17)["status"] == "NO_ACTION"
    assert s_late.act([Event("U", "authority", 16.5, 18.0, 1.0, True)], now_s=18)["status"] == "NO_ACTION"
    assert s_late.act([Event("U", "authority", 19.0, 19.0, 1.0, True)], now_s=19)["status"] == "SHADOW"

    # 3. Tensor-ingested unconfirmed ack, invalid CV, and out-of-bounds PV persist across None/[] ticks.
    for bad_ev, expected_tag in (
        ([x for x in row(17) if x.kind != "ack"] + [Event("U", "ack", 17, 17, 0, True)], "U:command"),
        ([x for x in row(17) if x.kind != "pv"] + [Event("Y", "pv", 17, 17, 40, False)], "Y:pv_ref"),
        (row(17, y=110.0), "Y:pv_ref"),
    ):
        r_bad, _ = asof(site, history + bad_ev, 0.0, 18)
        s_bad = fresh()
        d17 = s_bad.act(r_bad[-1], now_s=17)
        d18 = s_bad.act(None, now_s=18)
        d19 = s_bad.act([], now_s=19)
        for dec in (d17, d18, d19):
            assert dec["status"] == "NO_ACTION" and expected_tag in dec["reason"]
        assert s_bad.act(row(20), now_s=20)["status"] == "SHADOW"

    # 4. Tensor-initialized AIO with explicit SignalState advances signal age cleanly and expires past seconds_stale=5.0,
    #    while bare-tensor initialization without SignalState fails safe when clock advances past the snapshot tick.
    z_ok, _, st_ok = asof(site, history, 0.0, 17, return_state=True)
    s_tinit = AIO(net)
    s_tinit.initialize(site, z_ok, start=0.0, state=st_ok[-1])
    assert s_tinit.act(None, now_s=16)["status"] == "SHADOW"
    assert s_tinit.act(None, now_s=21)["status"] == "SHADOW"   # age = 5.0 <= 5.0
    d_stale = s_tinit.act(None, now_s=22)                      # age = 6.0 > 5.0 -> stale!
    assert d_stale["status"] == "NO_ACTION" and "Y:pv_ref" in d_stale["reason"] and "U:command" in d_stale["reason"]

    s_bare = AIO(net)
    s_bare.initialize(site, z_ok, start=0.0)
    assert s_bare.act(None, now_s=16)["status"] == "SHADOW"    # single-shot offline diagnostic at snapshot tick
    d_bare_adv = s_bare.act(None, now_s=17)                    # clock advances without verified authority/ack/ref
    assert d_bare_adv["status"] == "NO_ACTION"
    assert "U:authority_unverified" in d_bare_adv["reason"]
    assert "U:ack_unverified" in d_bare_adv["reason"]
    assert "Y:ref_unverified" in d_bare_adv["reason"]


def test_issue_431_per_signal_clock_sidecar_and_failsafe_bare_tensor() -> None:
    """Issue #431 regression: independent per-(tag, kind) clocks via SignalState + fail-safe bare-tensor policy."""
    torch.manual_seed(7)
    net = DirectPolicy(M4Config(size="tiny", window=16)).eval()
    site = dict(
        revision="one",
        dt=1.0,
        edges=[[[1, 1, 1]]],
        fields=[
            Channel("Y", "pct", "cv", 0, 100, 5.0, 50, 50, 1),
            Channel("U", "pct", "direct", 0, 100, 5.0, 50, 50, 5),
        ],
    )

    def row(i: float, y: float = 40.0, ack: bool = True) -> list[Event]:
        vals = [("Y", "pv", y), ("Y", "ref", 75.0), ("U", "accepted", 50.0), ("U", "authority", 1.0)]
        if ack:
            vals.append(("U", "ack", 1.0))
        return [Event(tag, k, i, i, v, True) for tag, k, v in vals]

    def history(last: int) -> list[Event]:
        return [e for i in range(18) for e in row(i) if e.kind != "authority" or i <= last]

    # 1. Exact #431 4-row table across events, bare tensor, and tensor + SignalState.
    for late in (False, True):
        old_last = 12 if not late else 14
        ev_18 = [Event("U", "authority", 15.0, 18.0, 0.0, True)] if late else []
        z_by_last: dict[int, torch.Tensor] = {}
        for last in (old_last, 17):
            h = history(last)
            z_plain, g_plain = asof(site, h, 0.0, 18)
            z, g, states = asof(site, h, 0.0, 18, return_state=True)
            assert torch.equal(z, z_plain) and g == g_plain
            assert len(states) == 18 and not g[-1]
            assert states[-1][("U", "authority")] == SignalRecord(float(last), float(last), 1.0, True)
            assert states[-1][("U", "accepted")] == SignalRecord(17.0, 17.0, 50.0, True)
            z_by_last[last] = z

            expected_18 = "NO_ACTION" if last == old_last else "SHADOW"
            by_mode: dict[str, list[dict[str, object]]] = {}
            for mode in ("events", "tensor", "tensor+state"):
                c = AIO(net)
                if mode == "tensor+state":
                    c.initialize(site, z[:17], start=0.0, state=states[16])
                    d17 = c.act(z[-1], now_s=17.0, state=states[-1])
                else:
                    c.initialize(site, [e for e in h if e.sample <= 16], n_ticks=17)
                    first = [e for e in h if e.sample == 17] if mode == "events" else z[-1]
                    d17 = c.act(first, now_s=17.0)
                d18 = c.act(ev_18, now_s=18.0)
                d19 = c.act([], now_s=19.0)
                by_mode[mode] = [d17, d18, d19]
                assert d17["status"] == "SHADOW"
                assert d18["status"] == expected_18, f"last={last} late={late} mode={mode}: {d18}"
                assert d19["status"] == expected_18, f"last={last} late={late} mode={mode}: {d19}"

            # Native events and tensor+state match identically at every step (and bare tensor matches too!).
            assert by_mode["events"] == by_mode["tensor+state"]
            assert by_mode["events"] == by_mode["tensor"]

            # For last=17, tensor+state also matches events through exact expiry at t=22 (SHADOW) -> t=23 (NO_ACTION),
            # whereas bare tensor at t=17 cannot prove renewal past t=16 and expires safely at t=22.
            if last == 17 and not late:
                c_ev, c_ts, c_bt = AIO(net), AIO(net), AIO(net)
                c_ev.initialize(site, [e for e in h if e.sample <= 16], n_ticks=17)
                c_ts.initialize(site, z[:17], start=0.0, state=states[16])
                c_bt.initialize(site, [e for e in h if e.sample <= 16], n_ticks=17)
                c_ev.act([e for e in h if e.sample == 17], now_s=17.0)
                c_ts.act(z[-1], now_s=17.0, state=states[-1])
                c_bt.act(z[-1], now_s=17.0)
                assert c_ev.signal_state() == c_ts.signal_state() == states[-1]
                assert c_ev.act([], now_s=22.0)["status"] == "SHADOW"
                assert c_ts.act([], now_s=22.0)["status"] == "SHADOW"
                assert c_bt.act([], now_s=22.0)["status"] == "NO_ACTION"
                assert c_ev.act([], now_s=23.0) == c_ts.act([], now_s=23.0)
                assert c_ev.act([], now_s=23.0)["status"] == "NO_ACTION"

        # Confirm the two materialized 18-tick tensors remain bit-for-bit identical.
        assert torch.equal(z_by_last[old_last], z_by_last[17])

    # 2. Edge case: prev_grant=12 through t=16 + fresh grant at t=17.
    #    Bare tensor is torch.equal to last_grant=12 and MUST fail safe (NO_ACTION) at t=18,
    #    whereas tensor+state proves the t=17 renewal and returns SHADOW matching native events!
    h_renew = [e for i in range(18) for e in row(i) if e.kind != "authority" or i <= 12 or i == 17]
    z_old12, _ = asof(site, history(12), 0.0, 18)
    z_renew, g_renew, st_renew = asof(site, h_renew, 0.0, 18, return_state=True)
    assert not g_renew[-1]
    assert torch.equal(z_old12, z_renew)

    for ev_18 in ([], [Event("U", "authority", 15.0, 18.0, 0.0, True)]):
        c_ev, c_bt, c_ts = AIO(net), AIO(net), AIO(net)
        c_ev.initialize(site, [e for e in h_renew if e.sample <= 16], n_ticks=17)
        c_bt.initialize(site, [e for e in h_renew if e.sample <= 16], n_ticks=17)
        c_ts.initialize(site, [e for e in h_renew if e.sample <= 16], n_ticks=17)

        assert c_ev.act([e for e in h_renew if e.sample == 17], now_s=17.0)["status"] == "SHADOW"
        assert c_bt.act(z_renew[-1], now_s=17.0)["status"] == "SHADOW"
        assert c_ts.act(z_renew[-1], now_s=17.0, state=st_renew[-1])["status"] == "SHADOW"

        d_ev = c_ev.act(ev_18, now_s=18.0)
        d_bt = c_bt.act(ev_18, now_s=18.0)
        d_ts = c_ts.act(ev_18, now_s=18.0)
        assert d_ev["status"] == "SHADOW"
        assert d_ts == d_ev
        assert d_bt["status"] == "NO_ACTION" and "U:command" in d_bt["reason"]

    # 3. Independent clocks for `ack`, `ref`, `actual`, and `requested_fraction` (never renewed by `accepted`/`pv`).
    # 3a. `ack` expires at t=18 (last_ack=12) and late unack (sample=15) overrides last_ack=14.
    for last_ack, late_unack in ((12, False), (14, True)):
        h_ack = [e for i in range(18) for e in row(i) if e.kind != "ack" or i <= last_ack]
        z_ack, _, st_ack = asof(site, h_ack, 0.0, 18, return_state=True)
        ev_18 = [Event("U", "ack", 15.0, 18.0, 0.0, True)] if late_unack else []
        for mode in ("events", "tensor", "tensor+state"):
            c = AIO(net)
            if mode == "tensor+state":
                c.initialize(site, z_ack[:17], start=0.0, state=st_ack[16])
                assert c.act(z_ack[-1], now_s=17.0, state=st_ack[-1])["status"] == "SHADOW"
            else:
                c.initialize(site, [e for e in h_ack if e.sample <= 16], n_ticks=17)
                obs17 = [e for e in h_ack if e.sample == 17] if mode == "events" else z_ack[-1]
                assert c.act(obs17, now_s=17.0)["status"] == "SHADOW"
            d18 = c.act(ev_18, now_s=18.0)
            assert d18["status"] == "NO_ACTION" and "U:command" in d18["reason"]

    # 3b. `ref` expires at t=18 (last_ref=12) and late bad `ref` (sample=15) overrides last_ref=14.
    for last_ref, late_bad_ref in ((12, False), (14, True)):
        h_ref = [e for i in range(18) for e in row(i) if e.kind != "ref" or i <= last_ref]
        z_ref, _, st_ref = asof(site, h_ref, 0.0, 18, return_state=True)
        ev_18 = [Event("Y", "ref", 15.0, 18.0, 75.0, False)] if late_bad_ref else []
        for mode in ("events", "tensor", "tensor+state"):
            c = AIO(net)
            if mode == "tensor+state":
                c.initialize(site, z_ref[:17], start=0.0, state=st_ref[16])
                assert c.act(z_ref[-1], now_s=17.0, state=st_ref[-1])["status"] == "SHADOW"
            else:
                c.initialize(site, [e for e in h_ref if e.sample <= 16], n_ticks=17)
                obs17 = [e for e in h_ref if e.sample == 17] if mode == "events" else z_ref[-1]
                assert c.act(obs17, now_s=17.0)["status"] == "SHADOW"
            d18 = c.act(ev_18, now_s=18.0)
            assert d18["status"] == "NO_ACTION" and "Y:pv_ref" in d18["reason"]

    # 3c. `actual` (achieved) and `requested_fraction` independent expiry + out-of-range achieved persistence.
    h_full = [
        e
        for i in range(18)
        for e in (
            row(i)
            + ([Event("U", "actual", i, i, 50.0, True)] if i <= 12 else [])
            + ([Event("U", "requested_fraction", i, i, 0.25, True)] if i <= 12 else [])
        )
    ]
    z_full, _, st_full = asof(site, h_full, 0.0, 18, return_state=True)
    c_ev_f, c_ts_f = AIO(net), AIO(net)
    c_ev_f.initialize(site, [e for e in h_full if e.sample <= 16], n_ticks=17)
    c_ts_f.initialize(site, z_full[:17], start=0.0, state=st_full[16])
    assert c_ev_f.act([e for e in h_full if e.sample == 17], now_s=17.0) == c_ts_f.act(
        z_full[-1], now_s=17.0, state=st_full[-1]
    )
    assert c_ev_f.act([], now_s=18.0) == c_ts_f.act([], now_s=18.0)
    assert torch.equal(c_ev_f._hist, c_ts_f._hist)

    # Out-of-range achieved readback via bare tensor persists across None/[] ticks and cannot be bypassed by bare tensor.
    h_bad_act = [e for i in range(18) for e in row(i)] + [Event("U", "actual", 17.0, 17.0, 150.0, True)]
    z_bad_act, _ = asof(site, h_bad_act, 0.0, 18)
    c_ba = AIO(net)
    c_ba.initialize(site, [e for i in range(17) for e in row(i)], n_ticks=17)
    assert "U:achieved" in c_ba.act(z_bad_act[-1], now_s=17.0)["reason"]
    assert "U:achieved" in c_ba.act(None, now_s=18.0)["reason"]
    assert "U:achieved" in c_ba.act([], now_s=19.0)["reason"]
    # Dict sidecar with "achieved" alias normalizes cleanly to canonical "actual" and recovers.
    d_rec = c_ba.act(
        [],
        now_s=20.0,
        state={("U", "achieved"): SignalRecord(20.0, 20.0, 50.0, True)},
    )
    assert d_rec["status"] == "SHADOW"
    assert ("U", "actual") in c_ba.signal_state()

    # 4. Delayed grant after expiry + out-of-order / re-authorization parity between events and tensor+state.
    h_exp11 = history(11)  # authority expired at t=17 (17 - 11 = 6 > 5)
    z_exp11, _, st_exp11 = asof(site, h_exp11, 0.0, 18, return_state=True)
    c_ev_d, c_ts_d = AIO(net), AIO(net)
    c_ev_d.initialize(site, [e for e in h_exp11 if e.sample <= 16], n_ticks=17)
    c_ts_d.initialize(site, z_exp11[:17], start=0.0, state=st_exp11[16])
    assert c_ev_d.act([e for e in h_exp11 if e.sample == 17], now_s=17.0) == c_ts_d.act(
        z_exp11[-1], now_s=17.0, state=st_exp11[-1]
    )
    # Delayed grant (sample=16, arrival=18) supersedes expired sample=11 -> SHADOW in BOTH!
    delayed_grant = [Event("U", "authority", 16.0, 18.0, 1.0, True)]
    assert c_ev_d.act(delayed_grant, now_s=18.0)["status"] == "SHADOW"
    assert c_ts_d.act(delayed_grant, now_s=18.0)["status"] == "SHADOW"

    # 5. Adversarial checks: mismatch defense, bare-tensor replay after revocation, future state rejection,
    #    sequence state initialization, Unix-epoch timestamps, and SignalState immutability.
    h_18 = history(17)
    z_18, _, st_18 = asof(site, h_18, 0.0, 18, return_state=True)
    h_rev17 = [e for e in h_18 if not (e.kind == "authority" and e.sample == 17)] + [
        Event("U", "authority", 17.0, 17.0, 0.0, True)
    ]
    z_rev17, _, st_rev17 = asof(site, h_rev17, 0.0, 18, return_state=True)

    # 5a. Mismatched row vs state fails safe in BOTH directions.
    c_m1 = AIO(net)
    c_m1.initialize(site, z_18[:17], start=0.0, state=st_18[16])
    assert c_m1.act(z_18[-1], now_s=17.0, state=st_rev17[-1])["status"] == "NO_ACTION"
    assert c_m1.act([], now_s=18.0)["status"] == "NO_ACTION"

    c_m2 = AIO(net)
    c_m2.initialize(site, z_18[:17], start=0.0, state=st_18[16])
    assert c_m2.act(z_rev17[-1], now_s=17.0, state=st_18[-1])["status"] == "NO_ACTION"
    assert c_m2.act([], now_s=18.0)["status"] == "NO_ACTION"

    # 5b. Replaying an old authorized bare tensor after an explicit revocation MUST NOT bypass revocation.
    c_rep = AIO(net)
    c_rep.initialize(site, z_18[:17], start=0.0, state=st_18[16])
    assert c_rep.act([Event("U", "authority", 17.0, 17.0, 0.0, True)], now_s=17.0)["status"] == "NO_ACTION"
    assert c_rep.act(z_18[-1], now_s=18.0)["status"] == "NO_ACTION"
    assert c_rep.act([], now_s=19.0)["status"] == "NO_ACTION"

    # 5c. Future arrival in state raises ValueError without mutating AIO state.
    tick_before = c_rep.tick
    state_before = c_rep.signal_state()
    with pytest.raises(ValueError, match="future arrival|exceeds now_s"):
        c_rep.act(z_18[-1], now_s=19.0, state={("U", "authority"): SignalRecord(20.0, 20.0, 1.0, True)})
    assert c_rep.tick == tick_before
    assert c_rep.signal_state() == state_before

    # 5d. Sequence state in initialize(), Unix-scale timestamps, and read-only SignalState immutability.
    t0 = 1_700_000_000.0
    h_unix = [e for k in range(18) for e in row(t0 + k)]
    z_u, _, st_u = asof(site, h_unix, t0, 18, return_state=True)
    c_u = AIO(net)
    with pytest.raises(RuntimeError):
        c_u.signal_state()
    c_u.initialize(site, z_u[:17], state=st_u[:17])  # infers end_now from st_u[16].now_s!
    snap = c_u.signal_state()
    assert isinstance(snap, SignalState)
    assert snap.now_s == t0 + 16.0
    assert snap.unverified == frozenset()
    with pytest.raises(TypeError):
        snap.signals[("U", "authority")] = SignalRecord(0.0, 0.0, 0.0, False)  # type: ignore[index]
    assert c_u.act(z_u[-1], state=st_u[-1])["status"] == "SHADOW"
    assert c_u.signal_state().now_s == t0 + 17.0
    assert snap.now_s == t0 + 16.0  # earlier snapshot never mutated

    # 5e. Bare-tensor initialization recovers ONLY once all unverified required signals receive explicit fresh confirmation.
    c_u_bare = AIO(net)
    c_u_bare.initialize(site, z_u[:17], start=t0)
    assert c_u_bare.signal_state().unverified == frozenset({("Y", "ref"), ("U", "ack"), ("U", "authority")})
    assert c_u_bare.act(None, now_s=t0 + 16.0)["status"] == "SHADOW"
    # Providing only authority still fails safe (ack and ref remain unverified).
    d_part = c_u_bare.act([Event("U", "authority", t0 + 17.0, t0 + 17.0, 1.0, True)], now_s=t0 + 17.0)
    assert d_part["status"] == "NO_ACTION"
    assert "U:authority_unverified" not in d_part["reason"]
    assert "U:ack_unverified" in d_part["reason"] and "Y:ref_unverified" in d_part["reason"]
    # Providing fresh ack and ref clears remaining unverified clocks -> SHADOW.
    d_ok = c_u_bare.act(
        [
            Event("U", "ack", t0 + 18.0, t0 + 18.0, 1.0, True),
            Event("Y", "ref", t0 + 18.0, t0 + 18.0, 75.0, True),
        ],
        now_s=t0 + 18.0,
    )
    assert d_ok["status"] == "SHADOW"
    assert c_u_bare.signal_state().unverified == frozenset()


# ---------------------------------------------------------------------------
# 5. AIOM4PublicController on Hflash PublicRunner, audit, equivariance
# ---------------------------------------------------------------------------
def _permute_batch(batch: ProcessBatch, row_perm: list[int], mv_perm: list[int]) -> ProcessBatch:
    return ProcessBatch(
        n=batch.n,
        dims=batch.dims[:4],
        P=batch.P.clone(),
        lay=batch.lay,
        T=batch.T.clone(),
        tlay=batch.tlay,
        c={k: v.clone() for k, v in batch.c.items()},
        start={k: v.clone() for k, v in batch.start.items()},
        seg_k=batch.seg_k.clone(),
        kinds=batch.kinds.clone(),
        ramp=batch.ramp.clone(),
        hold_k=batch.hold_k.clone(),
        k_first=batch.k_first.clone(),
        settled_k=batch.settled_k.clone(),
        dmax=batch.dmax,
        seed=batch.seed,
        row_perm=torch.tensor(row_perm, dtype=torch.long),
        mv_perm=torch.tensor(mv_perm, dtype=torch.long),
    )


def test_hflash_controller_public_runner_and_forbidden_ref_audit() -> None:
    torch.manual_seed(77)
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=4, fast=5, deadband=0.05, archive=1)
    net = DirectPolicy(cfg).eval()
    # Give output projections non-trivial weights so actions are clearly nonzero
    with torch.no_grad():
        net.read.weight.normal_(0.0, 0.25)
        net.out[-1].weight.normal_(0.0, 0.25)

    batch = _build_audit_linear_batch(n=4, ncv=4, nmv=2, nd=1, nq=0, nseg=2, seed=9101)
    ctl = AIOM4PublicController(net)
    assert isinstance(ctl, PublicController)
    assert ctl.PRIVILEGED is False

    # Audit gate: ZERO forbidden references at fresh, after_reset, after_act
    assert _contains_forbidden_ref(ctl) is None
    spec = batch.public_spec(units="normalized", unpaired=False)
    ctl.reset(spec)
    assert _contains_forbidden_ref(ctl) is None

    st0 = reset(batch)
    obs0 = observe(batch, st0, 0, units="normalized", unpaired=False)
    a0 = ctl.act(obs0)
    assert _contains_forbidden_ref(ctl) is None
    assert a0.shape == (4, 2)
    assert a0.dtype == obs0["mv_pos"].dtype
    assert a0.device == obs0["mv_pos"].device
    assert bool(torch.isfinite(a0).all())
    assert float(a0.abs().max()) <= 1.0

    # End-to-end PublicRunner across all 4 combinations: paired/unpaired x normalized/physical
    results = {}
    for unpaired in (False, True):
        for units in ("normalized", "physical"):
            c_run = AIOM4PublicController(net)
            res = PublicRunner(units=units, unpaired=unpaired).run([batch], c_run, steps=20)
            assert res.privileged is False
            assert bool(torch.isfinite(res.unit_losses).all())
            assert _contains_forbidden_ref(c_run) is None
            results[(unpaired, units)] = res

    # Normalized vs physical coordinate parity on identical batch (constant scale/bounds)
    for unpaired in (False, True):
        l_norm = results[(unpaired, "normalized")].unit_losses
        l_phys = results[(unpaired, "physical")].unit_losses
        assert torch.allclose(l_norm, l_phys, atol=1e-4, rtol=1e-4), (
            f"normalized vs physical mismatch (unpaired={unpaired}): {l_norm} vs {l_phys}"
        )


def test_hflash_controller_permutation_equivariance_on_public_runner() -> None:
    torch.manual_seed(88)
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=4, fast=5, deadband=0.05, archive=1)
    net = DirectPolicy(cfg).eval()
    with torch.no_grad():
        net.read.weight.normal_(0.0, 0.3)
        net.out[-1].weight.normal_(0.0, 0.3)

    batch = _build_audit_linear_batch(n=3, ncv=4, nmv=2, nd=1, nq=0, nseg=2, seed=9202)
    row_perm = [2, 0, 3, 1]
    mv_perm = [1, 0]
    batch_perm = _permute_batch(batch, row_perm, mv_perm)

    # 1. Step-by-step equivariance via apply_permutation / unpermute_action
    for unpaired in (False, True):
        for units in ("normalized", "physical"):
            ctl_a = AIOM4PublicController(net)
            ctl_b = AIOM4PublicController(net)
            ctl_a.reset(batch.public_spec(units=units, unpaired=unpaired))
            ctl_b.reset(batch_perm.public_spec(units=units, unpaired=unpaired))
            st = reset(batch)
            for k in range(10):
                ob = observe(batch, st, k, units=units, unpaired=unpaired)
                ob_p = apply_permutation(ob, row_perm=row_perm, mv_perm=mv_perm)
                act_a = ctl_a.act(ob)
                act_b = unpermute_action(ctl_b.act(ob_p), mv_perm)
                err = float((act_a - act_b).abs().max().item())
                assert err < 1e-5, f"step {k} ({units}, unpaired={unpaired}) equivariance err={err:.2e}"

    # 2. Full closed-loop PublicRunner rollout equivariance
    for unpaired in (False, True):
        res_a = PublicRunner(units="normalized", unpaired=unpaired).run(
            [batch], AIOM4PublicController(net), steps=20
        )
        res_b = PublicRunner(units="normalized", unpaired=unpaired).run(
            [batch_perm], AIOM4PublicController(net), steps=20
        )
        loss_gap = float((res_a.unit_losses - res_b.unit_losses).abs().max().item())
        assert loss_gap < 1e-4, f"PublicRunner closed-loop perm loss gap={loss_gap:.2e}"


def test_hflash_controller_edge_cases_resume_restart_masks_and_plugin(tmp_path: Path) -> None:
    torch.manual_seed(99)
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=4, fast=5, deadband=0.02, archive=1)
    net = DirectPolicy(cfg).eval()
    with torch.no_grad():
        net.read.weight.normal_(0.0, 0.3)
        net.out[-1].weight.normal_(0.0, 0.3)

    batch = _build_audit_linear_batch(n=2, ncv=4, nmv=2, nd=1, nq=0, nseg=1, seed=9303)

    # 1. Own-stay resume continuity: 2x12 windows == 1x24 continuous rollout when batch matches
    ctl_cont = AIOM4PublicController(net)
    ctl_stay = AIOM4PublicController(net)
    res_cont = PublicRunner().run([batch], ctl_cont, steps=24)
    res_stay = PublicRunner().run([batch, batch], ctl_stay, steps=12)
    assert ctl_stay._tick == 24
    assert torch.allclose(res_cont.final_state.u, res_stay.final_state.u, atol=1e-6)

    # Shape change in resume() resets cleanly
    ctl_stay.resume(PublicSpec(ncv=3, nmv=1, units="normalized"))
    assert ctl_stay._hist is None and ctl_stay._tick == 0

    # 2. Masked & pinned MV zero-action + pair_sign + mv_achieved + unbatched NumPy obs
    obs_np = build_obs(
        y=np.array([0.8, -0.5, 0.2], dtype=np.float32),
        prev_y=np.array([0.7, -0.4, 0.2], dtype=np.float32),
        target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        prev_target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        lo=np.array([-2.0, -2.0, -1.0], dtype=np.float32),
        hi=np.array([2.0, 2.0, 1.0], dtype=np.float32),
        scale=np.array([1.0, 1.0, 1.0], dtype=np.float32),
        cv_mask=np.array([1.0, 1.0, 1.0], dtype=np.float32),
        cv_is_tracked=np.array([1.0, 1.0, 0.0], dtype=np.float32),
        cv_is_zone=np.array([0.0, 0.0, 1.0], dtype=np.float32),
        cv_is_dv=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        cv_known=np.array([1.0, 1.0, 1.0], dtype=np.float32),
        cv_age=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        cv_priority=np.array([1.0, 1.0, 1.0], dtype=np.float32),
        u=np.array([0.1, 0.5, 0.3], dtype=np.float32),
        prev_u=np.array([0.1, 0.5, 0.3], dtype=np.float32),
        u_lo=np.array([-1.0, 0.5, -1.0], dtype=np.float32),   # MV1 is pinned (u_lo == u_hi)!
        u_hi=np.array([1.0, 0.5, 1.0], dtype=np.float32),
        slew=np.array([0.1, 0.1, 0.1], dtype=np.float32),
        mv_mask=np.array([1.0, 1.0, 0.0], dtype=np.float32),   # MV2 is masked!
        pairing=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
        gain_sign=np.array([1.0, -1.0, 0.0], dtype=np.float32),
        dt=np.array(5.0, dtype=np.float32),
        units="normalized",
        mv_achieved=np.array([0.08, 0.5, 0.3], dtype=np.float32),
        mv_ach_known=np.array([1.0, 1.0, 0.0], dtype=np.float32),
    )
    obs_np["pair_sign"] = np.array([[1.0, 0.0, 0.0], [-1.0, -1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)

    ctl_np = AIOM4PublicController(net)
    ctl_np.reset(PublicSpec(ncv=3, nmv=3, dt=5.0, units="normalized", paired=True))
    a_np = ctl_np.act(obs_np)
    assert isinstance(a_np, torch.Tensor) and a_np.shape == (3,)
    assert float(a_np[1]) == 0.0  # pinned MV must output exact 0
    assert float(a_np[2]) == 0.0  # masked MV must output exact 0
    assert bool(torch.isfinite(a_np).all())

    # 3. Optional archive warmup after 2*W ticks
    ctl_arc = AIOM4PublicController(net, use_archive_after_warmup=True)
    res_arc = PublicRunner().run([batch], ctl_arc, steps=2 * cfg.window + 4)
    assert ctl_arc._archive_edges is not None
    assert ctl_arc._archive_edges.shape == (2, 1, 4, 2, net.r)
    assert bool(torch.isfinite(res_arc.unit_losses).all())
    assert _contains_forbidden_ref(ctl_arc) is None

    # 4. Partial-unit restart resets ONLY failed unit while preserving healthy unit
    hist_before = ctl_arc._hist.clone()
    ctl_arc.restart(torch.tensor([True, False]))
    st_r = reset(batch)
    _ = ctl_arc.act(observe(batch, st_r, 0))
    # Healthy unit 1 shifted smoothly from hist_before[1, 1:]
    assert torch.equal(ctl_arc._hist[1, :-1], hist_before[1, 1:])
    # Restarted unit 0 was cold-initialized by repeating its new obs across all W+1 slots
    assert torch.equal(ctl_arc._hist[0, 0], ctl_arc._hist[0, -1])

    # 5. hflash.bench plugin loader compatibility
    ckpt = tmp_path / "m4_plugin.pt"
    torch.save({"config": cfg.to_dict(), "policy": net.state_dict()}, ckpt)
    ctl_plug, meta = build_controller("aio.m4.hflash_controller:policy", str(ckpt), device="cpu")
    assert isinstance(ctl_plug, AIOM4PublicController)
    assert meta["privileged"] is False
    assert meta["name"] == model_name(cfg)


def test_hflash_controller_prior_semantics_and_dropout_unit_parity() -> None:
    from aio.m4.hflash_controller import _build_prior

    # Paired 4x2: CV0->MV0 (+1), CV1->MV1 (-1), CV2=zone (no explicit link), CV3=DV
    cm = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    dv = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    mm = torch.tensor([[1.0, 1.0]])
    pairing = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]])
    gs = torch.tensor([[1.0, -1.0]])

    p_paired = _build_prior(
        cv_mask=cm, cv_is_dv=dv, mv_mask=mm, pairing=pairing, gain_sign=gs, pair_sign=None, is_paired=True
    )
    assert p_paired[0, 0, 0].tolist() == [1.0, 1.0, 1.0]   # known +1
    assert p_paired[0, 0, 1].tolist() == [1.0, 0.0, 0.0]   # undeclared active off-diagonal -> unknown (Issue #418)
    assert p_paired[0, 1, 0].tolist() == [1.0, 0.0, 0.0]   # undeclared active off-diagonal -> unknown (Issue #418)
    assert p_paired[0, 1, 1].tolist() == [1.0, -1.0, 1.0]  # known -1
    assert p_paired[0, 2, 0].tolist() == [1.0, 0.0, 0.0]   # zone CV without primary pair -> unknown
    assert p_paired[0, 2, 1].tolist() == [1.0, 0.0, 0.0]
    assert p_paired[0, 3, 0].tolist() == [0.0, 0.0, 1.0]   # DV -> no control edge
    assert p_paired[0, 3, 1].tolist() == [0.0, 0.0, 1.0]

    # Explicit known_no_link exclusion mask marks ONLY specified undeclared active pairs as [0, 0, 1]
    excl = torch.tensor([[[1.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]])
    p_excl = _build_prior(
        cv_mask=cm,
        cv_is_dv=dv,
        mv_mask=mm,
        pairing=pairing,
        gain_sign=gs,
        pair_sign=None,
        is_paired=True,
        known_no_link=excl,
    )
    assert p_excl[0, 0, 0].tolist() == [1.0, 1.0, 1.0]     # declared link is NEVER overridden
    assert p_excl[0, 0, 1].tolist() == [0.0, 0.0, 1.0]     # explicitly excluded
    assert p_excl[0, 1, 0].tolist() == [1.0, 0.0, 0.0]     # not excluded -> remains unknown

    # Declared pairing with unknown sign -> [1, 0, 0]; inactive/padded row/col -> [0, 0, 1]
    cm_pad = torch.tensor([[1.0, 0.0, 1.0, 1.0]])
    mm_pad = torch.tensor([[1.0, 0.0]])
    p_unk_sign = _build_prior(
        cv_mask=cm_pad,
        cv_is_dv=dv,
        mv_mask=mm_pad,
        pairing=pairing,
        gain_sign=torch.zeros_like(gs),
        pair_sign=None,
        is_paired=True,
    )
    assert p_unk_sign[0, 0, 0].tolist() == [1.0, 0.0, 0.0]  # declared pair with unknown sign
    assert p_unk_sign[0, 1, 0].tolist() == [0.0, 0.0, 1.0]  # padded CV -> [0, 0, 1]
    assert p_unk_sign[0, 0, 1].tolist() == [0.0, 0.0, 1.0]  # padded MV -> [0, 0, 1]

    # Unpaired: all active non-DV edges -> (1, 0, 0); DV -> (0, 0, 1)
    p_unp = _build_prior(
        cv_mask=cm, cv_is_dv=dv, mv_mask=mm, pairing=pairing, gain_sign=gs, pair_sign=None, is_paired=False
    )
    for i in range(3):
        for j in range(2):
            assert p_unp[0, i, j].tolist() == [1.0, 0.0, 0.0]
    assert p_unp[0, 3, 0].tolist() == [0.0, 0.0, 1.0]

    # 2-D pair_sign opposing signs from same MV
    ps = torch.tensor([[[1.0, 0.0], [-1.0, 1.0], [0.0, 0.0], [0.0, 0.0]]])
    p_ps = _build_prior(
        cv_mask=cm, cv_is_dv=dv, mv_mask=mm, pairing=torch.zeros_like(pairing), gain_sign=torch.zeros_like(gs), pair_sign=ps, is_paired=True
    )
    assert p_ps[0, 0, 0].tolist() == [1.0, 1.0, 1.0]
    assert p_ps[0, 0, 1].tolist() == [1.0, 0.0, 0.0]        # undeclared active pair -> unknown
    assert p_ps[0, 1, 0].tolist() == [1.0, -1.0, 1.0]
    assert p_ps[0, 1, 1].tolist() == [1.0, 1.0, 1.0]

    # Sensor dropout (cv_known == 0) + affine physical rescale parity
    torch.manual_seed(123)
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=4, fast=5, deadband=0.05, archive=1)
    net = DirectPolicy(cfg).eval()
    with torch.no_grad():
        net.read.weight.normal_(0.0, 0.3)
        net.out[-1].weight.normal_(0.0, 0.3)

    base_kw = dict(
        y=torch.tensor([[0.6, 0.4]]),
        prev_y=torch.tensor([[0.5, 0.4]]),
        target=torch.tensor([[0.5, 0.5]]),
        prev_target=torch.tensor([[0.5, 0.5]]),
        lo=torch.tensor([[0.0, 0.0]]),
        hi=torch.tensor([[1.0, 1.0]]),
        scale=torch.tensor([[0.05, 0.05]]),
        tol=torch.tensor([[0.05, 0.05]]),
        cv_mask=torch.ones(1, 2),
        cv_is_tracked=torch.ones(1, 2),
        cv_is_zone=torch.zeros(1, 2),
        cv_is_dv=torch.zeros(1, 2),
        cv_known=torch.tensor([[1.0, 0.0]]),  # CV1 sensor dropout!
        cv_age=torch.tensor([[0.0, 3.0]]),
        cv_priority=torch.ones(1, 2),
        u=torch.tensor([[0.45, 0.55]]),
        prev_u=torch.tensor([[0.45, 0.55]]),
        u_lo=torch.tensor([[0.1, 0.1]]),
        u_hi=torch.tensor([[0.9, 0.9]]),
        slew=torch.tensor([[0.08, 0.08]]),
        mv_mask=torch.ones(1, 2),
        pairing=torch.eye(2)[None],
        gain_sign=torch.tensor([[1.0, -1.0]]),
        dt=torch.tensor([10.0]),
    )
    ob_norm = build_obs(**base_kw, units="normalized")
    # Physical units with arbitrary affine engineering scaling (degC & m3/h)
    phys_kw = dict(base_kw)
    for k in ("y", "prev_y", "target", "prev_target", "lo", "hi"):
        phys_kw[k] = 250.0 + 80.0 * base_kw[k]
    for k in ("scale", "tol"):
        phys_kw[k] = 80.0 * base_kw[k]
    for k in ("u", "prev_u", "u_lo", "u_hi"):
        phys_kw[k] = 15.0 + 120.0 * base_kw[k]
    phys_kw["slew"] = 120.0 * base_kw["slew"]
    ob_phys = build_obs(**phys_kw, units="physical")

    c_n = AIOM4PublicController(net)
    c_p = AIOM4PublicController(net)
    c_n.reset(PublicSpec(ncv=2, nmv=2, dt=10.0, units="normalized", paired=True))
    c_p.reset(PublicSpec(ncv=2, nmv=2, dt=10.0, units="physical", paired=True))
    a_n = c_n.act(ob_norm)
    a_p = c_p.act(ob_phys)
    assert torch.allclose(a_n, a_p, atol=1e-5), f"Dropout + affine physical mismatch: {a_n} vs {a_p}"


def test_issue_418_hflash_prior_never_hides_active_cross_coupling() -> None:
    """Issue #418 regression: 3-tank mass transfer + synth-12x5/24x10/48x20 encode 0 active non-zero K pairs as [0, 0, 1]."""
    from aio.m4.hflash_controller import _build_prior
    from hflash.bench.suites import build_suite_batches
    from hflash.core.step import step as hflash_step
    from hflash.protocol.obs import _gather_2d

    def _check_batch(batch: ProcessBatch) -> torch.Tensor:
        m = batch.dims[1]
        obs = observe(batch, reset(batch), 0, units="normalized", unpaired=False)
        prior = _build_prior(
            cv_mask=obs["cv_mask"],
            cv_is_dv=obs["cv_is_dv"],
            mv_mask=obs["mv_mask"],
            pairing=obs["pairing"],
            gain_sign=obs["gain_sign"],
            pair_sign=obs.get("pair_sign"),
            is_paired=True,
        )
        k_pub = _gather_2d(batch.params(batch.seg_at(0))["K"][:, :, :m], batch.row_perm, batch.mv_perm)
        assert torch.equal(_gather_2d(batch.c["link"], batch.row_perm, batch.mv_perm), obs["pairing"])
        active = (obs["cv_mask"] * (1.0 - obs["cv_is_dv"]))[:, :, None] * obs["mv_mask"][:, None, :]
        nz = (k_pub.abs() > 1e-6) & (active > 0.5)
        hidden = nz & (prior[..., 0] == 0.0)
        assert int(hidden.sum().item()) == 0, f"Falsely encoded {int(hidden.sum().item())} active non-zero K pairs as [0, 0, 1]"
        return prior

    # 1. Exact 3-tank mass-transfer case: MV0 moves BOTH CV0 (+) and CV1 (-), and CV1-MV0 MUST be [1, 0, 0]
    b_tank = _build_audit_linear_batch(n=1, stock_chain=True)
    p_tank = _check_batch(b_tank)
    assert p_tank[0, 1, 0].tolist() == [1.0, 0.0, 0.0]

    x_st = reset(b_tank, calm=True)
    y_st = reset(b_tank, calm=True)
    for k in range(8):
        x_st, _ = hflash_step(b_tank, x_st, torch.tensor([[1.0 if k == 0 else 0.0, 0.0]]), k, calm=True)
        y_st, _ = hflash_step(b_tank, y_st, torch.zeros(1, 2), k, calm=True)
    delta = (x_st.y - y_st.y)[0]
    assert float(delta[0]) > 0.01 and float(delta[1]) < -0.01

    # 2. Scale sweep across synth-12x5, synth-24x10, synth-48x20 (seed=503001, 16 units)
    for suite_name in ("synth-12x5", "synth-24x10", "synth-48x20"):
        b_s = build_suite_batches(suite_name, n_units=16, n_windows=1, seed=503001)[0]
        _check_batch(b_s)


def test_issue_442_handoff_channel_propagates_zone_and_price() -> None:
    """#442: handoff.Channel & manifest() must propagate CV zone flag and MV/CV economic price
    directly into spec[..., 4:6] (matching DelayCommitRig / econ_dispatch) instead of zeroing them,
    while rejecting invalid MV zone=True or non-finite price.
    """
    import pytest
    from aio.m4.eval_envs import DelayCommitRig

    e = DelayCommitRig(M4Config(), 1, steps=48, seed=7654, where="archive")
    fs = [
        Channel("y", "pu", "cv", -2.2, 2.2, 20.0, 0.0, 1.0, 0.15, 1.0, zone=False, price=0.0),
        Channel("u0", "pu", "direct", -1.0, 1.0, 20.0, 0.0, 1.0, 0.22, 0.01, price=0.0),
        Channel("u1", "pu", "direct", -1.0, 1.0, 20.0, 0.0, 1.0, 0.10, 0.08, price=0.20),
    ]
    _, _, _, spec, _ = manifest(dict(fields=fs, dt=float(e.dt[0]), revision="demo", edges=e.prior[0]))
    assert torch.allclose(spec, e.spec[0], atol=1e-7), f"spec mismatch: {e.spec[0] - spec}"

    # Zone CV + priced MV
    fs_z = [
        Channel("lvl", "%", "cv", 20.0, 80.0, 10.0, 50.0, 30.0, 5.0, 2.0, zone=True, price=-0.05),
        Channel("v0", "%", "direct", 0.0, 100.0, 10.0, 50.0, 50.0, 5.0, 0.05, price=0.35),
    ]
    _, _, _, spec_z, _ = manifest(dict(fields=fs_z, dt=5.0, revision="z1", edges=[[[1, 1, 1]]]))
    assert spec_z[0, 4].item() == 1.0 and abs(spec_z[0, 5].item() - (-0.05)) < 1e-6
    assert spec_z[1, 4].item() == 0.0 and abs(spec_z[1, 5].item() - 0.35) < 1e-6

    with pytest.raises(ValueError, match="MV channel cannot set zone=True"):
        Channel("v0", "%", "direct", 0.0, 100.0, 10.0, 50.0, 50.0, 5.0, 0.05, zone=True)
    with pytest.raises(ValueError):
        Channel("v0", "%", "direct", 0.0, 100.0, 10.0, 50.0, 50.0, 5.0, 0.05, price=float("nan"))


def test_issue_513_handoff_onesided_events_canonical_and_order_bounds() -> None:
    """#513 regression:
    1. 129-tick raw Event stream through `AIO.initialize` + `AIO.act` inherits the model's `spec_dim`
       (never failing 9-col models with `_asof_with_state` hardcoded `F_SPEC_V2=7`).
    2. `canonical_cv_range=True` preserves `lo_active`, `hi_active`, `order_lo`, `order_hi`, and
       validation behavior identically across 6/7/9-col contracts (never silently dropping direction
       to `(0, 0)` or bypassing legacy rejection).
    3. Raw Event `initialize -> act` matches pre-aligned `asof()` tensor `initialize -> act` and
       `first_actions()` bit-identically on every valid `(spec_dim, canonical_cv_range, lo_active, hi_active)`.
    4. Instrument credible range `[lo, hi]` is separated from work-order bounds `[order_lo, order_hi]`:
       e.g., `lo=0, hi=100, order_lo=40, lo_active=True, hi_active=False` accepts `pv=38` in SHADOW
       while still rejecting corrupt sensor values (`pv=-1`, `pv=105`) with `NO_ACTION` (`Y:pv_ref`).
    """
    import pytest
    from aio.m4.handoff import AIO, Event, asof, first_actions

    torch.manual_seed(9)

    def _site(l_act, h_act, *, lo=40.0, hi=60.0, order_lo=None, order_hi=None, center=None, half=None):
        return dict(
            revision="r1",
            dt=1.0,
            edges=[[[1.0, 1.0, 1.0]]],
            fields=[
                Channel(
                    "Y",
                    "C",
                    "cv",
                    lo,
                    hi,
                    15.0,
                    center=center,
                    half=half,
                    step=1.0,
                    zone=True,
                    lo_active=l_act,
                    hi_active=h_act,
                    order_lo=order_lo,
                    order_hi=order_hi,
                ),
                Channel("U", "pct", "direct", 0.0, 100.0, 15.0, step=5.0),
            ],
        )

    def _tick(k: int, y: float = 50.0):
        return [
            Event(tag, kind, float(k), float(k), float(x), True)
            for tag, kind, x in (
                ("Y", "pv", y),
                ("Y", "ref", 50.0),
                ("U", "accepted", 50.0),
                ("U", "actual", 50.0),
                ("U", "authority", 1.0),
                ("U", "ack", 1.0),
                ("U", "requested_fraction", 0.0),
            )
        ]

    events = sum((_tick(k) for k in range(129)), [])
    act_tick = _tick(129)

    # 1, 2, 3. Contract x canonical_cv_range x (lo_active, hi_active) matrix
    for wo_in, ba_in, exp_sd in ((False, False, 6), (True, False, 7), (True, True, 9)):
        cfg = M4Config(
            size="tiny",
            window=128,
            archive=0,
            deadband=0.0,
            work_order_input=wo_in,
            bound_active_input=ba_in,
        )
        assert cfg.spec_dim == exp_sd
        net = DirectPolicy(cfg).eval()
        with torch.no_grad():
            net.read.weight.normal_(0.0, 0.25)
            net.out[-1].weight.normal_(0.0, 0.25)

        for canon in (False, True):
            for l_act, h_act in ((True, False), (False, True), (True, True), (None, None)):
                s = _site(l_act, h_act, center=48.0, half=12.0)
                is_onesided = (l_act is False) or (h_act is False)
                if exp_sd < 9 and is_onesided:
                    with pytest.raises(ValueError, match="one-sided"):
                        manifest(s, spec_dim=exp_sd, canonical_cv_range=canon)
                    with pytest.raises(ValueError, match="one-sided"):
                        AIO(net, device="cpu", canonical_cv_range=canon).initialize(s, events, start=0.0, n_ticks=129)
                    continue

                _, _, _, spec, _ = manifest(s, spec_dim=exp_sd, canonical_cv_range=canon)
                if exp_sd == 9:
                    exp_l = 0.0 if l_act is None else (1.0 if l_act else -1.0)
                    exp_h = 0.0 if h_act is None else (1.0 if h_act else -1.0)
                    assert spec[0, 7].item() == exp_l and spec[0, 8].item() == exp_h
                    if l_act is False:
                        assert spec[0, 0].item() == -16.0
                    if h_act is False:
                        assert spec[0, 1].item() == 16.0

                # Path A: Raw 129-tick Event stream -> AIO.initialize -> AIO.act(tick 129)
                a_ev = AIO(net, device="cpu", canonical_cv_range=canon)
                a_ev.initialize(s, events, start=0.0, n_ticks=129)
                d_ev = a_ev.act(act_tick, now_s=129.0)
                assert d_ev["status"] == "SHADOW", f"unexpected status on {(exp_sd, canon, l_act, h_act)}: {d_ev}"

                # Path B: Standalone asof() pre-aligned tensor -> AIO.initialize -> AIO.act(tick 129)
                tape129, gates129, states129 = asof(s, events, 0.0, 129, return_state=True, canonical_cv_range=canon)
                assert gates129[-1] == []
                a_ten = AIO(net, device="cpu", canonical_cv_range=canon)
                a_ten.initialize(s, tape129, start=0.0, state=states129[-1])
                d_ten = a_ten.act(act_tick, now_s=129.0)
                assert d_ten["status"] == "SHADOW"
                assert d_ev["fraction"] == d_ten["fraction"], "Event vs tensor initialize action drift"

                # Path C: first_actions() on full 130-tick asof() tape matches tick-129 act()
                tape130, gates130 = asof(s, events + act_tick, 0.0, 130, canonical_cv_range=canon)
                d_fa = first_actions(net, s, tape130[1:][None], [gates130[-1]], archive=False, canonical_cv_range=canon)[0]
                assert d_fa["status"] == "SHADOW"
                assert torch.allclose(
                    torch.tensor(d_ev["fraction"]),
                    torch.tensor(d_fa["fraction"]),
                    atol=1e-6,
                )

    # 4. Separate instrument credible range [0, 100] vs one-sided work-order bound order_lo=40 (>= 40)
    cfg9 = M4Config(size="tiny", window=128, archive=0, deadband=0.0, work_order_input=True, bound_active_input=True)
    net9 = DirectPolicy(cfg9).eval()
    s_sep = _site(True, False, lo=0.0, hi=100.0, order_lo=40.0)
    for canon in (False, True):
        _, _, _, spec_sep, _ = manifest(s_sep, spec_dim=9, canonical_cv_range=canon)
        # center=50, half=50 -> order_lo=40 maps to (40-50)/50 = -0.20, hi unbounded = +16.0
        assert abs(spec_sep[0, 0].item() - (-0.2)) < 1e-6
        assert spec_sep[0, 1].item() == 16.0
        assert spec_sep[0, 7].item() == 1.0 and spec_sep[0, 8].item() == -1.0

        a_sep = AIO(net9, device="cpu", canonical_cv_range=canon)
        a_sep.initialize(s_sep, events, start=0.0, n_ticks=129)
        # pv=38.0 is BELOW order_lo=40.0 (needs corrective steering) yet VALID inside thermometer [0, 100]!
        d_38 = a_sep.act(_tick(129, y=38.0), now_s=129.0)
        assert d_38["status"] == "SHADOW", f"pv=38 inside [0,100] rejected: {d_38}"
        # Corrupt sensor reading outside [0, 100] MUST still be rejected with Y:pv_ref!
        d_bad_lo = a_sep.act(_tick(130, y=-5.0), now_s=130.0)
        assert d_bad_lo["status"] == "NO_ACTION" and "Y:pv_ref" in d_bad_lo["reason"]
        d_bad_hi = a_sep.act(_tick(131, y=105.0), now_s=131.0)
        assert d_bad_hi["status"] == "NO_ACTION" and "Y:pv_ref" in d_bad_hi["reason"]

    # Invalid order bounds rejected cleanly
    with pytest.raises(ValueError, match="order_lo"):
        Channel("Y", "C", "cv", 0.0, 100.0, 15.0, step=1.0, zone=True, order_lo=-1.0)
    with pytest.raises(ValueError, match="eff_order_lo < eff_order_hi"):
        Channel("Y", "C", "cv", 0.0, 100.0, 15.0, step=1.0, zone=True, order_lo=70.0, order_hi=60.0)
    with pytest.raises(ValueError, match="Non-CV"):
        Channel("U", "pct", "direct", 0.0, 100.0, 15.0, step=5.0, order_lo=10.0)


def test_bf16_autocast_archive_order_and_cross_loop_modes() -> None:
    """Regression: all archive_order modes (none+valid, last, age_gate, age_scan) and
    cross_loop modes (act_hop, ctx_hop) + dv_fast_path + F_SPEC_V3=9 run cleanly under BF16 autocast."""
    torch.manual_seed(515)
    b, c, m, w, k_arc = 2, 3, 2, 16, 2
    hist = torch.randn(b, w + 1, c + m, 10)
    hist[..., 1] = 1.0
    hist[..., 2] = 0.0
    arc = torch.randn(b, k_arc, w + 1, c + m, 10)
    arc[..., 1] = 1.0
    arc[..., 2] = 0.0
    dt = torch.full((b,), 5.0)
    prior = torch.zeros(b, c, m, 3)
    prior[..., 0] = 1.0
    prior[..., 1] = 1.0
    prior[..., 2] = 1.0
    spec = torch.zeros(b, c + m, 9)
    spec[:, :c, 0] = -1.0
    spec[:, :c, 1] = 1.0
    spec[:, :c, 2] = 0.1
    spec[:, :c, 3] = 1.0
    spec[:, :c, 7] = 1.0
    spec[:, :c, 8] = 1.0
    spec[:, c:, 0] = -1.0
    spec[:, c:, 1] = 1.0
    spec[:, c:, 2] = 0.2
    fast = fast_inputs(hist[:, -6:], spec, c, spec_dim=9)[:, None]
    arc_valid = torch.tensor([[1.0, 1.0], [1.0, 0.0]])

    for ao in ("none", "last", "age_gate", "age_scan"):
        for cl in ("act_hop", "context_hop"):
            cfg = M4Config(
                size="tiny",
                window=w,
                patch=8,
                refresh=8,
                fast=5,
                archive=k_arc,
                archive_order=ao,
                cross_loop=cl,
                dv_fast_path=True,
                work_order_input=True,
                bound_active_input=True,
            )
            net = DirectPolicy(cfg)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = net(hist, dt, prior, fast, arc, archive_valid=arc_valid)
            assert out.shape == (b, 1, m) and torch.isfinite(out).all()
            out.sum().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)


def test_minimal_self_derived_handoff_requested_fraction_and_arrival() -> None:
    """Minimal site interface: omit `arrival` (defaults to `sample`) and omit `requested_fraction`
    (auto-derived from consecutive `accepted` increments in shadow/replay, or from remembered closed-loop
    action when `closed_loop=True`), while explicit `requested_fraction` always takes precedence."""
    torch.manual_seed(17)
    net = DirectPolicy(M4Config(size="tiny", window=16)).eval()
    site = dict(
        revision="minimal-site",
        dt=1.0,
        edges=[[[1, 1, 1]]],
        fields=[
            Channel("Y", "pct", "cv", 0.0, 100.0, 5.0, 50.0, 50.0, 1.0),
            Channel("U", "pct", "direct", 0.0, 100.0, 5.0, 50.0, 50.0, 5.0),
        ],
    )
    # Build dict events omitting `arrival` and `requested_fraction`, ramping U from 50 -> 52.5 (+0.5 step) at t=16
    raw_events = []
    for t in range(17):
        u_val = 50.0 if t < 16 else 52.5
        raw_events.extend(
            [
                {"tag": "Y", "kind": "pv", "sample": float(t), "v": 45.0, "good": True},
                {"tag": "Y", "kind": "ref", "sample": float(t), "v": 55.0, "good": True},
                {"tag": "U", "kind": "accepted", "sample": float(t), "v": u_val, "good": True},
                {"tag": "U", "kind": "authority", "sample": float(t), "v": 1.0, "good": True},
                {"tag": "U", "kind": "ack", "sample": float(t), "v": 1.0, "good": True},
            ]
        )
    tape, gates = asof(site, raw_events, 0.0, 17)
    assert all(not g for g in gates)
    # Column 3 on MV row (index 1) must auto-derive (52.5 - 50.0) / 5.0 == +0.5 at t=16 and 0.0 at t=15!
    assert abs(float(tape[15, 1, 3]) - 0.0) < 1e-6
    assert abs(float(tape[16, 1, 3]) - 0.5) < 1e-6

    # Shadow mode act() matches asof() auto-derivation and stays idempotent on same-tick call
    aio_shadow = AIO(net)
    aio_shadow.initialize(site, raw_events, n_ticks=17)
    d16 = aio_shadow.act(None, now_s=16.0)
    assert d16["status"] == "SHADOW"
    assert aio_shadow.act(None, now_s=16.0) == d16
    ev17 = [
        {"tag": "Y", "kind": "pv", "sample": 17.0, "v": 46.0, "good": True},
        {"tag": "U", "kind": "accepted", "sample": 17.0, "v": 50.0, "good": True},
    ]
    d17 = aio_shadow.act(ev17, now_s=17.0)
    assert d17["status"] == "SHADOW"
    assert abs(float(aio_shadow._hist[0, -1, 1, 3]) - (-0.5)) < 1e-6

    # Closed-loop mode remembers its own last emitted fraction when DCS freezes accepted at t=17
    aio_cl = AIO(net, closed_loop=True)
    aio_cl.initialize(site, raw_events, n_ticks=17)
    d_cl16 = aio_cl.act(None, now_s=16.0)
    assert d_cl16["status"] == "SHADOW"
    emitted_frac = float(d_cl16["fraction"][0])
    d_cl17 = aio_cl.act(
        [
            {"tag": "Y", "kind": "pv", "sample": 17.0, "v": 46.0, "good": True},
            {"tag": "U", "kind": "accepted", "sample": 17.0, "v": 52.5, "good": True},
        ],
        now_s=17.0,
    )
    assert d_cl17["status"] == "SHADOW"
    assert abs(float(aio_cl._hist[0, -1, 1, 3]) - emitted_frac) < 1e-5





