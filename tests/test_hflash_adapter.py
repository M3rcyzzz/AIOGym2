"""Tests for `aio/hflash_adapter.py`: differentiable packet conversion, PrivCritic feature
alignment with live `delay_buffer` gradients, TBPTT backprop on linear & mechanistic batches
(`qtank`, `fccu`) using real `AIO` / `SeqAIO` + `PrivCritic`, and `AIOGym-Bench H5` evaluation."""
from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys

import pytest
import torch

import hflash
from aio import interface as IF
from aio import net as N
from aio import seqnet as SQ
from aio.frame import canonical
from aio.hflash_adapter import (
    HflashPolicyAdapter,
    obs_to_aio_packet,
    packet,
    physics_state_to_priv_features,
    policy,
)
from hflash.bench.scale import BENCH_VERSION, SCORECARD_SCHEMA


# ==============================================================================
# 1. Lossless, differentiable `obs_to_aio_packet` across 12x5 / 24x10 / 48x20
# ==============================================================================
@pytest.mark.parametrize("dims_tag,expected_len", [("12x5", 234), ("24x10", 588), ("48x20", 1656)])
def test_obs_to_aio_packet_normalized_and_physical_exact_match(dims_tag: str, expected_len: int):
    b = hflash.build(2, seed=101, dims=dims_tag, family="standard_v2", permute_slots=True)
    st = hflash.reset(b)
    st, _ = hflash.step(b, st, torch.full((2, b.nmv), 0.15), 0)

    obs_n = hflash.observe(b, st, 1, units="normalized")
    obs_p = hflash.observe(b, st, 1, units="physical")

    pkt_n = obs_to_aio_packet(obs_n)
    pkt_p = obs_to_aio_packet(obs_p)

    assert pkt_n.shape == (2, expected_len)
    assert pkt_p.shape == (2, expected_len)
    assert IF.shape(pkt_n.shape[-1]) == (b.ncv, b.nmv)
    assert torch.isfinite(pkt_n).all() and torch.isfinite(pkt_p).all()
    assert torch.allclose(pkt_n, pkt_p, atol=1e-5, rtol=1e-5)

    # Differentiability check through obs -> packet
    obs_g = dict(obs_n)
    obs_g["cv_value"] = obs_n["cv_value"].detach().clone().requires_grad_(True)
    obs_g["mv_pos"] = obs_n["mv_pos"].detach().clone().requires_grad_(True)
    pkt_g = obs_to_aio_packet(obs_g, units="normalized")
    pkt_g.sum().backward()
    assert obs_g["cv_value"].grad is not None and float(obs_g["cv_value"].grad.abs().sum()) > 0.0
    assert obs_g["mv_pos"].grad is not None and float(obs_g["mv_pos"].grad.abs().sum()) > 0.0


def test_obs_to_aio_packet_mechanistic_fccu_physical_vs_normalized_match():
    """Verify obs_to_aio_packet maps true engineering physical Obs (~1011 K on fccu) identically to normalized Obs."""
    b = hflash.build_mech(2, seed=107, plants=("fccu",), dims="compact", nseg=2, permute_slots=True)
    st = hflash.reset(b)
    st, _ = hflash.step(b, st, torch.zeros(2, b.nmv, dtype=b.dtype), 0)
    obs_n = hflash.observe(b, st, 1, units="normalized")
    obs_p = hflash.observe(b, st, 1, units="physical")
    assert float(obs_p["cv_value"].max()) > 900.0  # true engineering Kelvin scale
    pkt_n = obs_to_aio_packet(obs_n)
    pkt_p = obs_to_aio_packet(obs_p)
    assert torch.allclose(pkt_n, pkt_p, atol=1e-4, rtol=1e-4)


def test_obs_to_aio_packet_masks_unknown_readings_in_physical_mode():
    b = hflash.build(2, seed=202, dims="12x5", family="standard_v2", permute_slots=False)
    fault = hflash.FaultSpec.from_single(batch_size=2, ncv=12, nmv=5, kind="bad", k0=0, dur=5, row_idx=0)
    bf = b.with_faults(fault)
    st = hflash.reset(bf)
    st, _ = hflash.step(bf, st, torch.zeros(2, 5), 0)

    obs_n = hflash.observe(bf, st, 1, units="normalized")
    obs_p = hflash.observe(bf, st, 1, units="physical")
    assert float(obs_p["cv_known"][:, 0].max()) == 0.0

    pkt_n = obs_to_aio_packet(obs_n)
    pkt_p = obs_to_aio_packet(obs_p)
    assert torch.allclose(pkt_n, pkt_p, atol=1e-5)
    cv_p, _, _ = IF.split(pkt_p)
    # Unknown row 0 must publish exact 0 for error (slot 0), delta (slot 1), and known (slot 7)
    assert torch.all(cv_p[:, 0, 0] == 0.0)
    assert torch.all(cv_p[:, 0, 1] == 0.0)
    assert torch.all(cv_p[:, 0, 7] == 0.0)


# ==============================================================================
# 2. `physics_state_to_priv_features`: exact PrivCritic shapes & live delay_buffer grad
# ==============================================================================
@pytest.mark.parametrize("kind", ["linear", "qtank", "fccu"])
def test_physics_state_to_priv_features_shapes_and_live_delay_buffer_grad(kind: str):
    if kind == "linear":
        b = hflash.build(2, seed=303, dims="12x5", family="long_delay_rhp", permute_slots=True)
    else:
        b = hflash.build_mech(2, seed=303, plants=(kind,), dims="12x5", nseg=3, permute_slots=True)

    critic = N.PrivCritic(heads=2, d=64, layers=1, nheads=4)
    st = hflash.reset(b)
    # Run 3 differentiable steps with a leaf action tensor so `st.buf` (`delay_buffer`), `yt`, `mx` are live
    a0 = torch.full((b.n, b.nmv), 0.1, dtype=b.dtype, requires_grad=True)
    for k in range(3):
        st, _ = hflash.step(b, st, a0 if k == 0 else torch.zeros_like(a0), k)

    # Confirm delay_buffer itself receives live gradient from PrivCritic(physics_state_to_priv_features(...))
    st.buf.retain_grad()
    feats = physics_state_to_priv_features(b, st, 3)
    cv_f, mv_f, edge_f, cm, mm, g = feats

    assert cv_f.shape == (b.n, b.ncv, N.PRIV_CV)
    assert mv_f.shape == (b.n, b.nmv, N.PRIV_MV)
    assert edge_f.shape == (b.n, b.ncv, b.nmv, N.PRIV_EDGE)
    assert cm.shape == (b.n, b.ncv)
    assert mm.shape == (b.n, b.nmv)
    assert g.shape == (b.n, N.PRIV_G)
    assert all(torch.isfinite(x).all() for x in feats)

    v_out = critic(*feats)
    assert v_out.shape == (b.n, 2) and torch.isfinite(v_out).all()
    v_out.sum().backward()

    assert st.buf.grad is not None and torch.isfinite(st.buf.grad).all()
    assert float(st.buf.grad.abs().sum()) > 0.0, f"{kind}: PrivCritic lost live autograd through delay_buffer!"
    assert a0.grad is not None and torch.isfinite(a0.grad).all()
    assert float(a0.grad.abs().sum()) > 0.0, f"{kind}: PrivCritic lost live autograd back to earlier action a0!"


# ==============================================================================
# 3. Real `AIO` and `SeqAIO` + `PrivCritic` forward & truncated-BPTT on linear, qtank, fccu
# ==============================================================================
@pytest.mark.parametrize("net_kind", ["aio", "seqaio"])
@pytest.mark.parametrize("batch_kind", ["linear", "qtank", "fccu"])
def test_real_networks_and_priv_critic_truncated_bptt_gradient_flow(net_kind: str, batch_kind: str):
    torch.manual_seed(42)
    if batch_kind == "linear":
        b = hflash.build(2, seed=404, dims="12x5", family="standard_v2", permute_slots=True)
    else:
        b = hflash.build_mech(2, seed=404, plants=(batch_kind,), dims="12x5", nseg=3, permute_slots=True)

    if net_kind == "aio":
        net = N.AIO(stats=True)
    else:
        net = SQ.SeqAIO(asked="d32,l1,h4,m4,g1,q1,r1", w=8)
    critic = N.PrivCritic(heads=2, d=64, layers=1, nheads=4)
    net.train()
    critic.train()

    st = hflash.reset(b)
    h = None
    prev = torch.zeros(b.n, b.nmv, dtype=torch.float32)
    gcfg = hflash.GradConfig(mv_ste="anti_windup", stop_ste=True)

    # Truncated BPTT: 2 chunks of 3 steps each, cutting sim + recurrent state between chunks
    for chunk in range(2):
        net.zero_grad(set_to_none=True)
        critic.zero_grad(set_to_none=True)
        st = hflash.detach_state(st)
        if h is not None:
            h = h.detach()
        prev = prev.detach()

        loss_total = torch.zeros((), dtype=torch.float32)
        for step_i in range(3):
            k = chunk * 3 + step_i
            obs = hflash.observe(b, st, k, units="normalized")
            pkt = obs_to_aio_packet(obs, units="normalized")
            o, s = canonical(pkt)
            mean, _, mask, _, h = net.steps(o[:, None], prev[:, None], h)
            a_can = torch.tanh(mean[:, 0]) * mask[:, 0]
            prev = a_can
            a_plant = a_can * s
            st, out = hflash.step(b, st, a_plant, k, grad_cfg=gcfg)
            loss_total = loss_total + out.loss.mean()

        # Bootstrap terminal state through PrivCritic on live PhysicsState
        priv_feats = physics_state_to_priv_features(b, st, (chunk + 1) * 3)
        v_term = critic(*priv_feats).mean()
        (loss_total + 0.1 * v_term).backward()

        net_grads = [p.grad for p in net.parameters() if p.grad is not None]
        crit_grads = [p.grad for p in critic.parameters() if p.grad is not None]
        assert len(net_grads) > 0 and all(torch.isfinite(g).all() for g in net_grads)
        assert sum(float(g.abs().sum()) for g in net_grads) > 0.0, f"{net_kind}/{batch_kind}: zero actor grad"
        assert len(crit_grads) > 0 and all(torch.isfinite(g).all() for g in crit_grads)
        assert sum(float(g.abs().sum()) for g in crit_grads) > 0.0, f"{net_kind}/{batch_kind}: zero critic grad"


# ==============================================================================
# 4. `HflashPolicyAdapter` + `PublicRunner` + `FrozenScale` + CLI plugin evaluation
# ==============================================================================
@pytest.mark.parametrize("net_kind", ["aio", "seqaio"])
def test_hflash_policy_adapter_public_runner_and_frozen_scale(net_kind: str):
    torch.manual_seed(7)
    net = N.AIO(stats=True) if net_kind == "aio" else SQ.SeqAIO(asked="d32,l1,h4,m4,g1,q1,r1", w=8)
    adapter = HflashPolicyAdapter(net)
    assert adapter.PRIVILEGED is False

    # Test on BOTH a linear 12x5 batch AND a compact mechanistic fccu batch (auto-padded cleanly!)
    b_lin = hflash.build(2, seed=505, dims="12x5", family="standard_v2", permute_slots=True)
    b_mech = hflash.build_mech(2, seed=506, plants=("fccu",), dims="compact", nseg=3)
    steps = 12

    for tag, batch in (("linear-12x5", b_lin), ("mech-fccu-compact", b_mech)):
        refs = hflash.compute_frozen_oracle_anchor(
            [batch],
            steps=steps,
            oracle_cfg=dict(horizon=10, iters=3, every=2),
            exact_cfg=dict(horizon=14),
            include_hold=True,
            suite_name=f"adapter-{tag}",
        )
        scale = hflash.FrozenScale.from_refs_dict(refs)
        res = hflash.PublicRunner().run([batch], adapter, steps=steps)
        assert res.privileged is False
        assert torch.isfinite(res.unit_losses).all()
        card = scale.scorecard(
            res.unit_losses,
            safe_pct=res.safe_pct,
            in_spec_pct=res.in_spec_pct,
            controller=f"adapter-{net_kind}",
            privileged=res.privileged,
            official=False,
        )
        assert card["schema"] == SCORECARD_SCHEMA
        assert card["version"] == BENCH_VERSION
        assert card["privileged"] is False
        assert math.isfinite(card["aiogym_score"]) and math.isfinite(card["mean_loss"])


def test_plugin_entry_cli_eval_with_real_checkpoint(tmp_path: pathlib.Path):
    torch.manual_seed(11)
    net = SQ.SeqAIO(asked="d32,l1,h4,m4,g1,q1", w=8)
    ckpt_path = tmp_path / "tiny_seqaio.pt"
    torch.save(
        {
            "model": {"actor": net.actor.state_dict(), "pairs": net.pairs.state_dict()},
            "config": {"trainer": "seq", "probe": 0.0, "unpaired": 0.0},
            "iter": 1,
        },
        ckpt_path,
    )

    # Direct Python factory tests for both `:policy` and `:packet`
    ctl_pol, meta_pol = policy(str(ckpt_path), device="cpu")
    assert isinstance(ctl_pol, HflashPolicyAdapter) and meta_pol["privileged"] is False
    ctl_pkt, meta_pkt = packet(str(ckpt_path), device="cpu")
    assert isinstance(ctl_pkt, HflashPolicyAdapter) and meta_pkt["privileged"] is False

    # End-to-end CLI invocation: `python -m hflash.bench eval --ctl aio.hflash_adapter:policy --arg <ckpt>`
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "hflash.bench",
            "eval",
            "--suite",
            "synth-12x5",
            "--ctl",
            "aio.hflash_adapter:policy",
            "--arg",
            str(ckpt_path),
            "--n",
            "2",
            "--windows",
            "1",
            "--steps",
            "10",
            "--seed",
            "606",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    card = json.loads(proc.stdout)
    assert card["schema"] == SCORECARD_SCHEMA
    assert card["version"] == BENCH_VERSION
    assert card["privileged"] is False
    assert math.isfinite(card["aiogym_score"])
