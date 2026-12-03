"""Regression tests for SeqAIO.steps() and Controller.step() under torch.inference_mode()."""
import numpy as np
import torch

from aio import interface as I
from aio import net as N
from aio import seqnet as S


def _make_tiny_seq_net():
    torch.manual_seed(0)
    net = S.SeqAIO(asked="d32,l1,h2,m4,e4", w=8)
    net.eval()
    return net


def _make_packets(steps=6, ncv=3, nmv=2):
    g = np.random.default_rng(7)
    y = g.normal(size=ncv)
    u = g.uniform(0.3, 0.7, nmv)
    sp = y + 0.2 * g.normal(size=ncv)
    py, pu, psp = y.copy(), u.copy(), sp.copy()
    pkts = []
    for _ in range(steps):
        pkts.append(
            I.encode(
                values=y, previous=py, target=sp, last_target=psp,
                scale=np.ones(ncv), lower=sp - 1.0, upper=sp + 1.0, tracking=np.ones(ncv),
                command=u, last_command=pu, u_low=np.zeros(nmv), u_high=np.ones(nmv),
                slew=np.full(nmv, 0.05), pairing=list(range(nmv)), dt=60.0, sign=(1, -1),
            )
        )
        py, pu, psp = y.copy(), u.copy(), sp.copy()
        y = y + 0.05 * g.normal(size=ncv)
        u = np.clip(u + 0.01 * g.normal(size=nmv), 0.0, 1.0)
    return pkts


def test_seq_steps_inference_mode_parity_and_mode_switching():
    net_ref = _make_tiny_seq_net()
    net_inf = _make_tiny_seq_net()
    net_inf.load_state_dict(net_ref.state_dict())

    pkts = _make_packets(steps=6)
    obs_seq = [torch.as_tensor(p, dtype=torch.float32)[None, None] for p in pkts]
    prev0 = torch.zeros(1, 1, I.NMV)

    # Reference under torch.no_grad()
    h_ref, prev = None, prev0
    out_ref = []
    with torch.no_grad():
        for obs in obs_seq:
            mean, _, _, _, h_ref = net_ref.steps(obs, prev, h_ref)
            out_ref.append(mean.clone())
            prev = torch.tanh(mean)

    # Under torch.inference_mode() (previously crashed with Inference tensors do not track version counter)
    h_inf, prev = None, prev0
    out_inf = []
    with torch.inference_mode():
        for obs in obs_seq:
            mean, _, _, _, h_inf = net_inf.steps(obs, prev, h_inf)
            out_inf.append(mean.clone())
            prev = torch.tanh(mean)

    for r, i in zip(out_ref, out_inf):
        assert torch.allclose(r, i, atol=1e-6), f"max diff={(r - i).abs().max().item()}"

    # Switching from inference_mode back to no_grad on the same model/Room must not fail
    with torch.no_grad():
        mean_after, _, _, _, _ = net_inf.steps(obs_seq[-1], prev.clone(), h_inf.clone())
        assert torch.isfinite(mean_after).all()

    # In-place mutation of hidden inside inference_mode must not corrupt room cache
    with torch.inference_mode():
        h_mut = h_inf.clone()
        h_mut.zero_()
        mean_mut, _, _, _, _ = net_inf.steps(obs_seq[0], prev0, h_mut)
        assert torch.isfinite(mean_mut).all()


def test_public_controller_step_under_inference_mode():
    net = _make_tiny_seq_net()
    pkts = _make_packets(steps=4)
    ctl_ng = N.Controller(net)
    moves_ng = [ctl_ng.step(p) for p in pkts]

    ctl_im = N.Controller(net)
    with torch.inference_mode():
        moves_im = [ctl_im.step(p) for p in pkts]

    for a, b in zip(moves_ng, moves_im):
        assert np.allclose(a, b, atol=1e-6)
