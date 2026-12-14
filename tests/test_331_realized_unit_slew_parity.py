"""Regression tests for #331: unified MV unit-slew denominator across encoder, deploy controller,
rollout collector, replay buffer, and Tree-RL branches for both `capped_v1` and `nominal_v2`."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import aio.m2_train as tr
import hflash
from aio.m2_env import OmniPathologyEnvFactory
from aio.m2_net import MF_M3, encode_public_obs_m2, resolve_mv_unit_slew
from aio.m3_net import AIOM3Controller, AIOM3Net
from aio.nodiff_env import ReadyBatch
from hflash.protocol.obs import build_obs


@pytest.mark.parametrize("version", ["capped_v1", "nominal_v2"])
def test_331_verbatim_deploy_vs_collector_and_replay_parity_at_pinned_mv(version: str) -> None:
    """Verbatim #331 reproducer (`check45-scale.py`) on `ticket=20261334` unit 74:
      - In BOTH `capped_v1` and `nominal_v2`, deploy `AIOM3Controller.act`, collector
        `collect_base_and_tree_m2` forward step, belief `mv_real_tot_ring`, AND replay buffer
        `ep['mv_du_real']` all record `-5.142744` (never `-6.58e11`!) with `0.0` diff in `mv_du_real`,
        `mv_du_real_valid`, belief ring, and `< 1e-6` policy proposal diff."""
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    f = OmniPathologyEnvFactory(size_weights=((12, 5, 1.0),), batch_by_size={(12, 5): 96}, mech_prob=0.0)
    b = f._build_from_cfg(f._export_cfg(), 20261334).batch.select_units([74]).to("cpu")

    class _Held(AIOM3Net):
        def start(self) -> None:
            self.calls: list[tuple[torch.Tensor, ...]] = []

        def forward_step(self, *args, **kwargs):  # type: ignore[override]
            z = super().forward_step(*args, **kwargs)
            du = kwargs.get("mv_du_real")
            v = kwargs.get("mv_du_real_valid")
            assert du is not None and v is not None and z[-1].belief is not None
            self.calls.append(tuple(t.detach().cpu().clone().float() for t in (du, v, z[0], z[-1].belief.mv_real_tot_ring[:, -1])))
            return (torch.zeros_like(z[0]), *z[1:])

    torch.manual_seed(57)
    net = _Held(
        d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64,
        lags=(1, 2, 4, 8, 12), max_lag=12, use_belief=True, slew_coord_version=version,
    ).eval()
    ctl = AIOM3Controller(net, device=cpu, amp=False)
    ctl.reset(SimpleNamespace(units="normalized"))
    net.start()
    H = 136
    s = hflash.reset(b)
    pinned_hits: list[tuple[int, int]] = []
    with torch.no_grad():
        for k in range(H):
            o = hflash.observe(b, s, k, units="normalized")
            cmd = ctl.act(o)
            assert float(cmd.abs().max().item()) == 0.0
            t_pin = (o["mv_hi"] == o["mv_lo"]) & (o["mv_mask"] > 0.5) & (o["mv_prev_ach_known"] > 0.5)
            g_mv = (o["mv_achieved"] - o["mv_prev_achieved"]).abs()
            if bool((t_pin & (g_mv > 1e-6)).any().item()) and not bool(s.tripped[0]):
                pinned_hits.append((k, int((g_mv * t_pin).argmax().item())))
            s, _ = hflash.step(b, s, torch.zeros_like(s.u), k)

    assert len(pinned_hits) >= 1
    h_idx, j_slot = pinned_hits[0]
    deploy = [torch.cat(x) for x in zip(*net.calls)]

    net.start()
    ready = ReadyBatch(
        batch=b, teacher=None, dims=(12, 5), is_mech=False, seed=20261334,
        stay_windows=1, unpaired=torch.zeros(1, dtype=torch.bool),
    )
    ep = tr.collect_base_and_tree_m2(
        ready, net, steps=H, device=cpu, amp=False, mode="policy", base_noise_scale=0.0,
        pair_drop_prob=0.0, pair_sign_prob=0.0, do_tree=False,
        rng=torch.Generator().manual_seed(11), sim_device="cpu",
    )
    assert float(ep["a_exec"].abs().max().item()) == 0.0
    train = [torch.cat(x) for x in zip(*net.calls)]

    # Exact parity at pinned step h_idx and across entire horizon!
    assert float(deploy[0][h_idx, j_slot].item()) == pytest.approx(-5.142744, abs=1e-4)
    assert float(train[0][h_idx, j_slot].item()) == pytest.approx(-5.142744, abs=1e-4)
    assert float(ep["mv_du_real"][0, h_idx, j_slot].item()) == pytest.approx(-5.142744, abs=1e-4)
    assert float((deploy[0] - train[0]).abs().max().item()) == 0.0
    assert float((deploy[1] - train[1]).abs().max().item()) == 0.0
    assert float((deploy[3] - train[3]).abs().max().item()) == 0.0
    assert float((ep["mv_du_real"][0] - train[0]).abs().max().item()) == 0.0
    assert float((deploy[2].tanh() - train[2].tanh()).abs().max().item()) < 1e-6


def test_331_untrusted_zero_denominator_marks_invalid_instead_of_1e9_explosion() -> None:
    """When neither `mv_slew` nor `mv_slew_nom` yields a positive denominator (`<= 1e-9` or missing),
    `resolve_mv_unit_slew` flags `has_trusted_denom=False` so controller & encoder mark realized
    displacement invalid (`0.0`) rather than dividing by `1e-9`."""
    torch.set_num_threads(1)
    o = torch.ones(1, 1)
    z = torch.zeros(1, 1)
    pkt = build_obs(
        y=z, prev_y=z, target=z, prev_target=z, lo=-o, hi=o, scale=o, tol=o,
        cv_mask=o, cv_is_tracked=o, cv_is_zone=z, cv_is_dv=z, cv_known=o, cv_age=z, cv_priority=o,
        u=torch.tensor([[0.25]]), prev_u=torch.tensor([[0.25]]),
        u_lo=torch.tensor([[0.25]]), u_hi=torch.tensor([[0.25]]),
        slew=z, mv_mask=o, pairing=o[..., None], gain_sign=o, dt=o[:, 0], units="physical",
        mv_achieved=torch.tensor([[0.10]]), mv_prev_achieved=torch.tensor([[0.25]]),
        mv_ach_known=o, mv_prev_ach_known=o,
    )
    for drop_nom in (False, True):
        p = dict(pkt)
        if drop_nom:
            p.pop("mv_slew_nom", None)
        den, ok = resolve_mv_unit_slew(p, use_nominal_slew=False)
        assert not bool(ok.item())
        assert float(den.item()) == 1.0
        _, mv_f, *_ = encode_public_obs_m2(p, units="physical", mv_dim=MF_M3, use_nominal_slew=False)
        assert torch.isfinite(mv_f).all()
        assert float(mv_f[0, 0, 13].item()) == 0.0  # u_ach_gap_slew masked to 0 when denom untrusted!

        net = AIOM3Net(
            d=32, n_layers=1, n_heads=4, d_pair=8, n_plan_iters=1, window=16,
            lags=(1, 2, 4), max_lag=4, use_belief=True, slew_coord_version="capped_v1",
        ).eval()
        seen: list[tuple[torch.Tensor, torch.Tensor]] = []
        orig = net.forward_step

        def _spy(*a, **kw):  # type: ignore[no-untyped-def]
            seen.append((kw["mv_du_real"].clone(), kw["mv_du_real_valid"].clone()))
            return orig(*a, **kw)

        net.forward_step = _spy  # type: ignore[method-assign]
        ctl = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
        ctl.reset(SimpleNamespace(units="physical"))
        ctl.act(p)
        assert float(seen[-1][0].abs().max().item()) == 0.0
        assert float(seen[-1][1].abs().max().item()) == 0.0
