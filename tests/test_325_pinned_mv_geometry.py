"""Regression tests for #325: pinned/degenerate MV box geometry, odd-mirror equivariance,
and exact physical/normalized parity across M.2 & M.3 controllers."""
from __future__ import annotations

import collections

import pytest
import torch

import hflash
from aio.m2_env import OmniPathologyEnvFactory
from aio.m2_net import AIOM2Controller, AIOM2Net, MF_M2, MF_M3, encode_public_obs_m2
from aio.m3_net import AIOM3Controller, AIOM3Net
from hflash.protocol.obs import PublicSpec, build_obs


def _tiny_m3(seed: int = 31) -> AIOM3Net:
    torch.manual_seed(seed)
    return AIOM3Net(
        d=32, n_layers=1, n_heads=4, d_pair=8, n_plan_iters=1, window=16,
        lags=(1, 2, 4), max_lag=4, use_belief=True, d_belief_node=16, d_belief_edge=8,
    ).eval()


def _tiny_m2(seed: int = 31) -> AIOM2Net:
    torch.manual_seed(seed)
    return AIOM2Net(
        d=32, n_layers=1, n_heads=4, d_pair=8, n_plan_iters=1, window=16,
        lags=(1, 2, 4), max_lag=4,
    ).eval()


@pytest.mark.parametrize("arch", ["m3", "m2"])
def test_325_verbatim_pinned_mv_mirror_and_reopen_equivariance(arch: str) -> None:
    """Verbatim #325 reproducer across M.3 and M.2 in both `physical` and `normalized` modes:
      - Pinned at exact point (`w=0, off=0`): `[mv_pos, slew_norm, head_lo, head_hi] == [0, 0, 0, 0]`
        with `mv_mask == 1.0`, zero action diff on free MV #2 during pinned steps AND after reopen.
      - Off pin (`w=0, off=+-0.05`): signed deviation preserved (not masked to 0), exact mirror
        equivariance (`diff < 1e-6`), and exact `physical == normalized` parity.
      - Open interval (`w=0.125, off=0`): exact mirror equivariance and bit-identical open geometry."""
    torch.set_num_threads(1)
    net = _tiny_m3(31) if arch == "m3" else _tiny_m2(31)
    ctl_cls = AIOM3Controller if arch == "m3" else AIOM2Controller
    mv_dim = MF_M3 if arch == "m3" else MF_M2
    o = torch.ones(1, 2)
    z = o * 0.0

    def view(d: float, w: float, units: str, offset: float = 0.0) -> dict:
        mid = torch.tensor([[0.25 * d, 0.0]])
        u = mid + torch.tensor([[offset * d, 0.0]])
        r = torch.tensor([[w, 1.0]])
        target = torch.tensor([[2.0, -1.0]])
        return build_obs(
            y=z, prev_y=z, target=target, prev_target=target, lo=z - 4.0, hi=z + 4.0,
            scale=o, tol=o, cv_mask=o, cv_is_tracked=o, cv_is_zone=z, cv_is_dv=z,
            cv_known=o, cv_age=z, cv_priority=o, u=u, prev_u=u, u_lo=mid - r, u_hi=mid + r,
            slew=0.125 * o, mv_mask=o, pairing=torch.eye(2)[None],
            gain_sign=torch.tensor([[d, 1.0]]), dt=o[:, 0], units=units,
        )

    @torch.no_grad()
    def call(d: float, w: float, units: str, off: float) -> tuple[torch.Tensor, torch.Tensor]:
        q = ctl_cls(net, device=torch.device("cpu"), amp=False)
        q.reset(PublicSpec(ncv=2, nmv=2, dt=1.0, units=units))
        packet = view(d, w, units, off)
        mv = encode_public_obs_m2(packet, units=units, mv_dim=mv_dim)[1]
        out = torch.stack([q.act(packet if k < 4 else view(d, 0.125, units)) for k in range(6)]).reshape(6, 2)
        return mv[0, 0], out * torch.tensor([d, 1.0])

    for w, off in ((0.125, 0.0), (0.0, 0.0), (0.0, 0.05), (0.0, -0.05)):
        outs_by_units = {}
        for units in ("physical", "normalized"):
            mv_p, a = call(1.0, w, units, off)
            mv_m, b = call(-1.0, w, units, off)
            assert torch.isfinite(mv_p).all() and torch.isfinite(mv_m).all()
            assert float((mv_p - mv_m).abs().max().item()) < 1e-6
            assert float((a - b).abs()[:4, 1].max().item()) < 1e-6
            assert float((a - b).abs()[4:].max().item()) < 1e-6
            assert float(mv_p[7].item()) == 1.0  # mv_mask stays active!
            if w == 0.0 and off == 0.0:
                assert mv_p[[0, 3, 4, 5]].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0], abs=1e-6)
            elif w == 0.0 and off > 0.0:
                assert float(mv_p[0].item()) > 0.5  # positive signed deviation preserved!
            elif w == 0.0 and off < 0.0:
                assert float(mv_p[0].item()) < -0.5  # negative signed deviation preserved!
            outs_by_units[units] = (mv_p, a)
        # Physical vs normalized exact parity
        assert float((outs_by_units["physical"][0] - outs_by_units["normalized"][0]).abs().max().item()) < 1e-5
        assert float((outs_by_units["physical"][1] - outs_by_units["normalized"][1]).abs().max().item()) < 1e-5


def test_325_near_zero_width_zero_slew_readback_prev_u_and_legacy_packets() -> None:
    """Covers approaching-zero widths (`1e-4`), zero nominal slew (`0.0`), realized readback (`mv_achieved`),
    `prev_u` in old open range, `units=None` auto-detection, and legacy `±1` packets without `mv_slew_nom`."""
    torch.set_num_threads(1)
    o = torch.ones(1, 2)
    z = o * 0.0

    for w, slew_val, prev_off, ach_off in (
        (0.0, 0.125, -0.06, -0.08),
        (1e-4, 0.125, 0.03, -0.02),
        (0.0, 0.0, 0.0, 0.0),
        (0.125, 0.125, -0.05, -0.02),
    ):
        for use_nom in (True, False):
            feats = {}
            for units in ("physical", "normalized"):
                for d in (1.0, -1.0):
                    mid = torch.tensor([[0.30 * d, 0.0]])
                    r = torch.tensor([[w, 1.0]])
                    u = mid
                    prev_u = mid + torch.tensor([[prev_off * d, 0.0]])
                    ach = mid + torch.tensor([[ach_off * d, 0.0]])
                    pkt = build_obs(
                        y=z, prev_y=z, target=o, prev_target=o, lo=z - 4.0, hi=z + 4.0,
                        scale=o, tol=o, cv_mask=o, cv_is_tracked=o, cv_is_zone=z, cv_is_dv=z,
                        cv_known=o, cv_age=torch.tensor([[2.0, 0.0]]), cv_priority=o,
                        u=u, prev_u=prev_u, u_lo=mid - r, u_hi=mid + r,
                        slew=torch.tensor([[slew_val, 0.125]]), mv_mask=o,
                        pairing=torch.eye(2)[None], gain_sign=torch.tensor([[d, 1.0]]),
                        dt=torch.tensor([5.0]), units=units,
                        mv_achieved=ach, mv_prev_achieved=ach,
                        mv_sat=torch.tensor([[-1.0 * d, 0.0]]), mv_ach_known=o, mv_prev_ach_known=o,
                    )
                    cv_f, mv_f, *_ = encode_public_obs_m2(pkt, units=units, mv_dim=MF_M3, use_nominal_slew=use_nom)
                    assert torch.isfinite(cv_f).all() and torch.isfinite(mv_f).all()
                    feats[(units, d)] = (cv_f, mv_f)
                # Mirror parity
                assert float((feats[(units, 1.0)][1] - feats[(units, -1.0)][1]).abs().max().item()) < 1e-5
            # Physical vs normalized parity
            assert float((feats[("physical", 1.0)][1] - feats[("normalized", 1.0)][1]).abs().max().item()) < 1e-5
            # Auto-detected units=None agrees on cv_age when slew_val > 0
            if slew_val > 0.0:
                mid = torch.tensor([[0.30, 0.0]])
                r = torch.tensor([[w, 1.0]])
                pkt_n = build_obs(
                    y=z, prev_y=z, target=o, prev_target=o, lo=z - 4.0, hi=z + 4.0,
                    scale=o, tol=o, cv_mask=o, cv_is_tracked=o, cv_is_zone=z, cv_is_dv=z,
                    cv_known=o, cv_age=torch.tensor([[2.0, 0.0]]), cv_priority=o,
                    u=mid, prev_u=mid, u_lo=mid - r, u_hi=mid + r,
                    slew=torch.tensor([[slew_val, 0.125]]), mv_mask=o,
                    pairing=torch.eye(2)[None], gain_sign=o, dt=torch.tensor([5.0]), units="normalized",
                )
                cv_auto, mv_auto, *_ = encode_public_obs_m2(pkt_n, units=None, mv_dim=MF_M3, use_nominal_slew=use_nom)
                cv_exp, mv_exp, *_ = encode_public_obs_m2(pkt_n, units="normalized", mv_dim=MF_M3, use_nominal_slew=use_nom)
                assert float((cv_auto - cv_exp).abs().max().item()) < 1e-6
                assert float((mv_auto - mv_exp).abs().max().item()) < 1e-6

    # Legacy normalized packet (fixed [-1, +1] without mv_slew_nom) remains backwards compatible
    pkt_leg = build_obs(
        y=z, prev_y=z, target=o, prev_target=o, lo=z - 4.0, hi=z + 4.0,
        scale=o, tol=o, cv_mask=o, cv_is_tracked=o, cv_is_zone=z, cv_is_dv=z,
        cv_known=o, cv_age=z, cv_priority=o, u=torch.tensor([[0.5, 0.5]]), prev_u=torch.tensor([[0.5, 0.5]]),
        u_lo=z, u_hi=o, slew=0.125 * o, mv_mask=o, pairing=torch.eye(2)[None],
        gain_sign=o, dt=o[:, 0], units="normalized",
    )
    del pkt_leg["mv_slew_nom"]
    _, mv_leg, *_ = encode_public_obs_m2(pkt_leg, units="normalized", mv_dim=MF_M2, use_nominal_slew=False)
    assert torch.isfinite(mv_leg).all()
    assert mv_leg[0, 0, [0, 4, 5]].tolist() == pytest.approx([0.0, 1.0, 1.0], abs=1e-6)


def test_325_envelope_ticket_20261334_zero_mirror_and_unit_violations() -> None:
    """Verbatim #325 envelope audit on `ticket=20261334` across 360 steps:
      - Zero reflection violations (> 1e-4) across ALL open (~71,904) AND ALL pinned (82) slots.
      - Zero physical-vs-normalized violations (> 1e-4) in BOTH `nominal_v2` and `capped_v1`."""
    torch.set_num_threads(1)
    f = OmniPathologyEnvFactory(size_weights=((12, 5, 1.0),), batch_by_size={(12, 5): 96}, mech_prob=0.0)
    b = f._build_from_cfg(f._export_cfg(), 20261334).batch
    st = hflash.reset(b)
    zero = torch.zeros_like(st.u)
    led: dict[tuple, list[torch.Tensor]] = collections.defaultdict(list)

    def flip(o: dict) -> dict:
        v = o.copy()
        for field in ("mv_pos", "mv_prev_pos", "mv_achieved", "mv_prev_achieved", "mv_sat", "gain_sign", "pair_sign"):
            if field in o:
                v[field] = -o[field]
        v["mv_lo"] = -o["mv_hi"]
        v["mv_hi"] = -o["mv_lo"]
        return v

    for k in range(360):
        o = hflash.observe(b, st, k, units="physical")
        z = hflash.observe(b, st, k, units="normalized")
        valid = (~st.tripped[:, None]) & (o["mv_mask"] > 0.5) & (o["gain_sign"].abs() > 0.5)
        pinned = o["mv_lo"] == o["mv_hi"]
        for nom in (True, False):
            a = encode_public_obs_m2(o, units="physical", mv_dim=MF_M3, use_nominal_slew=nom)[1]
            d = encode_public_obs_m2(flip(o), units="physical", mv_dim=MF_M3, use_nominal_slew=nom)[1]
            c = encode_public_obs_m2(z, units="normalized", mv_dim=MF_M3, use_nominal_slew=nom)[1]
            for label, mask in (("pinned", pinned & valid), ("open", (~pinned) & valid)):
                if bool(mask.any().item()):
                    for test_name, x in (("reflect", d), ("scale", c)):
                        err = (a - x).abs().amax(-1)[mask]
                        assert torch.isfinite(err).all()
                        led[(label, nom, test_name)].append(err)
        st, _ = hflash.step(b, st, zero, k)

    assert len(led) == 8
    for key, blocks in sorted(led.items()):
        vals = torch.cat(blocks)
        assert int((vals > 1e-4).sum().item()) == 0, f"{key}: max={float(vals.max())}"
    assert len(torch.cat(led[("pinned", True, "reflect")])) == 82
