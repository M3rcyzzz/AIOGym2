"""Regression tests for #313: fixed-origin public CV measurement alignment in OnlineBeliefModuleM3
and M.3 training/supervision across setpoint steps, band/scale changes, delayed analyzers, and plant switches."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import hflash
from aio import m2_train as tr
from aio.m2_net import AuxWorldHeadsM2, encode_public_obs_m2_dual
from aio.m3_net import AIOM3Controller, AIOM3Net
from hflash.protocol.obs import apply_permutation, build_obs


def _tiny_m3(seed: int = 31, window: int = 16) -> AIOM3Net:
    torch.manual_seed(seed)
    net = AIOM3Net(
        d=32,
        n_layers=1,
        n_heads=4,
        d_pair=8,
        n_plan_iters=1,
        window=window,
        lags=(1, 2, 4),
        max_lag=4,
        use_belief=True,
        d_belief_node=16,
        d_belief_edge=8,
    )
    net.eval()
    return net


def test_313_verbatim_four_trajectories_phys_vs_norm_parity_and_scale_mask() -> None:
    """Verbatim #313 4-trajectory test:
      - Rows 0..2 (SP step with constant y, SP step + y rise, stationary SP + y rise):
        `physical` and `normalized` match to `< 1e-6` even WITHOUT explicit `cv_meas`.
      - Row 3 (4x band change `1 -> 4`):
        * Without `cv_meas`: normalized stream cleanly masks the unmapped cross-scale diff (`0.0`).
        * With collector-provided `cv_meas` & `cv_meas_band`: ALL 4 rows match `physical` to `< 1e-6`!"""
    net = _tiny_m3(31)
    a = torch.ones(4, 1)
    z = a * 0.0

    def mk_obs(k: int, mode: str, with_meas: bool) -> dict:
        y = torch.tensor([[10.0], [11.0], [11.0], [11.0]]) if k else 10.0 * a
        r = torch.tensor([[13.0], [13.0], [10.0], [10.0]]) if k else 10.0 * a
        band = torch.tensor([[1.0], [1.0], [1.0], [4.0]]) if k else a
        o = build_obs(
            y=y, prev_y=10.0 * a, target=r, prev_target=10.0 * a, lo=z, hi=20.0 * a, scale=band,
            cv_mask=a, cv_is_tracked=a, cv_is_zone=z, cv_is_dv=z, cv_known=a, cv_age=z, cv_priority=a,
            u=0.5 * a, prev_u=0.5 * a, u_lo=z, u_hi=a, slew=0.125 * a, mv_mask=a,
            pairing=a[..., None], gain_sign=a, dt=a[:, 0], units=mode,
        )
        if with_meas and mode == "normalized":
            o["cv_meas"] = y.clone()
            o["cv_meas_band"] = band.clone()
        return o

    with torch.no_grad():
        for zero_pred in (True, False):
            for with_meas in (False, True):
                handles = []
                if zero_pred:
                    for mod in (net.belief_mod.pred_node, net.belief_mod.pred_edge):
                        handles.append(mod.register_forward_hook(lambda _m, _i, out: torch.zeros_like(out)))
                ev_in: list[torch.Tensor] = []
                handles.append(
                    net.belief_mod.cv_ev_proj.register_forward_pre_hook(
                        lambda _m, inp: ev_in.append(inp[0][:, -1].clone())
                    )
                )
                try:
                    recs = []
                    for mode in ("physical", "normalized"):
                        ctl = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
                        ctl.reset(SimpleNamespace(units=mode))
                        acts = []
                        for k in range(2):
                            p = mk_obs(k, mode, with_meas=with_meas)
                            acts.append(ctl.act(p))
                            ctl._prev_act = z.clone()
                        recs.append((ev_in[-1][:, 0, 0].clone(), torch.stack(acts)))
                finally:
                    for h in handles:
                        h.remove()

                err_phys, act_phys = recs[0]
                err_norm, act_norm = recs[1]
                # Rows 0, 1, 2 (SP change / y change at constant band) match bit-accurately in ALL modes!
                assert float((err_phys[:3] - err_norm[:3]).abs().max()) < 1e-6
                assert float((act_phys - act_norm).abs().max()) < 1e-6
                if zero_pred:
                    assert abs(float(err_phys[0])) < 1e-6
                    assert float(err_phys[1]) > 0.5 and float(err_norm[1]) > 0.5
                if with_meas:
                    # Row 3 (band 1 -> 4) also matches bit-accurately when collector supplies cv_meas!
                    assert float((err_phys - err_norm).abs().max()) < 1e-6
                else:
                    # Without cv_meas, unmapped scale change cleanly masks cross-scale residual to 0.0!
                    assert float(err_norm[3].abs()) == 0.0


def test_313_delayed_analyzer_across_sp_step_and_band_change() -> None:
    """Delayed analyzer (`cv_age=2`) arriving AFTER a setpoint step still recovers exact `(y(t_samp)-y(t_orig))/band(t_orig)`
    in both `physical` and `normalized` modes; an unmapped band change masks the cross-frame diff cleanly."""
    net = _tiny_m3(37)
    a = torch.ones(2, 1)
    z = a * 0.0

    # 4 steps (k=0,1,2,3):
    # - k=0: fresh sample y(0)=10 arrives (age=0, known=1), r=10, band=1
    # - k=1: SP steps r=14, no arrival (known=0, age=1); row 1 also widens band 1->4
    # - k=2: no arrival (known=0, age=2)
    # - k=3: delayed sample collected at t_samp=1 (y(1)=11.5) arrives with age=2 (known=1)
    y_seq = [10.0 * a, 10.0 * a, 10.0 * a, 11.5 * a]
    r_seq = [10.0 * a, 14.0 * a, 14.0 * a, 14.0 * a]
    kn_seq = [a, z, z, a]
    age_seq = [z, a, 2.0 * a, 2.0 * a]
    b_seq = [a, torch.tensor([[1.0], [4.0]]), torch.tensor([[1.0], [4.0]]), torch.tensor([[1.0], [4.0]])]

    with torch.no_grad():
        handles = [
            net.belief_mod.pred_node.register_forward_hook(lambda _m, _i, out: torch.zeros_like(out)),
            net.belief_mod.pred_edge.register_forward_hook(lambda _m, _i, out: torch.zeros_like(out)),
        ]
        ev_in: list[torch.Tensor] = []
        handles.append(
            net.belief_mod.cv_ev_proj.register_forward_pre_hook(
                lambda _m, inp: ev_in.append(inp[0][:, -1].clone())
            )
        )
        try:
            errs = {}
            for mode in ("physical", "normalized"):
                ctl = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
                ctl.reset(SimpleNamespace(units=mode))
                for k in range(4):
                    p = build_obs(
                        y=y_seq[k], prev_y=y_seq[max(0, k - 1)], target=r_seq[k], prev_target=r_seq[max(0, k - 1)],
                        lo=z, hi=20.0 * a, scale=b_seq[k],
                        cv_mask=a, cv_is_tracked=a, cv_is_zone=z, cv_is_dv=z,
                        cv_known=kn_seq[k], cv_age=age_seq[k], cv_priority=a,
                        u=0.5 * a, prev_u=0.5 * a, u_lo=z, u_hi=a, slew=0.125 * a, mv_mask=a,
                        pairing=a[..., None], gain_sign=a, dt=a[:, 0], units=mode,
                    )
                    ctl.act(p)
                    ctl._prev_act = z.clone()
                errs[mode] = ev_in[-1][:, 0, 0].clone()
        finally:
            for h in handles:
                h.remove()

    # Row 0 (SP stepped +4 while sample in flight, band fixed): exact physical == normalized!
    assert float(errs["physical"][0]) > 0.5
    assert abs(float(errs["physical"][0] - errs["normalized"][0])) < 1e-6
    # Row 1 (unmapped band widened 1 -> 4 while sample in flight): normalized cleanly masks to 0.0!
    assert float(errs["physical"][1]) > 0.5
    assert float(errs["normalized"][1].abs()) == 0.0


def test_313_zero_hidden_yt_leak_and_train_collect_base_tree_and_seq_step_parity() -> None:
    """Verify:
    1. `_extract_public_fixed_origin_cv` NEVER reads hidden `state.yt` and masks bad/dropped sensors to 0.
    2. `collect_episode_m2`, `train_base_step_m2`, and `train_tree_step_m2` thread fixed-origin `(cv_value, cv_band, cv_frame_id)`
       end-to-end with finite losses and exact `forward_seq == forward_step` parity across frame switches."""
    b = hflash.build(n=2, dims=(6, 3, 1, 1), family="standard_v2", seed=515, device="cpu", faults=0.0)
    st = hflash.reset(b)
    # Tamper hidden true output `yt` and mark channel 0 dropped on unit 0
    st.dropped[0, 0] = True
    st_tamp = st.clone()
    st_tamp.yt = st_tamp.yt + 123.45
    st_tamp.y[0, 0] = 999.0  # dropped sensor reading MUST remain masked to 0!

    y1, b1 = tr._extract_public_fixed_origin_cv(b, st, 0, device=torch.device("cpu"))
    y2, b2 = tr._extract_public_fixed_origin_cv(b, st_tamp, 0, device=torch.device("cpu"))
    assert torch.equal(y1, y2) and torch.equal(b1, b2)
    # Must match physical observe() (pre-phys_map) bit-for-bit!
    o_phys = hflash.observe(b, st, 0, units="physical", apply_phys_map=False)
    assert torch.allclose(y1, o_phys["cv_value"], atol=1e-6)
    assert torch.allclose(b1, o_phys["cv_band"] * o_phys["cv_mask"] + (1.0 - o_phys["cv_mask"]), atol=1e-6)

    # End-to-end M.3 collect (with plant switch_k=16) + base/tree train + forward_seq == forward_step parity
    from aio.nodiff_env import ReadyBatch

    dev = torch.device("cpu")
    net = _tiny_m3(61, window=128)
    net.train()
    ema = _tiny_m3(61, window=128)
    ema.load_state_dict(net.state_dict())
    aux = AuxWorldHeadsM2(d=32, d_pair_in=8, d_pair=8)
    ready = ReadyBatch(
        batch=b, teacher=None, dims=(6, 3), is_mech=False, seed=515,
        stay_windows=1, unpaired=torch.tensor([False, True], dtype=torch.bool),
    )
    rng = torch.Generator(device="cpu").manual_seed(77)
    ep = tr.collect_base_and_tree_m2(
        ready, net, steps=84, device=dev, mode="policy", amp=False,
        do_tree=False, replan_every=4, relinearize_every=16, rng=rng, sim_device="cpu",
        carry_switch_steps=16,
    )
    assert int(ep["switch_k"]) == 16
    assert "cv_frame_id" in ep
    assert int(ep["cv_frame_id"][:, :16].max()) == 0
    assert int(ep["cv_frame_id"][:, 16:].min()) == 1
    opt = torch.optim.AdamW(list(net.parameters()) + list(aux.parameters()), lr=1e-4)
    st_base = tr.train_base_step_m2(
        net, ema, aux, opt, ep,
        chunk_len=24, micro_batch=2, oracle_coef=0.5, world_coef=0.2, tr_coef=0.05,
        device=dev, amp=False,
    )
    assert all(torch.isfinite(torch.tensor(v)) for v in st_base.values())

    # Also verify tree collection + train_tree_rl_step_m2 thread cv_frame_id cleanly
    ep_tree = tr.collect_base_and_tree_m2(
        ready, net, steps=64, device=dev, mode="policy", amp=False,
        do_tree=True, n_forks=1, fork_batch=2, fork_k=6, fork_horizon=16,
        replan_every=4, relinearize_every=16, rng=rng, sim_device="cpu",
    )
    assert "cv_frame_id" in ep_tree
    if ep_tree.get("tree_records"):
        st_tree = tr.train_tree_rl_step_m2(
            net, ema, opt, ep_tree, ep_tree["tree_records"],
            micro_units=2, kl_coef=0.02, device=dev, amp=False,
        )
        assert all(torch.isfinite(torch.tensor(v)) for v in st_tree.values())

    # Direct OnlineBeliefModuleM3 seq == step parity across plant switch + cv_frame_id switch at t=16!
    net.eval()
    B_e, T_e = int(ep["cv_obs"].shape[0]), int(ep["cv_obs"].shape[1])
    h_cv_r = torch.randn(B_e, T_e, ep["ncv"], net.d)
    h_mv_r = torch.randn(B_e, T_e, ep["nmv"], net.d)
    z_p_r = torch.randn(B_e, T_e, ep["ncv"], ep["nmv"], net.d_pair)
    with torch.no_grad():
        assert net.belief_mod is not None
        hc_seq, _, _, pd_seq, _, _ = net.belief_mod.forward_seq(
            h_cv_r, h_mv_r, z_p_r,
            ep["cv_obs"].float(), ep["mv_obs"].float(), ep["cm"].float(), ep["mm"].float(),
            cv_value=ep["cv_value"].float(), cv_band=ep["cv_band"].float(), cv_frame_id=ep["cv_frame_id"].long(),
        )
        st_b = None
        hcs, pds = [], []
        for t in range(T_e):
            hc_t, _, _, pd_t, _, st_b = net.belief_mod.forward_step(
                h_cv_r[:, t : t + 1], h_mv_r[:, t : t + 1], z_p_r[:, t : t + 1],
                ep["cv_obs"][:, t : t + 1].float(), ep["mv_obs"][:, t : t + 1].float(),
                ep["cm"][:, t : t + 1].float(), ep["mm"][:, t : t + 1].float(), st_b,
                cv_value=ep["cv_value"][:, t : t + 1].float(),
                cv_band=ep["cv_band"][:, t : t + 1].float(),
                cv_frame_id=ep["cv_frame_id"][:, t : t + 1].long(),
            )
            hcs.append(hc_t)
            pds.append(pd_t)
        assert float((hc_seq - torch.cat(hcs, dim=1)).abs().max()) < 1e-5
        assert float((pd_seq - torch.cat(pds, dim=1)).abs().max()) < 1e-5

        # Full AIOM3Net seq == step parity on ep_tree with explicit cv_frame_id switch at t=16!
        cv_s = ep_tree["cv_obs"].float()
        mv_s = ep_tree["mv_obs"].float()
        pr_s = ep_tree["pair"].float()
        cm_s = ep_tree["cm"].float()
        mm_s = ep_tree["mm"].float()
        cvv_s = ep_tree["cv_value"].float()
        cvb_s = ep_tree["cv_band"].float()
        cvf_s = torch.zeros_like(ep_tree["cv_frame_id"], dtype=torch.long)
        cvf_s[:, 16:] = 1
        mu_seq, *_ = net.forward_seq(
            cv_s, mv_s, pr_s, cm_s, mm_s,
            cv_value=cvv_s, cv_band=cvb_s, cv_frame_id=cvf_s,
        )
        st_p = None
        mus = []
        for t in range(cv_s.shape[1]):
            mu_t, _, _, _, _, st_p = net.forward_step(
                cv_s[:, t], mv_s[:, t], pr_s[:, t], cm_s[:, t], mm_s[:, t], st_p,
                cv_value=cvv_s[:, t], cv_band=cvb_s[:, t], cv_frame_id=cvf_s[:, t],
            )
            mus.append(mu_t)
        assert float((mu_seq - torch.stack(mus, dim=1)).abs().max()) < 1e-5
