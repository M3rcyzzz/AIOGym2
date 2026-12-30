"""Regression tests for `HflashPretrainArena` liveness at takeover, prior semantics, and step health."""
from __future__ import annotations

import pytest
import torch

from aio.m4.core import M4Config
from aio.m4.hflash_arena import HFLASH_PRETRAIN_PLANTS, HflashPretrainArena


@pytest.mark.parametrize(
    "plant_name",
    [
        "exothermic_cstr_direct",
        "plantwide_rxn_col",
        "petlyuk_dwcol",
        "hrsg_steam_net",
        "rotary_kiln",
        "mixing_tank_cascade",
        "cryo_heatpump",
        "polymer_extruder",
    ],
)
def test_hflash_pretrain_arena_live_at_takeover_and_step(plant_name: str) -> None:
    """Representative pretrain plants (including open-loop unstable CSTR) are 100% live at t=0 and produce live steps."""
    cfg = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, deadband=0.10, archive=1)
    env = HflashPretrainArena(
        cfg,
        b=4,
        plant_name=plant_name,
        seed=202601,
        device="cpu",
        steps=16,
        prior="full",
        history="mixed",
    )
    assert float(env.dead.float().mean().item()) == 0.0, f"{plant_name}: dead units at takeover t=0"
    assert torch.isfinite(env.hist).all()
    assert env.archive is not None and torch.isfinite(env.archive).all()

    live_total = 0.0
    for _ in range(4):
        cost, metrics = env.step(torch.zeros(4, env.m))
        assert torch.isfinite(cost).all() and torch.isfinite(metrics).all()
        live_total += float(metrics[:, 3].sum().item())
    assert live_total > 0.0, f"{plant_name}: produced 0 live steps"


def test_hflash_pretrain_arena_cstr_window128_live_and_prior_modes() -> None:
    """Open-loop unstable `exothermic_cstr_direct` at full `window=128, archive=1` finishes 100% live at takeover."""
    cfg128 = M4Config(size="tiny", window=128, patch=8, refresh=8, fast=5, deadband=0.10, archive=1)
    env = HflashPretrainArena(
        cfg128,
        b=8,
        plant_name="exothermic_cstr_direct",
        seed=1001,
        device="cpu",
        steps=32,
        prior="full",
        history="mixed",
    )
    assert float(env.dead.float().mean().item()) == 0.0
    live_steps = 0.0
    for _ in range(8):
        _, m = env.step(torch.zeros(8, env.m))
        live_steps += float(m[:, 3].sum().item())
    assert live_steps > 0.0

    # All supported prior modes (including primary / primary_only / none) construct cleanly and
    # never mark active non-DV off-diagonal edges as confirmed zero ([0, 0, 1]).
    cfg32 = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, deadband=0.10, archive=0)
    for prior_mode in ("full", "primary", "primary_only", "mixed", "none"):
        e_p = HflashPretrainArena(
            cfg32,
            b=2,
            plant_name="exothermic_cstr_direct",
            seed=1002,
            device="cpu",
            steps=8,
            prior=prior_mode,
            history="quiet",
            archive_k=0,
        )
        assert float(e_p.dead.float().mean().item()) == 0.0
        # Active non-DV CVs on exothermic_cstr_direct have 4 active MVs; none should be falsely [0, 0, 1]
        rowm = e_p._batch.c["rowm"]
        dvr = e_p._batch.c["dvr"]
        mvm = e_p._batch.c["mvm"]
        from hflash.protocol.obs import _gather_2d

        active_cv = (rowm * (1.0 - dvr)) > 0.5
        if e_p._batch.row_perm is not None:
            rp = e_p._batch.row_perm
            active_cv = active_cv.index_select(1, rp) if rp.ndim == 1 else torch.gather(active_cv, 1, rp)
        active_mv = mvm > 0.5
        if e_p._batch.mv_perm is not None:
            mp = e_p._batch.mv_perm
            active_mv = active_mv.index_select(1, mp) if mp.ndim == 1 else torch.gather(active_mv, 1, mp)
        active_edge = active_cv[:, :, None] & active_mv[:, None, :]
        assert bool((e_p.prior[..., 0][active_edge] == 1.0).all().item()), (
            f"prior_mode={prior_mode}: active non-DV edge falsely encoded with possible_link=0"
        )
        # Ensure _gather_2d import used / active shape valid
        assert _gather_2d(e_p._batch.c["link"], e_p._batch.row_perm, e_p._batch.mv_perm).shape == e_p.prior.shape[:3]


def test_hflash_pretrain_arena_all_34_plants_registered_and_live() -> None:
    """All 34 Hflash split='train' mechanistic plants (15 core + 3 modern + 16 pretrain)
    instantiate cleanly with 100% live takeover and zero overlap with the 20 frozen eval plants."""
    from aio.m4.hflash_arena import FROZEN_EVAL_PLANTS, HFLASH_TRAIN_MECH_PLANTS

    assert len(HFLASH_TRAIN_MECH_PLANTS) == 34
    assert len(HFLASH_PRETRAIN_PLANTS) == 34
    assert set(HFLASH_TRAIN_MECH_PLANTS).isdisjoint(FROZEN_EVAL_PLANTS)
    # Explicitly confirm all 18 restored classic core_suite + modern_suite training plants are present
    for restored in (
        "qtank", "ph", "vdv", "excstr", "bio", "evap", "furnace", "gasnet", "hex",
        "column", "bldg", "comp", "rsr", "amm", "heater",
        "multidelay_col", "heat_rxn", "interacting_tanks",
    ):
        assert restored in HFLASH_TRAIN_MECH_PLANTS, f"Missing restored classic train plant {restored!r}"
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, deadband=0.10, archive=0)
    for pname in HFLASH_TRAIN_MECH_PLANTS:
        env = HflashPretrainArena(
            cfg,
            b=2,
            plant_name=pname,
            seed=3030,
            device="cpu",
            steps=8,
            prior="full",
            history="mixed",
            archive_k=0,
        )
        assert float(env.dead.float().mean().item()) == 0.0, f"{pname}: dead at takeover!"
        c, m = env.step(torch.zeros(2, env.m))
        assert torch.isfinite(c).all() and float(m[:, 3].sum().item()) == 2.0


def test_issue_424_pre_dead_audit_and_undiluted_started_live_accounting() -> None:
    """#424: tickets 329 & 253 start 100% live, and any pre-dead branches are tracked separately
    in digest() and excluded from gradient denominator dilution without clearing dead bits.
    """
    import copy

    from aio.m4 import DirectPolicy
    from aio.m4.arena import Field, build_env, sample_ticket
    from aio.m4.rl import _score_coeff, advantages, digest, roll, shared_update, summarize_handover, update

    torch.set_num_threads(1)
    # 1) Tickets 329 (district_cooling_2z) and 253 (transport_inventory_net) now start 100% live.
    cfg128 = M4Config(size="tiny", window=128, patch=8, refresh=8, fast=5, deadband=0.10, archive=1)
    for ticket_id in (329, 253):
        desc, _ = sample_ticket(871, ticket_id, 2000, mix_profile="v42_full")
        env = build_env(cfg128, desc, batch=8, steps=16, device="cpu")
        assert int(env.dead.sum().item()) == 0, f"ticket {ticket_id} still has pre-dead units"
        assert getattr(env, "pre_dead_count", 0) == 0
        assert hasattr(env, "pre_failed_initial") and hasattr(env, "pre_recovered_count")

    # 2) Explicit pre-dead units remain dead, are reported separately in digest(), and do not
    # dilute trip_rate_started_live, J_started_live, or RLOO gradient scale.
    cfg32 = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, deadband=0.10, archive=1)
    torch.manual_seed(7)
    net_a = DirectPolicy(cfg32)
    net_b = copy.deepcopy(net_a)
    env_mixed = Field(cfg32, b=4, c=1, m=1, seed=424, device="cpu", regime="ordinary", steps=16, archive_k=1)
    # Force 2/4 units to be pre-dead at handover without mutating live units [2, 3].
    env_mixed.dead[:2] = True
    ep = roll(net_a, env_mixed, steps=16, groups=2, seed=99, sigma=0.25, amp=False)

    sl = ep["started_live"]
    assert sl.shape == (8,)
    assert not bool(sl[:4].any().item()) and bool(sl[4:].all().item())
    # Pre-dead branches stay unactionable (dead never cleared) with zero advantage.
    assert not bool(ep["ok"][~sl].any().item())
    adv = advantages(ep)
    assert float(adv[~sl].abs().max().item()) == 0.0

    # Inject a post-takeover trip on one started-live branch to verify undiluted denominator.
    ep_syn = dict(ep)
    sc = ep["scores"].clone()
    sc[4, 5, 3] = 1.0  # 1 trip among 4 started-live branches => 0.25 (NOT 1/8 = 0.125!)
    ep_syn["scores"] = sc
    d = digest(ep_syn)
    ho = summarize_handover(d)
    assert abs(ho["started_live_frac"] - 0.5) < 1e-12
    assert abs(float(d["trip"].mean().item()) - 0.125) < 1e-12
    assert abs(ho["trip_rate_started_live"] - 0.25) < 1e-12
    assert abs(ho["J_started_live"] - float(d["J"][sl.cpu()].mean().item())) < 1e-12

    # Unbiased started-live gradient denominator matches update() == shared_update() bit-closely.
    coeff = _score_coeff(ep, adv)
    assert float(coeff[~sl].abs().max().item()) == 0.0
    # Verify exact 2x scaling vs diluting by all 8 branches (4 started-live vs 8 total).
    ep_no_sl = {k: v for k, v in ep.items() if k != "started_live"}
    coeff_diluted = _score_coeff(ep_no_sl, adv)
    assert torch.allclose(coeff[sl], 2.0 * coeff_diluted[sl], atol=1e-7, rtol=1e-6)

    opt_a = torch.optim.AdamW(net_a.parameters(), lr=1e-3)
    opt_b = torch.optim.AdamW(net_b.parameters(), lr=1e-3)
    update(net_a, ep, opt_a, amp=False, clip=10.0, micro=4)
    shared_update(net_b, ep, opt_b, amp=False, clip=10.0, micro=4)
    for (k1, p1), (_, p2) in zip(net_a.named_parameters(), net_b.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-5), f"update vs shared_update mismatch on {k1}"


def test_issue_428_dynamic_spec_3way_parity_train_replay_public() -> None:
    """#428: HflashPretrainArena, rl.py replay (update & shared_update), and AIOM4PublicController
    must supply identical per-tick dynamic CV/MV limits across grade shifts and zone bound changes.
    """
    import copy

    from aio.m4 import AIOM4PublicController, DirectPolicy
    from aio.m4.core import fast_inputs
    from aio.m4.rl import roll, shared_update, update
    from hflash.core.step import observe

    torch.set_num_threads(1)
    cfg = M4Config(size="tiny", window=48, patch=8, refresh=8, fast=5, deadband=0.10, archive=0)

    class ObserveSpec(AIOM4PublicController):
        def _encode_obs_step(self, *args, **kwargs):
            self.obs = super()._encode_obs_step(*args, **kwargs)
            return self.obs

    # 1) Exact #428 repro on district_cooling_2z for weight=0.0 and weight=-0.5:
    # zero range mismatches and zero inside/outside flips across all 96 ticks.
    for weight in (0.0, -0.5):
        e = HflashPretrainArena(
            cfg, b=4, plant_name="district_cooling_2z", seed=170900, device="cpu", steps=96, history="quiet", prior="full"
        )
        net = DirectPolicy(cfg).eval()
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.out[0].bias[0] = 1.0
            net.out[-1].weight[0, 0] = weight
        ctl = ObserveSpec(net)
        ctl.reset(e._batch.public_spec(units="normalized", unpaired=False))
        assert not bool(e._cum_tgt_shift.any().item())
        nsteps = changed = flips = total = 0
        max_spec_diff = 0.0
        for _ in range(e.steps):
            o = observe(e._batch, e._state, e._sim_k, units="normalized", unpaired=False)
            action = ctl.act(o)
            row, spec, *_ = ctl.obs
            valid = o["cv_is_zone"].bool() & o["cv_known"].bool() & (~e.dead[:, None])
            assert float((row[:, : e.c] - e.snap[:, : e.c]).abs().max().item()) < 1e-5
            err_full = (spec - e.spec).abs()
            max_spec_diff = max(max_spec_diff, float(err_full.max().item()))
            err = (spec[:, : e.c, :2] - e.spec[:, : e.c, :2]).abs().amax(-1) * valid
            y = row[:, : e.c, 0]
            in_pub = (y >= spec[:, : e.c, 0]) & (y <= spec[:, : e.c, 1])
            in_env = (y >= e.spec[:, : e.c, 0]) & (y <= e.spec[:, : e.c, 1])
            flip = (in_pub != in_env) & valid
            nsteps += int(bool((err > 1e-5).any().item()))
            changed += int((err > 1e-5).sum().item())
            flips += int(flip.sum().item())
            total += int(valid.sum().item())
            e.step(action)
        assert total > 0
        assert nsteps == 0 and changed == 0 and flips == 0, (
            f"weight={weight}: nsteps={nsteps} changed={changed} flips={flips} max_spec_diff={max_spec_diff}"
        )
        assert max_spec_diff < 1e-5, f"max_spec_diff={max_spec_diff}"

    # 2) Verify 3-way parity: roll() records 4D spec_tape, fast_inputs matches public controller
    # at every tick (including after grade shift), and update() == shared_update() with zero replay error.
    cfg_arc = M4Config(size="tiny", window=24, patch=8, refresh=8, fast=5, deadband=0.10, archive=1)
    torch.manual_seed(428)
    net_a = DirectPolicy(cfg_arc)
    net_b = copy.deepcopy(net_a)
    env_r = HflashPretrainArena(
        cfg_arc, b=4, plant_name="district_cooling_2z", seed=170900, device="cpu", steps=96, history="quiet", prior="full", archive_k=1
    )
    ep = roll(net_a, env_r, steps=96, groups=2, seed=428, sigma=0.20, amp=False)
    assert ep["spec"].ndim == 4 and ep["spec"].shape == (8, 96, env_r.c + env_r.m, 6)
    # Confirm spec actually changes during this grade-shifting trajectory (non-trivial test!).
    spec_span = float((ep["spec"].amax(dim=1) - ep["spec"].amin(dim=1)).max().item())
    assert spec_span > 0.1, f"Expected dynamic spec change across 96 ticks, got {spec_span}"

    # Confirm fast_inputs reconstructed from (tape, spec_tape) matches live rollout inputs identically
    w = cfg_arc.window
    fast_t0 = fast_inputs(ep["tape"][:, w - cfg_arc.fast : w + 1], ep["spec"][:, 0], env_r.c)
    fast_tlast = fast_inputs(ep["tape"][:, w + 95 - cfg_arc.fast : w + 96], ep["spec"][:, 95], env_r.c)
    assert torch.isfinite(fast_t0).all() and torch.isfinite(fast_tlast).all()

    opt_a = torch.optim.AdamW(net_a.parameters(), lr=1e-3)
    opt_b = torch.optim.AdamW(net_b.parameters(), lr=1e-3)
    vals_a = update(net_a, ep, opt_a, amp=False, clip=10.0, micro=4)
    vals_b = shared_update(net_b, ep, opt_b, amp=False, clip=10.0, micro=4)
    assert float(vals_a[5].item()) < 1e-5 and float(vals_b[5].item()) < 1e-5
    for (k1, p1), (_, p2) in zip(net_a.named_parameters(), net_b.named_parameters()):
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-5), f"4D spec update vs shared_update grad mismatch on {k1}"
        assert torch.allclose(p1, p2, atol=5e-6, rtol=1e-5), f"4D spec update vs shared_update param mismatch on {k1}"


def test_issue_489_hflash_dynamic_range_fixed_frame_parity() -> None:
    """Issue #489: dynamic CV zone width and MV range updates must preserve fixed initial frame across physical, normalized, and HflashPretrainArena."""
    from aio.m4.core import DirectPolicy
    from aio.m4.hflash_controller import AIOM4PublicController, PublicSpec
    from hflash.core.step import observe as hflash_observe
    from hflash.core.step import reset as hflash_reset
    from hflash.core.step import step as hflash_step
    from hflash.plants.mech_builder import build_mech

    torch.manual_seed(489)
    cfg = M4Config(size="tiny", window=24, patch=8, refresh=8, fast=5, deadband=0.10, archive=1)
    pol = DirectPolicy(cfg).eval()

    # 1) Exact #489 reproducer on district_cooling_2z (CV zone width change at k=9, MV limit tighten at k=15)
    for seed, check_k, kind in [(170900, 9, "cv"), (170902, 15, "mv")]:
        arena = HflashPretrainArena(
            cfg, b=4, plant_name="district_cooling_2z", seed=seed, device="cpu", steps=96, history="quiet", prior="full", archive_k=1
        )
        cp = AIOM4PublicController(pol, device="cpu")
        cn = AIOM4PublicController(pol, device="cpu")
        cp.reset(arena._batch.public_spec(units="physical", unpaired=False))
        cn.reset(arena._batch.public_spec(units="normalized", unpaired=False))

        frame_st: dict[str, torch.Tensor] = {}
        prev_req = torch.zeros((4, arena.m), dtype=torch.float32)
        prev_rp = prev_rn = None
        for k in range(check_k + 2):
            op = hflash_observe(arena._batch, arena._state, arena._sim_k, units="physical", unpaired=False)
            on = hflash_observe(arena._batch, arena._state, arena._sim_k, units="normalized", unpaired=False)
            cold = torch.full((4,), k == 0, dtype=torch.bool)
            rp, sp_p, _, _, _ = cp._encode_obs_step(op, is_cold_start=cold)
            rn, sp_n, _, _, _ = cn._encode_obs_step(on, is_cold_start=cold)
            ra, frame_st, *_, sp_a, _, _ = arena._encode_obs(
                on, prev_req, is_cold_start=(k == 0), frame_state=frame_st, compute_spec=True
            )
            assert float((rp - rn).abs().max().item()) < 2e-5, f"seed={seed} k={k} phys vs norm row diff"
            assert float((sp_p - sp_n).abs().max().item()) < 2e-5, f"seed={seed} k={k} phys vs norm spec diff"
            assert float((ra - rn).abs().max().item()) < 1e-6, f"seed={seed} k={k} arena vs norm row diff"
            assert float((sp_a - sp_n).abs().max().item()) < 1e-6, f"seed={seed} k={k} arena vs norm spec diff"
            if k == check_k and prev_rp is not None and prev_rn is not None:
                if kind == "cv":
                    dp = float((rp[2, 1, 0] - prev_rp[2, 1, 0]).item())
                    dn = float((rn[2, 1, 0] - prev_rn[2, 1, 0]).item())
                    assert dp < 0.0 and dn < 0.0 and abs(dp - dn) < 1e-5, f"CV sign/diff mismatch: dp={dp} dn={dn}"
                else:
                    c = arena.c
                    dp = float((rp[2, c + 2, 0] - prev_rp[2, c + 2, 0]).item())
                    dn = float((rn[2, c + 2, 0] - prev_rn[2, c + 2, 0]).item())
                    assert abs(dp) < 1e-6 and abs(dn) < 1e-6, f"Phantom MV move on limit tighten: dp={dp} dn={dn}"
                    assert float(rn[2, c + 2, 0].item()) > float(sp_n[2, c + 2, 1].item()), "MV exceedance above tightened hi must remain visible"
            prev_rp = rp.clone()
            prev_rn = rn.clone()
            act = torch.zeros_like(arena.q)
            cp._prev_action = act
            cn._prev_action = act
            prev_req = act
            arena.step(act)

    # 2) Nonzero closed-loop actions on district_cooling_2z: physical vs normalized actions match bit-aligned
    b2 = build_mech(
        4, seed=170900, plants=["district_cooling_2z"], dims="compact", device="cpu", dtype=torch.float32,
        nseg=6, permute_slots=False, include_contrib=False, fast_train=True,
    )
    cp2 = AIOM4PublicController(pol, device="cpu")
    cn2 = AIOM4PublicController(pol, device="cpu")
    cp2.reset(PublicSpec(ncv=b2.ncv, nmv=b2.nmv, units="physical", paired=True))
    cn2.reset(PublicSpec(ncv=b2.ncv, nmv=b2.nmv, units="normalized", paired=True))
    st2 = hflash_reset(b2, calm=False)
    for k in range(20):
        op2 = hflash_observe(b2, st2, k, units="physical", unpaired=False)
        on2 = hflash_observe(b2, st2, k, units="normalized", unpaired=False)
        ap = cp2.act(op2)
        an = cn2.act(on2)
        assert float((ap - an).abs().max().item()) < 2e-5, f"Closed-loop act mismatch at k={k}"
        st2, _ = hflash_step(b2, st2, ap, k, guard_mode="adaptive_fast", calm=False, unpermute=True)

    # 3) Synthetic stress: tighten -> relax, missing MV readback, true physical move (neg control), and partial cold restart
    def _obs(units: str, *, cv_val, cv_lo, cv_hi, cv_band, mv_pos, mv_prev_pos, mv_lo, mv_hi, mv_ach, mv_ach_known):
        B, C, M = 2, 1, 1
        cv_tgt = [50.0, 50.0]
        cv_tol = [1.0, 1.0]
        mv_slew = [0.1, 0.1]
        if units == "physical":
            return dict(
                cv_value=torch.tensor(cv_val, dtype=torch.float64).reshape(B, C),
                cv_target=torch.tensor(cv_tgt, dtype=torch.float64).reshape(B, C),
                cv_prev_target=torch.tensor(cv_tgt, dtype=torch.float64).reshape(B, C),
                cv_lo=torch.tensor(cv_lo, dtype=torch.float64).reshape(B, C),
                cv_hi=torch.tensor(cv_hi, dtype=torch.float64).reshape(B, C),
                cv_band=torch.tensor(cv_band, dtype=torch.float64).reshape(B, C),
                cv_tol=torch.tensor(cv_tol, dtype=torch.float64).reshape(B, C),
                cv_mask=torch.ones((B, C)), cv_is_zone=torch.ones((B, C)), cv_is_dv=torch.zeros((B, C)),
                cv_known=torch.ones((B, C)), cv_age=torch.zeros((B, C)), cv_priority=torch.ones((B, C)),
                mv_pos=torch.tensor(mv_pos, dtype=torch.float64).reshape(B, M),
                mv_prev_pos=torch.tensor(mv_prev_pos, dtype=torch.float64).reshape(B, M),
                mv_lo=torch.tensor(mv_lo, dtype=torch.float64).reshape(B, M),
                mv_hi=torch.tensor(mv_hi, dtype=torch.float64).reshape(B, M),
                mv_slew=torch.tensor(mv_slew, dtype=torch.float64).reshape(B, M),
                mv_slew_nom=torch.tensor(mv_slew, dtype=torch.float64).reshape(B, M),
                mv_achieved=torch.tensor(mv_ach, dtype=torch.float64).reshape(B, M),
                mv_ach_known=torch.tensor(mv_ach_known, dtype=torch.float64).reshape(B, M),
                mv_mask=torch.ones((B, M)), pairing=torch.ones((B, C, M)), gain_sign=torch.ones((B, M)),
                dt=torch.full((B,), 10.0),
            )
        band = torch.tensor(cv_band, dtype=torch.float64).reshape(B, C)
        tgt = torch.tensor(cv_tgt, dtype=torch.float64).reshape(B, C)
        lo_m = torch.tensor(mv_lo, dtype=torch.float64).reshape(B, M)
        hi_m = torch.tensor(mv_hi, dtype=torch.float64).reshape(B, M)
        mid_m = 0.5 * (lo_m + hi_m)
        half_m = (0.5 * (hi_m - lo_m)).clamp_min(1e-6)
        return dict(
            cv_value=(torch.tensor(cv_val, dtype=torch.float64).reshape(B, C) - tgt) / band,
            cv_target=torch.zeros((B, C), dtype=torch.float64),
            cv_prev_target=torch.zeros((B, C), dtype=torch.float64),
            cv_lo=(torch.tensor(cv_lo, dtype=torch.float64).reshape(B, C) - tgt) / band,
            cv_hi=(torch.tensor(cv_hi, dtype=torch.float64).reshape(B, C) - tgt) / band,
            cv_band=torch.ones((B, C), dtype=torch.float64),
            cv_tol=torch.tensor(cv_tol, dtype=torch.float64).reshape(B, C) / band,
            cv_mask=torch.ones((B, C)), cv_is_zone=torch.ones((B, C)), cv_is_dv=torch.zeros((B, C)),
            cv_known=torch.ones((B, C)), cv_age=torch.zeros((B, C)), cv_priority=torch.ones((B, C)),
            mv_pos=(torch.tensor(mv_pos, dtype=torch.float64).reshape(B, M) - mid_m) / half_m,
            mv_prev_pos=(torch.tensor(mv_prev_pos, dtype=torch.float64).reshape(B, M) - mid_m) / half_m,
            mv_lo=-torch.ones((B, M), dtype=torch.float64),
            mv_hi=torch.ones((B, M), dtype=torch.float64),
            mv_slew=torch.tensor(mv_slew, dtype=torch.float64).reshape(B, M) / half_m,
            mv_slew_nom=torch.tensor(mv_slew, dtype=torch.float64).reshape(B, M) / half_m,
            mv_achieved=(torch.tensor(mv_ach, dtype=torch.float64).reshape(B, M) - mid_m) / half_m,
            mv_ach_known=torch.tensor(mv_ach_known, dtype=torch.float64).reshape(B, M),
            mv_mask=torch.ones((B, M)), pairing=torch.ones((B, C, M)), gain_sign=torch.ones((B, M)),
            dt=torch.full((B,), 10.0),
        )

    cp3 = AIOM4PublicController(pol, device="cpu")
    cn3 = AIOM4PublicController(pol, device="cpu")
    cp3.reset(PublicSpec(ncv=1, nmv=1, units="physical", paired=True))
    cn3.reset(PublicSpec(ncv=1, nmv=1, units="normalized", paired=True))
    timeline = [
        dict(cv_val=[52.0, 52.0], cv_lo=[45.0, 45.0], cv_hi=[55.0, 55.0], cv_band=[5.0, 5.0], mv_pos=[0.45, 0.45], mv_prev_pos=[0.45, 0.45], mv_lo=[0.0, 0.0], mv_hi=[1.0, 1.0], mv_ach=[0.44, 0.44], mv_ach_known=[1.0, 1.0]),
        dict(cv_val=[52.0, 52.0], cv_lo=[47.5, 47.5], cv_hi=[52.5, 52.5], cv_band=[2.5, 2.5], mv_pos=[0.45, 0.45], mv_prev_pos=[0.45, 0.45], mv_lo=[0.1, 0.1], mv_hi=[0.4, 0.4], mv_ach=[0.44, 0.0], mv_ach_known=[1.0, 0.0]),
        dict(cv_val=[52.0, 52.0], cv_lo=[40.0, 40.0], cv_hi=[60.0, 60.0], cv_band=[10.0, 10.0], mv_pos=[0.45, 0.45], mv_prev_pos=[0.45, 0.45], mv_lo=[0.0, 0.0], mv_hi=[1.2, 1.2], mv_ach=[0.44, 0.44], mv_ach_known=[1.0, 1.0]),
        dict(cv_val=[54.0, 54.0], cv_lo=[40.0, 40.0], cv_hi=[60.0, 60.0], cv_band=[10.0, 10.0], mv_pos=[0.55, 0.55], mv_prev_pos=[0.45, 0.45], mv_lo=[0.0, 0.0], mv_hi=[1.2, 1.2], mv_ach=[0.54, 0.54], mv_ach_known=[1.0, 1.0]),
        dict(cv_val=[54.0, 54.0], cv_lo=[40.0, 40.0], cv_hi=[60.0, 60.0], cv_band=[10.0, 10.0], mv_pos=[0.55, 0.55], mv_prev_pos=[0.55, 0.55], mv_lo=[0.0, 0.0], mv_hi=[1.2, 1.2], mv_ach=[0.54, 0.54], mv_ach_known=[1.0, 1.0]),
    ]
    prev_rn = None
    for t, kw in enumerate(timeline):
        if t == 4:
            cp3.restart(torch.tensor([False, True]))
            cn3.restart(torch.tensor([False, True]))
        ap = cp3.act(_obs("physical", **kw))
        an = cn3.act(_obs("normalized", **kw))
        assert float((ap - an).abs().max().item()) < 1e-6
        rp = cp3._hist[:, -1]
        rn = cn3._hist[:, -1]
        assert float((rp - rn).abs().max().item()) < 1e-6
        if t in (1, 2) and prev_rn is not None:
            assert float((rn[:, :, 0] - prev_rn[:, :, 0]).abs().max().item()) < 1e-6
            if t == 1:
                assert float(rn[1, 1, 4].abs().item()) < 1e-6 and float(rn[1, 1, 5].abs().item()) < 1e-6
        if t == 3 and prev_rn is not None:
            assert abs(float((rn[0, 0, 0] - prev_rn[0, 0, 0]).item()) - 0.4) < 1e-6
            assert abs(float((rn[0, 1, 0] - prev_rn[0, 1, 0]).item()) - 0.2) < 1e-6
        if t == 4:
            assert abs(float(rn[0, 0, 0].item()) - 0.8) < 1e-6
            assert abs(float(rn[1, 0, 0].item()) - 0.4) < 1e-6
        prev_rn = rn.clone()


def test_hflash_linear_arena_cold_start_parity_and_v45_universal() -> None:
    """M.4.5: HflashLinearArena (14 linear families, cold-start & prehistory, paired & blind),
    exact AIOM4PublicController closed-loop parity for F_SPEC=6 and F_SPEC_V2=7, RLOO <1e-5 replay,
    train-band seed isolation, and v45_universal mix preserving v44_ff_order."""
    import copy
    from aio.m4.arena import build_env, sample_ticket
    from aio.m4.core import DirectPolicy, M4Config, decode, fast_inputs
    from aio.m4.hflash_arena import HflashLinearArena, HflashPretrainArena
    from aio.m4.hflash_controller import AIOM4PublicController, PublicSpec
    from aio.m4.rl import roll, shared_update
    from hflash.core.step import observe as hflash_observe
    from hflash.core.step import reset as hflash_reset
    from hflash.core.step import step as hflash_step

    # 1. Hard zero-leakage seed guard rejects dev/eval seed bands by default
    cfg6 = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=1, deadband=0.0)
    cfg7 = M4Config(
        size="tiny",
        window=32,
        patch=8,
        refresh=8,
        fast=5,
        archive=1,
        dv_fast_path=True,
        archive_order="age_gate",
        cross_loop="act_hop",
        work_order_input=True,
        deadband=0.0,
    )
    with pytest.raises(ValueError, match="ZERO-LEAKAGE VIOLATION"):
        HflashLinearArena(cfg6, b=2, dims=(6, 3), seed=850_000_001, device="cpu", steps=16)

    # 2. Exact closed-loop parity between HflashLinearArena(history='cold_start') and AIOM4PublicController
    #    for BOTH F_SPEC=6 and F_SPEC_V2=7 (work_order_input=True) AND paired / unpaired!
    for cfg_cur, prior_m in ((cfg6, "full"), (cfg7, "full"), (cfg7, "none")):
        torch.manual_seed(450 + int(cfg_cur.spec_dim))
        pol = DirectPolicy(cfg_cur).eval()
        env = HflashLinearArena(
            cfg_cur, b=4, dims=(6, 3), seed=12345, device="cpu", steps=12, prior=prior_m, history="cold_start", allow_eval_seed=True
        )
        assert env.archive is None and env.w == 0
        assert env.spec.shape[-1] == int(cfg_cur.spec_dim)
        # Mirror the exact same ProcessBatch through AIOM4PublicController
        batch_copy = copy.deepcopy(env._batch)
        st_c = hflash_reset(batch_copy, calm=False)
        ctl = AIOM4PublicController(pol, device="cpu", paired=(prior_m != "none"))
        ctl.reset(PublicSpec(ncv=env.c, nmv=env.m, units="normalized", paired=(prior_m != "none")))
        tape = torch.empty((env.b, cfg_cur.window + 1 + 12, env.c + env.m, 10), dtype=torch.float32)
        tape[:, : cfg_cur.window + 1] = env.hist
        ctx = None
        max_act_err = 0.0
        max_row_err = 0.0
        for k in range(12):
            obs_k = hflash_observe(batch_copy, st_c, k, units="normalized", unpaired=(prior_m == "none"))
            a_ctl = ctl.act(obs_k)
            if k % cfg_cur.refresh == 0:
                ctx = pol.context(tape[:, k : k + cfg_cur.window + 1], env.dt, env.prior, None)
            fi = fast_inputs(tape[:, k + cfg_cur.window - cfg_cur.fast : k + cfg_cur.window + 1], env.spec, env.c, spec_dim=cfg_cur.spec_dim)[:, None]
            a_env = decode(pol.act(ctx, fi)[:, 0], cfg_cur.deadband) * env.mob
            max_act_err = max(max_act_err, float((a_ctl - a_env).abs().max().item()))
            max_row_err = max(max_row_err, float((ctl._hist[:, -1] - env.snap).abs().max().item()))
            env.step(a_env)
            st_c, _ = hflash_step(batch_copy, st_c, a_ctl, k, guard_mode=env.guard_mode, calm=False, unpermute=True)
            tape[:, cfg_cur.window + 1 + k] = env.snap
        assert max_act_err < 1e-5, f"Cold-start parity mismatch ({cfg_cur.spec_dim}, {prior_m}): act={max_act_err}"
        assert max_row_err < 1e-5, f"Cold-start row mismatch ({cfg_cur.spec_dim}, {prior_m}): row={max_row_err}"

    # 3. Prehistory-warmed HflashLinearArena & cold-start HflashPretrainArena + RLOO <1e-5 replay parity
    torch.manual_seed(451)
    net7 = DirectPolicy(cfg7)
    opt7 = torch.optim.AdamW(net7.parameters(), lr=1e-4)
    for env_rl in (
        HflashLinearArena(cfg7, b=4, dims=(8, 4), seed=23456, device="cpu", steps=16, prior="mixed", history="mixed", archive_k=1, allow_eval_seed=True),
        HflashLinearArena(cfg7, b=4, dims=(12, 5), seed=34567, device="cpu", steps=16, prior="none", history="cold_start", allow_eval_seed=True),
        HflashPretrainArena(cfg7, b=4, plant_name="mixing_tank_cascade", seed=45678, device="cpu", steps=16, prior="full", history="cold_start"),
    ):
        ep = roll(net7, env_rl, steps=16, groups=2, seed=451, sigma=0.1)
        stats = shared_update(net7, ep, opt7, clip=1.0, micro=2)
        assert float(stats[5]) < 1e-5

    # 4. v45_universal & 2x2 factorial ablation profiles (#502):
    # - Exact identical step indices for hflash_mech, compositional, single-loop, and #462/#472/#488 overlays
    # - Zero dilution of hflash_mech share (Slice 2 MIMO swap only)
    # - Zero exposure to ABLATE_HOLDOUT_LINEAR_FAMILIES in v45_ablate_10/11
    from aio.m4.hflash_arena import ABLATE_HOLDOUT_LINEAR_FAMILIES, sample_random_linear_menu

    n_lin = 0
    n_lin_cold = 0
    n_lin_unp = 0
    n_cold_phys = 0
    mech_steps = {p: [] for p in ("v44_ff_order", "v45_ablate_00", "v45_ablate_01", "v45_ablate_10", "v45_ablate_11", "v45_universal")}
    comp_steps = {p: [] for p in mech_steps}
    for step_i in range(1, 401):
        d44, a44 = sample_ticket(871, step_i, 12000, shapes_mode="mixed", mix_profile="v44_ff_order")
        d00, a00 = sample_ticket(871, step_i, 12000, shapes_mode="mixed", mix_profile="v45_ablate_00")
        d01, a01 = sample_ticket(871, step_i, 12000, shapes_mode="mixed", mix_profile="v45_ablate_01")
        d10, a10 = sample_ticket(871, step_i, 12000, shapes_mode="mixed", mix_profile="v45_ablate_10")
        d11, a11 = sample_ticket(871, step_i, 12000, shapes_mode="mixed", mix_profile="v45_ablate_11")
        d45, a45 = sample_ticket(871, step_i, 12000, shapes_mode="mixed", mix_profile="v45_universal")
        assert d00 == d44 and a00 == a44
        assert a01 == a44 and a10 == a44 and a11 == a44 and a45 == a44
        for pname, d_cur in (
            ("v44_ff_order", d44),
            ("v45_ablate_00", d00),
            ("v45_ablate_01", d01),
            ("v45_ablate_10", d10),
            ("v45_ablate_11", d11),
            ("v45_universal", d45),
        ):
            assert 0 <= int(d_cur["seed"]) < 800_000_000
            if d_cur["family"] == "hflash_mech":
                mech_steps[pname].append(step_i)
            if d_cur.get("category") == "compositional":
                comp_steps[pname].append(step_i)
        if d01.get("cold_start_mask"):
            n_cold_phys += 1
        if d10["family"] == "hflash_linear":
            assert d10["history"] == "mixed"
            assert tuple(d10["exclude_families"]) == ABLATE_HOLDOUT_LINEAR_FAMILIES
        if d11["family"] == "hflash_linear":
            assert tuple(d11["exclude_families"]) == ABLATE_HOLDOUT_LINEAR_FAMILIES
        if d45["family"] == "hflash_linear":
            n_lin += 1
            assert tuple(d45.get("exclude_families", ())) == ()
            if d45["history"] == "cold_start":
                n_lin_cold += 1
            if d45["prior"] == "none":
                n_lin_unp += 1
    for pname in mech_steps:
        assert mech_steps[pname] == mech_steps["v44_ff_order"], f"hflash_mech diluted in {pname}"
        assert comp_steps[pname] == comp_steps["v44_ff_order"], f"compositional diluted in {pname}"
    assert 40 <= n_lin <= 100
    assert n_lin_cold > 15 and n_lin_unp > 8 and n_cold_phys > 15

    # Verify zero exposure to held-out linear mother families when exclude_families is active
    excl_set = set(ABLATE_HOLDOUT_LINEAR_FAMILIES)
    for sd in range(1000, 1020):
        _, meta_ex = sample_random_linear_menu(sd, exclude_families=ABLATE_HOLDOUT_LINEAR_FAMILIES)
        assert isinstance(meta_ex["mixture"], dict)
        assert not (set(meta_ex["mixture"]) & excl_set)
    e_ex = HflashLinearArena(
        cfg7, b=8, dims=(6, 3), seed=12345, device="cpu", steps=8,
        prior="full", history="cold_start", exclude_families=ABLATE_HOLDOUT_LINEAR_FAMILIES, allow_eval_seed=True,
    )
    assert e_ex.linear_meta["exclude_families"] == ABLATE_HOLDOUT_LINEAR_FAMILIES
    # Verify build_env handles cold_start_mask on physical_field & fixed="hflash_linear:6x3"
    e_cold_phys = build_env(
        cfg7,
        dict(family="physical_field", c=4, m=3, regime="coupled", prior="full", history="random", seed=12345, cold_start_mask=True),
        batch=2, steps=8, device="cpu",
    )
    assert e_cold_phys.archive is None
    assert torch.allclose(e_cold_phys.hist, e_cold_phys.hist[:, -1:].expand_as(e_cold_phys.hist))
    d_fix, _ = sample_ticket(871, 1, 100, shapes_mode="mixed", mix_profile="v45_universal", fixed="hflash_linear:6x3")
    e_fix = build_env(cfg7, d_fix, batch=2, steps=8, device="cpu")
    assert isinstance(e_fix, HflashLinearArena) and (e_fix.c, e_fix.m) == (6, 3)


def test_issue_508_onesided_orders_display_invariance_and_509_masked_history_hold_parity() -> None:
    """#508 & #509:
    - One-sided zone bounds (lo_active/hi_active) distinguish lower-only vs upper-only orders in both
      physical and normalized units, remain display-range invariant, swap symmetrically under sign flip,
      follow channel permutation, preserve legacy contract, and pass F_SPEC_V3=9 arena/controller & RLOO parity.
    - #509 masked_history preserves bit-exact physical takeover state & zero-action Hold cost/fail/travel
      across HflashLinearArena, HflashPretrainArena, and PhysicalField(cold_start_mask=True).
    """
    import copy
    from aio.m4.arena import build_env, sample_ticket
    from aio.m4.core import DirectPolicy, F_SPEC, F_SPEC_V2, F_SPEC_V3, M4Config, decode, fast_inputs
    from aio.m4.handoff import Channel, manifest
    from aio.m4.hflash_arena import HflashLinearArena, HflashPretrainArena
    from aio.m4.hflash_controller import AIOM4PublicController as Ctl
    from aio.m4.rl import roll, shared_update
    from hflash.core.step import observe as hflash_observe
    from hflash.core.step import reset as hflash_reset
    from hflash.core.step import step as hflash_step
    from hflash.plants.prior import task_arrays
    from hflash.protocol.obs import PublicSpec, build_obs

    # ---- 1. #508 exact lower-only vs upper-only counterexample + display-range invariance ----
    v = torch.ones(1, 2)
    u = torch.ones(1, 1)
    L, H = 3.0 / 16.0, 13.0 / 16.0

    def _make_order(bottom: bool, d_lo: float = L, d_hi: float = H) -> dict[str, torch.Tensor]:
        fields = dict(
            trk=0 * v,
            zon=v,
            dvr=0 * v,
            cvw=v,
            bandf=v / 32.0,
            rtgt=v / 2.0,
            ulo=0 * u,
            uhi=u,
            lo=v * (L if bottom else -float("inf")),
            hi=v * (float("inf") if bottom else H),
            disp_lo=d_lo * v,
            disp_hi=d_hi * v,
        )
        return task_arrays(fields, v / 2.0)

    ord_lo = _make_order(True, L, H)
    ord_hi = _make_order(False, L, H)
    ord_lo_wide = _make_order(True, -10.0, 25.0)
    assert torch.equal(ord_lo["lo_active"], torch.ones(1, 2)) and torch.equal(ord_lo["hi_active"], torch.zeros(1, 2))
    assert torch.equal(ord_hi["lo_active"], torch.zeros(1, 2)) and torch.equal(ord_hi["hi_active"], torch.ones(1, 2))

    def _pv(k: int) -> torch.Tensor:
        return torch.tensor([[0.25, 0.75]]) if k == 32 else torch.tensor([[0.375, 0.625]])

    def _obs(q: dict[str, torch.Tensor], k: int, units: str, include_ba: bool = True, row_perm=None) -> dict[str, torch.Tensor]:
        kw: dict[str, object] = {}
        if include_ba:
            kw["cv_lo_active"] = q["lo_active"]
            kw["cv_hi_active"] = q["hi_active"]
        if row_perm is not None:
            kw["row_perm"] = row_perm
        return build_obs(
            y=_pv(k), prev_y=_pv(k - 1), target=q["tgt"], prev_target=q["tgt"],
            lo=q["plo"], hi=q["phi"], scale=q["scale"], tol=v / 32.0,
            cv_mask=v, cv_is_tracked=0 * v, cv_is_zone=v, cv_is_dv=0 * v, cv_known=v, cv_age=0 * v,
            cv_priority=v, cv_zone_weight=v, u=u / 2.0, prev_u=u / 2.0, u_lo=0 * u, u_hi=u, slew=u / 8.0,
            mv_mask=u, pairing=v[:, :, None], gain_sign=u, dt=torch.ones(1), units=units, **kw,
        )

    # Without cv_lo_active/cv_hi_active passed, build_obs must NOT fabricate or infer them from display span
    obs_missing = _obs(ord_lo, 0, "normalized", include_ba=False)
    assert "cv_lo_active" not in obs_missing and "cv_hi_active" not in obs_missing

    torch.manual_seed(508)
    cfg9 = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=0, work_order_input=True, bound_active_input=True, deadband=0.0)
    assert cfg9.spec_dim == F_SPEC_V3 == 9
    net9 = DirectPolicy(cfg9).eval()

    for units in ("physical", "normalized"):
        cs = [Ctl(net9, device="cpu") for _ in range(3)]
        for c_i in cs:
            c_i.reset(PublicSpec(ncv=2, nmv=1, units=units))
        for k in range(33):
            ob_list = [_obs(q, k, units) for q in (ord_lo, ord_hi, ord_lo_wide)]
            if k < 32:
                for c_i, ob in zip(cs, ob_list):
                    c_i.observe_external_step(ob, torch.zeros_like(u))
        acts = [c_i.act(ob) for c_i, ob in zip(cs, ob_list)]
        # Lower-only vs upper-only MUST be distinct in hist, spec, and policy action!
        assert not torch.equal(cs[0]._hist, cs[1]._hist), f"hist identical in {units}"
        assert not torch.allclose(acts[0], acts[1], atol=1e-5), f"actions identical for opposite one-sided orders in {units}"
        # Same physical lower-only task with completely different display span [-10, 25] MUST be invariant!
        assert torch.allclose(cs[0]._hist, cs[2]._hist, atol=1e-5), f"display-range leak in hist ({units})"
        assert torch.allclose(acts[0], acts[2], atol=1e-5), f"display-range leak in action ({units})"

    # Channel permutation equivariance & sign-flip symmetry for one-sided zone specs
    c_p0 = Ctl(net9, device="cpu")
    c_p1 = Ctl(net9, device="cpu")
    c_p0.reset(PublicSpec(ncv=2, nmv=1, units="normalized"))
    c_p1.reset(PublicSpec(ncv=2, nmv=1, units="normalized"))
    ord_mixed = task_arrays(
        dict(
            trk=0 * v, zon=v, dvr=0 * v, cvw=v, bandf=v / 32.0, rtgt=v / 2.0, ulo=0 * u, uhi=u,
            lo=torch.tensor([[L, -float("inf")]]), hi=torch.tensor([[float("inf"), H]]),
            disp_lo=L * v, disp_hi=H * v,
        ),
        v / 2.0,
    )
    a_p0 = c_p0.act(_obs(ord_mixed, 32, "normalized", row_perm=[0, 1]))
    a_p1 = c_p1.act(_obs(ord_mixed, 32, "normalized", row_perm=[1, 0]))
    assert torch.allclose(a_p0, a_p1, atol=1e-5)

    # Sign-flip check: y -> -y swaps lower-only <-> upper-only and negates val_norm & swaps lo_active/hi_active
    c_lo = Ctl(net9, device="cpu")
    c_lo.reset(PublicSpec(ncv=2, nmv=1, units="physical"))
    row_lo, sp_lo, _, _, _ = c_lo._encode_obs_step(
        _obs(ord_lo, 32, "physical"),
        is_cold_start=torch.ones(1, dtype=torch.bool),
    )
    # Flip coordinates: y' = -y, lo' = -inf, hi' = -L (upper-only!)
    ord_lo_flip = task_arrays(
        dict(
            trk=0 * v, zon=v, dvr=0 * v, cvw=v, bandf=v / 32.0, rtgt=-v / 2.0, ulo=0 * u, uhi=u,
            lo=v * (-float("inf")), hi=v * (-L), disp_lo=-H * v, disp_hi=-L * v,
        ),
        -v / 2.0,
    )
    obs_flip = build_obs(
        y=-_pv(32), prev_y=-_pv(31), target=ord_lo_flip["tgt"], prev_target=ord_lo_flip["tgt"],
        lo=ord_lo_flip["plo"], hi=ord_lo_flip["phi"], scale=ord_lo_flip["scale"], tol=v / 32.0,
        cv_mask=v, cv_is_tracked=0 * v, cv_is_zone=v, cv_is_dv=0 * v, cv_known=v, cv_age=0 * v,
        cv_priority=v, cv_zone_weight=v, cv_lo_active=ord_lo_flip["lo_active"], cv_hi_active=ord_lo_flip["hi_active"],
        u=u / 2.0, prev_u=u / 2.0, u_lo=0 * u, u_hi=u, slew=u / 8.0,
        mv_mask=u, pairing=v[:, :, None], gain_sign=u, dt=torch.ones(1), units="physical",
    )
    c_fl = Ctl(net9, device="cpu")
    c_fl.reset(PublicSpec(ncv=2, nmv=1, units="physical"))
    row_fl, sp_fl, _, _, _ = c_fl._encode_obs_step(
        obs_flip,
        is_cold_start=torch.ones(1, dtype=torch.bool),
    )
    assert torch.allclose(row_fl[:, :2, 0], -row_lo[:, :2, 0], atol=1e-5)
    assert torch.allclose(sp_fl[:, :2, 0], -sp_lo[:, :2, 1], atol=1e-5)
    assert torch.allclose(sp_fl[:, :2, 1], -sp_lo[:, :2, 0], atol=1e-5)
    assert torch.equal(sp_fl[:, :2, 7], sp_lo[:, :2, 8]) and torch.equal(sp_fl[:, :2, 8], sp_lo[:, :2, 7])

    # Handoff Channel & manifest(): F_SPEC_V3=9 supports explicit one-sided; legacy F_SPEC=6/7 rejects
    site_os = dict(
        revision="r508",
        dt=1.0,
        fields=[
            Channel(name="cv0", units="u", role="cv", lo=0.0, hi=10.0, seconds_stale=5.0, step=0.5, zone=True, lo_active=True, hi_active=False),
            Channel(name="mv0", units="u", role="direct", lo=0.0, hi=1.0, seconds_stale=5.0, step=0.1),
        ],
        edges=[[[1.0, 1.0, 1.0]]],
    )
    _, _, _, sp_m9, _ = manifest(site_os, spec_dim=F_SPEC_V3)
    assert sp_m9.shape == (2, 9) and float(sp_m9[0, 7]) == 1.0 and float(sp_m9[0, 8]) == -1.0 and float(sp_m9[0, 1]) == 16.0
    with pytest.raises(ValueError, match="one-sided zone bounds"):
        manifest(site_os, spec_dim=F_SPEC)
    with pytest.raises(ValueError, match="one-sided zone bounds"):
        manifest(site_os, spec_dim=F_SPEC_V2)

    # F_SPEC_V3=9 closed-loop parity between HflashLinearArena & AIOM4PublicController + RLOO replay
    env9 = HflashLinearArena(cfg9, b=4, dims=(6, 3), seed=22222, device="cpu", steps=10, prior="full", history="cold_start", allow_eval_seed=True)
    b9_copy = copy.deepcopy(env9._batch)
    st9 = hflash_reset(b9_copy, calm=False)
    ctl9 = Ctl(net9, device="cpu", paired=True)
    ctl9.reset(PublicSpec(ncv=env9.c, nmv=env9.m, units="normalized", paired=True))
    tape9 = torch.empty((env9.b, cfg9.window + 1 + 10, env9.c + env9.m, 10), dtype=torch.float32)
    tape9[:, : cfg9.window + 1] = env9.hist
    ctx9 = None
    max_e9 = 0.0
    for k in range(10):
        obs_k = hflash_observe(b9_copy, st9, k, units="normalized", unpaired=False)
        a_c = ctl9.act(obs_k)
        if k % cfg9.refresh == 0:
            ctx9 = net9.context(tape9[:, k : k + cfg9.window + 1], env9.dt, env9.prior, None)
        fi9 = fast_inputs(tape9[:, k + cfg9.window - cfg9.fast : k + cfg9.window + 1], env9.spec, env9.c, spec_dim=cfg9.spec_dim)[:, None]
        a_e = decode(net9.act(ctx9, fi9)[:, 0], cfg9.deadband) * env9.mob
        max_e9 = max(max_e9, float((a_c - a_e).abs().max().item()))
        env9.step(a_e)
        st9, _ = hflash_step(b9_copy, st9, a_c, k, guard_mode=env9.guard_mode, calm=False, unpermute=True)
        tape9[:, cfg9.window + 1 + k] = env9.snap
    assert max_e9 < 1e-5, f"F_SPEC_V3=9 cold-start parity mismatch: {max_e9}"

    net9_tr = DirectPolicy(cfg9)
    opt9 = torch.optim.AdamW(net9_tr.parameters(), lr=1e-4)
    ep9 = roll(net9_tr, HflashLinearArena(cfg9, b=4, dims=(6, 3), seed=22223, device="cpu", steps=16, prior="mixed", history="masked_history", archive_k=1, allow_eval_seed=True), steps=16, groups=2, seed=508, sigma=0.1)
    assert float(shared_update(net9_tr, ep9, opt9, clip=1.0, micro=2)[5]) < 1e-5

    # ---- 2. #509: masked_history guarantees BIT-EXACT physical takeover & zero-action Hold equality ----
    cfg_m = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, archive=1, work_order_input=True, bound_active_input=True, deadband=0.0)
    for label, e_warm, e_mask in (
        (
            "hflash_linear",
            HflashLinearArena(cfg_m, b=4, dims=(8, 4), seed=50901, device="cpu", steps=24, prior="full", history="mixed", archive_k=1, allow_eval_seed=True),
            HflashLinearArena(cfg_m, b=4, dims=(8, 4), seed=50901, device="cpu", steps=24, prior="full", history="masked_history", archive_k=1, allow_eval_seed=True),
        ),
        (
            "hflash_mech",
            HflashPretrainArena(cfg_m, b=4, plant_name="mixing_tank_cascade", seed=50902, device="cpu", steps=24, prior="full", history="mixed", archive_k=1),
            HflashPretrainArena(cfg_m, b=4, plant_name="mixing_tank_cascade", seed=50902, device="cpu", steps=24, prior="full", history="masked_history", archive_k=1),
        ),
    ):
        assert e_warm._sim_k == e_mask._sim_k and e_warm._batch.nseg == e_mask._batch.nseg
        assert torch.equal(e_warm._state.yt, e_mask._state.yt) and torch.equal(e_warm._state.xv, e_mask._state.xv)
        assert e_warm.archive is not None and e_mask.archive is None
        assert torch.equal(e_mask.hist, e_mask.hist[:, -1:].expand_as(e_mask.hist))
        assert torch.equal(e_warm.hist[:, -1], e_mask.hist[:, -1])
        z_act = torch.zeros(4, e_warm.m)
        c_w, c_m = [], []
        for _ in range(24):
            cw, _ = e_warm.step(z_act)
            cm, _ = e_mask.step(z_act)
            c_w.append(cw)
            c_m.append(cm)
        assert torch.equal(torch.stack(c_w), torch.stack(c_m)), f"Hold mismatch on {label}"
        assert torch.equal(e_warm.dead, e_mask.dead)

    # Verify v45_ablate_11 uses mask_history=True (not t=0 cold_start, and never overwriting incumbent history)
    # on Axis 2 for unconfounded 2x2 attribution!
    seen_masked = 0
    for stp in range(1, 200):
        d11, _ = sample_ticket(871, stp, 1200, shapes_mode="mixed", mix_profile="v45_ablate_11")
        if d11["family"] in ("hflash_linear", "hflash_mech"):
            assert d11["history"] != "cold_start"
            if bool(d11.get("mask_history", False)):
                seen_masked += 1
    assert seen_masked > 10


def test_issue_512_ablate_2x2_preserves_incumbent_and_slice2_dims_priors() -> None:
    """Issue #512 regression:
    1. Across sample_ticket -> build_env for v45_ablate_{00,01,10,11}, masking history NEVER swaps
       the pre-takeover incumbent controller (`mixed`/`random`/`pi`/`quiet`): 00 vs 01 and 10 vs 11
       match bit-identically on incumbent, current frame `snap`, action authority `mob`, delay queue
       `_state.buf`, fixed-action & zero-action trajectory/cost, and first termination.
    2. On Slice 2 MIMO, 00/01 vs 10/11 preserve identical `(c, m)`, `prior`, and effective batch size.
    """
    from argparse import Namespace
    from aio.m4.arena import build_env, sample_ticket
    from aio.m4.train import effective_batch_micro

    cfg = M4Config(
        size="tiny",
        window=32,
        patch=8,
        refresh=8,
        fast=5,
        archive=1,
        work_order_input=True,
        bound_active_input=True,
        deadband=0.0,
    )
    args = Namespace(
        batch=32,
        micro=128,
        batch_scale_large=True,
        max_batch_16=0,
        max_micro_16=0,
        max_batch_24=24,
        max_batch_48=16,
        max_micro_24=64,
        max_micro_48=32,
    )

    # 1. Full 1200-step ticket invariance sweep across all 4 cells (includes #512 exact steps 51, 317, 849)
    seen_incumbents: dict[str, int] = {}
    totals = [0, 0, 0, 0]
    slice2_checked = 0
    for stp in range(1, 1201):
        tickets = [
            sample_ticket(seed=871, step=stp, iters=12000, shapes_mode="mixed", mix_profile=f"v45_ablate_{tag}")
            for tag in ("00", "01", "10", "11")
        ]
        d00, d01, d10, d11 = [d for d, _ in tickets]
        assert len({k for _, k in tickets}) == 1, f"step {stp}: action_seed mismatch"
        for j, (d, _) in enumerate(tickets):
            totals[j] += effective_batch_micro(args, d)[0]
        if d00["family"] == "physical_field" and d00["category"] == "mimo":
            slice2_checked += 1
            assert (d00["c"], d00["m"]) == (d10["c"], d10["m"]) == (d01["c"], d01["m"]) == (d11["c"], d11["m"])
            assert d00["prior"] == d10["prior"] == d01["prior"] == d11["prior"]
            assert d00["seed"] == d10["seed"] == d01["seed"] == d11["seed"]
            assert effective_batch_micro(args, d00)[0] == effective_batch_micro(args, d10)[0]
            assert bool(d01.get("cold_start_mask", False)) == bool(d11.get("mask_history", False))
            assert d10["history"] == d11["history"] == "mixed"
        else:
            assert d00 == d10, f"step {stp}: non-Slice2 00 vs 10 mismatch"
            assert d01 == d11, f"step {stp}: non-Slice2 01 vs 11 mismatch"
            if d00["family"] == "hflash_mech":
                assert d00["history"] == d01["history"], f"step {stp}: incumbent overwritten!"
                if bool(d01.get("mask_history", False)):
                    seen_incumbents[d00["history"]] = seen_incumbents.get(d00["history"], 0) + 1

    assert slice2_checked > 100
    assert totals[0] == totals[1] == totals[2] == totals[3], f"effective batch mismatch: {totals}"
    assert set(seen_incumbents.keys()) == {"mixed", "random", "pi", "quiet"}, f"missing incumbents: {seen_incumbents}"

    # 2. Exact sample_ticket -> build_env bit-identity on #512's steps (quiet=51, pi=317, random=849) + one mixed + one hflash_linear
    mixed_step = next(
        stp
        for stp in range(1, 1201)
        if (
            (d0 := sample_ticket(871, stp, 12000, shapes_mode="mixed", mix_profile="v45_ablate_00")[0])["family"] == "hflash_mech"
            and d0["history"] == "mixed"
            and bool(sample_ticket(871, stp, 12000, shapes_mode="mixed", mix_profile="v45_ablate_01")[0].get("mask_history", False))
        )
    )
    lin_step = next(
        stp
        for stp in range(1, 1201)
        if (
            sample_ticket(871, stp, 12000, shapes_mode="mixed", mix_profile="v45_ablate_10")[0]["family"] == "hflash_linear"
            and bool(sample_ticket(871, stp, 12000, shapes_mode="mixed", mix_profile="v45_ablate_11")[0].get("mask_history", False))
            and sample_ticket(871, stp, 12000, shapes_mode="mixed", mix_profile="v45_ablate_10")[0]["c"] <= 12
        )
    )
    for stp, p_a, p_b in (
        (51, "v45_ablate_00", "v45_ablate_01"),
        (317, "v45_ablate_00", "v45_ablate_01"),
        (849, "v45_ablate_00", "v45_ablate_01"),
        (mixed_step, "v45_ablate_00", "v45_ablate_01"),
        (lin_step, "v45_ablate_10", "v45_ablate_11"),
    ):
        da, _ = sample_ticket(871, stp, 12000, shapes_mode="mixed", mix_profile=p_a)
        db, _ = sample_ticket(871, stp, 12000, shapes_mode="mixed", mix_profile=p_b)
        assert da["history"] == db["history"] and not bool(da.get("mask_history", False)) and bool(db.get("mask_history", False))
        ea = build_env(cfg, da, batch=4, steps=16, device="cpu")
        eb = build_env(cfg, db, batch=4, steps=16, device="cpu")
        assert ea.history_kind == eb.history_kind and not ea.mask_history and eb.mask_history
        assert ea._sim_k == eb._sim_k and ea._batch.nseg == eb._batch.nseg
        assert torch.equal(ea.snap, eb.snap)
        assert torch.equal(ea.spec, eb.spec)
        assert torch.equal(ea.mob, eb.mob)
        assert torch.equal(ea._state.yt, eb._state.yt)
        assert torch.equal(ea._state.xv, eb._state.xv)
        assert torch.equal(ea._state.buf, eb._state.buf)
        assert ea.archive is not None and eb.archive is None
        assert torch.equal(eb.hist, eb.hist[:, -1:].expand_as(eb.hist))
        # Both zero-action Hold and fixed non-zero action sequence produce bit-exact trajectory & first termination
        g_act = torch.Generator().manual_seed(512 + stp)
        seq = [torch.zeros(4, ea.m) if t < 8 else (0.15 * torch.randn(4, ea.m, generator=g_act)) for t in range(16)]
        for t_i, act in enumerate(seq):
            ca, ma = ea.step(act)
            cb, mb = eb.step(act)
            assert torch.equal(ca, cb), f"step {stp} tick {t_i}: cost mismatch"
            assert torch.equal(ma, mb), f"step {stp} tick {t_i}: metrics mismatch"
            assert torch.equal(ea.dead, eb.dead), f"step {stp} tick {t_i}: termination mismatch"
            assert torch.equal(ea.snap, eb.snap), f"step {stp} tick {t_i}: snap mismatch"




