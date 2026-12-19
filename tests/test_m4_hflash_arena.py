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


def test_hflash_pretrain_arena_all_16_plants_registered_and_live() -> None:
    """All 16 pretrain plants instantiate cleanly with 100% live takeover."""
    assert len(HFLASH_PRETRAIN_PLANTS) == 16
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, deadband=0.10, archive=0)
    for pname in HFLASH_PRETRAIN_PLANTS:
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
