"""Comprehensive verification suite for Issue #576 P0 Early-Trip Suicide-Reward Elimination & Branch Ordering.

Covers every mathematical invariant, synthetic reproducer, real Hflash `safety_trip_unstable` batch,
5-way termination semantics, `log1p` dynamic-range / RMS preservation, and 720-step `return_segment_steps`
cut isolation for `compute_separated_rloo_gae_advantages` in `aio/m4/rl_v5.py`:
  1. AST zero-CPU-sync audit on `aio/m4/rl_v5.py` (ZERO `.item()`, `.nonzero()`, `.cpu()`, `.tolist()`).
  2. Exact `#576` synthetic reproducers (`one()`, `one(64)`, `one(64, value=-50.)`, `one(64, value=-500.)`,
     `one(64, finish=5.0)`, `gae_mix=0.5 & 1.0`) verifying `adv[trip, k-1] < 0`, `adv[trip, k-1] < adv[surv, k-1]`,
     and strict PPO loss monotonicity `loss(-0.01) < loss(0.0) < loss(+0.01)` across BOTH `absorbing` and
     `absorbing_lex`.
  3. Exact 4-batch real Hflash `safety_trip_unstable` reproducer (tickets `10, 25, 65, 83`, `tiny`, `seed=41`,
     `steps=256`, `G=4`): `bad == 0` across all 4 batches (was `25/25` mixed trip branches / `2337/4161` ticks).
  4. Clean 5-way termination semantics (`started_live==0`, `event_trip`, `event_fail`, live `auth_revoked`,
     `time_trunc`) & strict tier ordering `event_fail < event_trip < 0 < surviving`.
  5. All-tripping group strict survival-time ordering (`k=32 < 64 < 120 < 180`) + adversarial late-trip dominance.
  6. `log1p` dynamic range & healthy-unit RMS preservation when 1/64 sibling trips (ZERO RMS collapse).
  7. `return_segment_steps=256` on `T=720`: bit-identical `valid_mask` vs `return_segment_steps=0` with exact
     `0.0` return/GAE/survival isolation across ticks `256` and `512`.
  8. Edge cases (`groups=1`, `values` shape `(NG, T+1)`, `gamma=1.0`, all `started_live==0`, input validation).
"""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch

from aio.m4.core_v5 import M5TrainWrapper
from aio.m4.m5_trainer import (
    M5TrainConfig,
    build_hflash_batch_for_ticket,
    rollout_m5_batch,
    sample_v50_ticket,
)
from aio.m4.rl_v5 import (
    compute_separated_rloo_gae_advantages,
    critic_huber_loss,
    gaussian_logp,
    ppo_dual_clip_ema_kl_loss,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ==============================================================================
# 1. Zero-CPU-Sync AST Audit on aio/m4/rl_v5.py
# ==============================================================================
def test_zero_cpu_sync_ast_audit_on_rl_v5() -> None:
    src = (REPO_ROOT / "aio/m4/rl_v5.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="aio/m4/rl_v5.py")
    forbidden_attrs = {"item", "nonzero", "cpu", "tolist", "numpy", "synchronize"}
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in forbidden_attrs:
                found.append((int(getattr(node, "lineno", 0)), node.func.attr))
    assert not found, f"Forbidden CPU-sync calls in aio/m4/rl_v5.py: {found}"


# ==============================================================================
# 2. Exact #576 Synthetic Reproducers & Strict PPO Loss Monotonicity
# ==============================================================================
@pytest.mark.parametrize("trip_mode", ["absorbing", "absorbing_lex"])
@pytest.mark.parametrize(
    ("b_units", "value_const", "finish_cost", "gae_mix"),
    [
        (1, 0.0, 1.0, 0.5),
        (64, 0.0, 1.0, 0.5),
        (64, -50.0, 1.0, 0.5),
        (64, -500.0, 1.0, 0.5),
        (64, -500.0, 1.0, 1.0),
        (64, 0.0, 5.0, 0.5),
        (64, -50.0, 5.0, 0.5),
        (64, 50.0, 1.0, 0.5),
    ],
)
def test_synthetic_early_trip_reproducers_and_ppo_loss_monotonicity(
    trip_mode: str,
    b_units: int,
    value_const: float,
    finish_cost: float,
    gae_mix: float,
) -> None:
    g_forks, t_len, k_trip = 4, 256, 64
    ng = b_units * g_forks
    raw_op = torch.full((ng, t_len), float(finish_cost))
    events = torch.zeros((ng, t_len))
    active = torch.ones((ng, t_len))

    # Fork 1 of base unit 0 incurs an avoidable safety trip at tick k_trip
    events[1, k_trip] = 1.0
    raw_op[1, k_trip:] = 0.0
    active[1, k_trip + 1 :] = 0.0

    values = torch.full((ng, t_len), float(value_const))
    last_v = torch.full((ng,), float(value_const)) * active[:, -1]

    out = compute_separated_rloo_gae_advantages(
        raw_op,
        events,
        active,
        groups=g_forks,
        values=values,
        last_value=last_v,
        gae_mix=gae_mix,
        trip_mode=trip_mode,
    )
    adv = out["adv"]
    vm = out["valid_mask"]
    vt = out["value_targets"]

    assert torch.isfinite(adv).all()
    assert torch.isfinite(vt).all()
    assert float(adv.min()) >= -3.0 - 1e-6 and float(adv.max()) <= 3.0 + 1e-6
    assert float(out["adv_surv"].min()) >= -2.0 - 1e-6 and float(out["adv_surv"].max()) <= 2.0 + 1e-6

    # No post-trip credit on t > k_trip, while action at k_trip (and k_trip - 1) receives negative credit
    assert float(vm[1, k_trip + 1 :].abs().max()) == 0.0
    assert float(adv[1, k_trip + 1 :].abs().max()) == 0.0
    assert float(vm[1, k_trip - 1]) == 1.0 and float(vm[1, k_trip]) == 1.0

    # Strict anti-suicide ordering at k_trip - 1 and k_trip
    assert float(adv[1, k_trip - 1]) < 0.0
    assert float(adv[1, k_trip - 1]) < float(adv[2, k_trip - 1])
    assert float(adv[1, k_trip]) < 0.0
    assert float(adv[1, k_trip]) < float(adv[2, k_trip])
    assert float(vt[1, k_trip - 1]) < float(vt[2, k_trip - 1])

    # Strict PPO loss monotonicity: moving mu toward tripping action (+0.01) MUST increase PPO loss!
    act = torch.zeros((ng, t_len, 1))
    act[1, k_trip - 1, 0] = 1.0
    mu0 = torch.zeros((ng, t_len, 1))
    std0 = torch.full((ng, t_len, 1), 0.25)
    old_lp = gaussian_logp(act, mu0, std0)
    mask_k = torch.zeros((ng, t_len))
    mask_k[:g_forks, k_trip - 1] = 1.0

    losses: dict[float, float] = {}
    for dmu in (-0.01, 0.0, +0.01):
        mu = mu0.clone()
        mu[:, k_trip - 1, 0] = dmu
        lp = gaussian_logp(act, mu, std0)
        ld = ppo_dual_clip_ema_kl_loss(
            lp,
            old_lp,
            adv,
            mu,
            std0,
            mu0,
            std0,
            mask=mask_k,
            beta_kl=0.0,
            ent_coef=0.0,
        )
        losses[dmu] = float(ld["policy_loss"])
    assert losses[-0.01] < losses[0.0] < losses[+0.01], f"Non-monotonic PPO loss: {losses}"


# ==============================================================================
# 3. Exact 4-Batch Real Hflash `safety_trip_unstable` Reproducer (Tickets 10, 25, 65, 83)
# ==============================================================================
def test_real_hflash_safety_trip_unstable_four_batches_zero_inversions(monkeypatch: pytest.MonkeyPatch) -> None:
    import aio.m4.m5_trainer as m5_tr

    monkeypatch.setattr(m5_tr, "_mix_hash", m5_tr._mix_hash_legacy_8b)
    train_cfg = M5TrainConfig(size="tiny", steps=256, groups=4)
    torch.manual_seed(41)
    wrapper = M5TrainWrapper(train_cfg.to_m5_config(), priv_dim=16, use_critic=True).eval()

    bufs = []
    for tidx in (10, 25, 65, 83):
        tk = sample_v50_ticket(tidx, train_cfg)
        assert tk.family == "safety_trip_unstable", f"Ticket {tidx} unexpected family {tk.family!r}"
        batch, state, _ = build_hflash_batch_for_ticket(tk, steps=train_cfg.steps, device="cpu")
        buf = rollout_m5_batch(wrapper, batch, state, tk, train_cfg, device=torch.device("cpu"), use_bf16=False)
        bufs.append((tidx, buf))

    for mode in ("absorbing", "absorbing_lex"):
        tot_branches = 0
        bad_k1 = 0
        bad_order_all_t = 0
        bad_sign_all_t = 0
        tot_all_t = 0

        for tidx, buf in bufs:
            out = compute_separated_rloo_gae_advantages(
                buf.raw_op,
                buf.events,
                buf.alive,
                groups=buf.groups,
                started_live=buf.started_live,
                values=buf.values_old,
                last_value=buf.last_value,
                cost_scale=train_cfg.cost_scale,
                gamma=train_cfg.gamma,
                gae_lambda=train_cfg.gae_lambda,
                gae_mix=train_cfg.gae_mix,
                tail_mask_steps=train_cfg.tail_mask_steps,
                surv_weight=train_cfg.surv_weight,
                surv_clip=train_cfg.surv_clip,
                cvar_weight=train_cfg.cvar_weight,
                adv_clip=train_cfg.adv_clip,
                trip_mode=mode,
            )
            adv = out["adv"]
            vm = out["valid_mask"]
            vt = out["value_targets"]
            assert torch.isfinite(adv).all() and torch.isfinite(vt).all()
            assert 0.8 <= float(out["adv_rms"]) <= 1.15

            # Verify critic Huber loss is finite and well-behaved
            v_pred = buf.values_old.detach().clone().requires_grad_(True)
            v_loss = critic_huber_loss(v_pred, vt, mask=vm)
            assert torch.isfinite(v_loss)
            v_loss.backward()
            assert v_pred.grad is not None and torch.isfinite(v_pred.grad).all()

            b_sz = buf.raw_op.shape[0] // buf.groups
            g_sz = buf.groups
            ev_ep = buf.events.sum(dim=1) > 0.5
            sl = buf.started_live > 0.5

            for bi in range(b_sz):
                idxs = [bi * g_sz + gi for gi in range(g_sz)]
                if not bool(sl[idxs[0]]):
                    assert float(vm[idxs].abs().max()) == 0.0
                    assert float(adv[idxs].abs().max()) == 0.0
                    continue
                trips = [i for i in idxs if bool(ev_ep[i])]
                survs = [i for i in idxs if not bool(ev_ep[i])]
                if not (trips and survs):
                    continue
                for ti_idx in trips:
                    k_ev = int(buf.events[ti_idx].argmax().item())
                    t_check = k_ev - 1 if k_ev > 0 else 0
                    if float(vm[ti_idx, t_check]) > 0.5:
                        tot_branches += 1
                        a_tr = float(adv[ti_idx, t_check])
                        a_s_min = min(float(adv[si, t_check]) for si in survs)
                        if a_tr >= 0.0 or a_tr >= a_s_min:
                            bad_k1 += 1
                    for t in range(k_ev + 1):
                        if float(vm[ti_idx, t]) > 0.5:
                            tot_all_t += 1
                            a_t = float(adv[ti_idx, t])
                            a_s_min = min(float(adv[si, t]) for si in survs)
                            if a_t >= a_s_min:
                                bad_order_all_t += 1
                            if a_t >= 0.0:
                                bad_sign_all_t += 1

        assert tot_branches >= 20, f"Expected >=20 mixed tripping branches across 4 batches, got {tot_branches}"
        assert bad_k1 == 0, f"mode={mode}: {bad_k1}/{tot_branches} tripping branches failed at k_ev-1!"
        assert bad_order_all_t == 0, f"mode={mode}: {bad_order_all_t}/{tot_all_t} pre-trip ticks inverted vs survivors!"
        if mode == "absorbing_lex":
            assert bad_sign_all_t == 0, f"absorbing_lex: {bad_sign_all_t}/{tot_all_t} mixed pre-trip ticks had adv >= 0!"


# ==============================================================================
# 4. Five-Way Termination Distinction & Strict Tier Ordering (fail < trip < 0 < surv)
# ==============================================================================
@pytest.mark.parametrize("trip_mode", ["absorbing", "absorbing_lex"])
@pytest.mark.parametrize("b_units", [1, 64])
@pytest.mark.parametrize("v_const", [0.0, -50.0, -500.0])
def test_event_fail_strictly_worse_than_event_trip_and_survival(
    trip_mode: str,
    b_units: int,
    v_const: float,
) -> None:
    g_forks, t_len, k_ev = 4, 256, 64
    ng = b_units * g_forks
    gen = torch.Generator().manual_seed(77)
    raw_op = torch.rand((ng, t_len), generator=gen) * 4.0 + 0.5
    ev_trip = torch.zeros((ng, t_len))
    ev_fail = torch.zeros((ng, t_len))
    active = torch.ones((ng, t_len))

    # Unit 0: forks 0,3 survive; fork 1 incurs avoidable trip at k_ev; fork 2 incurs numeric/hard fail at k_ev
    raw_op[1, :k_ev] = raw_op[0, :k_ev]
    raw_op[2, :k_ev] = raw_op[0, :k_ev]
    ev_trip[1, k_ev] = 1.0
    raw_op[1, k_ev:] = 0.0
    active[1, k_ev + 1 :] = 0.0

    ev_fail[2, k_ev] = 1.0
    raw_op[2, k_ev:] = 0.0
    active[2, k_ev + 1 :] = 0.0

    values = torch.full((ng, t_len), float(v_const))
    last_v = torch.full((ng,), float(v_const)) * active[:, -1]

    out = compute_separated_rloo_gae_advantages(
        raw_op,
        ev_trip + ev_fail,
        active,
        groups=g_forks,
        values=values,
        last_value=last_v,
        gae_mix=0.5,
        event_trip=ev_trip,
        event_fail=ev_fail,
        trip_mode=trip_mode,
    )
    adv = out["adv"]
    vt = out["value_targets"]
    for t_chk in (k_ev - 1, k_ev):
        a_fail = float(adv[2, t_chk])
        a_trip = float(adv[1, t_chk])
        a_surv_min = min(float(adv[0, t_chk]), float(adv[3, t_chk]))
        assert a_fail < a_trip < 0.0 < a_surv_min, (
            f"Tier violation mode={trip_mode} B={b_units} V={v_const} t={t_chk}: "
            f"fail={a_fail:.4f}, trip={a_trip:.4f}, surv_min={a_surv_min:.4f}"
        )
        assert float(vt[2, t_chk]) < float(vt[1, t_chk]) < float(vt[0, t_chk])


def test_started_live_zero_auth_revoked_and_time_trunc_semantics() -> None:
    b_units, g_forks, t_len = 8, 4, 160
    ng = b_units * g_forks
    gen = torch.Generator().manual_seed(314)
    raw_op = torch.rand((ng, t_len), generator=gen) * 5.0 + 0.5
    events = torch.zeros((ng, t_len))
    active = torch.ones((ng, t_len))
    values = -torch.rand((ng, t_len), generator=gen) * 15.0
    last_v = -torch.rand((ng,), generator=gen) * 15.0

    # A. started_live == 0 on base units 0 and 1 -> exact 0.0 credit & excluded from CVaR/baselines/RMS/critic
    started_live = torch.ones((ng,))
    started_live[: 2 * g_forks] = 0.0
    raw_op[: 2 * g_forks] = 999.0  # extreme dummy cost on pre-handover dead units MUST NOT leak into CVaR/RMS!
    events[0, 10] = 1.0

    out_sl = compute_separated_rloo_gae_advantages(
        raw_op,
        events,
        active,
        groups=g_forks,
        started_live=started_live,
        values=values,
        last_value=last_v,
        cvar_weight=1.0,
        cvar_frac=0.25,
        tail_mask_steps=32,
    )
    assert float(out_sl["valid_mask"][: 2 * g_forks].abs().max()) == 0.0
    assert float(out_sl["adv"][: 2 * g_forks].abs().max()) == 0.0
    assert float(out_sl["adv_op"][: 2 * g_forks].abs().max()) == 0.0
    assert float(out_sl["adv_surv"][: 2 * g_forks].abs().max()) == 0.0
    assert float(out_sl["cost_op"][: 2 * g_forks].abs().max()) == 0.0
    assert float(out_sl["unit_weights"][: 2 * g_forks].abs().max()) == 0.0
    assert float(out_sl["value_targets"][: 2 * g_forks].abs().max()) == 0.0
    # Mean unit_weights across live units equals 1.0 cleanly (pre-handover dead units excluded!)
    live_uw = out_sl["unit_weights"][2 * g_forks :, 0]
    assert math.isclose(float(live_uw.mean()), 1.0, abs_tol=1e-5)

    # Compare live units against a clean batch with pre-handover dead units removed: MUST BE BIT-IDENTICAL!
    out_live_only = compute_separated_rloo_gae_advantages(
        raw_op[2 * g_forks :],
        events[2 * g_forks :],
        active[2 * g_forks :],
        groups=g_forks,
        values=values[2 * g_forks :],
        last_value=last_v[2 * g_forks :],
        cvar_weight=1.0,
        cvar_frac=0.25,
        tail_mask_steps=32,
    )
    assert torch.allclose(out_sl["adv"][2 * g_forks :], out_live_only["adv"], atol=1e-6)
    assert torch.allclose(out_sl["unit_weights"][2 * g_forks :], out_live_only["unit_weights"], atol=1e-6)

    # B. auth_revoked (no write auth while alive) is NEVER treated as a trip/failure!
    #    Test BOTH active_mask=1 AND active_mask=0 during auth_revoked, plus erroneous event flag on revoked tick!
    raw_ar = torch.full((4, 128), 2.0)
    vals_ar = torch.full((4, 128), -20.0)
    lv_ar = torch.full((4,), -20.0)
    auth_rev = torch.zeros((4, 128))
    auth_rev[1, 40:80] = 1.0  # fork 1 loses write auth during ticks 40..79 while staying alive!
    ev_polluted = torch.zeros((4, 128))
    ev_polluted[1, 40] = 1.0  # even if upstream polluted events on auth_revoked tick, it MUST be ignored!

    for zero_act_during_rev in (False, True):
        act_ar = torch.ones((4, 128))
        if zero_act_during_rev:
            act_ar[1, 40:80] = 0.0
        out_ar = compute_separated_rloo_gae_advantages(
            raw_ar,
            ev_polluted,
            act_ar,
            groups=4,
            values=vals_ar,
            last_value=lv_ar,
            gae_mix=0.5,
            tail_mask_steps=32,
            auth_revoked=auth_rev,
        )
        # Zero survival penalty, zero absorbing cost, live cost preserved through revoked window, valid_mask=0 on revoked ticks
        assert float(out_ar["adv_surv"].abs().max()) == 0.0
        assert float(out_ar["valid_mask"][1, 40:80].abs().max()) == 0.0
        assert float(out_ar["valid_mask"][1, 39]) == 1.0 and float(out_ar["valid_mask"][1, 80]) == 1.0
        expected_live_c = math.log1p(2.0 / 2.0)
        assert torch.allclose(out_ar["cost_op"][1, 40:80], torch.full((40,), expected_live_c), atol=1e-6)
        # Equal live cost across all 4 forks -> zero advantage at tick 39 (neither trip penalty nor suicide reward!)
        assert abs(float(out_ar["adv"][1, 39])) < 1e-6
        assert torch.allclose(out_ar["value_targets"][1], out_ar["value_targets"][0], atol=1e-5)

    # C. time_trunc clean bootstrapping with last_value
    raw_tt = torch.ones((4, 32))
    ev_tt = torch.zeros((4, 32))
    act_tt = torch.ones((4, 32))
    vals_tt = torch.full((4, 32), -10.0)
    lv1 = torch.full((4,), -10.0)
    lv2 = torch.full((4,), -20.0)
    o_tt1 = compute_separated_rloo_gae_advantages(
        raw_tt, ev_tt, act_tt, groups=4, values=vals_tt, last_value=lv1, gamma=0.99, tail_mask_steps=0
    )
    o_tt2 = compute_separated_rloo_gae_advantages(
        raw_tt, ev_tt, act_tt, groups=4, values=vals_tt, last_value=lv2, gamma=0.99, tail_mask_steps=0
    )
    # At final tick T-1: value_targets[:, -1] = r_{T-1} + gamma * last_value -> exact delta = gamma * (-10) = -9.9!
    vt_diff = o_tt2["value_targets"][:, -1] - o_tt1["value_targets"][:, -1]
    assert torch.allclose(vt_diff, torch.full((4,), 0.99 * (-10.0)), atol=1e-5)

    # D. Legacy backward compatibility (event_trip=None, event_fail=None == event_trip=events) & cumulative-flag idempotence
    ev_imp = torch.zeros((4, 64))
    ev_imp[1, 20] = 1.0
    ev_cum = torch.zeros((4, 64))
    ev_cum[1, 20:] = 1.0  # cumulative tripped flag instead of impulse!
    act_c = torch.ones((4, 64))
    act_c[1, 21:] = 0.0
    r_c = torch.ones((4, 64))
    r_c[1, 20:] = 0.0
    o_leg = compute_separated_rloo_gae_advantages(r_c, ev_imp, act_c, groups=4, tail_mask_steps=16)
    o_exp = compute_separated_rloo_gae_advantages(
        r_c, torch.zeros_like(ev_imp), act_c, groups=4, tail_mask_steps=16, event_trip=ev_imp
    )
    o_cum = compute_separated_rloo_gae_advantages(r_c, ev_cum, torch.ones((4, 64)), groups=4, tail_mask_steps=16)
    for key in ("adv", "adv_op", "adv_surv", "valid_mask", "cost_op"):
        assert torch.allclose(o_leg[key], o_exp[key], atol=1e-6)
        assert torch.allclose(o_leg[key], o_cum[key], atol=1e-6)


# ==============================================================================
# 5. All-Tripping Group Later-Trip Preference & Adversarial Late-Trip Lex Dominance
# ==============================================================================
@pytest.mark.parametrize("trip_mode", ["absorbing", "absorbing_lex"])
@pytest.mark.parametrize("b_units", [1, 64])
def test_all_tripping_group_strictly_prefers_later_trip(trip_mode: str, b_units: int) -> None:
    g_forks, t_len = 4, 256
    ng = b_units * g_forks
    gen = torch.Generator().manual_seed(2026)
    raw_op = torch.rand((ng, t_len), generator=gen) * 4.0 + 0.5
    events = torch.zeros((ng, t_len))
    active = torch.ones((ng, t_len))

    trip_ticks = (32, 64, 120, 180)
    for gi, ki in enumerate(trip_ticks):
        raw_op[gi, :ki] = 1.0
        events[gi, ki] = 1.0
        raw_op[gi, ki:] = 0.0
        active[gi, ki + 1 :] = 0.0

    values = torch.full((ng, t_len), -50.0)
    last_v = torch.full((ng,), -50.0) * active[:, -1]

    out = compute_separated_rloo_gae_advantages(
        raw_op,
        events,
        active,
        groups=g_forks,
        values=values,
        last_value=last_v,
        gae_mix=0.5,
        trip_mode=trip_mode,
    )
    adv = out["adv"]
    vt = out["value_targets"]
    for t_chk in (0, 16, 31):
        vals_t = [float(adv[gi, t_chk]) for gi in range(g_forks)]
        assert vals_t[0] < vals_t[1] < vals_t[2] < vals_t[3], (
            f"All-trip order broken mode={trip_mode} B={b_units} t={t_chk}: {vals_t}"
        )
        vts_t = [float(vt[gi, t_chk]) for gi in range(g_forks)]
        assert vts_t[0] < vts_t[1] < vts_t[2] < vts_t[3]


def test_adversarial_late_trip_and_tiny_absorb_cost_lex_dominance() -> None:
    # Adversarial case 1: tick-0 trip (k_ev = 0)
    raw0 = torch.full((4, 64), 2.0)
    ev0 = torch.zeros((4, 64))
    act0 = torch.ones((4, 64))
    ev0[1, 0] = 1.0
    raw0[1, :] = 0.0
    act0[1, 1:] = 0.0
    o0 = compute_separated_rloo_gae_advantages(raw0, ev0, act0, groups=4, tail_mask_steps=16)
    assert float(o0["valid_mask"][1, 0]) == 1.0 and float(o0["valid_mask"][1, 1:].abs().max()) == 0.0
    assert float(o0["adv"][1, 0]) < 0.0 and float(o0["adv"][1, 0]) < float(o0["adv"][0, 0])

    # Adversarial case 2: tiny explicit trip_absorb_cost=0.05 + huge pre-trip survivor cost right before k=250
    raw_a = torch.full((4, 256), 1.0)
    raw_a[[0, 2, 3], 235:256] = 100.0
    raw_a[1, 235:250] = 0.0
    ev_a = torch.zeros((4, 256))
    ev_a[1, 250] = 1.0
    act_a = torch.ones((4, 256))
    raw_a[1, 250:] = 0.0
    act_a[1, 251:] = 0.0

    o_lex = compute_separated_rloo_gae_advantages(
        raw_a,
        ev_a,
        act_a,
        groups=4,
        tail_mask_steps=0,
        trip_absorb_cost=0.05,
        trip_mode="absorbing_lex",
    )
    for t in range(251):
        a_tr = float(o_lex["adv"][1, t])
        a_s_min = float(o_lex["adv"][[0, 2, 3], t].min())
        assert a_tr < 0.0 and a_tr < a_s_min, f"Lex dominance failed at t={t}: trip={a_tr:.4f}, surv_min={a_s_min:.4f}"


# ==============================================================================
# 6. `log1p` Dynamic Range & Healthy-Unit RMS Preservation Under 1/64 Trip
# ==============================================================================
def test_log1p_dynamic_range_and_healthy_unit_rms_preservation() -> None:
    b_units, g_forks, t_len, k_trip = 64, 4, 256, 64
    ng = b_units * g_forks
    gen = torch.Generator().manual_seed(909)
    # Wide operating cost dynamic range spanning [0.1, 100.0]
    raw_clean = torch.exp(torch.rand((ng, t_len), generator=gen) * math.log(1000.0)) * 0.1
    # Ensure unit 1 has crisp high-cost separation (raw_op=40 vs raw_op=80) to verify log1p tail signal!
    raw_clean[4, :] = 40.0
    raw_clean[5, :] = 80.0
    raw_clean[6, :] = 40.0
    raw_clean[7, :] = 40.0

    vals = -torch.rand((ng, t_len), generator=gen) * 30.0
    last_v = -torch.rand((ng,), generator=gen) * 30.0

    out_clean = compute_separated_rloo_gae_advantages(
        raw_clean,
        torch.zeros((ng, t_len)),
        torch.ones((ng, t_len)),
        groups=g_forks,
        values=vals,
        last_value=last_v,
        gae_mix=0.5,
    )

    # Now make ONLY 1 sibling in unit 0 trip at k_trip (1/64 units!)
    raw_trip = raw_clean.clone()
    ev_trip = torch.zeros((ng, t_len))
    act_trip = torch.ones((ng, t_len))
    ev_trip[1, k_trip] = 1.0
    raw_trip[1, k_trip:] = 0.0
    act_trip[1, k_trip + 1 :] = 0.0

    out_trip = compute_separated_rloo_gae_advantages(
        raw_trip,
        ev_trip,
        act_trip,
        groups=g_forks,
        values=vals,
        last_value=last_v * act_trip[:, -1],
        gae_mix=0.5,
    )

    # Healthy units 1..63 MUST NOT suffer batch-wide RMS collapse!
    a_c = out_clean["adv"][g_forks:, :192]
    a_t = out_trip["adv"][g_forks:, :192]
    rms_c = float(a_c.pow(2).mean().sqrt())
    rms_t = float(a_t.pow(2).mean().sqrt())
    ratio = rms_t / rms_c
    corr = float(torch.corrcoef(torch.stack([a_c.flatten(), a_t.flatten()]))[0, 1])
    assert 0.94 <= ratio <= 1.06, f"Healthy 63/64 RMS squashed: clean={rms_c:.4f}, trip={rms_t:.4f}, ratio={ratio:.4f}"
    assert corr > 0.9995, f"Healthy 63/64 advantage profile distorted: corr={corr:.6f}"

    # Verify high-cost log1p dynamic range on unit 1 (raw_op=40 beats raw_op=80 cleanly!)
    assert float(out_trip["adv"][4, 50]) > float(out_trip["adv"][5, 50]) + 0.1
    # And tripping fork 1 of unit 0 is strictly negative & below surviving siblings
    assert float(out_trip["adv"][1, k_trip - 1]) < 0.0
    assert float(out_trip["adv"][1, k_trip - 1]) < float(out_trip["adv"][2, k_trip - 1])


# ==============================================================================
# 7. Controlled 720-Step Continuity: `return_segment_steps=256` Cut Isolation
# ==============================================================================
def test_return_segment_steps_256_on_720_identical_valid_mask_and_strict_cut_isolation() -> None:
    b_units, g_forks, t_len = 2, 4, 720
    ng = b_units * g_forks
    gen = torch.Generator().manual_seed(720)
    raw = torch.rand((ng, t_len), generator=gen) * 5.0 + 0.5
    ev = torch.zeros((ng, t_len))
    act = torch.ones((ng, t_len))
    auth = torch.zeros((ng, t_len))
    auth[2, 100:120] = 1.0
    vals = -torch.rand((ng, t_len), generator=gen) * 15.0
    lv = -torch.rand((ng,), generator=gen) * 15.0

    # A. Bit-for-bit IDENTICAL `valid_mask` between return_segment_steps=0 and return_segment_steps=256
    o_full = compute_separated_rloo_gae_advantages(
        raw, ev, act, groups=g_forks, values=vals, last_value=lv,
        gae_mix=0.5, tail_mask_steps=64, auth_revoked=auth, return_segment_steps=0,
    )
    o_seg = compute_separated_rloo_gae_advantages(
        raw, ev, act, groups=g_forks, values=vals, last_value=lv,
        gae_mix=0.5, tail_mask_steps=64, auth_revoked=auth, return_segment_steps=256,
    )
    assert torch.equal(o_full["valid_mask"], o_seg["valid_mask"])
    assert float(o_seg["valid_mask"][:, -64:].abs().max()) == 0.0
    assert float(o_seg["valid_mask"][0, 255]) == 1.0 and float(o_seg["valid_mask"][0, 511]) == 1.0

    # B. Perturb segment 1 [256, 512) with a giant cost spike + a trip at t=300!
    raw_p1 = raw.clone()
    raw_p1[0, 260:420] += 80.0
    raw_p1[1, 300:] = 0.0
    ev_p1 = ev.clone()
    ev_p1[1, 300] = 1.0
    act_p1 = act.clone()
    act_p1[1, 301:] = 0.0

    o_full_p1 = compute_separated_rloo_gae_advantages(
        raw_p1, ev_p1, act_p1, groups=g_forks, values=vals, last_value=lv * act_p1[:, -1],
        gae_mix=0.5, tail_mask_steps=64, auth_revoked=auth, return_segment_steps=0,
    )
    o_seg_p1 = compute_separated_rloo_gae_advantages(
        raw_p1, ev_p1, act_p1, groups=g_forks, values=vals, last_value=lv * act_p1[:, -1],
        gae_mix=0.5, tail_mask_steps=64, auth_revoked=auth, return_segment_steps=256,
    )
    assert torch.equal(o_full_p1["valid_mask"], o_seg_p1["valid_mask"])
    # Under continuous (0): segment-1 shock & trip propagate backward into [0, 256)!
    assert float((o_full["value_targets"][:, :256] - o_full_p1["value_targets"][:, :256]).abs().max()) > 5.0
    assert float((o_full["adv_surv"][:, :256] - o_full_p1["adv_surv"][:, :256]).abs().max()) > 1.0
    # Under segmented (256): [0, 256) value_targets & adv_surv have EXACTLY 0.0 diff!
    assert float((o_seg["value_targets"][:, :256] - o_seg_p1["value_targets"][:, :256]).abs().max()) == 0.0
    assert float((o_seg["adv_surv"][:, :256] - o_seg_p1["adv_surv"][:, :256]).abs().max()) == 0.0
    # While inside segment 1 [256, 300], the trip at t=300 STILL gets strict negative dominance!
    assert float(o_seg_p1["adv"][1, 299]) < 0.0 and float(o_seg_p1["adv"][1, 299]) < float(o_seg_p1["adv"][0, 299])

    # C. Perturb segment 2 [512, 720) with a trip at t=550 -> BOTH [0, 256) AND [256, 512) are 0.0 diff!
    raw_p2 = raw.clone()
    raw_p2[3, 550:] = 0.0
    ev_p2 = ev.clone()
    ev_p2[3, 550] = 1.0
    act_p2 = act.clone()
    act_p2[3, 551:] = 0.0
    o_seg_p2 = compute_separated_rloo_gae_advantages(
        raw_p2, ev_p2, act_p2, groups=g_forks, values=vals, last_value=lv * act_p2[:, -1],
        gae_mix=0.5, tail_mask_steps=64, auth_revoked=auth, return_segment_steps=256,
    )
    assert float((o_seg["value_targets"][:, :512] - o_seg_p2["value_targets"][:, :512]).abs().max()) == 0.0
    assert float((o_seg["adv_surv"][:, :512] - o_seg_p2["adv_surv"][:, :512]).abs().max()) == 0.0

    # D. Segment 0 [0, 256) value_targets matches standalone 256-step rollout bootstrapped at V(s_256) to <1e-5!
    o_standalone_256 = compute_separated_rloo_gae_advantages(
        raw[:, :256], ev[:, :256], act[:, :256], groups=g_forks,
        values=vals[:, :256], last_value=vals[:, 256],
        gae_mix=0.5, tail_mask_steps=0, auth_revoked=auth[:, :256], return_segment_steps=0,
    )
    assert torch.allclose(o_seg["value_targets"][:, :256], o_standalone_256["value_targets"], atol=1e-5)


# ==============================================================================
# 8. Edge Cases & Input Validation
# ==============================================================================
def test_edge_cases_single_fork_t_plus_1_values_gamma_1_and_validation() -> None:
    # A. Single-fork (groups=1) with V=-500 and B=1 or B=8
    for b_sz in (1, 8):
        raw = torch.ones((b_sz, 64))
        ev = torch.zeros((b_sz, 64))
        act = torch.ones((b_sz, 64))
        ev[0, 20] = 1.0
        raw[0, 20:] = 0.0
        act[0, 21:] = 0.0
        vals = torch.full((b_sz, 64), -50.0)
        lv = torch.full((b_sz,), -50.0) * act[:, -1]
        out = compute_separated_rloo_gae_advantages(
            raw, ev, act, groups=1, values=vals, last_value=lv, tail_mask_steps=16
        )
        assert torch.isfinite(out["adv"]).all()
        assert float(out["adv"][0, 19]) < 0.0
        if b_sz > 1:
            assert float(out["adv"][0, 19]) < float(out["adv"][1, 19])

    # B. values shape (NG, T + 1) matches (NG, T) + last_value bit-for-bit
    gen = torch.Generator().manual_seed(55)
    raw = torch.rand((4, 32), generator=gen) * 5.0
    ev = torch.zeros((4, 32))
    act = torch.ones((4, 32))
    v_tp1 = -torch.rand((4, 33), generator=gen) * 10.0
    o_tp1 = compute_separated_rloo_gae_advantages(raw, ev, act, groups=4, values=v_tp1, tail_mask_steps=0)
    o_t = compute_separated_rloo_gae_advantages(
        raw, ev, act, groups=4, values=v_tp1[:, :-1], last_value=v_tp1[:, -1], tail_mask_steps=0
    )
    assert torch.allclose(o_tp1["adv"], o_t["adv"], atol=1e-6)
    assert torch.allclose(o_tp1["value_targets"], o_t["value_targets"], atol=1e-6)

    # C. gamma=1.0 & all started_live==0 stay finite and well-behaved
    o_g1 = compute_separated_rloo_gae_advantages(
        raw, ev, act, groups=4, values=v_tp1[:, :-1], last_value=v_tp1[:, -1], gamma=1.0, tail_mask_steps=0
    )
    assert torch.isfinite(o_g1["adv"]).all() and torch.isfinite(o_g1["value_targets"]).all()

    o_dead = compute_separated_rloo_gae_advantages(
        raw, ev, act, groups=4, started_live=torch.zeros(4), values=v_tp1[:, :-1], cvar_weight=1.0
    )
    assert float(o_dead["adv"].abs().max()) == 0.0
    assert float(o_dead["valid_mask"].abs().max()) == 0.0
    assert float(o_dead["unit_weights"].abs().max()) == 0.0

    # D. Validation errors
    with pytest.raises(ValueError, match="trip_mode"):
        compute_separated_rloo_gae_advantages(raw, ev, act, groups=4, trip_mode="invalid")
    with pytest.raises(ValueError, match="return_segment_steps"):
        compute_separated_rloo_gae_advantages(raw, ev, act, groups=4, return_segment_steps=-1)
    with pytest.raises(ValueError, match="trip_absorb_cost"):
        compute_separated_rloo_gae_advantages(raw, ev, act, groups=4, trip_absorb_cost=0.0)
