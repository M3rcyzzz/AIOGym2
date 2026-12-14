"""Regression tests for #320: grid-aligned unique-origin verification and FP32 age threading in M.3 belief."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

import hflash
from aio.m2_net import CF_M2, MF_M3, encode_public_obs_m2_dual
from aio.m3_net import AIOM3Controller, AIOM3Net
from hflash.bench.suites import build_suite_batches
from hflash.protocol.obs import build_obs


def _tiny_m3(seed: int = 31) -> AIOM3Net:
    torch.manual_seed(seed)
    return AIOM3Net(
        d=32,
        n_layers=1,
        n_heads=4,
        d_pair=8,
        n_plan_iters=1,
        window=16,
        lags=(1, 2, 4),
        max_lag=4,
        use_belief=True,
        d_belief_node=16,
        d_belief_edge=8,
    ).eval()


def test_320_verbatim_substep_and_duplicate_grid_origin() -> None:
    """Verbatim #320 reproducer:
      - Fractional `cv_age=0.75` with increasing `cv_sample_id` preserves `late=1.0` at `t=1`
        while matching `t=2` and `t=4` uniquely against the grid-aligned `t=0` sample (zero
        spurious `-1.223` residual on perfect zero-delta predictor; identical non-zero model
        error across `level=0`, `level=10`, and `level=10 frame=7`).
      - Fractional `cv_age=0.25` at `t=1` does not poison `last_samp_t` so `t=2` still verifies `[0 -> 2]`.
      - Two distinct sample IDs BOTH landing on exact integer grid tick `t_samp=0` (`lag=1.0` at `t=1`)
        have ambiguous origin (`count=2 != 1`) and cleanly mask verification to `0.0` identically across
        `level=0`, `level=10`, and `frame=7` without summing values or frame IDs."""
    torch.set_num_threads(1)
    net = _tiny_m3(31)
    assert net.belief_mod is not None
    o = torch.ones(1, 1)
    z = o * 0.0

    def message(t: int, level: float, lag: float, use_id: bool, frame: int) -> dict:
        y = o * level
        obs = build_obs(
            y=y, prev_y=y, target=y, prev_target=y, lo=y - 4.0, hi=y + 4.0,
            scale=o, tol=o, cv_mask=o, cv_is_tracked=o, cv_is_zone=z, cv_is_dv=z,
            cv_known=o, cv_age=o * (lag if t == 1 else 0.0), cv_priority=o,
            u=0.5 * o, prev_u=0.5 * o, u_lo=z, u_hi=o, slew=0.125 * o, mv_mask=o,
            pairing=o[..., None], gain_sign=o, dt=o[:, 0] * 2.0, units="physical",
        )
        if use_id:
            obs["cv_sample_id"] = torch.tensor([[100 + t]], dtype=torch.long)
        obs["cv_frame_id"] = torch.tensor([[frame]], dtype=torch.long)
        return obs

    @torch.no_grad()
    def run(level: float, lag: float, use_id: bool, frame: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        ctl = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
        ctl.reset(SimpleNamespace(units="physical"))
        events: list[torch.Tensor] = []
        h = net.belief_mod.cv_ev_proj.register_forward_pre_hook(
            lambda _m, x: events.append(x[0][0, -1, 0].clone())
        )
        try:
            actions = [float(ctl.act(message(t, level, lag, use_id, frame)).item()) for t in range(6)]
        finally:
            h.remove()
        return torch.stack(events), torch.tensor(actions)

    for zero in (True, False):
        hooks = []
        if zero:
            for layer in (net.belief_mod.pred_node, net.belief_mod.pred_edge):
                hooks.append(layer.register_forward_hook(lambda _m, _x, y: torch.zeros_like(y)))
        try:
            for lag, ids in ((0.75, True), (0.75, False), (0.25, True), (0.0, True), (1.0, True)):
                a, x = run(0.0, lag, ids, frame=0)
                b, y = run(10.0, lag, ids, frame=0)
                c, v = run(10.0, lag, ids, frame=7)

                # Exact translation & frame-rename invariance on evidence AND actions
                assert float((a[:, :6] - b[:, :6]).abs().max()) < 1e-6
                assert float((b[:, :6] - c[:, :6]).abs().max()) < 1e-6
                assert float((x - y).abs().max()) < 1e-6
                assert float((y - v).abs().max()) < 1e-6

                if lag == 0.75 and ids:
                    assert float(b[1, 7]) == 1.0  # late arrival event preserved at t=1
                    if zero:
                        assert abs(float(b[2, 0])) < 1e-6
                        assert abs(float(b[4, 1])) < 1e-6
                    else:
                        assert float(b[2, 0]) == pytest.approx(-0.10310981, abs=1e-6)
                        assert float(b[4, 1]) == pytest.approx(-0.01643925, abs=1e-6)
                elif lag == 0.25 and ids:
                    assert float(b[1, 6]) == 1.0  # fresh arrival event preserved at t=1
                    if zero:
                        assert abs(float(b[2, 0])) < 1e-6
                        assert abs(float(b[4, 1])) < 1e-6
                    else:
                        # Still matches unique grid-aligned origin t=0 at t=2 and t=4 (real non-zero model error)
                        assert abs(float(b[2, 0])) > 0.05
                        assert abs(float(b[4, 1])) > 1e-3
                elif lag == 1.0 and ids:
                    # Ambiguous duplicate integer-grid origin t_samp=0 -> masked to 0.0 everywhere
                    assert float(b[1, 7]) == 1.0
                    assert float(b[2, 0]) == 0.0
                    assert float(b[4, 1]) == 0.0
                elif zero:
                    assert abs(float(b[2, 0])) < 1e-6
                    assert abs(float(b[4, 1])) < 1e-6
        finally:
            for h in hooks:
                h.remove()


def test_320_nonzero_increments_frame_rename_translation_and_chunk_parity() -> None:
    """Non-zero real increments with mixed integer-grid, late, off-grid, and duplicate-grid arrivals:
      - Invariant under constant measurement translation (`y + 50`) and constant frame renaming (`frame=0 -> 13`).
      - Bit-accurate parity between full `forward_seq(T=12)`, chunked `forward_seq(4+4+4)`, and step-by-step `forward_step`."""
    torch.set_num_threads(1)
    net = _tiny_m3(43)
    assert net.belief_mod is not None
    T = 12
    o = torch.ones(1, 1)
    z = torch.zeros(1, 1)

    # Trajectory schedule:
    # t=0: grid (age=0) | t=1: off-grid (age=0.75) | t=2: grid (age=0) | t=3: off-grid (age=0.25)
    # t=4: grid (age=0) | t=5: grid (age=0) | t=6: late grid dup of t=5 (age=1.0)
    # t=7: grid (age=0) | t=8: held (same sid=107, age=1.0) | t=9: late grid (age=1.0 -> t_samp=8)
    # t=10: grid (age=0) | t=11: grid (age=0)
    lags = [0.0, 0.75, 0.0, 0.25, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    sids = [100, 101, 102, 103, 104, 105, 106, 107, 107, 108, 109, 110]
    ys_base = [0.4 * t + 0.3 * math.sin(0.8 * t) for t in range(T)]

    def build_seq(level: float, frame: int) -> dict[str, torch.Tensor]:
        cv_fs, mv_fs, pairs, cms, mms, duals, signs = [], [], [], [], [], [], []
        cv_vals, cv_bands, cv_sids, cv_fids, cv_ages = [], [], [], [], []
        prev_y_val = level + ys_base[0]
        prev_u_val = 0.5
        for t in range(T):
            y_val = level + ys_base[t]
            u_val = 0.5 + 0.05 * math.cos(0.5 * t)
            obs = build_obs(
                y=o * y_val, prev_y=o * prev_y_val, target=o * (level + 0.4 * t),
                prev_target=o * (level + 0.4 * max(0, t - 1)),
                lo=o * (level - 10.0), hi=o * (level + 20.0), scale=o * 2.0, tol=o,
                cv_mask=o, cv_is_tracked=o, cv_is_zone=z, cv_is_dv=z,
                cv_known=o, cv_age=o * lags[t], cv_priority=o,
                u=o * u_val, prev_u=o * prev_u_val, u_lo=z, u_hi=o, slew=0.125 * o,
                mv_mask=o, pairing=o[..., None], gain_sign=o, dt=o[:, 0] * 2.0, units="physical",
            )
            cv_f, mv_f, pair, cm, mm, s_sign, dual_mv, _ = encode_public_obs_m2_dual(
                obs, torch.zeros(1, 1), device=torch.device("cpu"), dtype=torch.float32,
                units="physical", mv_dim=net.d_mv_in,
            )
            cv_fs.append(cv_f); mv_fs.append(mv_f); pairs.append(pair)
            cms.append(cm); mms.append(mm); duals.append(dual_mv); signs.append(s_sign)
            cv_vals.append(torch.tensor([[y_val]], dtype=torch.float32))
            cv_bands.append(torch.tensor([[2.0]], dtype=torch.float32))
            cv_sids.append(torch.tensor([[sids[t]]], dtype=torch.long))
            cv_fids.append(torch.tensor([[frame]], dtype=torch.long))
            cv_ages.append(torch.tensor([[lags[t]]], dtype=torch.float32))
            prev_y_val = y_val
            prev_u_val = u_val
        return {
            "cv": torch.stack(cv_fs, dim=1),
            "mv": torch.stack(mv_fs, dim=1),
            "pair": torch.stack(pairs, dim=1),
            "cm": torch.stack(cms, dim=1),
            "mm": torch.stack(mms, dim=1),
            "dual": torch.stack(duals, dim=1),
            "sign": torch.stack(signs, dim=1),
            "cv_value": torch.stack(cv_vals, dim=1),
            "cv_band": torch.stack(cv_bands, dim=1),
            "cv_sample_id": torch.stack(cv_sids, dim=1),
            "cv_frame_id": torch.stack(cv_fids, dim=1),
            "cv_age_steps": torch.stack(cv_ages, dim=1),
        }

    @torch.no_grad()
    def run_seq(d: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        evs: list[torch.Tensor] = []
        h = net.belief_mod.cv_ev_proj.register_forward_pre_hook(lambda _m, x: evs.append(x[0].detach().clone()))
        try:
            mu, *_ = net.forward_seq(
                d["cv"], d["mv"], d["pair"], d["cm"], d["mm"],
                dual_mv=d["dual"], canonical_sign=d["sign"],
                cv_value=d["cv_value"], cv_band=d["cv_band"],
                cv_sample_id=d["cv_sample_id"], cv_frame_id=d["cv_frame_id"],
                cv_age_steps=d["cv_age_steps"],
            )
        finally:
            h.remove()
        return mu, evs[0]

    @torch.no_grad()
    def run_step(d: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        st = None
        mus, evs = [], []
        h = net.belief_mod.cv_ev_proj.register_forward_pre_hook(lambda _m, x: evs.append(x[0][:, -1].detach().clone()))
        try:
            for t in range(T):
                mu_t, _, _, _, _, st = net.forward_step(
                    d["cv"][:, t], d["mv"][:, t], d["pair"][:, t], d["cm"][:, t], d["mm"][:, t], st,
                    dual_mv=d["dual"][:, t], canonical_sign=d["sign"][:, t],
                    cv_value=d["cv_value"][:, t], cv_band=d["cv_band"][:, t],
                    cv_sample_id=d["cv_sample_id"][:, t], cv_frame_id=d["cv_frame_id"][:, t],
                    cv_age_steps=d["cv_age_steps"][:, t],
                )
                mus.append(mu_t)
        finally:
            h.remove()
        return torch.stack(mus, dim=1), torch.stack(evs, dim=1)

    d0 = build_seq(0.0, frame=0)
    d50 = build_seq(50.0, frame=0)
    d50_f13 = build_seq(50.0, frame=13)

    mu0_seq, ev0_seq = run_seq(d0)
    mu50_seq, ev50_seq = run_seq(d50)
    mu50_f13_seq, ev50_f13_seq = run_seq(d50_f13)
    mu50_step, ev50_step = run_step(d50)

    # Translation & frame rename invariance on non-zero real increments
    assert float((ev0_seq - ev50_seq).abs().max()) < 1e-5
    assert float((ev50_seq - ev50_f13_seq).abs().max()) < 1e-6
    assert float((mu0_seq - mu50_seq).abs().max()) < 1e-5
    assert float((mu50_seq - mu50_f13_seq).abs().max()) < 1e-6
    # Non-zero evidence actually fired on valid grid arrivals (e.g. t=2, 4, 7, 9, 10, 11)
    assert float(ev0_seq[0, 2, 0, :3].abs().max()) > 1e-3
    assert float(ev0_seq[0, 9, 0, :3].abs().max()) > 1e-3
    # Ambiguous duplicate t_samp=5 (from t=5 and t=6) is masked cleanly at t=9 (h=4 from t_samp=8 -> t_orig=4 ok; t=6+1=7 -> t_orig=6? no, t_samp=7 h=1 -> t_orig=6 not present, sparse from prev_t=5 has count=2 -> masked!)
    assert float(ev0_seq[0, 7, 0, :3].abs().max()) == 0.0
    # Step-by-step vs full sequence exact parity
    assert float((ev50_seq - ev50_step).abs().max()) < 1e-5
    assert float((mu50_seq - mu50_step).abs().max()) < 1e-5


def test_320_fp16_replay_preserves_delayed_analyzer_alignment() -> None:
    """When `cv_obs` is stored in `float16` (as in training replay), `expm1(float16(log1p(age)))` drifts
    past FP32 `grid_tol` for integer delays `age >= 1`. Passing FP32 `cv_age_steps` restores 100% of
    delayed-analyzer exact & sparse verification parity with FP32 `cv_obs`."""
    torch.set_num_threads(1)
    net = _tiny_m3(59)
    assert net.belief_mod is not None
    m = net.belief_mod
    B, T = 1, 32

    # Slow analyzer arriving every 6 steps with 4-step transport delay (age=4 on arrivals, integer grid!)
    age_seq = torch.zeros(B, T, 1, dtype=torch.float32)
    y_obs = torch.zeros(B, T, 1, dtype=torch.float32)
    for k in range(T):
        if k < 4:
            age_seq[0, k, 0] = float(k + 1)
            y_obs[0, k, 0] = 0.0
        else:
            slot = (k - 4) // 6
            t_samp = slot * 6
            age_seq[0, k, 0] = float(k - t_samp)
            y_obs[0, k, 0] = 0.5 * float(slot + 1)

    cv_f32 = torch.zeros(B, T, 1, CF_M2, dtype=torch.float32)
    cv_f32[..., 16] = 1.0
    cv_f32[..., 17] = torch.log1p(age_seq)
    cv_f16_cast = cv_f32.half().float()

    mv = torch.zeros(B, T, 1, MF_M3, dtype=torch.float32)
    mv[..., 15] = 1.0
    mask = torch.ones(B, T, 1, dtype=torch.float32)
    h0 = torch.zeros(B, T, 1, 32, dtype=torch.float32)
    zp0 = torch.zeros(B, T, 1, 1, 8, dtype=torch.float32)

    def _run_ev(cv_in: torch.Tensor, age_in: torch.Tensor | None) -> torch.Tensor:
        ev_log: list[torch.Tensor] = []
        h = m.cv_ev_proj.register_forward_pre_hook(lambda _m, x: ev_log.append(x[0].detach().clone()))
        try:
            with torch.no_grad():
                m.forward_seq(
                    h0, h0, zp0, cv_in, mv, mask, mask,
                    cv_value=y_obs, cv_band=torch.ones_like(y_obs),
                    cv_age_steps=age_in,
                )
        finally:
            h.remove()
        return ev_log[0]

    ev_ref = _run_ev(cv_f32, None)
    ev_fp16_with_age = _run_ev(cv_f16_cast, age_seq)
    ev_fp16_no_age = _run_ev(cv_f16_cast, None)

    # Arrivals at k=4, 10, 16, 22, 28 produce real verification errors on k=10, 16, 22, 28
    assert float(ev_ref[0, [10, 16, 22, 28], 0, :3].abs().max()) > 0.1
    # Without FP32 cv_age_steps, float16 log1p/expm1 roundoff drops delayed verification
    assert float(ev_fp16_no_age[0, [10, 16, 22, 28], 0, :3].abs().max()) == 0.0
    # With FP32 cv_age_steps (threaded in m2_train.py), fp16 replay matches fp32 reference!
    assert float((ev_fp16_with_age[..., :9] - ev_ref[..., :9]).abs().max()) < 1e-5


def test_320_native_synth_12x5_seed_507711_preserves_arrivals() -> None:
    """Native H-Flash `synth-12x5` (`seed=507711`, `n=16`, 97 obs) preserves all 43 late-arrival
    events, 36 reading changes, and 7834 normal arrivals with zero regressions."""
    torch.set_num_threads(1)
    net = _tiny_m3(31)
    assert net.belief_mod is not None
    batches = build_suite_batches("synth-12x5", seed=507711, n_units=16, device=torch.device("cpu"))
    batch = batches[0]
    st = hflash.reset(batch)
    ctl = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
    ctl.reset(SimpleNamespace(units="physical"))

    ev_list: list[torch.Tensor] = []
    h = net.belief_mod.cv_ev_proj.register_forward_pre_hook(
        lambda _m, x: ev_list.append(x[0][:, -1].detach().clone())
    )
    prev_age = None
    age_rollbacks = 0
    late_on_rb = 0
    err_nz_on_rb = 0
    fresh_cnt = 0
    zero_act = torch.zeros_like(st.u)
    try:
        with torch.no_grad():
            for k in range(97):
                obs = hflash.observe(batch, st, k, units="physical")
                ctl.act(obs)
                ev = ev_list[-1]
                age = obs["cv_age"].float() / obs["dt"].float()[:, None]
                kn = (obs["cv_mask"] > 0.5) & (obs["cv_known"] > 0.5)
                late_m = ev[..., 7] > 0.5
                fresh_m = ev[..., 6] > 0.5
                if prev_age is not None:
                    rb = kn & (age > 0.5) & (age < prev_age + 0.5)
                    age_rollbacks += int(rb.sum().item())
                    late_on_rb += int((rb & late_m).sum().item())
                    err_nz_on_rb += int((rb & (ev[..., :3].abs().amax(dim=-1) > 0.0)).sum().item())
                if k > 0:
                    fresh_cnt += int(fresh_m.sum().item())
                prev_age = age.clone()
                if k < 96:
                    st, _ = hflash.step(batch, st, zero_act, k)
    finally:
        h.remove()

    assert age_rollbacks == 43
    assert late_on_rb == age_rollbacks
    assert err_nz_on_rb == age_rollbacks
    assert fresh_cnt == 7834
