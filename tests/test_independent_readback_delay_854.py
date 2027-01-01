"""Regression tests for GitHub Issue #854: independent delayed MV readback lag, previous value, and cross-regime exactness."""
from __future__ import annotations

import dataclasses

import pytest
import torch

import hflash
from hflash import observe, reset, resume, step, step_pure
from hflash.bench.audit import _build_audit_linear_batch, _build_audit_mech_batch
from hflash.bench.runner import PublicRunner
from hflash.core.linear_kernel import valve_flow, valve_flow_inv
from hflash.core.types import CapSpec, ProcessBatch, SimState
from hflash.plants import prior
from hflash.protocol.obs import OBS_KEYS
from hflash.wiring import (
    ChannelWiringSpec,
    ReadbackSpec,
    compile_wiring_recipe,
    concat_sim_states,
)


def _run_repro_854(lag: int) -> list[list[float]]:
    """Exact 6-tick public reproducer from issue #854."""
    batch = prior.build(
        1,
        seed=0,
        dims=(1, 1, 1, 0),
        independent_readback=True,
        independent_readback_modes=("delayed" if lag else "normal",),
        independent_readback_delay_choices=(max(1, lag),),
    )
    state = reset(
        batch,
        cold_start_prev_u="current",
        cold_start_held_sample="observed",
    )
    result: list[list[float]] = []
    for t, a in enumerate((0.25, 0.25, -0.25, 0.0, -0.25, 0.0)):
        p = observe(batch, state, t, units="physical", unpaired=True)
        assert p["mv_actual_known"].item() == 1.0
        if t == 0:
            assert p["mv_prev_ach_known"].item() == 0.0
        else:
            assert p["mv_prev_ach_known"].item() == 1.0
        result.append(
            [p[k].item() for k in ("mv_pos", "mv_actual", "mv_prev_achieved", "mv_actual_age", "dt")]
        )
        state, _ = step(batch, state, torch.full_like(p["mv_pos"], a), t)
    return result


def test_issue_854_exact_6_tick_reproducer_all_lags() -> None:
    """Exact 6-tick reproducer from #854 satisfies both public equalities and age contract at 0 ULP."""
    assert len(OBS_KEYS) == 36
    assert len(dataclasses.fields(SimState)) == 42
    normal = _run_repro_854(0)

    # Normal mode sanity: age == 0 at all ticks, prev_achieved[t] == actual[t-1] for t >= 1
    for t in range(len(normal)):
        assert normal[t][3] == 0.0
        if t >= 1:
            assert normal[t][2] == normal[t - 1][1]

    for lag in (1, 2, 3):
        delayed = _run_repro_854(lag)
        # Tick 0: handover value with age 0
        assert delayed[0][0] == normal[0][0]
        assert delayed[0][1] == normal[0][1]
        assert delayed[0][3] == 0.0

        for t in range(1, len(delayed)):
            pos, actual, previous, age, dt = delayed[t]
            assert pos == normal[t][0], f"mv_pos diverged at lag={lag}, t={t}"
            assert age / dt == pytest.approx(float(min(t, lag)), abs=1e-7), (
                f"age/dt mismatch at lag={lag}, t={t}: {age / dt} != {min(t, lag)}"
            )
            # Public equality 1: delayed actual[t] == normal actual[max(0, t - lag)] (bit-exact)
            assert actual == normal[max(0, t - lag)][1], (
                f"actual mismatch at lag={lag}, t={t}: got {actual}, expected {normal[max(0, t - lag)][1]}"
            )
            # Public equality 2: previous achieved[t] == previous public actual[t - 1] (bit-exact)
            assert previous == delayed[t - 1][1], (
                f"prev_achieved mismatch at lag={lag}, t={t}: got {previous}, expected {delayed[t - 1][1]}"
            )

        # Explicitly check the issue #854 highlighted ticks
        if lag == 1:
            # t=2: actual and prev_achieved must NOT collapse to the same value
            assert delayed[2][1] != delayed[2][2]
            assert delayed[2][1] - delayed[2][2] == pytest.approx(normal[1][1] - normal[0][1], abs=1e-12)
        elif lag == 2:
            assert delayed[2][1] == normal[0][1]
            assert delayed[3][1] == normal[1][1]
            assert delayed[3][2] == delayed[2][1]
        elif lag == 3:
            assert delayed[3][1] == normal[0][1]
            assert delayed[4][1] == normal[1][1]
            assert delayed[4][2] == delayed[3][1]


def test_independent_delayed_readback_matches_wiring_readback_buffer() -> None:
    """Unwired independent_readback delayed mode matches wired ReadbackBuffer bit-for-bit."""
    actions = (0.25, 0.25, -0.25, 0.0, -0.25, 0.35, -0.15, 0.2)
    for lag in (1, 2, 3):
        b_ind = prior.build(
            1,
            seed=0,
            dims=(1, 1, 1, 0),
            independent_readback=True,
            independent_readback_modes=("delayed",),
            independent_readback_delay_choices=(lag,),
        )
        b_base = prior.build(1, seed=0, dims=(1, 1, 1, 0), independent_readback=False)
        w_spec = [
            ChannelWiringSpec(
                mv_idx=0,
                physical_device_id="v0",
                write_tag="v0.CMD",
                write_unit="",
                role="direct_actuator",
                period_ticks=1,
                delay_ticks=0,
                readback_source="actuator_pos",
                write_scale=1.0,
            )
        ]
        rb_spec = ReadbackSpec.from_modes("delayed", batch_size=1, nmv=1, delay_ticks=lag)
        b_wired = compile_wiring_recipe(b_base, w_spec, readback_spec=rb_spec)

        s_ind = reset(b_ind, cold_start_prev_u="current", cold_start_held_sample="observed")
        s_wired = reset(b_wired, cold_start_prev_u="current", cold_start_held_sample="observed")
        assert s_ind.xv_hist is not None
        assert s_wired.xv_hist is None

        for t, a in enumerate(actions):
            o_ind = observe(b_ind, s_ind, t, units="physical", unpaired=True)
            o_wired = observe(b_wired, s_wired, t, units="physical", unpaired=True)
            assert torch.equal(o_ind["mv_actual"], o_wired["mv_actual"]), f"lag={lag}, t={t} mv_actual mismatch"
            assert torch.equal(o_ind["mv_prev_achieved"], o_wired["mv_prev_achieved"]), (
                f"lag={lag}, t={t} mv_prev_achieved mismatch"
            )
            assert torch.equal(o_ind["mv_actual_age"], o_wired["mv_actual_age"]), (
                f"lag={lag}, t={t} mv_actual_age mismatch"
            )
            assert torch.equal(o_ind["mv_actual_known"], o_wired["mv_actual_known"])
            assert torch.equal(o_ind["mv_prev_ach_known"], o_wired["mv_prev_ach_known"])

            act = torch.full((1, 1), a, dtype=b_ind.dtype)
            s_ind, _ = step(b_ind, s_ind, act, t)
            s_wired, _ = step(b_wired, s_wired, act, t)


def test_cross_regime_gam_switch_and_valve_authority_exact_zero_ulp() -> None:
    """Delayed readback returns exact historical xv across gam segment switches and mv_gain authority curves."""
    def _build_two_seg(mode_id: int, lag: int, *, with_mv_gain: bool = False) -> ProcessBatch:
        b = _build_audit_linear_batch(n=2, ncv=2, nmv=2, nd=0, nq=0, nseg=2, dmax=8, seed=8541)
        b.seg_k[:, 1] = 3
        b.ramp[:, :] = 0.0
        # Large valve characteristic jump across segment 0 -> segment 1
        a_g, b_g, _ = b.lay["gam"]
        b.P[:, 0, a_g:b_g] = 0.55
        b.P[:, 1, a_g:b_g] = 2.60
        if with_mv_gain:
            # Also attach installed valve-authority gain != 1.0 (transforms q_raw -> ue in state.buf)
            b.c["q_anchor"] = torch.full((2, 2), 0.5, dtype=b.dtype)
            old_p = b.P
            mg0 = torch.full((2, 1, 2), 2.5, dtype=b.dtype)
            mg1 = torch.full((2, 1, 2), 0.4, dtype=b.dtype)
            mg = torch.cat([mg0, mg1], dim=1)
            off = int(old_p.shape[-1])
            b.P = torch.cat([old_p, mg], dim=-1)
            b.lay = dict(b.lay)
            b.lay["mv_gain"] = (off, off + 2, (2,))
        b.c["rb_mode"] = torch.full((2, 2), mode_id, dtype=torch.long)
        b.c["rb_delay"] = torch.full((2, 2), lag, dtype=torch.long)
        return b

    actions = [
        torch.tensor([[0.9, -0.8], [-0.7, 0.9]]),
        torch.tensor([[0.8, -0.6], [-0.8, 0.7]]),
        torch.tensor([[-0.9, 0.9], [0.9, -0.9]]),
        torch.tensor([[0.7, 0.5], [-0.6, -0.5]]),
        torch.tensor([[-0.8, -0.7], [0.8, 0.6]]),
        torch.tensor([[0.6, -0.9], [-0.5, 0.8]]),
        torch.tensor([[-0.5, 0.7], [0.7, -0.6]]),
        torch.tensor([[0.4, -0.4], [-0.4, 0.5]]),
    ]

    for with_mv_gain in (False, True):
        b_norm = _build_two_seg(0, 1, with_mv_gain=with_mv_gain)
        s_norm = reset(b_norm, calm=True)
        norm_actual: list[torch.Tensor] = []
        for t, act in enumerate(actions):
            o = observe(b_norm, s_norm, t, units="physical")
            norm_actual.append(o["mv_actual"].clone())
            s_norm, _ = step(b_norm, s_norm, act, t, calm=True)

        # Confirm that naive valve_flow_inv across the segment boundary WOULD have been very wrong!
        xv_seg0 = norm_actual[2]
        wrong_inv = valve_flow_inv(
            valve_flow(xv_seg0, torch.full_like(xv_seg0, 0.55), torch.ones_like(xv_seg0)),
            torch.full_like(xv_seg0, 2.60),
        )
        assert float((wrong_inv - xv_seg0).abs().max().item()) > 0.05

        for lag in (1, 2, 3):
            b_del = _build_two_seg(3, lag, with_mv_gain=with_mv_gain)
            s_del = reset(b_del, calm=True)
            del_actual: list[torch.Tensor] = []
            for t, act in enumerate(actions):
                o = observe(b_del, s_del, t, units="physical")
                del_actual.append(o["mv_actual"].clone())
                # Exact 0 ULP across segment switch (t=3, 4, 5 span seg 0 -> seg 1)!
                assert torch.equal(o["mv_actual"], norm_actual[max(0, t - lag)]), (
                    f"Cross-regime mismatch (mv_gain={with_mv_gain}, lag={lag}, t={t}): "
                    f"max diff={(o['mv_actual'] - norm_actual[max(0, t - lag)]).abs().max().item()}"
                )
                if t >= 1:
                    assert torch.equal(o["mv_prev_achieved"], del_actual[t - 1])
                    assert torch.equal(
                        o["mv_actual_age"],
                        torch.full_like(o["mv_actual_age"], float(min(t, lag))) * o["dt"][:, None],
                    )
                s_del, _ = step(b_del, s_del, act, t, calm=True)


def test_cap_spec_clamped_xv_preserved_in_delayed_readback() -> None:
    """CapSpec inner-loop saturation clamping on xv is faithfully reflected in delayed mv_actual."""
    b_base = _build_audit_linear_batch(n=1, ncv=2, nmv=2, nd=0, nq=0, nseg=1, dmax=6, seed=8542)
    cap = CapSpec(
        active=torch.ones((1, 2), dtype=torch.bool),
        k0=torch.zeros((1, 2), dtype=torch.long),
        dur=torch.full((1, 2), 20, dtype=torch.long),
        cap_lo=torch.full((1, 2), 0.45, dtype=b_base.dtype),
        cap_hi=torch.full((1, 2), 0.52, dtype=b_base.dtype),
        expose_obs=torch.ones((1,), dtype=torch.bool),
        narrow_lim=torch.zeros((1,), dtype=torch.bool),
    )
    b_norm = b_base.with_cap(cap)
    b_norm.c = dict(b_norm.c, rb_mode=torch.zeros((1, 2), dtype=torch.long), rb_delay=torch.ones((1, 2), dtype=torch.long))
    b_del = b_base.with_cap(cap)
    b_del.c = dict(b_del.c, rb_mode=torch.full((1, 2), 3, dtype=torch.long), rb_delay=torch.full((1, 2), 2, dtype=torch.long))

    s_norm = reset(b_norm, calm=True)
    s_del = reset(b_del, calm=True)
    norm_vals: list[torch.Tensor] = []
    del_vals: list[torch.Tensor] = []
    for t in range(7):
        o_n = observe(b_norm, s_norm, t, units="physical")
        o_d = observe(b_del, s_del, t, units="physical")
        norm_vals.append(o_n["mv_actual"].clone())
        del_vals.append(o_d["mv_actual"].clone())
        assert torch.equal(o_d["mv_actual"], norm_vals[max(0, t - 2)])
        if t >= 1:
            assert torch.equal(o_d["mv_prev_achieved"], del_vals[t - 1])
            # Delayed readback must NOT expose live mv_sat
            assert torch.equal(o_d["mv_sat"], torch.zeros_like(o_d["mv_sat"]))
        a = torch.tensor([[1.0, -1.0]]) if t < 3 else torch.tensor([[-1.0, 1.0]])
        s_norm, _ = step(b_norm, s_norm, a, t, calm=True)
        s_del, _ = step(b_del, s_del, a, t, calm=True)


def test_heterogeneous_modes_max_lag_dmax_and_mv_perm() -> None:
    """Mixed normal/none/stale/delayed channels with lag == dmax and mv_perm preserve exact invariants."""
    dmax = 3
    b_ref = _build_audit_linear_batch(n=2, ncv=4, nmv=4, nd=0, nq=0, nseg=1, dmax=dmax, seed=8543)
    b_ref.c["rb_mode"] = torch.zeros((2, 4), dtype=torch.long)
    b_ref.c["rb_delay"] = torch.ones((2, 4), dtype=torch.long)

    b_mix = _build_audit_linear_batch(n=2, ncv=4, nmv=4, nd=0, nq=0, nseg=1, dmax=dmax, seed=8543)
    # Unit 0: [normal, none, stale, delayed(lag=dmax=3)]
    # Unit 1: [delayed(1), delayed(2), delayed(3), normal]
    b_mix.c["rb_mode"] = torch.tensor([[0, 1, 2, 3], [3, 3, 3, 0]], dtype=torch.long)
    b_mix.c["rb_delay"] = torch.tensor([[0, 0, 0, dmax], [1, 2, 3, 0]], dtype=torch.long)
    mv_perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    b_perm = ProcessBatch(
        n=b_mix.n,
        dims=b_mix.dims[:4],
        P=b_mix.P.clone(),
        lay=b_mix.lay,
        T=b_mix.T.clone(),
        tlay=b_mix.tlay,
        c={k: v.clone() for k, v in b_mix.c.items()},
        start={k: v.clone() for k, v in b_mix.start.items()},
        seg_k=b_mix.seg_k.clone(),
        kinds=b_mix.kinds.clone(),
        ramp=b_mix.ramp.clone(),
        hold_k=b_mix.hold_k.clone(),
        dmax=dmax,
        seed=8543,
        mv_perm=mv_perm,
    )

    s_ref = reset(b_ref, calm=True)
    s_mix = reset(b_mix, calm=True)
    s_perm = reset(b_perm, calm=True)
    assert s_mix.xv_hist is not None and tuple(s_mix.xv_hist.shape) == (2, dmax + 2, 4)

    ref_hist: list[torch.Tensor] = []
    mix_hist: list[torch.Tensor] = []
    gen = torch.Generator().manual_seed(77)

    for t in range(8):
        o_r = observe(b_ref, s_ref, t, units="physical")
        o_m = observe(b_mix, s_mix, t, units="physical")
        o_p = observe(b_perm, s_perm, t, units="physical")
        o_mn = observe(b_mix, s_mix, t, units="normalized")
        ref_hist.append(o_r["mv_actual"].clone())
        mix_hist.append(o_m["mv_actual"].clone())

        # Permutation parity for actual, prev_achieved, age, known
        for k_chk in ("mv_actual", "mv_prev_achieved", "mv_actual_age", "mv_actual_known", "mv_prev_ach_known"):
            assert torch.equal(o_p[k_chk], o_m[k_chk].index_select(1, mv_perm)), f"mv_perm mismatch on {k_chk} at t={t}"

        # Unit 0 ch 0: normal
        assert torch.equal(o_m["mv_actual"][0, 0], ref_hist[t][0, 0])
        assert float(o_m["mv_actual_age"][0, 0]) == 0.0
        # Unit 0 ch 1: none
        assert float(o_m["mv_actual_known"][0, 1]) == 0.0
        assert float(o_m["mv_prev_ach_known"][0, 1]) == 0.0
        assert torch.equal(o_m["mv_actual"][0, 1], o_m["mv_pos"][0, 1])
        # Unit 0 ch 2: stale
        assert torch.equal(o_m["mv_actual"][0, 2], ref_hist[0][0, 2])
        assert float(o_m["mv_actual_age"][0, 2] / o_m["dt"][0]) == pytest.approx(float(t + 1), abs=1e-7)
        # Unit 0 ch 3: delayed with lag == dmax == 3 (ensures idx_cur=3 and idx_prev=4 never collide!)
        assert torch.equal(o_m["mv_actual"][0, 3], ref_hist[max(0, t - dmax)][0, 3])
        assert float(o_m["mv_actual_age"][0, 3] / o_m["dt"][0]) == pytest.approx(float(min(t, dmax)), abs=1e-7)
        if t >= 1:
            assert torch.equal(o_m["mv_prev_achieved"][0, 3], mix_hist[t - 1][0, 3])
            # Also check normalized units age in ticks
            assert float(o_mn["mv_actual_age"][0, 3]) == pytest.approx(float(min(t, dmax)), abs=1e-7)

        # Unit 1 ch 0..2: delayed lags 1, 2, 3
        for j, lag in enumerate((1, 2, 3)):
            assert torch.equal(o_m["mv_actual"][1, j], ref_hist[max(0, t - lag)][1, j])
            assert float(o_m["mv_actual_age"][1, j] / o_m["dt"][1]) == pytest.approx(float(min(t, lag)), abs=1e-7)
            if t >= 1:
                assert torch.equal(o_m["mv_prev_achieved"][1, j], mix_hist[t - 1][1, j])

        # Verify mask_readback and per-channel readback_mask leave state untouched
        o_masked = observe(b_mix, s_mix, t, units="physical", mask_readback=True)
        assert float(o_masked["mv_actual_known"].sum()) == 0.0
        assert float(o_masked["mv_prev_ach_known"].sum()) == 0.0
        assert float(o_masked["mv_actual_age"].sum()) == 0.0

        a_canon = (2.0 * torch.rand((2, 4), generator=gen) - 1.0) * 0.8
        a_perm = a_canon.index_select(1, mv_perm)
        s_ref, _ = step(b_ref, s_ref, a_canon, t, calm=True)
        s_mix, _ = step(b_mix, s_mix, a_canon, t, calm=True)
        s_perm, _ = step(b_perm, s_perm, a_perm, t, calm=True)


def test_state_lifecycle_clone_branch_serialize_concat_resume_and_legacy_fallback() -> None:
    """Verify clone, branching, select_units, state_dict, concat_sim_states, resume, runner, and legacy fallback."""
    b = prior.build(
        2,
        seed=12,
        dims=(2, 2, 1, 0),
        independent_readback=True,
        independent_readback_modes=("delayed",),
        independent_readback_delay_choices=(2,),
    )
    b_plain = prior.build(2, seed=12, dims=(2, 2, 1, 0), independent_readback=False)

    s = reset(b, cold_start_prev_u="current", cold_start_held_sample="observed")
    s_plain = reset(b_plain)
    # Zero overhead when rb_mode is absent
    assert s_plain.xv_hist is None
    assert s.xv_hist is not None

    for t in range(3):
        a = torch.full((2, 2), 0.3 if t % 2 == 0 else -0.25, dtype=b.dtype)
        s, _ = step(b, s, a, t)
        s_plain, _ = step(b_plain, s_plain, a, t)
    assert s_plain.xv_hist is None

    # 1. Clone + step_pure branching isolation
    s_clone = s.clone()
    o_before = observe(b, s, 3, units="physical")
    s_br_a, _ = step_pure(b, s_clone, torch.full((2, 2), 1.0, dtype=b.dtype), 3)
    s_br_b, _ = step_pure(b, s_clone, torch.full((2, 2), -1.0, dtype=b.dtype), 3)
    assert torch.equal(observe(b, s, 3, units="physical")["mv_actual"], o_before["mv_actual"])
    assert torch.equal(s_clone.xv_hist, s.xv_hist)
    assert not torch.equal(s_br_a.xv_hist[:, 0], s_br_b.xv_hist[:, 0])
    # At t=4 with lag=2, BOTH branches still see the identical pre-branch xv[2]
    assert torch.equal(
        observe(b, s_br_a, 4, units="physical")["mv_actual"],
        observe(b, s_br_b, 4, units="physical")["mv_actual"],
    )

    # 2. state_dict / load_state_dict round-trip
    sd = s.state_dict()
    assert "xv_hist" in sd and sd["xv_hist"] is not None
    s_rt = SimState.load_state_dict(sd)
    assert s_rt.xv_hist is not None and torch.equal(s_rt.xv_hist, s.xv_hist)
    assert torch.equal(
        observe(b, s_rt, 3, units="physical")["mv_actual"],
        observe(b, s, 3, units="physical")["mv_actual"],
    )

    # 3. select_units + concat_sim_states (including mixed Tensor/None xv_hist)
    s_u0 = s.select_units([0])
    s_u1 = s.select_units([1])
    s_cat = concat_sim_states([s_u0, s_u1])
    assert s_cat.xv_hist is not None and torch.equal(s_cat.xv_hist, s.xv_hist)

    s_mixed_cat = concat_sim_states([s_u0, s_plain.select_units([1])])
    assert s_mixed_cat.xv_hist is not None and tuple(s_mixed_cat.xv_hist.shape) == tuple(s.xv_hist.shape)

    # 4. resume() with one failed unit resets only failed unit's xv_hist
    s_fail = s.clone()
    s_fail.fail[0] = True
    s_res = resume(b, s_fail, cold_start_prev_u="current", cold_start_held_sample="observed")
    assert s_res.xv_hist is not None
    assert torch.equal(s_res.xv_hist[0], b.start["un"][0][None, :].expand_as(s_res.xv_hist[0]))
    assert torch.equal(s_res.xv_hist[1], s.xv_hist[1])

    # 5. PublicRunner accepts initial_state with xv_hist
    class _ZeroCtl:
        PRIVILEGED = False

        def reset(self, spec):
            self._m = spec.nmv

        def act(self, obs):
            return torch.zeros_like(obs["mv_pos"])

    res_run = PublicRunner().run([b], _ZeroCtl(), steps=4, initial_state=s)
    assert res_run.final_state is not None and res_run.final_state.xv_hist is not None

    # 6. Late rb_mode attachment after reset() lazily populates xv_hist on step()
    b_late = prior.build(1, seed=0, dims=(1, 1, 1, 0), independent_readback=False)
    s_late = reset(b_late, cold_start_prev_u="current", cold_start_held_sample="observed")
    assert s_late.xv_hist is None
    b_late.c["rb_mode"] = torch.tensor([[3]], dtype=torch.long)
    b_late.c["rb_delay"] = torch.tensor([[2]], dtype=torch.long)
    o0_late = observe(b_late, s_late, 0, units="physical")
    s_late, _ = step(b_late, s_late, torch.tensor([[0.25]]), 0)
    assert s_late.xv_hist is not None
    o1_late = observe(b_late, s_late, 1, units="physical")
    assert torch.equal(o1_late["mv_actual"], o0_late["mv_actual"])
    assert torch.equal(o1_late["mv_prev_achieved"], o0_late["mv_actual"])

    # 7. Legacy SimState checkpoint (xv_hist=None) fallback still honors fixed lag indexing
    s_legacy = s.replace(xv_hist=None)
    o_leg = observe(b, s_legacy, 3, units="physical")
    o_cur = observe(b, s, 3, units="physical")
    assert torch.allclose(o_leg["mv_actual"], o_cur["mv_actual"], atol=1e-5)
    assert torch.allclose(o_leg["mv_prev_achieved"], o_cur["mv_prev_achieved"], atol=1e-5)


def test_zero_host_sync_in_independent_delayed_readback_hot_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pure-tensor hot path: zero `.item()` or `.nonzero()` calls in reset/observe/step."""
    b = prior.build(
        4,
        seed=5,
        dims=(3, 2, 1, 0),
        independent_readback=True,
        independent_readback_modes=("normal", "none", "stale", "delayed"),
        independent_readback_delay_choices=(1, 2, 3),
    )

    def _forbid(*args, **kwargs):
        raise AssertionError("Host sync (.item() / .nonzero()) is forbidden on the hot path!")

    monkeypatch.setattr(torch.Tensor, "item", _forbid)
    monkeypatch.setattr(torch.Tensor, "nonzero", _forbid)

    st = reset(b, cold_start_prev_u="current", cold_start_held_sample="observed")
    act = torch.full((4, 2), 0.2, dtype=b.dtype)
    for k in range(6):
        _ = observe(b, st, k, units="physical")
        _ = observe(b, st, k, units="normalized")
        st, _ = step(b, st, act, k)


def test_mechanistic_plant_with_phys_map_delayed_readback() -> None:
    """Mechanistic batch with phys_map affine scaling preserves both public equalities at 0 ULP."""
    b_norm = _build_audit_mech_batch("qtank", n=2)
    ncv, nmv = b_norm.ncv, b_norm.nmv
    b_norm.meta["phys_map"] = {
        "cv_offset": torch.arange(1, 2 * ncv + 1, dtype=b_norm.dtype).reshape(2, ncv) * 10.0,
        "cv_scale": torch.arange(1, 2 * ncv + 1, dtype=b_norm.dtype).reshape(2, ncv) + 4.0,
        "mv_offset": torch.arange(1, 2 * nmv + 1, dtype=b_norm.dtype).reshape(2, nmv) * 100.0,
        "mv_scale": torch.arange(1, 2 * nmv + 1, dtype=b_norm.dtype).reshape(2, nmv) * 15.0 + 25.0,
    }
    b_norm.c["rb_mode"] = torch.zeros((2, b_norm.nmv), dtype=torch.long)
    b_norm.c["rb_delay"] = torch.ones((2, b_norm.nmv), dtype=torch.long)

    b_del = _build_audit_mech_batch("qtank", n=2)
    b_del.meta["phys_map"] = {k: v.clone() for k, v in b_norm.meta["phys_map"].items()}
    b_del.c["rb_mode"] = torch.full((2, b_del.nmv), 3, dtype=torch.long)
    b_del.c["rb_delay"] = torch.full((2, b_del.nmv), 2, dtype=torch.long)

    s_norm = reset(b_norm, calm=True)
    s_del = reset(b_del, calm=True)
    norm_hist: list[torch.Tensor] = []
    del_hist: list[torch.Tensor] = []
    for t in range(6):
        o_n = observe(b_norm, s_norm, t, units="physical")
        o_d = observe(b_del, s_del, t, units="physical")
        norm_hist.append(o_n["mv_actual"].clone())
        del_hist.append(o_d["mv_actual"].clone())
        assert torch.equal(o_d["mv_actual"], norm_hist[max(0, t - 2)])
        if t >= 1:
            assert torch.equal(o_d["mv_prev_achieved"], del_hist[t - 1])
        a = torch.full((2, b_norm.nmv), 0.3 if t % 2 == 0 else -0.25)
        s_norm, _ = step(b_norm, s_norm, a, t, calm=True)
        s_del, _ = step(b_del, s_del, a, t, calm=True)


def test_hflash_conform_7_of_7() -> None:
    """All 7 automated HFlash conformance gates pass."""
    gates = hflash.conform(steps=16)
    assert len(gates) == 7
    assert all(g.passed for g in gates), [g for g in gates if not g.passed]
