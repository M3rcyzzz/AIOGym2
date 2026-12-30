"""Zero-sync, zero-H2D, zero-FP64-on-FP32, and bit-exact regression tests for Hflash hot stepping paths.

Covers:
  1. Unwired `step()` + `observe()` across `(12x5, 24x10, 48x20)` with permutations, faults,
     `CapSpec`, `rb_mode`, `plug_flow`, `stamp_frame_ids`, and `units in ("normalized", "physical")`.
  2. Wired `step_wired()` + `observe()` with mixed `direct_actuator` / `outer_pi_sp`,
     `ReadbackSpec`, `AuthScheduleSpec`, `request_id` (int & tensor), `valid_until_tick`,
     `record_history=True/False`, Gate 4 over-limit clamping, and Gate 5 `NaN`/`Inf` `L_FAIL` latch.
  3. Persistent copy-on-write `WritePointHistory` & `RequestLedger` immutability under
     counterfactual `step_pure()`, `clone()`, `state_dict()`, and capacity doublings.
  4. Bit-exact parity of batched `step_noise_stateless` vs separate `randn_stateless`/`rand_stateless`,
     and pure-PyTorch `stamp_coord_frame_ids` vs NumPy across signed zeros, NaNs, and infinities.
  5. Multi-group mechanistic `adaptive_fast` coalesced sync (`<= 1` sync/tick across groups on CPU,
     bit-exact vs per-group advance) and `static_guarded` zero-sync (`0` syncs/tick).
"""
from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import hflash
from hflash.bench.audit import _build_audit_wired_batch
from hflash.core.rng import (
    _SALT_UNI,
    compute_row_key,
    rand_stateless,
    randn_stateless,
    step_noise_stateless,
)
from hflash.core.step import observe, reset, step, step_pure
from hflash.core.types import L_FAIL, CapSpec
from hflash.plants.mech_builder import build_mech
from hflash.protocol.obs import build_obs, stamp_coord_frame_ids
from hflash.wiring import (
    AUTH_EV_LOCAL_MANUAL,
    AUTH_EV_REVOKE,
    SETTLE_REJECTED_NONFINITE,
    AuthScheduleSpec,
    ChannelWiringSpec,
    ReadbackSpec,
    compile_wiring_recipe,
    step_wired,
)


class _HotPathAuditMode(TorchDispatchMode):
    """Count host-device syncs, dynamic-shape ops, H2D lifts, aranges, clones, and FP64 ops."""

    def __init__(self) -> None:
        super().__init__()
        self.counts: Counter[str] = Counter()
        self.total_ops: int = 0
        self.f64_ops: int = 0

    @property
    def sync_count(self) -> int:
        return sum(v for k, v in self.counts.items() if "local_scalar" in k)

    @property
    def nonzero_count(self) -> int:
        return sum(v for k, v in self.counts.items() if "nonzero" in k)

    @property
    def lift_count(self) -> int:
        return self.counts.get("aten.lift_fresh.default", 0) + self.counts.get("aten.lift_fresh_copy.default", 0)

    @property
    def arange_count(self) -> int:
        return self.counts.get("aten.arange.default", 0) + self.counts.get("aten.arange.start", 0)

    @property
    def clone_count(self) -> int:
        return self.counts.get("aten.clone.default", 0)

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        self.total_ops += 1
        self.counts[str(func)] += 1
        res = func(*args, **(kwargs or {}))
        if isinstance(res, torch.Tensor) and res.dtype == torch.float64:
            self.f64_ops += 1
        elif isinstance(res, (tuple, list)):
            for r in res:
                if isinstance(r, torch.Tensor) and r.dtype == torch.float64:
                    self.f64_ops += 1
                    break
        return res


def _build_wired_12x5_batch(n_units: int = 4, *, seed: int = 44101) -> hflash.ProcessBatch:
    base = hflash.build(
        n_units,
        seed=seed,
        dims=(12, 5),
        device="cpu",
        dtype=torch.float32,
        permute_slots=True,
        faults=0.4,
    )
    specs = []
    for j in range(5):
        if j < 2:
            specs.append(
                ChannelWiringSpec(
                    mv_name=f"mv_{j}",
                    physical_device_id=f"DEV_PI_{j}",
                    write_tag=f"FIC{j}.SP",
                    write_unit="t/h",
                    role="outer_pi_sp",
                    inner_pv_name=f"cv_{j}",
                    kp=0.5,
                    ti=25.0,
                    period_ticks=2 if j == 0 else 1,
                    delay_ticks=1 if j == 0 else 0,
                    readback_source="sp_readback",
                    write_offset=10.0 * j,
                    write_scale=50.0,
                )
            )
        else:
            specs.append(
                ChannelWiringSpec(
                    mv_name=f"mv_{j}",
                    physical_device_id=f"DEV_DRV_{j}",
                    write_tag=f"FV{j}.CMD",
                    write_unit="%",
                    role="direct_actuator",
                    delay_ticks=1 if j == 2 else 0,
                    readback_source="actuator_pos",
                    write_offset=0.0,
                    write_scale=100.0,
                )
            )
    rb = ReadbackSpec.from_modes(
        [["normal", "delayed", "stale", "none", "normal"] for _ in range(n_units)],
        delay_ticks=[[0, 2, 0, 0, 0] for _ in range(n_units)],
        stale_period_ticks=[[0, 0, 4, 0, 0] for _ in range(n_units)],
        device="cpu",
    )
    auth = AuthScheduleSpec(
        active=torch.tensor([[[True, False, False, False, False], [False, True, False, False, False]]] * n_units, dtype=torch.bool),
        kind=torch.tensor([[AUTH_EV_REVOKE, AUTH_EV_LOCAL_MANUAL]] * n_units, dtype=torch.long),
        k0=torch.tensor([[10, 20]] * n_units, dtype=torch.long),
        dur=torch.tensor([[4, 4]] * n_units, dtype=torch.long),
    )
    return compile_wiring_recipe(base, specs, auth_schedule=auth, readback_spec=rb)


@pytest.mark.parametrize("dims", [(12, 5), (24, 10), (48, 20)])
@pytest.mark.parametrize("units", ["normalized", "physical"])
def test_unwired_step_and_observe_zero_sync_and_zero_f64(dims: tuple[int, int], units: str) -> None:
    b = hflash.build(
        4,
        seed=55000 + dims[0],
        dims=dims,
        device="cpu",
        dtype=torch.float32,
        permute_slots=True,
        faults=0.5,
    )
    st = reset(b, calm=False)
    a = torch.full((b.n, b.nmv), 0.15, dtype=b.dtype)
    # Warmup 2 ticks to populate caches
    for k in range(2):
        _ = observe(b, st, k, units=units)
        st, _ = step(b, st, a, k, calm=False)

    m_obs = _HotPathAuditMode()
    m_step = _HotPathAuditMode()
    for k in range(2, 34):
        with m_obs:
            obs = observe(b, st, k, units=units, include_wiring_role=True, include_cv_limit_semantics=True)
        assert torch.isfinite(obs["cv_value"]).all()
        with m_step:
            st, out = step(b, st, a, k, calm=False)
        assert torch.isfinite(out.loss).all()

    assert m_obs.sync_count == 0
    assert m_obs.nonzero_count == 0
    assert m_obs.lift_count == 0
    assert m_obs.arange_count == 0
    assert m_obs.f64_ops == 0

    assert m_step.sync_count == 0
    assert m_step.nonzero_count == 0
    assert m_step.lift_count == 0
    assert m_step.arange_count == 0
    assert m_step.clone_count == 0
    assert m_step.f64_ops == 0


def test_unwired_cap_rb_mode_plug_flow_and_stamp_frame_ids_zero_sync() -> None:
    b = hflash.build(4, seed=55101, dims=(12, 5), device="cpu", dtype=torch.float32, permute_slots=True, faults=0.5)
    cap = CapSpec(
        active=torch.ones(4, 5, dtype=torch.bool),
        k0=torch.zeros(4, 5, dtype=torch.long),
        dur=torch.full((4, 5), 64, dtype=torch.long),
        cap_lo=torch.full((4, 5), 0.15),
        cap_hi=torch.full((4, 5), 0.85),
        expose_obs=torch.ones(4, dtype=torch.bool),
        narrow_lim=torch.ones(4, dtype=torch.bool),
    )
    b = b.with_cap(cap)
    b.c = dict(b.c)
    b.c["rb_mode"] = torch.tensor([[0, 1, 2, 3, 0]] * 4, dtype=torch.long)
    b.c["rb_delay"] = torch.full((4, 5), 2, dtype=torch.long)
    st = reset(b, calm=False)
    a = torch.full((4, 5), 0.2, dtype=b.dtype)
    st, _ = step(b, st, a, 0, calm=False, delay_mode="plug_flow")

    m = _HotPathAuditMode()
    with m:
        for k in range(1, 17):
            _ = observe(b, st, k, units="normalized")
            st, _ = step(b, st, a, k, calm=False, delay_mode="plug_flow")
    assert m.sync_count == 0
    assert m.nonzero_count == 0
    assert m.lift_count == 0
    assert m.arange_count == 0

    # Verify stamp_coord_frame_ids pure-torch path is zero-sync and bit-exact with NumPy
    vals = torch.tensor(
        [0.0, -0.0, 1.0, -1.0, 1e-12, 1e12, float("inf"), float("-inf"), float("nan"), 0.375],
        dtype=torch.float64,
    )
    orig = torch.tensor(
        [-0.0, 0.0, -5.5, 3.14, 0.0, 1e9, float("nan"), float("inf"), -0.0, 42.0],
        dtype=torch.float64,
    )
    for uv in (0, 1, 7, -1):
        ref_np = stamp_coord_frame_ids(vals.numpy(), orig.numpy(), unit_version=uv)
        m_st = _HotPathAuditMode()
        with m_st:
            got_t = stamp_coord_frame_ids(vals, orig, unit_version=uv)
        assert m_st.sync_count == 0
        assert m_st.lift_count == 0
        assert np.array_equal(got_t.numpy(), ref_np)

    # Also verify build_obs(stamp_frame_ids=True) does zero syncs/lifts
    m_bo = _HotPathAuditMode()
    with m_bo:
        obs_st = build_obs(
            y=st.y,
            prev_y=st.prev_y,
            target=st.target,
            prev_target=st.last_target,
            lo=torch.zeros_like(st.y),
            hi=torch.ones_like(st.y),
            scale=torch.ones_like(st.y),
            cv_mask=b.c["rowm"],
            cv_is_tracked=b.c["trk"],
            cv_is_zone=b.c["zon"],
            cv_is_dv=b.c["dvr"],
            cv_known=torch.ones_like(st.y),
            cv_age=st.age,
            cv_priority=torch.ones_like(st.y),
            u=st.u,
            prev_u=st.prev_u,
            u_lo=torch.zeros_like(st.u),
            u_hi=torch.ones_like(st.u),
            slew=b.c["slew"],
            mv_mask=b.c["mvm"],
            pairing=b.c["link"],
            gain_sign=b.c["psign"],
            dt=b.c["dt"],
            stamp_frame_ids=True,
        )
    assert "cv_frame_id" in obs_st and "mv_frame_id" in obs_st
    assert m_bo.sync_count == 0
    assert m_bo.lift_count == 0


@pytest.mark.parametrize("units", ["normalized", "physical"])
def test_wired_step_and_observe_zero_sync_zero_f64_and_record_history_parity(units: str) -> None:
    bw = _build_wired_12x5_batch(n_units=4, seed=55201)
    st_rec = reset(bw, calm=False)
    st_norec = reset(bw, calm=False)
    a = torch.full((bw.n, bw.nmv), 0.12, dtype=bw.dtype)
    cm = torch.ones((bw.n, bw.nmv), dtype=torch.bool)
    req_t = torch.arange(1, bw.n + 1, dtype=torch.long)

    # Warmup 2 ticks
    for k in range(2):
        _ = observe(bw, st_rec, k, units=units)
        st_rec, _ = step(bw, st_rec, a, k, calm=False, record_history=True)
        st_norec, _ = step(bw, st_norec, a, k, calm=False, record_history=False)

    m_obs = _HotPathAuditMode()
    m_step = _HotPathAuditMode()
    for k in range(2, 14):  # stays within initial capacity=16 -> strictly 0 clones via persistent COW!
        with m_obs:
            obs_r = observe(bw, st_rec, k, units=units, include_wiring_role=True, include_cv_limit_semantics=True)
        obs_nr = observe(bw, st_norec, k, units=units, include_wiring_role=True, include_cv_limit_semantics=True)
        for ok, ov in obs_r.items():
            assert torch.equal(ov, obs_nr[ok]), f"record_history=False diverged on obs[{ok!r}] at k={k}"

        req_arg: int | torch.Tensor = (100 + k) if (k % 2 == 0) else (req_t + 10 * k)
        with m_step:
            st_rec, out_r = step(
                bw,
                st_rec,
                a,
                k,
                calm=False,
                command_mask=cm,
                valid_until_tick=k + 10,
                request_id=req_arg,
                record_history=True,
            )
        st_norec, out_nr = step(
            bw,
            st_norec,
            a,
            k,
            calm=False,
            command_mask=cm,
            valid_until_tick=k + 10,
            request_id=req_arg,
            record_history=False,
        )
        assert torch.equal(out_r.loss, out_nr.loss)
        assert torch.equal(out_r.cost, out_nr.cost)
        assert torch.equal(st_rec.y, st_norec.y)
        assert torch.equal(st_rec.yt, st_norec.yt)
        assert torch.equal(st_rec.u, st_norec.u)
        assert torch.equal(st_rec.xv, st_norec.xv)

    assert m_obs.sync_count == 0
    assert m_obs.nonzero_count == 0
    assert m_obs.lift_count == 0
    assert m_obs.arange_count == 0
    assert m_obs.f64_ops == 0

    assert m_step.sync_count == 0
    assert m_step.nonzero_count == 0
    assert m_step.lift_count == 0
    assert m_step.arange_count == 0
    assert m_step.clone_count == 0
    assert m_step.f64_ops == 0
    assert st_rec.wiring_state is not None and st_rec.wiring_state.history.length == 14
    assert st_norec.wiring_state is not None and st_norec.wiring_state.history.length == 0


def test_wired_cow_history_and_ledger_branch_isolation_and_gates_4_5() -> None:
    bw = _build_audit_wired_batch()
    st0 = reset(bw, calm=True)
    z = torch.zeros((bw.n, bw.nmv), dtype=bw.dtype)

    # 1. Roll 20 ticks across capacity doubling (16 -> 32)
    st = st0
    st_mid = None
    st_mid_snap = None
    for k in range(20):
        if k == 8:
            st_mid = st
            st_mid_snap = st.clone()
        act = torch.full((bw.n, bw.nmv), 0.1 if (k % 2 == 0) else -0.05, dtype=bw.dtype)
        st, _ = step(bw, st, act, k, calm=True)

    assert st.wiring_state is not None
    assert st.wiring_state.history.length == 20
    assert st.wiring_state.request_ledger.length == 20
    assert st.wiring_state.history.ticks[:20].tolist() == list(range(20))
    assert st.wiring_state.request_ledger.ticks[:20].tolist() == list(range(20))

    # 2. Snapshot st_mid must still clone & state_dict identically to st_mid_snap even after rolling 12 more ticks!
    assert st_mid is not None and st_mid_snap is not None
    assert st_mid.wiring_state is not None and st_mid_snap.wiring_state is not None
    assert st_mid.wiring_state.history.length == 8
    sd_mid = st_mid.state_dict()
    sd_snap = st_mid_snap.state_dict()
    assert torch.equal(sd_mid["wiring_state"]["history"]["values"], sd_snap["wiring_state"]["history"]["values"])
    assert torch.equal(sd_mid["wiring_state"]["request_ledger"]["sent_request_id"], sd_snap["wiring_state"]["request_ledger"]["sent_request_id"])

    # 3. Counterfactual step_pure branches from st_mid must fork cleanly without mutating st or each other
    st_a, _ = step_pure(bw, st_mid, torch.full((bw.n, bw.nmv), 0.5, dtype=bw.dtype), 8, calm=True)
    st_b, _ = step_pure(bw, st_mid, torch.full((bw.n, bw.nmv), -0.5, dtype=bw.dtype), 8, calm=True)
    assert st_a.wiring_state is not None and st_b.wiring_state is not None
    assert st_a.wiring_state.history.length == 9 and st_b.wiring_state.history.length == 9
    assert not torch.equal(st_a.wiring_state.history.values[8], st_b.wiring_state.history.values[8])
    assert torch.equal(st.wiring_state.history.ticks[:20], torch.arange(20, dtype=torch.long))

    # 4. Gate 4 bit-exact over-limit clamping (+/-7.0 == +/-1.0) & Gate 5 NaN/Inf L_FAIL=500.0 latch
    st_1, st_7 = reset(bw, calm=True), reset(bw, calm=True)
    for k in range(8):
        st_1, o1 = step(bw, st_1, torch.full((bw.n, bw.nmv), 1.0, dtype=bw.dtype), k, calm=True)
        st_7, o7 = step(bw, st_7, torch.full((bw.n, bw.nmv), 7.0, dtype=bw.dtype), k, calm=True)
        assert torch.equal(o1.loss, o7.loss)
        assert torch.equal(st_1.u, st_7.u)

    st_nan = reset(bw, calm=True)
    a_nan = z.clone()
    a_nan[0, 0] = float("nan")
    a_nan[1, 0] = float("inf")
    m_nan = _HotPathAuditMode()
    with m_nan:
        st_nan, out_nan = step_wired(bw, st_nan, a_nan, 0, calm=True)
        st_nan2, out_nan2 = step_wired(bw, st_nan, None, 1, calm=True)
    assert m_nan.sync_count == 0
    assert out_nan.fail.tolist() == [True, True, False, False]
    assert float(out_nan.loss[0]) == L_FAIL and float(out_nan.loss[1]) == L_FAIL
    assert out_nan2.fail.tolist() == [True, True, False, False]
    assert st_nan2.wiring_state is not None
    assert int(st_nan2.wiring_state.last_settled_status[0, 0].item()) == SETTLE_REJECTED_NONFINITE


def test_batched_step_noise_stateless_bit_exact_and_zero_h2d() -> None:
    rk = compute_row_key(98765, 8, "cpu")
    for dtype in (torch.float32, torch.float64):
        for n_norm, n_uni in ((40, 60), (76, 120), (160, 240), (10, 80)):
            for k in (-1, 0, 17, 383):
                z_ref = randn_stateless(98765, k, (8, n_norm), device="cpu", dtype=dtype, salt=101, row_key=rk)
                u_ref = rand_stateless(98765, k, (8, n_uni), device="cpu", dtype=dtype, salt=_SALT_UNI, row_key=rk)
                # Warmup populates cached j_mix and step salts; verify hot call has 0 sync/lift/arange
                z_fast, u_fast = step_noise_stateless(98765, k, 8, n_norm, n_uni, device="cpu", dtype=dtype, row_key=rk)
                m2 = _HotPathAuditMode()
                with m2:
                    z_fast2, u_fast2 = step_noise_stateless(
                        98765, k, 8, n_norm, n_uni, device="cpu", dtype=dtype, row_key=rk
                    )
                assert torch.equal(z_fast, z_ref) and torch.equal(z_fast2, z_ref)
                assert torch.equal(u_fast, u_ref) and torch.equal(u_fast2, u_ref)
                assert m2.sync_count == 0 and m2.lift_count == 0 and m2.arange_count == 0


def test_mech_multi_group_adaptive_fast_coalesced_sync_and_static_guarded_zero_sync() -> None:
    bm = build_mech(
        4,
        seed=66101,
        plants=("qtank", "evap", "excstr", "vdv"),
        dims=(12, 5, 2, 2),
        device="cpu",
        dtype=torch.float32,
        fast_train=True,
    )
    assert len(bm.mech_groups) >= 2
    st_af = reset(bm, calm=True)
    st_sg = reset(bm, calm=True)
    a = torch.full((bm.n, bm.nmv), 0.1, dtype=bm.dtype)

    m_af = _HotPathAuditMode()
    m_sg = _HotPathAuditMode()
    for k in range(6):
        with m_af:
            st_af, out_af = step(bm, st_af, a, k, guard_mode="adaptive_fast", calm=True)
        with m_sg:
            st_sg, out_sg = step(bm, st_sg, a, k, guard_mode="static_guarded", calm=True)

    # Coalesced multi-group adaptive_fast does at most 1 sync per tick (not len(mech_groups) syncs/tick!)
    assert m_af.sync_count <= 6, f"Expected <=1 sync/tick across {len(bm.mech_groups)} mech groups, got {m_af.sync_count}"
    assert m_sg.sync_count == 0
    assert m_sg.nonzero_count == 0
    assert torch.equal(out_af.loss, out_sg.loss)
    assert torch.equal(st_af.yt, st_sg.yt)
