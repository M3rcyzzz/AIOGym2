"""Comprehensive zero-accuracy-loss verification suite for V4 Core Speedups (`core_v5.py` + `m5_controller.py`).

Covers all 3 Blackwell G4 core optimizations & constitutional deployment invariants:
  1. Opt-in lazy circular `hist_ring` staging buffer (`M5Policy.step_act(..., lazy_hist_ring=True)`
     and `M5State.flush_hist_ring()`):
       - Exact `0.000000` BIT-EXACT parity (`max_abs_diff == 0.0` & `torch.equal`) for `mu`,
         `log_std`, `SymlogTwoHotValueHead` `value`, and flushed `hist_ring` across 64 ticks on
         `12x5`, `24x10`, and `48x20` (both `gru_ms + fixed_stats` and `gated_linear + learned_gated`).
       - Mid-cycle `flush_hist_ring()`, mid-cycle switching `lazy_hist_ring=True -> False`,
         `forward_sequence(..., init_state=mid_cycle_lazy_state)` bit-exact parity.
       - Zero state-aliasing across ALL `M5State` helpers: `clone()`, `detach()`, `to()`,
         `repeat_interleave()`, `index_select()`, `slice_batch()`, `cat_batch()` (same-len and
         mixed-len), `reset_masked()`, `clear_short_term_context()`, `make_carry_grad_state()`,
         AND uncloned direct branching from the same mid-cycle `M5State` object (CoW protection!).
       - Autograd-safe staging when `torch.is_grad_enabled()`.
       - Zero host CPU syncs (`.item`/`.cpu`/`.tolist`/`.nonzero`) and massive DRAM allocation
         reduction on non-refresh ticks (verified via exact `TorchDispatchMode` allocation tracking).
  2. `M5Policy.compile_modules(mode="default", dynamic=True)` cleanliness & deploy safety:
       - Clean execution in `bf16` + `tf32` on BOTH `step_act(lazy_hist_ring=True)` AND
         `forward_sequence` across varying `(ncv, nmv)` shapes (`12x5 -> 24x10 -> 48x20 -> mech 7x3`)
         with ZERO graph breaks and ZERO `_orig_mod.` keys in `state_dict()`.
       - `export_deploy_state_dict`, `validate_deploy_state_dict`, and
         `export_deploy_actor_checkpoint` on BOTH `policy.compile_modules(...)` AND whole-module
         `torch.compile(policy)` produce ZERO `_orig_mod.` keys and load bit-cleanly into a fresh
         uncompiled `AIOM5PublicController` with exact action parity.
  3. Opt-in FP32 fast path in `compute_public_write_auth_and_clip(..., use_fp64=False)`:
       - Exact `write_auth_mask` match and `< 1e-6` `clipped` parity vs `use_fp64=True` across
         normalized `[0, 1]` bounds covering boundary-parked (`pos == lo`, `pos == hi`, out-of-bounds),
         pinned (`lo == hi`, inverted bounds), zero-slew / tiny-slew division-by-zero guards,
         revoked (`mv_write_auth=0`), rate-limited (`mv_slew < mv_slew_nom`), closed write windows,
         unconfirmed / in-flight busy (`mv_issue_eligible=0`), limit conflicts, NaN/Inf actions,
         wired (`use_wp=True`) & unwired (`use_wp=False`), batched & unbatched, and real `hflash`
         normalized + wired work-order batches.
       - Default `use_fp64=True` preserves 100% bit-identical physical-unit `AIOM5PublicController`
         deployment with zero CPU syncs.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import aio.m4.core_v5 as core_v5
import aio.m4.temporal_v5 as temporal_v5
from aio.m4.core_v5 import (
    LagPoolEncoder,
    LearnedBasisPoolEncoder,
    M5Config,
    M5Policy,
    M5State,
    M5TrainWrapper,
    N_LAG_BINS,
    _PAIR_STAT_DIM,
    export_deploy_state_dict,
)
from aio.m4.m5_controller import (
    AIOM5PublicController,
    compute_public_write_auth_and_clip,
    load_m5_deploy_checkpoint,
)
from aio.m4.obs_v2 import F_PRIOR_V2, slice_obs_v2_step
from aio.m4.temporal_v5 import LEARNED_PAIR_SUMMARY_DIM
from aio.m5_search.policy_init import (
    export_deploy_actor_checkpoint,
    validate_deploy_state_dict,
)
from aio.m5_search.twohot_critic import SymlogTwoHotValueHead
from hflash.core.step import observe, reset, step
from hflash.plants import prior as PR
from hflash.work_order import WorkOrderRecipe, compile_work_order
from tests.test_m5_arch_and_obs import _make_random_obs_v2_seq


class _AllocByteCounter(TorchDispatchMode):
    """Exact byte-level tensor allocation tracker using PyTorch's dispatch mode."""

    def __init__(self) -> None:
        super().__init__()
        self.total_bytes: int = 0
        self.large_alloc_bytes: int = 0  # allocations >= 64 KB (captures hist_ring copies)

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        out = func(*args, **(kwargs or {}))
        name = str(func)
        # Count ops that allocate fresh output buffers (cat, clone, empty, zeros, full, etc.)
        if any(
            tok in name
            for tok in (
                "aten.cat",
                "aten.empty",
                "aten.zeros",
                "aten.new_empty",
                "aten.new_zeros",
                "aten.clone",
            )
        ):
            if isinstance(out, torch.Tensor):
                nb = int(out.numel() * out.element_size())
                self.total_bytes += nb
                if nb >= 65_536:
                    self.large_alloc_bytes += nb
        return out


# ==============================================================================
# 1. Lazy Circular hist_ring: 0.000000 Bit-Exact Parity Across 64 Ticks & Shapes
# ==============================================================================
@pytest.mark.parametrize("shape", [(12, 5), (24, 10), (48, 20)])
@pytest.mark.parametrize(
    "mode_kw",
    [
        dict(temporal_mode="gru_ms", pair_mem_mode="fixed_stats"),
        dict(temporal_mode="gated_linear", pair_mem_mode="learned_gated"),
    ],
)
def test_lazy_hist_ring_bit_exact_64_ticks_across_shapes(
    shape: tuple[int, int],
    mode_kw: dict[str, str],
) -> None:
    c, m = shape
    b = 2
    t_len = 64
    torch.manual_seed(1000 + c * 10 + m)

    cfg = M5Config(
        size="tiny",
        refresh=8,
        window=128,
        patch=8,
        use_temporal_transformer=True,
        **mode_kw,
    )
    policy = M5Policy(cfg).eval()
    value_head = SymlogTwoHotValueHead(d_ch=policy.d_ch).eval()

    obs_seq, prior, dt = _make_random_obs_v2_seq(b, t_len, c, m, seed=2000 + c, with_dv=True, with_zone=True)

    st_eager: M5State | None = None
    st_lazy: M5State | None = None

    with torch.no_grad():
        for ti in range(t_len):
            obs_t = slice_obs_v2_step(obs_seq, ti)
            mu_e, ls_e, st_eager = policy.step_act(obs_t, prior, dt, st_eager, lazy_hist_ring=False)
            mu_l, ls_l, st_lazy = policy.step_act(obs_t, prior, dt, st_lazy, lazy_hist_ring=True)

            # Bit-exact 0.000000 parity for mu and log_std on EVERY tick
            assert torch.equal(mu_e, mu_l), (
                f"shape={shape} mode={mode_kw} tick={ti}: mu max_abs_diff="
                f"{float((mu_e - mu_l).abs().max()):.3e}"
            )
            assert torch.equal(ls_e, ls_l), (
                f"shape={shape} mode={mode_kw} tick={ti}: log_std max_abs_diff="
                f"{float((ls_e - ls_l).abs().max()):.3e}"
            )

            # Bit-exact 0.000000 parity for SymlogTwoHotValueHead value on EVERY tick
            v_e = value_head.predict_value(value_head.forward_from_state(policy, st_eager, obs_t))
            v_l = value_head.predict_value(value_head.forward_from_state(policy, st_lazy, obs_t))
            assert torch.equal(v_e, v_l), (
                f"shape={shape} mode={mode_kw} tick={ti}: value max_abs_diff="
                f"{float((v_e - v_l).abs().max()):.3e}"
            )

            # Verify staging cadence invariants:
            # - On refresh ticks (0, 8, 16, ..., 56): flushed cleanly (_hist_stage is None, len == 0)
            # - On non-refresh ticks (ti % 8 != 0): staged without mutating/rebuilding hist_ring
            if (ti % cfg.refresh) == 0:
                assert st_lazy._hist_stage is None
                assert st_lazy._hist_stage_len == 0
                assert st_eager.hist_ring is not None and st_lazy.hist_ring is not None
                assert torch.equal(st_eager.hist_ring, st_lazy.hist_ring), (
                    f"shape={shape} tick={ti}: refresh hist_ring not bit-exact!"
                )
            else:
                expected_stage_len = ti % cfg.refresh
                assert st_lazy._hist_stage_len == expected_stage_len
                assert st_lazy._hist_stage is not None
                assert int(st_lazy._hist_stage.shape[2]) == cfg.refresh

            # Spot-check mid-cycle flush_hist_ring() on multiple non-refresh ticks (must be 0.000000!)
            if ti in (1, 3, 7, 13, 31, 63):
                flushed = st_lazy.flush_hist_ring()
                assert flushed._hist_stage is None and flushed._hist_stage_len == 0
                assert st_eager.hist_ring is not None and flushed.hist_ring is not None
                assert torch.equal(st_eager.hist_ring, flushed.hist_ring), (
                    f"shape={shape} tick={ti}: flushed hist_ring max_abs_diff="
                    f"{float((st_eager.hist_ring - flushed.hist_ring).abs().max()):.3e}"
                )
                # flush_hist_ring() must NOT mutate st_lazy!
                if (ti % cfg.refresh) != 0:
                    assert st_lazy._hist_stage_len == (ti % cfg.refresh)
                # Idempotent flush returns self
                assert flushed.flush_hist_ring() is flushed


def test_lazy_hist_ring_state_helpers_aliasing_cow_and_transitions() -> None:
    """Verify ZERO state-aliasing bugs across clone, detach, to, repeat, select, slice, cat, reset, CoW & transitions."""
    torch.manual_seed(303)
    cfg = M5Config(size="tiny", refresh=8, window=32, patch=8, use_temporal_transformer=True)
    policy = M5Policy(cfg).eval()
    b, c, m = 4, 8, 4
    obs_seq, prior, dt = _make_random_obs_v2_seq(b, 20, c, m, seed=404, with_dv=True, with_zone=True)
    obs_alt, _, _ = _make_random_obs_v2_seq(b, 20, c, m, seed=505, with_dv=True, with_zone=True)

    with torch.no_grad():
        # Advance to mid-cycle tick 4 (tick=0 refresh + ticks 1, 2, 3 staged -> _hist_stage_len == 3)
        st_e: M5State | None = None
        st_l: M5State | None = None
        for ti in range(4):
            obs_t = slice_obs_v2_step(obs_seq, ti)
            _, _, st_e = policy.step_act(obs_t, prior, dt, st_e, lazy_hist_ring=False)
            _, _, st_l = policy.step_act(obs_t, prior, dt, st_l, lazy_hist_ring=True)
        assert st_e is not None and st_l is not None
        assert st_l._hist_stage_len == 3

        # A. Direct uncloned branching from the SAME mid-cycle M5State (CoW must protect branch A!)
        obs_a = slice_obs_v2_step(obs_seq, 4)
        obs_b = slice_obs_v2_step(obs_alt, 4)
        mu_a_ref, _, st_ea = policy.step_act(obs_a, prior, dt, st_e, lazy_hist_ring=False)
        mu_b_ref, _, st_eb = policy.step_act(obs_b, prior, dt, st_e, lazy_hist_ring=False)

        mu_a_cow, _, st_la = policy.step_act(obs_a, prior, dt, st_l, lazy_hist_ring=True)
        mu_b_cow, _, st_lb = policy.step_act(obs_b, prior, dt, st_l, lazy_hist_ring=True)

        assert torch.equal(mu_a_ref, mu_a_cow)
        assert torch.equal(mu_b_ref, mu_b_cow)
        assert torch.equal(st_ea.hist_ring, st_la.flush_hist_ring().hist_ring)  # type: ignore[arg-type]
        assert torch.equal(st_eb.hist_ring, st_lb.flush_hist_ring().hist_ring)  # type: ignore[arg-type]
        # Original st_l must STILL flush cleanly to tick-4 baseline!
        assert torch.equal(st_e.hist_ring, st_l.flush_hist_ring().hist_ring)  # type: ignore[arg-type]

        # Continuing BOTH branches across the tick-8 slow refresh must stay 0.000000 bit-exact!
        for ti in range(5, 11):
            oa = slice_obs_v2_step(obs_seq, ti)
            ob = slice_obs_v2_step(obs_alt, ti)
            ma_e, _, st_ea = policy.step_act(oa, prior, dt, st_ea, lazy_hist_ring=False)
            ma_l, _, st_la = policy.step_act(oa, prior, dt, st_la, lazy_hist_ring=True)
            mb_e, _, st_eb = policy.step_act(ob, prior, dt, st_eb, lazy_hist_ring=False)
            mb_l, _, st_lb = policy.step_act(ob, prior, dt, st_lb, lazy_hist_ring=True)
            assert torch.equal(ma_e, ma_l), f"Branch A drifted at tick {ti}"
            assert torch.equal(mb_e, mb_l), f"Branch B drifted at tick {ti}"
        assert torch.equal(st_ea.hist_ring, st_la.flush_hist_ring().hist_ring)  # type: ignore[arg-type]
        assert torch.equal(st_eb.hist_ring, st_lb.flush_hist_ring().hist_ring)  # type: ignore[arg-type]

        # B. detach() called AFTER st_l was already stepped must NOT corrupt st_la!
        st_l_det_late = st_l.detach()
        _, _, st_ld2 = policy.step_act(obs_b, prior, dt, st_l_det_late, lazy_hist_ring=True)
        assert torch.equal(st_eb_4 := policy.step_act(obs_b, prior, dt, st_e, lazy_hist_ring=False)[2].hist_ring, st_ld2.flush_hist_ring().hist_ring)  # type: ignore[arg-type]
        assert torch.equal(st_ea.hist_ring, st_la.flush_hist_ring().hist_ring)  # type: ignore[arg-type]
        _ = st_eb_4

        # C. clone(), detach(), to(), slice_batch(), index_select(), repeat_interleave()
        st_cl = st_l.clone()
        st_det = st_cl.detach()
        st_to = st_cl.to(device="cpu", dtype=torch.float32)
        assert torch.equal(st_cl.flush_hist_ring().hist_ring, st_e.hist_ring)  # type: ignore[arg-type]
        assert torch.equal(st_det.flush_hist_ring().hist_ring, st_e.hist_ring)  # type: ignore[arg-type]
        assert torch.equal(st_to.flush_hist_ring().hist_ring, st_e.hist_ring)  # type: ignore[arg-type]

        # Stepping st_det and st_cl independently must never alias!
        _, _, st_det_next = policy.step_act(obs_a, prior, dt, st_det, lazy_hist_ring=True)
        _, _, st_cl_next = policy.step_act(obs_b, prior, dt, st_cl, lazy_hist_ring=True)
        assert not torch.equal(st_det_next.flush_hist_ring().hist_ring, st_cl_next.flush_hist_ring().hist_ring)  # type: ignore[arg-type]
        assert torch.equal(st_det_next.flush_hist_ring().hist_ring, policy.step_act(obs_a, prior, dt, st_e, lazy_hist_ring=False)[2].hist_ring)  # type: ignore[arg-type]
        assert torch.equal(st_cl_next.flush_hist_ring().hist_ring, policy.step_act(obs_b, prior, dt, st_e, lazy_hist_ring=False)[2].hist_ring)  # type: ignore[arg-type]

        # slice_batch (Python slice) releases parent storage and stays bit-exact
        sl_l = st_l.slice_batch(slice(1, 3))
        sl_e = st_e.slice_batch(slice(1, 3))
        assert sl_l._hist_stage is not None and st_l._hist_stage is not None
        assert sl_l._hist_stage.untyped_storage().data_ptr() != st_l._hist_stage.untyped_storage().data_ptr()
        assert torch.equal(sl_l.flush_hist_ring().hist_ring, sl_e.hist_ring)  # type: ignore[arg-type]

        # index_select & repeat_interleave
        idx = torch.tensor([3, 0, 2], dtype=torch.long)
        assert torch.equal(st_l.index_select(idx).flush_hist_ring().hist_ring, st_e.index_select(idx).hist_ring)  # type: ignore[arg-type]
        assert torch.equal(st_l.repeat_interleave(2).flush_hist_ring().hist_ring, st_e.repeat_interleave(2).hist_ring)  # type: ignore[arg-type]

        # cat_batch: same stage_len AND mixed stage_len (lazy + flushed!)
        cat_same = M5State.cat_batch([st_l.slice_batch(slice(0, 2)), st_l.slice_batch(slice(2, 4))], dim=0)
        assert cat_same._hist_stage_len == 3
        assert torch.equal(cat_same.flush_hist_ring().hist_ring, st_e.hist_ring)  # type: ignore[arg-type]

        cat_mixed = M5State.cat_batch([st_l.slice_batch(slice(0, 2)), st_e.slice_batch(slice(2, 4))], dim=0)
        assert cat_mixed._hist_stage is None and cat_mixed._hist_stage_len == 0
        assert torch.equal(cat_mixed.hist_ring, st_e.hist_ring)  # type: ignore[arg-type]

        # reset_masked on mid-cycle lazy state must match eager reset_masked bit-exact!
        rst = torch.tensor([True, False, True, False])
        rst_l = st_l.reset_masked(rst)
        rst_e = st_e.reset_masked(rst)
        assert torch.equal(rst_l.flush_hist_ring().hist_ring, rst_e.hist_ring)  # type: ignore[arg-type]

        # clear_short_term_context must drop staged tokens cleanly!
        clr_l = st_l.clear_short_term_context(keep_plant_memory=True)
        assert clr_l._hist_stage is None and clr_l._hist_stage_len == 0
        assert clr_l.hist_ring is not None and float(clr_l.hist_ring.abs().max()) == 0.0

        # D. Switching from lazy_hist_ring=True to lazy_hist_ring=False mid-cycle flushes pending tokens!
        mu_sw_l, ls_sw_l, st_sw_l = policy.step_act(obs_a, prior, dt, st_l, lazy_hist_ring=False)
        mu_sw_e, ls_sw_e, st_sw_e = policy.step_act(obs_a, prior, dt, st_e, lazy_hist_ring=False)
        assert st_sw_l._hist_stage is None and st_sw_l._hist_stage_len == 0
        assert torch.equal(mu_sw_l, mu_sw_e)
        assert torch.equal(ls_sw_l, ls_sw_e)
        assert torch.equal(st_sw_l.hist_ring, st_sw_e.hist_ring)  # type: ignore[arg-type]

        # E. Passing mid-cycle lazy M5State directly into forward_sequence flushes cleanly!
        tail_obs = type(obs_seq)(**{k: getattr(obs_seq, k)[:, 4:16] for k in obs_seq.__dataclass_fields__})
        mu_seq_l, ls_seq_l, end_seq_l = policy.forward_sequence(tail_obs, prior, dt, init_state=st_l)
        mu_seq_e, ls_seq_e, end_seq_e = policy.forward_sequence(tail_obs, prior, dt, init_state=st_e)
        assert torch.equal(mu_seq_l, mu_seq_e)
        assert torch.equal(ls_seq_l, ls_seq_e)
        assert end_seq_l._hist_stage is None and end_seq_l._hist_stage_len == 0
        assert torch.equal(end_seq_l.hist_ring, end_seq_e.hist_ring)  # type: ignore[arg-type]

    # F. Autograd-enabled lazy stepping + make_carry_grad_state works cleanly with zero inplace errors!
    policy.train()
    st_grad_e: M5State | None = None
    st_grad_l: M5State | None = None
    for ti in range(5):
        obs_t = slice_obs_v2_step(obs_seq, ti)
        mu_ge, _, st_grad_e = policy.step_act(obs_t, prior, dt, st_grad_e, lazy_hist_ring=False)
        mu_gl, _, st_grad_l = policy.step_act(obs_t, prior, dt, st_grad_l, lazy_hist_ring=True)
        assert torch.equal(mu_ge.detach(), mu_gl.detach())
    assert st_grad_e is not None and st_grad_l is not None
    assert torch.equal(st_grad_e.hist_ring.detach(), st_grad_l.flush_hist_ring().hist_ring.detach())  # type: ignore[arg-type]
    carry_st, _carry = st_grad_l.make_carry_grad_state()
    assert carry_st._hist_stage is None and carry_st._hist_stage_len == 0


def test_lazy_hist_ring_zero_cpu_sync_and_dram_allocation_savings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ZERO host syncs and >5x reduction in large DRAM allocations over a 48-tick rollout."""
    torch.manual_seed(707)
    cfg = M5Config(size="tiny", refresh=8, window=128, patch=8, use_temporal_transformer=True)
    policy = M5Policy(cfg).eval()
    b, t_len, c, m = 32, 48, 12, 5  # 1 full hist_ring = 32 * 17 * 128 * 25 * 4 = 6.96 MB
    obs_seq, prior, dt = _make_random_obs_v2_seq(b, t_len, c, m, seed=708, with_dv=True, with_zone=True)

    # 1. Zero CPU syncs (.item/.cpu/.tolist/.nonzero) in step_act(lazy_hist_ring=True) + flush_hist_ring()
    def _forbid(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Forbidden host CPU sync in lazy_hist_ring path!")

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _forbid)
        mp.setattr(torch.Tensor, "cpu", _forbid)
        mp.setattr(torch.Tensor, "tolist", _forbid)
        mp.setattr(torch.Tensor, "nonzero", _forbid)
        with torch.no_grad():
            st = None
            for ti in range(10):
                _, _, st = policy.step_act(slice_obs_v2_step(obs_seq, ti), prior, dt, st, lazy_hist_ring=True)
            assert st is not None
            st.flush_hist_ring()

    # 2. Measure exact allocated tensor bytes over 48 ticks (6 refresh cycles)
    with torch.no_grad():
        st_e = policy.init_state(b, c, m)
        with _AllocByteCounter() as cnt_eager:
            for ti in range(t_len):
                _, _, st_e = policy.step_act(slice_obs_v2_step(obs_seq, ti), prior, dt, st_e, lazy_hist_ring=False)

        st_l = policy.init_state(b, c, m)
        with _AllocByteCounter() as cnt_lazy:
            for ti in range(t_len):
                _, _, st_l = policy.step_act(slice_obs_v2_step(obs_seq, ti), prior, dt, st_l, lazy_hist_ring=True)

    assert torch.equal(st_e.hist_ring, st_l.flush_hist_ring().hist_ring)  # type: ignore[arg-type]
    # 48 ticks eager copies hist_ring 48 times (~334 MB); lazy copies only 6 times + 6 small stage buffers (~68 MB)
    saved_bytes = cnt_eager.total_bytes - cnt_lazy.total_bytes
    expected_hist_bytes = b * (c + m) * cfg.window * 25 * 4  # 1 hist_ring copy
    assert saved_bytes >= 35 * expected_hist_bytes, (
        f"Expected >= 35 hist_ring copies saved across 48 ticks; "
        f"eager={cnt_eager.total_bytes / 1e6:.1f} MB, lazy={cnt_lazy.total_bytes / 1e6:.1f} MB, "
        f"saved={saved_bytes / 1e6:.1f} MB"
    )


# ==============================================================================
# 2. compile_modules Cleanliness (BF16 + TF32 + Multi-Shape) & Deploy Export Safety
# ==============================================================================
@pytest.mark.parametrize(
    "mode_kw",
    [
        dict(temporal_mode="gru_ms", pair_mem_mode="fixed_stats"),
        dict(temporal_mode="gated_linear", pair_mem_mode="learned_gated"),
    ],
)
def test_compile_modules_bf16_tf32_multishape_lazy_and_deploy_export(
    tmp_path: Path,
    mode_kw: dict[str, str],
) -> None:
    """Verify compile_modules(mode='default', dynamic=True) in BF16+TF32 across 4 shapes + clean deploy load."""
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")  # TF32-equivalent matmul precision setting
    try:
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()

        torch.manual_seed(808)
        cfg = M5Config(
            size="tiny",
            refresh=4,
            window=16,
            patch=4,
            use_temporal_transformer=True,
            **mode_kw,
        )
        net_eager = M5Policy(cfg).eval()
        net_comp = copy.deepcopy(net_eager).eval()
        net_comp.compile_modules(mode="default", dynamic=True, backend="aot_eager")

        # 1. Zero _orig_mod keys in state_dict() immediately after compile_modules()
        comp_sd = net_comp.state_dict()
        assert all("_orig_mod" not in k for k in comp_sd), (
            f"Found _orig_mod keys in compiled state_dict: {[k for k in comp_sd if '_orig_mod' in k]}"
        )
        assert set(comp_sd.keys()) == set(net_eager.state_dict().keys())

        # 2. Run across 12x5 -> 24x10 -> 48x20 -> mech (7x3) in BF16 autocast on BOTH step_act(lazy) & forward_sequence
        shapes = ((12, 5), (24, 10), (48, 20), (7, 3))
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            for c, m in shapes:
                obs_seq, prior, dt = _make_random_obs_v2_seq(2, 8, c, m, seed=800 + c, with_dv=True, with_zone=True)
                mu_se, ls_se, _ = net_eager.forward_sequence(obs_seq, prior, dt)
                mu_sc, ls_sc, _ = net_comp.forward_sequence(obs_seq, prior, dt)
                assert float((mu_se - mu_sc).abs().max()) < 1e-5, f"BF16 compiled seq mismatch on {c}x{m}"
                assert float((ls_se - ls_sc).abs().max()) < 1e-5, f"BF16 compiled ls mismatch on {c}x{m}"

                ste, stc = None, None
                for ti in range(6):
                    obs_t = slice_obs_v2_step(obs_seq, ti)
                    ae, _, ste = net_eager.step_act(obs_t, prior, dt, ste, lazy_hist_ring=False)
                    ac, _, stc = net_comp.step_act(obs_t, prior, dt, stc, lazy_hist_ring=True)
                    assert float((ae - ac).abs().max()) < 1e-5, f"BF16 compiled lazy step mismatch on {c}x{m} t={ti}"
                assert ste is not None and stc is not None
                assert torch.equal(ste.hist_ring, stc.flush_hist_ring().hist_ring)  # type: ignore[arg-type]

        # Zero graph breaks & bounded dynamic frames (no shape recompilation thrash!)
        graph_breaks = dict(torch._dynamo.utils.counters["graph_break"])
        frames_total = int(torch._dynamo.utils.counters["frames"].get("total", 0))
        assert len(graph_breaks) == 0, f"Unexpected graph breaks in compile_modules BF16: {graph_breaks}"
        assert frames_total <= 12, f"Unexpected recompilation thrash across 4 shapes: frames={frames_total}"

        # 3. Export via export_deploy_state_dict + validate_deploy_state_dict + export_deploy_actor_checkpoint
        #    and load bit-cleanly into a fresh uncompiled AIOM5PublicController!
        clean_sd_1 = export_deploy_state_dict(net_comp)
        validated_sd = validate_deploy_state_dict(net_comp.state_dict())
        assert all("_orig_mod" not in k for k in clean_sd_1)
        assert all("_orig_mod" not in k for k in validated_sd)
        assert set(clean_sd_1.keys()) == set(net_eager.state_dict().keys())

        ckpt_comp = export_deploy_actor_checkpoint(net_comp, tmp_path / "compiled_actor.pt")
        ckpt_ref = export_deploy_actor_checkpoint(net_eager, tmp_path / "eager_actor.pt")

        raw_ck = torch.load(ckpt_comp, map_location="cpu", weights_only=True)
        assert all("_orig_mod" not in k for k in raw_ck["state_dict"])
        assert all("_orig_mod" not in k for k in raw_ck["policy_state_dict"])

        ctl_from_comp = AIOM5PublicController.from_checkpoint(ckpt_comp, device="cpu", units="physical")
        ctl_from_ref = AIOM5PublicController.from_checkpoint(ckpt_ref, device="cpu", units="physical")
        assert len(ctl_from_comp.policy._compiled_fns) == 0  # fresh uncompiled controller!

        batch = PR.build(2, seed=909, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True)
        sim_a = reset(batch, calm=True)
        sim_b = sim_a.clone()
        ctl_from_comp.reset(batch.public_spec(units="physical", unpaired=False))
        ctl_from_ref.reset(batch.public_spec(units="physical", unpaired=False))
        for k in range(6):
            oa = observe(batch, sim_a, k, units="physical")
            ob = observe(batch, sim_b, k, units="physical")
            act_a = ctl_from_comp.act(oa)
            act_b = ctl_from_ref.act(ob)
            assert torch.equal(act_a, act_b), (
                f"Deployed compiled-export controller not bit-exact at k={k}: "
                f"max_abs={float((act_a - act_b).abs().max()):.3e}"
            )
            sim_a, _ = step(batch, sim_a, act_a, k, calm=True, unpermute=True)
            sim_b, _ = step(batch, sim_b, act_b, k, calm=True, unpermute=True)

        # 4. Also verify whole-module torch.compile(M5Policy) & torch.compile(M5TrainWrapper) export cleanly!
        whole_comp_pol = torch.compile(copy.deepcopy(net_eager), backend="aot_eager")
        assert any("_orig_mod" in k for k in whole_comp_pol.state_dict())  # proves torch.compile DOES add _orig_mod!
        sd_whole = export_deploy_state_dict(whole_comp_pol)  # type: ignore[arg-type]
        assert all("_orig_mod" not in k for k in sd_whole)
        assert set(sd_whole.keys()) == set(net_eager.state_dict().keys())

        ckpt_whole = export_deploy_actor_checkpoint(whole_comp_pol, tmp_path / "whole_compiled_actor.pt")  # type: ignore[arg-type]
        pol_loaded, _meta = load_m5_deploy_checkpoint(ckpt_whole, device="cpu")
        for k, v_ref in net_eager.state_dict().items():
            assert torch.equal(pol_loaded.state_dict()[k], v_ref), f"Weight mismatch on {k}"

        # Nested _orig_mod segments inside raw state_dict or compiled M5TrainWrapper are stripped cleanly
        wrapper = M5TrainWrapper(cfg, priv_dim=16, use_critic=True)
        whole_comp_wrap = torch.compile(wrapper, backend="aot_eager")
        sd_wrap = export_deploy_state_dict(whole_comp_wrap)  # type: ignore[arg-type]
        assert all("_orig_mod" not in k for k in sd_wrap)
        assert set(sd_wrap.keys()) == set(wrapper.policy.state_dict().keys())
        nested_dirty = {f"policy._orig_mod.{k.replace('.', '._orig_mod.', 1)}": v for k, v in wrapper.policy.state_dict().items()}
        sd_nested = export_deploy_state_dict(nested_dirty)
        assert all("_orig_mod" not in k for k in sd_nested)
        assert set(sd_nested.keys()) == set(wrapper.policy.state_dict().keys())
    finally:
        torch.set_float32_matmul_precision(prev_prec)


@pytest.mark.parametrize(
    "mode_kw",
    [
        dict(temporal_mode="gru_ms", pair_mem_mode="fixed_stats"),
        dict(temporal_mode="gated_linear", pair_mem_mode="learned_gated"),
    ],
)
def test_compile_modules_inference_only_dispatch_guard_all_7_hooks(
    mode_kw: dict[str, str],
) -> None:
    """Verify `inference_only=True` (default) vs `False` dispatch guard across ALL 7 compiled hooks & grad_ckpt=True."""
    torch.manual_seed(850 + int(mode_kw["temporal_mode"] == "gated_linear"))
    cfg = M5Config(
        size="tiny",
        refresh=4,
        window=16,
        patch=4,
        use_temporal_transformer=True,
        grad_ckpt=True,
        **mode_kw,
    )
    net_eager = M5Policy(cfg)
    assert net_eager._compile_inference_only is True

    net_comp = copy.deepcopy(net_eager)
    net_comp.compile_modules(mode="default", dynamic=True, backend="aot_eager")
    assert net_comp._compile_inference_only is True

    # Build exact underlying eager callables for every key populated on this config
    impl_map: dict[str, Any] = {
        "slow_context": net_comp._compute_slow_context_impl,
        "precompute_edge": net_comp._precompute_edge_cache_flat_impl,
        "fast_readout": net_comp._fast_readout_segmented_flat_impl,
    }
    if cfg.pair_mem_mode == "learned_gated":
        assert net_comp.pair_mem is not None
        impl_map["learned_pair_step"] = net_comp.pair_mem.step_tensors
        impl_map["learned_pair_assemble"] = net_comp.pair_mem.assemble_features
    else:
        impl_map["update_pair_gram"] = net_comp._update_pair_and_gram_step_impl
    if cfg.temporal_mode == "gated_linear":
        assert net_comp.glr is not None
        impl_map["glr_step"] = net_comp.glr.step

    assert set(net_comp._compiled_fns.keys()) == set(impl_map.keys())

    # Replace compiled fns with exact-delegating call counters to prove dispatch gating on EVERY hook
    call_counts: dict[str, int] = {k: 0 for k in impl_map}

    def _make_counter(k: str, fn: Any) -> Any:
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            call_counts[k] += 1
            return fn(*args, **kwargs)

        return _wrapped

    net_comp._compiled_fns = {k: _make_counter(k, fn) for k, fn in impl_map.items()}

    def _reset_counts() -> None:
        for k in call_counts:
            call_counts[k] = 0

    obs_seq, prior, dt = _make_random_obs_v2_seq(2, 8, 8, 4, seed=851, with_dv=True, with_zone=True)

    # A. inference_only=True + eval() + torch.no_grad() -> ALL hooks MUST be called + bit-exact parity
    _reset_counts()
    net_eager.eval()
    net_comp.eval()
    with torch.no_grad():
        ste, stc = None, None
        for ti in range(5):
            obs_t = slice_obs_v2_step(obs_seq, ti)
            mu_e, ls_e, ste = net_eager.step_act(obs_t, prior, dt, ste)
            mu_c, ls_c, stc = net_comp.step_act(obs_t, prior, dt, stc)
            assert torch.equal(mu_e, mu_c)
            assert torch.equal(ls_e, ls_c)
        mu_se, ls_se, _ = net_eager.forward_sequence(obs_seq, prior, dt)
        mu_sc, ls_sc, _ = net_comp.forward_sequence(obs_seq, prior, dt)
        assert torch.equal(mu_se, mu_sc)
        assert torch.equal(ls_se, ls_sc)
    for k, cnt in call_counts.items():
        assert cnt > 0, f"Expected compiled hook '{k}' to be called under eval()+no_grad(), got 0"

    # B. inference_only=True + eval() + torch.inference_mode() -> hooks MUST be called
    _reset_counts()
    with torch.inference_mode():
        net_comp.step_act(slice_obs_v2_step(obs_seq, 0), prior, dt, None)
    for k, cnt in call_counts.items():
        assert cnt > 0, f"Expected compiled hook '{k}' to be called under eval()+inference_mode(), got 0"

    # C. inference_only=True + eval() + grad enabled -> ZERO compiled hooks called in grad-enabled paths
    _reset_counts()
    mu_es_eg, ls_es_eg, _ = net_eager.step_act(slice_obs_v2_step(obs_seq, 0), prior, dt, None)
    mu_cs_eg, ls_cs_eg, _ = net_comp.step_act(slice_obs_v2_step(obs_seq, 0), prior, dt, None)
    assert all(c == 0 for c in call_counts.values()), (
        f"Expected eager fallback for step_act under eval()+grad_enabled, got calls: {call_counts}"
    )
    assert torch.equal(mu_es_eg.detach(), mu_cs_eg.detach())
    assert torch.equal(ls_es_eg.detach(), ls_cs_eg.detach())

    _reset_counts()
    mu_e_eg, ls_e_eg, _ = net_eager.forward_sequence(obs_seq, prior, dt)
    mu_c_eg, ls_c_eg, _ = net_comp.forward_sequence(obs_seq, prior, dt)
    # Note: in fixed_stats mode, forward_sequence runs parameter-free update_pair_gram inside
    # an internal `with torch.no_grad():` block, so under eval() that inner no_grad scan is
    # legitimately inference-eligible; all grad-enabled hooks must remain strictly 0.
    for k, cnt in call_counts.items():
        if k == "update_pair_gram":
            continue
        assert cnt == 0, f"Expected eager fallback for '{k}' under eval()+grad_enabled, got {cnt}"
    assert torch.equal(mu_e_eg.detach(), mu_c_eg.detach())
    assert torch.equal(ls_e_eg.detach(), ls_c_eg.detach())

    # D. inference_only=True + train() + torch.no_grad() (e.g. detached warmup) -> ZERO compiled hooks called
    _reset_counts()
    net_eager.train()
    net_comp.train()
    with torch.no_grad():
        net_comp.step_act(slice_obs_v2_step(obs_seq, 0), prior, dt, None)
        net_comp.forward_sequence(obs_seq, prior, dt)
    assert all(c == 0 for c in call_counts.values()), (
        f"Expected eager fallback under train()+no_grad(), got calls: {call_counts}"
    )

    # E. inference_only=True + train() + grad_ckpt=True + forward_sequence + backward -> ZERO compiled hooks called!
    _reset_counts()
    net_eager.train()
    net_comp.train()
    net_eager.zero_grad()
    net_comp.zero_grad()
    mu_et, ls_et, _ = net_eager.forward_sequence(obs_seq, prior, dt)
    mu_ct, ls_ct, _ = net_comp.forward_sequence(obs_seq, prior, dt)
    assert torch.equal(mu_et.detach(), mu_ct.detach())
    assert torch.equal(ls_et.detach(), ls_ct.detach())
    (mu_et.pow(2).mean() + ls_et.pow(2).mean()).backward()
    (mu_ct.pow(2).mean() + ls_ct.pow(2).mean()).backward()
    assert all(c == 0 for c in call_counts.values()), (
        f"Expected eager fallback during train()+grad_ckpt backward, got calls: {call_counts}"
    )
    for (name, pe), (_, pc) in zip(net_eager.named_parameters(), net_comp.named_parameters()):
        if pe.grad is not None:
            assert pc.grad is not None, f"Missing grad on {name}"
            assert torch.equal(pe.grad, pc.grad), f"Grad mismatch on {name}"

    # F. inference_only=False -> compiled hooks ARE called in train() + grad_enabled (step_act + forward_sequence + backward)
    net_comp._compile_inference_only = False
    _reset_counts()
    net_eager.zero_grad()
    net_comp.zero_grad()
    mu_es, _, _ = net_eager.step_act(slice_obs_v2_step(obs_seq, 0), prior, dt, None)
    mu_cs, _, _ = net_comp.step_act(slice_obs_v2_step(obs_seq, 0), prior, dt, None)
    mu_ef, ls_ef, _ = net_eager.forward_sequence(obs_seq, prior, dt)
    mu_cf, ls_cf, _ = net_comp.forward_sequence(obs_seq, prior, dt)
    (mu_es.pow(2).mean() + mu_ef.pow(2).mean() + ls_ef.pow(2).mean()).backward()
    (mu_cs.pow(2).mean() + mu_cf.pow(2).mean() + ls_cf.pow(2).mean()).backward()
    for k, cnt in call_counts.items():
        assert cnt > 0, f"Expected compiled hook '{k}' to be called when inference_only=False in train(), got 0"
    assert torch.equal(mu_ef.detach(), mu_cf.detach())
    assert torch.equal(ls_ef.detach(), ls_cf.detach())

    # G. deepcopy, export_deploy_state_dict (0 _orig_mod keys), and uncompile_modules reset cleanly
    dup = copy.deepcopy(net_comp)
    assert len(dup._compiled_fns) == 0
    assert dup._compile_inference_only is True
    assert len(net_comp._compiled_fns) == len(impl_map)
    assert net_comp._compile_inference_only is False

    sd_deploy = export_deploy_state_dict(net_comp)
    assert all("_orig_mod" not in k for k in sd_deploy)
    assert set(sd_deploy.keys()) == set(net_eager.state_dict().keys())

    net_comp.uncompile_modules()
    assert len(net_comp._compiled_fns) == 0
    assert net_comp._compile_inference_only is True


@pytest.mark.parametrize(
    "mode_kw",
    [
        dict(temporal_mode="gru_ms", pair_mem_mode="fixed_stats"),
        dict(temporal_mode="gated_linear", pair_mem_mode="learned_gated"),
    ],
)
def test_compile_modules_inference_only_real_aot_eager_grad_ckpt_and_cache_limit(
    mode_kw: dict[str, str],
) -> None:
    """Verify real `aot_eager` compile with `grad_ckpt=True` skips Dynamo during train backward & raises cache limit."""
    orig_limit = int(torch._dynamo.config.cache_size_limit)
    try:
        # 1. Verify cache_size_limit is safely raised to >= 32 (and never lowered if already > 32)
        torch._dynamo.config.cache_size_limit = 8
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()

        torch.manual_seed(860 + int(mode_kw["temporal_mode"] == "gated_linear"))
        cfg = M5Config(
            size="tiny",
            refresh=4,
            window=16,
            patch=4,
            use_temporal_transformer=True,
            grad_ckpt=True,
            **mode_kw,
        )
        net_eager = M5Policy(cfg)
        net_comp = copy.deepcopy(net_eager).compile_modules(
            mode="default", dynamic=True, backend="aot_eager"
        )
        assert net_comp._compile_inference_only is True
        assert int(torch._dynamo.config.cache_size_limit) >= 32

        torch._dynamo.config.cache_size_limit = 64
        net_comp.compile_modules(mode="default", dynamic=True, backend="aot_eager")
        assert int(torch._dynamo.config.cache_size_limit) == 64

        # 2. Variable-length training chunks with grad_ckpt=True + backward -> ZERO Dynamo compilations!
        net_eager.train()
        net_comp.train()
        for t_len in (4, 6, 8, 12):
            obs_seq, prior, dt = _make_random_obs_v2_seq(2, t_len, 10, 4, seed=870 + t_len, with_dv=True, with_zone=True)
            net_eager.zero_grad()
            net_comp.zero_grad()
            mu_e, ls_e, _ = net_eager.forward_sequence(obs_seq, prior, dt)
            mu_c, ls_c, _ = net_comp.forward_sequence(obs_seq, prior, dt)
            assert torch.equal(mu_e.detach(), mu_c.detach()), f"Train output mismatch at T={t_len}"
            assert torch.equal(ls_e.detach(), ls_c.detach()), f"Train log_std mismatch at T={t_len}"
            (mu_e.pow(2).mean() + ls_e.pow(2).mean()).backward()
            (mu_c.pow(2).mean() + ls_c.pow(2).mean()).backward()
            max_g = max(
                float((pe.grad - pc.grad).abs().max())
                for pe, pc in zip(net_eager.parameters(), net_comp.parameters())
                if pe.grad is not None and pc.grad is not None
            )
            assert max_g == 0.0, f"Train grad mismatch at T={t_len}: {max_g:.3e}"

        frames_after_train = int(torch._dynamo.utils.counters["frames"].get("total", 0))
        assert frames_after_train == 0, (
            f"Expected 0 Dynamo frames compiled during training with inference_only=True, got {frames_after_train}"
        )

        # 3. Switch to eval() + no_grad() -> compiled fns DO execute with 0 graph breaks & exact parity
        net_eager.eval()
        net_comp.eval()
        with torch.no_grad():
            for c, m in ((10, 4), (16, 6)):
                obs_seq, prior, dt = _make_random_obs_v2_seq(2, 8, c, m, seed=880 + c, with_dv=True, with_zone=True)
                mu_e, ls_e, _ = net_eager.forward_sequence(obs_seq, prior, dt)
                mu_c, ls_c, _ = net_comp.forward_sequence(obs_seq, prior, dt)
                assert float((mu_e - mu_c).abs().max()) < 1e-5
                assert float((ls_e - ls_c).abs().max()) < 1e-5

                ste, stc = None, None
                for ti in range(5):
                    obs_t = slice_obs_v2_step(obs_seq, ti)
                    ae, _, ste = net_eager.step_act(obs_t, prior, dt, ste)
                    ac, _, stc = net_comp.step_act(obs_t, prior, dt, stc)
                    assert float((ae - ac).abs().max()) < 1e-5

        frames_after_eval = int(torch._dynamo.utils.counters["frames"].get("total", 0))
        graph_breaks = dict(torch._dynamo.utils.counters["graph_break"])
        assert frames_after_eval > 0, "Expected compiled frames to execute under eval()+no_grad()"
        assert len(graph_breaks) == 0, f"Unexpected graph breaks under eval()+no_grad(): {graph_breaks}"

        # 4. export_deploy_state_dict has ZERO _orig_mod keys
        sd = export_deploy_state_dict(net_comp)
        assert all("_orig_mod" not in k for k in sd)
        assert set(sd.keys()) == set(net_eager.state_dict().keys())

        # 5. Explicit inference_only=False compiles & matches in training mode too (without grad_ckpt)
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        cfg_nockpt = M5Config(
            size="tiny",
            refresh=4,
            window=16,
            patch=4,
            use_temporal_transformer=True,
            grad_ckpt=False,
            **mode_kw,
        )
        net_e2 = M5Policy(cfg_nockpt).train()
        net_c2 = copy.deepcopy(net_e2).train().compile_modules(
            mode="default", dynamic=True, backend="aot_eager", inference_only=False
        )
        assert net_c2._compile_inference_only is False
        obs_seq, prior, dt = _make_random_obs_v2_seq(2, 8, 8, 4, seed=890, with_dv=True, with_zone=True)
        mu_e2, ls_e2, _ = net_e2.forward_sequence(obs_seq, prior, dt)
        mu_c2, ls_c2, _ = net_c2.forward_sequence(obs_seq, prior, dt)
        assert float((mu_e2 - mu_c2).detach().abs().max()) < 1e-5
        assert float((ls_e2 - ls_c2).detach().abs().max()) < 1e-5
        (mu_e2.pow(2).mean() + ls_e2.pow(2).mean()).backward()
        (mu_c2.pow(2).mean() + ls_c2.pow(2).mean()).backward()
        max_g2 = max(
            float((pe.grad - pc.grad).abs().max())
            for pe, pc in zip(net_e2.parameters(), net_c2.parameters())
            if pe.grad is not None and pc.grad is not None
        )
        assert max_g2 < 1e-4
        assert int(torch._dynamo.utils.counters["frames"].get("total", 0)) > 0
        assert len(dict(torch._dynamo.utils.counters["graph_break"])) == 0
    finally:
        torch._dynamo.config.cache_size_limit = orig_limit


# ==============================================================================
# 3. Opt-In FP32 Fast Path in compute_public_write_auth_and_clip
# ==============================================================================
@pytest.mark.parametrize("use_wp", [False, True])
@pytest.mark.parametrize("unbatched", [False, True])
def test_compute_public_write_auth_and_clip_fp32_parity_edge_cases(
    use_wp: bool,
    unbatched: bool,
) -> None:
    """Verify use_fp64=False matches use_fp64=True to < 1e-6 on normalized [0, 1] bounds across all edge cases."""
    torch.manual_seed(1111 + int(use_wp) * 10 + int(unbatched))
    dev = torch.device("cpu")
    b = 1 if unbatched else 64
    m = 10

    # Construct rich stress-test normalized [0, 1] ports covering EVERY boundary / fault condition:
    #   col 0: normal interior port
    #   col 1: top boundary-parked (pos == hi)
    #   col 2: bottom boundary-parked (pos == lo)
    #   col 3: pinned (lo == hi)
    #   col 4: inverted bounds / conflict (lo > hi)
    #   col 5: rate-limited (slew = 0.25 * slew_nom)
    #   col 6: revoked write authority (mv_write_auth = 0)
    #   col 7: unconfirmed / in-flight busy (mv_issue_eligible = 0, write_window_open = 0)
    #   col 8: zero / sub-epsilon slew (division-by-zero guard!)
    #   col 9: already slightly outside [lo, hi] + limit conflict
    mv_lo = torch.full((b, m), 0.1, dtype=torch.float32)
    mv_hi = torch.full((b, m), 0.9, dtype=torch.float32)
    mv_pos = torch.empty((b, m), dtype=torch.float32).uniform_(0.15, 0.85)
    mv_slew_nom = torch.empty((b, m), dtype=torch.float32).uniform_(0.02, 0.20)
    mv_slew = mv_slew_nom.clone()
    mv_mask = torch.ones((b, m), dtype=torch.float32)
    mv_lim_conflict = torch.zeros((b, m), dtype=torch.float32)
    mv_write_auth = torch.ones((b, m), dtype=torch.float32)
    mv_issue_eligible = torch.ones((b, m), dtype=torch.float32)
    mv_write_window_open = torch.ones((b, m), dtype=torch.float32)

    # Edge-case assignments
    mv_pos[:, 1] = mv_hi[:, 1]                              # top boundary-parked
    mv_pos[:, 2] = mv_lo[:, 2]                              # bottom boundary-parked
    mv_hi[:, 3] = mv_lo[:, 3]                               # pinned (lo == hi)
    mv_pos[:, 3] = mv_lo[:, 3]
    mv_lo[:, 4] = 0.7                                       # inverted (lo > hi)
    mv_hi[:, 4] = 0.3
    mv_slew[:, 5] = 0.25 * mv_slew_nom[:, 5]                # rate-limited
    mv_write_auth[:, 6] = 0.0                               # revoked
    mv_issue_eligible[:, 7] = 0.0                           # unconfirmed / busy
    mv_write_window_open[:, 7] = 0.0
    mv_slew_nom[:, 8] = 0.0                                 # zero slew guard
    mv_slew[:, 8] = 0.0
    mv_pos[:, 9] = mv_hi[:, 9] + 0.05                       # outside upper rail
    if b > 1:
        mv_lim_conflict[0::2, 9] = 1.0                      # alternating limit conflict
        mv_mask[-1, -1] = 0.0                               # inactive padded MV
        # Also test near-rail positions (within 0.1 * slew of bounds)
        mv_pos[1::2, 0] = mv_hi[1::2, 0] - 0.17 * mv_slew_nom[1::2, 0]
        mv_pos[0::2, 0] = mv_lo[0::2, 0] + 0.23 * mv_slew_nom[0::2, 0]

    action = torch.empty((b, m), dtype=torch.float32).uniform_(-1.5, 1.5)
    action[0, 0] = float("nan")
    action[0, 1] = float("inf")
    action[0, 2] = float("-inf")

    def _maybe_sq(t: torch.Tensor) -> torch.Tensor:
        return t[0] if unbatched else t

    if use_wp:
        obs: dict[str, Any] = {
            "mv_write_point_pos": _maybe_sq(mv_pos),
            "mv_write_point_lo": _maybe_sq(mv_lo),
            "mv_write_point_hi": _maybe_sq(mv_hi),
            "mv_write_point_slew": _maybe_sq(mv_slew),
            "mv_write_point_slew_nom": _maybe_sq(mv_slew_nom),
            "mv_mask": _maybe_sq(mv_mask),
            "mv_lim_conflict": _maybe_sq(mv_lim_conflict),
            "mv_write_auth": _maybe_sq(mv_write_auth),
            "mv_issue_eligible": _maybe_sq(mv_issue_eligible),
            "mv_write_window_open": _maybe_sq(mv_write_window_open),
        }
    else:
        obs = {
            "mv_pos": _maybe_sq(mv_pos),
            "mv_lo": _maybe_sq(mv_lo),
            "mv_hi": _maybe_sq(mv_hi),
            "mv_slew": _maybe_sq(mv_slew),
            "mv_slew_nom": _maybe_sq(mv_slew_nom),
            "mv_mask": _maybe_sq(mv_mask),
            "mv_lim_conflict": _maybe_sq(mv_lim_conflict),
            "mv_write_auth": _maybe_sq(mv_write_auth),
            "mv_write_window_open": _maybe_sq(mv_write_window_open),
        }

    act_in = action if not unbatched else action
    auth_64, clip_64 = compute_public_write_auth_and_clip(
        obs, act_in, device=dev, unbatched=unbatched, use_fp64=True
    )
    auth_32, clip_32 = compute_public_write_auth_and_clip(
        obs, act_in, device=dev, unbatched=unbatched, use_fp64=False
    )

    assert torch.equal(auth_64, auth_32), "write_auth_mask mismatch between FP64 and FP32!"
    assert torch.isfinite(clip_32).all() and torch.isfinite(clip_64).all()
    assert clip_32.dtype == act_in.dtype
    max_diff = float((clip_64 - clip_32).abs().max().item())
    assert max_diff < 1e-6, f"use_wp={use_wp} unbatched={unbatched}: FP32 vs FP64 max_diff={max_diff:.3e} >= 1e-6"

    # Explicit edge-case assertions
    assert not bool(auth_32[:, 3].any())  # pinned
    assert not bool(auth_32[:, 4].any())  # inverted
    assert not bool(auth_32[:, 6].any())  # revoked
    assert not bool(auth_32[:, 7].any())  # unconfirmed / closed window
    assert not bool(auth_32[:, 8].any())  # zero slew
    assert float(clip_32[:, 8].abs().max()) == 0.0
    # Top boundary-parked must NEVER emit positive push-out!
    assert float(clip_32[:, 1].max()) <= 0.0
    # Bottom boundary-parked must NEVER emit negative push-out!
    assert float(clip_32[:, 2].min()) >= 0.0
    # Rate-limited port bounded by 0.25
    assert float(clip_32[:, 5].abs().max()) <= 0.25 + 1e-6


def test_compute_public_write_auth_and_clip_fp32_on_hflash_wired_normalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify FP32 fast path matches FP64 to < 1e-6 on live hflash normalized & wired work-order rollouts + zero CPU sync."""
    wo = compile_work_order(
        PR.build(8, seed=1234, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True),
        WorkOrderRecipe(
            wiring_modes=("mixed_direct_sp",),
            period_ticks_choices=(1, 2),
            delay_ticks_choices=(0, 1),
            in_flight_policies=("ordered_pipelined",),
            auth_event_prob=0.5,
            plan_steps=24,
        ),
        seed=1234,
    )
    batch = wo.batch
    sim_st = wo.initial_state.clone()
    dev = torch.device("cpu")

    def _forbid(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Forbidden CPU sync inside compute_public_write_auth_and_clip!")

    max_diff_all = 0.0
    torch.manual_seed(1235)
    for k in range(16):
        obs = observe(batch, sim_st, k, units="normalized")
        a_raw = torch.empty(tuple(obs["mv_pos"].shape), dtype=torch.float32).uniform_(-1.2, 1.2)
        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "item", _forbid)
            mp.setattr(torch.Tensor, "cpu", _forbid)
            mp.setattr(torch.Tensor, "tolist", _forbid)
            mp.setattr(torch.Tensor, "nonzero", _forbid)
            auth_64, clip_64 = compute_public_write_auth_and_clip(
                obs, a_raw, device=dev, unbatched=False, use_fp64=True
            )
            auth_32, clip_32 = compute_public_write_auth_and_clip(
                obs, a_raw, device=dev, unbatched=False, use_fp64=False
            )
        assert torch.equal(auth_64, auth_32), f"Wired normalized tick {k}: auth mask mismatch!"
        diff_k = float((clip_64 - clip_32).abs().max().item())
        max_diff_all = max(max_diff_all, diff_k)
        assert diff_k < 1e-6, f"Wired normalized tick {k}: max_diff={diff_k:.3e} >= 1e-6"
        sim_st, _ = step(batch, sim_st, clip_64, k, calm=True, unpermute=True)
    assert max_diff_all < 1e-6


# ==============================================================================
# 4. Chunked Zero-Bloat Basis/Lag Pooling & Slow-Context Edge Init (`48x20` VRAM Fix)
# ==============================================================================
class _PeakTensorByteTracker(TorchDispatchMode):
    """Track largest single non-view tensor allocation and total materialized bytes."""

    _VIEW_OPS = (
        "view",
        "permute",
        "transpose",
        "unsqueeze",
        "squeeze",
        "expand",
        "slice",
        "alias",
        "reshape",
        "select",
        "detach",
    )

    def __init__(self) -> None:
        super().__init__()
        self.max_tensor_bytes: int = 0
        self.max_tensor_op: str = ""
        self.total_bytes: int = 0

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        out = func(*args, **(kwargs or {}))
        name = str(func)
        if not any(tok in name for tok in self._VIEW_OPS):
            tensors = [out] if isinstance(out, torch.Tensor) else (list(out) if isinstance(out, (tuple, list)) else [])
            for t in tensors:
                if isinstance(t, torch.Tensor):
                    nb = int(t.numel() * t.element_size())
                    self.total_bytes += nb
                    if nb > self.max_tensor_bytes:
                        self.max_tensor_bytes = nb
                        self.max_tensor_op = f"{name}{tuple(t.shape)}"
        return out


def _naive_learned_basis_pool_ref(mod: LearnedBasisPoolEncoder, pair_summary: torch.Tensor) -> torch.Tensor:
    """Original unchunked 5D reference implementation of `LearnedBasisPoolEncoder.forward`."""
    b, c, m, _ = pair_summary.shape
    per_k = pair_summary.reshape(b, c, m, 2, mod.k_mem).transpose(-2, -1)
    x_in = torch.cat((per_k, per_k.abs()), dim=-1)
    h = mod.basis_mlp(x_in).float() + mod.basis_pos.float()
    logits = temporal_v5._linear_fp32(mod.basis_att, h)
    w = torch.softmax(logits, dim=-2)
    v = mod.basis_val(h).float().view(b, c, m, mod.k_mem, mod.heads, mod.dh)
    return (v * w.unsqueeze(-1)).sum(dim=3).reshape(b, c, m, mod.d_edge)


def _naive_lag_pool_ref(mod: LagPoolEncoder, bin_stats: torch.Tensor) -> torch.Tensor:
    """Original unchunked 5D reference implementation of `LagPoolEncoder.forward`."""
    b, c, m, l_bins, _ = bin_stats.shape
    x_in = torch.cat((bin_stats, bin_stats[..., :8].abs()), dim=-1)
    h = mod.bin_mlp(x_in).float() + mod.lag_pos.float()
    logits = core_v5._linear_fp32(mod.bin_att, h)
    w = torch.softmax(logits, dim=-2)
    v = mod.bin_val(h).float().view(b, c, m, l_bins, mod.heads, mod.dh)
    return (v * w.unsqueeze(-1)).sum(dim=3).reshape(b, c, m, mod.d_edge)


def test_learned_basis_pool_and_lag_pool_chunked_parity_and_vram_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove exact forward+backward parity (<= 1e-5) & 5D VRAM cut on real `n_edges > 65536` (`48x20`)."""
    # 1. LearnedBasisPoolEncoder on REAL 48x20 with b*c*m = 70*48*20 = 67,200 > 65,536 (3 chunks: 32768, 32768, 1664!)
    torch.manual_seed(48201)
    b_lg, c_lg, m_lg, d_e = 70, 48, 20, 32
    assert b_lg * c_lg * m_lg > 65_536
    enc_ref = LearnedBasisPoolEncoder(d_edge=d_e).train()
    enc_opt = copy.deepcopy(enc_ref).train()
    ps_raw = torch.randn(b_lg, c_lg, m_lg, LEARNED_PAIR_SUMMARY_DIM)

    # 1A. Inference (no_grad preallocated chunk path) parity + peak allocation reduction + zero CPU sync
    def _forbid(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Forbidden CPU sync inside chunked pool encoder!")

    with torch.no_grad():
        with _PeakTensorByteTracker() as tr_naive:
            y_naive = _naive_learned_basis_pool_ref(enc_ref, ps_raw)
        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "item", _forbid)
            mp.setattr(torch.Tensor, "cpu", _forbid)
            mp.setattr(torch.Tensor, "tolist", _forbid)
            mp.setattr(torch.Tensor, "nonzero", _forbid)
            with _PeakTensorByteTracker() as tr_opt:
                y_opt = enc_opt(ps_raw)

    fwd_diff_lb = float((y_naive - y_opt).abs().max().item())
    assert fwd_diff_lb <= 1e-5, f"LearnedBasisPoolEncoder 48x20 b=70 fwd diff={fwd_diff_lb:.3e}"
    # Naive peak holds (67200, 16, 32) = 137.6 MB per tensor (x3 = 413 MB); chunked peak <= (32768, 16, 32) = 67.1 MB
    assert tr_opt.max_tensor_bytes * 2 <= tr_naive.max_tensor_bytes, (
        f"Expected >=2x peak tensor cut at b=70 (67200 edges), got naive={tr_naive.max_tensor_bytes / 1e6:.1f} MB "
        f"({tr_naive.max_tensor_op}) vs opt={tr_opt.max_tensor_bytes / 1e6:.1f} MB ({tr_opt.max_tensor_op})"
    )
    # Eliminating 5D `v` + `v*w` (while `basis_mlp` total bytes stay spread sequentially across chunks)
    # cuts total materialized bytes by ~1.32x and cuts peak single-tensor size by >= 2x at b=70 (>33x at b=1152)!
    assert tr_opt.total_bytes * 1.25 <= tr_naive.total_bytes, (
        f"Expected total alloc reduction from eliminating v & v*w: naive={tr_naive.total_bytes / 1e6:.1f} MB "
        f"vs opt={tr_opt.total_bytes / 1e6:.1f} MB"
    )

    # 1B. Autograd backward parity on non-contiguous sliced input + prime chunk size AND real > 65536 edges
    ps1 = ps_raw.clone().requires_grad_(True)
    ps2 = ps_raw.clone().requires_grad_(True)
    y1 = _naive_learned_basis_pool_ref(enc_ref, ps1)
    y2 = enc_opt(ps2)
    assert float((y1 - y2).detach().abs().max().item()) <= 1e-5
    y1.pow(2).mean().backward()
    y2.pow(2).mean().backward()
    assert ps1.grad is not None and ps2.grad is not None
    assert float((ps1.grad - ps2.grad).abs().max().item()) <= 1e-5
    for (nm, p1), (_, p2) in zip(enc_ref.named_parameters(), enc_opt.named_parameters()):
        assert p1.grad is not None and p2.grad is not None
        g_diff = float((p1.grad - p2.grad).abs().max().item())
        assert g_diff <= 1e-5, f"LearnedBasisPoolEncoder grad diff on {nm}: {g_diff:.3e}"

    # Non-contiguous slice + prime chunk threshold (tests .reshape() safety)
    enc_ref.zero_grad(set_to_none=True)
    enc_opt.zero_grad(set_to_none=True)
    ps_nc_base = torch.randn(3, 14, 7, LEARNED_PAIR_SUMMARY_DIM)
    ps_nc1 = ps_nc_base[:, 2:11, 1:6].clone().requires_grad_(True)
    ps_nc2 = ps_nc_base.clone().requires_grad_(True)
    with monkeypatch.context() as mp:
        mp.setattr(temporal_v5, "_EDGE_POOL_CHUNK_EDGES", 37)
        y_nc1 = _naive_learned_basis_pool_ref(enc_ref, ps_nc1)
        y_nc2 = enc_opt(ps_nc2[:, 2:11, 1:6])
        y_nc1.pow(2).mean().backward()
        y_nc2.pow(2).mean().backward()
    assert float((y_nc1 - y_nc2).detach().abs().max().item()) <= 1e-5
    assert ps_nc1.grad is not None and ps_nc2.grad is not None
    assert float((ps_nc1.grad - ps_nc2.grad[:, 2:11, 1:6]).abs().max().item()) <= 1e-5

    # 2. LagPoolEncoder on REAL 48x20 with b*c*m = 70*48*20 = 67,200 > 65,536
    torch.manual_seed(48202)
    lag_ref = LagPoolEncoder(d_edge=d_e).train()
    lag_opt = copy.deepcopy(lag_ref).train()
    bs_raw = torch.randn(b_lg, c_lg, m_lg, N_LAG_BINS, LagPoolEncoder.BIN_FEAT_DIM)

    with torch.no_grad():
        with _PeakTensorByteTracker() as tr_lag_naive:
            yl_naive = _naive_lag_pool_ref(lag_ref, bs_raw)
        with _PeakTensorByteTracker() as tr_lag_opt:
            yl_opt = lag_opt(bs_raw)

    fwd_diff_lag = float((yl_naive - yl_opt).abs().max().item())
    assert fwd_diff_lag <= 1e-5, f"LagPoolEncoder 48x20 b=70 fwd diff={fwd_diff_lag:.3e}"
    assert tr_lag_opt.max_tensor_bytes * 2 <= tr_lag_naive.max_tensor_bytes, (
        f"Expected >=2x peak tensor cut in LagPoolEncoder at b=70, got "
        f"naive={tr_lag_naive.max_tensor_bytes / 1e6:.1f} MB vs opt={tr_lag_opt.max_tensor_bytes / 1e6:.1f} MB"
    )

    # Autograd backward parity on LagPoolEncoder at real > 65536 edges AND non-contiguous slice
    bs1 = bs_raw.clone().requires_grad_(True)
    bs2 = bs_raw.clone().requires_grad_(True)
    yl1 = _naive_lag_pool_ref(lag_ref, bs1)
    yl2 = lag_opt(bs2)
    assert float((yl1 - yl2).detach().abs().max().item()) <= 1e-5
    yl1.pow(2).mean().backward()
    yl2.pow(2).mean().backward()
    assert bs1.grad is not None and bs2.grad is not None
    assert float((bs1.grad - bs2.grad).abs().max().item()) <= 1e-5
    for (nm, p1), (_, p2) in zip(lag_ref.named_parameters(), lag_opt.named_parameters()):
        assert p1.grad is not None and p2.grad is not None
        g_diff = float((p1.grad - p2.grad).abs().max().item())
        assert g_diff <= 1e-5, f"LagPoolEncoder grad diff on {nm}: {g_diff:.3e}"

    lag_ref.zero_grad(set_to_none=True)
    lag_opt.zero_grad(set_to_none=True)
    bs_nc = torch.randn(3, 14, 7, N_LAG_BINS, LagPoolEncoder.BIN_FEAT_DIM)
    with monkeypatch.context() as mp:
        mp.setattr(core_v5, "_EDGE_POOL_CHUNK_EDGES", 37)
        with torch.no_grad():
            assert float((_naive_lag_pool_ref(lag_ref, bs_nc[:, 1:10]) - lag_opt(bs_nc[:, 1:10])).abs().max().item()) <= 1e-5


@pytest.mark.parametrize("pair_mem_mode", ["learned_gated", "fixed_stats"])
@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_slow_context_chunked_edge_init_large_bcm_parity_and_vram_cut(
    pair_mem_mode: str,
    grad_ckpt: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove `_compute_slow_context_impl` forward+backward parity (<= 1e-5) & VRAM cut at `b*c*m > 65536` (`48x20`)."""
    c, m = 48, 20
    ps_dim = LEARNED_PAIR_SUMMARY_DIM if pair_mem_mode == "learned_gated" else _PAIR_STAT_DIM

    # 1. REAL b*c*m > 65,536 (b=70, c=48, m=20 -> 67,200 edges, b_step=34 -> 3 chunks: 34, 34, 2)
    if not grad_ckpt:
        torch.manual_seed(48210 + int(pair_mem_mode == "fixed_stats"))
        cfg_lg = M5Config(
            size="tiny",
            refresh=8,
            window=16,
            patch=4,
            use_temporal_transformer=False,
            pair_mem_mode=pair_mem_mode,
        )
        pol_lg = M5Policy(cfg_lg).eval()
        b_lg = 70
        assert b_lg * c * m > core_v5._EDGE_INIT_MAX_EDGES

        h_cv = torch.randn(b_lg, c, pol_lg.d_ch)
        h_mv = torch.randn(b_lg, m, pol_lg.d_ch)
        ps = torch.randn(b_lg, c, m, ps_dim)
        gr = torch.randn(b_lg, m, m, 6)
        pr = torch.zeros(b_lg, c, m, F_PRIOR_V2)
        pr[..., 0] = 1.0
        dt = torch.ones(b_lg)
        cm = torch.ones(b_lg, c)
        mm = torch.ones(b_lg, m)
        cm[1::3, -3:] = 0.0
        mm[2::3, -2:] = 0.0

        with torch.no_grad():
            with monkeypatch.context() as mp:
                mp.setattr(core_v5, "_EDGE_INIT_MAX_EDGES", 10_000_000)
                mp.setattr(core_v5, "_EDGE_POOL_CHUNK_EDGES", 10_000_000)
                mp.setattr(temporal_v5, "_EDGE_POOL_CHUNK_EDGES", 10_000_000)
                with _PeakTensorByteTracker() as tr_unchk:
                    e_ref, cc_ref, cm_ref = pol_lg._compute_slow_context_impl(
                        h_cv, h_mv, ps, gr, pr, dt, cm, mm, None
                    )
            with _PeakTensorByteTracker() as tr_chk:
                e_chk, cc_chk, cm_chk = pol_lg._compute_slow_context_impl(
                    h_cv, h_mv, ps, gr, pr, dt, cm, mm, None
                )

        diff_e = float((e_ref - e_chk).abs().max().item())
        assert diff_e <= 1e-5, f"slow_context {pair_mem_mode} 48x20 b=70 e diff={diff_e:.3e}"
        assert torch.equal(cc_ref, cc_chk) and torch.equal(cm_ref, cm_chk)
        # Chunking cuts the giant edge_mlp torch.cat((ec,em,el,ep,eg,pr)) & 5D pool tensors by >= 2x even at b=70!
        assert tr_chk.max_tensor_bytes * 1.9 <= tr_unchk.max_tensor_bytes, (
            f"Expected >=1.9x peak tensor cut in slow_context ({pair_mem_mode}) at b=70, got "
            f"unchk={tr_unchk.max_tensor_bytes / 1e6:.1f} MB ({tr_unchk.max_tensor_op}) vs "
            f"chk={tr_chk.max_tensor_bytes / 1e6:.1f} MB ({tr_chk.max_tensor_op})"
        )

    # 2. Full forward + backward gradient parity (both grad_ckpt=False and grad_ckpt=True) on 48x20 with Temporal+Spatial Transformer!
    torch.manual_seed(48220 + int(pair_mem_mode == "fixed_stats") * 10 + int(grad_ckpt))
    cfg = M5Config(
        size="tiny",
        refresh=4,
        window=16,
        patch=4,
        use_temporal_transformer=True,
        pair_mem_mode=pair_mem_mode,
        grad_ckpt=grad_ckpt,
    )
    pol_ref = M5Policy(cfg).train()
    pol_chk = copy.deepcopy(pol_ref).train()

    b_tr = 5  # b*c*m = 4800; chunk threshold 2048 -> b_step = 2 -> 3 chunks (2, 2, 1)
    h_cv_0 = torch.randn(b_tr, c, pol_ref.d_ch)
    h_mv_0 = torch.randn(b_tr, m, pol_ref.d_ch)
    ps_0 = torch.randn(b_tr, c, m, ps_dim)
    gr_0 = torch.randn(b_tr, m, m, 6)
    pr_0 = torch.zeros(b_tr, c, m, F_PRIOR_V2)
    pr_0[..., 0] = 1.0
    dt_0 = torch.ones(b_tr)
    cm_0 = torch.ones(b_tr, c)
    mm_0 = torch.ones(b_tr, m)
    cm_0[1::2, -2:] = 0.0
    mm_0[1::2, -1:] = 0.0
    hw_0 = torch.randn(b_tr, c + m, cfg.window, core_v5._HIST_TOKEN_DIM)

    hc1, hm1, ps1, gr1 = (t.clone().requires_grad_(True) for t in (h_cv_0, h_mv_0, ps_0, gr_0))
    hc2, hm2, ps2, gr2 = (t.clone().requires_grad_(True) for t in (h_cv_0, h_mv_0, ps_0, gr_0))

    with monkeypatch.context() as mp:
        mp.setattr(core_v5, "_EDGE_INIT_MAX_EDGES", 10_000_000)
        mp.setattr(core_v5, "_EDGE_POOL_CHUNK_EDGES", 10_000_000)
        mp.setattr(temporal_v5, "_EDGE_POOL_CHUNK_EDGES", 10_000_000)
        e1, cc1, cm1 = pol_ref._compute_slow_context_impl(hc1, hm1, ps1, gr1, pr_0, dt_0, cm_0, mm_0, hw_0)
        (e1.pow(2).mean() + cc1.pow(2).mean() + cm1.pow(2).mean()).backward()

    with monkeypatch.context() as mp:
        mp.setattr(core_v5, "_EDGE_INIT_MAX_EDGES", 2048)
        mp.setattr(core_v5, "_EDGE_INIT_CHUNK_EDGES", 2048)
        mp.setattr(core_v5, "_EDGE_POOL_CHUNK_EDGES", 2048)
        mp.setattr(temporal_v5, "_EDGE_POOL_CHUNK_EDGES", 2048)
        e2, cc2, cm2 = pol_chk._compute_slow_context_impl(hc2, hm2, ps2, gr2, pr_0, dt_0, cm_0, mm_0, hw_0)
        (e2.pow(2).mean() + cc2.pow(2).mean() + cm2.pow(2).mean()).backward()

    assert float((e1 - e2).detach().abs().max().item()) <= 1e-5
    assert float((cc1 - cc2).detach().abs().max().item()) <= 1e-5
    assert float((cm1 - cm2).detach().abs().max().item()) <= 1e-5
    for nm_in, g1, g2 in (
        ("h_cv", hc1.grad, hc2.grad),
        ("h_mv", hm1.grad, hm2.grad),
        ("pair_stats", ps1.grad, ps2.grad),
        ("gram_raw", gr1.grad, gr2.grad),
    ):
        assert g1 is not None and g2 is not None
        assert float((g1 - g2).abs().max().item()) <= 1e-5, f"Input grad diff on {nm_in}"
    for (nm, p1), (_, p2) in zip(pol_ref.named_parameters(), pol_chk.named_parameters()):
        if p1.grad is not None:
            assert p2.grad is not None, f"Missing grad on {nm}"
            gd = float((p1.grad - p2.grad).abs().max().item())
            assert gd <= 1e-5, f"slow_context grad diff on {nm} ({pair_mem_mode}, grad_ckpt={grad_ckpt}): {gd:.3e}"


@pytest.mark.parametrize(
    "mode_kw",
    [
        dict(temporal_mode="gated_linear", pair_mem_mode="learned_gated"),
        dict(temporal_mode="gru_ms", pair_mem_mode="fixed_stats"),
    ],
)
def test_m5_policy_48x20_forward_backward_compile_and_export(
    tmp_path: Path,
    mode_kw: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full `M5Policy` forward+backward parity at `48x20`, chunked `compile_modules`, and deploy export."""
    torch.manual_seed(48230 + int(mode_kw["pair_mem_mode"] == "fixed_stats"))
    c, m = 48, 20
    cfg = M5Config(
        size="tiny",
        refresh=4,
        window=16,
        patch=4,
        use_temporal_transformer=True,
        **mode_kw,
    )
    pol_ref = M5Policy(cfg).train()
    pol_chk = copy.deepcopy(pol_ref).train()

    # 1. Full M5Policy forward_sequence + backward parity at 48x20 with chunked edge init active
    obs_seq, prior, dt = _make_random_obs_v2_seq(2, 8, c, m, seed=48232, with_dv=True, with_zone=True)
    obs_seq.cv_mask[1, :, -3:] = 0.0
    obs_seq.mv_mask[1, :, -2:] = 0.0

    with monkeypatch.context() as mp:
        mp.setattr(core_v5, "_EDGE_INIT_MAX_EDGES", 10_000_000)
        mp.setattr(core_v5, "_EDGE_POOL_CHUNK_EDGES", 10_000_000)
        mp.setattr(temporal_v5, "_EDGE_POOL_CHUNK_EDGES", 10_000_000)
        mu1, ls1, st1 = pol_ref.forward_sequence(obs_seq, prior, dt)
        (mu1.pow(2).mean() + ls1.pow(2).mean()).backward()

    # B*R = 2*2 = 4 refresh batches -> 4*960 = 3840 edges > 2048 -> b_step = 2 -> 2 chunks
    with monkeypatch.context() as mp:
        mp.setattr(core_v5, "_EDGE_INIT_MAX_EDGES", 2048)
        mp.setattr(core_v5, "_EDGE_INIT_CHUNK_EDGES", 2048)
        mp.setattr(core_v5, "_EDGE_POOL_CHUNK_EDGES", 2048)
        mp.setattr(temporal_v5, "_EDGE_POOL_CHUNK_EDGES", 2048)
        mu2, ls2, st2 = pol_chk.forward_sequence(obs_seq, prior, dt)
        (mu2.pow(2).mean() + ls2.pow(2).mean()).backward()

    assert float((mu1 - mu2).detach().abs().max().item()) <= 1e-5
    assert float((ls1 - ls2).detach().abs().max().item()) <= 1e-5
    assert float((st1.cached_edge - st2.cached_edge).detach().abs().max().item()) <= 1e-5
    for (nm, p1), (_, p2) in zip(pol_ref.named_parameters(), pol_chk.named_parameters()):
        if p1.grad is not None:
            assert p2.grad is not None, f"Missing grad on {nm}"
            gd = float((p1.grad - p2.grad).abs().max().item())
            assert gd <= 1e-5, f"M5Policy 48x20 grad diff on {nm}: {gd:.3e}"

    # 2. compile_modules(dynamic=True) + chunked outer batch slicing at 48x20 (ZERO graph breaks, NO recompile storm!)
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()

    pol_eval = copy.deepcopy(pol_ref).eval()
    pol_comp = copy.deepcopy(pol_ref).eval()
    pol_comp.compile_modules(mode="default", dynamic=True, backend="aot_eager")

    with monkeypatch.context() as mp:
        mp.setattr(core_v5, "_EDGE_INIT_MAX_EDGES", 2048)
        mp.setattr(core_v5, "_EDGE_INIT_CHUNK_EDGES", 2048)
        with torch.no_grad():
            # Varying large batch sizes (b=4, b=6, b=8 -> 3840, 5760, 7680 > 2048; b_step=2) must all
            # reuse the SAME compiled dynamic slow_context graph with ZERO graph breaks!
            for b_var in (4, 6, 8):
                obs_v, pr_v, dt_v = _make_random_obs_v2_seq(b_var, 4, c, m, seed=48240 + b_var, with_dv=True)
                obs_0 = slice_obs_v2_step(obs_v, 0)
                mu_e, ls_e, st_e = pol_eval.step_act(obs_0, pr_v, dt_v, None, lazy_hist_ring=True)
                mu_c, ls_c, st_c = pol_comp.step_act(obs_0, pr_v, dt_v, None, lazy_hist_ring=True)
                assert float((mu_e - mu_c).abs().max().item()) <= 1e-5
                assert float((ls_e - ls_c).abs().max().item()) <= 1e-5
                assert float((st_e.cached_edge - st_c.cached_edge).abs().max().item()) <= 1e-5

    graph_breaks = dict(torch._dynamo.utils.counters["graph_break"])
    frames_total = int(torch._dynamo.utils.counters["frames"].get("total", 0))
    assert len(graph_breaks) == 0, f"Unexpected graph breaks in compiled chunked 48x20: {graph_breaks}"
    assert frames_total <= 12, f"Unexpected recompilation storm across b=4,6,8: frames={frames_total}"

    # 3. export_deploy_state_dict + validate_deploy_state_dict + fresh load parity
    clean_sd = export_deploy_state_dict(pol_comp)
    val_sd = validate_deploy_state_dict(pol_comp.state_dict())
    assert all("_orig_mod" not in k for k in clean_sd)
    assert all("_orig_mod" not in k for k in val_sd)
    assert set(clean_sd.keys()) == set(pol_ref.state_dict().keys())

    ckpt_path = export_deploy_actor_checkpoint(pol_comp, tmp_path / f"m5_48x20_{mode_kw['pair_mem_mode']}.pt")
    pol_loaded, _meta = load_m5_deploy_checkpoint(ckpt_path, device="cpu")
    with torch.no_grad():
        mu_l, ls_l, _ = pol_loaded.forward_sequence(obs_seq, prior, dt)
        mu_r, ls_r, _ = pol_eval.forward_sequence(obs_seq, prior, dt)
    assert float((mu_l - mu_r).abs().max().item()) == 0.0
    assert float((ls_l - ls_r).abs().max().item()) == 0.0
