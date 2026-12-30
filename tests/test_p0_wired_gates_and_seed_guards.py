"""Regression tests for P0 HFlash wired Gate 4/5 conformance, blind-audit seed isolation,
HflashLinearArena seed-band lower bound, dev_diag_720 batch_sha256 check, and dev_v2 stitch check."""
from __future__ import annotations

import warnings

import pytest
import torch

import hflash
from aio.bench_v2 import WIRED_V2_STEPS, build_wired_cascade_12x5_batch, load_bench_v2_refs
from aio.blind_audit import (
    BENCH_V2_SEED_RANGE,
    BLIND_AUDIT_SEED_BASE,
    M4_DEV_SEED_RANGE,
    M4_EVAL_SEED_RANGE,
    PURE_DEV_SEED_RANGE,
    TRAIN_SEED_MAX,
    TRAIN_SEED_MIN,
    assert_fresh_audit_seed,
    derive_blind_mimo_seed,
    derive_external_scipy_seed,
)
from aio.m4.arena import M4_DEV_SEED_BASE, M4_EVAL_SEED_BASE, M4_TRAIN_SEED_MAX, M4_TRAIN_SEED_MIN
from aio.m4.core import M4Config
from aio.m4.dev_diag_720 import (
    build_dev_diag_batch,
    evaluate_suite_720,
    load_dev_bench_refs,
    run_sliced_rollout,
    score_dev_report_0_100,
)
from aio.m4.dev_v2 import STITCH_COMPANION_SEED, _rollout_stitch_pair
from aio.m4.hflash_arena import (
    HFLASH_LINEAR_TRAIN_SEED_MAX,
    HFLASH_LINEAR_TRAIN_SEED_MIN,
    HFLASH_TRAIN_MECH_PLANTS,
    HflashLinearArena,
    build_hflash_catalog_manifest,
    verify_training_catalog_coverage,
)
from aio.m4.independence import build_default_release_independence_inventories
from hflash.bench.audit import _build_audit_wired_batch, conform
from hflash.bench.runner import PublicRunner
from hflash.control.baselines import Hold
from hflash.control.oracle import compute_batch_sha256
from hflash.core.step import observe, reset, step
from hflash.core.types import L_FAIL
from hflash.envs.single_env import SinglePlantEnv
from hflash.envs.vec_env import VecEnv
from hflash.wiring import SETTLE_REJECTED_NONFINITE, ChannelWiringSpec, compile_wiring_recipe, step_wired


# ==============================================================================
# H1: Wired Gate 4 (Over-Limit Action Clamping) & Gate 5 (Direct NaN/Inf Latch)
# ==============================================================================
def test_h1_wired_gate4_overlimit_equals_clipped_on_dev_wired_normal() -> None:
    """a = +/-7.0 vs a = +/-1.0 on dev-wired-normal-12x5 MUST produce exact 0.00e+00 diff
    across direct step(), PublicRunner, dev_diag_720, SinglePlantEnv, and VecEnv."""
    b = build_dev_diag_batch("dev-wired-normal-12x5", n_units=4, steps=120, device="cpu")

    # 1. Direct hflash.step() over 10 ticks (both +7.0 vs +1.0 and -7.0 vs -1.0)
    for sign in (1.0, -1.0):
        st_1 = reset(b, calm=True)
        st_7 = reset(b, calm=True)
        a_1 = torch.full((b.n, b.nmv), sign * 1.0, dtype=b.dtype)
        a_7 = torch.full((b.n, b.nmv), sign * 7.0, dtype=b.dtype)
        for k in range(10):
            st_1, out_1 = step(b, st_1, a_1, k, calm=True)
            st_7, out_7 = step(b, st_7, a_7, k, calm=True)
            assert st_1.wiring_state is not None and st_7.wiring_state is not None
            assert float((st_1.wiring_state.effective_sp - st_7.wiring_state.effective_sp).abs().max().item()) == 0.0
            assert float((st_1.wiring_state.drive_cmd - st_7.wiring_state.drive_cmd).abs().max().item()) == 0.0
            assert float((st_1.u - st_7.u).abs().max().item()) == 0.0
            assert float((out_1.loss - out_7.loss).abs().max().item()) == 0.0

    # 2. PublicRunner 120-step rollout
    class _ConstCtl:
        PRIVILEGED = False

        def __init__(self, val: float):
            self.val = val

        def reset(self, spec):
            pass

        def act(self, obs):
            return torch.full_like(obs["mv_pos"], self.val)

    res_1 = PublicRunner(calm=True).run([b], _ConstCtl(1.0), steps=120)
    res_7 = PublicRunner(calm=True).run([b], _ConstCtl(7.0), steps=120)
    assert float((res_1.unit_losses - res_7.unit_losses).abs().max().item()) == 0.0

    # 3. dev_diag_720 run_sliced_rollout 120-step rollout
    diag_1 = run_sliced_rollout(b, _ConstCtl(1.0), steps=120, calm=True)
    diag_7 = run_sliced_rollout(b, _ConstCtl(7.0), steps=120, calm=True)
    loss_1 = diag_1["windows"][diag_1["full_window_label"]]["mean_scored_loss"]
    loss_7 = diag_7["windows"][diag_7["full_window_label"]]["mean_scored_loss"]
    assert abs(float(loss_1) - float(loss_7)) == 0.0
    for u1, u7 in zip(diag_1["units"], diag_7["units"]):
        assert u1["windows"][diag_1["full_window_label"]]["scored_loss"] == u7["windows"][diag_7["full_window_label"]]["scored_loss"]

    # 4. SinglePlantEnv & VecEnv on wired batch
    b_single = b.select_units([0])
    e1 = SinglePlantEnv(b_single, horizon=12, calm=True, tensors=True)
    e7 = SinglePlantEnv(b_single, horizon=12, calm=True, tensors=True)
    e1.reset()
    e7.reset()
    for _ in range(8):
        _, r1, t1, _, i1 = e1.step(torch.full((b_single.nmv,), 1.0, dtype=b_single.dtype))
        _, r7, t7, _, i7 = e7.step(torch.full((b_single.nmv,), 7.0, dtype=b_single.dtype))
        assert r1 == r7 and t1 == t7 and i1["loss"] == i7["loss"]

    v1 = VecEnv(b, num_envs=4, horizon=12, calm=True, tensors=True)
    v7 = VecEnv(b, num_envs=4, horizon=12, calm=True, tensors=True)
    v1.reset()
    v7.reset()
    for _ in range(8):
        _, rv1, tv1, _, iv1 = v1.step(torch.full((4, b.nmv), 1.0, dtype=b.dtype))
        _, rv7, tv7, _, iv7 = v7.step(torch.full((4, b.nmv), 7.0, dtype=b.dtype))
        assert torch.equal(rv1, rv7) and torch.equal(tv1, tv7) and torch.equal(iv1["loss"], iv7["loss"])


def test_h1_wired_gate5_direct_step_envs_and_runner_latch_nan_inf() -> None:
    """Direct hflash.step(), SinglePlantEnv, VecEnv, and PublicRunner MUST immediately latch
    fail=True and charge L_FAIL=500.0 on NaN/Inf actions on wired batches (open & closed windows),
    while preserving SETTLE_REJECTED_NONFINITE packet accounting."""
    wired_b = _build_audit_wired_batch()

    # 1. Direct hflash.step() on BOTH open window (k=0) and closed window (k=1, period_ticks=2 on ch 0)
    for inject_k in (0, 1):
        st = reset(wired_b, calm=True)
        z = torch.zeros((wired_b.n, wired_b.nmv), dtype=wired_b.dtype)
        for kk in range(inject_k):
            st, _ = step(wired_b, st, z, kk, calm=True)
        a_bad = z.clone()
        a_bad[0, 0] = float("nan")
        a_bad[1, 0] = float("inf")
        a_bad[2, 1] = float("-inf")
        st, out = step(wired_b, st, a_bad, inject_k, calm=True)
        assert out.fail.tolist() == [True, True, True, False]
        assert st.fail.tolist() == [True, True, True, False]
        for j in (0, 1, 2):
            assert abs(float(out.loss[j]) - L_FAIL) < 1e-6
            assert abs(float(out.cost[j]) - L_FAIL) < 1e-6
        assert float(out.loss[3]) < L_FAIL and bool(torch.isfinite(out.loss).all())

        # Stays latched on subsequent finite tick
        st2, out2 = step(wired_b, st, z, inject_k + 1, calm=True)
        assert out2.fail.tolist() == [True, True, True, False]
        assert st2.fail.tolist() == [True, True, True, False]
        for j in (0, 1, 2):
            assert abs(float(out2.loss[j]) - L_FAIL) < 1e-6

    # 2. Delayed NaN packet still settles as SETTLE_REJECTED_NONFINITE while latching fail=True immediately!
    st_d = reset(wired_b, calm=True)
    a_nan = torch.zeros((wired_b.n, wired_b.nmv), dtype=wired_b.dtype)
    a_nan[0, 0] = float("nan")  # ch 0 has delay_ticks=1, period_ticks=2 (open at k=0)
    st_d, out_d0 = step_wired(wired_b, st_d, a_nan, 0, calm=True)
    assert bool(out_d0.fail[0].item()) and abs(float(out_d0.loss[0]) - L_FAIL) < 1e-6
    assert not bool(out_d0.fail[1].item())
    st_d, out_d1 = step_wired(wired_b, st_d, None, 1, calm=True)
    assert st_d.wiring_state is not None
    assert int(st_d.wiring_state.last_settled_status[0, 0].item()) == SETTLE_REJECTED_NONFINITE
    assert bool(out_d1.fail[0].item()) and abs(float(out_d1.loss[0]) - L_FAIL) < 1e-6

    # 3. SinglePlantEnv on wired batch
    b_one = wired_b.select_units([0])
    senv = SinglePlantEnv(b_one, horizon=10, calm=True, tensors=True)
    senv.reset()
    a_s = torch.zeros((b_one.nmv,), dtype=b_one.dtype)
    a_s[0] = float("nan")
    _, rew_s, term_s, _, info_s = senv.step(a_s)
    assert term_s is True and info_s["fail"] is True
    assert abs(float(info_s["loss"]) - L_FAIL) < 1e-6
    assert abs(float(rew_s) + L_FAIL) < 1e-6

    # 4. VecEnv on wired batch
    venv = VecEnv(wired_b, num_envs=4, horizon=10, calm=True, tensors=True)
    venv.reset()
    a_v = torch.zeros((4, wired_b.nmv), dtype=wired_b.dtype)
    a_v[0, 0] = float("nan")
    a_v[1, 1] = float("inf")
    _, rew_v, term_v, _, info_v = venv.step(a_v)
    assert term_v.tolist() == [True, True, False, False]
    assert info_v["fail"].tolist() == [True, True, False, False]
    assert abs(float(info_v["loss"][0]) - L_FAIL) < 1e-6
    assert abs(float(info_v["loss"][1]) - L_FAIL) < 1e-6
    assert abs(float(rew_v[0]) + L_FAIL) < 1e-6
    assert float(info_v["loss"][2]) < L_FAIL


def test_h1_conform_passes_all_7_gates_including_wired_and_preserves_frozen_wired_parity() -> None:
    """hflash.bench.audit.conform() passes all 7/7 gates (covering BOTH unwired & wired Gates 3/4/5)
    and frozen wired benchmark batches preserve 100% bit-exact batch_sha256 & Hold rollout parity."""
    gates = conform(steps=16)
    assert len(gates) == 7
    for g in gates:
        assert g.passed, f"Conformance gate {g.name} failed: {g.detail}"
    by_name = {g.name: g for g in gates}
    assert "wired(" in by_name["no_hidden_state_in_obs"].detail
    assert "wired 7x vs 1x:" in by_name["overlimit_action_equals_clipped"].detail
    assert "wired_open=True" in by_name["nan_inf_action_fail_and_lfail"].detail
    assert "wired_closed=True" in by_name["nan_inf_action_fail_and_lfail"].detail

    # Frozen dev_bench_refs.json wired batch bit-exact digest & Hold parity (screen_384)
    dev_refs = load_dev_bench_refs()
    scr_w = dev_refs["modes"]["screen_384"]["suites"]["dev-wired-normal-12x5"]
    b_dev_w = build_dev_diag_batch("dev-wired-normal-12x5", n_scale=0.5, steps=384, device="cpu")
    assert compute_batch_sha256([b_dev_w], version="v2") == scr_w["batch_sha256"]
    res_h_dev = PublicRunner(units="physical", calm=False).run([b_dev_w], Hold(), steps=384)
    ref_h_dev = torch.tensor(scr_w["hold_losses"], dtype=torch.float64)
    assert float((res_h_dev.unit_losses.to(torch.float64) - ref_h_dev).abs().max().item()) < 1e-3

    # Frozen bench_v2_refs.json wired-cascade-12x5 bit-exact digest & Hold parity
    v2_refs = load_bench_v2_refs()
    b_v2_w, sha_v2_w = build_wired_cascade_12x5_batch(device="cpu")
    assert sha_v2_w == v2_refs["tracks"]["wired-cascade-12x5"]["batch_sha256"]
    res_h_v2 = PublicRunner(units="physical", calm=False).run([b_v2_w], Hold(), steps=WIRED_V2_STEPS)
    ref_h_v2 = torch.tensor(v2_refs["tracks"]["wired-cascade-12x5"]["hold_losses"], dtype=torch.float64)
    assert float((res_h_v2.unit_losses.to(torch.float64) - ref_h_v2).abs().max().item()) < 2e-3


# ==============================================================================
# H2: aio/blind_audit.py & aio/m4/independence.py Seed Collision Guard
# ==============================================================================
def test_h2_blind_audit_rejects_all_forbidden_bands_and_derives_disjoint_high_seeds() -> None:
    """assert_fresh_audit_seed rejects active M.4-M.7 train, Bench v1/v2, Pure-DEV, M4 dev/eval bands
    with clear error messages, and derived blind-extreme-mimo / scipy seeds live strictly >= 1_100_000_000."""
    assert TRAIN_SEED_MIN == M4_TRAIN_SEED_MIN == 10_000_000
    assert TRAIN_SEED_MAX == M4_TRAIN_SEED_MAX == 799_999_999
    assert BLIND_AUDIT_SEED_BASE >= 1_100_000_000

    forbidden_cases = [
        (0, "positive integer"),
        (-17, "positive integer"),
        (500_000, "frozen AIOGym Bench"),
        (600_000, "frozen AIOGym Bench"),
        (2_000_000, "frozen AIOGym Bench"),
        (2_020_000, "frozen AIOGym Bench"),
        (BENCH_V2_SEED_RANGE[0], "Bench v2"),
        (880_101, "Bench v2"),
        (BENCH_V2_SEED_RANGE[1], "Bench v2"),
        (900_000, "dev-val"),
        (909_999, "dev-val"),
        (910_000, "Pure-DEV"),
        (991_101, "Pure-DEV"),
        (PURE_DEV_SEED_RANGE[1], "Pure-DEV"),
        (10_000_000, "training seed band"),
        (150_000_001, "training seed band"),
        (153_108_005, "training seed band"),
        (184_001_433, "training seed band"),
        (799_999_999, "training seed band"),
        (M4_DEV_SEED_BASE, "M4_DEV_SEED_BASE"),
        (850_901_001, "M4_DEV_SEED_BASE"),
        (920_720_101, "M4_DEV_SEED_BASE"),
        (M4_DEV_SEED_RANGE[1], "M4_DEV_SEED_BASE"),
        (M4_EVAL_SEED_BASE, "M4_EVAL_SEED_BASE"),
        (950_000_001, "M4_EVAL_SEED_BASE"),
        (M4_EVAL_SEED_RANGE[1], "M4_EVAL_SEED_BASE"),
    ]
    for bad_seed, expected_substr in forbidden_cases:
        with pytest.raises(ValueError, match=expected_substr):
            assert_fresh_audit_seed(bad_seed)

    # Valid fresh seeds derive s_i & ep_seed strictly above 1_100_000_000 (disjoint from all bands!)
    for fresh in (1, 42, 202612, 777_001, 888_123, 1_184_001_433):
        assert assert_fresh_audit_seed(fresh) == fresh
        for idx in range(4):
            s_i = derive_blind_mimo_seed(fresh, idx, 4)
            assert s_i >= BLIND_AUDIT_SEED_BASE
            assert not (M4_TRAIN_SEED_MIN <= s_i <= M4_TRAIN_SEED_MAX)
            assert s_i > M4_EVAL_SEED_RANGE[1]
            assert assert_fresh_audit_seed(s_i) == s_i
        ep_s = derive_external_scipy_seed(fresh, 0, 0)
        assert ep_s >= BLIND_AUDIT_SEED_BASE
        assert assert_fresh_audit_seed(ep_s) == ep_s

    # independence.py uses identical high-band derived seeds and rejects training-band audit_seed
    with pytest.raises(ValueError, match="training seed band"):
        build_default_release_independence_inventories(audit_seed=184_001_433, blind_mimo_units=2)

    _, _, cand_scopes = build_default_release_independence_inventories(
        audit_seed=777_001,
        blind_mimo_units=2,
        dev_handover_b=2,
        dev_handover_offsets=(1,),
        include_scipy_metadata=False,
    )
    assert len(cand_scopes) == 1 and cand_scopes[0].name == "release_blind_extreme_mimo"
    # Verify fingerprint matches the batch built at derive_blind_mimo_seed(777_001, 0, 4)
    from aio.m2_env import UNIVERSAL_M2_MIXTURE
    from aio.m4.independence import fingerprint_hflash_batch
    from hflash.plants.prior import Menu

    harsh_menu = Menu(
        rate=(1.45, 0.80, 1.45, 1.85, 0.70),
        pace=1.25,
        move=1.65,
        step=1.65,
        proc=1.60,
        wander=1.80,
        exc=0.35,
        heavy=1.70,
        shift=1.70,
    )
    b0 = hflash.build(
        2,
        seed=derive_blind_mimo_seed(777_001, 0, 4),
        dims=(6, 3),
        mixture=UNIVERSAL_M2_MIXTURE,
        device="cpu",
        dtype=torch.float32,
        permute_slots=True,
        faults=0.65,
        stock_p=0.55,
        iz_p=0.55,
        menu=harsh_menu,
    )
    fp0 = fingerprint_hflash_batch(b0)
    assert cand_scopes[0].units[0].exact_sha256 == fp0[0].exact_sha256


# ==============================================================================
# H3: HflashLinearArena Seed Guard Lower & Upper Bounds
# ==============================================================================
def test_h3_hflash_linear_arena_enforces_strict_train_seed_band() -> None:
    """HflashLinearArena enforces [10_000_000, 799_999_999] inclusive when allow_eval_seed=False,
    rejecting Bench v1, Bench v2, dev-val, Pure-DEV v2, val_slices_v2, and eval/dev seeds."""
    assert HFLASH_LINEAR_TRAIN_SEED_MIN == 10_000_000
    assert HFLASH_LINEAR_TRAIN_SEED_MAX == 800_000_000
    cfg = M4Config(size="tiny", window=16, patch=8, refresh=8, fast=5, archive=0, deadband=0.0)

    rejected_seeds = (
        -1,
        0,
        12345,
        500_000,     # Frozen Bench v1
        600_000,     # Frozen Bench v1
        880_101,     # Frozen Bench v2
        880_999,     # Frozen Bench v2
        900_001,     # Legacy dev-val
        991_101,     # Pure-DEV v2 New-3
        2_000_001,   # val_slices_v2
        9_999_999,   # Just below lower bound
        800_000_000, # Upper bound (exclusive)
        850_000_001, # M4_DEV_SEED_BASE
        950_000_001, # M4_EVAL_SEED_BASE
    )
    for bad in rejected_seeds:
        with pytest.raises(ValueError, match="ZERO-LEAKAGE VIOLATION"):
            HflashLinearArena(cfg, b=2, dims=(4, 2), seed=bad, device="cpu", steps=8, history="cold_start")

    # Inclusive training endpoints succeed without allow_eval_seed
    env_lo = HflashLinearArena(cfg, b=2, dims=(4, 2), seed=10_000_000, device="cpu", steps=8, history="cold_start")
    env_hi = HflashLinearArena(cfg, b=2, dims=(4, 2), seed=799_999_999, device="cpu", steps=8, history="cold_start")
    assert env_lo.b == 2 and env_hi.b == 2

    # Non-training callers with explicit allow_eval_seed=True remain supported
    env_dev = HflashLinearArena(
        cfg, b=2, dims=(4, 2), seed=M4_DEV_SEED_BASE + 710_101, device="cpu", steps=8, history="cold_start", allow_eval_seed=True
    )
    assert env_dev.b == 2

    # verify_training_catalog_coverage also enforces the lower bound on hflash_linear tickets
    mf = build_hflash_catalog_manifest(mix_profile="v45_universal")
    with pytest.raises(ValueError, match="ZERO-LEAKAGE VIOLATION"):
        verify_training_catalog_coverage(
            mf,
            candidate_mech=HFLASH_TRAIN_MECH_PLANTS,
            ticket_fn=lambda _i: {"family": "hflash_linear", "seed": 880_101},
            probe_steps=1,
            train_seed_min=0,
            train_seed_max=999_999_999,
        )


# ==============================================================================
# Extra: dev_diag_720 runtime batch_sha256 check & dev_v2 companion NaN check
# ==============================================================================
def test_dev_diag_720_runtime_batch_sha256_verification_and_warning() -> None:
    """evaluate_suite_720 computes & verifies batch_sha256 against dev_bench_refs.json cleanly,
    and score_dev_report_0_100 emits a RuntimeWarning on digest mismatch without crashing."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = evaluate_suite_720(
            "dev-linear-12x5",
            Hold(),
            steps=384,
            n_scale=0.5,
            device="cpu",
            units="physical",
            calm=False,
        )
    sha_warns = [w for w in rec if "batch_sha256 mismatch" in str(w.message)]
    assert not sha_warns
    assert res["batch_sha256"] == res["batch_sha256_expected"]
    assert res["batch_sha256_match"] is True

    # Tampered digest triggers RuntimeWarning and surfaces mismatch cleanly in score_dev_report_0_100
    bad_res = dict(res)
    bad_res["batch_sha256"] = "0" * 64
    fake_report = {
        "config": {"steps": 384, "n_scale": 0.5},
        "suites": {"dev-linear-12x5": bad_res},
    }
    with pytest.warns(RuntimeWarning, match="batch_sha256 mismatch"):
        scored = score_dev_report_0_100(fake_report)
    assert "dev-linear-12x5" in scored["batch_sha256_mismatches"]
    assert scored["batch_sha256_mismatches"]["dev-linear-12x5"]["built"] == "0" * 64


def test_dev_v2_stitch_catches_companion_nonfinite_after_loop0_stopped() -> None:
    """_rollout_stitch_pair continues checking companion non-finite actions even after loop0_stopped=True."""
    siso_b = hflash.build(1, seed=991000, dims=(1, 1, 1, 0), family="standard_v2", device="cpu", permute_slots=False)
    comp_b = hflash.build(
        3, seed=STITCH_COMPANION_SEED, dims=(1, 1, 1, 0), family="standard_v2", device="cpu", permute_slots=False
    )
    st0 = reset(siso_b, calm=False)

    class _CompNanAfterLoop0FailCtl:
        def reset(self, spec):
            self._k = 0

        def act(self, obs):
            a = torch.zeros_like(obs["mv_pos"])
            if self._k == 1:
                a[0, :] = float("nan")
            self._k += 1
            return a

    # Start with loop0 ALREADY failed (loop0_stopped=True from tick 0) and all companions healthy,
    # then emit NaN at tick 1 -> MUST catch companion non-finite actions even though loop0_stopped=True!
    st0_failed = st0.replace(fail=torch.ones_like(st0.fail))
    rep = _rollout_stitch_pair(
        siso_b,
        st0_failed,
        comp_b,
        _CompNanAfterLoop0FailCtl(),
        n_loops=4,
        steps=4,
        units="physical",
        mode="P",
        perm_seed=12345,
    )
    assert rep["loop0_safe"] is False
    assert rep["companions_safe"] is False
    assert rep["n_companions_safe"] == 0
    assert rep["all_safe"] is False
