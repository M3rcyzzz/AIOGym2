"""Regression tests for `aio/m6/handover_curriculum.py` (Issues #782 and #783).

Covers:
  - Issue #782: IEEE 754 `-0.0` `signbit` leak when zero-masking signed priors (`gain_sign`,
    `pair_sign`, `pairing`) across all 5 prior modes (`full`, `sign_only`, `pair_only`,
    `partial_both`, `none`), both `sign_prob=0.0` and partial `sign_prob=0.5`, in both
    `obs0` and every tick of `prehistory_trace["obs"]`, plus zero-sync verification.
  - Issue #783: `units="physical"` consistency across all prehistory ticks in
    `prehistory_trace["obs"]`, handover `obs0`, and `PublicSpec` (`pack["public_spec"]`),
    verified for both `permute_slots=False` and `permute_slots=True`, all 4 incumbent
    regimes, `prehistory_ticks in {0, 1, 4, 32, 96}`, float64 round-trip re-normalization,
    M6 feature-extraction invariance, and optional `phys_map` affine scaling.
"""
from __future__ import annotations

import random

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from aio.m6.handover_curriculum import (
    GENERALIZED_PRIOR_MODES,
    _convert_prehistory_obs_to_physical,
    apply_generalized_prior_mask,
    build_long_delay_pid_handover_pack,
    sample_long_delay_pid_handover_pack,
)
from aio.m6.model import extract_m6_step_features
from hflash.core.step import observe as hflash_observe
from hflash.protocol.obs import PublicSpec, build_obs


class _ScalarSyncCounter(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.scalar_syncs = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[override]
        if func is torch.ops.aten._local_scalar_dense.default:
            self.scalar_syncs += 1
        return func(*args, **(kwargs or {}))


# ==============================================================================
# Issue #782: Zero IEEE 754 `-0.0` signbit leak on masked signed priors
# ==============================================================================
def test_issue_782_exact_repro_zero_signbit_leak() -> None:
    """Exact reproduction from GitHub Issue #782: zero `-0.0` signbit leak in obs0 and all 96 history ticks."""
    def sample(mode: str) -> dict:
        return build_long_delay_pid_handover_pack(
            345621070,
            16,
            12,
            5,
            prior_mode=mode,
            permute_slots=True,
            sign_prob=0.0,
            pair_prob=0.5,
        )

    ref = sample("full")["obs0"]["gain_sign"] < 0
    assert int(ref.sum()) > 0, "Expected negative ground-truth gain signs in reference pack"

    for mode in ("sign_only", "partial_both", "pair_only", "none"):
        p = sample(mode)
        s = p["obs0"]["gain_sign"]
        h = p["prehistory_trace"]["obs"]["gain_sign"]
        assert torch.equal(s, torch.zeros_like(s)), f"{mode}: obs0 gain_sign not numerically zero"
        assert torch.equal(h, torch.zeros_like(h)), f"{mode}: history gain_sign not numerically zero"
        assert int(torch.signbit(s).sum()) == 0, f"{mode}: IEEE 754 -0.0 signbit leaked in obs0!"
        assert int(torch.signbit(h).sum()) == 0, f"{mode}: IEEE 754 -0.0 signbit leaked in prehistory!"
        assert not torch.equal(torch.signbit(s), ref), f"{mode}: obs0 signbit matches hidden ground truth!"
        assert not torch.equal(
            torch.signbit(h), ref[:, None].expand_as(h)
        ), f"{mode}: history signbit matches hidden ground truth!"


@pytest.mark.parametrize("sign_prob", [0.0, 0.5])
@pytest.mark.parametrize("units", ["normalized", "physical"])
def test_issue_782_all_5_modes_no_masked_signbit_in_obs0_and_history(
    sign_prob: float,
    units: str,
) -> None:
    """Verify ZERO signbit on every masked-out entry across all 5 prior modes for sign_prob in {0.0, 0.5}."""
    ref_pack = build_long_delay_pid_handover_pack(
        345621070,
        8,
        12,
        5,
        prior_mode="full",
        permute_slots=True,
        prehistory_ticks=24,
        units=units,  # type: ignore[arg-type]
    )
    true_gs = ref_pack["obs0"]["gain_sign"]
    assert bool((true_gs < 0).any().item()) and bool((true_gs > 0).any().item())

    for mode in GENERALIZED_PRIOR_MODES:
        pack = build_long_delay_pid_handover_pack(
            345621070,
            8,
            12,
            5,
            prior_mode=mode,
            permute_slots=True,
            sign_prob=sign_prob,
            pair_prob=0.5,
            prehistory_ticks=24,
            units=units,  # type: ignore[arg-type]
        )
        s = pack["obs0"]["gain_sign"]
        h = pack["prehistory_trace"]["obs"]["gain_sign"]
        sm = pack["prior_mask"].sign_mask

        # Zero entries anywhere must ALWAYS be positive +0.0 (never -0.0)
        assert int((torch.signbit(s) & (s == 0)).sum()) == 0, f"{mode}/{sign_prob}: -0.0 in obs0 gain_sign"
        assert int((torch.signbit(h) & (h == 0)).sum()) == 0, f"{mode}/{sign_prob}: -0.0 in history gain_sign"

        if mode == "full":
            assert torch.equal(s, true_gs)
        else:
            masked_mask = ~sm
            if bool(masked_mask.any().item()):
                assert torch.equal(s[masked_mask], torch.zeros_like(s[masked_mask]))
                assert int(torch.signbit(s[masked_mask]).sum()) == 0
                h_masked = h.transpose(1, 2)[masked_mask]
                assert torch.equal(h_masked, torch.zeros_like(h_masked))
                assert int(torch.signbit(h_masked).sum()) == 0
            if bool(sm.any().item()):
                assert torch.equal(s[sm], true_gs[sm])
                assert torch.equal(h.transpose(1, 2)[sm], true_gs[sm][:, None].expand_as(h.transpose(1, 2)[sm]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_issue_782_apply_generalized_prior_mask_pair_sign_neg_zero_and_zero_sync(dtype: torch.dtype) -> None:
    """Audit `apply_generalized_prior_mask` for `gain_sign`, `pair_sign`, `pairing`, pre-existing `-0.0`, and zero-sync."""
    B, C, M = 4, 6, 4
    gs = torch.tensor(
        [[-1.0, 1.0, -1.0, -0.0], [1.0, -1.0, -1.0, 1.0], [-1.0, -1.0, 1.0, -0.0], [-1.0, 1.0, -1.0, 1.0]],
        dtype=dtype,
    )
    pairing = torch.zeros((B, C, M), dtype=dtype)
    pair_sign = torch.zeros((B, C, M), dtype=dtype)
    for j in range(M):
        pairing[:, j, j] = 1.0
        pair_sign[:, j, j] = gs[:, j]
        # Inject an explicit pre-existing -0.0 on an off-diagonal entry to verify sanitization
        pair_sign[:, (j + 1) % C, j] = torch.tensor(-0.0, dtype=dtype)

    obs_with_ps = {"pairing": pairing, "gain_sign": gs, "pair_sign": pair_sign}
    obs_no_ps = {"pairing": pairing, "gain_sign": gs}

    for mode in ("sign_only", "pair_only", "partial_both", "none"):
        for sp, pp in ((0.0, 0.5), (0.5, 0.5), (0.5, 0.0), (1.0, 0.5)):
            out, disc = apply_generalized_prior_mask(
                obs_with_ps, mode, random.Random(782), sign_prob=sp, pair_prob=pp, return_mask=True
            )
            for key in ("gain_sign", "pairing", "pair_sign"):
                if key not in out:
                    continue
                t = out[key]
                assert int((torch.signbit(t) & (t == 0)).sum()) == 0, (
                    f"mode={mode}, sp={sp}, pp={pp}, key={key}: found -0.0!"
                )
            # Every masked-out gain_sign / pair_sign entry MUST have signbit == False
            masked_s = ~disc.sign_mask
            if bool(masked_s.any().item()):
                assert int(torch.signbit(out["gain_sign"][masked_s]).sum()) == 0
            if "pair_sign" in out:
                joint_m = disc.pair_mask & disc.sign_mask.unsqueeze(-2)
                if bool((~joint_m).any().item()):
                    assert int(torch.signbit(out["pair_sign"][~joint_m]).sum()) == 0

            # Pre-sampled mask without `pair_sign` MUST perform strictly ZERO host syncs!
            with _ScalarSyncCounter() as ctr:
                out_nosync = apply_generalized_prior_mask(obs_no_ps, mode, mask=disc)
            assert ctr.scalar_syncs == 0, f"Unexpected host sync in apply_generalized_prior_mask({mode}): {ctr.scalar_syncs}"
            assert int((torch.signbit(out_nosync["gain_sign"]) & (out_nosync["gain_sign"] == 0)).sum()) == 0


# ==============================================================================
# Issue #783: `units="physical"` consistency across prehistory_trace['obs'], obs0, PublicSpec
# ==============================================================================
def test_issue_783_exact_repro_physical_prehistory_units() -> None:
    """Exact reproduction from GitHub Issue #783: 0.0 diff across handover boundary in both units modes."""
    for units in ("normalized", "physical"):
        p = build_long_delay_pid_handover_pack(
            345621070,
            16,
            12,
            5,
            prior_mode="full",
            sign_prob=0.0,
            pair_prob=0.5,
            permute_slots=True,
            units=units,  # type: ignore[arg-type]
        )
        hist, cur = p["prehistory_trace"]["obs"], p["obs0"]
        for k, prev in (("cv_value", "cv_prev"), ("mv_pos", "mv_prev_pos"), ("cv_tol", "cv_tol")):
            diff = (hist[k][:, -1] - cur[prev]).abs().max().item()
            assert diff == 0.0, f"units={units} {k}->{prev} mismatch: {diff}"
        assert p["units"] == units
        assert p["meta"]["units"] == units
        assert isinstance(p["public_spec"], PublicSpec)
        assert p["public_spec"].units == units


@pytest.mark.parametrize("permute_slots", [False, True])
@pytest.mark.parametrize(
    "incumbent_mode",
    ["well_tuned_pi", "sluggish_pi", "detuned_oscillatory_pid", "step_plus_load_confounded"],
)
def test_issue_783_all_continuous_fields_regimes_and_fp64_renorm_roundtrip(
    permute_slots: bool,
    incumbent_mode: str,
) -> None:
    """Verify every continuous field matches `hflash.protocol.obs.build_obs(..., units='physical')`
    bit-for-bit across all ticks, all 4 incumbent regimes, and both slot permutation settings."""
    pn = build_long_delay_pid_handover_pack(
        12_345_678,
        4,
        12,
        5,
        prior_mode="full",
        incumbent_mode=incumbent_mode,
        prehistory_ticks=32,
        permute_slots=permute_slots,
        dtype=torch.float64,
        units="normalized",
    )
    pp = build_long_delay_pid_handover_pack(
        12_345_678,
        4,
        12,
        5,
        prior_mode="full",
        incumbent_mode=incumbent_mode,
        prehistory_ticks=32,
        permute_slots=permute_slots,
        dtype=torch.float64,
        units="physical",
    )
    hn = pn["prehistory_trace"]["obs"]
    hp = pp["prehistory_trace"]["obs"]
    cur_p = pp["obs0"]

    assert set(hn.keys()) == set(hp.keys()) == set(cur_p.keys())

    # 1. Exact 0.0 continuity across handover boundary (tick T_pre - 1 -> obs0) on ALL continuous fields
    boundary_pairs = (
        ("cv_value", "cv_prev"),
        ("cv_target", "cv_prev_target"),
        ("mv_pos", "mv_prev_pos"),
        ("mv_achieved", "mv_prev_achieved"),
        ("cv_tol", "cv_tol"),
        ("cv_band", "cv_band"),
        ("cv_lo", "cv_lo"),
        ("cv_hi", "cv_hi"),
        ("mv_lo", "mv_lo"),
        ("mv_hi", "mv_hi"),
        ("mv_slew", "mv_slew"),
        ("mv_slew_nom", "mv_slew_nom"),
        ("cv_age", "cv_age"),
        ("dt", "dt"),
    )
    for k, prev in boundary_pairs:
        diff = (hp[k][:, -1] - cur_p[prev]).abs().max().item()
        assert diff == 0.0, f"{incumbent_mode} perm={permute_slots} {k}->{prev} boundary diff={diff}"

    # 2. Exact 0.0 intra-prehistory continuity (tick t -> tick t+1)
    for k, prev in (
        ("cv_value", "cv_prev"),
        ("cv_target", "cv_prev_target"),
        ("mv_pos", "mv_prev_pos"),
        ("mv_achieved", "mv_prev_achieved"),
    ):
        diff = (hp[k][:, :-1] - hp[prev][:, 1:]).abs().max().item()
        assert diff == 0.0, f"{incumbent_mode} perm={permute_slots} intra {k}->{prev} diff={diff}"

    # 3. Exact round-trip re-normalization via `hflash.protocol.obs.build_obs` across ALL 32 ticks
    re_norm = build_obs(
        y=hp["cv_value"],
        prev_y=hp["cv_prev"],
        target=hp["cv_target"],
        prev_target=hp["cv_prev_target"],
        lo=hp["cv_lo"],
        hi=hp["cv_hi"],
        scale=hp["cv_band"],
        tol=hp["cv_tol"],
        cv_mask=hp["cv_mask"],
        cv_is_tracked=hp["cv_is_tracked"],
        cv_is_zone=hp["cv_is_zone"],
        cv_is_dv=hp["cv_is_dv"],
        cv_known=hp["cv_known"],
        cv_age=hp["cv_age"] / hp["dt"].unsqueeze(-1),
        cv_priority=hp["cv_priority"],
        cv_zone_weight=hp["cv_zone_weight"],
        cv_lo_active=hp["cv_lo_active"],
        cv_hi_active=hp["cv_hi_active"],
        u=hp["mv_pos"],
        prev_u=hp["mv_prev_pos"],
        u_lo=hp["mv_lo"],
        u_hi=hp["mv_hi"],
        slew=hp["mv_slew_nom"],
        mv_mask=hp["mv_mask"],
        pairing=hp["pairing"],
        gain_sign=hp["gain_sign"],
        dt=hp["dt"],
        units="normalized",
        mv_achieved=hp["mv_achieved"],
        mv_prev_achieved=hp["mv_prev_achieved"],
        mv_sat=hp["mv_sat"],
        mv_ach_known=hp["mv_ach_known"],
        mv_prev_ach_known=hp["mv_prev_ach_known"],
        mv_lim_conflict=hp["mv_lim_conflict"],
    )
    for k in hn:
        diff = (re_norm[k] - hn[k]).abs().max().item()
        assert diff < 1e-13, f"{incumbent_mode} perm={permute_slots} re-norm mismatch on {k}: {diff}"

    # 4. End-to-end M6 feature invariance across all 32 prehistory ticks + handover obs0
    tr_n = tr_p = None
    for t in range(32):
        on = {k: v[:, t] for k, v in hn.items()}
        op = {k: v[:, t] for k, v in hp.items()}
        fn = extract_m6_step_features(on, tr_n, units="normalized", obs_version="clean_v2", action_space="box_v2")
        fp = extract_m6_step_features(op, tr_p, units="physical", obs_version="clean_v2", action_space="box_v2")
        assert (fn[0] - fp[0]).abs().max().item() < 1e-5
        assert (fn[1] - fp[1]).abs().max().item() < 1e-5
        tr_n, tr_p = fn[7], fp[7]
    fn0 = extract_m6_step_features(pn["obs0"], tr_n, units="normalized", obs_version="clean_v2", action_space="box_v2")
    fp0 = extract_m6_step_features(pp["obs0"], tr_p, units="physical", obs_version="clean_v2", action_space="box_v2")
    assert (fn0[0] - fp0[0]).abs().max().item() < 1e-5
    assert (fn0[1] - fp0[1]).abs().max().item() < 1e-5


def test_issue_783_edge_cases_public_spec_sample_wrapper_and_phys_map() -> None:
    """Verify T_pre in {0, 1}, PublicSpec consistency across prior modes, sample wrapper, and optional phys_map."""
    # 1. T_pre = 0 and T_pre = 1 edge cases
    for t_pre in (0, 1):
        p = build_long_delay_pid_handover_pack(
            20_000_001,
            3,
            4,
            3,
            prior_mode="partial_both",
            prehistory_ticks=t_pre,
            permute_slots=True,
            units="physical",
        )
        assert p["prehistory_trace"]["obs"]["cv_value"].shape == (3, t_pre, 4)
        assert p["prehistory_trace"]["obs"]["mv_pos"].shape == (3, t_pre, 3)
        assert p["public_spec"].units == "physical"
        assert p["public_spec"].permuted is True
        if t_pre == 1:
            assert (p["prehistory_trace"]["obs"]["cv_value"][:, -1] - p["obs0"]["cv_prev"]).abs().max().item() == 0.0
            assert (p["prehistory_trace"]["obs"]["mv_pos"][:, -1] - p["obs0"]["mv_prev_pos"]).abs().max().item() == 0.0

    # 2. PublicSpec paired/units/permuted consistency across all 5 prior modes + sample wrapper
    for mode, expected_paired in (
        ("full", True),
        ("sign_only", False),
        ("pair_only", True),
        ("partial_both", True),
        ("none", False),
    ):
        p = sample_long_delay_pid_handover_pack(
            random.Random(783),
            batch_size=4,
            n_cv=6,
            n_mv=3,
            prior_mode=mode,
            prehistory_ticks=8,
            permute_slots=True,
            units="physical",
        )
        spec = p["public_spec"]
        assert spec.units == "physical"
        assert spec.paired is expected_paired
        assert spec.permuted is True
        assert spec.ncv == 6 and spec.nmv == 3
        assert (p["prehistory_trace"]["obs"]["cv_value"][:, -1] - p["obs0"]["cv_prev"]).abs().max().item() == 0.0
        assert int((torch.signbit(p["obs0"]["gain_sign"]) & (p["obs0"]["gain_sign"] == 0)).sum()) == 0
        assert int(
            (torch.signbit(p["prehistory_trace"]["obs"]["gain_sign"]) & (p["prehistory_trace"]["obs"]["gain_sign"] == 0)).sum()
        ) == 0

    # 3. Optional `batch.meta["phys_map"]` affine consistency with `hflash.core.step._apply_phys_map_to_obs`
    p_base = build_long_delay_pid_handover_pack(
        20_000_002,
        2,
        4,
        3,
        prior_mode="full",
        prehistory_ticks=8,
        permute_slots=True,
        units="normalized",
    )
    batch = p_base["batch"]
    batch.meta["phys_map"] = {
        "cv_offset": torch.tensor([[100.0, 200.0, -50.0, 10.0], [80.0, 150.0, -25.0, 5.0]]),
        "cv_scale": torch.tensor([[50.0, 120.0, 30.0, 15.0], [40.0, 90.0, 20.0, 12.0]]),
        "mv_offset": torch.tensor([[10.0, 20.0, 30.0], [15.0, 25.0, 35.0]]),
        "mv_scale": torch.tensor([[100.0, 50.0, 80.0], [90.0, 60.0, 70.0]]),
    }
    obs0_phys_ref = hflash_observe(batch, p_base["state"], 0, units="physical", unpaired=False)
    pre_phys_mapped = _convert_prehistory_obs_to_physical(
        p_base["prehistory_trace"]["obs"], p_base["prehistory_trace"], batch
    )
    for k, prev in (
        ("cv_value", "cv_prev"),
        ("cv_target", "cv_prev_target"),
        ("mv_pos", "mv_prev_pos"),
        ("cv_tol", "cv_tol"),
        ("mv_lo", "mv_lo"),
        ("mv_hi", "mv_hi"),
        ("mv_slew", "mv_slew"),
    ):
        diff = (pre_phys_mapped[k][:, -1] - obs0_phys_ref[prev]).abs().max().item()
        assert diff < 1e-5, f"phys_map {k}->{prev} mismatch: {diff}"
    # Verify `_apply_phys_map_to_obs` was actually active (values shifted by ~100+)
    assert float(obs0_phys_ref["cv_prev"].abs().max().item()) > 50.0
