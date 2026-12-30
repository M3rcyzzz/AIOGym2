"""Comprehensive end-to-end tests for universal `M7DeepPolicy` checkpoint auto-detection & deploy wiring.

Covers all 4 deployment, shadow-replay, and release-certification entrypoints:
  1. `AIOM6PublicController.from_checkpoint(..., weights_only=True)` & `load_m6_controller` /
     `hflash.bench.plugin.build_controller` (hoisted `compact_ms=True`, exact `0` per-tick
     `aten._local_scalar_dense` syncs, exact `1` forward pass/tick, `0` simulator refs,
     full lifecycle `observe_external_step`/`restart`/`clear_context`/`resume`, and
     fail-closed rejection of `weights_only=False` or forbidden training-only sections).
  2. `AIOM6ControlV1Session.from_checkpoint(..., weights_only=True)` (`aio.control/v1`
     contract, exact `1` forward pass/new tick & `0` on idempotent repeat, `0` simulator refs,
     write-auth revocation, and exact parity with direct policy construction).
  3. `scripts/certify_release.py --preflight-only` (Gate 1 static AST zero-formula /
     zero-leakage deploy audit explicitly covering `aio/m7/deep_policy.py`,
     `aio/m6/edge_pipe_v2.py`, and `aio/m6/latent_coord_v2.py`, checkpoint purity across
     all `M7DeepPolicy` payload formats, runtime contract, and Gate 2 `hflash.conform()` 7/7).
  4. `scripts/audit_real_plant_replay.py --builtin-scenarios` (all 8 built-in industrial
     shadow & fail-closed safety scenarios, positive affine invariance, mixed M.6 / M.7 /
     M.7-Deep cross-checkpoint audit, strict RFC-8259 JSON & GFM Markdown).
  5. Zero regressions on existing `M6Policy` (`slew_v1` & `clean_v2/box_v2`) and `M7Policy`
     (OmniGrow) checkpoints across every entrypoint.
"""
from __future__ import annotations

import collections
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from aio.blind_audit import _check_sim_isolation
from aio.m4.control_v1 import INTERFACE_VERSION
from aio.m6.controller import (
    AIOM6ControlV1Session,
    AIOM6PublicController,
    M6_ADAPTER_VERSION,
    is_m7_deep_checkpoint_payload,
    load_m6_controller,
    load_m6_or_m7_deep_checkpoint,
)
from aio.m6.model import M6_ARCH_VERSION, M6Config, M6Policy, save_deploy_checkpoint
from aio.m7.controller import M7_ADAPTER_VERSION
from aio.m7.deep_policy import (
    M7_DEEP_ARCH_VERSION,
    M7DeepConfig,
    M7DeepPolicy,
    M7DeepState,
    m7_deep_model_name,
    m7_deep_param_count,
    save_m7_deep_checkpoint,
)
from aio.m7.model import M7_ARCH_VERSION, M7Config, M7Policy, save_m7_checkpoint
from hflash.bench.audit import _contains_forbidden_ref
from hflash.bench.plugin import build_controller
from hflash.core.step import observe, reset, step as hflash_step
from hflash.plants import prior as PR

import scripts.audit_real_plant_replay as audit
import scripts.certify_release as cr


class _ScalarReadCounter(TorchDispatchMode):
    """Runtime guard asserting exact zero `aten._local_scalar_dense` (`.item()`) host-device syncs."""

    def __init__(self) -> None:
        super().__init__()
        self.counts: collections.Counter[str] = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.counts["scalar_read"] += 1
        return func(*args, **(kwargs or {}))


def _make_tiny_m7_deep(
    seed: int = 8101,
    *,
    obs_version: str = "clean_v2",
    action_space: str = "box_v2",
    skip_cv_tail: bool = True,
) -> M7DeepPolicy:
    torch.manual_seed(seed)
    cfg = M7DeepConfig(
        size="custom",
        d_ch=32,
        d_edge=16,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        max_lag=16,
        temp_window=8,
        obs_version=obs_version,
        action_space=action_space,
        skip_cv_tail=skip_cv_tail,
    )
    pol = M7DeepPolicy(cfg).eval()
    g = torch.Generator().manual_seed(seed + 17)
    with torch.no_grad():
        pol.mu_head[3].weight.normal_(0.0, 0.25, generator=g)
        if pol.latent_readout is not None:
            pol.latent_readout.delta_a_head.weight.normal_(0.0, 0.10, generator=g)
        if pol.ms_ema is not None:
            pol.ms_ema.out_proj.weight.normal_(0.0, 0.05, generator=g)
        if pol.mid_edge_refiner is not None:
            pol.mid_edge_refiner.gate_proj.weight.normal_(0.0, 0.05, generator=g)
        for blk in pol.blocks:
            blk.edge_to_bias_c2m.weight.normal_(0.0, 0.05, generator=g)
            blk.edge_to_bias_m2c.weight.normal_(0.0, 0.05, generator=g)
            if blk.two_hop is not None:
                blk.two_hop.head_mm.weight.normal_(0.0, 0.08, generator=g)
                blk.two_hop.head_cc.weight.normal_(0.0, 0.08, generator=g)
    return pol.eval()


def _make_tiny_m6(seed: int = 8201, *, obs_version: str = "clean_v2", action_space: str = "box_v2") -> M6Policy:
    torch.manual_seed(seed)
    cfg = M6Config(
        size="custom",
        d_ch=32,
        d_edge=16,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        max_lag=16,
        temp_window=8,
        selective_graph=(obs_version == "clean_v2"),
        edge_gate_mode=("softmax_sink" if obs_version == "clean_v2" else "sigmoid_sq"),
        obs_version=obs_version,
        action_space=action_space,
    )
    pol = M6Policy(cfg).eval()
    g = torch.Generator().manual_seed(seed + 19)
    with torch.no_grad():
        pol.mu_head[3].weight.normal_(0.0, 0.25, generator=g)
    return pol.eval()


def _make_tiny_m7_omnigrow(seed: int = 8301) -> M7Policy:
    torch.manual_seed(seed)
    base_cfg: dict[str, Any] = {
        "d": 32,
        "n_layers": 1,
        "n_heads": 2,
        "d_pair": 8,
        "n_plan_iters": 1,
        "window": 16,
        "lags": [1, 2, 4, 8],
        "max_lag": 8,
        "slew_coord_version": "nominal_v2",
    }
    cfg = M7Config(
        size="custom",
        d_grow=32,
        d_edge=16,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        temp_every=1,
        temp_window=16,
        max_lag=8,
        base_cfg=base_cfg,
    )
    pol = M7Policy(cfg).eval()
    g = torch.Generator().manual_seed(seed + 23)
    with torch.no_grad():
        pol.grow.grow_mu_out.weight.normal_(0.0, 0.20, generator=g)
    return pol.eval()


def _save_m7_deep_variant(pol: M7DeepPolicy, path: Path, variant: str) -> Path:
    """Save an `M7DeepPolicy` checkpoint in each supported deploy/trainer payload format."""
    sd = {k: v.detach().cpu() for k, v in pol.state_dict().items()}
    if variant == "canonical":
        return save_m7_deep_checkpoint(pol, path, checkpoint_step=77)
    if variant == "arch_m7_deep_model":
        torch.save(
            {
                "arch": "m7_deep",
                "m7_deep_cfg": pol.cfg.to_dict(),
                "model": sd,
                "checkpoint_step": 77,
            },
            path,
        )
        return path
    if variant == "arch_m7_deep_policy_sd":
        torch.save(
            {
                "arch": "m7_deep",
                "m7_deep_cfg": pol.cfg.to_dict(),
                "policy_state_dict": sd,
                "step": 77,
            },
            path,
        )
        return path
    if variant == "arch_m7_deep_model_sd_compiled":
        torch.save(
            {
                "arch": "m7_deep",
                "m7_deep_cfg": pol.cfg.to_dict(),
                "model_state_dict": {f"_orig_mod.{k}": v for k, v in sd.items()},
                "checkpoint_step": 77,
            },
            path,
        )
        return path
    if variant == "cfg_only_no_arch":
        torch.save(
            {
                "m7_deep_cfg": pol.cfg.to_dict(),
                "model": sd,
            },
            path,
        )
        return path
    raise ValueError(f"Unknown checkpoint variant: {variant!r}")


_ALL_M7_DEEP_VARIANTS = (
    "canonical",
    "arch_m7_deep_model",
    "arch_m7_deep_policy_sd",
    "arch_m7_deep_model_sd_compiled",
    "cfg_only_no_arch",
)


# ==============================================================================
# 1. `AIOM6PublicController.from_checkpoint` & `load_m6_controller` Autoload
# ==============================================================================
@pytest.mark.parametrize("variant", _ALL_M7_DEEP_VARIANTS)
def test_public_controller_autoload_all_m7_deep_formats_zero_sync_and_compact_ms(
    tmp_path: Path, variant: str
) -> None:
    """Verify every `M7DeepPolicy` checkpoint format auto-loads cleanly with `weights_only=True`,
    hoisted `compact_ms=True`, exact `0` per-tick scalar syncs, `1` fwd pass/tick, and `0` sim refs."""
    pol = _make_tiny_m7_deep(seed=8110)
    ckpt = _save_m7_deep_variant(pol, tmp_path / f"m7d_{variant}.pt", variant)

    # Confirm payload auto-detection
    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert is_m7_deep_checkpoint_payload(raw) is True

    # Load via AIOM6PublicController.from_checkpoint(..., weights_only=True)
    ctl = AIOM6PublicController.from_checkpoint(ckpt, device="cpu", units="physical", compact_ms=True, weights_only=True)
    ctl_dual = AIOM6PublicController.from_checkpoint(ckpt, device="cpu", units="physical", compact_ms=False, weights_only=True)
    ctl_ref = AIOM6PublicController(pol, device="cpu", units="physical", compact_ms=True)

    assert isinstance(ctl.policy, M7DeepPolicy)
    assert ctl.PRIVILEGED is False
    assert _contains_forbidden_ref(ctl) is None
    assert _check_sim_isolation(ctl) is None
    assert ctl.checkpoint_meta["arch"] == M7_DEEP_ARCH_VERSION
    assert ctl.checkpoint_meta["model_name"] == m7_deep_model_name(pol)
    assert ctl.checkpoint_meta["params"] == m7_deep_param_count(pol)

    # Exact bit-for-bit weight round-trip
    for k, v in pol.state_dict().items():
        assert torch.equal(ctl.policy.state_dict()[k], v), f"Weight mismatch on {k}"

    # Verify single forward pass/tick, hoisted compact_ms=True (Ms == M), <1e-5 compact/dual parity,
    # bit-exact parity with direct in-memory policy, and exact 0 per-tick scalar syncs!
    batch = PR.build(2, seed=8115, dims=(6, 3, 1, 1), family="standard_v2", device="cpu", permute_slots=True)
    st = reset(batch, calm=True)
    spec = batch.public_spec(units="physical", unpaired=False)
    ctl.reset(spec)
    ctl_dual.reset(spec)
    ctl_ref.reset(spec)

    orig_step = ctl.policy.step
    fwd_cnt = {"n": 0}

    def _counted_step(*args: Any, **kwargs: Any) -> Any:
        fwd_cnt["n"] += 1
        return orig_step(*args, **kwargs)

    ctl.policy.step = _counted_step  # type: ignore[method-assign]
    try:
        obs_list = []
        st_sim = st.clone()
        for k in range(6):
            obs_list.append(observe(batch, st_sim, k, units="physical", unpaired=False))
            st_sim, _ = hflash_step(
                batch, st_sim, torch.zeros((batch.n, batch.nmv), dtype=batch.dtype), k, calm=True, unpermute=True
            )

        pairs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        with _ScalarReadCounter() as sc:
            for k, obs in enumerate(obs_list):
                fwd_cnt["n"] = 0
                if k == 0:
                    ctl.observe_external_step(obs, torch.zeros((batch.n, batch.nmv)))
                    ctl_dual.observe_external_step(obs, torch.zeros((batch.n, batch.nmv)))
                    ctl_ref.observe_external_step(obs, torch.zeros((batch.n, batch.nmv)))
                    assert fwd_cnt["n"] == 1
                else:
                    a_c = ctl.act(obs)
                    a_d = ctl_dual.act(obs)
                    a_ref = ctl_ref.act(obs)
                    assert fwd_cnt["n"] == 1
                    assert ctl._episode_compact_ms is True
                    assert isinstance(ctl._m6_state, M7DeepState)
                    assert ctl._m6_state.ms_slots == batch.nmv
                    assert isinstance(ctl_dual._m6_state, M7DeepState)
                    assert ctl_dual._m6_state.ms_slots == 2 * batch.nmv
                    pairs.append((a_c, a_d, a_ref))
        assert sc.counts["scalar_read"] == 0, f"Unexpected scalar syncs in compact M7Deep act(): {dict(sc.counts)}"
        for a_c, a_d, a_ref in pairs:
            assert torch.equal(a_c, a_ref), "Loaded checkpoint must match in-memory policy bit-for-bit"
            assert float((a_c - a_d).abs().max().item()) < 1e-5

        # Also verify device-tensor-fallback (`bfloat16` gain_sign): <= 1 hoisted read at tick 0, exact 0 on ticks 1..T-1
        ctl.reset(spec)
        obs_bf16 = [{**o, "gain_sign": o["gain_sign"].to(torch.bfloat16)} for o in obs_list]
        with _ScalarReadCounter() as sc_t0:
            _ = ctl.act(obs_bf16[0])
        assert ctl._episode_compact_ms is True
        assert sc_t0.counts["scalar_read"] <= 1
        with _ScalarReadCounter() as sc_steady:
            for obs in obs_bf16[1:]:
                _ = ctl.act(obs)
        assert sc_steady.counts["scalar_read"] == 0, (
            f"Expected exact 0 per-tick syncs on ticks 1..T-1, got {dict(sc_steady.counts)}"
        )

        # Verify restart, clear_context, resume, and blind auto-dual fallback
        ctl.restart(torch.tensor([True, False]))
        a_rst = ctl.act(obs_list[-1])
        assert torch.isfinite(a_rst).all()
        ctl.clear_context(keep_plant_memory=True)
        a_clr = ctl.act(obs_list[-1])
        assert torch.isfinite(a_clr).all()
        ctl.resume(spec)
        a_res = ctl.act(obs_list[-1])
        assert torch.isfinite(a_res).all()

        # Blind mode auto-disables compact_ms -> Ms == 2*M bit-exact with compact_ms=False
        spec_blind = batch.public_spec(units="physical", unpaired=True)
        ctl.reset(spec_blind)
        ctl_dual.reset(spec_blind)
        obs_b = observe(batch, st, 0, units="physical", unpaired=True)
        a_bc = ctl.act(obs_b)
        a_bd = ctl_dual.act(obs_b)
        assert ctl._episode_compact_ms is False
        assert ctl._m6_state is not None and ctl._m6_state.ms_slots == 2 * batch.nmv
        assert torch.equal(a_bc, a_bd)
    finally:
        ctl.policy.step = orig_step  # type: ignore[method-assign]


def test_public_controller_plugin_factory_and_fail_closed_security_guards(tmp_path: Path) -> None:
    """Verify `load_m6_controller`, `build_controller`, and fail-closed rejection of unsafe inputs."""
    pol = _make_tiny_m7_deep(seed=8120)
    ckpt = _save_m7_deep_variant(pol, tmp_path / "m7d_plugin.pt", "arch_m7_deep_model")

    ctl, meta = load_m6_controller(ckpt, device="cpu", compact_ms=True, weights_only=True)
    assert isinstance(ctl.policy, M7DeepPolicy)
    assert meta["arch"] == M7_DEEP_ARCH_VERSION
    assert meta["name"] == m7_deep_model_name(pol)
    assert meta["params"] == m7_deep_param_count(pol)
    assert meta["privileged"] is False
    assert _contains_forbidden_ref(ctl) is None

    ctl_b, meta_b = build_controller("aio.m6.controller:load_m6_controller", arg=str(ckpt), device="cpu")
    assert isinstance(ctl_b, AIOM6PublicController)
    assert isinstance(ctl_b.policy, M7DeepPolicy)
    assert meta_b["arch"] == M7_DEEP_ARCH_VERSION

    # Fail-closed: weights_only=False MUST be rejected
    with pytest.raises(ValueError, match="weights_only=True"):
        AIOM6PublicController.from_checkpoint(ckpt, weights_only=False)
    with pytest.raises(ValueError, match="weights_only=True"):
        load_m6_or_m7_deep_checkpoint(ckpt, weights_only=False)

    # Fail-closed: forbidden training-only top-level section or state_dict key MUST be rejected
    bad_top = tmp_path / "m7d_bad_top.pt"
    torch.save(
        {
            "arch": "m7_deep",
            "m7_deep_cfg": pol.cfg.to_dict(),
            "model": pol.state_dict(),
            "optimizer": {"lr": 1e-3},
        },
        bad_top,
    )
    with pytest.raises(ValueError, match="forbidden training-only section"):
        AIOM6PublicController.from_checkpoint(bad_top, weights_only=True)

    bad_sd = tmp_path / "m7d_bad_sd.pt"
    sd_tainted = dict(pol.state_dict())
    sd_tainted["aux.head.weight"] = torch.zeros(2)
    torch.save(
        {
            "arch": "m7_deep",
            "m7_deep_cfg": pol.cfg.to_dict(),
            "model": sd_tainted,
        },
        bad_sd,
    )
    with pytest.raises(ValueError, match="forbidden training-only key"):
        AIOM6PublicController.from_checkpoint(bad_sd, weights_only=True)


# ==============================================================================
# 2. `AIOM6ControlV1Session.from_checkpoint` (`aio.control/v1` Contract)
# ==============================================================================
@pytest.mark.parametrize("variant", ("canonical", "arch_m7_deep_model", "arch_m7_deep_policy_sd"))
def test_control_v1_session_from_checkpoint_m7_deep_contract_and_idempotency(
    tmp_path: Path, variant: str
) -> None:
    """Verify `AIOM6ControlV1Session.from_checkpoint` loads `M7DeepPolicy` cleanly with
    `0` sim refs, `1` forward pass/new tick, exact idempotency (`0` extra passes), and parity."""
    pol = _make_tiny_m7_deep(seed=8130)
    ckpt = _save_m7_deep_variant(pol, tmp_path / f"m7d_v1_{variant}.pt", variant)
    pt = cr._make_synthetic_control_v1_point_table()

    sess = AIOM6ControlV1Session.from_checkpoint(pt, ckpt, device="cpu", decision_mode="shadow", weights_only=True)
    sess_ref = AIOM6ControlV1Session(pt, policy=pol, device="cpu", decision_mode="shadow")

    assert isinstance(sess.m6_policy, M7DeepPolicy)
    assert sess.PRIVILEGED is False
    assert _contains_forbidden_ref(sess) is None
    assert _check_sim_isolation(sess) is None

    orig_step = sess.m6_policy.step
    cnt = {"n": 0}

    def _counted(*args: Any, **kwargs: Any) -> Any:
        cnt["n"] += 1
        return orig_step(*args, **kwargs)

    sess.m6_policy.step = _counted  # type: ignore[method-assign]
    try:
        t0 = datetime(2026, 12, 30, 0, 0, 0, tzinfo=timezone.utc)
        evs0 = cr._make_synthetic_control_v1_events(t0, seq_base=1, write_allowed_mv0=True)
        sess.ingest(evs0)
        sess_ref.ingest(evs0)

        cnt["n"] = 0
        dec0 = sess.suggest(t0)
        c0 = cnt["n"]
        cnt["n"] = 0
        dec0_rep = sess.suggest(t0)
        c0_rep = cnt["n"]
        dec0_ref = sess_ref.suggest(t0)

        t1 = t0 + timedelta(seconds=10.0)
        evs1 = cr._make_synthetic_control_v1_events(t1, seq_base=20, write_allowed_mv0=False)
        sess.ingest(evs1)
        sess_ref.ingest(evs1)

        cnt["n"] = 0
        dec1 = sess.suggest(t1)
        c1 = cnt["n"]
        dec1_ref = sess_ref.suggest(t1)

        assert [c0, c0_rep, c1] == [1, 0, 1]
        assert dec0 == dec0_rep
        assert dec0["interface_version"] == INTERFACE_VERSION
        assert dec0["adapter_version"] == M6_ADAPTER_VERSION
        assert dec0["input_transform_version"] == M7_DEEP_ARCH_VERSION
        assert dec0["model"] == m7_deep_model_name(pol)
        assert dec0["moves"] == dec0_ref["moves"]
        assert dec1["moves"] == dec1_ref["moves"]

        # Revoked write authorization on mv_valve at t1 MUST fail closed
        mv0_d1 = dec1["moves"]["mv_valve"]
        assert mv0_d1["status"] == "unavailable"
        assert mv0_d1["delta"] is None and mv0_d1["move"] is None
    finally:
        sess.m6_policy.step = orig_step  # type: ignore[method-assign]


# ==============================================================================
# 3. `scripts/certify_release.py --preflight-only` (Gate 1 AST + Purity + Gate 2)
# ==============================================================================
@pytest.mark.parametrize(
    ("variant", "ctl_type"),
    [
        ("canonical", "auto"),
        ("arch_m7_deep_model", "auto"),
        ("arch_m7_deep_policy_sd", "m7_deep"),
        ("arch_m7_deep_model_sd_compiled", "auto"),
    ],
)
def test_certify_release_preflight_only_m7_deep_end_to_end(
    tmp_path: Path, variant: str, ctl_type: str
) -> None:
    """Verify `scripts/certify_release.py --preflight-only` passes Gate 1 + Gate 2 on `M7DeepPolicy`."""
    pol = _make_tiny_m7_deep(seed=8140)
    ckpt = _save_m7_deep_variant(pol, tmp_path / f"cert_m7d_{variant}.pt", variant)
    out_dir = tmp_path / f"cert_out_{variant}"

    rc = cr.main(
        [
            "--checkpoint",
            str(ckpt),
            "--out-dir",
            str(out_dir),
            "--controller-type",
            ctl_type,
            "--preflight-only",
            "--device",
            "cpu",
            "--quiet",
        ]
    )
    assert rc == 0

    report = json.loads((out_dir / "certification_report.json").read_text(encoding="utf-8"))
    assert report["preflight_passed"] is True
    assert report["metadata"]["controller_type"] == "m7_deep"
    assert report["metadata"]["model_name"] == m7_deep_model_name(pol)
    assert report["metadata"]["official_exam_touched"] is False
    assert report["decision"]["verdict"] == "NO-GO"  # fail-closed in preflight_only

    g1 = report["gates"]["gate1_purity_and_contract"]
    assert g1["passed"] is True
    assert g1["checkpoint_purity"]["passed"] is True
    assert g1["checkpoint_purity"]["weights_only_load_ok"] is True
    assert g1["checkpoint_purity"]["n_params"] == m7_deep_param_count(pol)

    # Gate 1 AST deploy audit MUST explicitly cover all 3 new pure-neural deploy modules!
    audited_files = set(g1["ast_zero_formula"]["audited_files"])
    assert g1["ast_zero_formula"]["passed"] is True
    for req_mod in ("aio/m7/deep_policy.py", "aio/m6/edge_pipe_v2.py", "aio/m6/latent_coord_v2.py"):
        assert req_mod in audited_files, f"Missing {req_mod} from Gate 1 AST deploy audit: {sorted(audited_files)}"

    cc = g1["controller_contract"]
    assert cc["passed"] is True
    assert cc["attribute_isolation"]["passed"] is True
    assert cc["attribute_isolation"]["forbidden_sim_ref"] is None
    assert cc["single_forward_pass_ok"] is True
    assert cc["forward_passes_per_tick"] == [1, 1]
    assert cc["write_auth_zeroed_ok"] is True
    assert cc["control_v1"]["passed"] is True
    assert cc["control_v1"]["idempotent"] is True
    assert cc["control_v1"]["write_revoke_enforced"] is True
    assert cc["control_v1"]["forward_passes_per_suggest"] == [1, 0, 1]

    g2 = report["gates"]["gate2_conform_and_refs"]
    assert g2["passed"] is True
    assert g2["conform"]["passed_count"] == 7 and g2["conform"]["total_count"] == 7


@pytest.mark.parametrize(
    "tainted_rel",
    ("aio/m7/deep_policy.py", "aio/m6/edge_pipe_v2.py", "aio/m6/latent_coord_v2.py"),
)
def test_certify_release_gate1_ast_rejects_tainted_m7_deep_deploy_modules(
    tmp_path: Path, tainted_rel: str
) -> None:
    """Negative control: tainting any of the 3 M.7-Deep deploy modules MUST fail Gate 1 AST audit."""
    all_mods = (
        "aio/m6/model.py",
        "aio/m6/controller.py",
        "aio/m4/control_v1.py",
        "aio/m6/edge_pipe_v2.py",
        "aio/m6/latent_coord_v2.py",
        "aio/m7/deep_policy.py",
    )
    for rel in all_mods:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("X = 1\n", encoding="utf-8")

    # Clean mini repo passes
    assert cr.audit_deploy_ast(controller_type="m7_deep", repo_root=tmp_path)["passed"] is True

    # Taint one deploy module with forbidden formula/optimizer/simulator reference
    (tmp_path / tainted_rel).write_text(
        "import scipy.optimize\nfrom hflash.control.baselines import StaticMPC\n",
        encoding="utf-8",
    )
    bad = cr.audit_deploy_ast(controller_type="m7_deep", repo_root=tmp_path)
    assert bad["passed"] is False
    assert any(tainted_rel in v and "scipy.optimize" in v for v in bad["violations"])
    assert any(tainted_rel in v and "StaticMPC" in v for v in bad["violations"])


def test_certify_release_rejects_tainted_m7_deep_checkpoint(tmp_path: Path) -> None:
    """Fail-closed: NaN weight or forbidden key in an `m7_deep` checkpoint MUST fail preflight."""
    pol = _make_tiny_m7_deep(seed=8145)
    sd = {k: v.detach().cpu().clone() for k, v in pol.state_dict().items()}
    first_k = next(iter(sd))
    sd[first_k].view(-1)[0] = float("nan")
    p_nan = tmp_path / "m7d_nan.pt"
    torch.save({"arch": "m7_deep", "m7_deep_cfg": pol.cfg.to_dict(), "model": sd}, p_nan)

    rc = cr.main(["--checkpoint", str(p_nan), "--preflight-only", "--device", "cpu", "--quiet"])
    assert rc == 1


# ==============================================================================
# 4. `scripts/audit_real_plant_replay.py --builtin-scenarios` (All 8 Scenarios)
# ==============================================================================
@pytest.mark.parametrize("variant", ("canonical", "arch_m7_deep_model", "arch_m7_deep_model_sd_compiled"))
def test_audit_real_plant_replay_builtin_scenarios_m7_deep_end_to_end(
    tmp_path: Path, variant: str
) -> None:
    """Verify `scripts/audit_real_plant_replay.py --builtin-scenarios` passes all 8 industrial
    shadow & fail-closed safety scenarios on `M7DeepPolicy` checkpoints."""
    pol = _make_tiny_m7_deep(seed=8150)
    ckpt = _save_m7_deep_variant(pol, tmp_path / f"replay_m7d_{variant}.pt", variant)
    json_out = tmp_path / f"replay_{variant}.json"
    md_out = tmp_path / f"replay_{variant}.md"

    rc = audit.main(
        [
            "--ckpts",
            str(ckpt),
            "--builtin-scenarios",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
            "--quiet",
        ]
    )
    assert rc == 0
    assert json_out.is_file() and md_out.is_file()

    raw_json = json_out.read_text(encoding="utf-8")
    assert "NaN" not in raw_json and "Infinity" not in raw_json
    report = json.loads(raw_json)
    summ = report["summary"]

    assert summ["checkpoints_audited"] == 1
    assert summ["scenarios_audited"] == 8
    assert summ["all_compliance_passed"] is True
    assert summ["all_safety_gates_passed"] is True
    assert summ["all_affine_invariance_passed"] is True
    assert summ["safety_gates_total"] == 6 and summ["safety_gates_passed"] == 6
    assert summ["affine_invariance_total"] == 4 and summ["affine_invariance_passed"] == 4
    assert summ["overall_verdict"] == "PASS"

    assert report["checkpoints"][0]["family"] == "m7_deep"
    assert report["checkpoints"][0]["arch"] == M7_DEEP_ARCH_VERSION
    assert report["checkpoints"][0]["model_name"] == m7_deep_model_name(pol)

    for c_row in report["interface_compliance"]:
        assert c_row["session_class"] == "AIOM6ControlV1Session"
        assert c_row["adapter_version"] == M6_ADAPTER_VERSION
        assert c_row["input_transform_version"] == M7_DEEP_ARCH_VERSION
        assert c_row["privileged_flag_false"] is True
        assert c_row["zero_simulator_refs"] is True
        assert c_row["single_forward_pass_per_tick"] is True
        assert c_row["same_tick_idempotent"] is True
        assert c_row["idempotent_extra_passes"] == 0
        assert c_row["schema_valid"] is True
        assert c_row["bounds_and_slew_respected"] is True
        assert c_row["verdict"] == "PASS"


# ==============================================================================
# 5. Zero Regressions on Existing M.6 (`box_v2` & `slew_v1`) & M.7 Checkpoints
# ==============================================================================
def test_zero_regressions_existing_m6_and_m7_checkpoints_across_all_entrypoints(tmp_path: Path) -> None:
    """Confirm existing M.6 (`box_v2`, `slew_v1`) and M.7 OmniGrow checkpoints continue to
    autoload cleanly with exact arch metadata and mix seamlessly with `M7DeepPolicy`."""
    pol_m6_box = _make_tiny_m6(seed=8210, obs_version="clean_v2", action_space="box_v2")
    pol_m6_slew = _make_tiny_m6(seed=8211, obs_version="m2_legacy", action_space="slew_v1")
    pol_m7 = _make_tiny_m7_omnigrow(seed=8310)
    pol_m7d = _make_tiny_m7_deep(seed=8160)

    p_m6_box = save_deploy_checkpoint(pol_m6_box, tmp_path / "m6_box.pt", checkpoint_step=10)
    p_m6_slew = save_deploy_checkpoint(pol_m6_slew, tmp_path / "m6_slew.pt", checkpoint_step=11)
    p_m7 = save_m7_checkpoint(pol_m7, tmp_path / "m7_omni.pt", checkpoint_step=12)
    p_m7d = _save_m7_deep_variant(pol_m7d, tmp_path / "m7_deep.pt", "arch_m7_deep_model")

    # 1. AIOM6PublicController & AIOM6ControlV1Session still load M.6 checkpoints with M6_ARCH_VERSION
    pt = cr._make_synthetic_control_v1_point_table()
    t0 = datetime(2026, 12, 30, 1, 0, 0, tzinfo=timezone.utc)
    evs0 = cr._make_synthetic_control_v1_events(t0, seq_base=1, write_allowed_mv0=True)
    for p_m6 in (p_m6_box, p_m6_slew):
        ctl = AIOM6PublicController.from_checkpoint(p_m6, device="cpu", weights_only=True)
        assert type(ctl.policy) is M6Policy
        assert ctl.checkpoint_meta["arch"] == M6_ARCH_VERSION
        sess = AIOM6ControlV1Session.from_checkpoint(pt, p_m6, device="cpu", weights_only=True)
        sess.ingest(evs0)
        dec = sess.suggest(t0)
        assert dec["input_transform_version"] == M6_ARCH_VERSION
        assert dec["adapter_version"] == M6_ADAPTER_VERSION

    # AIOM6PublicController must cleanly reject M.7 OmniGrow checkpoints (so bench_v2/auto routes to AIOM7)
    with pytest.raises(ValueError, match="unsupported arch"):
        AIOM6PublicController.from_checkpoint(p_m7, device="cpu", weights_only=True)

    # 2. certify_release.py Gate 1 passes on M.6, M.7 OmniGrow, and M.7-Deep alike
    for p_cand, exp_type in ((p_m6_box, "m6"), (p_m7, "m7"), (p_m7d, "m7_deep")):
        g1 = cr.run_gate1_purity_and_contract(p_cand, controller_type="auto", device="cpu")
        assert g1["passed"] is True, f"Gate 1 failed for {exp_type}: {g1['violations']}"
        assert g1["controller_meta"]["type"] == exp_type

    # 3. audit_real_plant_replay.py runs mixed M.6 + M.7 OmniGrow + M.7-Deep side-by-side cleanly!
    scenarios = audit.build_builtin_scenarios(["paper_flow_sp_step", "expired_sensor_gate"])
    rep = audit.run_real_plant_replay_audit([p_m6_box, p_m7, p_m7d], scenarios, device="cpu")
    assert rep["summary"]["all_compliance_passed"] is True
    assert rep["summary"]["all_safety_gates_passed"] is True
    assert rep["summary"]["all_affine_invariance_passed"] is True
    assert rep["cross_checkpoint_consistency"]["enabled"] is True

    by_lbl = {c["label"]: (c["family"], c["arch"]) for c in rep["checkpoints"]}
    assert by_lbl == {
        "m6_box": ("m6", M6_ARCH_VERSION),
        "m7_omni": ("m7", M7_ARCH_VERSION),
        "m7_deep": ("m7_deep", M7_DEEP_ARCH_VERSION),
    }
    adapters = {r["checkpoint"]: r["adapter_version"] for r in rep["interface_compliance"]}
    assert adapters == {
        "m6_box": M6_ADAPTER_VERSION,
        "m7_omni": M7_ADAPTER_VERSION,
        "m7_deep": M6_ADAPTER_VERSION,
    }
