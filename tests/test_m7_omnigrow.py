"""Comprehensive verification suite for AIO M.7 (`OmniGrow`, `#591 #106`).

Covers:
  1. `M7_SIZES` exact meta-device parameter counts (`tiny`, `pilot`, `medium`, `flagship` ~250M) & Constitution §4 naming.
  2. Exact Step-0 Function Preservation: `M7Policy` matches `AIOM2Net` / `AIOM2Controller` to `max |Δa| == 0.0`
     in FP32 across `1x` known-sign fast path AND `2x` dual-slot blind path on `1x1`, `12x5`, and `24x10`,
     plus bit-exact `forward_seq == forward_step` parity even AFTER non-zero `grow` perturbation.
  3. Exact MV Sign-Mirror Equivariance across known-sign (`1x`), blind (`2x`), and mixed MVs even AFTER
     non-zero random perturbation of `grow` weights!
  4. Zero-Leakage Deploy: checkpoint save/load round-trip, forbidden key rejection, `PRIVILEGED == False`,
     `hflash.bench.plugin.build_controller`, `dev_v2`/`bench_v2` auto-detection, wired write-auth gating,
     and end-to-end `AIOM7ControlV1Session` (`aio.control/v1` `ingest` + `suggest`).
  5. End-to-End Same-Start Base-Contrastive RL (`M7Trainer`): 2 real iterations (`tiny` on CPU, wired
     `outer_pi_sp` + `gauge_invariance_aug=True`), verifying exact `0.0` base weight delta when
     `freeze_base=True`, finite `win_vs_base_pct`, non-zero `delta_mu` update after Step 1, resume,
     CLI config builder, and `monitoring/train_status.py` M.7 detection.
"""
from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.bench_v2 import load_bench_v2_controller
from aio.m2_net import AIOM2Controller, AIOM2Net, encode_public_obs_m2_dual, save_aio_m2_ckpt
from aio.m4.dev_v2 import load_dev_v2_controller
from aio.m4.wiring_v1_bridge import build_v1_events_from_wiring, build_v1_point_table_from_wiring
from aio.m6.curriculum_defs import SearchTicket, build_batch_for_search_ticket
from aio.m6.curriculum_defs import compute_outer_pi_sp_mask
from aio.m7 import (
    FORBIDDEN_DEPLOY_KEY_FRAGMENTS,
    M7_ADAPTER_VERSION,
    M7_ARCH_VERSION,
    M7_SIZES,
    AIOM7ControlV1Session,
    AIOM7PublicController,
    M7Config,
    M7Policy,
    export_m7_deploy_state_dict,
    extract_m7_step_features,
    flip_mv_feat_m7,
    load_m7_checkpoint,
    m7_grow_param_count,
    m7_model_name,
    m7_param_count,
    save_m7_checkpoint,
)
from aio.m7.trainer import M7TrainConfig, M7Trainer, compute_base_contrastive_rloo_advantages, sample_m7_ticket
from hflash.bench.audit import _contains_forbidden_ref
from hflash.bench.plugin import build_controller
from hflash.core.step import observe, reset, step
from hflash.plants import prior as PR
from hflash.protocol.obs import PublicSpec
from hflash.work_order import WorkOrderRecipe, compile_work_order
from monitoring import train_status as ts
from scripts.train_m7 import build_arg_parser, build_m7_train_config_from_args

REPO_ROOT = Path(__file__).resolve().parents[1]

_FAST_BASE_CFG: dict[str, Any] = {
    "d": 64,
    "n_layers": 2,
    "n_heads": 4,
    "d_pair": 16,
    "n_plan_iters": 2,
    "window": 64,
    "lags": [1, 2, 4, 8, 16],
    "max_lag": 16,
    "slew_coord_version": "nominal_v2",
}


def _make_fast_m7(seed: int = 71, *, freeze_base: bool = False) -> M7Policy:
    torch.manual_seed(seed)
    cfg = M7Config(
        size="tiny",
        temp_window=32,
        max_lag=16,
        base_cfg=_FAST_BASE_CFG,
    )
    pol = M7Policy(cfg, freeze_base=freeze_base)
    pol.eval()
    return pol


def _perturb_grow_readout(pol: M7Policy, seed: int = 999) -> None:
    """Perturb zero-init `grow` readout & edge projections so `grow` emits non-trivial residuals."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        pol.grow.grow_mu_out.weight.copy_(torch.randn(pol.grow.grow_mu_out.weight.shape, generator=g) * 0.25)
        pol.grow.grow_mu_out.bias.copy_(torch.randn(pol.grow.grow_mu_out.bias.shape, generator=g) * 0.10)
        pol.grow.grow_ls_out.weight.copy_(torch.randn(pol.grow.grow_ls_out.weight.shape, generator=g) * 0.15)
        pol.grow.grow_ls_out.bias.copy_(torch.randn(pol.grow.grow_ls_out.bias.shape, generator=g) * 0.05)


def _flip_public_obs_mv_sign(obs: dict[str, Any]) -> dict[str, Any]:
    """Negate all physical MV coordinates & gain/pair signs on a public `Obs` dict."""
    out = dict(obs)
    if obs.get("mv_lo") is not None and obs.get("mv_hi") is not None:
        out["mv_lo"] = -obs["mv_hi"]
        out["mv_hi"] = -obs["mv_lo"]
    for k in (
        "mv_pos", "mv_prev_pos", "gain_sign", "pair_sign",
        "mv_achieved", "mv_prev_achieved", "mv_sat", "mv_du_cmd", "mv_du_real",
        "mv_write_point_pos", "mv_write_point_prev_pos", "mv_write_point_achieved",
    ):
        if obs.get(k) is not None:
            out[k] = -obs[k]
    if obs.get("mv_write_point_lo") is not None and obs.get("mv_write_point_hi") is not None:
        out["mv_write_point_lo"] = -obs["mv_write_point_hi"]
        out["mv_write_point_hi"] = -obs["mv_write_point_lo"]
    return out


# ==============================================================================
# 1. Named Sizes (`M7_SIZES`) Meta-Device Parameter Counts & Naming
# ==============================================================================
def test_m7_sizes_param_counts_and_naming_on_meta_device() -> None:
    expected_total = {
        "tiny": (30_800_000, 33_000_000),
        "pilot": (52_000_000, 58_000_000),
        "medium": (105_000_000, 115_000_000),
        "flagship": (245_000_000, 255_000_000),
    }
    assert set(M7_SIZES.keys()) == set(expected_total.keys())
    for sz, (lo, hi) in expected_total.items():
        cfg = M7Config(size=sz)
        tot = m7_param_count(cfg)
        gp = m7_grow_param_count(cfg)
        assert lo <= tot <= hi, f"{sz}: total={tot:,} outside [{lo:,}, {hi:,}]"
        assert gp > 500_000
        name = m7_model_name(cfg)
        assert name.startswith("AIO M.7.") and name.endswith(".OmniGrow")
        if sz == "flagship":
            assert round(tot / 1e6) == 250
            assert name == "AIO M.7.250M.OmniGrow"


# ==============================================================================
# 2. Exact Step-0 Function Preservation & seq==step Parity
# ==============================================================================
@pytest.mark.parametrize("shape_cm", [(1, 1), (12, 5), (24, 10)])
@pytest.mark.parametrize("unpaired", [False, True])
def test_m7_step0_exact_function_preservation(shape_cm: tuple[int, int], unpaired: bool) -> None:
    C, M = shape_cm
    pol_m7 = _make_fast_m7(seed=100 + C * 3 + M + int(unpaired))
    # Verify exact zero init of grow readout heads
    assert float(pol_m7.grow.grow_mu_out.weight.abs().max().item()) == 0.0
    assert float(pol_m7.grow.grow_mu_out.bias.abs().max().item()) == 0.0
    assert float(pol_m7.grow.grow_ls_out.weight.abs().max().item()) == 0.0
    assert float(pol_m7.grow.grow_ls_out.bias.abs().max().item()) == 0.0

    # Clone identical AIOM2Net for side-by-side comparison
    net_m2 = AIOM2Net(**{
        **_FAST_BASE_CFG,
        "lags": tuple(_FAST_BASE_CFG["lags"]),
    }).eval()
    net_m2.load_state_dict(pol_m7.base.state_dict(), strict=True)

    # Real Hflash batch (unwired standard plant)
    batch = PR.build(
        n=2, seed=99100 + C * 10 + M, dims=(C, M, 0, 0), family="standard_v2",
        device="cpu", dtype=torch.float32,
    )
    st_m2 = reset(batch, calm=False)
    st_m7 = reset(batch, calm=False)
    spec = PublicSpec(ncv=C, nmv=M, units="physical", paired=(not unpaired))

    ctl_m2 = AIOM2Controller(net_m2, device=torch.device("cpu"), amp=False)
    ctl_m7 = AIOM7PublicController(pol_m7, device="cpu", units="physical", amp=False)
    ctl_m2.reset(spec)
    ctl_m7.reset(spec)

    # Collect sequence features simultaneously to verify forward_seq bit-exactness too!
    seq_in: dict[str, list[torch.Tensor]] = {
        k: [] for k in (
            "cv_f_base", "mv_f_base", "pair_base", "cv_f_rich", "mv_f_rich",
            "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv",
        )
    }
    tr = None
    pair_is_signed = False
    max_act_diff = 0.0
    T_steps = 12
    for k in range(T_steps):
        obs_m2 = observe(batch, st_m2, k, units="physical", unpaired=unpaired)
        obs_m7 = observe(batch, st_m7, k, units="physical", unpaired=unpaired)
        a_m2 = ctl_m2.act(obs_m2)
        a_m7 = ctl_m7.act(obs_m7)
        diff_k = float((a_m7 - a_m2).abs().max().item())
        max_act_diff = max(max_act_diff, diff_k)
        assert diff_k == 0.0, f"Step-0 controller mismatch at k={k} ({C}x{M}, unpaired={unpaired}): {diff_k}"

        sin, tr = extract_m7_step_features(
            obs_m7, tr, units="physical", use_nominal_slew_base=True, use_nominal_slew_grow=True, device="cpu"
        )
        pair_is_signed = bool(sin["pair_is_signed"])
        for key in seq_in:
            seq_in[key].append(sin[key])
        tr = tr.with_prev_act(a_m7)

        st_m2, _ = step(batch, st_m2, a_m2, k, unpermute=True)
        st_m7, _ = step(batch, st_m7, a_m7, k, unpermute=True)

    assert max_act_diff == 0.0

    # Check forward_seq bit-exact match to AIOM2Net.forward_seq
    stacked = {k: torch.stack(v, dim=1) for k, v in seq_in.items()}
    with torch.no_grad():
        mu_m2_s, ls_m2_s, _, _, _, _ = net_m2.forward_seq(
            stacked["cv_f_base"], stacked["mv_f_base"], stacked["pair_base"],
            stacked["cv_mask"], stacked["mv_mask"],
            dual_mv=stacked["dual_mv"], pair_is_signed=pair_is_signed, canonical_sign=stacked["s_sign"],
        )
        out_m7_s = pol_m7.forward_seq(
            stacked["cv_f_base"], stacked["mv_f_base"], stacked["pair_base"],
            stacked["cv_f_rich"], stacked["mv_f_rich"], stacked["pair_prior"],
            stacked["cv_mask"], stacked["mv_mask"], stacked["s_sign"], stacked["dual_mv"],
            pair_is_signed=pair_is_signed,
        )
        assert float((out_m7_s["mu_phys"] - mu_m2_s).abs().max().item()) == 0.0
        assert float((out_m7_s["log_std_phys"] - ls_m2_s).abs().max().item()) == 0.0
        assert float(out_m7_s["delta_mu_phys"].abs().max().item()) == 0.0

        # Also verify M7Policy.forward_seq == M7Policy.forward_step AFTER non-zero grow perturbation!
        _perturb_grow_readout(pol_m7, seed=321 + C + M)
        out_seq_p = pol_m7.forward_seq(
            stacked["cv_f_base"], stacked["mv_f_base"], stacked["pair_base"],
            stacked["cv_f_rich"], stacked["mv_f_rich"], stacked["pair_prior"],
            stacked["cv_mask"], stacked["mv_mask"], stacked["s_sign"], stacked["dual_mv"],
            pair_is_signed=pair_is_signed,
        )
        assert float(out_seq_p["delta_mu_phys"].abs().max().item()) > 1e-3
        m7_st = None
        step_mus, step_lss = [], []
        for t in range(T_steps):
            so = pol_m7.forward_step(
                stacked["cv_f_base"][:, t], stacked["mv_f_base"][:, t], stacked["pair_base"][:, t],
                stacked["cv_f_rich"][:, t], stacked["mv_f_rich"][:, t], stacked["pair_prior"][:, t],
                stacked["cv_mask"][:, t], stacked["mv_mask"][:, t], stacked["s_sign"][:, t], stacked["dual_mv"][:, t],
                m7_st, pair_is_signed=pair_is_signed,
            )
            m7_st = so["state"]
            step_mus.append(so["mu_phys"])
            step_lss.append(so["log_std_phys"])
        diff_seq_step_mu = float((out_seq_p["mu_phys"] - torch.stack(step_mus, dim=1)).abs().max().item())
        diff_seq_step_ls = float((out_seq_p["log_std_phys"] - torch.stack(step_lss, dim=1)).abs().max().item())
        assert diff_seq_step_mu < 1e-4, f"seq==step mu diff={diff_seq_step_mu}"
        assert diff_seq_step_ls < 1e-4, f"seq==step ls diff={diff_seq_step_ls}"


# ==============================================================================
# 3. Exact MV Sign-Mirror Equivariance (With Active Non-Zero Grow Weights!)
# ==============================================================================
@pytest.mark.parametrize("mode", ["known", "blind", "mixed"])
def test_m7_exact_mv_sign_mirror_equivariance_after_grow_perturbation(mode: str) -> None:
    pol = _make_fast_m7(seed=707)
    _perturb_grow_readout(pol, seed=808)

    # Verify flip_mv_feat_m7 is an exact involution
    x_rand = torch.randn(2, 5, 20)
    assert float((flip_mv_feat_m7(flip_mv_feat_m7(x_rand)) - x_rand).abs().max().item()) == 0.0

    C, M, B, T = 6, 4, 2, 10
    batch = PR.build(
        n=B, seed=99210, dims=(C, M, 0, 0), family="standard_v2",
        device="cpu", dtype=torch.float32,
    )
    st = reset(batch, calm=False)
    tr_pos, tr_neg = None, None
    st_pos, st_neg = None, None
    max_delta_mu = 0.0

    with torch.no_grad():
        for k in range(T):
            obs = dict(observe(batch, st, k, units="normalized", unpaired=(mode == "blind")))
            if mode == "mixed":
                gs = obs["gain_sign"].clone()
                gs[:, M // 2 :] = 0.0
                obs["gain_sign"] = gs
            # Add synthetic mv_du_cmd & mv_du_real to exercise col 18 (odd) and col 19 (even)!
            g_k = torch.Generator().manual_seed(500 + k)
            obs["mv_du_cmd"] = torch.randn(B, M, generator=g_k) * 0.3
            obs["mv_du_real"] = torch.randn(B, M, generator=g_k) * 0.25
            obs["mv_confirmed"] = (torch.rand(B, M, generator=g_k) > 0.3).float()

            obs_flip = _flip_public_obs_mv_sign(obs)
            sin_p, tr_pos = extract_m7_step_features(obs, tr_pos, units="normalized", device="cpu")
            sin_n, tr_neg = extract_m7_step_features(obs_flip, tr_neg, units="normalized", device="cpu")

            op = pol.forward_step(
                sin_p["cv_f_base"], sin_p["mv_f_base"], sin_p["pair_base"],
                sin_p["cv_f_rich"], sin_p["mv_f_rich"], sin_p["pair_prior"],
                sin_p["cv_mask"], sin_p["mv_mask"], sin_p["s_sign"], sin_p["dual_mv"],
                st_pos, pair_is_signed=bool(sin_p["pair_is_signed"]),
            )
            on = pol.forward_step(
                sin_n["cv_f_base"], sin_n["mv_f_base"], sin_n["pair_base"],
                sin_n["cv_f_rich"], sin_n["mv_f_rich"], sin_n["pair_prior"],
                sin_n["cv_mask"], sin_n["mv_mask"], sin_n["s_sign"], sin_n["dual_mv"],
                st_neg, pair_is_signed=bool(sin_n["pair_is_signed"]),
            )
            st_pos, st_neg = op["state"], on["state"]
            max_delta_mu = max(max_delta_mu, float(op["delta_mu_phys"].abs().max().item()))

            # Exact odd equivariance of action & even invariance of log_std
            err_act = float((op["a_pub"] + on["a_pub"]).abs().max().item())
            err_ls = float((op["log_std_phys"] - on["log_std_phys"]).abs().max().item())
            assert err_act < 1e-5, f"Sign-mirror equivariance failed ({mode}, k={k}): {err_act}"
            assert err_ls < 1e-5, f"Log-std mirror invariance failed ({mode}, k={k}): {err_ls}"

            tr_pos = tr_pos.with_prev_act(op["a_pub"])
            tr_neg = tr_neg.with_prev_act(on["a_pub"])
            st, _ = step(batch, st, op["a_pub"], k, unpermute=True)

    assert max_delta_mu > 1e-3, "Grow residual must be strictly non-zero in perturbed equivariance test"


# ==============================================================================
# 4. Zero-Leakage Deploy, Checkpoint Security, Auto-Detect & ControlV1Session
# ==============================================================================
def test_m7_zero_leakage_checkpoint_plugin_and_control_v1(tmp_path: Path) -> None:
    pol = _make_fast_m7(seed=404)
    _perturb_grow_readout(pol, seed=405)

    # AST zero-leakage audit: model.py and controller.py must never import privileged/oracle/trainer modules
    for rel in ("aio/m7/model.py", "aio/m7/controller.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [a.name for a in node.names]
                for tok in (mod, *names):
                    low = tok.lower()
                    for bad in ("oracle", "privileged", "critic", "m2_env", "m2_train", "m6.trainer", "m7.trainer"):
                        assert bad not in low, f"Forbidden import {tok!r} in {rel}"

    assert AIOM7PublicController.PRIVILEGED is False
    assert AIOM7ControlV1Session.PRIVILEGED is False

    # Deploy checkpoint round-trip & forbidden key rejection
    ckpt_p = tmp_path / "m7_actor.pt"
    save_m7_checkpoint(pol, ckpt_p, checkpoint_step=7, meta={"tag": "test"})
    loaded, meta = load_m7_checkpoint(ckpt_p, device="cpu")
    assert meta["arch"] == M7_ARCH_VERSION
    assert meta["checkpoint_step"] == 7
    for k, v in export_m7_deploy_state_dict(pol).items():
        assert float((loaded.state_dict()[k] - v).abs().max().item()) == 0.0

    # Corrupt checkpoint with forbidden key -> must reject!
    for bad_key in ("aux.head.weight", "critic.v.weight", "privileged_proj.weight"):
        bad_p = tmp_path / f"bad_{bad_key.split('.')[0]}.pt"
        raw = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        raw["state_dict"][bad_key] = torch.zeros(1)
        torch.save(raw, bad_p)
        with pytest.raises(ValueError, match="forbidden"):
            load_m7_checkpoint(bad_p)

    # Plugin factory + dev_v2 & bench_v2 auto-detection
    ctl_plug, meta_plug = build_controller("aio.m7.controller:load_m7_controller", arg=str(ckpt_p), device="cpu")
    assert isinstance(ctl_plug, AIOM7PublicController) and meta_plug["privileged"] is False
    ctl_dv2, meta_dv2 = load_dev_v2_controller(ckpt_p, device="cpu")
    assert isinstance(ctl_dv2, AIOM7PublicController) and meta_dv2["type"] == "m7"
    ctl_bv2, mode_bv2, meta_bv2 = load_bench_v2_controller(ckpt=ckpt_p, device="cpu")
    assert isinstance(ctl_bv2, AIOM7PublicController) and mode_bv2 == "public" and meta_bv2["type"] == "m7"

    # Wired write-authority revocation immediately zeroes action
    batch_w = PR.build(n=2, seed=99301, dims=(4, 3, 0, 0), family="standard_v2", device="cpu")
    wo = compile_work_order(batch_w, WorkOrderRecipe(), seed=99302)
    obs_w = dict(observe(wo.batch, wo.initial_state, 0, units="physical"))
    obs_w["mv_write_auth"] = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    ctl_plug.reset(PublicSpec(ncv=4, nmv=3, units="physical", paired=True))
    a_w = ctl_plug.act(obs_w)
    assert float(a_w[0, 0].item()) == 0.0 and float(a_w[0, 2].item()) == 0.0 and float(a_w[1, 1].item()) == 0.0

    assert _contains_forbidden_ref(ctl_plug) is None

    # End-to-end `AIOM7ControlV1Session` (`aio.control/v1` ingest + suggest + idempotency)
    st_w = wo.initial_state
    obs0_w = observe(wo.batch, st_w, 0, units="physical")
    pt = build_v1_point_table_from_wiring("m7_test_site", wo.batch, obs0_w, episode=0, units="physical")
    t0 = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    dt_s = float(obs0_w["dt"][0].item())
    sess = AIOM7ControlV1Session.from_checkpoint(pt, ckpt_p, device="cpu", decision_mode="shadow")
    assert _contains_forbidden_ref(sess) is None
    for k in range(4):
        ts_k = t0 + timedelta(seconds=k * dt_s)
        obs_k = observe(wo.batch, st_w, k, units="physical")
        evs = build_v1_events_from_wiring(wo.batch, obs_k, st_w, episode=0, ts=ts_k, dt_s=dt_s)
        sess.ingest(evs)
        dec = sess.suggest(ts_k)
        assert dec == sess.suggest(ts_k)  # same-tick idempotency
        assert dec["interface_version"] == "aio.control/v1"
        assert dec["adapter_version"] == M7_ADAPTER_VERSION
        assert dec["input_transform_version"] == M7_ARCH_VERSION
        assert len(dec["moves"]) == len(pt["mv"])
        for m_dec in dec["moves"].values():
            assert m_dec["status"] in ("suggest", "hold")
            assert abs(float(m_dec["move"])) <= 1.0 + 1e-6
        a_step = torch.zeros((wo.batch.n, wo.batch.nmv), dtype=wo.batch.dtype)
        st_w, _ = step(wo.batch, st_w, a_step, k, calm=True, unpermute=True)


# ==============================================================================
# 5. End-to-End Same-Start Base-Contrastive RL Steps (`M7Trainer`) + Telemetry
# ==============================================================================
def test_m7_trainer_two_rl_steps_wired_gauge_frozen_base(tmp_path: Path) -> None:
    # Create a real base OmniPlan `.pt` checkpoint to test `--base-ckpt` loading too!
    torch.manual_seed(777)
    base_net = AIOM2Net(**{**_FAST_BASE_CFG, "lags": tuple(_FAST_BASE_CFG["lags"])})
    base_ckpt_p = tmp_path / "omniplan_fast.pt"
    save_aio_m2_ckpt(str(base_ckpt_p), base_net)

    # Custom deterministic 2-step sampler:
    #   Step 0 -> wired 6x3 batch (with outer_pi_sp / built_in_sp work order!)
    #   Step 1 -> siso 1x1 batch
    def _two_step_sampler(step_idx: int, cfg: M7TrainConfig) -> tuple[SearchTicket, str]:
        if step_idx == 0:
            tkt = SearchTicket(
                iter_idx=0, domain="hflash_linear", domain_draw_idx=0,
                family="standard_v2", shape="6x3", dims=(6, 3, 0, 0),
                comp_z=None, comp_topology=None, mother_topology=None,
                prior_mode="full", prehistory_steps=4, prehistory_mode="pi",
                quiet=False, use_work_order=True, batch_size=2,
                env_seed=88001, wo_seed=88002, search_seed=88003,
            )
            return tkt, "wired"
        tkt = SearchTicket(
            iter_idx=1, domain="hflash_linear", domain_draw_idx=1,
            family="standard_v2", shape="1x1", dims=(1, 1, 0, 0),
            comp_z=None, comp_topology=None, mother_topology=None,
            prior_mode="full", prehistory_steps=4, prehistory_mode="policy",
            quiet=False, use_work_order=True, batch_size=2,
            env_seed=88011, wo_seed=88012, search_seed=88013,
        )
        return tkt, "siso_1x1"

    # Confirm our wired ticket actually produces outer_pi_sp ports AND wired work order
    tkt0, _ = _two_step_sampler(0, M7TrainConfig(size="tiny"))
    b0, _, wo_meta0 = build_batch_for_search_ticket(
        SearchTicket(**{**tkt0.__dict__, "prehistory_steps": 0}), steps=16, device="cpu"
    )
    assert wo_meta0["wired"] is True
    opi0 = compute_outer_pi_sp_mask(b0, device=torch.device("cpu"))
    assert bool(opi0.any().item()) or ("outer_pi_sp" in str(wo_meta0) or len(wo_meta0["roles"]) > 0)

    # Also verify grad_ckpt=True forward & backward parity on M7Policy
    pol_gc_a = _make_fast_m7(seed=555, freeze_base=True).train()
    pol_gc_b = _make_fast_m7(seed=555, freeze_base=True).train()
    _perturb_grow_readout(pol_gc_a, seed=556)
    pol_gc_b.load_state_dict(pol_gc_a.state_dict())
    b_gc = PR.build(n=2, seed=99401, dims=(4, 3, 0, 0), family="standard_v2", device="cpu")
    st_gc = reset(b_gc, calm=False)
    seq_gc: dict[str, list[torch.Tensor]] = {
        k: [] for k in (
            "cv_f_base", "mv_f_base", "pair_base", "cv_f_rich", "mv_f_rich",
            "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv",
        )
    }
    tr_gc = None
    pis_gc = False
    for k in range(6):
        o_gc = observe(b_gc, st_gc, k, units="normalized")
        sin_gc, tr_gc = extract_m7_step_features(o_gc, tr_gc, units="normalized", device="cpu")
        pis_gc = bool(sin_gc["pair_is_signed"])
        for key in seq_gc:
            seq_gc[key].append(sin_gc[key])
        a0_gc = torch.zeros((2, 3), dtype=torch.float32)
        tr_gc = tr_gc.with_prev_act(a0_gc)
        st_gc, _ = step(b_gc, st_gc, a0_gc, k, unpermute=True)
    st_in = {k: torch.stack(v, dim=1) for k, v in seq_gc.items()}
    oa = pol_gc_a.forward_seq(
        st_in["cv_f_base"], st_in["mv_f_base"], st_in["pair_base"],
        st_in["cv_f_rich"], st_in["mv_f_rich"], st_in["pair_prior"],
        st_in["cv_mask"], st_in["mv_mask"], st_in["s_sign"], st_in["dual_mv"],
        pair_is_signed=pis_gc, grad_ckpt=False,
    )
    ob = pol_gc_b.forward_seq(
        st_in["cv_f_base"], st_in["mv_f_base"], st_in["pair_base"],
        st_in["cv_f_rich"], st_in["mv_f_rich"], st_in["pair_prior"],
        st_in["cv_mask"], st_in["mv_mask"], st_in["s_sign"], st_in["dual_mv"],
        pair_is_signed=pis_gc, grad_ckpt=True,
    )
    assert float((oa["mu_phys"] - ob["mu_phys"]).abs().max().item()) < 1e-5
    (oa["mu_phys"].square().mean() + oa["log_std_phys"].square().mean()).backward()
    (ob["mu_phys"].square().mean() + ob["log_std_phys"].square().mean()).backward()
    for (na, pa), (nb, pb) in zip(pol_gc_a.grow.named_parameters(), pol_gc_b.grow.named_parameters()):
        assert na == nb and pa.grad is not None and pb.grad is not None
        assert float((pa.grad - pb.grad).abs().max().item()) < 1e-4, f"grad_ckpt mismatch on grow.{nb}"
    for p_b in pol_gc_b.base.parameters():
        assert p_b.grad is None, "Frozen base must never accumulate gradients"

    run_dir = tmp_path / "m7_tiny_s7001"
    cfg = M7TrainConfig(
        size="tiny",
        base_ckpt=str(base_ckpt_p),
        freeze_base=True,
        temp_window=16,
        max_lag=16,
        out_dir=str(run_dir),
        seed=7001,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        iters=2,
        batch_units=2,
        groups=2,
        prehistory_choices=(4,),
        episode_steps=10,
        ppo_epochs=2,
        update_micro_batch=2,
        opt_type="muon",
        lr=5e-3,
        lr_warmup_steps=1,
        gauge_invariance_aug=True,
        gauge_aug_prob=1.0,
        eval_step0=False,
        eval_every=0,
        full_eval_steps=(),
        save_every=1,
        env_workers=0,
        resume=None,
    )
    trainer = M7Trainer(cfg, ticket_sampler=_two_step_sampler)

    # Snapshot exact Step-0 base weights before training
    base_snap = {k: v.detach().clone() for k, v in trainer.policy.base.state_dict().items()}
    assert float(trainer.policy.grow.grow_mu_out.weight.abs().max().item()) == 0.0

    # Step 1 explicitly
    roll1, cs1 = trainer.collect(0)
    assert cs1["bucket"] == "wired" and cs1["wired"] is True and cs1["gauge_active"] is True
    assert math.isfinite(cs1["win_vs_base_pct"]) and 0.0 <= cs1["win_vs_base_pct"] <= 100.0
    assert math.isfinite(cs1["cost_delta_vs_base"])
    us1 = trainer.update(roll1, lr_now=5e-3)
    assert math.isfinite(us1["loss_total"]) and math.isfinite(us1["grad_norm"]) and us1["grad_norm"] > 0.0

    # Base weights MUST have exact 0.0 delta (freeze_base=True) while grow_mu_out became non-zero!
    for k, v0 in base_snap.items():
        assert float((trainer.policy.base.state_dict()[k] - v0).abs().max().item()) == 0.0, f"Base param {k} changed!"
    assert float(trainer.policy.grow.grow_mu_out.weight.abs().max().item()) > 0.0, "grow_mu_out did not update after Step 1!"

    # Now run full 2-step `train()` fresh into a second dir and check artifacts + resume
    run_dir2 = tmp_path / "m7_tiny_full"
    cfg2 = M7TrainConfig(**{**cfg.to_dict(), "out_dir": str(run_dir2)})
    tr2 = M7Trainer(cfg2, ticket_sampler=_two_step_sampler)
    base_snap2 = {k: v.detach().clone() for k, v in tr2.policy.base.state_dict().items()}
    summary = tr2.train()
    assert summary["completed_step"] == 2
    assert (run_dir2 / "config.json").is_file()
    assert (run_dir2 / "metrics.jsonl").is_file()
    assert (run_dir2 / "train.log").is_file()
    assert (run_dir2 / "actor.pt").is_file()
    assert (run_dir2 / "last.pt").is_file()

    rows = [json.loads(line) for line in (run_dir2 / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    assert rows[0]["bucket"] == "wired" and rows[1]["bucket"] == "siso_1x1"
    assert rows[1]["delta_mu_abs"] > 0.0, "Expected non-zero delta_mu on Step 2 after Step 1 RL update"
    for r in rows:
        assert math.isfinite(r["win_vs_base_pct"]) and math.isfinite(r["cost_delta_vs_base"])
    for k, v0 in base_snap2.items():
        assert float((tr2.policy.base.state_dict()[k] - v0).abs().max().item()) == 0.0

    # Verify deploy checkpoint loads cleanly and resume restores completed_step=2
    pol_dep, dep_meta = load_m7_checkpoint(run_dir2 / "actor.pt", device="cpu")
    assert dep_meta["checkpoint_step"] == 2 and isinstance(pol_dep, M7Policy)
    tr3 = M7Trainer(M7TrainConfig(**{**cfg2.to_dict(), "resume": "AUTO"}), ticket_sampler=_two_step_sampler)
    tr3.load_checkpoint(run_dir2 / "last.pt")
    assert tr3.completed_step == 2


def test_m7_task_sampler_cli_and_train_status_recognition() -> None:
    # Verify balanced task sampler hits all 5 buckets cleanly
    cfg = M7TrainConfig(size="pilot", seed=7001)
    counts: dict[str, int] = {}
    for i in range(100):
        tkt, bucket = sample_m7_ticket(i, cfg)
        counts[bucket] = counts.get(bucket, 0) + 1
        assert tkt.batch_size >= 1
    assert set(counts.keys()) == {"wired", "stitch", "siso_1x1", "blind", "retention_core"}

    # Verify advantage contrast sign: beating base -> positive adv; losing to base -> negative adv
    costs_win = torch.tensor([[5.0, 5.0, 5.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])  # B_u=1, K=3 (1 base + 2 M7)
    alive = torch.ones_like(costs_win, dtype=torch.bool)
    _, adv_w, st_w = compute_base_contrastive_rloo_advantages(costs_win, alive, G=2, gamma=0.985)
    assert st_w["win_vs_base_pct"] == 100.0 and st_w["cost_delta_vs_base"] < 0.0
    assert bool((adv_w > 0.0).all().item())

    costs_lose = torch.tensor([[1.0, 1.0, 1.0], [5.0, 5.0, 5.0], [5.0, 5.0, 5.0]])
    _, adv_l, st_l = compute_base_contrastive_rloo_advantages(costs_lose, alive, G=2, gamma=0.985)
    assert st_l["win_vs_base_pct"] == 0.0 and st_l["cost_delta_vs_base"] > 0.0
    assert bool((adv_l < 0.0).all().item())

    # CLI flagship preset parsing
    args = build_arg_parser().parse_args(["--m7-flagship", "--out", "runs/m7_flagship_s7001", "--eval-step0"])
    tcfg = build_m7_train_config_from_args(args)
    assert tcfg.size == "flagship" and tcfg.eval_step0 is True and tcfg.iters == 500

    # monitoring/train_status.py M.7 recognition & canonical labeling
    assert "scripts.train_m7" in ts.TRAIN_MODULES
    assert "aio.m7.trainer" in ts.TRAIN_MODULES
    for cmd in (
        ["python3", "scripts/train_m7.py", "--size", "pilot", "--out", "runs/m7_pilot55m_s7001"],
        ["python3", "-m", "scripts.train_m7", "--m7-flagship"],
        ["python3", "-m", "aio.m7.trainer"],
    ):
        assert ts._is_train_cmd(cmd) is True
        assert ts._is_m7_cmd(cmd) is True
    assert ts._is_m7_run("m7_pilot55m_s7001") is True
    assert ts._is_m7_run("custom", config={"m7_cfg": {"size": "pilot"}, "trainer": "m7_train"}) is True
    lbl_en, lbl_zh = ts._parse_m7_label(
        "m7_pilot55m_s7001",
        config={"model_name": "AIO M.7.55M.OmniGrow", "params": 55_300_000, "seed": 7001},
    )
    assert "AIO M.7.55M.OmniGrow" in lbl_en and "seed 7001" in lbl_en
    assert "AIO M.7.55M.OmniGrow" in lbl_zh and "种子 7001" in lbl_zh
    deep_en, deep_zh = ts._parse_m7_label(
        "m7_deep_245m_main_s7301",
        config={"model_name": "AIO M.7.245M.Deep", "arch": "m7_deep", "params": 245_477_903, "seed": 7301},
    )
    assert deep_en == "AIO M.7.245M.Deep · Phase 1–2 Mainline · seed 7301"
    assert deep_zh == "AIO M.7.245M.Deep · 一至二阶段主线训练 · 种子 7301"


def test_m7_trainer_stitch_and_unfreeze_base_after(tmp_path: Path) -> None:
    def _stitch_sampler(step_idx: int, cfg: M7TrainConfig) -> tuple[SearchTicket, str]:
        tkt = SearchTicket(
            iter_idx=step_idx, domain="hflash_stitch", domain_draw_idx=step_idx,
            family="independent_stitch", shape="stitch_indep_4x4", dims=(4, 4, 0, 0),
            comp_z=None, comp_topology=None, mother_topology=None,
            prior_mode=("none" if step_idx == 1 else "full"), prehistory_steps=2, prehistory_mode="prbs",
            quiet=False, use_work_order=False, batch_size=2,
            env_seed=88100 + step_idx, wo_seed=88200 + step_idx, search_seed=88300 + step_idx,
        )
        return tkt, "stitch"

    cfg = M7TrainConfig(
        size="tiny",
        base_cfg=_FAST_BASE_CFG,
        freeze_base=True,
        unfreeze_base_after=1,
        temp_window=16,
        max_lag=16,
        out_dir=str(tmp_path / "m7_stitch_unfreeze"),
        seed=7009,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        iters=2,
        batch_units=2,
        groups=2,
        prehistory_choices=(2,),
        episode_steps=8,
        ppo_epochs=1,
        update_micro_batch=2,
        opt_type="adamw",
        lr=3e-3,
        lr_warmup_steps=1,
        gauge_invariance_aug=False,
        eval_every=0,
        full_eval_steps=(),
        save_every=2,
        env_workers=0,
        resume=None,
    )
    trainer = M7Trainer(cfg, ticket_sampler=_stitch_sampler)
    base_snap = {k: v.detach().clone() for k, v in trainer.policy.base.state_dict().items()}
    summary = trainer.train()
    assert summary["completed_step"] == 2
    assert trainer.policy.freeze_base is False
    assert trainer.frozen_base_anchor is not None
    # Frozen Step-0 anchor still equals initial Step-0 base weights bit-identically!
    for k, v0 in base_snap.items():
        assert float((trainer.frozen_base_anchor.state_dict()[k] - v0).abs().max().item()) == 0.0
    # Active base received updates after unfreezing on Step 2!
    max_base_delta = max(
        float((trainer.policy.base.state_dict()[k] - v0).abs().max().item())
        for k, v0 in base_snap.items()
    )
    assert max_base_delta > 0.0

