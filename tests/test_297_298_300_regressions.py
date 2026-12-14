"""Comprehensive regression & acceptance tests for #297, #298, and #300."""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch

import hflash
from aio.dense_apc import symlog
from aio.dev_val import _state_dict_sha256
from aio.m2_net import CF_M2, MF_M3
from aio.m2_train import (
    TRAIN_RECIPE_SCHEMA,
    diff_train_recipe,
    main as m2_train_main,
)
from aio.m3_net import (
    AIOM3Controller,
    AIOM3Net,
    BELIEF_MAX_DELAY,
    OnlineBeliefModuleM3,
)
from hflash.bench.suites import build_suite_batches
from hflash.protocol.obs import PublicSpec, build_obs
from tests.test_280_exact_resume_vs_fork import _read_jsonl, _tiny_m3_args


# ==============================================================================
# #297: Versioned Training Recipe Contract for `--resume-mode exact` vs `fork`
# ==============================================================================
def test_297_exact_refuses_recipe_changes_without_side_effects_and_allows_operational_flags(
    tmp_path: Path,
) -> None:
    """Reproduces #297 verbatim: same recipe matches continuous bit-for-bit (including
    replay_tickets & grad_digest); changing lr/replay_cap/phase2_max_iter is refused
    BEFORE log trimming or directory mutation; operational flags are allowed."""
    torch.set_num_threads(1)

    cont_dir = tmp_path / "continuous"
    parent_dir = tmp_path / "parent"
    assert m2_train_main(_tiny_m3_args(cont_dir, max_iters=4, save_every=1, prefetch_workers=0)) == 0
    assert m2_train_main(_tiny_m3_args(parent_dir, max_iters=2, save_every=1, prefetch_workers=0)) == 0

    def _last_summary(d: Path) -> dict[str, Any]:
        row = _read_jsonl(d / "metrics.jsonl")[-1]
        ck = torch.load(str(d / "last.pt"), map_location="cpu", weights_only=False)
        rs = ck["resume_state"]
        assert rs["train_recipe_schema"] == TRAIN_RECIPE_SCHEMA
        assert isinstance(rs["train_recipe"], dict)
        return {
            "iter": row["iter"],
            "ticket": row["ticket"],
            "branch_id": row["branch_id"],
            "lr": row["lr"],
            "env_steps": row["env_steps"],
            "grad_steps": row["grad_steps"],
            "batch_sha256": row["batch_sha256"],
            "ep_loss": row["ep_loss"],
            "phase": row["phase"],
            "mode": row["mode"],
            "replay_tickets": row["replay_tickets"],
            "grad_norms": row["grad_norms"],
            "grad_digest": row["grad_digest"],
            "factory": rs["factory_cfg_sha256"],
            "recipe": rs["train_recipe_sha256"],
            "policy": _state_dict_sha256(ck["policy"]),
            "ema": _state_dict_sha256(ck["policy_ema"]),
            "aux": _state_dict_sha256(ck["aux"]),
        }

    ref = _last_summary(cont_dir)

    # 1. Same substantive recipe + varied operational flags (--name, --save-every, --hours, --amp on CPU, --prefetch-workers)
    same_dir = tmp_path / "same_ops"
    shutil.copytree(parent_dir, same_dir)
    assert (
        m2_train_main(
            _tiny_m3_args(
                same_dir,
                max_iters=2,
                save_every=2,
                prefetch_workers=1,
                extra=[
                    "--resume", str(same_dir / "last.pt"),
                    "--resume-mode", "exact",
                    "--name", "AIO M.3.0M.RenamedExact",
                    "--hours", "12.0",
                    "--amp",  # resolves to amp_effective=False on CPU -> semantically identical!
                ],
            )
        )
        == 0
    )
    assert _last_summary(same_dir) == ref

    # 2. Substantive changes (--lr, --replay-cap, --phase2-max-iter) MUST be refused BEFORE touching logs/files
    for key, extra_flags, expected_field in (
        ("lr", ["--lr", "0.00009"], "lr:"),
        ("replay", ["--replay-cap", "1"], "replay_cap:"),
        ("phase", ["--phase2-max-iter", "998"], "phase2_max_iter:"),
    ):
        bad_dir = tmp_path / f"exact_{key}"
        shutil.copytree(parent_dir, bad_dir)
        # Append an uncommitted trailing row to verify refusal happens BEFORE log trimming / backup creation!
        metrics_p = bad_dir / "metrics.jsonl"
        with metrics_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"iter": 99, "note": "sentinel_uncommitted"}) + "\n")
        before_bytes = metrics_p.read_bytes()
        with pytest.raises(ValueError, match="train_recipe_mismatch") as exc_info:
            m2_train_main(
                _tiny_m3_args(
                    bad_dir,
                    max_iters=2,
                    save_every=1,
                    prefetch_workers=0,
                    extra=["--resume", str(bad_dir / "last.pt"), "--resume-mode", "exact", *extra_flags],
                )
            )
        assert expected_field in str(exc_info.value)
        assert metrics_p.read_bytes() == before_bytes, "Refused exact resume mutated metrics.jsonl!"
        assert not (bad_dir / "metrics.jsonl.pre_resume.bak").exists()

        # Also verify a brand-new non-existent --out directory is NOT created on exact refusal
        uncreated = tmp_path / f"uncreated_{key}"
        with pytest.raises(ValueError, match="train_recipe_mismatch"):
            m2_train_main(
                _tiny_m3_args(
                    uncreated,
                    max_iters=1,
                    extra=["--resume", str(parent_dir / "last.pt"), "--resume-mode", "exact", *extra_flags],
                )
            )
        assert not uncreated.exists()


def test_297_auto_mode_forks_with_diffs_and_legacy_v1_compat_level(tmp_path: Path) -> None:
    """`--resume-mode auto` converts recipe mismatch -> explicit fork with parent SHA, new branch_id,
    warm-start optimizer, and field diffs; legacy v1 checkpoints without `train_recipe` get distinct compat level."""
    torch.set_num_threads(1)

    parent_dir = tmp_path / "parent"
    assert m2_train_main(_tiny_m3_args(parent_dir, max_iters=2, save_every=1, prefetch_workers=0)) == 0
    parent_ck = torch.load(str(parent_dir / "last.pt"), map_location="cpu", weights_only=False)
    parent_branch = parent_ck["resume_state"]["branch_id"]

    # 1. `--resume-mode auto` with changed --lr -> forks with field diffs & warm-started opt
    auto_lr_dir = tmp_path / "auto_lr"
    assert (
        m2_train_main(
            _tiny_m3_args(
                auto_lr_dir,
                max_iters=1,
                save_every=1,
                prefetch_workers=0,
                extra=["--resume", str(parent_dir / "last.pt"), "--resume-mode", "auto", "--lr", "0.00009"],
            )
        )
        == 0
    )
    ck_auto = torch.load(str(auto_lr_dir / "last.pt"), map_location="cpu", weights_only=False)
    lin = ck_auto["meta"]["lineage"]
    assert lin["mode"] == "fork"
    assert lin["branch_id"] != parent_branch
    assert lin["parent_branch_id"] == parent_branch
    assert lin["parent_ckpt_sha256"]
    assert lin["opt_restored"] is True
    assert lin["resume_compat_level"] == "recipe_mismatch_fork"
    assert any("lr:" in d for d in lin["recipe_diffs"])

    # 2. Legacy `aio_resume_v1` checkpoint missing `train_recipe`
    legacy_dir = tmp_path / "legacy_v1"
    shutil.copytree(parent_dir, legacy_dir)
    ck_leg = torch.load(str(legacy_dir / "last.pt"), map_location="cpu", weights_only=False)
    ck_leg["resume_state"].pop("train_recipe", None)
    ck_leg["resume_state"].pop("train_recipe_sha256", None)
    ck_leg["resume_state"].pop("train_recipe_schema", None)
    torch.save(ck_leg, str(legacy_dir / "last.pt"))
    if (legacy_dir / "last.prev.pt").exists():
        (legacy_dir / "last.prev.pt").unlink()

    # Exact refuses with explicit legacy compat level
    with pytest.raises(ValueError, match="missing_train_recipe_legacy_v1"):
        m2_train_main(
            _tiny_m3_args(
                tmp_path / "legacy_exact_refused",
                max_iters=1,
                extra=["--resume", str(legacy_dir / "last.pt"), "--resume-mode", "exact"],
            )
        )

    # Auto forks with `legacy_resume_v1_no_recipe` compat level
    legacy_auto_dir = tmp_path / "legacy_auto_fork"
    assert (
        m2_train_main(
            _tiny_m3_args(
                legacy_auto_dir,
                max_iters=1,
                save_every=1,
                prefetch_workers=0,
                extra=["--resume", str(legacy_dir / "last.pt"), "--resume-mode", "auto"],
            )
        )
        == 0
    )
    ck_leg_fork = torch.load(str(legacy_auto_dir / "last.pt"), map_location="cpu", weights_only=False)
    lin_leg = ck_leg_fork["meta"]["lineage"]
    assert lin_leg["mode"] == "fork"
    assert lin_leg["resume_compat_level"] == "legacy_resume_v1_no_recipe"
    assert "missing_train_recipe_legacy_v1" in lin_leg["fork_reasons"]
    assert diff_train_recipe({"a": 1, "b": {"x": 2}}, {"a": 1, "b": {"x": 3}}) == ["b.x: saved=2 != current=3"]


# ==============================================================================
# #298: Zero False Residuals on Multi-Horizon Verification + Scale Change + Bias
# ==============================================================================
def test_298_perfect_predictor_zero_false_residual_seq_step_chunk_and_band_change() -> None:
    """Reproduces #298 verbatim across seq, step, and split chunks; verifies targeted
    bias injection triggers only its own horizon with exact sign; verifies origin-band
    scaling across mid-episode `cv_band` jumps."""
    torch.set_num_threads(1)
    torch.manual_seed(31)
    m = OnlineBeliefModuleM3(32, 8, d_node=16, d_edge=8).eval()

    dy = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 4.0], [3.0, -1.0, -1.0, -1.0], [0.0] * 4, [-3.0, 1.0, 1.0, 1.0]]).repeat(1, 4)
    B, T_dy = dy.shape
    T = T_dy + 1
    y = torch.cat([torch.zeros(B, 1), dy.cumsum(1)], dim=1)
    cv = torch.zeros(B, T, 1, CF_M2)
    cv[:, 1:, 0, 1] = symlog(dy)
    cv[..., 16] = 1.0
    mv = torch.zeros(B, T, 1, MF_M3)
    mv[..., 15] = 1.0
    mask = torch.ones(B, T, 1)
    p = torch.zeros(B, T, 1, 3)
    for i, h in enumerate((1, 4, 16)):
        p[:, :-h, 0, i] = symlog((y[:, h:] - y[:, :-h]).clamp(-20.0, 20.0))

    z0 = torch.zeros(B, T, 1, 32)
    zp0 = torch.zeros(B, T, 1, 1, 8)

    # 1. Exact seq vs step vs split-chunk parity with perfect predictor
    t_cursor = [0]
    p_active = [p]
    h_pred = m.pred_node.register_forward_hook(
        lambda _m, _args, out: m.max_dy * torch.atanh(p_active[0][:, t_cursor[0] : t_cursor[0] + out.shape[1]] / m.max_dy)
    )
    ev_log: list[torch.Tensor] = []
    h_ev = m.cv_ev_proj.register_forward_pre_hook(lambda _m, x: ev_log.append(x[0].detach().clone()))
    try:
        with torch.no_grad():
            # Full sequence
            t_cursor[0] = 0
            ev_log.clear()
            *_, pred_seq, _, end_seq = m.forward_seq(z0, z0, zp0, cv, mv, mask, mask)
            ev_seq = ev_log[0]
            assert float((pred_seq - p).abs().max()) < 1e-6
            assert float(ev_seq[:, -1, 0, :3].abs().max()) < 1e-6, f"False residual at t=16: {ev_seq[:, -1, 0, :3]}"
            assert float(end_seq.z_cv_slow.norm(dim=-1).max()) < 1e-5, f"False slow update: {end_seq.z_cv_slow.norm(dim=-1)}"

            # Step-by-step
            ev_log.clear()
            st = None
            for t in range(T):
                t_cursor[0] = t
                *_, st = m.forward_step(z0[:, t : t + 1], z0[:, t : t + 1], zp0[:, t : t + 1], cv[:, t : t + 1], mv[:, t : t + 1], mask[:, t : t + 1], mask[:, t : t + 1], st)
            ev_step = torch.cat(ev_log, dim=1)
            assert float((ev_seq - ev_step).abs().max()) < 1e-6
            assert float((end_seq.z_cv_slow - st.z_cv_slow).abs().max()) < 1e-6

            # Split chunks (5 + 7 + 5)
            ev_log.clear()
            st_c = None
            for s0, s1 in ((0, 5), (5, 12), (12, 17)):
                t_cursor[0] = s0
                *_, st_c = m.forward_seq(z0[:, s0:s1], z0[:, s0:s1], zp0[:, s0:s1], cv[:, s0:s1], mv[:, s0:s1], mask[:, s0:s1], mask[:, s0:s1], state0=st_c)
            ev_chunk = torch.cat(ev_log, dim=1)
            assert float((ev_seq - ev_chunk).abs().max()) < 1e-6
            assert float((end_seq.z_cv_slow - st_c.z_cv_slow).abs().max()) < 1e-6

            # 2. Targeted +/- bias injection triggers ONLY its own horizon with exact sign
            for h_idx, h_val in enumerate((1, 4, 16)):
                for sign in (+1.0, -1.0):
                    p_bias = p.clone()
                    # Subtract sign*0.5 from prediction -> actual - pred = +sign*0.5
                    p_bias[:, T - 1 - h_val, 0, h_idx] -= sign * 0.5
                    p_active[0] = p_bias
                    t_cursor[0] = 0
                    ev_log.clear()
                    m.forward_seq(z0, z0, zp0, cv, mv, mask, mask)
                    err_last = ev_log[0][0, -1, 0, :3]
                    for j in range(3):
                        if j == h_idx:
                            assert float(err_last[j] * sign) > 0.3, f"Expected sign {sign} on h={h_val}, got {err_last}"
                        else:
                            assert abs(float(err_last[j])) < 1e-6, f"Cross-horizon leak on h={h_val}: {err_last}"

            # 3. Dynamic mid-episode `cv_band` jump (1.0 -> 5.0 at t=8): origin band is preserved!
            band_dyn = torch.ones(B, T, 1)
            band_dyn[:, 8:, 0] = 5.0
            p_dyn = torch.zeros(B, T, 1, 3)
            for i, h in enumerate((1, 4, 16)):
                p_dyn[:, :-h, 0, i] = symlog(((y[:, h:] - y[:, :-h]) / band_dyn[:, :-h, 0]).clamp(-20.0, 20.0))
            p_active[0] = p_dyn
            t_cursor[0] = 0
            ev_log.clear()
            *_, end_dyn = m.forward_seq(
                z0, z0, zp0, cv, mv, mask, mask,
                cv_value=y[:, :, None], cv_band=band_dyn,
            )
            assert float(ev_log[0][:, :, 0, :3].abs().max()) < 1e-6
            assert float(end_dyn.z_cv_slow.norm(dim=-1).max()) < 1e-5
    finally:
        h_pred.remove()
        h_ev.remove()


# ==============================================================================
# #300: Native H-Flash Slow-Analyzer Arrival Clock, Telescoping & Edge Cases
# ==============================================================================
def test_300_native_hflash_slow_analyzer_arrivals_and_action_effect() -> None:
    """Reproduces #300 verbatim on unmodified H-Flash `synth-12x5`: all 43 native slow-analyzer
    age drops (36 changed + 7 constant repeated readings) hit `late_in_win`, zero cold-start
    false triggers, ordinary zero-age arrivals stay exact, and slow arrivals move policy actions."""
    torch.set_num_threads(1)
    torch.manual_seed(31)
    (b,) = build_suite_batches("synth-12x5", n_units=16, n_windows=1, seed=507711, device="cpu")
    net = AIOM3Net(
        d=32, n_layers=1, n_heads=4, d_pair=8, n_plan_iters=1,
        window=16, lags=(1, 2, 4), max_lag=4, use_belief=True,
        d_belief_node=16, d_belief_edge=8,
    ).eval()
    policy = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
    policy.reset(b.public_spec())
    pol_frozen = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
    pol_frozen.reset(b.public_spec())
    pol_frozen.freeze_belief(True)

    log: list[torch.Tensor] = []
    assert net.belief_mod is not None
    hook = net.belief_mod.cv_ev_proj.register_forward_pre_hook(lambda _m, z: log.append(z[0][:, -1].detach().clone()))
    st = hflash.reset(b)
    ages, known, values, act_deltas = [], [], [], []
    try:
        with torch.no_grad():
            for k in range(97):
                o = hflash.observe(b, st, k)
                ages.append(o["cv_age"].clone())
                known.append((o["cv_known"] * o["cv_mask"]).clone())
                values.append(o["cv_value"].clone())
                a_live = policy.act(o)
                a_frz = pol_frozen.act(o)
                act_deltas.append((a_live - a_frz).abs().amax(dim=-1))
                if k < 96:
                    st, _ = hflash.step(b, st, torch.zeros_like(st.u), k)
    finally:
        hook.remove()

    # `pol_frozen` skips `cv_ev_proj` under `freeze_belief=True`, so `log` records one entry per step from `policy`
    ev = torch.stack(log)
    age, ok, y = map(torch.stack, (ages, known, values))
    fresh, late, old = ev[..., 6:9].unbind(-1)

    c = (age[1:] > 0) & (age[1:] < age[:-1]) & (ok[1:] > 0) & (ok[:-1] > 0)
    changed = c & (y[1:] != y[:-1])
    same_val = c & (y[1:] == y[:-1])
    short = changed & (age[1:] <= 8)
    ordinary = (age[1:] == 0) & (ok[1:] > 0)

    assert int(c.sum()) == 43
    assert int(changed.sum()) == 36
    assert int(same_val.sum()) == 7
    assert int(short.sum()) == 12
    assert int(ordinary.sum()) == 7834

    # All 43 native slow-analyzer drops (including 7 constant-value ticks!) hit late_in_win & verify cleanly
    assert int(fresh[1:][c].sum()) == 0
    assert int(late[1:][c].sum()) == 43
    assert int(old[1:][c].sum()) == 0
    assert int((ev[1:, ..., :3][c].abs().sum(-1) > 0).sum()) == 43
    assert int(late[1:][same_val].sum()) == 7
    assert int(late[1:][short].sum()) == 12
    assert int(fresh[1:][ordinary].sum()) == 7834
    assert int((ev[1:, ..., :3][ordinary].abs().sum(-1) > 0).sum()) == 7834

    # Cold-start placeholder ticks on unit 0 row 6 (k=6..12, k-age=-1) MUST NOT trigger any arrival gate!
    assert float(ev[6:13, 0, 6, 6:9].sum()) == 0.0
    # True arrival on unit 0 row 6 at k=13 (age 13->7, t_samp=6) triggers late_in_win ONLY once
    assert ev[13, 0, 6, 6:9].tolist() == [0.0, 1.0, 0.0]
    assert float(ev[14:20, 0, 6, 6:9].sum()) == 0.0

    # Actions actually respond to online belief updates
    assert float(torch.stack(act_deltas)[15:].max()) > 1e-4


def test_300_telescoped_slow_analyzer_zero_bias_oow_dropout_physical_units_and_sample_id() -> None:
    """Verifies: (1) sparse 7-step slow analyzer with exact 1-step predictions produces 0.0 residual
    (never misassigns a 7-step delta to a 4-step prediction), (2) d_lag > BELIEF_MAX_DELAY triggers
    late_oow with zero error & zero slow update, (3) dropout & recovery deduplicates stale readings,
    (4) physical seconds-to-steps conversion via PublicSpec(units='physical'), and (5) explicit cv_sample_id."""
    torch.set_num_threads(1)
    torch.manual_seed(3001)
    m = OnlineBeliefModuleM3(32, 8, d_node=16, d_edge=8).eval()

    # 1. Sparse an_T=7 analyzer over 28 steps: samples collected at t=0, 6, 13, 20 (delivered at k=0, 13, 20, 27)
    T = 28
    B = 1
    y_true = torch.linspace(0.0, 2.7, T)[None, :, None]  # constant +0.1/step
    age_seq = torch.zeros(B, T, 1)
    y_obs = torch.zeros(B, T, 1)
    for k in range(T):
        if k <= 5:
            age_seq[0, k, 0] = float(k)
            y_obs[0, k, 0] = y_true[0, 0, 0]
        elif k <= 12:
            age_seq[0, k, 0] = float(k + 1)  # cold start k - age = -1
            y_obs[0, k, 0] = y_true[0, 0, 0]
        elif k <= 19:
            age_seq[0, k, 0] = float(k - 6)  # t_samp = 6, delivered at k = 13 (d_lag = 7)
            y_obs[0, k, 0] = y_true[0, 6, 0]
        elif k <= 26:
            age_seq[0, k, 0] = float(k - 13)  # t_samp = 13, delivered at k = 20 (d_lag = 7)
            y_obs[0, k, 0] = y_true[0, 13, 0]
        else:
            age_seq[0, k, 0] = float(k - 20)  # t_samp = 20, delivered at k = 27 (d_lag = 7)
            y_obs[0, k, 0] = y_true[0, 20, 0]

    cv = torch.zeros(B, T, 1, CF_M2)
    cv[..., 16] = 1.0
    cv[..., 17] = torch.log1p(age_seq)
    mv = torch.zeros(B, T, 1, MF_M3)
    mv[..., 15] = 1.0
    mask = torch.ones(B, T, 1)
    z0 = torch.zeros(B, T, 1, 32)
    zp0 = torch.zeros(B, T, 1, 1, 8)

    # Perfect 1-step predictor (+0.1/step), deliberately WRONG 4-step predictor (+2.0) to prove 7-step gap
    # uses exact 1-step telescoping rather than misassigning to the 4-step head!
    p_exact1 = torch.zeros(B, T, 1, 3)
    p_exact1[..., 0] = symlog(torch.tensor(0.1))
    p_exact1[..., 1] = symlog(torch.tensor(2.0))
    p_exact1[..., 2] = symlog(torch.tensor(2.0))

    h_p = m.pred_node.register_forward_hook(lambda _m, _a, _o: m.max_dy * torch.atanh(p_exact1 / m.max_dy))
    ev_log: list[torch.Tensor] = []
    h_e = m.cv_ev_proj.register_forward_pre_hook(lambda _m, x: ev_log.append(x[0].detach().clone()))
    try:
        with torch.no_grad():
            *_, end_sp = m.forward_seq(
                z0, z0, zp0, cv, mv, mask, mask,
                cv_value=y_obs, cv_band=torch.ones(B, T, 1),
            )
    finally:
        h_p.remove()
        h_e.remove()
    ev = ev_log[0]
    # Arrivals strictly at k=13, 20, 27
    assert [int(k) for k in range(T) if float(ev[0, k, 0, 7]) > 0.5] == [13, 20, 27]
    # Zero false residual on all three sparse arrivals!
    assert float(ev[0, :, 0, :3].abs().max()) < 1e-5
    assert float(end_sp.z_cv_slow.norm()) < 1e-4

    # 2. Out-of-window slow analyzer (d_lag = BELIEF_MAX_DELAY + 2 = 26) -> late_oow=1, err=0, zero slow update
    T_oow = BELIEF_MAX_DELAY + 6
    cv_o = torch.zeros(1, T_oow, 1, CF_M2)
    cv_o[..., 16] = 1.0
    for k in range(T_oow):
        # k=0: age=0 (t_samp=0); k=1..26: held (t_samp=0); k=27: age=26 (t_samp=1, d_lag=26 > 24!)
        a = float(k) if k < 27 else float(BELIEF_MAX_DELAY + 2)
        cv_o[0, k, 0, 17] = float(torch.log1p(torch.tensor(a)))
    y_o = torch.zeros(1, T_oow, 1)
    y_o[0, 27:, 0] = 3.5
    mv_o = torch.zeros(1, T_oow, 1, MF_M3)
    mv_o[..., 15] = 1.0
    mk_o = torch.ones(1, T_oow, 1)
    ev_o: list[torch.Tensor] = []
    h_o = m.cv_ev_proj.register_forward_pre_hook(lambda _m, x: ev_o.append(x[0].detach().clone()))
    try:
        with torch.no_grad():
            z_o = torch.zeros(1, T_oow, 1, 32)
            zp_o = torch.zeros(1, T_oow, 1, 1, 8)
            *_, end_o = m.forward_seq(z_o, z_o, zp_o, cv_o, mv_o, mk_o, mk_o, cv_value=y_o, cv_band=torch.ones_like(y_o))
    finally:
        h_o.remove()
    assert ev_o[0][0, 27, 0, 6:9].tolist() == [0.0, 0.0, 1.0]
    assert float(ev_o[0][0, 27, 0, :3].abs().max()) == 0.0
    assert float(end_o.z_cv_slow.norm()) == 0.0

    # 3. Dropout & recovery + explicit `cv_sample_id` + physical units (dt=10s, age=70s -> 7 steps)
    net = AIOM3Net(
        d=32, n_layers=1, n_heads=4, d_pair=8, n_plan_iters=1,
        window=16, lags=(1, 2, 4), max_lag=4, use_belief=True,
        d_belief_node=16, d_belief_edge=8,
    ).eval()
    ctl = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
    ctl.reset(PublicSpec(ncv=1, nmv=1, dt=10.0, units="physical"))
    ev_phys: list[torch.Tensor] = []
    assert net.belief_mod is not None
    h_ph = net.belief_mod.cv_ev_proj.register_forward_pre_hook(lambda _m, x: ev_phys.append(x[0][:, -1].detach().clone()))
    try:
        with torch.no_grad():
            # k=0..14 with dt=10.0s (build_obs multiplies cv_age steps by dt -> obs['cv_age'] in seconds):
            # k=0: sample_id=1, age=0 steps (0s, fresh)
            # k=1..11: held sample_id=1, age=1..11 steps (10..110s); k=9..10 dropped (known=0); k=11 recovers STILL stale sample_id=1 (NO duplicate!)
            # k=13: sample_id=2 arrives with age=7 steps -> obs['cv_age']=70s -> decoded back to 7 steps -> late_in_win=1!
            for k in range(15):
                kn = 0.0 if k in (9, 10) else 1.0
                sid = 2 if k >= 13 else 1
                age_steps_in = float(k - 6) if k >= 13 else float(k)
                val = 102.5 if k >= 13 else 100.0
                prev_val = 100.0 if k <= 13 else 102.5
                o_k = build_obs(
                    y=torch.tensor([[val]]),
                    prev_y=torch.tensor([[prev_val]]),
                    target=torch.tensor([[100.0]]),
                    prev_target=torch.tensor([[100.0]]),
                    lo=torch.tensor([[90.0]]),
                    hi=torch.tensor([[110.0]]),
                    scale=torch.tensor([[5.0]]),
                    tol=torch.tensor([[5.0]]),
                    cv_mask=torch.ones(1, 1),
                    cv_is_tracked=torch.ones(1, 1),
                    cv_is_zone=torch.zeros(1, 1),
                    cv_is_dv=torch.zeros(1, 1),
                    cv_known=torch.tensor([[kn]]),
                    cv_age=torch.tensor([[age_steps_in]]),
                    cv_priority=torch.ones(1, 1),
                    u=torch.zeros(1, 1),
                    prev_u=torch.zeros(1, 1),
                    u_lo=-torch.ones(1, 1),
                    u_hi=torch.ones(1, 1),
                    slew=torch.full((1, 1), 0.1),
                    mv_mask=torch.ones(1, 1),
                    pairing=torch.ones(1, 1, 1),
                    gain_sign=torch.ones(1, 1),
                    dt=torch.tensor([10.0]),
                    units="physical",
                )
                if k == 13:
                    assert float(o_k["cv_age"].item()) == pytest.approx(70.0)
                o_k["cv_sample_id"] = torch.tensor([[sid]], dtype=torch.long)
                ctl.act(o_k)
    finally:
        h_ph.remove()
    ev_p = torch.stack(ev_phys)  # (15, 1, 1, 10)
    # k=0 fresh; k=1..12 zero (including dropout recovery at k=11!); k=13 late_in_win=1; k=14 zero!
    assert ev_p[0, 0, 0, 6:9].tolist() == [1.0, 0.0, 0.0]
    assert float(ev_p[1:13, 0, 0, 6:9].sum()) == 0.0
    assert ev_p[13, 0, 0, 6:9].tolist() == [0.0, 1.0, 0.0]
    assert float(ev_p[13, 0, 0, :3].abs().sum()) > 0.0
    assert float(ev_p[14, 0, 0, 6:9].sum()) == 0.0
