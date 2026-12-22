"""Verification suite for AIO M.5 Deploy Controller, Pure-RL Trainer, & Locked-Eval Bridge.

Covers all 5 required verification gates on CPU:
  1. `test_m5_controller_public_runner_and_physical_normalized_invariance`
  2. `test_m5_controller_works_with_dev_diag_720_and_admission_pack`
  3. `test_m5_trainer_zero_per_tick_cpu_sync_and_replay_parity`
  4. `test_m5_trainer_smoke_e2e_work_order_resume_and_deploy_export`
  5. `test_m5_trainer_stratified_34_mech_zero_eval_overlap`
"""
from __future__ import annotations

import ast
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import pytest
import torch

from aio.frozen_eval import OFFICIAL_FROZEN_EVAL_MANIFEST_VERSION, verify_frozen_eval_manifest
from aio.m4.core_v5 import (
    M5Config,
    M5Policy,
    M5TrainWrapper,
    export_deploy_state_dict,
)
from aio.m4.dev_diag_720 import run_dev_720_diagnostic
from aio.m4.m5_controller import (
    AIOM5PublicController,
    M5ControlV1Adapter,
    load_m5_controller,
    load_m5_deploy_checkpoint,
)
from aio.m4.m5_trainer import (
    M5_COMP_COMBOS,
    M5_FROZEN_EVAL_MECH_PLANTS,
    M5_LINEAR_FAMILIES,
    M5_TRAIN_MECH_PLANTS,
    M5_TRAIN_SEED_MAX,
    M5_TRAIN_SEED_MIN,
    M5Ticket,
    M5TrainConfig,
    _run_rollout_tick_loop,
    build_hflash_batch_for_ticket,
    ppo_update_m5,
    rollout_m5_batch,
    sample_v50_ticket,
    save_m5_deploy_checkpoint,
    train_m5,
)
from aio.m4.obs_v2 import OBS_CONTRACT_V2_VERSION
from aio.m4.wiring_v1_bridge import build_v1_events_from_wiring, build_v1_point_table_from_wiring
from hflash.admission import build_admission_dev_pack, evaluate_admission_pack
from hflash.bench.audit import _contains_forbidden_ref
from hflash.bench.plugin import build_controller
from hflash.bench.runner import PublicRunner
from hflash.core.step import observe, reset, step
from hflash.plants import prior as PR
from hflash.plants.mech_builder import build_mech
from hflash.work_order import WorkOrderRecipe, compile_work_order

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_deploy_ckpt(tmp_path: Path, *, size: str = "tiny", seed: int = 17) -> Path:
    torch.manual_seed(seed)
    cfg = M5Config(size=size, refresh=4)
    wrapper = M5TrainWrapper(cfg, priv_dim=16, use_critic=True)
    ckpt_path = tmp_path / f"m5_{size}_actor.pt"
    save_m5_deploy_checkpoint(ckpt_path, wrapper, step_idx=7)
    return ckpt_path


# ==============================================================================
# 1. PublicRunner, Physical-vs-Normalized Invariance, Zero-Leakage & Rejection
# ==============================================================================
def test_m5_controller_public_runner_and_physical_normalized_invariance(tmp_path: Path) -> None:
    # A. AST Constitutional Zero-Formula & Zero-Leakage Audit on aio/m4/m5_controller.py
    ctrl_src = (REPO_ROOT / "aio/m4/m5_controller.py").read_text(encoding="utf-8")
    tree = ast.parse(ctrl_src, filename="aio/m4/m5_controller.py")
    forbidden_imports = {"scipy", "cvxpy", "osqp", "quadprog", "ecos", "scs", "casadi"}
    forbidden_idents = {
        "ProcessBatch",
        "SimState",
        "ExternalPlantSpec",
        "M5AuxSysIDHeads",
        "M5PrivilegedCritic",
        "M5TrainWrapper",
        "work_order",
        "linear_price",
        "cv_price",
        "mv_price",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_imports
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in forbidden_imports
            for alias in node.names:
                assert alias.name not in forbidden_idents
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden_idents
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_idents

    # B. Reject checkpoints containing aux_heads, critic, or training wrapper keys!
    cfg = M5Config(size="tiny", refresh=4)
    wrapper = M5TrainWrapper(cfg, priv_dim=16, use_critic=True)

    bad_sd_ckpt = tmp_path / "bad_leaked_sd.pt"
    torch.save(
        {
            "state_dict": wrapper.state_dict(),  # contains aux_heads.* and critic.*!
            "config": cfg.to_dict(),
            "obs_contract": OBS_CONTRACT_V2_VERSION,
        },
        bad_sd_ckpt,
    )
    with pytest.raises(ValueError, match="forbidden training-only key"):
        AIOM5PublicController.from_checkpoint(bad_sd_ckpt, device="cpu")

    bad_top_ckpt = tmp_path / "bad_last_ckpt.pt"
    torch.save(
        {
            "state_dict": export_deploy_state_dict(wrapper),
            "critic": {"dummy": torch.zeros(1)},
            "config": cfg.to_dict(),
            "obs_contract": OBS_CONTRACT_V2_VERSION,
        },
        bad_top_ckpt,
    )
    with pytest.raises(ValueError, match="training-only section"):
        load_m5_deploy_checkpoint(bad_top_ckpt, device="cpu")

    # C. Load clean deploy-only checkpoint and verify PublicRunner + physical/normalized parity (< 1e-5)
    ckpt_path = _make_deploy_ckpt(tmp_path, size="tiny", seed=23)
    ctl_phys = AIOM5PublicController.from_checkpoint(ckpt_path, device="cpu", units="physical")
    ctl_norm = AIOM5PublicController.from_checkpoint(ckpt_path, device="cpu", units="normalized")
    assert ctl_phys.PRIVILEGED is False
    assert _contains_forbidden_ref(ctl_phys) is None

    b_lin = PR.build(4, seed=91, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True)
    b_mech = build_mech(2, seed=92, plants=["qtank"], dims="compact", permute_slots=True)
    wo_wired = compile_work_order(
        PR.build(3, seed=93, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True),
        WorkOrderRecipe(
            wiring_modes=("mixed_direct_sp",),
            period_ticks_choices=(1, 2),
            delay_ticks_choices=(0, 1),
            in_flight_policies=("ordered_pipelined",),
            auth_event_prob=0.5,
            plan_steps=16,
        ),
        seed=93,
    )
    b_wired = wo_wired.batch

    for label, batch in (("linear", b_lin), ("mech", b_mech), ("wired", b_wired)):
        # 1. PublicRunner end-to-end execution (both physical and normalized)
        res_p = PublicRunner(units="physical").run(batch, ctl_phys, steps=12)
        res_n = PublicRunner(units="normalized").run(batch, ctl_norm, steps=12)
        assert res_p.privileged is False
        assert res_n.privileged is False
        assert torch.isfinite(res_p.unit_losses).all()
        assert torch.isfinite(res_n.unit_losses).all()
        assert _contains_forbidden_ref(ctl_phys) is None
        assert _contains_forbidden_ref(ctl_norm) is None

        # 2. Exact step-by-step physical vs normalized action invariance (< 1e-5!)
        st_p = reset(batch, calm=True)
        st_n = st_p.clone()
        ctl_phys.reset(batch.public_spec(units="physical", unpaired=False))
        ctl_norm.reset(batch.public_spec(units="normalized", unpaired=False))
        max_diff = 0.0
        for k in range(10):
            op = observe(batch, st_p, k, units="physical")
            on = observe(batch, st_n, k, units="normalized")
            ap = ctl_phys.act(op)
            an = ctl_norm.act(on)
            assert torch.isfinite(ap).all() and torch.isfinite(an).all()
            diff_k = float((ap - an).abs().max().item())
            max_diff = max(max_diff, diff_k)
            st_p, _ = step(batch, st_p, ap, k, calm=True, unpermute=True)
            st_n, _ = step(batch, st_n, an, k, calm=True, unpermute=True)
        assert max_diff < 1e-5, f"{label}: physical vs normalized max |a_phys - a_norm| = {max_diff:.3e} >= 1e-5"

    # D. Verify M5ControlV1Adapter on a wired aio.control/v1 point table
    st0 = wo_wired.initial_state.clone()
    obs0 = observe(b_wired, st0, 0, units="physical")
    pt = build_v1_point_table_from_wiring("m5_test_site", b_wired, obs0, episode=0, units="physical")
    adapter = M5ControlV1Adapter.from_checkpoint(pt, ckpt_path, device="cpu", decision_mode="shadow")
    assert adapter.PRIVILEGED is False
    t0 = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    dt_s = float(obs0["dt"][0].item())
    evs0 = build_v1_events_from_wiring(b_wired, obs0, st0, episode=0, ts=t0, dt_s=dt_s)
    adapter.ingest(evs0)
    dec1 = adapter.suggest(t0)
    dec1_repeat = adapter.suggest(t0)  # same-tick idempotency
    assert dec1["interface_version"] == "aio.control/v1"
    assert dec1["input_transform_version"] == OBS_CONTRACT_V2_VERSION
    assert dec1 == dec1_repeat
    assert len(dec1["moves"]) == len(pt["mv"])
    for mv_dec in dec1["moves"].values():
        assert mv_dec["status"] in ("suggest", "hold")
        assert abs(float(mv_dec["move"])) <= 1.0 + 1e-6


# ==============================================================================
# 2. dev_diag_720 Plugin Integration, Admission Pack & eval_m5_hflash Bridge
# ==============================================================================
def test_m5_controller_works_with_dev_diag_720_and_admission_pack(tmp_path: Path) -> None:
    ckpt_path = _make_deploy_ckpt(tmp_path, size="tiny", seed=31)

    # A. Load strictly via hflash.bench.plugin.build_controller (same path as scripts/dev_720_diagnostic.py --plugin)
    ctl, plugin_meta = build_controller(
        "aio.m4.m5_controller:load_m5_controller",
        arg=str(ckpt_path),
        device="cpu",
    )
    assert isinstance(ctl, AIOM5PublicController)
    assert ctl.PRIVILEGED is False
    assert plugin_meta["privileged"] is False
    assert plugin_meta["obs_contract"] == OBS_CONTRACT_V2_VERSION

    # B. Execute pure-DEV diagnostic across linear, fault-wired, mech-train6, and blind-counterfactual suites!
    dev_report = run_dev_720_diagnostic(
        ctl,
        controller_meta=plugin_meta,
        suites=("dev-linear-12x5", "dev-fault-12x5", "dev-mech-train6", "dev-blind-12x5"),
        steps=16,
        n_scale=0.25,
        device="cpu",
        units="physical",
        probe_steps=4,
        prehistory_steps=8,
        calm=True,
    )
    assert dev_report["schema"] == "aio-dev-720-diag/1.0"
    assert dev_report["pure_dev_only"] is True
    assert dev_report["frozen_eval_touched"] is False
    assert set(dev_report["suites"].keys()) == {
        "dev-linear-12x5",
        "dev-fault-12x5",
        "dev-mech-train6",
        "dev-blind-12x5",
    }
    for sname in ("dev-linear-12x5", "dev-fault-12x5", "dev-mech-train6"):
        full_lbl = dev_report["suites"][sname]["full_window_label"]
        assert dev_report["suites"][sname]["windows"][full_lbl]["mean_loss"] is not None
    assert set(dev_report["suites"]["dev-blind-12x5"]["arms"].keys()) == {
        "real_history",
        "permuted_history",
        "standalone_archive",
        "no_probe",
        "equal_budget_uninformative",
        "allow_probe",
    }

    # C. Execute hflash.admission.evaluate_admission_pack directly with AIOM5PublicController!
    dev_pack = build_admission_dev_pack(n_units_per_scenario=1, horizon_steps=8)
    adm_res = evaluate_admission_pack(dev_pack[:3], ctl, horizon_steps=8, units="physical", calm=True)
    assert adm_res["schema"] == "hflash-process-admission/1.0"
    assert adm_res["n_scenarios"] == 3
    assert sum(int(s["planned_steps"]) for s in adm_res["scenarios"]) == 3 * 8
    assert adm_res["effective_control_steps"] == sum(
        int(s["alive_writable_decision_steps"]) for s in adm_res["scenarios"]
    )
    assert adm_res["effective_control_steps"] > 0
    assert adm_res["summary"]["mean_loss"] is not None

    # D. Verify scripts/eval_m5_hflash.py runs cleanly and emits canonical hflash_eval.json schema
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.eval_m5_hflash import evaluate_m5_hflash

    out_eval = tmp_path / "hflash_eval.json"
    eval_doc = evaluate_m5_hflash(
        actor=ckpt_path,
        refs_dir=None,
        suites=("synth-12x5",),
        units="physical",
        steps=12,
        n=2,
        device="cpu",
        out=out_eval,
    )
    assert out_eval.is_file()
    loaded_eval = json.loads(out_eval.read_text(encoding="utf-8"))
    assert loaded_eval["obs_contract"] == OBS_CONTRACT_V2_VERSION
    assert loaded_eval["tracks"]["synth-12x5"]["loss"] is not None
    assert "manifest_verification" in loaded_eval
    # Confirm verify_frozen_eval_manifest recognizes our schema structure
    ver = verify_frozen_eval_manifest(loaded_eval, manifest_version=OFFICIAL_FROZEN_EVAL_MANIFEST_VERSION)
    assert ver["official_comparable"] is False  # ad-hoc refs_dir=None must be flagged diagnostic_only!
    assert ver["diagnostic_only"] is True
    assert eval_doc["summary"]["diagnostic_only"] is True


# ==============================================================================
# 3. Zero Per-Tick CPU Sync & Step-vs-Sequence Replay Parity (< 1e-4)
# ==============================================================================
def test_m5_trainer_zero_per_tick_cpu_sync_and_replay_parity() -> None:
    torch.manual_seed(41)
    t_cfg = M5TrainConfig(
        size="tiny",
        refresh=4,
        steps=16,
        groups=2,
        batch=2,
        micro_batch=4,
        time_chunk=8,
        max_prehistory=0,
        use_critic=True,
        use_aux_sysid=True,
        use_work_order=True,
        ppo_epochs=2,
        device="cpu",
    )
    wrapper = M5TrainWrapper(t_cfg.to_m5_config(), priv_dim=16, use_critic=True)
    ema_policy = M5Policy(t_cfg.to_m5_config())
    ema_policy.load_state_dict(wrapper.policy.state_dict(), strict=True)
    optimizer = torch.optim.AdamW(wrapper.parameters(), lr=3e-4)

    for use_wo in (False, True):
        ticket = M5Ticket(
            step_idx=0,
            domain="hflash_linear",
            domain_draw_idx=0,
            family="standard_v2",
            shape="12x5",
            dims=(12, 5, 2, 2),
            comp_z=None,
            comp_topology=None,
            prior_mode="none",
            prehistory_steps=0,
            prehistory_mode="cold_start",
            quiet=False,
            use_work_order=use_wo,
            batch_size=2,
            env_seed=10_000_123 + int(use_wo),
            wo_seed=10_000_456 + int(use_wo),
            action_seed=10_000_789 + int(use_wo),
        )
        batch, state, _wo = build_hflash_batch_for_ticket(ticket, steps=t_cfg.steps, device="cpu")

        # Monkeypatch Tensor.item / Tensor.cpu / Tensor.tolist / Tensor.nonzero strictly during the tick loop!
        sync_calls: list[str] = []
        orig_item = torch.Tensor.item
        orig_cpu = torch.Tensor.cpu
        orig_tolist = torch.Tensor.tolist
        orig_nonzero = torch.Tensor.nonzero
        orig_loop = _run_rollout_tick_loop

        import aio.m4.m5_trainer as _trainer_mod

        def _guarded_loop(*args, **kwargs):
            def _make_trap(name, fn):
                def _trapped(self, *a, **kw):
                    sync_calls.append(name)
                    return fn(self, *a, **kw)
                return _trapped

            torch.Tensor.item = _make_trap("item", orig_item)  # type: ignore[method-assign]
            torch.Tensor.cpu = _make_trap("cpu", orig_cpu)  # type: ignore[method-assign]
            torch.Tensor.tolist = _make_trap("tolist", orig_tolist)  # type: ignore[method-assign]
            torch.Tensor.nonzero = _make_trap("nonzero", orig_nonzero)  # type: ignore[method-assign]
            try:
                return orig_loop(*args, **kwargs)
            finally:
                torch.Tensor.item = orig_item  # type: ignore[method-assign]
                torch.Tensor.cpu = orig_cpu  # type: ignore[method-assign]
                torch.Tensor.tolist = orig_tolist  # type: ignore[method-assign]
                torch.Tensor.nonzero = orig_nonzero  # type: ignore[method-assign]

        _trainer_mod._run_rollout_tick_loop = _guarded_loop  # type: ignore[assignment]
        try:
            wrapper.eval()
            buf = rollout_m5_batch(
                wrapper, batch, state, ticket, t_cfg, device=torch.device("cpu"), use_bf16=False
            )
        finally:
            _trainer_mod._run_rollout_tick_loop = orig_loop  # type: ignore[assignment]

        assert len(sync_calls) == 0, (
            f"Expected ZERO CPU sync calls inside rollout tick loop (use_wo={use_wo}), got {sync_calls}"
        )

        wrapper.train()
        upd = ppo_update_m5(
            wrapper,
            ema_policy,
            optimizer,
            buf,
            t_cfg,
            device=torch.device("cpu"),
            use_bf16=False,
        )
        assert upd["replay_error"] < 1e-4, (
            f"Rollout vs chunked forward_sequence replay_error={upd['replay_error']:.3e} >= 1e-4 (use_wo={use_wo})"
        )
        assert torch.isfinite(torch.tensor(upd["adv_rms"]))
        assert torch.isfinite(torch.tensor(upd["grad_norm"]))
        assert torch.isfinite(torch.tensor(upd["aux_sign_acc"]))


# ==============================================================================
# 4. E2E Smoke: Work-Order + Critic + AuxSysID + Stop/Resume + Deploy Export
# ==============================================================================
def test_m5_trainer_smoke_e2e_work_order_resume_and_deploy_export(tmp_path: Path) -> None:
    out_dir = tmp_path / "m5_smoke_run"

    # Verify CLI arg parsing for single-factor ablation flags
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.train_m5 import args_to_train_config, build_arg_parser

    cli_args = build_arg_parser().parse_args(
        [
            "--out", str(out_dir),
            "--size", "tiny",
            "--steps", "16",
            "--groups", "2",
            "--batch", "2",
            "--no-critic",
            "--no-aux-sysid",
            "--no-work-order",
            "--no-det-blind-fork",
            "--ppo-epochs", "1",
            "--env-workers", "2",
            "--env-prefetch", "4",
        ]
    )
    cli_cfg = args_to_train_config(cli_args)
    assert cli_cfg.use_critic is False
    assert cli_cfg.use_aux_sysid is False
    assert cli_cfg.use_work_order is False
    assert cli_cfg.det_blind_fork is False
    assert cli_cfg.ppo_epochs == 1
    assert cli_cfg.env_workers == 2 and cli_cfg.env_prefetch == 4

    # Phase 1: run 2 steps (--stop-after 2) with full M.5 stack (work_order + critic + aux_sysid + ppo_epochs=2)
    base_kw = dict(
        out_dir=str(out_dir),
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        steps=16,
        groups=2,
        batch=2,
        max_batch_24=2,
        max_batch_48=2,
        max_batch_mech=2,
        max_batch_mech_heavy=2,
        max_batch_comp=2,
        micro_batch=4,
        micro_batch_48=4,
        time_chunk=8,
        time_chunk_48=8,
        max_prehistory=4,
        use_critic=True,
        use_aux_sysid=True,
        use_work_order=True,
        ppo_epochs=2,
        det_blind_fork=True,
        iters=4,
        seed=5001,
        device="cpu",
        bf16=False,
        env_workers=0,
        log_every=1,
        save_every=2,
        eval_every=4,
        eval_steps=12,
        eval_n_scale=0.25,
        eval_suites=("dev-linear-12x5", "dev-blind-12x5"),
    )

    res1 = train_m5(M5TrainConfig(**base_kw, resume=False, stop_after=2))
    assert res1["completed_step"] == 2
    assert (out_dir / "last.pt").is_file()
    assert (out_dir / "actor.pt").is_file()
    assert (out_dir / "best.pt").is_file()
    assert (out_dir / "coverage_ledger.json").is_file()
    assert (out_dir / "metrics.jsonl").is_file()

    # Phase 2: resume from last.pt to complete steps 3..4 + trigger pure-DEV eval at step 4!
    res2 = train_m5(M5TrainConfig(**base_kw, resume=True, stop_after=None))
    assert res2["completed_step"] == 4
    assert res2["best_step"] == 4
    assert res2["best_dev_score"] is not None
    assert res2["last_dev_eval"]["pure_dev_only"] is True
    assert res2["last_dev_eval"]["frozen_eval_touched"] is False
    assert (out_dir / "best_eval.json").is_file()

    # Verify ZERO aux_heads / critic / privileged / sysid keys in BOTH actor.pt and best.pt!
    for ck_name in ("actor.pt", "best.pt"):
        ck = torch.load(out_dir / ck_name, map_location="cpu", weights_only=True)
        assert ck["obs_contract"] == OBS_CONTRACT_V2_VERSION
        assert ck["checkpoint_step"] == 4
        sd = ck["state_dict"]
        assert len(sd) > 0
        for k in sd.keys():
            kl = k.lower()
            assert "aux_heads" not in kl and "critic" not in kl and "privileged" not in kl and "sysid" not in kl

    # Verify coverage_ledger.json
    ledger = json.loads((out_dir / "coverage_ledger.json").read_text(encoding="utf-8"))
    assert ledger["schema"] == "aio-m5-coverage-ledger/1.0"
    assert ledger["total_steps"] == 4
    assert ledger["wired_batch_count"] == 4
    assert ledger["summary"]["zero_frozen_eval_overlap"] is True
    assert sum(ledger["domain_counts"].values()) == 4

    # Verify metrics.jsonl has 4 contiguous steps with finite RL telemetry
    lines = [json.loads(ln) for ln in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 4
    assert [r["step"] for r in lines] == [1, 2, 3, 4]
    prev_ecs = 0
    for r in lines:
        assert r["wired"] is True
        assert r["adv_rms"] is not None and r["adv_rms"] >= 0.0
        assert r["grad_norm"] is not None and r["grad_norm"] >= 0.0
        assert r["replay_error"] is not None and r["replay_error"] < 1e-4
        assert r["effective_control_steps"] > prev_ecs
        prev_ecs = r["effective_control_steps"]
    assert any(r.get("aux_sign_acc") is not None for r in lines)

    # Load exported actor.pt AND best.pt into AIOM5PublicController and execute PublicRunner!
    b_eval = PR.build(2, seed=888, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True)
    for ck_name in ("actor.pt", "best.pt"):
        ctl = AIOM5PublicController.from_checkpoint(out_dir / ck_name, device="cpu", units="physical")
        assert ctl.PRIVILEGED is False
        assert _contains_forbidden_ref(ctl) is None
        rr = PublicRunner(units="physical").run(b_eval, ctl, steps=8)
        assert torch.isfinite(rr.unit_losses).all()


# ==============================================================================
# 5. Stratified 34/34 Mech Cyclic Deck, 60/60 Comp, 14/14 Linear & Zero Overlap
# ==============================================================================
def test_m5_trainer_stratified_34_mech_zero_eval_overlap() -> None:
    assert len(M5_TRAIN_MECH_PLANTS) == 34
    assert len(M5_FROZEN_EVAL_MECH_PLANTS) >= 20
    assert frozenset(M5_TRAIN_MECH_PLANTS).isdisjoint(M5_FROZEN_EVAL_MECH_PLANTS)
    assert len(M5_LINEAR_FAMILIES) == 14
    assert len(M5_COMP_COMBOS) == 60

    cfg = M5TrainConfig(seed=5001, steps=256, max_prehistory=128)
    n_steps = 1000  # Exact 10 x 100-step domain cycles -> 550 linear, 330 mech, 120 comp!
    dom_cnt: Counter[str] = Counter()
    lin_shape_cnt: Counter[str] = Counter()
    lin_fam_cnt: Counter[str] = Counter()
    mech_draws: list[str] = []
    comp_draws: list[str] = []
    prior_cnt: Counter[str] = Counter()
    blind_cold = 0
    blind_total = 0

    for s in range(n_steps):
        tk = sample_v50_ticket(s, cfg)
        assert M5_TRAIN_SEED_MIN <= tk.env_seed <= M5_TRAIN_SEED_MAX
        assert M5_TRAIN_SEED_MIN <= tk.wo_seed <= M5_TRAIN_SEED_MAX
        assert M5_TRAIN_SEED_MIN <= tk.action_seed <= M5_TRAIN_SEED_MAX
        dom_cnt[tk.domain] += 1
        prior_cnt[tk.prior_mode] += 1
        if tk.prior_mode == "none":
            blind_total += 1
            if tk.prehistory_steps == 0:
                blind_cold += 1

        if tk.domain == "hflash_linear":
            lin_shape_cnt[tk.shape] += 1
            lin_fam_cnt[tk.family] += 1
        elif tk.domain == "hflash_mech":
            assert tk.family not in M5_FROZEN_EVAL_MECH_PLANTS
            assert tk.family in M5_TRAIN_MECH_PLANTS
            mech_draws.append(tk.family)
        elif tk.domain == "hflash_comp":
            comp_draws.append(tk.family)

    # Exact 55% / 33% / 12% domain balance
    assert dom_cnt["hflash_linear"] == 550
    assert dom_cnt["hflash_mech"] == 330
    assert dom_cnt["hflash_comp"] == 120

    # Exact 34/34 stratified cyclic deck: every consecutive 34-mech-draw epoch hits ALL 34 plants ONCE!
    assert len(mech_draws) == 330
    for ep in range(len(mech_draws) // 34):
        block = mech_draws[ep * 34 : (ep + 1) * 34]
        assert len(block) == 34
        assert set(block) == set(M5_TRAIN_MECH_PLANTS)
        assert set(block).isdisjoint(M5_FROZEN_EVAL_MECH_PLANTS)
    mech_counts = Counter(mech_draws)
    assert set(mech_counts.keys()) == set(M5_TRAIN_MECH_PLANTS)
    assert max(mech_counts.values()) - min(mech_counts.values()) <= 1

    # Exact 60/60 compositional cyclic deck: 120 draws == EXACTLY 2 draws of every single combo!
    comp_counts = Counter(comp_draws)
    expected_comp = {f"{f}:{z}z:{t}" for (f, z, t) in M5_COMP_COMBOS}
    assert set(comp_counts.keys()) == expected_comp
    assert all(v == 2 for v in comp_counts.values())

    # Exact linear shape split (35% 12x5, 35% 24x10, 30% 48x20 -> 24x10+48x20 = 35.75% of all batches!)
    assert abs(lin_shape_cnt["12x5"] / 550.0 - 0.35) < 0.02
    assert abs(lin_shape_cnt["24x10"] / 550.0 - 0.35) < 0.02
    assert abs(lin_shape_cnt["48x20"] / 550.0 - 0.30) < 0.02
    assert set(lin_fam_cnt.keys()) == set(M5_LINEAR_FAMILIES)
    assert max(lin_fam_cnt.values()) - min(lin_fam_cnt.values()) <= 1

    # Exact prior mix: 25% full, 25% primary_only, 20% mixed, 30% none (~40% cold-start blind)
    assert prior_cnt["full"] == 250
    assert prior_cnt["primary_only"] == 250
    assert prior_cnt["mixed"] == 200
    assert prior_cnt["none"] == 300
    assert 0.30 <= (blind_cold / float(blind_total)) <= 0.50
