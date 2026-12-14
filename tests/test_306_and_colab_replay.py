"""Regression & verification tests for #306 (dual accepted-command vs realized-actuator belief evidence
and explicit readback availability mask) plus `monitoring/colab_job.py` exact-resume replay sync."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch

import hflash
from aio.m2_net import encode_public_obs_m2_dual
from aio.m3_net import AIOM3Controller, AIOM3Net
from hflash.protocol.obs import apply_permutation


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


def test_306_verbatim_repro_command_vs_realized_separation_and_zero_hidden_leak() -> None:
    """Verbatim #306 reproducer: identical twin units (`expose_obs=[True, False]`) receive identical
    exogenous commands; exposed row tracks exact physical `dz` (`mv_real_tot_ring`) separately from
    command (`mv_act_ring`) and separates forced cap slam (`k=59`, `sat=1`) from voluntary probing
    (`mv_real_ring`), while hidden row has strictly zero realized signal and zero leak of private `state.xv`."""
    torch.manual_seed(31)
    raw = hflash.build(
        n=8, dims=(12, 5, 2, 2), family="constraint_conflict_cascade", seed=4242, device="cpu", faults=0.0
    )
    b = raw.select_units([0, 0]).to(torch.device("cpu"))
    assert not b.cap.narrow_lim.any()
    b.cap.expose_obs[0] = True
    b.cap.expose_obs[1] = False
    i = int((b.mv_perm[0] == 0).nonzero().item())

    net = _tiny_m3(31)
    policy = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
    policy.reset(b.public_spec())
    x = hflash.reset(b)

    seen_k: dict[int, tuple[float, float, float, float, float, float, float]] = {}
    max_err_real = 0.0
    stiction_hits = 0
    reversal_hits = 0
    prev = old = last_x = None

    with torch.no_grad():
        for k in range(86):
            o = hflash.observe(b, x, k)
            assert "mv_ach_known" in o
            assert float(o["mv_ach_known"][0, i]) == 1.0
            assert float(o["mv_ach_known"][1, i]) == 0.0

            action = policy.act(o)
            bc = policy.get_belief()[1]
            assert bc is not None
            cmd_r = bc.mv_act_ring[:, -1, i]
            real_r = bc.mv_real_ring[:, -1, i]
            real_tot_r = bc.mv_real_tot_ring[:, -1, i]
            real_val_r = bc.mv_real_valid_ring[:, -1, i]

            # Hidden row MUST NEVER receive realized actuator evidence or non-zero validity
            assert float(real_r[1]) == 0.0
            assert float(real_tot_r[1]) == 0.0
            assert float(real_val_r[1]) == 0.0

            real = o["mv_achieved"][0, i]
            cmd = o["mv_pos"][0, i]
            step = o["mv_slew"][0, i]
            if k == 0:
                # Only 1 readback at k=0 -> 1-step realized increment is unknown
                assert float(real_val_r[0]) == 0.0
                assert float(real_tot_r[0]) == 0.0
            else:
                assert prev is not None and old is not None and last_x is not None
                physical = float((x.xv[0, 0] - last_x) / b.c["slew"][0, 0])
                dz = float((real - prev) / step)
                dc = float((cmd - old) / step)
                assert abs(dz - physical) < 2e-5
                assert float(real_val_r[0]) == 1.0
                max_err_real = max(max_err_real, abs(float(real_tot_r[0]) - dz))
                sat0 = float(o["mv_sat"][0, i])
                if k <= 31 and sat0 == 0.0:
                    if abs(dc) > 0.05 and abs(dz) < 1e-6:
                        stiction_hits += 1
                        assert abs(float(real_tot_r[0])) < 1e-5
                        assert abs(float(cmd_r[0]) - dc) < 1e-5
                    if dc * dz < -1e-5:
                        reversal_hits += 1
                        assert float(real_tot_r[0]) * float(cmd_r[0]) < 0.0
                if k in (1, 3, 7, 59):
                    seen_k[k] = (
                        dc,
                        dz,
                        sat0,
                        float(cmd_r[0]),
                        float(real_tot_r[0]),
                        float(real_r[0]),
                        float(real_val_r[0]),
                    )

            prev = real.clone()
            old = cmd.clone()
            last_x = x.xv[0, 0].clone()
            act = torch.zeros_like(action)
            act[:, i] = (0.55 if k % 6 < 3 else -0.55) if k < 32 else 0.0
            if k < 85:
                x, res = hflash.step(b, x, act, k)
                if (res.fail | res.trip).any():
                    break
            policy._prev_act = act.clone()

    assert max_err_real < 2e-5, f"max_err_real={max_err_real}"
    assert stiction_hits >= 5
    assert reversal_hits >= 2
    # Forced cap slam at k=59: huge negative realized displacement in `mv_real_tot_ring`,
    # ZERO in voluntary excitation rings `mv_real_ring` & `mv_act_ring`!
    dc59, dz59, sat59, cmd59, rtot59, rexc59, rval59 = seen_k[59]
    assert abs(dc59) < 1e-6 and sat59 == 1.0 and dz59 < -4.0
    assert abs(rtot59 - dz59) < 2e-5
    assert abs(rexc59) < 1e-6
    assert abs(cmd59) < 1e-6
    assert rval59 == 1.0


def test_306_hidden_row_bit_exact_invariant_to_private_xv_perturbation() -> None:
    """Perturbing private `state.xv[1]` on the hidden row (`expose_obs[1]=False`) produces
    bit-exact identical `obs`, `BeliefCacheM3`, and controller actions for row 1."""
    raw = hflash.build(
        n=4, dims=(8, 4, 1, 1), family="constraint_conflict_cascade", seed=777, device="cpu", faults=0.0
    )
    b = raw.select_units([0, 0]).to(torch.device("cpu"))
    b.cap.expose_obs[0] = True
    b.cap.expose_obs[1] = False

    net = _tiny_m3(99)
    ctl_a = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
    ctl_b = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
    ctl_a.reset(b.public_spec())
    ctl_b.reset(b.public_spec())

    xa = hflash.reset(b)
    xb = hflash.reset(b)
    with torch.no_grad():
        for k in range(12):
            # Tamper wildly with hidden unit 1's private actuator state `xv[1]` ONLY in `xb`
            xb.xv[1] = xb.xv[1] + 7.5 * (k + 1)
            oa = hflash.observe(b, xa, k)
            ob = hflash.observe(b, xb, k)
            assert torch.equal(oa["mv_achieved"][1], ob["mv_achieved"][1])
            assert torch.equal(oa["mv_ach_known"][1], ob["mv_ach_known"][1])
            aa = ctl_a.act(oa)
            ab = ctl_b.act(ob)
            assert torch.equal(aa[1], ab[1])
            bca = ctl_a.get_belief()[1]
            bcb = ctl_b.get_belief()[1]
            assert torch.equal(bca.z_mv_fast[1], bcb.z_mv_fast[1])
            assert torch.equal(bca.z_mv_slow[1], bcb.z_mv_slow[1])
            assert torch.equal(bca.z_edge_slow[1], bcb.z_edge_slow[1])
            assert torch.equal(bca.mv_real_tot_ring[1], bcb.mv_real_tot_ring[1])
            # Step with identical actions on untouched state copy so state.u stays matched
            act = torch.full_like(aa, 0.25 if k % 4 < 2 else -0.25)
            xa, _ = hflash.step(b, xa, act, k)
            xb = hflash.SimState(
                **{f: getattr(xa, f).clone() if isinstance(getattr(xa, f), torch.Tensor) else getattr(xa, f)
                   for f in xa.__dataclass_fields__}
            )


def test_306_intermittent_readback_and_loss_of_authority_and_seq_step_parity() -> None:
    """Intermittent readback (`mv_ach_known=[1,1,0,1,1]`) with stale/junk `mv_achieved` on dropped
    step masks `has_real_delta=0` on `k=0,2,3` and recovers exact `dz` on `k=1,4`; `mv_confirmed=0`
    suppresses voluntary excitation (`mv_act_ring=0, mv_real_ring=0`) while preserving `mv_real_tot_ring`
    for prediction; `forward_seq == forward_step == chunk` holds across 1x & 2x dual-slot modes."""
    torch.manual_seed(123)
    raw = hflash.build(n=4, dims=(6, 3, 1, 1), family="constraint_conflict_cascade", seed=515, device="cpu", faults=0.0)
    b = raw.select_units([0, 1]).to(torch.device("cpu"))
    b.cap.expose_obs[:] = True

    net = _tiny_m3(7)
    ctl = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
    ctl.reset(b.public_spec())
    x = hflash.reset(b)

    # Sequence of readback availability: k=0(1), k=1(1), k=2(0, junk!), k=3(1), k=4(1), k=5(1, mv_confirmed=0)
    ak_sched = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    conf_sched = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0]

    cv_fs, mv_fs, pairs, cms, mms, ssigns, duals, cv_vs, cv_bs, mv_aks = [], [], [], [], [], [], [], [], [], []
    prev_act = None
    prev_ach = None
    with torch.no_grad():
        for k in range(len(ak_sched)):
            o = dict(hflash.observe(b, x, k))
            real_true = o["mv_achieved"].clone()
            step_s = o["mv_slew"].clone()
            o["mv_ach_known"] = torch.full_like(o["mv_mask"], ak_sched[k])
            o["mv_confirmed"] = torch.full_like(o["mv_mask"], conf_sched[k])
            if ak_sched[k] == 0.0:
                # Inject adversarial junk on dropped step — must be completely masked out!
                o["mv_achieved"] = o["mv_achieved"] + 99.0
                o["mv_sat"] = torch.ones_like(o["mv_mask"])

            cv_f, mv_f, pair, cm, mm, s_sgn, dual_m, pis = encode_public_obs_m2_dual(
                o, prev_act, device=torch.device("cpu"), dtype=torch.float32, units="normalized", mv_dim=net.d_mv_in
            )
            if ak_sched[k] == 0.0:
                assert float(mv_f[..., 12:15].abs().max()) == 0.0

            _ = ctl.act(o)
            bc = ctl.get_belief()[1]
            assert bc is not None
            if k in (0, 2, 3):
                assert float(bc.mv_real_valid_ring[:, -1].abs().max()) == 0.0
                assert float(bc.mv_real_tot_ring[:, -1].abs().max()) == 0.0
                assert float(bc.mv_real_ring[:, -1].abs().max()) == 0.0
            elif k in (1, 4):
                assert prev_ach is not None
                dz_can = ((real_true - prev_ach) / step_s) * s_sgn
                assert float(bc.mv_real_valid_ring[:, -1].min()) == 1.0
                assert torch.allclose(bc.mv_real_tot_ring[:, -1], dz_can, atol=2e-5)
            elif k == 5:
                # Loss of authority (`mv_confirmed = 0`): voluntary rings MUST be 0 while `mv_real_tot_ring` tracks real stem!
                assert prev_ach is not None
                dz_can = ((real_true - prev_ach) / step_s) * s_sgn
                assert float(bc.mv_real_valid_ring[:, -1].min()) == 1.0
                assert torch.allclose(bc.mv_real_tot_ring[:, -1], dz_can, atol=2e-5)
                assert float(bc.mv_act_ring[:, -1].abs().max()) == 0.0
                assert float(bc.mv_real_ring[:, -1].abs().max()) == 0.0

            cv_fs.append(cv_f); mv_fs.append(mv_f); pairs.append(pair); cms.append(cm); mms.append(mm)
            ssigns.append(s_sgn); duals.append(dual_m); cv_vs.append(o["cv_value"]); cv_bs.append(o["cv_band"])
            mv_aks.append(o["mv_ach_known"])

            prev_ach = real_true
            act = torch.full((2, b.nmv), 0.4 if k % 2 == 0 else -0.4)
            x, _ = hflash.step(b, x, act, k)
            prev_act = act
            ctl._prev_act = act.clone()

        # Verify exact forward_seq == forward_step parity with mv_ach_known in BOTH 1x and 2x dual-slot modes!
        cv_seq = torch.stack(cv_fs, dim=1)
        mv_seq = torch.stack(mv_fs, dim=1)
        pr_seq = torch.stack(pairs, dim=1)
        cm_seq = torch.stack(cms, dim=1)
        mm_seq = torch.stack(mms, dim=1)
        ss_seq = torch.stack(ssigns, dim=1)
        cvv_seq = torch.stack(cv_vs, dim=1)
        cvb_seq = torch.stack(cv_bs, dim=1)
        ak_seq = torch.stack(mv_aks, dim=1)

        for force_dual in (False, True):
            dm_seq = torch.ones_like(mm_seq, dtype=torch.bool) if force_dual else torch.zeros_like(mm_seq, dtype=torch.bool)
            mu_seq, *_ = net.forward_seq(
                cv_seq, mv_seq, pr_seq, cm_seq, mm_seq,
                dual_mv=dm_seq, canonical_sign=ss_seq, force_dual=force_dual,
                cv_value=cvv_seq, cv_band=cvb_seq, mv_ach_known=ak_seq,
            )
            st = None
            mus_st = []
            for t in range(cv_seq.shape[1]):
                mu_t, _, _, _, _, st = net.forward_step(
                    cv_seq[:, t], mv_seq[:, t], pr_seq[:, t], cm_seq[:, t], mm_seq[:, t], st,
                    dual_mv=dm_seq[:, t], canonical_sign=ss_seq[:, t], force_dual=force_dual,
                    cv_value=cvv_seq[:, t], cv_band=cvb_seq[:, t], mv_ach_known=ak_seq[:, t],
                )
                mus_st.append(mu_t)
            mu_step = torch.stack(mus_st, dim=1)
            assert float((mu_seq - mu_step).abs().max()) < 1e-4, f"force_dual={force_dual}"


def test_306_permutation_mirror_and_unit_scale_invariance() -> None:
    """With mixed `expose_obs=[True, False]`, `AIOM3Controller` with dual command/realized belief
    preserves exact CV/MV permutation equivariance, MV sign-mirror equivariance (unpaired/dual-slot),
    and physical-unit affine scaling invariance."""
    raw = hflash.build(n=4, dims=(6, 3, 1, 1), family="constraint_conflict_cascade", seed=808, device="cpu", faults=0.0)
    b = raw.select_units([0, 0]).to(torch.device("cpu"))
    b.cap.expose_obs[0] = True
    b.cap.expose_obs[1] = False

    net = _tiny_m3(42)
    ctl_orig = AIOM3Controller(net, device=torch.device("cpu"), amp=False, physical_slots=True)
    ctl_perm = AIOM3Controller(net, device=torch.device("cpu"), amp=False, physical_slots=True)
    ctl_mirr = AIOM3Controller(net, device=torch.device("cpu"), amp=False, physical_slots=True)
    ctl_phys = AIOM3Controller(net, device=torch.device("cpu"), amp=False, physical_slots=True)
    for ctl in (ctl_orig, ctl_perm, ctl_mirr):
        ctl.reset(b.public_spec())
    ctl_phys.reset(b.public_spec(units="physical"))

    rperm = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.long)
    mperm = torch.tensor([2, 0, 1], dtype=torch.long)
    inv_mperm = torch.argsort(mperm)

    x = hflash.reset(b)
    with torch.no_grad():
        for k in range(8):
            o_base = dict(hflash.observe(b, x, k, units="normalized", unpaired=True))
            o_perm = apply_permutation(o_base, row_perm=rperm, mv_perm=mperm)

            # Mirror MV coordinate (negate mv_pos, mv_prev_pos, mv_achieved, mv_prev_achieved, mv_sat; swap mv_lo/mv_hi)
            o_mirr = dict(o_base)
            o_mirr["mv_pos"] = -o_base["mv_pos"]
            o_mirr["mv_prev_pos"] = -o_base["mv_prev_pos"]
            o_mirr["mv_achieved"] = -o_base["mv_achieved"]
            o_mirr["mv_prev_achieved"] = -o_base["mv_prev_achieved"]
            o_mirr["mv_sat"] = -o_base["mv_sat"]
            o_mirr["mv_lo"] = -o_base["mv_hi"]
            o_mirr["mv_hi"] = -o_base["mv_lo"]

            # Affine physical units scaling + offset on MV & CV
            o_phys = dict(hflash.observe(b, x, k, units="physical", unpaired=True))
            sc_m = torch.tensor([10.0, 25.0, 0.5])[None, :]
            off_m = torch.tensor([100.0, -40.0, 12.0])[None, :]
            o_phys["mv_pos"] = off_m + o_phys["mv_pos"] * sc_m
            o_phys["mv_prev_pos"] = off_m + o_phys["mv_prev_pos"] * sc_m
            o_phys["mv_achieved"] = off_m + o_phys["mv_achieved"] * sc_m
            o_phys["mv_prev_achieved"] = off_m + o_phys["mv_prev_achieved"] * sc_m
            o_phys["mv_lo"] = off_m + o_phys["mv_lo"] * sc_m
            o_phys["mv_hi"] = off_m + o_phys["mv_hi"] * sc_m
            o_phys["mv_slew"] = o_phys["mv_slew"] * sc_m
            o_phys["mv_slew_nom"] = o_phys["mv_slew_nom"] * sc_m

            a_orig = ctl_orig.act(o_base)
            a_perm = ctl_perm.act(o_perm)
            a_mirr = ctl_mirr.act(o_mirr)
            a_phys = ctl_phys.act(o_phys)

            assert float((a_perm[:, inv_mperm] - a_orig).abs().max()) < 2e-4
            assert float((a_mirr + a_orig).abs().max()) < 2e-4
            assert float((a_phys - a_orig).abs().max()) < 2e-4

            act = torch.tensor([[0.45, -0.35, 0.2], [0.45, -0.35, 0.2]]) * (1.0 if k % 4 < 2 else -1.0)
            x, _ = hflash.step(b, x, act, k)
            ctl_orig._prev_act = act.clone()
            ctl_perm._prev_act = act[:, mperm].clone()
            ctl_mirr._prev_act = (-act).clone()
            ctl_phys._prev_act = act.clone()


def test_colab_job_syncs_and_orders_replay_state_before_last_pt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`monitoring/colab_job.py` must sync `replay_state.pt` & `replay_state.prev.pt` with `sync_last=True`
    and transfer them strictly BEFORE `last.pt` during both `sync()` and `launch()`."""
    cj_path = Path(__file__).resolve().parents[1] / "monitoring" / "colab_job.py"
    spec = importlib.util.spec_from_file_location("colab_job_mod", cj_path)
    assert spec is not None and spec.loader is not None
    cj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cj)

    # 1. `wants_sync` gating
    for rel in ("run/replay_state.pt", "run/replay_state.prev.pt", "run/last.pt", "run/last.prev.pt"):
        assert cj.wants_sync(rel, sync_last=True) is True
        assert cj.wants_sync(rel, sync_last=False) is False
    assert cj.wants_sync("run/eval_history.jsonl", sync_last=False) is True
    assert cj.wants_sync("run/replay_state.pt.tmp", sync_last=True) is False

    # 2. `sync()` pulls `replay_state.pt` strictly BEFORE `last.pt`
    job_dir = tmp_path / "test_job"
    (job_dir / "run").mkdir(parents=True)
    monkeypatch.setattr(cj, "ROOT", tmp_path)
    pulled: list[list[str]] = []

    def fake_rexec(s: str, job: dict[str, Any], code: str, **kw: Any) -> dict[str, Any]:
        return {
            "files": {
                "run/last.pt": [100, 10.0],
                "run/last.prev.pt": [90, 9.0],
                "run/replay_state.pt": [200, 10.0],
                "run/replay_state.prev.pt": [190, 9.0],
                "run/metrics.jsonl": [50, 10.0],
                "run/eval_history.jsonl": [40, 10.0],
            }
        }

    def fake_pull(s: str, job: dict[str, Any], rels: list[str], tar: bool) -> dict[str, Any]:
        pulled.append(list(rels))
        return {r: [1, 1.0] for r in rels}

    monkeypatch.setattr(cj, "rexec", fake_rexec)
    monkeypatch.setattr(cj, "pull", fake_pull)
    cj.sync({"name": "test_job"}, "sess-1")

    pt_order = [r[0] for r in pulled if len(r) == 1 and r[0].endswith(".pt")]
    assert pt_order.index("run/replay_state.pt") < pt_order.index("run/last.pt")
    assert pt_order.index("run/replay_state.prev.pt") < pt_order.index("run/last.pt")
    assert pt_order[-1] == "run/last.pt"

    # 3. `launch()` uploads `replay_state.pt` strictly BEFORE `last.pt`
    run_dir = job_dir / "run"
    (job_dir / "in").mkdir()
    (job_dir / "src.tgz").write_bytes(b"src")
    for fname in ("last.pt", "last.prev.pt", "replay_state.pt", "replay_state.prev.pt", "metrics.jsonl", "eval_history.jsonl"):
        (run_dir / fname).write_bytes(b"x")
    uploaded: list[str] = []

    monkeypatch.setattr(cj, "put", lambda s, job, src, dst: uploaded.append(dst))
    monkeypatch.setattr(cj, "rexec", lambda s, job, code, **kw: {"files": {}})
    monkeypatch.setattr(cj, "save", lambda job: None)
    monkeypatch.setattr(cj, "say", lambda name, msg: None)
    cj.launch({"name": "test_job", "gpu": "G4", "commit": "1234567890", "starts": [], "cmd": ["python", "-m", "aio.m2_train", "--resume"]}, vm=("s1", "G4"))
    assert "run/replay_state.pt" in uploaded
    assert "run/eval_history.jsonl" in uploaded
    assert uploaded.index("run/replay_state.pt") < uploaded.index("run/last.pt")
    assert uploaded.index("run/replay_state.prev.pt") < uploaded.index("run/last.pt")


def test_306_m3_train_collect_base_and_tree_threads_mv_ach_known() -> None:
    """`collect_base_and_tree_m2`, `train_base_step_m2`, and `train_tree_rl_step_m2` thread
    `mv_ach_known` cleanly through main rollouts, tree branches, and M.3 belief backward pass."""
    from aio.m2_net import AuxWorldHeadsM2
    from aio.m2_train import collect_base_and_tree_m2, train_base_step_m2, train_tree_rl_step_m2
    from aio.nodiff_env import ReadyBatch

    torch.manual_seed(17)
    dev = torch.device("cpu")
    raw = hflash.build(
        n=4, dims=(6, 3, 1, 1), family="constraint_conflict_cascade", seed=616, device="cpu", faults=0.0
    )
    b = raw.select_units([0, 0]).to(dev)
    b.cap.expose_obs[0] = True
    b.cap.expose_obs[1] = False

    pol = AIOM3Net(
        d=32, n_layers=1, n_heads=4, d_pair=8, n_plan_iters=1, window=16,
        lags=(1, 2, 4), max_lag=4, use_belief=True, d_belief_node=16, d_belief_edge=8,
    ).to(dev)
    pol_ema = AIOM3Net(
        d=32, n_layers=1, n_heads=4, d_pair=8, n_plan_iters=1, window=16,
        lags=(1, 2, 4), max_lag=4, use_belief=True, d_belief_node=16, d_belief_edge=8,
    ).to(dev)
    pol_ema.load_state_dict(pol.state_dict())
    aux = AuxWorldHeadsM2(d=32, d_pair_in=8, d_pair=8).to(dev)
    opt = torch.optim.AdamW(list(pol.parameters()) + list(aux.parameters()), lr=1e-3)

    rd = ReadyBatch(
        batch=b, teacher=None, dims=(6, 3), is_mech=False, seed=616,
        stay_windows=1, unpaired=torch.tensor([False, True], dtype=torch.bool),
    )
    ep = collect_base_and_tree_m2(
        rd, pol, steps=64, device=dev, mode="policy", amp=False,
        do_tree=True, n_forks=1, fork_k=6, fork_horizon=16, fork_batch=2,
        rng=torch.Generator().manual_seed(17), sim_device="cpu",
    )
    assert "mv_ach_known" in ep
    assert torch.equal(ep["mv_ach_known"][0], ep["mm"][0] > 0.5)
    assert bool(ep["mv_ach_known"][0].any().item()) is True
    assert bool(ep["mv_ach_known"][1].any().item()) is False
    assert ep["tree_records"], "expected at least one tree record"
    tr0 = ep["tree_records"][0]
    assert "mv_ach_known" in tr0
    idx_list = tr0["idx_b"].tolist()
    for li, orig_u in enumerate(idx_list):
        if orig_u == 0:
            assert torch.equal(tr0["mv_ach_known"][li], tr0["mm"][li] > 0.5)
        else:
            assert bool(tr0["mv_ach_known"][li].any().item()) is False

    pol.train()
    stats_b = train_base_step_m2(
        pol, pol_ema, aux, opt, ep,
        chunk_len=24, micro_batch=2, oracle_coef=0.5, world_coef=0.2, tr_coef=0.05,
        device=dev, amp=False,
    )
    assert all(torch.isfinite(torch.tensor(v)) for v in stats_b.values())
    stats_t = train_tree_rl_step_m2(
        pol, pol_ema, opt, ep, ep["tree_records"],
        micro_units=2, kl_coef=0.02, device=dev, amp=False,
    )
    assert all(torch.isfinite(torch.tensor(v)) for v in stats_t.values())

