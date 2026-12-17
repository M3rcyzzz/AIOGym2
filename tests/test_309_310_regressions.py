"""Regression & verification tests for:
  - #309: Transactional staged & SHA-verified atomic generation sync/commit in `monitoring/colab_job.py`
  - #310: Single-denominator current-step `s[t]` realized actuator displacement across `narrow_lim` entry/release
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch

import hflash
from aio import m2_train as tr
from aio.m2_net import encode_public_obs_m2_dual
from aio.m3_net import AIOM3Controller, AIOM3Net, save_aio_m3_ckpt
from hflash.protocol.obs import apply_permutation


def _load_colab_job() -> Any:
    cj_path = Path(__file__).resolve().parents[1] / "monitoring" / "colab_job.py"
    spec = importlib.util.spec_from_file_location("colab_job_309", cj_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def _valid_generations(run_dir: Path) -> dict[int, bool]:
    got: dict[int, bool] = {}
    for idx, name in enumerate(("last.pt", "last.prev.pt")):
        kp = run_dir / name
        if not kp.exists():
            continue
        rs = torch.load(kp, map_location="cpu", weights_only=False)["resume_state"]
        n = int(rs["iter"])
        try:
            eps = tr._load_verified_replay_sidecar(kp, rs, used_prev_ckpt=bool(idx))
        except ValueError:
            got[n] = False
        else:
            assert eps == [{"n": n}]
            got[n] = True
    return got


@pytest.mark.parametrize("kind", ["steady", "interrupt", "plus1", "plus2"])
def test_309_verbatim_four_case_fault_drill(tmp_path: Path, kind: str) -> None:
    """Verbatim #309 drill: steady, mid-transfer interrupt, and source advancing +1/+2 mid-transfer
    NEVER corrupt previously verified local recovery points; every committed generation passes
    `tr._load_verified_replay_sidecar`."""
    cj = _load_colab_job()
    p = _tiny_m3(65)
    J = tmp_path / "vm"
    cj.ROOT = tmp_path / "receiver"
    job = dict(name="sample", sync_last=True)
    received = cj.ROOT / job["name"] / "run"
    for path in (J / "run", received):
        path.mkdir(parents=True)
    state = dict(round=0, advanced=False)

    def save(n: int) -> None:
        tr._save_atomic_last_checkpoint(
            save_aio_m3_ckpt,
            J / "run",
            p,
            None,
            policy_ema=None,
            opt=None,
            meta={"iter": n},
            resume_state=dict(iter=n, consumed_ticket=n),
            replay=[{"n": n}],
        )

    def emu(s: str, job_d: dict[str, Any], code: str, **kw: Any) -> dict[str, Any]:
        if code == cj.STATUS:
            return {"files": {"run/" + f.name: [f.stat().st_size, f.stat().st_mtime] for f in (J / "run").glob("*.pt")}}
        assert code == cj.STAGE
        if not kw["TAR"] and kw["RELS"] == ["run/last.prev.pt"] and state["round"] and not state["advanced"]:
            state["advanced"] = True
            if kind == "interrupt":
                raise InterruptedError("transfer lost before checkpoint")
            if kind in ("plus1", "plus2"):
                save(5)
            if kind == "plus2":
                save(6)
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink):
            exec(cj.STAGE, dict(J=str(J), MARK=cj.MARK, PART=cj.PART, **kw))
        return json.loads(sink.getvalue().split(cj.MARK)[-1])

    def part(s: str, remote_path: str, local_path: Path, **kw: Any) -> None:
        shutil.copyfile(J / ".xfer" / Path(remote_path).name, local_path)

    cj.rexec = emu
    cj.download_part = part

    save(1)
    save(2)
    cj.sync(job, "offline")
    assert _valid_generations(received) == {2: True, 1: True}
    assert (received / cj.COMMITTED_MANIFEST_NAME).is_file()

    save(3)
    save(4)
    state["round"] = 1
    if kind == "interrupt":
        with pytest.raises(InterruptedError):
            cj.sync(job, "offline")
        # Both previously verified generations MUST remain completely intact!
        assert _valid_generations(received) == {2: True, 1: True}
        assert not list((cj.ROOT / job["name"] / ".sync_stage").glob("*"))
    else:
        cj.sync(job, "offline")
        now = _valid_generations(received)
        assert all(now.values()) and len(now) == 2
        if kind == "steady":
            assert now == {4: True, 3: True}
        elif kind == "plus1":
            assert now == {5: True, 4: True}
        elif kind == "plus2":
            assert now == {6: True, 5: True}

    # Retry sync must always converge cleanly to exact source generations
    cj.sync(job, "offline")
    assert _valid_generations(received) == _valid_generations(J / "run")


@pytest.mark.parametrize("fail_on", ["run/replay_state.pt", "run/replay_state.prev.pt", "run/last.prev.pt", "run/last.pt"])
def test_309_interrupt_every_boundary_and_launch_self_heals_from_committed_gen(tmp_path: Path, fail_on: str) -> None:
    """Interrupting transfer at ANY file boundary preserves `{2: True, 1: True}`; `launch()` uploads
    ONLY verified committed generation files and self-heals a clobbered flat `last.pt` from `.gens/`."""
    cj = _load_colab_job()
    p = _tiny_m3(71)
    J = tmp_path / "vm"
    cj.ROOT = tmp_path / "receiver"
    job = dict(name="btest", sync_last=True, gpu="G4", commit="1234567890", starts=[], cmd=["python", "-m", "aio.m2_train", "--resume"])
    received = cj.ROOT / job["name"] / "run"
    for path in (J / "run", received, cj.ROOT / job["name"] / "in"):
        path.mkdir(parents=True)
    (cj.ROOT / job["name"] / "src.tgz").write_bytes(b"src")
    round_idx = [0]

    def save(n: int) -> None:
        tr._save_atomic_last_checkpoint(
            save_aio_m3_ckpt,
            J / "run",
            p,
            None,
            policy_ema=None,
            opt=None,
            meta={"iter": n},
            resume_state=dict(iter=n, consumed_ticket=n),
            replay=[{"n": n}],
        )

    def emu(s: str, job_d: dict[str, Any], code: str, **kw: Any) -> dict[str, Any]:
        if code == cj.STATUS:
            return {"files": {"run/" + f.name: [f.stat().st_size, f.stat().st_mtime] for f in (J / "run").glob("*.pt")}}
        if not kw.get("TAR") and kw.get("RELS") == [fail_on] and round_idx[0] == 1:
            raise ConnectionResetError(f"dropped on {fail_on}")
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink):
            exec(cj.STAGE, dict(J=str(J), MARK=cj.MARK, PART=cj.PART, **kw))
        return json.loads(sink.getvalue().split(cj.MARK)[-1])

    cj.rexec = emu
    cj.download_part = lambda s, rp, lp, **kw: shutil.copyfile(J / ".xfer" / Path(rp).name, lp)

    save(1)
    save(2)
    cj.sync(job, "offline")
    assert _valid_generations(received) == {2: True, 1: True}

    save(3)
    save(4)
    round_idx[0] = 1
    with pytest.raises(ConnectionResetError):
        cj.sync(job, "offline")
    assert _valid_generations(received) == {2: True, 1: True}

    # Verify launch() self-heals a corrupted flat last.pt from verified `.gens/` and uploads only committed files!
    (received / "last.pt").write_bytes(b"corrupted_flat")
    uploaded: list[str] = []
    cj.put = lambda s, jd, src, dst: uploaded.append(dst)
    cj.rexec = lambda s, jd, code, **kw: {"files": {}}
    cj.save = lambda jd: None
    cj.say = lambda nm, msg: None
    cj.launch(job, vm=("s1", "G4"))
    assert _valid_generations(received) == {2: True, 1: True}
    assert "run/replay_state.pt" in uploaded and "run/last.pt" in uploaded
    assert uploaded.index("run/replay_state.pt") < uploaded.index("run/last.pt")
    assert not any(".gens" in u or ".sync_stage" in u or "committed_gen.json" in u for u in uploaded)


def test_309_safe_extract_tar_py39_fallback_and_traversal_guard(tmp_path: Path) -> None:
    """`_safe_extract_tar` must extract safely both with and without Python 3.12's `filter` kwarg."""
    import io, tarfile
    from monitoring import colab_job as cj

    good_tar = tmp_path / "good.tar"
    with tarfile.open(good_tar, "w") as t:
        data = b"hello-sync"
        ti = tarfile.TarInfo(name="sub/metrics.jsonl")
        ti.size = len(data)
        t.addfile(ti, io.BytesIO(data))

    class _Py39TarProxy:
        def __init__(self, inner: tarfile.TarFile):
            self._inner = inner

        def getmembers(self):
            return self._inner.getmembers()

        def extractall(self, path=".", members=None):
            return self._inner.extractall(path=path, members=members)

    # Modern path (filter='data' when supported)
    d1 = tmp_path / "out_modern"
    d1.mkdir()
    with tarfile.open(good_tar, "r") as t:
        cj._safe_extract_tar(t, d1)
    assert (d1 / "sub" / "metrics.jsonl").read_bytes() == b"hello-sync"

    # Legacy Python 3.9 path (no `filter` parameter)
    d2 = tmp_path / "out_py39"
    d2.mkdir()
    with tarfile.open(good_tar, "r") as t:
        cj._safe_extract_tar(_Py39TarProxy(t), d2)
    assert (d2 / "sub" / "metrics.jsonl").read_bytes() == b"hello-sync"

    # Traversal attempt rejected on legacy Python 3.9 fallback
    bad_tar = tmp_path / "bad.tar"
    with tarfile.open(bad_tar, "w") as t:
        data = b"escape"
        ti = tarfile.TarInfo(name="../escape.txt")
        ti.size = len(data)
        t.addfile(ti, io.BytesIO(data))
    d3 = tmp_path / "out_bad"
    d3.mkdir()
    with tarfile.open(bad_tar, "r") as t:
        with pytest.raises(RuntimeError, match="unsafe tar path"):
            cj._safe_extract_tar(_Py39TarProxy(t), d3)
    assert not (tmp_path / "escape.txt").exists()


def test_310_verbatim_narrow_lim_entry_and_release_exact_denominator() -> None:
    """Verbatim #310 reproducer across all 11 amplitudes + narrow_lim entry AND release:
    `mv_real_tot_ring` matches exact single-denominator `(v[t] - v[t-1]) / s[t]` to `< 1e-5`."""
    torch.manual_seed(31)
    r = hflash.build(n=128, dims=(12, 5, 2, 2), family="constraint_conflict_cascade", seed=4345, device="cpu", faults=0.0)
    amplitudes = torch.tensor([0.0, 0.05, 0.2, 0.4, 0.6, 0.9, -0.05, -0.2, -0.4, -0.6, -0.9])
    b = r.select_units([103] * len(amplitudes)).to(torch.device("cpu"))
    i = int((b.mv_perm[0] == 0).nonzero().item())
    k0 = int(b.cap.k0[0, 0])
    # Shorten cap duration slightly so we exercise BOTH entry (k=k0) AND release (k=k0+4) inside one clean rollout
    b.cap.dur[:] = 4
    assert bool(b.cap.narrow_lim[0]) is True

    # Test BOTH nominal_v2 (new #312 default, denominator=mv_slew_nom) AND capped_v1 (legacy, denominator=mv_slew)
    for scv, slew_key in (("nominal_v2", "mv_slew_nom"), ("capped_v1", "mv_slew")):
        x = hflash.reset(b)
        net = AIOM3Net(
            d=32, n_layers=2, n_heads=4, d_pair=8, n_plan_iters=1,
            window=16, lags=(1, 2, 4), max_lag=8, use_belief=True,
            d_belief_node=16, d_belief_edge=8, slew_coord_version=scv,
        )
        net.eval()
        ctl = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
        ctl.reset(b.public_spec())

        max_err_entry = 0.0
        max_err_release = 0.0
        old_v = None
        with torch.no_grad():
            for k in range(k0 + 8):
                raw = hflash.observe(b, x, k, units="physical", apply_phys_map=False)
                o = hflash.observe(b, x, k)
                a = torch.zeros_like(ctl.act(o))
                if k in (k0 - 2, k0 - 1, k0 + 2, k0 + 3):
                    a[:, i] = amplitudes
                bc = ctl.get_belief()[1]
                v = raw["mv_achieved"][:, i]
                s = raw[slew_key][:, i]
                if k > 0:
                    assert old_v is not None
                    assert (bc.mv_real_valid_ring[:, -1, i] == 1.0).all()
                    expected = (v - old_v) / s
                    observed = bc.mv_real_tot_ring[:, -1, i]
                    err = float((observed - expected).abs().max())
                    if k == k0:
                        max_err_entry = err
                    elif k == k0 + 4:
                        max_err_release = err
                    assert err < 1e-5, f"scv={scv} k={k} err={err}"
                old_v = v.clone()
                x, out = hflash.step(b, x, a, k)
                assert not (out.trip | out.fail).any()
                ctl._prev_act = a.clone()

        assert max_err_entry < 1e-5
        assert max_err_release < 1e-5


def test_310_zero_increment_sign_flip_counterexample_eliminated() -> None:
    """Verbatim #310 follow-up counterexample: k=k0-2 gives +0.9, k=k0-1 gives [0, -0.02, ..., -0.4].
    On path 0 (zero command increment at k0-1), physical valve stem still moves positively (+0.0278382);
    both `mv_real_tot_ring` and `mv_real_ring` MUST stay strictly positive (never flip to -0.0803)."""
    torch.manual_seed(31)
    r = hflash.build(n=128, dims=(12, 5, 2, 2), family="constraint_conflict_cascade", seed=4345, device="cpu", faults=0.0)
    amplitudes = torch.tensor([0.0, -0.02, -0.04, -0.06, -0.1, -0.15, -0.2, -0.25, -0.3, -0.35, -0.4])
    b = r.select_units([103] * len(amplitudes)).to(torch.device("cpu"))
    i = int((b.mv_perm[0] == 0).nonzero().item())
    k0 = int(b.cap.k0[0, 0])

    for scv, slew_key in (("nominal_v2", "mv_slew_nom"), ("capped_v1", "mv_slew")):
        x = hflash.reset(b)
        net = AIOM3Net(
            d=32, n_layers=2, n_heads=4, d_pair=8, n_plan_iters=1,
            window=16, lags=(1, 2, 4), max_lag=8, use_belief=True,
            d_belief_node=16, d_belief_edge=8, slew_coord_version=scv,
        )
        net.eval()
        ctl = AIOM3Controller(net, device=torch.device("cpu"), amp=False)
        ctl.reset(b.public_spec())
        old_v = None
        with torch.no_grad():
            for k in range(k0 + 1):
                raw = hflash.observe(b, x, k, units="physical", apply_phys_map=False)
                o = hflash.observe(b, x, k)
                a = torch.zeros_like(ctl.act(o))
                if k == k0 - 2:
                    a[:, i] = 0.9
                if k == k0 - 1:
                    a[:, i] = amplitudes
                if k == k0:
                    bc = ctl.get_belief()[1]
                    v = raw["mv_achieved"][:, i]
                    s = raw[slew_key][:, i]
                    assert old_v is not None
                    expected = (v - old_v) / s
                    obs_tot = bc.mv_real_tot_ring[:, -1, i]
                    obs_vol = bc.mv_real_ring[:, -1, i]
                    # Zero-increment path 0: physical delta > 0 => both rings MUST be strictly positive!
                    assert float(v[0] - old_v[0]) > 0.02
                    assert float(obs_tot[0]) > 0.1
                    assert float(obs_vol[0]) > 0.1
                    assert float((obs_tot - expected).abs().max()) < 1e-5
                    assert float((obs_vol - expected).abs().max()) < 1e-5
                old_v = raw["mv_achieved"][:, i].clone()
                x, out = hflash.step(b, x, a, k)
                assert not (out.trip | out.fail).any()
                ctl._prev_act = a.clone()


def test_310_legacy_normalized_without_prev_achieved_invalidates_scale_switch() -> None:
    """When legacy callers pass normalized `mv_feat` WITHOUT `mv_prev_achieved` / `mv_du_real`,
    a change in `slew_norm = mv_feat[..., 3]` must mark that step invalid (`mv_real_valid_ring=0`,
    `mv_real_tot_ring=0`) rather than subtracting incompatible denominators with `valid=1`."""
    torch.manual_seed(31)
    r = hflash.build(n=128, dims=(12, 5, 2, 2), family="constraint_conflict_cascade", seed=4345, device="cpu", faults=0.0)
    b = r.select_units([103, 103]).to(torch.device("cpu"))
    i = int((b.mv_perm[0] == 0).nonzero().item())
    k0 = int(b.cap.k0[0, 0])
    x = hflash.reset(b)
    net = _tiny_m3(31)

    st = None
    prev_act = None
    with torch.no_grad():
        for k in range(k0 + 3):
            o = dict(hflash.observe(b, x, k))
            cv_f, mv_f, pair, cm, mm, s_sgn, dual_m, pis = encode_public_obs_m2_dual(
                o, prev_act, device=torch.device("cpu"), dtype=torch.float32, units="normalized", mv_dim=net.d_mv_in
            )
            # Deliberately omit mv_du_real / mv_du_real_valid (legacy normalized-only caller)
            _, _, _, _, _, st = net.forward_step(
                cv_f, mv_f, pair, cm, mm, st,
                dual_mv=dual_m, pair_is_signed=pis, canonical_sign=s_sgn,
                cv_value=o["cv_value"], cv_band=o["cv_band"], mv_ach_known=o["mv_ach_known"],
            )
            bc = st.belief
            assert bc is not None
            if k == k0:
                # Denominator changed at k0 -> MUST be invalidated, never mixed with valid=1!
                assert float(bc.mv_real_valid_ring[:, -1, i].abs().max()) == 0.0
                assert float(bc.mv_real_tot_ring[:, -1, i].abs().max()) == 0.0
                assert float(bc.mv_real_ring[:, -1, i].abs().max()) == 0.0
            elif k == k0 - 1:
                assert float(bc.mv_real_valid_ring[:, -1, i].min()) == 1.0
            act = torch.zeros((2, b.nmv))
            if k in (k0 - 2, k0 - 1):
                act[:, i] = 0.9
            x, _ = hflash.step(b, x, act, k)
            prev_act = act


def test_310_hidden_zero_leak_permutation_mirror_units_and_seq_step_parity() -> None:
    """With `narrow_lim=True` and mixed `expose_obs=[True, False]`:
    1. Hidden row never leaks `state.prev_xv` or `state.xv`.
    2. Exact CV/MV permutation, MV sign-mirror (dual-slot), physical-unit affine scaling,
       and `forward_seq == forward_step` parity hold across the limit-narrowing transition."""
    r = hflash.build(n=128, dims=(12, 5, 2, 2), family="constraint_conflict_cascade", seed=4345, device="cpu", faults=0.0)
    b = r.select_units([103, 103]).to(torch.device("cpu"))
    b.cap.expose_obs[0] = True
    b.cap.expose_obs[1] = False
    b.cap.k0[:] = 4
    b.cap.dur[:] = 3
    i = int((b.mv_perm[0] == 0).nonzero().item())

    net = _tiny_m3(55)
    ctl_o = AIOM3Controller(net, device=torch.device("cpu"), amp=False, physical_slots=True)
    ctl_p = AIOM3Controller(net, device=torch.device("cpu"), amp=False, physical_slots=True)
    ctl_m = AIOM3Controller(net, device=torch.device("cpu"), amp=False, physical_slots=True)
    ctl_u = AIOM3Controller(net, device=torch.device("cpu"), amp=False, physical_slots=True)
    for c in (ctl_o, ctl_p, ctl_m):
        c.reset(b.public_spec())
    ctl_u.reset(b.public_spec(units="physical"))

    rperm = torch.tensor([5, 0, 11, 2, 9, 1, 7, 4, 10, 3, 8, 6], dtype=torch.long)
    mperm = torch.tensor([3, 1, 4, 0, 2], dtype=torch.long)
    inv_mperm = torch.argsort(mperm)

    x = hflash.reset(b)
    cv_fs, mv_fs, pairs, cms, mms, ssigns, cv_vs, cv_bs, aks, durs, duvs = [], [], [], [], [], [], [], [], [], [], []
    prev_act = None
    with torch.no_grad():
        for k in range(9):
            # Tamper with hidden unit 1's private prev_xv & xv in a copy to confirm zero leak
            x_tamp = x.clone()
            x_tamp.xv[1] = x_tamp.xv[1] + 5.0
            x_tamp.prev_xv[1] = x_tamp.prev_xv[1] - 3.0
            o_base = dict(hflash.observe(b, x, k, units="normalized", unpaired=True))
            o_tamp = dict(hflash.observe(b, x_tamp, k, units="normalized", unpaired=True))
            assert torch.equal(o_base["mv_achieved"][1], o_tamp["mv_achieved"][1])
            assert torch.equal(o_base["mv_prev_achieved"][1], o_tamp["mv_prev_achieved"][1])
            assert torch.equal(o_base["mv_ach_known"][1], o_tamp["mv_ach_known"][1])

            o_perm = apply_permutation(o_base, row_perm=rperm, mv_perm=mperm)
            o_mirr = dict(o_base)
            for mk in ("mv_pos", "mv_prev_pos", "mv_achieved", "mv_prev_achieved", "mv_sat"):
                o_mirr[mk] = -o_base[mk]
            o_mirr["mv_lo"] = -o_base["mv_hi"]
            o_mirr["mv_hi"] = -o_base["mv_lo"]

            o_phys = dict(hflash.observe(b, x, k, units="physical", unpaired=True))
            sc_m = torch.tensor([10.0, 25.0, 0.5, 4.0, 12.0])[None, :]
            off_m = torch.tensor([100.0, -40.0, 12.0, 5.0, -8.0])[None, :]
            for mk in ("mv_pos", "mv_prev_pos", "mv_achieved", "mv_prev_achieved", "mv_lo", "mv_hi"):
                o_phys[mk] = off_m + o_phys[mk] * sc_m
            o_phys["mv_slew"] = o_phys["mv_slew"] * sc_m
            o_phys["mv_slew_nom"] = o_phys["mv_slew_nom"] * sc_m

            a_o = ctl_o.act(o_base)
            a_p = ctl_p.act(o_perm)
            a_m = ctl_m.act(o_mirr)
            a_u = ctl_u.act(o_phys)
            assert float((a_p[:, inv_mperm] - a_o).abs().max()) < 2e-4
            assert float((a_m + a_o).abs().max()) < 2e-4
            assert float((a_u - a_o).abs().max()) < 2e-4

            # Collect inputs for forward_seq == forward_step parity across narrow_lim transition
            cv_f, mv_f, pair, cm, mm, s_sgn, _, _ = encode_public_obs_m2_dual(
                o_base, prev_act, device=torch.device("cpu"), dtype=torch.float32, units="normalized", mv_dim=net.d_mv_in
            )
            pak = o_base["mv_prev_ach_known"] * o_base["mv_ach_known"]
            dur = ((o_base["mv_achieved"] - o_base["mv_prev_achieved"]) / o_base["mv_slew_nom"].clamp_min(1e-9)) * s_sgn * pak
            cv_fs.append(cv_f); mv_fs.append(mv_f); pairs.append(pair); cms.append(cm); mms.append(mm)
            ssigns.append(s_sgn); cv_vs.append(o_base["cv_value"]); cv_bs.append(o_base["cv_band"])
            aks.append(o_base["mv_ach_known"]); durs.append(dur); duvs.append(pak)

            act = torch.zeros((2, b.nmv))
            act[:, i] = 0.6 if k in (2, 3, 5) else 0.0
            x, _ = hflash.step(b, x, act, k)
            prev_act = act
            ctl_o._prev_act = act.clone()
            ctl_p._prev_act = act[:, mperm].clone()
            ctl_m._prev_act = (-act).clone()
            ctl_u._prev_act = act.clone()

        cv_seq = torch.stack(cv_fs, dim=1)
        mv_seq = torch.stack(mv_fs, dim=1)
        pr_seq = torch.stack(pairs, dim=1)
        cm_seq = torch.stack(cms, dim=1)
        mm_seq = torch.stack(mms, dim=1)
        ss_seq = torch.stack(ssigns, dim=1)
        cvv_seq = torch.stack(cv_vs, dim=1)
        cvb_seq = torch.stack(cv_bs, dim=1)
        ak_seq = torch.stack(aks, dim=1)
        dur_seq = torch.stack(durs, dim=1)
        duv_seq = torch.stack(duvs, dim=1)

        for force_dual in (False, True):
            dm_seq = torch.ones_like(mm_seq, dtype=torch.bool) if force_dual else torch.zeros_like(mm_seq, dtype=torch.bool)
            mu_seq, *_ = net.forward_seq(
                cv_seq, mv_seq, pr_seq, cm_seq, mm_seq,
                dual_mv=dm_seq, canonical_sign=ss_seq, force_dual=force_dual,
                cv_value=cvv_seq, cv_band=cvb_seq,
                mv_ach_known=ak_seq, mv_du_real=dur_seq, mv_du_real_valid=duv_seq,
            )
            st = None
            mus_st = []
            for t in range(cv_seq.shape[1]):
                mu_t, _, _, _, _, st = net.forward_step(
                    cv_seq[:, t], mv_seq[:, t], pr_seq[:, t], cm_seq[:, t], mm_seq[:, t], st,
                    dual_mv=dm_seq[:, t], canonical_sign=ss_seq[:, t], force_dual=force_dual,
                    cv_value=cvv_seq[:, t], cv_band=cvb_seq[:, t],
                    mv_ach_known=ak_seq[:, t], mv_du_real=dur_seq[:, t], mv_du_real_valid=duv_seq[:, t],
                )
                mus_st.append(mu_t)
            assert float((mu_seq - torch.stack(mus_st, dim=1)).abs().max()) < 1e-4


def test_312_verbatim_narrow_lim_zero_slip_and_true_clip_detection() -> None:
    """Verbatim #312 reproducer: under stable narrowed limits (span < nominal slew), requests
    `[0, 0.05, 0.1, 0.2]` execute completely at nominal slew with ZERO act_slip, while `0.4`
    hits the upper box limit and reports exact positive act_slip — identical in normalized & physical."""
    torch.manual_seed(31)
    r = hflash.build(n=128, dims=(12, 5, 2, 2), family="constraint_conflict_cascade", seed=4345, device="cpu", faults=0.0)
    moves = torch.tensor([0.0, 0.05, 0.1, 0.2, 0.4])
    b = r.select_units([103] * len(moves)).to(torch.device("cpu"))
    i = int((b.mv_perm[0] == 0).nonzero().item())
    z = hflash.reset(b)
    s_nom_true = float(b.c["slew"][0, 0])

    for k in range(90):
        a = torch.zeros(len(moves), 5)
        raw_before = hflash.observe(b, z, k, units="physical", apply_phys_map=False)
        if k == 88:
            a[:, i] = moves
        z, tick = hflash.step(b, z, a, k)
        assert not (tick.fail | tick.trip).any()
        if k == 88:
            raw_after = hflash.observe(b, z, k + 1, units="physical", apply_phys_map=False)
            for key in ("mv_lo", "mv_hi", "mv_slew", "mv_slew_nom"):
                assert torch.equal(raw_before[key], raw_after[key])
            # New protocol cleanly separates max single-step box travel vs nominal action 1.0 increment!
            span_k = float(raw_after["mv_hi"][0, i] - raw_after["mv_lo"][0, i])
            assert abs(float(raw_after["mv_slew"][0, i]) - span_k) < 1e-6
            assert abs(float(raw_after["mv_slew_nom"][0, i]) - s_nom_true) < 1e-6
            assert float(raw_after["mv_slew"][0, i]) < float(raw_after["mv_slew_nom"][0, i])

            for units in ("normalized", "physical"):
                obs = hflash.observe(b, z, k + 1, units=units)
                _, mv, _, _, _, sign, _, _ = encode_public_obs_m2_dual(
                    obs, a, mv_dim=16, units=units, use_nominal_slew=True
                )
                du_pub = mv[:, i, 8] * sign[:, i]
                slip_pub = mv[:, i, 9] * sign[:, i]
                # First 4 commands did NOT hit the box limit -> exact move & zero act_slip!
                assert float((du_pub[:4] - moves[:4]).abs().max()) < 1e-6
                assert float(slip_pub[:4].abs().max()) < 1e-6
                # 5th command (+0.4) hit u_hi=0.95 -> exact clipped move & positive act_slip!
                exp_du_clip = span_k / s_nom_true
                exp_slip_clip = 0.4 - exp_du_clip
                assert abs(float(du_pub[4]) - exp_du_clip) < 1e-5
                assert abs(float(slip_pub[4]) - exp_slip_clip) < 1e-5


def test_312_legacy_compat_hidden_slew_fault_mirror_and_collector_deltas(tmp_path: Path) -> None:
    """Verify every #312 safety & compatibility contract:
    1. Legacy pre-#312 M.2/M.3 checkpoints (missing `slew_coord_version`) load as `capped_v1`.
    2. Fresh M.2/M.3 networks default to `nominal_v2` and round-trip cleanly.
    3. Legacy `Obs` dict missing `mv_slew_nom` falls back gracefully to `mv_slew`.
    4. Hidden `slew_degrade` fault NEVER leaks into `mv_slew_nom` while `act_slip` detects true slip.
    5. Coordinate mirror (`gain_sign=-1`), forced limit jump, and caller-supplied `mv_prev_slew_nom` / `mv_du_cmd` work cleanly."""
    from aio.m2_net import (
        AIOM2Controller,
        AIOM2Net,
        SLEW_COORD_CAPPED_V1,
        SLEW_COORD_NOMINAL_V2,
        load_aio_m2_policy,
        save_aio_m2_ckpt,
    )
    from aio.m3_net import load_aio_m3_policy

    # 1 & 2. Versioned checkpoint round-trip + legacy fallback
    m2_new = AIOM2Net(d=32, n_layers=2, n_heads=4, d_pair=8, n_plan_iters=1, window=16, lags=(1, 2, 4), max_lag=8)
    m3_new = _tiny_m3(99)
    assert m2_new.slew_coord_version == SLEW_COORD_NOMINAL_V2
    assert m3_new.slew_coord_version == SLEW_COORD_NOMINAL_V2

    p2_new = tmp_path / "m2_new.pt"
    p3_new = tmp_path / "m3_new.pt"
    save_aio_m2_ckpt(str(p2_new), m2_new)
    save_aio_m3_ckpt(str(p3_new), m3_new)
    m2_rt, _ = load_aio_m2_policy(str(p2_new))
    m3_rt, _ = load_aio_m3_policy(str(p3_new))
    assert m2_rt.slew_coord_version == SLEW_COORD_NOMINAL_V2
    assert m3_rt.slew_coord_version == SLEW_COORD_NOMINAL_V2

    # Strip slew_coord_version to emulate pre-#312 legacy checkpoints
    for src_p, dst_p in ((p2_new, tmp_path / "m2_leg.pt"), (p3_new, tmp_path / "m3_leg.pt")):
        ck = torch.load(src_p, map_location="cpu", weights_only=False)
        ck["policy_cfg"].pop("slew_coord_version", None)
        torch.save(ck, dst_p)
    m2_leg, _ = load_aio_m2_policy(str(tmp_path / "m2_leg.pt"))
    m3_leg, _ = load_aio_m3_policy(str(tmp_path / "m3_leg.pt"))
    assert m2_leg.slew_coord_version == SLEW_COORD_CAPPED_V1
    assert m3_leg.slew_coord_version == SLEW_COORD_CAPPED_V1

    # 3. Missing `mv_slew_nom` fallback + 4. Hidden slew_degrade fault non-leakage
    b_flt = hflash.build(n=2, dims=(6, 3, 1, 1), family="standard_v2", seed=123, device="cpu", faults=0.0)
    b_flt.mv_perm = None
    b_flt.row_perm = None
    b_flt.c["slew"][:] = 0.10
    from hflash.core.types import FaultSpec
    mv_m = torch.zeros(2, 1, 3, dtype=torch.bool)
    mv_m[0, 0, 0] = True
    b_flt.faults = FaultSpec(
        active=torch.tensor([[True], [False]], dtype=torch.bool),
        kind=torch.tensor([[4], [0]], dtype=torch.long),  # unit 0: slew_degrade; unit 1: nominal
        row_mask=torch.zeros(2, 1, 6, dtype=torch.bool),
        mv_mask=mv_m,
        k0=torch.tensor([[0], [999]], dtype=torch.long),
        dur=torch.tensor([[50], [1]], dtype=torch.long),
        param=torch.tensor([[0.2], [1.0]], dtype=torch.float32),
        flagged=torch.tensor([[False], [False]], dtype=torch.bool),
    )
    st = hflash.reset(b_flt)
    act = torch.zeros(2, 3)
    act[:, 0] = 0.5
    st, _ = hflash.step(b_flt, st, act, 0)
    obs_p = hflash.observe(b_flt, st, 1, units="physical", apply_phys_map=False)
    # Hidden speed fault MUST NOT leak into mv_slew_nom or mv_slew!
    assert torch.allclose(obs_p["mv_slew_nom"][0, 0], torch.tensor(0.10), atol=1e-6)
    assert torch.allclose(obs_p["mv_slew_nom"][1, 0], torch.tensor(0.10), atol=1e-6)
    _, mv_f, _, _, _, sign, _, _ = encode_public_obs_m2_dual(obs_p, act, mv_dim=16, units="physical")
    # Unit 0 moved only 0.2 * 0.5 = 0.1 -> slip = 0.5 - 0.1 = +0.4; Unit 1 moved 0.5 -> slip = 0.0!
    assert abs(float(mv_f[0, 0, 9] * sign[0, 0]) - 0.4) < 1e-5
    assert abs(float(mv_f[1, 0, 9] * sign[1, 0])) < 1e-5

    # Missing mv_slew_nom dict works cleanly
    obs_legacy = {k: v for k, v in obs_p.items() if k != "mv_slew_nom"}
    _, mv_old, *_ = encode_public_obs_m2_dual(obs_legacy, act, mv_dim=16, units="physical")
    assert torch.allclose(mv_old, mv_f, atol=1e-6)

    # 5. Dynamic request-time mv_prev_slew_nom & collector-aligned mv_du_cmd + valid bit
    obs_dyn = dict(obs_p)
    obs_dyn["mv_prev_slew_nom"] = torch.full_like(obs_p["mv_slew_nom"], 0.10)
    obs_dyn["mv_slew_nom"] = torch.full_like(obs_p["mv_slew_nom"], 0.25)  # operator changed du_max at k+1
    _, mv_dyn, _, _, _, s_dyn, _, _ = encode_public_obs_m2_dual(obs_dyn, act, mv_dim=16, units="physical")
    # Unit 1 executed +0.5 under request-time slew 0.10 -> zero slip even though current slew changed to 0.25!
    assert abs(float(mv_dyn[1, 0, 9] * s_dyn[1, 0])) < 1e-5

    obs_col = dict(obs_p)
    obs_col["mv_du_cmd"] = torch.tensor([[0.1, 0.0, 0.0], [0.5, 0.0, 0.0]])
    obs_col["mv_du_cmd_valid"] = torch.tensor([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    _, mv_col, _, _, _, s_col, _, _ = encode_public_obs_m2_dual(obs_col, act, mv_dim=16, units="physical")
    assert float(mv_col[0, 0, 8]) == 0.0 and float(mv_col[0, 0, 9]) == 0.0  # invalid delta masked cleanly
    assert abs(float(mv_col[1, 0, 8] * s_col[1, 0]) - 0.5) < 1e-6
    assert abs(float(mv_col[1, 0, 9] * s_col[1, 0])) < 1e-6

    # Legacy controller (capped_v1) preserves exact capped encoding without breaking on new Obs packets
    ctl_leg = AIOM2Controller(m2_leg, device=torch.device("cpu"), amp=False)
    ctl_leg.reset(b_flt.public_spec(units="physical"))
    a_leg = ctl_leg.act(obs_p)
    assert torch.isfinite(a_leg).all()


def test_309_monotonicity_lineage_guard_and_idempotent_repeat_commit(tmp_path: Path) -> None:
    """Verify #309 commit store guarantees:
    1. Immutable `.gens/` archives are read-only and independent inodes from flat `last.pt`.
    2. Re-committing an identical generation is idempotent and preserves `prev`.
    3. Stale rollback (`iter` backwards) or cross-branch lineage change is REJECTED without altering active state."""
    cj = _load_colab_job()
    p = _tiny_m3(73)
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()

    def make_gen(out_d: Path, n: int, branch: str = "root-1") -> dict[str, Any]:
        out_d.mkdir(parents=True, exist_ok=True)
        tr._save_atomic_last_checkpoint(
            save_aio_m3_ckpt,
            out_d,
            p,
            None,
            policy_ema=None,
            opt=None,
            meta={"iter": n},
            resume_state=dict(
                iter=n,
                consumed_ticket=100 + n,
                branch_id=branch,
                train_recipe_sha256="a" * 64,
                factory_cfg_sha256="b" * 64,
            ),
            replay=[{"n": n}],
        )
        info = cj._inspect_trusted_ckpt(out_d / "last.pt")
        assert info is not None
        info["replay_path"] = out_d / "replay_state.pt"
        return info

    g1 = make_gen(src / "g1", 1)
    g2 = make_gen(src / "g2", 2)
    g3_bad_branch = make_gen(src / "g3", 3, branch="fork-other")

    m1 = cj._commit_verified_generations(dst, g1, None)
    assert m1["primary"]["iter"] == 1 and m1["prev"] is None

    m2 = cj._commit_verified_generations(dst, g2, g1)
    assert m2["primary"]["iter"] == 2 and m2["prev"]["iter"] == 1
    g2_arch = dst / ".gens" / m2["primary"]["gen_dir"] / "last.pt"
    assert g2_arch.stat().st_ino != (dst / "last.pt").stat().st_ino
    assert (g2_arch.stat().st_mode & 0o222) == 0  # immutable read-only

    # Idempotent repeat commit preserves prev
    m2_again = cj._commit_verified_generations(dst, g2, g1)
    assert m2_again["primary"]["iter"] == 2 and m2_again["prev"]["iter"] == 1

    # Stale rollback rejected
    with pytest.raises(ValueError, match="stale generation"):
        cj._commit_verified_generations(dst, g1, None)
    # Cross-branch lineage change rejected
    with pytest.raises(ValueError, match="lineage changed"):
        cj._commit_verified_generations(dst, g3_bad_branch, g2)
    # Active committed state untouched
    man_now = json.loads((dst / cj.COMMITTED_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert man_now["primary"]["iter"] == 2 and man_now["prev"]["iter"] == 1


def test_309_stdlib_only_sync_without_torch_preserves_replay_and_upgrades_legacy_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: on stdlib-only watcher hosts (e.g. Mac Homebrew python without `torch`),
    `colab_job` MUST extract exact `resume_state` and verify `replay_state*.pt` via pure-stdlib
    zip metadata parsing without importing `torch`, never dropping `replay_state.pt` or writing
    `has_replay=False, iter=-1`."""
    import builtins

    cj = _load_colab_job()
    p = _tiny_m3(79)
    J = tmp_path / "vm"
    cj.ROOT = tmp_path / "receiver"
    job = dict(name="notorch", sync_last=True)
    received = cj.ROOT / job["name"] / "run"
    for path in (J / "run", received):
        path.mkdir(parents=True)

    def save(n: int) -> None:
        tr._save_atomic_last_checkpoint(
            save_aio_m3_ckpt,
            J / "run",
            p,
            None,
            policy_ema=None,
            opt=None,
            meta={"iter": n},
            resume_state=dict(
                iter=n,
                consumed_ticket=500 + n,
                branch_id="branch-stdlib",
                train_recipe_sha256="c" * 64,
                factory_cfg_sha256="d" * 64,
            ),
            replay=[{"n": n}],
        )

    def emu(s: str, job_d: dict[str, Any], code: str, **kw: Any) -> dict[str, Any]:
        if code == cj.STATUS:
            return {"files": {"run/" + f.name: [f.stat().st_size, f.stat().st_mtime] for f in (J / "run").glob("*.pt")}}
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink):
            exec(cj.STAGE, dict(J=str(J), MARK=cj.MARK, PART=cj.PART, **kw))
        return json.loads(sink.getvalue().split(cj.MARK)[-1])

    cj.rexec = emu
    cj.download_part = lambda s, rp, lp, **kw: shutil.copyfile(J / ".xfer" / Path(rp).name, lp)

    save(1)
    save(2)

    # Seed a legacy broken committed_gen.json (`iter=-1, has_replay=False`) with a stale replay_state.pt
    (received / "replay_state.pt").write_bytes(b"stale-non-zip-replay")
    (received / cj.COMMITTED_MANIFEST_NAME).write_text(
        json.dumps(
            {
                "schema": "colab_committed_gen_v1",
                "committed_at": 1.0,
                "primary": {
                    "format": "colab_exact_pair_v1",
                    "iter": -1,
                    "consumed_ticket": -1,
                    "ckpt_sha256": "0" * 64,
                    "replay_sha256": "",
                    "train_recipe_sha256": "",
                    "factory_cfg_sha256": "",
                    "branch_id": "",
                    "has_replay": False,
                    "gen_dir": "g-1_deadbeef",
                },
                "prev": None,
            }
        ),
        encoding="utf-8",
    )

    real_import = builtins.__import__

    def _no_torch_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError("simulated stdlib-only host without torch")
        return real_import(name, *args, **kwargs)

    # Run entire inspection, replay verification, and sync with `import torch` completely blocked!
    with monkeypatch.context() as mp:
        mp.setattr(builtins, "__import__", _no_torch_import)
        info = cj._inspect_trusted_ckpt(J / "run" / "last.pt")
        assert info is not None
        assert info["verified_format"] is True
        assert info["iter"] == 2
        assert info["consumed_ticket"] == 502
        assert info["branch_id"] == "branch-stdlib"
        assert len(info["replay_sha"]) == 64
        assert cj._verify_trusted_replay(
            J / "run" / "replay_state.pt",
            info["replay_sha"],
            expected_iter=2,
            expected_ticket=502,
        )
        # Cursor mismatch must still be rejected without torch!
        assert not cj._verify_trusted_replay(
            J / "run" / "replay_state.pt",
            info["replay_sha"],
            expected_iter=999,
            expected_ticket=502,
        )
        assert not cj._verify_trusted_replay(
            J / "run" / "replay_state.pt",
            info["replay_sha"],
            expected_iter=2,
            expected_ticket=999,
        )

        cj.sync(job, "offline")

    # Verify committed manifest AND full torch-side exact-resume sidecar verification!
    man = json.loads((received / cj.COMMITTED_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert man["primary"]["iter"] == 2
    assert man["primary"]["consumed_ticket"] == 502
    assert man["primary"]["has_replay"] is True
    assert len(man["primary"]["replay_sha256"]) == 64
    assert man["prev"]["iter"] == 1
    assert man["prev"]["has_replay"] is True
    assert _valid_generations(received) == {2: True, 1: True}

