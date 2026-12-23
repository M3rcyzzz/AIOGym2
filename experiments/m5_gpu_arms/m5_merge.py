#!/usr/bin/env python3
"""Fork merging: roll all forks of one episode in ONE search call instead of one after another.

Uses only code that is already in main: pre_freeze_snapshot_batch (#623) turns "tick k" into "tick 0" bit for bit, and
concat_wired_batches / concat_sim_states / cat_obs_v2_states / M5State.cat_batch(strict_tick=False) stack the rows.
Prints sequential simulator / policy calls, seconds, and the difference of the deterministic candidates' costs (calm plants).
"""
import argparse, importlib.util, json, os, sys, time
from collections import Counter
from dataclasses import replace
sys.path.insert(0, os.getcwd())
import torch
import aio.m5_search.engine as E, aio.m5_search.fork_search as FS, aio.m5_search.belief_forks as BF, aio.m5_search.replay_reanalyze as RR
from aio.m4.core_v5 import M5Policy, M5State
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=""); ap.add_argument("--size", default="small"); ap.add_argument("--device", default="cuda"); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--preset", default="--v43-flagship"); ap.add_argument("--anchors", default="16,48,80,112,144,176"); ap.add_argument("--shape", default="12x5")
ap.add_argument("--family", default="standard_v2"); ap.add_argument("--ckpt", default=""); ap.add_argument("--calm", type=int, default=0); ap.add_argument("--domain", default="linear"); ap.add_argument("--worlds", type=int, default=1)
a = ap.parse_args()
dev = torch.device(a.device); cuda = dev.type == "cuda"; sync = torch.cuda.synchronize if cuda else (lambda: None)
spec = importlib.util.spec_from_file_location("m5tr", "scripts/train_m5_search.py"); TR = importlib.util.module_from_spec(spec); spec.loader.exec_module(TR)
cfg = TR.args_to_search_distill_config(TR.build_arg_parser().parse_args(["--out", "/tmp/merge", "--size", a.size, a.preset, "--device", a.device]))
sc = E._build_search_config(cfg, use_bf16=cuda)
sc = replace(sc, n_belief_worlds=a.worlds) if hasattr(sc, "__dataclass_fields__") else sc
pol = M5Policy(cfg.to_m5_config()).to(dev).eval()
if a.ckpt: pol.load_state_dict(torch.load(a.ckpt, weights_only=False, map_location=dev)["ema"], strict=False)
proto = next(t for t in (E.sample_search_ticket(i, cfg) for i in range(3000)) if (t.domain == "hflash_linear" and t.shape == a.shape if a.domain == "linear" else t.domain == "hflash_mech"))
kw = dict(prior_mode="full", prehistory_steps=0, prehistory_mode="cold_start", quiet=bool(a.calm), use_work_order=False, batch_size=a.batch)
tk = replace(proto, **kw, **(dict(family=a.family) if a.domain == "linear" else {}))
A = [int(x) for x in a.anchors.split(",")]
cnt, rows = Counter(), Counter(); on = [""]
def wrap(mod):
    f = mod.hflash_step
    def g(*x, **k):
        if on[0]: cnt[on[0], "sim"] += 1; rows[on[0], "sim"] += x[0].n
        return f(*x, **k)
    mod.hflash_step = g
for m in (FS, BF):
    if hasattr(m, "hflash_step"): wrap(m)
sa = M5Policy.step_act
def sact(self, *x, **k):
    r = sa(self, *x, **k)
    if on[0]: cnt[on[0], "policy"] += 1; rows[on[0], "policy"] += r[0].shape[0]
    return r
M5Policy.step_act = sact
ac = lambda: torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=cuda)
with torch.no_grad():
    B, S, _ = E.build_batch_for_search_ticket(tk, steps=192, device=dev); n, nc, nm = B.n, B.ncv, B.nmv
    o = E.hflash_observe(B, S, 0, units="normalized", unpaired=False); pr = E._build_training_prior(o, prior_mode="full", seed=tk.env_seed, device=dev); dt = o["dt"].to(dev, torch.float32).reshape(n)
    os_ = E.init_obs_v2_state(n, nc, nm, device=dev, dtype=torch.float32); ms = pol.init_state(n, nc, nm, device=dev); pv = torch.zeros((n, nm), device=dev); snap = {}
    for k in range(max(A) + 1):
        ob = E.hflash_observe(B, S, k, units="normalized", unpaired=False)
        if k in A: snap[k] = (S.clone(), os_.clone(), ms.detach().clone(), pv.clone())
        ov, os_ = E.build_obs_v2_from_public_obs(ob, mv_req=pv, state=os_, units="normalized", device=dev)
        with ac(): mu, _, ms = pol.step_act(ov, pr, dt, ms, lazy_hist_ring=True)
        _, cl = E.compute_public_write_auth_and_clip(ob, mu.float(), device=dev, unbatched=False, use_fp64=False)
        S, _o = E.hflash_step(B, S, cl.to(B.dtype), k, guard_mode="adaptive_fast", calm=bool(a.calm), unpermute=True); pv = cl.float()
def run(b, s, q, m, p, prior, d, k, tag):
    on[0] = tag; sync(); t = time.perf_counter()
    r = FS.search_at_fork(pol, b, s, q, m, p, prior, d, fork_tick=k, cfg=sc, search_seed=77, calm=bool(a.calm), device=dev)
    sync(); on[0] = ""; return r, time.perf_counter() - t
for warm in range(2 if cuda else 1):
    cnt.clear(); rows.clear(); seq, t1 = [], 0.0
    for k in A:
        r, t = run(B, *snap[k], pr, dt, k, "one by one"); seq.append(r); t1 += t
    pf = [RR.pre_freeze_snapshot_batch(B, k) for k in A]
    ms6 = [snap[k][2] for k in A]
    for m in ms6: m.cached_edge_proj = None
    R6, t2 = run(E.concat_wired_batches(pf) if hasattr(E, "concat_wired_batches") else RR.concat_wired_batches(pf), RR.concat_sim_states([snap[k][0] for k in A]),
                 RR.cat_obs_v2_states([snap[k][1] for k in A], device=dev), M5State.cat_batch(ms6, dim=0, strict_tick=False),
                 torch.cat([snap[k][3] for k in A]), pr.repeat(len(A), 1, 1, 1), dt.repeat(len(A)), 0, "merged")
q1 = torch.cat([r.cand_q for r in seq]).float().cpu() if all(r.cand_q.shape[1] == seq[0].cand_q.shape[1] for r in seq) else None
q2 = R6.cand_q.float().cpu()
det = [0, 1, 2]                        # original, full hold, one-step hold: no random draw in these
out = dict(preset=a.preset, size=a.size, shape=a.shape, domain=a.domain, anchors=len(A), batch=n, seconds_one_by_one=round(t1, 2), seconds_merged=round(t2, 2), speedup=round(t1 / t2, 2),
           calls={"/".join(k): v for k, v in cnt.items()}, mean_rows={"/".join(k): round(rows[k] / v, 1) for k, v in cnt.items()},
           h=[int(getattr(r, "horizon_ticks", 0) or 0) for r in seq][:1])
if q1 is not None and q1.shape[1] == q2.shape[1]:
    out["cost_rel_diff_deterministic"] = float(((q1[:, det] - q2[:, det]).abs() / (q1[:, det].abs() + 1e-3)).max())
    out["cost_corr_all"] = float(torch.corrcoef(torch.stack([q1.flatten().clamp(-1e4, 1e4), q2.flatten().clamp(-1e4, 1e4)]))[0, 1])
print(json.dumps(out), flush=True)
if a.out: open(a.out, "a").write(json.dumps(out) + "\n")
