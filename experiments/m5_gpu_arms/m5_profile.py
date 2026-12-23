#!/usr/bin/env python3
"""Where one M.5 training step spends its time on this GPU. Read-only use of the official code; writes JSON to --out.

 A  per-tick latency of the closed loop (observe + features + policy + simulator) against the number of rows: how much of
    the GPU one sequential Python tick leaves idle, and what batching more forks into the same tick would cost
 B  one official training iteration per size: number of sequential simulator / policy ticks, rows per tick, seconds
 C  the same work with the forks of one episode rolled in one batch instead of one after another
"""
import argparse, functools, importlib.util, json, os, subprocess, sys, threading, time
from collections import Counter

sys.path.insert(0, os.getcwd())
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--sizes", default="small,medium,large")
ap.add_argument("--rows", default="16,64,256,1024,2048,4096,8192")
ap.add_argument("--shapes", default="12x5,24x10,48x20")
ap.add_argument("--ticks", type=int, default=24)
ap.add_argument("--device", default="cuda")
ap.add_argument("--iters", type=int, default=5, help="official iterations per size for part B")
ap.add_argument("--batch", default="small:32,medium:16,large:64", help="episode batch per size, as in the live runs")
ap.add_argument("--presets", default="v42,v43", help="flagship presets for part B")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

import aio.m5_search.engine as E, aio.m5_search.fork_search as FS, aio.m5_search.diff_proposal as DP
from aio.m4.core_v5 import M5Policy
from dataclasses import replace

spec = importlib.util.spec_from_file_location("m5tr", "scripts/train_m5_search.py")
TR = importlib.util.module_from_spec(spec); spec.loader.exec_module(TR)
dev = torch.device(a.device)
cuda = dev.type == "cuda"
sync = torch.cuda.synchronize if cuda else (lambda: None)
ac = lambda: torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=cuda)
R = dict(gpu=torch.cuda.get_device_name() if cuda else "cpu", torch=torch.__version__, cpus=os.cpu_count(), A=[], B=[], C=[])


def dump():
    json.dump(R, open(os.path.join(a.out, "profile.json"), "w"), indent=1, default=float)


class Util:
    """GPU utilisation and power, sampled while the block runs."""
    def __enter__(self):
        self.on, self.v = True, []
        def go():
            while self.on:
                try:
                    q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
                                       capture_output=True, text=True, timeout=5).stdout.split("\n")[0].split(",")
                    self.v.append((float(q[0]), float(q[1])))
                except Exception:
                    pass
                time.sleep(0.5)
        self.t = threading.Thread(target=go, daemon=True)
        if cuda:
            self.t.start()
        return self
    def __exit__(self, *x):
        self.on = False
    def get(self):
        n = max(1, len(self.v))
        return dict(util=sum(x for x, _ in self.v) / n, watt=sum(y for _, y in self.v) / n) if self.v else {}


cfg0 = E.SearchDistillConfig(size="small", batch_size=16)
proto = {}
for i in range(600):
    t = E.sample_search_ticket(i, cfg0)
    if t.domain == "hflash_linear":
        proto.setdefault(t.shape, t)


@torch.no_grad()
def loop(pol, shape, n, ticks):
    """One public closed-loop rollout; returns ms per tick, split by part."""
    base = min(n, 256)
    tk = replace(proto[shape], family="standard_v2", prior_mode="full", prehistory_steps=0, prehistory_mode="cold_start",
                 quiet=False, use_work_order=False, batch_size=base)
    B, S, _ = E.build_batch_for_search_ticket(tk, steps=96, device=dev)
    if n > base:
        idx = torch.arange(base, device=dev).repeat((n + base - 1) // base)[:n]
        B, S = B.select_units(idx), S.select_units(idx)
    ob = E.hflash_observe(B, S, 0, units="normalized", unpaired=False)
    pr = E._build_training_prior(ob, prior_mode="full", seed=1, device=dev)
    dt = ob["dt"].to(dev, torch.float32).reshape(n)
    os_ = E.init_obs_v2_state(n, B.ncv, B.nmv, device=dev, dtype=torch.float32)
    ms = pol.init_state(n, B.ncv, B.nmv, device=dev)
    pv = torch.zeros((n, B.nmv), device=dev)
    T = Counter()
    for k in range(ticks + 8):
        if k == 8:
            sync(); T.clear(); t_all = time.perf_counter()
        t0 = time.perf_counter()
        ob = E.hflash_observe(B, S, k, units="normalized", unpaired=False)
        ov, os_ = E.build_obs_v2_from_public_obs(ob, mv_req=pv, state=os_, units="normalized", device=dev)
        t1 = time.perf_counter()
        with ac():
            mu, _, ms = pol.step_act(ov, pr, dt, ms, lazy_hist_ring=True)
        t2 = time.perf_counter()
        _, cl = E.compute_public_write_auth_and_clip(ob, mu.float(), device=dev, unbatched=False, use_fp64=False)
        S, _o = E.hflash_step(B, S, cl.to(B.dtype), k, guard_mode="adaptive_fast", calm=False, unpermute=True)
        pv = cl.float()
        t3 = time.perf_counter()
        T["obs"] += t1 - t0; T["policy"] += t2 - t1; T["sim"] += t3 - t2
    sync()
    tot = 1000 * (time.perf_counter() - t_all) / ticks
    return dict(ms_per_tick=tot, dispatch_ms={k: 1000 * v / ticks for k, v in T.items()})


for size in a.sizes.split(","):
    pol = M5Policy(E.SearchDistillConfig(size=size).to_m5_config()).to(dev).eval()
    for shape in a.shapes.split(","):
        for n in [int(x) for x in a.rows.split(",")]:
            try:
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                with Util() as u:
                    r = loop(pol, shape, n, a.ticks)
                r.update(size=size, shape=shape, rows=n, rows_per_s=1000 * n / r["ms_per_tick"], **u.get(),
                         vram_gb=torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else None)
                R["A"].append(r)
                print(json.dumps(r, default=float), flush=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); R["A"].append(dict(size=size, shape=shape, rows=n, oom=True)); break
            except Exception as e:
                R["A"].append(dict(size=size, shape=shape, rows=n, err=repr(e)[:300])); print(size, shape, n, repr(e)[:300], flush=True); break
            dump()
    del pol
    if cuda:
        torch.cuda.empty_cache()

# ---- B: official iterations, instrumented
cnt, row, stack = Counter(), Counter(), ["episode"]


def wrap(mod, name):
    f = getattr(mod, name)

    @functools.wraps(f)
    def g(*x, **k):
        r = f(*x, **k); cnt[stack[-1], "sim"] += 1; row[stack[-1], "sim"] += x[0].n
        return r
    setattr(mod, name, g)


for m in (E, FS):
    wrap(m, "hflash_step")
_sa = M5Policy.step_act


@functools.wraps(_sa)
def sa(self, *x, **k):
    r = _sa(self, *x, **k); cnt[stack[-1], "policy"] += 1; row[stack[-1], "policy"] += r[0].shape[0]
    return r


M5Policy.step_act = sa
bs = dict(x.split(":") for x in a.batch.split(","))
for size, preset in [(s_, p_) for s_ in a.sizes.split(",") for p_ in a.presets.split(",")]:
    try:
        fl = ["--out", os.path.join(a.out, "tmp_" + size + preset), "--size", size, f"--{preset}-flagship", "--device", a.device, "--batch-size", bs[size],
              "--eval-every", "0", "--full-eval-every", "0", "--no-final-full-eval", "--save-every", "1000000", "--seed", "5001"]
        eng = E.M5SearchDistillEngine(TR.args_to_search_distill_config(TR.build_arg_parser().parse_args(fl)))
        f0 = eng.search_fn

        @functools.wraps(f0)
        def sf(*x, **k):
            stack.append("search")
            try:
                return f0(*x, **k)
            finally:
                stack.pop()
        eng.search_fn = sf
        for it in range(a.iters):
            cnt.clear(); row.clear(); sync(); t0 = time.perf_counter()
            with Util() as u:
                c = eng.collect_search_step(it); sync(); t1 = time.perf_counter()
                for _ in range(int(eng.cfg.distill_updates)):
                    g = eng._sample_distill_batch(it + 1)
                    if g:
                        eng.distill_update(g, current_iter=it + 1)
                sync(); t2 = time.perf_counter()
            r = dict(size=size, preset=preset, it=it, family=c["family"], shape=c["shape"], wired=bool(c["wired"]), h=float(c.get("h_roll_eff", 0)),
                     forks=int(c["n_forks_added"]), collect_s=t1 - t0, distill_s=t2 - t1, **u.get(),
                     ticks={"/".join(k): v for k, v in cnt.items()}, rows={"/".join(k): row[k] / v for k, v in cnt.items()})
            R["B"].append(r); print(json.dumps(r, default=float), flush=True); dump()
        del eng
    except Exception as e:
        R["B"].append(dict(size=size, preset=preset, err=repr(e)[:400])); print(size, repr(e)[:400], flush=True)
    if cuda:
        torch.cuda.empty_cache()
dump()
print("profile done", flush=True)
