#!/usr/bin/env python3
"""One Colab GPU, everything in order: profile and fork-merge bench first (alone), then the arms side by side, then one table.

Arms: full factorial head (sig) x ticket order (cur) x paired experts (expert vs base), all with fork search, plus one dense
arm without search. An arm is written KIND:SIG:CUR, for example expert:1:1.
"""
import argparse, glob, json, math, os, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--here", required=True)
ap.add_argument("--minutes", type=float, default=180); ap.add_argument("--marks", default="60,120,180")
ap.add_argument("--arms", default="base:0:0,base:0:1,base:1:0,base:1:1,expert:0:0,expert:0:1,expert:1:0,expert:1:1,dense:1:1")
ap.add_argument("--seed", type=int, default=5001); ap.add_argument("--size", default="small"); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--profile", type=int, default=1); ap.add_argument("--extra", default=""); ap.add_argument("--merge-timeout", type=float, default=900)
a = ap.parse_args()
os.makedirs(a.run, exist_ok=True)
if os.path.exists(f"{a.run}/started.txt"):             # a replacement VM gets the small files back: never pay for the run twice
    raise SystemExit("this run was started once already; not starting it again on a new machine")
open(f"{a.run}/started.txt", "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
py, here = sys.executable, a.here
env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
subprocess.run([py, "-m", "pip", "install", "-q", "safetensors", "huggingface_hub"], check=False)

if a.profile:
    with open(f"{a.run}/profile.log", "w") as f:
        rc = subprocess.run([py, f"{here}/m5_profile.py", "--out", f"{a.run}/profile"], stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    print("profile exit", rc, flush=True)
    with open(f"{a.run}/merge.log", "w") as f:
        for size, batch, shape in (("small", 16, "12x5"), ("medium", 16, "12x5"), ("large", 64, "12x5"), ("large", 8, "48x20")):
            for fam in ("standard_v2", "long_delay_rhp"):
                try:                                       # one slow or broken case must not cost the arms their machine
                    subprocess.run([py, f"{here}/m5_merge.py", "--out", f"{a.run}/merge.jsonl", "--size", size, "--batch", str(batch), "--shape", shape,
                                    "--family", fam, "--preset=--v43-flagship"], stdout=f, stderr=subprocess.STDOUT, env=env, timeout=a.merge_timeout)
                except subprocess.TimeoutExpired:
                    print("merge bench timed out:", size, batch, shape, fam, flush=True)
    print("merge bench done", flush=True)

procs, t0 = [], time.time()
for spec in a.arms.split(","):
    if spec:
        arm, sig, cur = spec.split(":")
        name = f"{arm}_h{sig}_c{cur}_s{a.seed}"
        out = f"{a.run}/{name}"
        cmd = [py, f"{here}/m5_arms.py", "--arm", arm, "--sig", sig, "--curriculum", cur, "--seed", str(a.seed), "--out", out, "--minutes", str(a.minutes),
               "--marks", a.marks, *a.extra.split(), "--", "--size", a.size, "--batch-size", str(a.batch), "--max-batch-24", str(a.batch // 2),
               "--max-batch-48", str(max(4, a.batch // 4)), "--max-batch-mech", str(a.batch // 2), "--max-batch-mech-heavy", "8",
               "--max-batch-comp", str(a.batch // 2), "--max-batch-mother", "8", "--replay-capacity", "4096", "--stream-pool-size", "8",
               "--env-workers", "3", "--guided-rollout-prob", "0.25", "--iters", "1000"]
        os.makedirs(out, exist_ok=True)
        procs.append((name, subprocess.Popen(cmd, stdout=open(f"{out}/log.txt", "w"), stderr=subprocess.STDOUT, env=env)))
        time.sleep(4)


def rows():
    out = []
    for name, _ in procs:
        for ln in open(f"{a.run}/{name}/arms.jsonl") if os.path.exists(f"{a.run}/{name}/arms.jsonl") else []:
            r = json.loads(ln)
            if r.get("ev") == "eval" and r["iter"] > 0:
                out.append((name, r))
    return out


def table():
    s = [f"{'arm':22s} {'min':>5s} {'iter':>5s} {'official':>8s} {'safe':>6s} {'loss':>7s} {'fresh cut %':>11s} {'better':>8s}  by suite"]
    for n, r in rows():
        s.append(f"{n:22s} {r['train_min']:5.0f} {r['iter']:5d} {str(None if r['official'] is None else round(r['official'], 1)):>8s} "
                 f"{str(None if r['safe'] is None else round(r['safe'], 1)):>6s} {str(None if r['mean_loss'] is None else round(r['mean_loss'], 1)):>7s} "
                 f"{r['fresh_cut_vs_hold_pct']:11.1f} {r['fresh_better']:>8s}  {r['fresh_by_suite']}")
    return "\n".join(s)


last = 0
while any(p.poll() is None for _, p in procs):
    time.sleep(20)
    if time.time() - last > 600:
        last = time.time()
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,memory.used", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception as e:
            q = repr(e)[:80]
        its = {n: sum('"ev": "it"' in l for l in open(f"{a.run}/{n}/arms.jsonl")) if os.path.exists(f"{a.run}/{n}/arms.jsonl") else 0 for n, _ in procs}
        print(f"[{(time.time() - t0) / 60:.0f} min] gpu {q} iterations {its}", flush=True)
        open(f"{a.run}/table.txt", "w").write(table() + "\n")
print({n: p.returncode for n, p in procs}, flush=True)
open(f"{a.run}/table.txt", "w").write(table() + "\n")
print(table(), flush=True)
for n, p in procs:
    if p.returncode:
        print("----", n, "\n", "".join(open(f"{a.run}/{n}/log.txt").readlines()[-25:]), flush=True)
