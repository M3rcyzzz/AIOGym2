#!/usr/bin/env python3
"""M.5 single-factor arms on top of the official V4.3 search trainer. Research only: no repo file is changed.

  base     official --v43-flagship, untouched
  twin     base + Hold twin: every iteration one extra episode is rolled out next to a same-seed copy that never moves
           (a=0). Units where standing still beats the student are taught 0 at EVERY visited tick; the other units keep
           their own recorded action (an anchor). No teacher; the twin costs simulator steps only.
  expert   base + paired experts: the same, with a third same-seed copy driven by the public OmniPlan weights
           (public observations only). The better expert is imitated only where it really beat the student.
  dense    paired experts only, no fork search.

--sig 1 swaps the action head for the signal-gated one (sig_head.py): the network emits coefficients, the move is their
product with odd public signals, so no error and no motion means exactly zero move.
--curriculum 1 changes only which tickets come first: 12x5 unwired linear plants, then every shape and mechanistic
plants without wiring, then the full official mix for the last 40 % of the time.

Run it from the root of an AIOGym2 checkout:
  python m5_arms.py --arm twin --out runs/x --minutes 180 --marks 45,90,135,180 --seed 5001 -- --size small ...
Everything after "--" goes to the official parser. The budget is training wall-clock; evaluation time is not counted.
"""
import argparse, copy, importlib.util, json, math, os, random, sys, time, traceback
from dataclasses import replace

sys.path.insert(0, os.getcwd())
import torch
import torch.nn.functional as F

argv = sys.argv[1:]
rest = argv[argv.index("--") + 1:] if "--" in argv else []
own = argv[:argv.index("--")] if "--" in argv else argv
ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True, choices=("base", "twin", "expert", "dense"))
ap.add_argument("--out", required=True)
ap.add_argument("--minutes", type=float, default=180.0)
ap.add_argument("--marks", default="60,120,180", help="training minutes at which the EMA policy is evaluated")
ap.add_argument("--seed", type=int, default=5001)
ap.add_argument("--dense-ticks", type=int, default=384)
ap.add_argument("--dense-units", type=int, default=16)
ap.add_argument("--dense-upd", type=int, default=6)
ap.add_argument("--dense-anchor", type=float, default=0.25)
ap.add_argument("--dense-buffer", type=int, default=16)
ap.add_argument("--pair-ticks", type=int, default=61440, help="units x edges x ticks with gradient per dense update")
ap.add_argument("--sig", type=int, default=0, help="1: signal-gated action head")
ap.add_argument("--curriculum", type=int, default=0, help="1: easy tickets first, by training clock")
ap.add_argument("--stages", default="0.3,0.6", help="fractions of the budget at which the curriculum widens")
ap.add_argument("--hashfix", type=int, default=0, help="1: independent quiet / wired draws in the ticket sampler")
ap.add_argument("--omni", default="M3rcyzzz/AIO1@4eee8807456bc75cdd08a19050b1fedbe7ca795e")
ap.add_argument("--eval-steps", type=int, default=720)
ap.add_argument("--fresh-scale", type=float, default=2.0, help="size of the fresh DEV-band unit set relative to the DEV suites")
ap.add_argument("--official-eval", type=int, default=1)
ap.add_argument("--max-iters", type=int, default=10 ** 9)
ap.add_argument("--ticket0", type=int, default=0, help="tests only: first ticket index of the dense episodes")
ap.add_argument("--warm-min", type=float, default=6.0, help="learning-rate warm-up in training minutes")
a = ap.parse_args(own)
os.makedirs(a.out, exist_ok=True)

import aio.m5_search.engine as E
from aio.m4 import dev_diag_720 as DD
from aio.m4.m5_controller import AIOM5PublicController
from hflash.core.step import observe as h_observe, reset as h_reset, step as h_step

spec = importlib.util.spec_from_file_location("m5tr", "scripts/train_m5_search.py")
TR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TR)


def say(**kw):
    line = json.dumps(kw, default=float)
    print(line, flush=True)
    with open(os.path.join(a.out, "arms.jsonl"), "a") as fh:
        fh.write(line + "\n")


if a.sig:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import sig_head
    sig_head.apply()

if a.hashfix:
    _mh = E._mix_hash
    _ren = {"m5_search_quiet_v1": "quiet_v2", "m5_search_wired_v1": "wired_v2"}
    E._mix_hash = lambda *p: _mh(*[_ren.get(x, x) if isinstance(x, str) else x for x in p])

if a.curriculum:
    _sst, _cur, _cut = E.sample_search_ticket, dict(pos=0, cache={}), [float(x) for x in a.stages.split(",")]

    def _easy(t, stage):
        if stage == 0:
            return t.domain == "hflash_linear" and t.shape == "12x5" and not t.use_work_order
        return stage >= 2 or not t.use_work_order

    def _sample(i, c):
        """The i-th ticket is the next official ticket that fits the current stage; cached, so every caller sees one deck."""
        if i not in _cur["cache"]:
            f = clock() / a.minutes if "state" in globals() else 0.0
            stage = sum(f >= x for x in _cut)
            while not _easy(_sst(_cur["pos"], c), stage):
                _cur["pos"] += 1
            _cur["cache"][i] = replace(_sst(_cur["pos"], c), iter_idx=i)
            _cur["pos"] += 1
        return _cur["cache"][i]
    E.sample_search_ticket = _sample

flags = ["--out", a.out, "--v43-flagship", "--seed", str(a.seed), "--eval-every", "0", "--full-eval-every", "0",
         "--no-final-full-eval", "--save-every", "1000000"] + rest
cfg = TR.args_to_search_distill_config(TR.build_arg_parser().parse_args(flags))
torch.manual_seed(a.seed)
eng = E.M5SearchDistillEngine(cfg)
dev = eng.device
BF16 = dev.type == "cuda"
ac = lambda: torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=BF16)
pol, ema = eng.wrapper.policy, eng.ema_policy
rng = random.Random(a.seed ^ 0x51F0)


# ---------------------------------------------------------------- public OmniPlan (public observations only)
class Omni:
    def __init__(self):
        from aio.m2_net import AIOM2Controller, AIOM2Net
        from safetensors.torch import load_file
        root = a.omni
        if not os.path.isdir(root):
            from huggingface_hub import snapshot_download
            repo, rev = root.split("@")
            root = snapshot_download(repo, revision=rev, allow_patterns=["config.json", "model.safetensors"])
        c = dict(json.load(open(os.path.join(root, "config.json")))["policy_cfg"])
        c["lag_bins"] = tuple((int(x), int(y)) for x, y in c["lag_bins"])
        c["lags"] = tuple(int(x) for x in c["lags"])
        c.setdefault("slew_coord_version", "capped_v1")
        net = AIOM2Net(**c)
        net.load_state_dict(load_file(os.path.join(root, "model.safetensors")), strict=True)
        self.net = net.to(dev).eval().requires_grad_(False)
        self.mk = lambda: AIOM2Controller(self.net, device=dev, amp=BF16)


def rows(x, idx, n=None):
    """Batch rows of an ObsV2Step / dict of tensors: the first idx rows, or the rows of an index tensor (n = batch size)."""
    if isinstance(idx, int):
        f = lambda v: v[:idx] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] >= idx else v
    else:
        f = lambda v: v[idx] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n else v
    if isinstance(x, dict):
        return {k: f(v) for k, v in x.items()}
    return type(x)(**{k: f(getattr(x, k)) for k in x.__dataclass_fields__})


DENSE0 = 10 ** 6            # the dense episodes draw their own tickets under a curriculum


class Dense:
    """Paired same-seed copies: rows [student | OmniPlan (expert arms) | Hold]."""

    def __init__(self, omni):
        self.omni, self.buf, self.n_tick, self.fail = omni, [], 0, 0

    @torch.no_grad()
    def collect(self, it):
        tk = E.sample_search_ticket(DENSE0 + it + a.ticket0 if a.curriculum else it + a.ticket0, cfg)
        n = max(2, min(a.dense_units, int(tk.batch_size)))
        tk = replace(tk, batch_size=n, env_seed=E._train_seed(it, a.seed + 17, "twin"))
        T, pre, blind = a.dense_ticks, int(tk.prehistory_steps), tk.prior_mode == "none"
        B, S, meta = E.build_batch_for_search_ticket(tk, steps=T, device=dev)
        n, nc, nm, wired, calm = B.n, B.ncv, B.nmv, bool(meta.get("wired")), bool(tk.quiet)
        obs = h_observe(B, S, 0, units="normalized", unpaired=blind)
        prior = E._build_training_prior(obs, prior_mode=tk.prior_mode, seed=tk.env_seed, device=dev)
        dt = obs["dt"].to(dev, torch.float32).reshape(n)
        C = 3 if self.omni else 2
        r = n * (C - 1)                                   # rows whose observations are kept (everything but Hold)
        idx = torch.arange(n, device=B.device if hasattr(B, "device") else dev).repeat(C)
        B, S = B.select_units(idx), S.select_units(idx)
        b = C * n
        sN, sR = n, r                                     # contiguous rows: plain slices, no GPU sync per tick
        os_ = E.init_obs_v2_state(b, nc, nm, device=dev, dtype=torch.float32)
        prev = torch.zeros((b, nm), device=dev)
        ms = ema.init_state(n, nc, nm, device=dev)
        tea = self.omni.mk() if self.omni else None
        known = (prior[..., 1].abs() > 0.5).to(torch.float32).repeat(C - 1, 1, 1)      # what the student was told, nothing more

        def told(o):
            o = dict(rows(o, sR))
            if o.get("pairing") is not None:
                o["pairing"] = o["pairing"] * known.to(o["pairing"].dtype)
            if o.get("gain_sign") is not None:
                o["gain_sign"] = o["gain_sign"] * known.amax(1).to(o["gain_sign"].dtype)
            return o
        gen = torch.Generator(device="cpu").manual_seed(int(tk.env_seed ^ 0x5A5A5A5A) & 0x7FFFFFFF)
        pi = torch.zeros((n, nm), device=dev)
        J = torch.zeros(b, dtype=torch.float64, device=dev)
        dead = torch.zeros(b, dtype=torch.bool, device=dev)
        ob, own, tch, au, al = [], [], [], [], []
        for k in range(pre + T):
            obs = h_observe(B, S, k, units="normalized", unpaired=blind)
            ov, os_ = E.build_obs_v2_from_public_obs(obs, mv_req=prev, state=os_, units="normalized", device=dev)
            alive = ~(S.fail | S.tripped).to(dev)
            with ac():
                mu, _, ms = ema.step_act(rows(ov, sN), prior, dt, ms, lazy_hist_ring=True)
            act = torch.zeros((b, nm), device=dev)
            act[:n] = torch.nan_to_num(mu.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1, 1)
            if tea is not None:
                ta = torch.nan_to_num(tea.act(told(obs)).float()).clamp(-1, 1)
                act[n:r] = ta[n:]
            if k < pre:
                p, pi = E._incumbent_prehistory_action(rows(obs, sN), mode=tk.prehistory_mode, k=k, b=n, m=nm, gen=gen,
                                                       pi_int=pi, device=dev)
                act = p.float().repeat(C, 1)
            auth, cl = E.compute_public_write_auth_and_clip(obs, act, device=dev, unbatched=False, use_fp64=False)
            cl = cl.float()
            send = (cl if (wired or k >= pre) else act * auth.float()) * alive[:, None].float()
            ob.append(rows(ov, sR)); own.append(cl[:n].clone()); au.append(auth[:r].float()); al.append(alive[:r].float())
            if tea is not None:
                tch.append(ta.clone())
                tea._prev_act = cl[:r].detach().clone()
            S, o = h_step(B, S, send.to(dtype=B.dtype), k, guard_mode=cfg.guard_mode, calm=calm, unpermute=True)
            prev = cl
            if k >= pre:
                dead |= (o.fail | o.trip | ~torch.isfinite(o.loss)).to(dev)
                J += torch.where(dead, torch.full_like(J, 500.0), o.loss.to(dev).double().nan_to_num(500.0).clamp(0, 500))
        J = (J / T).view(C, n)
        JS, JH, JT = J[0], J[-1], (J[1] if tea is not None else torch.full_like(J[0], float("inf")))
        best, hold = torch.minimum(JT, JH), JH <= JT
        g = ((JS - best) / (0.5 * JS + 0.25)).clamp(0, 1).float()
        hit = g > 0.02
        own = torch.stack(own, 1)
        zero = torch.zeros_like(own)
        ref = torch.stack(tch, 1) if tea is not None else None
        yS = own if ref is None else torch.where(hold[:, None, None], zero, ref[:n])
        yS = torch.where(hold[:, None, None], zero, yS)
        yS = torch.where(hit[:, None, None], yS, own)
        w = torch.where(hit, g, torch.full_like(g, a.dense_anchor))
        y = yS
        if ref is not None:
            y = torch.cat([yS, ref[n:]])
            w = torch.cat([w, torch.where(hold, torch.zeros_like(g), g)])
        seq = E.stack_obs_v2_steps(ob)
        rep = lambda v: v if r == n else v.repeat(C - 1, *([1] * (v.dim() - 1)))
        self.buf.append(dict(seq=seq, y=y, w=w, auth=torch.stack(au, 1), alive=torch.stack(al, 1), prior=rep(prior), dt=rep(dt),
                             T=pre + T, pre=pre, edges=nc * nm))
        self.buf = self.buf[-a.dense_buffer:]
        self.n_tick += r * T
        med = lambda x: float(x.median())
        return dict(d_fam=tk.family, d_shape=tk.shape, d_prior=tk.prior_mode, d_wired=wired, d_JS=med(JS), d_JH=med(JH),
                    d_JT=med(JT) if tea is not None else None, d_ratio=med((JS + .05) / (JH + .05)), d_gate=float(g.mean()),
                    d_hit=float(hit.float().mean()), d_hold=float((hit & hold).float().mean()),
                    d_bias=float((own[:, pre:].mean(1).abs().mean(1) / own[:, pre:].abs().mean((1, 2)).clamp_min(1e-6)).mean()))

    def update(self, lr, k_upd):
        pol.train()
        ls = []
        for q in eng.optimizer.param_groups:
            q["lr"] = lr
        for u in range(k_upd):
            z = self.buf[-1] if u == 0 else rng.choice(self.buf)
            G = 64
            m = max(1, a.pair_ticks // (z["edges"] * G))
            if m < 2:
                G, m = 32, max(1, a.pair_ticks // (z["edges"] * 32))
            p = (z["w"] + 0.02).cpu()
            sel = torch.multinomial(p, min(m, p.numel()), replacement=False).to(dev)
            lo, hi = z["pre"] // 8, (z["T"] - G) // 8
            s = rng.randrange(lo, hi + 1) * 8
            seq, prior, dt = rows(z["seq"], sel, z["w"].numel()), z["prior"][sel], z["dt"][sel]
            st = None
            if s > 0:
                with torch.no_grad(), ac():
                    _, _, st = pol.forward_sequence(E._slice_obs_v2_time(seq, 0, s), prior, dt, init_state=None)
                st = st.detach()
            with ac():
                mu, _, _ = pol.forward_sequence(E._slice_obs_v2_time(seq, s, s + G), prior, dt, init_state=st)
            w = z["auth"][sel, s:s + G] * z["alive"][sel, s:s + G, None] * z["w"][sel][:, None, None]
            l = (F.smooth_l1_loss(mu.float(), z["y"][sel, s:s + G], reduction="none", beta=0.05) * w).sum() / w.sum().clamp_min(1)
            eng.optimizer.zero_grad(set_to_none=True)
            l.backward()
            gn = torch.nn.utils.clip_grad_norm_([q for q in pol.parameters() if q.grad is not None], 1.0)
            if torch.isfinite(gn):
                eng.optimizer.step()
                E._call_update_ema(eng.wrapper, float(cfg.ema_tau))
            ls.append(l.detach())
        eng.optimizer.zero_grad(set_to_none=True)
        return dict(d_loss=float(torch.stack(ls).mean()))


# ---------------------------------------------------------------- evaluation: official DEV full_720 + fresh DEV-band units
FRESH = {}


@torch.no_grad()
def closed_loop(batch, ctl, steps):
    S = h_reset(batch, calm=False)
    if ctl is not None:
        ctl.reset(batch.public_spec(units="physical", unpaired=False))
    L, A = [], []
    dead = torch.zeros(batch.n, dtype=torch.bool, device=S.fail.device)
    for k in range(steps):
        obs = h_observe(batch, S, k, units="physical", unpaired=False, obs_version=DD.DEFAULT_OBS_VERSION)
        act = torch.zeros((batch.n, batch.nmv), device=S.fail.device, dtype=batch.dtype) if ctl is None else ctl.act(obs).to(S.fail.device, batch.dtype)
        S, o = h_step(batch, S, act, k, guard_mode="adaptive", calm=False, unpermute=True)
        dead |= (o.fail | o.trip | ~torch.isfinite(o.loss))
        L.append(torch.where(dead, torch.full_like(o.loss.double(), 500.0), o.loss.double().nan_to_num(500.0)).cpu())
        A.append(act.float().cpu())
    L, A = torch.stack(L, 1), torch.stack(A, 1)
    late = L[:, steps // 2:].mean(1)
    bias = (A.mean(1).abs().mean(1) / A.abs().mean((1, 2)).clamp_min(1e-6))
    return dict(loss=L.mean(1).tolist(), early=L[:, :steps // 8].mean(1).tolist(), late=late.tolist(), dead=dead.cpu().int().tolist(), bias=bias.tolist())


def fresh_sets():
    if FRESH:
        return FRESH
    for name in ("dev-linear-12x5", "dev-linear-24x10", "dev-linear-48x20", "dev-wired-normal-12x5", "dev-fault-12x5", "dev-mech-train6"):
        sp = DD.DEV_DIAG_SUITES[name]
        n = max(2, int(round(sp.n_units * a.fresh_scale)))
        sd = int(sp.seed) + 40
        try:
            FRESH[name] = dict(n=n, seed=sd)
            b = DD.build_dev_diag_batch(name, steps=a.eval_steps, n_units=n, device=dev.type, seed=sd)
            FRESH[name]["hold"] = closed_loop(b, None, a.eval_steps)
        except Exception as e:
            FRESH.pop(name, None)
            say(ev="fresh_skip", suite=name, err=repr(e)[:300])
    return FRESH


def evaluate(tag, it, train_min):
    t = time.time()
    out = dict(arm=a.arm, sig=a.sig, curriculum=a.curriculum, seed=a.seed, tag=tag, iter=it, train_min=train_min, size=cfg.size, fresh={}, official=None)
    ema.eval()
    if a.official_eval and it > 0:
        try:
            r = eng.eval_fn(ema, suites=cfg.eval_suites, steps=a.eval_steps, n_scale=1.0 if a.eval_steps >= 720 else 0.5, device=dev,
                            units="physical", eval_mode="full_720" if a.eval_steps >= 720 else "screen", return_full_report=True)
            rep = r.pop("full_report", None) or {}
            units = {}
            for s, e in (rep.get("suites") or {}).items():
                if e.get("arms"):
                    units[s] = {k: DD._extract_unit_scored_losses(v) for k, v in e["arms"].items()}
                else:
                    units[s] = DD._extract_unit_scored_losses(e)
            try:
                split = DD.summarize_hold_window_split(rep) if hasattr(DD, "summarize_hold_window_split") else None
            except Exception as e:
                split = dict(err=repr(e)[:200])
            out["official"] = dict(split=split, score=r.get("bench_score"), safe=r.get("safe_pct", r.get("mean_safe_pct")), mean_loss=r.get("mean_loss"), units=units)
        except Exception as e:
            out["official"] = dict(err=repr(e)[:500])
    logs, win, n = [], 0, 0
    for name, f in fresh_sets().items():
        b = DD.build_dev_diag_batch(name, steps=a.eval_steps, n_units=f["n"], device=dev.type, seed=f["seed"])
        r = closed_loop(b, AIOM5PublicController(ema, device=dev.type, units="physical"), a.eval_steps)
        out["fresh"][name] = r
        q = [math.log((x + .25) / (h + .25)) for x, h in zip(r["loss"], f["hold"]["loss"])]
        logs.append(sum(q) / len(q)); win += sum(v < -.02 for v in q); n += len(q)
    json.dump(out, open(os.path.join(a.out, f"eval_{tag}.json"), "w"))
    json.dump({k: v for k, v in fresh_sets().items()}, open(os.path.join(a.out, "fresh_hold.json"), "w"))
    if it > 0 and train_min >= a.minutes:                 # one small deployable file per arm, at the end only
        torch.save(dict(ema={k: (v.half() if v.is_floating_point() else v) for k, v in ema.state_dict().items()}, iter=it, arm=a.arm,
                        sig=a.sig, curriculum=a.curriculum, seed=a.seed, size=cfg.size, train_min=train_min), os.path.join(a.out, "ema_final.pt"))
    off = out["official"] or {}
    cut = {k: round(100 * (1 - math.exp(v)), 1) for k, v in zip(out["fresh"], logs)}
    say(ev="eval", arm=a.arm, sig=a.sig, cur=a.curriculum, seed=a.seed, tag=tag, iter=it, train_min=round(train_min, 1), official=off.get("score"), safe=off.get("safe"),
        mean_loss=off.get("mean_loss"), fresh_cut_vs_hold_pct=round(100 * (1 - math.exp(sum(logs) / max(1, len(logs)))), 1), fresh_by_suite=cut,
        fresh_better=f"{win}/{n}", err=off.get("err"), eval_s=round(time.time() - t, 1))


# ---------------------------------------------------------------- loop
class Done(Exception):
    pass


marks = sorted(float(x) for x in a.marks.split(",") if x)
state = dict(t0=time.time(), ev=0.0, i=0)
dense = None if a.arm == "base" else Dense(Omni() if a.arm in ("expert", "dense") else None)


def clock():
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return (time.time() - state["t0"] - state["ev"]) / 60.0


def tick(it, lr, k_upd):
    row = {}
    if dense is not None:
        t = time.time()
        try:
            row.update(dense.collect(it))
            if dense.buf:
                row.update(dense.update(lr, k_upd))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); dense.fail += 1; row["d_err"] = "oom"
        except Exception as e:
            dense.fail += 1; row["d_err"] = repr(e)[:300]
            if dense.fail <= 3:
                traceback.print_exc()
            if dense.fail > 40:
                raise
        row.update(d_s=round(time.time() - t, 2), d_ticks=dense.n_tick)
    now = clock()
    say(ev="it", it=it + 1, min=round(now, 2), lr=lr, **row)
    if (state["i"] < len(marks) and now >= marks[state["i"]]) or it + 1 >= a.max_iters or now >= a.minutes:
        t = time.time()
        while state["i"] < len(marks) and now >= marks[state["i"]]:
            state["i"] += 1
        evaluate(f"m{int(round(now)):04d}", it + 1, now)
        state["ev"] += time.time() - t
    if now >= a.minutes or it + 1 >= a.max_iters:
        raise Done


say(ev="start", arm=a.arm, sig=a.sig, cur=a.curriculum, seed=a.seed, size=cfg.size, params=sum(p.numel() for p in pol.parameters()), device=str(dev), torch=torch.__version__,
    gpu=torch.cuda.get_device_name() if dev.type == "cuda" else None, flags=flags)
evaluate("m0000", 0, 0.0)
state["t0"], state["ev"] = time.time(), 0.0


def lr_at(*_a, **_k):
    m, lo = clock(), float(cfg.lr_min_ratio)
    c = lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * min(1.0, m / a.minutes)))
    return float(cfg.lr) * c * min(1.0, (m + 0.2) / a.warm_min)


E._cosine_lr = lr_at          # equal wall-clock comparison: the schedule follows the clock, not the iteration count
try:
    if a.arm == "dense":
        for i in range(10 ** 9):
            tick(i, lr_at(), a.dense_upd * 2)
    else:
        re0 = eng.maybe_reanalyze

        def hook(step):
            tick(step - 1, lr_at(), a.dense_upd)
            return re0(step)

        eng.maybe_reanalyze = hook
        eng.train()
except Done:
    pass
say(ev="end", arm=a.arm, seed=a.seed, min=round(clock(), 1))
