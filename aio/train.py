"""Shared PyTorch training utilities (MuonAdamW, DiLoCoClient, atomic checkpoints, quiet hours).

The legacy H4 `aio.sim` differentiable BPTT trainer previously in this module has been deleted;
all active training runs on Hflash (`aio.m6.trainer`, `aio.m6.rloo_v2_trainer`, `aio.m7.trainer`,
`aio.m2_train`, `aio.nodiff_train`) and imports these shared utilities from `aio.train`.
"""
from __future__ import annotations

import io
import json
import math
import os
import pathlib
import socket
import sys
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Optional

import torch


def safe_torch_load(path, map_location='cpu'):
    """Cross-Python (3.13 pathlib._local -> <=3.12) and cross-OS (WindowsPath -> PosixPath) checkpoint loader."""
    added_local = 'pathlib._local' not in sys.modules
    local_mod = sys.modules.setdefault('pathlib._local', pathlib)
    mods = (pathlib,) if local_mod is pathlib else (pathlib, local_mod)
    saved = []
    if os.name != 'nt':
        for m in mods:
            if hasattr(m, 'WindowsPath'):
                saved.append((m, 'WindowsPath', m.WindowsPath))
                m.WindowsPath = pathlib.PureWindowsPath
    else:
        for m in mods:
            if hasattr(m, 'PosixPath'):
                saved.append((m, 'PosixPath', m.PosixPath))
                m.PosixPath = pathlib.PurePosixPath
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    finally:
        for m, attr, orig in saved:
            setattr(m, attr, orig)
        if added_local and sys.modules.get('pathlib._local') is pathlib:
            sys.modules.pop('pathlib._local', None)


def sanitize_paths(o):
    """Recursively convert any Path / PathLike values to plain str so checkpoints never pickle pathlib._local or WindowsPath."""
    if isinstance(o, os.PathLike):
        return os.fspath(o)
    if isinstance(o, dict):
        return {k: sanitize_paths(v) for k, v in o.items()}
    if isinstance(o, list):
        return [sanitize_paths(v) for v in o]
    if isinstance(o, tuple):
        return tuple(sanitize_paths(v) for v in o)
    return o


def quiet_sleep_seconds(spec, tz_name='Asia/Shanghai', now=None):
    """Return seconds remaining in a quiet-hours window (`HH:MM-HH:MM`, e.g. `00:00-10:30`), or 0.0 if outside."""
    if not spec or '-' not in str(spec):
        return 0.0
    from datetime import datetime, timedelta, timezone
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = timezone(timedelta(hours=8)) if 'Shanghai' in str(tz_name) or 'Beijing' in str(tz_name) else timezone.utc
    s_part, e_part = str(spec).strip().split('-', 1)
    sh, sm = (int(x) for x in s_part.strip().split(':'))
    eh, em = (int(x) for x in e_part.strip().split(':'))
    s_min, e_min = (sh % 24) * 60 + sm, (eh % 24) * 60 + em
    if s_min == e_min:
        return 0.0
    dt = datetime.fromtimestamp(time.time() if now is None else float(now), tz=tz)
    cur = dt.hour * 60 + dt.minute + dt.second / 60.0
    if s_min < e_min:
        return (e_min - cur) * 60.0 if s_min <= cur < e_min else 0.0
    if cur >= s_min:
        return ((1440.0 - cur) + e_min) * 60.0
    if cur < e_min:
        return (e_min - cur) * 60.0
    return 0.0


def _fused_kw(mod):
    """Enable CUDA fused Adam/AdamW when all trainable parameters are floating-point CUDA tensors."""
    ps = [p for p in mod.parameters() if p.requires_grad]
    if ps and all(p.is_cuda and p.is_floating_point() for p in ps):
        return dict(fused=True)
    return {}


def atomic_save(obj, path):
    """Atomically save a PyTorch file via a sibling temp file + `os.replace` so SIGKILL/preemption never corrupts checkpoints."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f'.{dst.name}.{os.getpid()}.tmp')
    try:
        torch.save(obj, tmp)
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def pack_eval_state(sd):
    """Pack actor state dict for lightweight eval snapshots (~268 MB): >=2D floats in BF16, <=1D floats in FP32."""
    out = {}
    for k, v in sd.items():
        t = v.detach().cpu()
        if t.is_floating_point():
            out[k] = t.to(torch.bfloat16) if t.ndim >= 2 else t.to(torch.float32)
        else:
            out[k] = t
    return out


def clean(o):
    """Floats that are not finite become None: every file written is strict JSON (the site parses it in a browser)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {q: clean(v) for q, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def dumps(o, **kw):
    return json.dumps(clean(o), allow_nan=False, **kw)


def _actor_grad_norm(net):
    """Total unclipped L2 gradient norm of actor parameters (without modifying `.grad`)."""
    gs = [p.grad.detach() for p in net.parameters() if p.grad is not None]
    if not gs:
        return torch.zeros((), device=next(net.parameters()).device)
    return torch.stack([n.float() for n in torch._foreach_norm(gs)]).norm()


def _clip_actor_grads(net, opt, clip):
    """Clip actor gradients in-place (separate Muon/AdamW norms for MuonAdamW) -> pre-clip combined norm."""
    if isinstance(opt, MuonAdamW):
        mu_ps = [p for g in opt.param_groups if g.get('kind') == 'muon' for p in g['params'] if p.grad is not None]
        ad_ps = [p for g in opt.param_groups if g.get('kind') != 'muon' for p in g['params'] if p.grad is not None]
        dev = next(net.parameters()).device
        gn_m = torch.nn.utils.clip_grad_norm_(mu_ps, clip) if mu_ps else torch.zeros((), device=dev)
        gn_a = torch.nn.utils.clip_grad_norm_(ad_ps, clip) if ad_ps else torch.zeros((), device=dev)
        return (gn_m.float().square() + gn_a.float().square()).sqrt()
    return torch.nn.utils.clip_grad_norm_(net.parameters(), clip)


def huber1(x, y):
    """Huber's loss with its turn at 1, element by element."""
    return torch.nn.functional.huber_loss(x, y, delta=1., reduction='none')


def pack_delta_int8(t, g=128):
    """Blockwise symmetric INT8 quantization (group size `g=128`, FP16 per-block scale) for MuLoCo pseudo-gradients."""
    x = t.detach().float().cpu().reshape(-1)
    numel = x.numel()
    pad = (-numel) % g
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    x = x.view(-1, g)
    s = x.abs().amax(-1).clamp_min(1e-8).to(torch.float16)
    q = (x / s.float()[:, None] * 127.0).round().clamp(-127, 127).to(torch.int8)
    return dict(q=q, s=s, shape=tuple(t.shape), numel=numel, g=g)


def unpack_delta_int8(item):
    """Inverse of `pack_delta_int8` -> FP32 tensor of original shape."""
    q, s = item['q'], item['s']
    return (q.float() * (s.float()[:, None] / 127.0)).reshape(-1)[:item['numel']].reshape(item['shape'])


def pack_actor_delta(anchor, current, compress='int8', g=128):
    """Compute pseudo-gradient `delta = anchor - current`, its L2 norm, finiteness flag, and packed transport dict."""
    packed, sq = {}, 0.
    finite = True
    for k, a_t in anchor.items():
        if k not in current or not a_t.is_floating_point():
            continue
        d = a_t.detach().float().cpu() - current[k].detach().float().cpu()
        if not bool(torch.isfinite(d).all()):
            finite = False
        sq += float(d.square().sum())
        if compress == 'int8':
            packed[k] = pack_delta_int8(d, g=g)
        else:
            packed[k] = d.to(torch.bfloat16) if d.ndim >= 2 else d.to(torch.float32)
    norm = math.sqrt(sq) if math.isfinite(sq) else float('inf')
    return packed, norm, finite and math.isfinite(norm)


def unpack_actor_delta(packed):
    """Decode a packed actor delta dict (`int8` dicts or `bf16`/`fp32` tensors) into FP32 tensors."""
    return {k: (unpack_delta_int8(v) if isinstance(v, dict) else v.detach().float().cpu()) for k, v in packed.items()}


class DiLoCoClient:
    """Elastic Equal-H MuLoCo worker client (--diloco-hub URL, --diloco-h H).
    Syncs pseudo-gradients `anchor - current` at exact row boundaries once `updates_since_sync >= H`, keeps
    local `MuonAdamW` and `PrivCritic` optimizer states intact, applies Hub-broadcast `inner_lr` and merged
    weights (supporting backward-compatible zlib wire compression and INT8 outer-delta broadcasts), and
    degrades gracefully to local training on any Hub network/timeout failure."""

    def __init__(self, hub_url, H, worker='', compress='int8', timeout=180., round_idx=0, hub_lr=None):
        self.hub_url = hub_url.rstrip('/')
        self.H = max(1, int(H))
        self.worker = worker or socket.gethostname()
        self.compress = compress
        self.timeout = float(timeout)
        self.round = int(round_idx)
        self.hub_lr = None if hub_lr is None else float(hub_lr)
        self.updates_since_sync = 0
        self.env_steps_since_sync = 0
        self.anchor = None
        self._hub_caps = set()

    @staticmethod
    def _parse_caps(resp):
        hdr = resp.headers.get('X-Diloco-Capabilities', '') if resp.headers else ''
        return {tok.strip().lower() for tok in hdr.split(',') if tok.strip()}

    @staticmethod
    def _decode_wire(raw_bytes, resp):
        enc = (resp.headers.get('Content-Encoding', '') if resp.headers else '').strip().lower()
        return zlib.decompress(raw_bytes) if enc == 'deflate' else raw_bytes

    def _apply_actor_reply(self, net, reply, req_round=None):
        if reply.get('actor') is not None:
            net.actor.load_state_dict(reply['actor'])
            for m in net.modules():
                getattr(m, 'forget', lambda: None)()
            return True
        if reply.get('actor_delta') is not None:
            if self.anchor is None or (req_round is not None and reply.get('actor_delta_base') != req_round):
                return False
            delta_fp32 = unpack_actor_delta(reply['actor_delta'])
            cur_sd = net.actor.state_dict()
            bufs = reply.get('actor_buffers') or {}
            new_sd = {}
            for k, v in cur_sd.items():
                if k in delta_fp32 and k in self.anchor:
                    new_sd[k] = (self.anchor[k] + delta_fp32[k]).to(dtype=v.dtype)
                elif k in bufs:
                    new_sd[k] = bufs[k]
                else:
                    new_sd[k] = v
            net.actor.load_state_dict(new_sd)
            for m in net.modules():
                getattr(m, 'forget', lambda: None)()
            return True
        return True

    def snapshot_anchor(self, net):
        self.anchor = {k: v.detach().float().cpu().clone() for k, v in net.actor.state_dict().items() if v.is_floating_point()}

    def record(self, updates, env_steps):
        self.updates_since_sync += int(updates)
        self.env_steps_since_sync += int(env_steps)

    def state_meta(self):
        return dict(round=self.round, hub_lr=self.hub_lr, worker=self.worker, H=self.H)

    def pull_weights(self, net, critic=None, rel_probe=None, retries=5, retry_s=3.):
        """Pull latest global weights/round/LR from Hub (`GET /weights`) on startup or quiet-hours wakeup."""
        t0 = time.time()
        reply = None
        last_exc = None
        for attempt in range(max(1, int(retries))):
            try:
                req = urllib.request.Request(f'{self.hub_url}/weights',
                                             headers={'Accept-Encoding': 'deflate'}, method='GET')
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    self._hub_caps.update(self._parse_caps(resp))
                    raw_resp = self._decode_wire(resp.read(), resp)
                reply = safe_torch_load(io.BytesIO(raw_resp), map_location='cpu')
                break
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < max(1, int(retries)):
                    time.sleep(retry_s)
        if reply is None:
            msg = dict(diloco_warn='hub_pull_unreachable', worker=self.worker, round=self.round, error=repr(last_exc))
            print(dumps(msg), file=sys.stderr, flush=True)
            self.snapshot_anchor(net)
            return dict(error=repr(last_exc), pulled=False, round=self.round)
        self._apply_actor_reply(net, reply)
        if reply.get('critic') is not None and critic is not None:
            critic.load_state_dict(reply['critic'])
        if reply.get('rel_probe') is not None and rel_probe is not None:
            rel_probe.load_state_dict(reply['rel_probe'])
        if reply.get('inner_lr') is not None:
            self.hub_lr = float(reply['inner_lr'])
        self.round = int(reply.get('round', self.round))
        self.updates_since_sync = 0
        self.env_steps_since_sync = 0
        self.snapshot_anchor(net)
        return dict(pulled=True, round=self.round, global_steps=reply.get('global_steps'),
                    inner_lr=self.hub_lr, pull_s=round(time.time() - t0, 2))

    def maybe_sync(self, net, critic, rel_probe=None, force=False):
        """Sync with Hub if `updates_since_sync >= H` (or `force=True`). Returns summary dict or None."""
        if self.anchor is None:
            self.snapshot_anchor(net)
        if not force and self.updates_since_sync < self.H:
            return None
        min_steps = int(.7 * self.H)
        if self.updates_since_sync < min_steps:
            return dict(skipped='min_steps', steps=self.updates_since_sync, min_steps=min_steps)
        packed, norm, ok = pack_actor_delta(self.anchor, net.actor.state_dict(), compress=self.compress)
        if not ok:
            msg = dict(diloco_warn='non_finite_delta', worker=self.worker, round=self.round, steps=self.updates_since_sync)
            print(dumps(msg), file=sys.stderr, flush=True)
            if all(bool(torch.isfinite(v).all()) for v in net.actor.state_dict().values()):
                self.snapshot_anchor(net)
                self.updates_since_sync = 0
                self.env_steps_since_sync = 0
            return dict(skipped='non_finite', norm=None)
        req_round = self.round
        req_dict = dict(
            worker=self.worker,
            round=req_round,
            steps=self.updates_since_sync,
            env_steps=self.env_steps_since_sync,
            compress=self.compress,
            actor_delta=packed,
            critic={k: v.detach().float().cpu() for k, v in critic.state_dict().items()} if critic is not None else None,
            rel_probe={k: v.detach().float().cpu() for k, v in rel_probe.state_dict().items()} if rel_probe is not None else None,
            norm=norm,
        )
        buf = io.BytesIO()
        torch.save(req_dict, buf)
        raw_req = buf.getvalue()
        headers = {'Content-Type': 'application/octet-stream', 'Accept-Encoding': 'deflate'}
        if self.anchor is not None:
            headers['X-Diloco-Delta'] = '1'
        if 'deflate' in self._hub_caps:
            payload_bytes = zlib.compress(raw_req, 1)
            headers['Content-Encoding'] = 'deflate'
        else:
            payload_bytes = raw_req
        t0 = time.time()
        try:
            req = urllib.request.Request(f'{self.hub_url}/sync', data=payload_bytes, headers=headers, method='POST')
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                self._hub_caps.update(self._parse_caps(resp))
                raw_resp = self._decode_wire(resp.read(), resp)
            reply = safe_torch_load(io.BytesIO(raw_resp), map_location='cpu')
        except Exception as exc:
            msg = dict(diloco_warn='hub_unreachable', worker=self.worker, round=self.round, error=repr(exc))
            print(dumps(msg), file=sys.stderr, flush=True)
            return dict(error=repr(exc), accepted=False, round=self.round)
        sync_s = round(time.time() - t0, 2)
        if not self._apply_actor_reply(net, reply, req_round=req_round):
            return self.pull_weights(net, critic=critic, rel_probe=rel_probe)
        if reply.get('critic') is not None and critic is not None:
            critic.load_state_dict(reply['critic'])
        if reply.get('rel_probe') is not None and rel_probe is not None:
            rel_probe.load_state_dict(reply['rel_probe'])
        if reply.get('inner_lr') is not None:
            self.hub_lr = float(reply['inner_lr'])
        self.round = int(reply.get('round', self.round + 1))
        steps_sent, env_sent = self.updates_since_sync, self.env_steps_since_sync
        self.updates_since_sync = 0
        self.env_steps_since_sync = 0
        self.snapshot_anchor(net)
        return dict(round=self.round, global_steps=reply.get('global_steps'), inner_lr=self.hub_lr,
                    accepted=bool(reply.get('accepted', True)), norm=round(norm, 4), steps=steps_sent,
                    env_steps=env_sent, sync_s=sync_s)


def zeropower_newtonschulz5(G, steps=5):
    """5-step quintic Newton-Schulz matrix orthogonalization (Jordan 2024; Kimi Moonlight 2025).
    Projects 2D momentum update G to the nearest semi-orthogonal matrix (equalized singular values).
    Zero host-side scalar reads (`_local_scalar_dense`): branchless on-device finite/zero guards (#281)."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    G_f = G.float()
    nrm = G_f.norm()
    good = torch.isfinite(nrm) & (nrm != 0.0)
    X_f = torch.where(good, G_f, 0.0) / torch.where(good, nrm.clamp_min(1e-7), 1.0)
    X = X_f.bfloat16() if G.is_cuda else X_f
    trans = X.size(0) > X.size(1)
    if trans:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if trans:
        X = X.T
    out = X.to(G.dtype)
    return torch.where(torch.isfinite(out).all(), out, 0.0)


def zeropower_newtonschulz5_batched(G, steps=5):
    """Batched 5-step quintic Newton-Schulz orthogonalization over `(K, r, c)` (`r <= c`).
    Mathematically equivalent to per-slice `zeropower_newtonschulz5` with zero host syncs."""
    assert G.ndim == 3 and G.size(1) <= G.size(2)
    a, b, c = 3.4445, -4.7750, 2.0315
    G_f = G.float()
    nrm = G_f.flatten(1).norm(dim=1)
    good = torch.isfinite(nrm) & (nrm != 0.0)
    denom = torch.where(good, nrm.clamp_min(1e-7), torch.ones_like(nrm))[:, None, None]
    X_f = torch.where(good[:, None, None], G_f, torch.zeros_like(G_f)) / denom
    X = X_f.bfloat16() if G.is_cuda else X_f
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    out = X.to(G.dtype)
    ok = torch.isfinite(out).flatten(1).all(dim=1)[:, None, None]
    return torch.where(ok, out, torch.zeros_like(out))


class MuonAdamW(torch.optim.Optimizer):
    """Hybrid Muon (hidden 2D Transformer matrices) + decoupled AdamW (embeddings, readout, norms, biases).
    Uses Moonlight RMS-matched scaling `0.2 * sqrt(max(m, n))` so the same base `--lr` transfers cleanly
    from AdamW, while equalizing singular directions and balancing layer update rates across depth."""

    def __init__(self, param_groups, lr=1e-4):
        defaults = dict(lr=lr, lr_mult=1., weight_decay=0., kind='adamw', momentum=.95, betas=(.9, .95), eps=1e-8)
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None, *, skip_finite_check: bool = False):
        loss = None if closure is None else closure()
        # Preserve standalone partial-skip semantics with at most one batched bool-vector D2H read per
        # device and ZERO per-tensor `_local_scalar_dense` host syncs (#281).
        rejected: set[int] = set()
        if not skip_finite_check:
            batches: dict[torch.device, list[torch.Tensor]] = {}
            for group in self.param_groups:
                for p in group['params']:
                    if p.grad is not None:
                        batches.setdefault(p.grad.device, []).append(p)
            for entries in batches.values():
                finite = torch.stack([torch.isfinite(p.grad).all() for p in entries])
                rejected.update(id(p) for p, ok in zip(entries, finite.tolist()) if not ok)
        for g in self.param_groups:
            lr = g['lr']
            wd = g['weight_decay']
            if g.get('kind') == 'muon':
                mom = g['momentum']
                by_dev_dt: dict[tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]] = {}
                for p in g['params']:
                    if p.grad is None or id(p) in rejected:
                        continue
                    grad = p.grad
                    st = self.state[p]
                    if 'buf' not in st:
                        st['buf'] = torch.zeros_like(grad)
                    key = (p.device, p.dtype)
                    if key not in by_dev_dt:
                        by_dev_dt[key] = ([], [], [])
                    ps_k, gs_k, bs_k = by_dev_dt[key]
                    ps_k.append(p)
                    gs_k.append(grad)
                    bs_k.append(st['buf'])
                for ps_k, gs_k, bs_k in by_dev_dt.values():
                    torch._foreach_lerp_(bs_k, gs_k, 1. - mom)
                    ns_ins = torch._foreach_lerp(gs_k, bs_k, mom)
                    us_k: list[Optional[torch.Tensor]] = [None] * len(ps_k)
                    shape_buckets: dict[tuple[int, int], list[tuple[int, bool]]] = {}
                    for idx, (p, g_in) in enumerate(zip(ps_k, ns_ins)):
                        r, c = int(p.shape[0]), int(p.shape[1])
                        was_t = r > c
                        skey = (c, r) if was_t else (r, c)
                        shape_buckets.setdefault(skey, []).append((idx, was_t))
                    for items in shape_buckets.values():
                        if len(items) == 1:
                            idx0, _ = items[0]
                            us_k[idx0] = zeropower_newtonschulz5(ns_ins[idx0])
                        else:
                            stacked = torch.stack(
                                [ns_ins[idx].T if was_t else ns_ins[idx] for idx, was_t in items], dim=0
                            )
                            u_batch = zeropower_newtonschulz5_batched(stacked)
                            for (idx, was_t), u_i in zip(items, u_batch.unbind(0)):
                                us_k[idx] = u_i.T if was_t else u_i
                    if wd:
                        torch._foreach_mul_(ps_k, 1. - lr * wd)
                    by_maxdim: dict[int, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
                    for p, u_i in zip(ps_k, us_k):
                        assert u_i is not None
                        md = max(int(p.shape[0]), int(p.shape[1]))
                        if md not in by_maxdim:
                            by_maxdim[md] = ([], [])
                        by_maxdim[md][0].append(p)
                        by_maxdim[md][1].append(u_i)
                    for md, (ps_m, us_m) in by_maxdim.items():
                        torch._foreach_add_(ps_m, us_m, alpha=-lr * (.2 * math.sqrt(md)))
            else:
                b1, b2 = g['betas']
                eps = g['eps']
                by_step: dict[tuple[torch.device, torch.dtype, int], tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]] = {}
                for p in g['params']:
                    if p.grad is None or id(p) in rejected:
                        continue
                    grad = p.grad
                    st = self.state[p]
                    if 'step' not in st:
                        st['step'] = 0
                        st['exp_avg'] = torch.zeros_like(grad)
                        st['exp_avg_sq'] = torch.zeros_like(grad)
                    st['step'] += 1
                    key = (p.device, p.dtype, int(st['step']))
                    if key not in by_step:
                        by_step[key] = ([], [], [], [])
                    ps_s, gs_s, ms_s, vs_s = by_step[key]
                    ps_s.append(p)
                    gs_s.append(grad)
                    ms_s.append(st['exp_avg'])
                    vs_s.append(st['exp_avg_sq'])
                for (_, _, step_i), (ps_s, gs_s, ms_s, vs_s) in by_step.items():
                    torch._foreach_lerp_(ms_s, gs_s, 1. - b1)
                    torch._foreach_mul_(vs_s, b2)
                    torch._foreach_addcmul_(vs_s, gs_s, gs_s, value=1. - b2)
                    bc1, bc2 = 1. - b1 ** step_i, 1. - b2 ** step_i
                    if wd:
                        torch._foreach_mul_(ps_s, 1. - lr * wd)
                    denom = torch._foreach_sqrt(vs_s)
                    torch._foreach_div_(denom, math.sqrt(bc2))
                    torch._foreach_add_(denom, eps)
                    torch._foreach_addcdiv_(ps_s, ms_s, denom, value=-lr / bc1)
        return loss


_ROUTING_BIAS = ('.pair', '.lag_pair', '.lag_own', '.lag_b', '.edge_bias.weight',
                 '.rel_bias.weight', '.rel_lag_bias.weight', '.rel_p', '.rel_a', '.rel_eta', '.rel_c',
                 '.act_gate.weight', '.act_gate.bias')


def optimizer(net, a):
    """The actor's optimizer: Adam, AdamW (--wd), or hybrid Muon+AdamW (--opt muon)."""
    opt_kind = getattr(a, 'opt', 'adamw')
    bmult = float(getattr(a, 'bias_lr_mult', 1.))
    mom = float(getattr(a, 'muon_mom', .95))
    if opt_kind == 'muon':
        mu, dec, rest, rbias = [], [], [], []
        for q, p in net.named_parameters():
            if not p.requires_grad:
                continue
            if q.endswith(_ROUTING_BIAS):
                rbias.append(p)
            elif p.dim() == 2 and ('.layers.' in q or q.endswith('.act.0.weight')):
                mu.append(p)
            elif p.dim() >= 2:
                dec.append(p)
            else:
                rest.append(p)
        groups = []
        if mu:
            groups.append(dict(params=mu, kind='muon', weight_decay=a.wd, momentum=mom, lr_mult=1.))
        if dec:
            groups.append(dict(params=dec, kind='adamw', weight_decay=a.wd, betas=(.9, a.beta2), lr_mult=1.))
        if rest:
            groups.append(dict(params=rest, kind='adamw', weight_decay=0., betas=(.9, a.beta2), lr_mult=1.))
        if rbias:
            groups.append(dict(params=rbias, kind='adamw', weight_decay=0., betas=(.9, a.beta2), lr=a.lr * bmult, lr_mult=bmult))
        opt = MuonAdamW(groups, lr=a.lr)
    elif getattr(a, 'wd', 0.) > 0 or bmult != 1.:
        dec, rest, rbias = [], [], []
        for q, p in net.named_parameters():
            if q.endswith(_ROUTING_BIAS) and bmult != 1.:
                rbias.append(p)
            elif p.dim() >= 2 and not q.endswith('.lag_b'):
                dec.append(p)
            else:
                rest.append(p)
        groups = [dict(params=dec, weight_decay=a.wd, lr_mult=1.), dict(params=rest, weight_decay=0., lr_mult=1.)]
        if rbias:
            groups.append(dict(params=rbias, weight_decay=0., lr=a.lr * bmult, lr_mult=bmult))
        opt = torch.optim.AdamW(groups, lr=a.lr, betas=(.9, a.beta2), **_fused_kw(net))
    else:
        opt = torch.optim.Adam(net.parameters(), lr=a.lr, **_fused_kw(net))
    if getattr(a, 'warm_steps', 0) > 0:
        opt.warm_n = 0

        def warm(o, *_):
            f = min(1., (o.warm_n + 1) / a.warm_steps)
            for g in o.param_groups:
                g['lr'] = g.get('set_lr', g['lr']) * f
            o.warm_n += 1
        opt.register_step_pre_hook(warm)
    return opt
