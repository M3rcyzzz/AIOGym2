"""AIO: load and run the released network. Needs torch, numpy and safetensors, nothing else.

This folder holds model.safetensors (the network), config.json (what loading needs) and code/ (the
modules the network is made of).

    import modeling_aio as M
    net = M.load()                     # this folder's model.safetensors
    ctl = M.Controller(net)            # one per plant, it keeps the memory; ctl.reset() clears it for a new plant
    packet = M.encode(values=y, previous=y_prev, target=sp, last_target=sp_prev, scale=cv_scale,
                      lower=cv_low, upper=cv_high, tracking=is_tracked, command=u, last_command=u_prev,
                      u_low=u_min, u_high=u_max, slew=du_max, pairing=pairing, dt=dt, sign=paired_gain_sign)
    move = ctl.step(packet)            # every MV's move in [-1, 1] of its slew limit
    u = np.clip(u + move[:len(u)] * du_max, u_min, u_max)
"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np

# Keep the snapshot directory. On Hugging Face, individual files link to separate blobs.
HERE = Path(__file__).absolute().parent
sys.path.insert(0, str(HERE/'code'))

CONFIG = json.loads((HERE/'config.json').read_text(encoding='utf-8'))

if CONFIG.get('arch') == 'aio_m2_omniplan':
    import torch
    from safetensors.torch import load_file as _load_safetensors
    from aio import m2_net as _M2  # noqa: E402
    _N = _M2

    def _arr(x, shape, fill=0.0):
        if x is None:
            return np.full(shape, fill, dtype=np.float32)
        a = np.asarray(x, dtype=np.float32)
        if a.ndim == 0:
            return np.full(shape, float(a), dtype=np.float32)
        return a

    def encode(
        *,
        values,
        previous,
        target,
        last_target,
        scale,
        lower,
        upper,
        tracking,
        command,
        last_command,
        u_low,
        u_high,
        slew,
        pairing=None,
        dt=60.0,
        sign=None,
        zone=None,
        dv=None,
        known=None,
        age=None,
        priority=None,
        tol=None,
    ):
        """Encode arbitrary-size (ncv, nmv) public plant readings into an observation dict."""
        y = np.asarray(values, dtype=np.float32)
        u = np.asarray(command, dtype=np.float32)
        ncv, nmv = int(y.shape[-1]), int(u.shape[-1])
        trk = _arr(tracking, (ncv,), 1.0)
        zon = _arr(zone, (ncv,), 0.0) if zone is not None else (1.0 - trk)
        dvr = _arr(dv, (ncv,), 0.0)
        if pairing is None:
            pair = np.zeros((ncv, nmv), dtype=np.float32)
        else:
            p = np.asarray(pairing)
            if p.ndim == 2:
                pair = p.astype(np.float32)
            else:
                pair = np.zeros((ncv, nmv), dtype=np.float32)
                for j, ci in enumerate(p.tolist()):
                    if 0 <= int(ci) < ncv and j < nmv:
                        pair[int(ci), j] = 1.0
        gs = _arr(sign, (nmv,), 0.0)
        sc = _arr(scale, (ncv,), 1.0)
        return {
            'cv_value': y,
            'cv_prev': _arr(previous, (ncv,)),
            'cv_target': _arr(target, (ncv,)),
            'cv_prev_target': _arr(last_target, (ncv,)),
            'cv_lo': _arr(lower, (ncv,), -1e6),
            'cv_hi': _arr(upper, (ncv,), 1e6),
            'cv_band': sc,
            'cv_tol': _arr(tol, (ncv,)) if tol is not None else sc,
            'cv_mask': np.ones((ncv,), dtype=np.float32),
            'cv_is_tracked': trk,
            'cv_is_zone': zon,
            'cv_is_dv': dvr,
            'cv_known': _arr(known, (ncv,), 1.0),
            'cv_age': _arr(age, (ncv,), 0.0),
            'cv_priority': _arr(priority, (ncv,), 1.0),
            'mv_pos': u,
            'mv_prev_pos': _arr(last_command, (nmv,)),
            'mv_lo': _arr(u_low, (nmv,), 0.0),
            'mv_hi': _arr(u_high, (nmv,), 1.0),
            'mv_slew': _arr(slew, (nmv,), 0.05),
            'mv_mask': np.ones((nmv,), dtype=np.float32),
            'pairing': pair,
            'gain_sign': gs,
            'dt': np.asarray(dt, dtype=np.float32),
        }

    class Controller:
        """Stateful deployment controller wrapping AIOM2Controller for arbitrary (ncv, nmv)."""

        def __init__(self, net, device=None, amp=False):
            dev = torch.device(device) if device is not None else None
            self._ctl = _M2.AIOM2Controller(net, device=dev, amp=amp)

        def reset(self, spec=None):
            self._ctl.reset(spec)

        def act(self, obs):
            out = self._ctl.act(obs)
            if isinstance(obs['cv_value'], torch.Tensor):
                return out
            return out.detach().cpu().numpy().astype(np.float32)

        def step(self, obs):
            out = self._ctl.act(obs)
            return out.detach().cpu().numpy().astype(np.float32)

    def load(path=None, device='cpu'):
        """Load AIOM2Net in eval mode from a folder holding model.safetensors and config.json."""
        root = Path(path) if path is not None else HERE
        cfg_file = json.loads((root/'config.json').read_text(encoding='utf-8'))
        pcfg = dict(cfg_file['policy_cfg'])
        if pcfg.get('lag_bins') is not None:
            pcfg['lag_bins'] = tuple((int(a), int(b)) for a, b in pcfg['lag_bins'])
        if pcfg.get('lags') is not None:
            pcfg['lags'] = tuple(int(x) for x in pcfg['lags'])
        net = _M2.AIOM2Net(**pcfg).to(device)
        sd = _load_safetensors(str(root/'model.safetensors'), device=str(device))
        net.load_state_dict(sd, strict=True)
        net.eval()
        return net
else:
    from aio import net as _N  # noqa: E402

    _I = importlib.import_module(CONFIG['interface'])                 # the public packet
    encode, NCV, NMV, SIZE = _I.encode, _I.NCV, _I.NMV, _I.SIZE
    Controller = _N.Controller

    def load(path=None, device='cpu'):
        """The network in eval mode from a folder that holds model.safetensors and config.json (this one)."""
        return _N.released(path or HERE, device)
