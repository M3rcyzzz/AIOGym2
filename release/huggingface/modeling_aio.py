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

if CONFIG.get('arch') in ('aio_m2_omniplan', 'aio_m3_omnifound'):
    import torch
    from safetensors.torch import load_file as _load_safetensors
    _IS_M3 = CONFIG.get('arch') == 'aio_m3_omnifound'
    if _IS_M3:
        from aio import m3_net as _M3  # noqa: E402
        _N = _M3
    else:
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
        age_seconds=None,
        age_steps=None,
        units='physical',
        priority=None,
        tol=None,
        achieved=None,
        mv_sat=None,
        confirmed=None,
    ):
        """Encode arbitrary-size (ncv, nmv) public plant readings into an observation dict.

        `units` defaults to `'physical'` (engineering units: `age` and `dt` in seconds). Pass
        `age_steps` or `age_seconds` for explicit time-unit conversion, or `units='normalized'`
        when all inputs (including `age` in decision steps) are already normalized.
        """
        u_mode = str(units).strip().lower()
        if u_mode not in ('physical', 'normalized'):
            raise ValueError(f"Unsupported units={units!r}; expected 'physical' or 'normalized'")
        age_args = sum(x is not None for x in (age, age_seconds, age_steps))
        if age_args > 1:
            raise ValueError('Specify at most one of age, age_seconds, or age_steps')

        y = np.asarray(values, dtype=np.float32)
        u = np.asarray(command, dtype=np.float32)
        ncv, nmv = int(y.shape[-1]), int(u.shape[-1])
        dt_arr = np.asarray(dt, dtype=np.float32)
        dt_safe = np.maximum(dt_arr, np.float32(1e-6))

        if age_steps is not None:
            age_st = _arr(age_steps, (ncv,), 0.0)
            cv_age = (age_st * dt_safe).astype(np.float32) if u_mode == 'physical' else age_st
        elif age_seconds is not None:
            age_sec = _arr(age_seconds, (ncv,), 0.0)
            cv_age = age_sec if u_mode == 'physical' else (age_sec / dt_safe).astype(np.float32)
        else:
            cv_age = _arr(age, (ncv,), 0.0)

        trk = _arr(tracking, (ncv,), 1.0)
        zon = _arr(zone, (ncv,), 0.0) if zone is not None else (1.0 - trk)
        dvr = _arr(dv, (ncv,), 0.0)
        if pairing is None:
            pair = np.zeros((ncv, nmv), dtype=np.float32)
        else:
            p = np.asarray(pairing)
            if p.ndim == 2:
                if p.shape != (ncv, nmv):
                    raise ValueError(f"2-D pairing shape {p.shape} != expected {(ncv, nmv)}")
                pair = p.astype(np.float32)
            else:
                pair = np.zeros((ncv, nmv), dtype=np.float32)
                for j, ci in enumerate(p.tolist()):
                    if 0 <= int(ci) < ncv and j < nmv:
                        pair[int(ci), j] = 1.0

        pair_sign = None
        if sign is not None:
            s_arr = np.asarray(sign, dtype=np.float32)
            if s_arr.ndim == 2:
                if s_arr.shape != (ncv, nmv):
                    raise ValueError(f"2-D sign shape {s_arr.shape} != expected {(ncv, nmv)}")
                pair_sign = np.clip(s_arr, -1.0, 1.0).astype(np.float32)
                pair = np.abs(pair).astype(np.float32)
                gs = np.zeros((nmv,), dtype=np.float32)
                for j in range(nmv):
                    nz = np.flatnonzero(pair[:, j] > 0.5)
                    if nz.size == 1:
                        gs[j] = pair_sign[int(nz[0]), j]
            else:
                if np.any(pair < 0.0):
                    raise ValueError(
                        "Pass signed 2-D coupling matrix via `sign` (shape (ncv, nmv)) "
                        "rather than combining negative `pairing` with 1-D `sign`."
                    )
                gs = _arr(sign, (nmv,), 0.0)
        else:
            if np.any(pair < 0.0):
                pair_sign = np.clip(pair, -1.0, 1.0).astype(np.float32)
                pair = np.abs(pair).astype(np.float32)
            gs = np.zeros((nmv,), dtype=np.float32)

        sc = _arr(scale, (ncv,), 1.0)
        pkt = {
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
            'cv_age': cv_age,
            'cv_priority': _arr(priority, (ncv,), 1.0),
            'mv_pos': u,
            'mv_prev_pos': _arr(last_command, (nmv,)),
            'mv_lo': _arr(u_low, (nmv,), 0.0),
            'mv_hi': _arr(u_high, (nmv,), 1.0),
            'mv_slew': _arr(slew, (nmv,), 0.05),
            'mv_mask': np.ones((nmv,), dtype=np.float32),
            'pairing': pair,
            'gain_sign': gs,
            'dt': dt_arr,
            'units': u_mode,
        }
        if pair_sign is not None:
            pkt['pair_sign'] = pair_sign
        if achieved is not None:
            pkt['mv_achieved'] = _arr(achieved, (nmv,))
        if mv_sat is not None:
            pkt['mv_sat'] = np.clip(_arr(mv_sat, (nmv,), 0.0), -1.0, 1.0)
        if confirmed is not None:
            pkt['mv_confirmed'] = (_arr(confirmed, (nmv,), 1.0) > 0.5).astype(np.float32)
        return pkt

    class Controller:
        """Stateful deployment controller wrapping AIOM2Controller for arbitrary (ncv, nmv)."""

        def __init__(self, net, device=None, amp=False, units='physical'):
            from types import SimpleNamespace
            u_mode = str(units).strip().lower()
            if u_mode not in ('physical', 'normalized'):
                raise ValueError(f"Unsupported units={units!r}; expected 'physical' or 'normalized'")
            dev = torch.device(device) if device is not None else None
            self._units = u_mode
            self._explicit_spec = False
            ctl_cls = _M3.AIOM3Controller if _IS_M3 else _M2.AIOM2Controller
            self._ctl = ctl_cls(net, device=dev, amp=amp)
            self._ctl.reset(SimpleNamespace(units=u_mode))

        def reset(self, spec=None):
            from types import SimpleNamespace
            if spec is not None and getattr(spec, 'units', None) is not None:
                u_mode = str(spec.units).strip().lower()
                if u_mode not in ('physical', 'normalized'):
                    raise ValueError(f"Unsupported spec.units={spec.units!r}")
                self._units = u_mode
                self._explicit_spec = True
                self._ctl.reset(spec)
            else:
                self._explicit_spec = False
                self._ctl.reset(SimpleNamespace(units=self._units))

        def _sync_units(self, obs):
            if (not self._explicit_spec) and isinstance(obs, dict) and obs.get('units') in ('physical', 'normalized'):
                self._ctl._units = obs['units']

        def act(self, obs):
            self._sync_units(obs)
            out = self._ctl.act(obs)
            if isinstance(obs['cv_value'], torch.Tensor):
                return out
            return out.detach().cpu().numpy().astype(np.float32)

        def step(self, obs):
            self._sync_units(obs)
            out = self._ctl.act(obs)
            return out.detach().cpu().numpy().astype(np.float32)

    def load(path=None, device='cpu'):
        """Load AIOM2Net / AIOM3Net in eval mode from a folder holding model.safetensors and config.json."""
        root = Path(path) if path is not None else HERE
        cfg_file = json.loads((root/'config.json').read_text(encoding='utf-8'))
        is_m3 = cfg_file.get('arch') == 'aio_m3_omnifound'
        if is_m3:
            pcfg = _M3.resolve_aio_m3_policy_cfg(
                cfg_file['policy_cfg'], from_checkpoint=True, ckpt_arch=cfg_file.get('arch')
            )
            net = _M3.AIOM3Net(**pcfg).to(device)
        else:
            pcfg = dict(cfg_file['policy_cfg'])
            if pcfg.get('lag_bins') is not None:
                pcfg['lag_bins'] = tuple((int(a), int(b)) for a, b in pcfg['lag_bins'])
            if pcfg.get('lags') is not None:
                pcfg['lags'] = tuple(int(x) for x in pcfg['lags'])
            net = _M2.AIOM2Net(**pcfg).to(device)
        sd = _load_safetensors(str(root/'model.safetensors'), device=str(device))
        net.load_state_dict(sd, strict=True)
        if is_m3:
            _M3.validate_aio_m3_world_pred_units(net, label='modeling_aio.load')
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
