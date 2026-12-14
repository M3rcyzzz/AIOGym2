"""Write the Hugging Face release of one checkpoint of aio.train: the folder that is uploaded as it is.

  python release/huggingface/export.py --ckpt RUN/last.pt --out STAGING --name v2-stay-rl5 [--eval FILE ...]

STAGING is emptied first (but for .git* and .cache), so a release overwrites the one before: one
checkpoint, no folders of versions. It gets
  model.safetensors   the network that runs (actor.* and pairs.*)
  config.json         what loading needs (name, row, sizes, interface, probe, unpaired): no training settings
  code/               the modules the network is made of, only what running it reaches, without docstrings or
                      comments (slim.py): nothing of the trainer, the teacher or the simulator is published
  modeling_aio.py     load(), Controller and encode on those files
  eval/               only the files given with --eval (none by default)
  README.md, README_zh.md, LICENSE
and is then checked from outside the repository: a fresh interpreter that is given STAGING alone loads the
network and must give, bit for bit, the moves the checkpoint gives here on the same packets. Copy a
checkpoint before converting it if a run may still write it. ModelScope's copy: release/modelscope/build.py.
Upload either with the hub's own deletion of what is no longer in the folder (hf upload --delete "*").
"""
import argparse
import ast
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from aio import net as N  # noqa: E402
from slim import slim  # noqa: E402

KEEP = ('.git', '.cache')                                         # of a staging folder: the hub's own
OF = ('law', 'knots', 'tied', 'given', 'slow', 'arx', 'dv', 'diff', 'unseen', 'told', 'reader', 'apart')   # what the pair pathway has (aio.net: *_of)
CHECK = '''
import sys
import numpy as np
import torch
sys.path.insert(0, sys.argv[1])
import modeling_aio as M
assert M._N.__file__.startswith(sys.argv[1]), M._N.__file__     # the copy in code/, not a repository on the path
net, d = M.load(device='cpu'), np.load(sys.argv[2])
out = {}
for k in d.files:
    ctl = M.Controller(net)
    base = np.stack([ctl.step(p) for p in d[k]])
    for ctx in (torch.no_grad, torch.inference_mode):
        ctl_m = M.Controller(net)
        with ctx():
            got_m = np.stack([ctl_m.step(p) for p in d[k]])
        assert np.array_equal(base, got_m), f'{k}: {ctx.__name__} diverged from default mode'
    out[k] = base
np.savez(sys.argv[3], **out)
'''


def packets(seed=0):
    """The public packets of two small plants over a few decisions (a 3x2 and a 5x4, a reverse-acting MV and
    one of unknown sign, a setpoint change half way): {name: (T, SIZE)}."""
    enc = sys.modules[N.shape_of.__module__].encode
    g, out = np.random.default_rng(seed), {}
    for n, m, sign in ((3, 2, (1, -1)), (5, 4, (1, 1, -1, 0))):
        y, u = g.normal(size=n), g.uniform(.3, .7, m)
        sp = y+.5*g.normal(size=n)
        py, pu, psp, seq = y.copy(), u.copy(), sp.copy(), []
        for t in range(12):
            seq.append(enc(values=y, previous=py, target=sp, last_target=psp, scale=np.ones(n), lower=sp-1., upper=sp+1., tracking=np.ones(n),
                           command=u, last_command=pu, u_low=np.zeros(m), u_high=np.ones(m), slew=np.full(m, .05), pairing=list(range(m)),
                           dt=60., sign=sign))
            py, pu, psp = y.copy(), u.copy(), sp.copy()
            y, u = y+.1*g.normal(size=n), np.clip(u+.02*g.normal(size=m), 0., 1.)
            if t == 5:
                sp = sp+.3*g.normal(size=n)
        out[f'plant{n}x{m}'] = np.stack(seq)
    return out


def moves(net, plants):
    out = {}
    for k, seq in plants.items():
        ctl = N.Controller(net)
        out[k] = np.stack([ctl.step(p) for p in seq])
    return out


def modules():
    """The repository's files among the modules loaded now, but for this folder's."""
    out = []
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None)
        f = Path(f).resolve() if f and Path(f).is_absolute() else None   # (torch has modules with a bare file name)
        if f and f.suffix == '.py' and f.is_file() and f.is_relative_to(ROOT/'aio'):
            out.append(f.relative_to(ROOT))
    return sorted(set(out))


def commit():
    def git(*q):
        return subprocess.run(('git', '-C', str(ROOT))+q, capture_output=True, text=True).stdout.strip()
    return git('rev-parse', 'HEAD')+('+changes' if git('status', '--porcelain', '--untracked-files=no') else '')


CHECK_M2 = '''
import pickle
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import modeling_aio as M
assert M._N.__file__.startswith(sys.argv[1]), M._N.__file__
assert 'hflash' not in sys.modules
net = M.load(device='cpu')
with open(sys.argv[2], 'rb') as f:
    plants = pickle.load(f)
out = {}
for k, seq in plants.items():
    ctl = M.Controller(net, device='cpu', amp=False, units='physical')
    out[k] = np.stack([ctl.step(p) for p in seq])
# Verify MV unit-scaling invariance with non-zero analyzer age under default M.Controller(net) (#259)
a1 = M.Controller(net, device='cpu', amp=False).step(M.encode(
    values=[0.875, -0.625], previous=[0.875, -0.625], target=0.0, last_target=0.0,
    scale=1.0, lower=-2.0, upper=2.0, tracking=1.0, command=[0.0, 0.0], last_command=[0.0, 0.0],
    u_low=-1.0, u_high=1.0, slew=0.125, pairing=[0, 1], dt=8.0, sign=[1, -1], age=[2.0, 0.0],
))
a2 = M.Controller(net, device='cpu', amp=False).step(M.encode(
    values=[0.875, -0.625], previous=[0.875, -0.625], target=0.0, last_target=0.0,
    scale=1.0, lower=-2.0, upper=2.0, tracking=1.0, command=[0.0, 0.0], last_command=[0.0, 0.0],
    u_low=-2.0, u_high=2.0, slew=0.25, pairing=[0, 1], dt=8.0, sign=[1, -1], age=[2.0, 0.0],
))
assert np.array_equal(a1, a2), f'MV unit scaling changed default step output: {a1} vs {a2}'
np.savez(sys.argv[3], **out)
'''


def m2_plants(seed=0):
    """Multi-size public Obs sequences (3x2, 5x4, 12x5, 24x10, and unpaired 4x2) for bit-exact M.2 checks."""
    g, out = np.random.default_rng(seed), {}
    specs = (
        ('plant3x2', 3, 2, (1, -1), False),
        ('plant5x4', 5, 4, (1, 1, -1, 0), False),
        ('plant12x5', 12, 5, (1, -1, 1, -1, 1), False),
        ('plant24x10', 24, 10, tuple(1 if i % 2 == 0 else -1 for i in range(10)), False),
        ('unpaired4x2', 4, 2, (0, 0), True),
    )
    for name, n, m, sign, unp in specs:
        y, u = g.normal(size=n).astype(np.float32), g.uniform(0.3, 0.7, m).astype(np.float32)
        sp = (y + 0.5 * g.normal(size=n)).astype(np.float32)
        py, pu, psp = y.copy(), u.copy(), sp.copy()
        trk = np.ones(n, dtype=np.float32)
        if n >= 3:
            trk[-1] = 0.0
        pair = np.zeros((n, m), dtype=np.float32)
        if not unp:
            for j in range(m):
                pair[j % n, j] = 1.0
        gs = np.zeros(m, dtype=np.float32) if unp else np.asarray(sign, dtype=np.float32)
        seq = []
        for t in range(10):
            seq.append({
                'cv_value': y.copy(),
                'cv_prev': py.copy(),
                'cv_target': sp.copy(),
                'cv_prev_target': psp.copy(),
                'cv_lo': (sp - 1.0).astype(np.float32),
                'cv_hi': (sp + 1.0).astype(np.float32),
                'cv_band': np.ones(n, dtype=np.float32),
                'cv_tol': np.ones(n, dtype=np.float32),
                'cv_mask': np.ones(n, dtype=np.float32),
                'cv_is_tracked': trk.copy(),
                'cv_is_zone': (1.0 - trk).copy(),
                'cv_is_dv': np.zeros(n, dtype=np.float32),
                'cv_known': np.ones(n, dtype=np.float32),
                'cv_age': np.asarray([120.0 if (t >= 2 and i == 0) else 0.0 for i in range(n)], dtype=np.float32),
                'cv_priority': np.ones(n, dtype=np.float32),
                'mv_pos': u.copy(),
                'mv_prev_pos': pu.copy(),
                'mv_lo': np.zeros(m, dtype=np.float32),
                'mv_hi': np.ones(m, dtype=np.float32),
                'mv_slew': np.full(m, 0.05, dtype=np.float32),
                'mv_mask': np.ones(m, dtype=np.float32),
                'pairing': pair.copy(),
                'gain_sign': gs.copy(),
                'dt': np.asarray(60.0, dtype=np.float32),
            })
            py, pu, psp = y.copy(), u.copy(), sp.copy()
            y = (y + 0.1 * g.normal(size=n)).astype(np.float32)
            u = np.clip(u + 0.02 * g.normal(size=m), 0.0, 1.0).astype(np.float32)
            if t == 4:
                sp = (sp + 0.3 * g.normal(size=n)).astype(np.float32)
        out[name] = seq
    return out


def _export_m2_or_m3(a, ck):
    import pickle
    from aio import m2_net as M2

    raw_arch = str(ck.get('arch', '')).strip().lower()
    is_m3 = 'm3' in raw_arch
    weights_key = a.weights
    if weights_key == 'auto':
        weights_key = 'policy_ema' if 'policy_ema' in ck else 'policy'
    if weights_key not in ck:
        raise KeyError(f'Missing {weights_key!r} in checkpoint')

    if is_m3:
        from aio import m3_net as M3
        cfg = M3.resolve_aio_m3_policy_cfg(ck['policy_cfg'], from_checkpoint=True, ckpt_arch=ck.get('arch'))
        net = M3.AIOM3Net(**cfg).eval()
        sd_raw = M2._clean_state_dict_m2(ck[weights_key])
        net.load_state_dict(sd_raw, strict=True)
        M3.validate_aio_m3_world_pred_units(net, label='export_m3')
        ctl_cls = M3.AIOM3Controller
        arch_name = 'aio_m3_omnifound'
        files = [Path('aio/dense_apc.py'), Path('aio/dense_v3.py'), Path('aio/m2_net.py'), Path('aio/m3_net.py')]
        roots = {
            'aio.m2_net': {'encode_public_obs_m2'},
            'aio.m3_net': {'AIOM3Net', 'AIOM3Controller', 'resolve_aio_m3_policy_cfg', 'validate_aio_m3_world_pred_units'},
        }
    else:
        cfg = dict(ck['policy_cfg'])
        if cfg.get('lag_bins') is not None:
            cfg['lag_bins'] = tuple((int(x), int(y)) for x, y in cfg['lag_bins'])
        if cfg.get('lags') is not None:
            cfg['lags'] = tuple(int(x) for x in cfg['lags'])
        net = M2.AIOM2Net(**cfg).eval()
        sd_raw = M2._clean_state_dict_m2(ck[weights_key])
        net.load_state_dict(sd_raw, strict=True)
        ctl_cls = M2.AIOM2Controller
        arch_name = 'aio_m2_omniplan'
        files = [Path('aio/dense_apc.py'), Path('aio/dense_v3.py'), Path('aio/m2_net.py')]
        roots = {'aio.m2_net': {'AIOM2Net', 'AIOM2Controller', 'encode_public_obs_m2'}}

    from types import SimpleNamespace
    plants = m2_plants()
    ref = {}
    for k, seq in plants.items():
        ctl = ctl_cls(net, device=torch.device('cpu'), amp=False)
        ctl.reset(SimpleNamespace(units='physical'))
        ref[k] = np.stack([ctl.act(p).detach().cpu().numpy().astype(np.float32) for p in seq])

    a.out.mkdir(parents=True, exist_ok=True)
    for p in a.out.iterdir():
        if not p.name.startswith(KEEP):
            shutil.rmtree(p) if p.is_dir() else p.unlink()

    state = {k: v.detach().cpu().clone().contiguous() for k, v in net.state_dict().items()}
    meta_ck = ck.get('meta') or {}
    row = meta_ck.get('iter', ck.get('iter'))
    n_params = sum(v.numel() for v in state.values())
    config = dict(
        name=a.name,
        arch=arch_name,
        row=row,
        weights=weights_key,
        params=dict(policy=n_params),
        policy_cfg=net.config(),
    )
    save_file(
        state,
        a.out/'model.safetensors',
        metadata=dict(release=json.dumps(dict(name=a.name, arch=arch_name, row=row, weights=weights_key))),
    )
    (a.out/'config.json').write_text(json.dumps(config, indent=1, default=str, ensure_ascii=False), encoding='utf-8')

    (a.out/'code'/'aio').mkdir(parents=True, exist_ok=True)
    (a.out/'code'/'aio'/'__init__.py').write_text('', encoding='utf-8')
    for f, src in slim(ROOT, files, roots, drop_modules=('hflash',)).items():
        (a.out/'code'/f).parent.mkdir(parents=True, exist_ok=True)
        (a.out/'code'/f).write_text(src, encoding='utf-8')

    for f in ('modeling_aio.py', 'LICENSE'):
        shutil.copyfile(HERE/f, a.out/f)

    repo_id = a.hf_repo
    for f in ('README.md', 'README_zh.md'):
        card = (HERE/f).read_text(encoding='utf-8')
        card = card.replace('~131M parameters', f'{n_params:,} parameters').replace('约 1.31 亿参数', f'{n_params:,} 个参数')
        card = card.replace('1–12 controlled variables and 1–5 manipulated variables', 'arbitrary numbers of controlled and manipulated variables')
        card = card.replace('1–12 个受控变量和 1–5 个操纵量', '任意数量的受控变量和操纵量')
        if repo_id != 'M3rcyzzz/AIO1':
            card = card.replace('M3rcyzzz/AIO1', repo_id)
        (a.out/f).write_text(card, encoding='utf-8')

    for f in list(a.eval):
        (a.out/'eval').mkdir(exist_ok=True)
        shutil.copyfile(f, a.out/'eval'/f.name)

    with tempfile.TemporaryDirectory() as tmp:
        p_in = Path(tmp)/'plants.pkl'
        p_out = Path(tmp)/'moves.npz'
        with open(p_in, 'wb') as f:
            pickle.dump(plants, f)
        subprocess.run((sys.executable, '-I', '-c', CHECK_M2, str(a.out.resolve()), str(p_in), str(p_out)), check=True, cwd=tmp)
        got = np.load(p_out)
        for k, x in ref.items():
            assert np.array_equal(x, got[k]) and np.abs(x).max() > 0, f'{k}: released network does not match checkpoint bit for bit'

    for p in list(a.out.rglob('__pycache__')):
        shutil.rmtree(p, ignore_errors=True)
    print(json.dumps(dict(
        name=a.name,
        arch=arch_name,
        row=row,
        weights=weights_key,
        commit=commit(),
        params=config['params'],
        checked=sorted(ref),
        files={str(p.relative_to(a.out)): p.stat().st_size for p in sorted(a.out.rglob('*')) if p.is_file() and not p.name.startswith('.')},
    )))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True, help='the staging folder; emptied first')
    ap.add_argument('--name', required=True, help='what the release is called in config.json and the cards (the run)')
    ap.add_argument('--weights', choices=('auto', 'policy_ema', 'policy'), default='auto', help='M.2 weight key to export')
    ap.add_argument('--hf-repo', default='M3rcyzzz/AIO1', help='Hugging Face repo id referenced in cards')
    ap.add_argument('--eval', type=Path, nargs='*', default=(), help='more files of results, copied to eval/ with this folder\'s')
    a = ap.parse_args()
    destination = a.out.resolve()
    protected = (ROOT, HERE, Path.cwd(), a.ckpt, *a.eval)
    if (any(p.resolve().is_relative_to(destination) for p in protected)
            or destination.is_relative_to(ROOT/'aio') or a.out.is_symlink()):
        ap.error("Choose a staging directory separate from source and input files")
    for f in a.eval:
        if not f.is_file():
            ap.error(f"Missing evaluation file: {f}")
    raw_ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    if isinstance(raw_ck, dict) and (raw_ck.get('arch') in ('aio_m2_omniplan', 'aio_m3_omnifound') or 'policy_cfg' in raw_ck):
        _export_m2_or_m3(a, raw_ck)
        return
    del raw_ck
    net, ck = N.load(a.ckpt)
    plants = packets()
    ref = moves(net, plants)                                      # (and what running it imports is loaded now)
    a.out.mkdir(parents=True, exist_ok=True)
    for p in a.out.iterdir():
        if not p.name.startswith(KEEP):
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    model, pairs, cfg = ck['model'], ck['model'].get('pairs'), ck.get('config') or {}
    state = {'actor.'+k: v for k, v in model['actor'].items()}
    state.update({'pairs.'+k: v for k, v in (pairs or {}).items()})
    state = {k: v.detach().cpu().clone().contiguous() for k, v in state.items()}
    config = dict(name=a.name, row=ck.get('iter'),                # only what loading needs, and what it is: no training settings
                  params={q: sum(v.numel() for v in model[q].values()) for q in ('actor', 'pairs') if model.get(q)},
                  interface=N.shape_of.__module__, probe=float(cfg.get('probe') or 0.), unpaired=float(cfg.get('unpaired') or 0.))
    save_file(state, a.out/'model.safetensors',                   # (one entry: the file is the same bytes at every export of a commit)
              metadata=dict(release=json.dumps(dict(name=a.name, row=config['row']))))
    (a.out/'config.json').write_text(json.dumps(config, indent=1, default=str, ensure_ascii=False), encoding='utf-8')
    files = modules()
    roots = {'aio.net': {'released', 'Controller'}, N.shape_of.__module__: {'encode', 'NCV', 'NMV', 'SIZE'}}
    for f, src in slim(ROOT, files, roots).items():               # what running it needs, without docstrings or comments
        (a.out/'code'/f).parent.mkdir(parents=True, exist_ok=True)
        (a.out/'code'/f).write_text(src, encoding='utf-8')
    for f in ('modeling_aio.py', 'LICENSE'):
        shutil.copyfile(HERE/f, a.out/f)
    for pyf in sorted(a.out.rglob('*.py')):
        ast.parse(pyf.read_text(encoding='utf-8'), filename=str(pyf), feature_version=(3, 10))
    count = sum(config['params'].values())
    for f in ('README.md', 'README_zh.md'):
        card = (HERE/f).read_text(encoding='utf-8')
        card = card.replace('~131M parameters', f'{count:,} parameters').replace('约 1.31 亿参数', f'{count:,} 个参数')
        (a.out/f).write_text(card, encoding='utf-8')
    for f in list(a.eval):                                         # results only when given; none by default
        (a.out/'eval').mkdir(exist_ok=True)
        shutil.copyfile(f, a.out/'eval'/f.name)
    with tempfile.TemporaryDirectory() as tmp:                    # from outside: the folder alone, a fresh interpreter
        np.savez(Path(tmp)/'packets.npz', **plants)
        subprocess.run((sys.executable, '-I', '-c', CHECK, str(a.out.resolve()), str(Path(tmp)/'packets.npz'), str(Path(tmp)/'moves.npz')),
                       check=True, cwd=tmp)
        got = np.load(Path(tmp)/'moves.npz')
        for k, x in ref.items():
            assert np.array_equal(x, got[k]) and np.abs(x).max() > 0, f'{k}: the released network does not give the moves of the checkpoint'
    for p in list(a.out.rglob('__pycache__')):
        shutil.rmtree(p, ignore_errors=True)
    print(json.dumps(dict(name=a.name, row=config['row'], commit=commit(), params=config['params'], checked=sorted(ref),
                          files={str(p.relative_to(a.out)): p.stat().st_size for p in sorted(a.out.rglob('*')) if p.is_file() and not p.name.startswith('.')})))


if __name__ == '__main__':
    main()
