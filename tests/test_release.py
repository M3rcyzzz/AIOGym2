"""release/: a checkpoint written as the one folder that is uploaded (export.py runs its own check: the folder
alone, in a fresh interpreter, gives the checkpoint's moves bit for bit), the folder before it overwritten,
and ModelScope's copy of it."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def run(*q, cwd):
    r = subprocess.run((sys.executable,)+tuple(map(str, q)), capture_output=True, text=True, cwd=cwd)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


def test_export_is_one_checkpoint_that_overwrites_the_one_before(tmp_path):
    pytest.importorskip('safetensors')
    from aio import net as N
    torch.manual_seed(0)
    net = N.AIO(law=True, slow=1e6).eval()
    torch.save(dict(model=dict(actor=net.actor.state_dict(), pairs=net.pairs.state_dict()), config=dict(unpaired=0.), iter=3, hours=.1),
               tmp_path/'last.pt')
    out, ms = tmp_path/'hf', tmp_path/'ms'
    (out/'older-weights').mkdir(parents=True)                     # a release from before, and the hub's own files
    (out/'older-weights'/'actor.safetensors').write_bytes(b'x')
    (out/'export.py').write_text('old')
    (out/'.gitattributes').write_text('kept')
    (tmp_path/'score.json').write_text('{}')
    said = json.loads(run(ROOT/'release/huggingface/export.py', '--ckpt', tmp_path/'last.pt', '--out', out, '--name', 'test',
                          '--eval', tmp_path/'score.json', cwd=tmp_path).splitlines()[-1])
    assert {p.name for p in out.iterdir()} == {'.gitattributes', 'model.safetensors', 'config.json', 'code', 'modeling_aio.py', 'eval',
                                               'README.md', 'README_zh.md', 'LICENSE'}
    assert not list(out.rglob('__pycache__'))
    assert {p.name for p in (out/'eval').iterdir()} == {'score.json'}
    c = json.loads((out/'config.json').read_text(encoding='utf-8'))      # what loading needs, no training settings
    assert set(c) == {'name', 'row', 'params', 'interface', 'probe', 'unpaired'} and (c['name'], c['row']) == ('test', 3)
    assert said['params'] == c['params']
    for f in (out/'code').rglob('*.py'):                          # no docstrings or comments, nothing of the trainer
        src = f.read_text(encoding='utf-8')
        assert '"""' not in src and '#' not in src and 'import law' not in src, f
    assert (out/'code'/Path(*c['interface'].split('.'))).with_suffix('.py').is_file()
    first = (out/'model.safetensors').read_bytes()               # the same bytes at the next export
    run(ROOT/'release/huggingface/export.py', '--ckpt', tmp_path/'last.pt', '--out', out, '--name', 'test', cwd=tmp_path)
    assert (out/'model.safetensors').read_bytes() == first and not (out/'eval').exists()
    back = N.released(out)                                        # the same network, read here from the folder
    for k, v in net.state_dict().items():
        assert torch.equal(v, back.state_dict()[k]), k
    packet = np.zeros(sys.modules[N.shape_of.__module__].SIZE, np.float32)
    assert np.array_equal(N.Controller(net).step(packet), N.Controller(back).step(packet))
    run(ROOT/'release/modelscope/build.py', '--hf', out, '--out', ms, '--ms-repo', 'OWNER/AIO1', cwd=tmp_path)
    assert {p.name for p in ms.iterdir()} == {'model.safetensors', 'config.json', 'code', 'modeling_aio.py', 'README.md', 'README_en.md', 'LICENSE'}
    assert (ms/'model.safetensors').read_bytes() == (out/'model.safetensors').read_bytes()


def test_export_seqaio_v2_round_trips_bit_for_bit(tmp_path):
    pytest.importorskip('safetensors')
    from aio import seqnet as SQ
    torch.manual_seed(0)
    net = SQ.SeqAIO('d32,l2,h4,m8,g2,q1,u1,f1,e8', w=32).eval()
    with torch.no_grad():
        net.actor.act[-1].weight.normal_(0, .1)
        net.actor.mem_fb.weight.normal_(0, .05)
        for lay in net.actor.layers:
            lay.edge_bias.weight.normal_(0, .1)
    torch.save(dict(model=dict(actor=net.actor.state_dict(), pairs=net.pairs.state_dict()), config=dict(unpaired=0.25), iter=40, hours=1.75),
               tmp_path/'seq_best.pt')
    out, ms = tmp_path/'hf', tmp_path/'ms'
    run(ROOT/'release/huggingface/export.py', '--ckpt', tmp_path/'seq_best.pt', '--out', out, '--name', 'aio1-seq-v2', cwd=tmp_path)
    assert (out/'code/aio/seqnet.py').is_file()
    run(ROOT/'release/modelscope/build.py', '--hf', out, '--out', ms, '--ms-repo', 'M3rcyzzz/AIO1', cwd=tmp_path)
    assert 'Mirror of Hugging Face' in (ms/'README_en.md').read_text(encoding='utf-8')
    assert 'ModelScope 下载' in (ms/'README.md').read_text(encoding='utf-8')


def test_export_seqaio_v3_rel_round_trips_bit_for_bit(tmp_path):
    pytest.importorskip('safetensors')
    from aio import seqnet as SQ
    torch.manual_seed(1)
    net = SQ.SeqAIO('d32,l2,h4,m8,g2,q1,u1,f1,r1', w=32).eval()
    with torch.no_grad():
        net.actor.act[-1].weight.normal_(0, .1)
        net.actor.mem_fb.weight.normal_(0, .05)
        net.actor.rel_mv_out.weight.normal_(0, .05)
        net.actor.rel_cv_out.weight.normal_(0, .05)
        for lay in net.actor.layers:
            lay.rel_bias.weight.normal_(0, .1)
            lay.rel_lag_bias.weight.normal_(0, .05)
    torch.save(dict(model=dict(actor=net.actor.state_dict(), pairs=net.pairs.state_dict()), config=dict(unpaired=0.25), iter=1, hours=0.1),
               tmp_path/'seq_v3.pt')
    out = tmp_path/'hf_v3'
    run(ROOT/'release/huggingface/export.py', '--ckpt', tmp_path/'seq_v3.pt', '--out', out, '--name', 'aio1-seq-v3', cwd=tmp_path)
    assert (out/'code/aio/seqnet.py').is_file()


def test_export_seqaio_v4_r2_round_trips_bit_for_bit(tmp_path):
    pytest.importorskip('safetensors')
    from aio import seqnet as SQ
    torch.manual_seed(2)
    net = SQ.SeqAIO('d32,l2,h4,m8,g2,q1,u1,f1,r2', w=32).eval()
    with torch.no_grad():
        net.actor.act[-1].weight.normal_(0, .1)
        net.actor.act_gate.weight.normal_(0, .05)
        net.actor.rel_pipe_in.weight.normal_(0, .05)
        net.actor.mem_fb.weight.normal_(0, .05)
        net.actor.rel_mv_out.weight.normal_(0, .05)
        net.actor.rel_cv_out.weight.normal_(0, .05)
        for lay in net.actor.layers:
            lay.rel_bias.weight.normal_(0, .1)
            lay.rel_lag_bias.weight.normal_(0, .05)
    torch.save(dict(model=dict(actor=net.actor.state_dict(), pairs=net.pairs.state_dict()), config=dict(unpaired=0.25), iter=1, hours=0.1),
               tmp_path/'seq_v4.pt')
    out = tmp_path/'hf_v4'
    run(ROOT/'release/huggingface/export.py', '--ckpt', tmp_path/'seq_v4.pt', '--out', out, '--name', 'aio1-seq-v4', cwd=tmp_path)
    assert (out/'code/aio/seqnet.py').is_file()


def test_export_aio_m2_round_trips_bit_for_bit(tmp_path):
    pytest.importorskip('safetensors')
    from aio.m2_net import AIOM2Net, save_aio_m2_ckpt
    torch.manual_seed(7)
    net = AIOM2Net(d=32, n_layers=4, n_heads=4, d_pair=16, n_plan_iters=2, window=32, lags=(1, 2, 4, 8), max_lag=8).eval()
    ema = AIOM2Net(d=32, n_layers=4, n_heads=4, d_pair=16, n_plan_iters=2, window=32, lags=(1, 2, 4, 8), max_lag=8).eval()
    with torch.no_grad():
        ema.planner.mu_init[-1].weight.normal_(0.0, 0.1)
        ema.planner.delta_mu[-1][-1].weight.normal_(0.0, 0.08)
    ck_path = tmp_path/'m2_best.pt'
    save_aio_m2_ckpt(str(ck_path), net, policy_ema=ema, meta=dict(iter=1080))
    out, ms = tmp_path/'hf_m2', tmp_path/'ms_m2'
    said = json.loads(run(ROOT/'release/huggingface/export.py', '--ckpt', ck_path, '--out', out, '--name', 'AIO M.2.30M.OmniPlan', cwd=tmp_path).splitlines()[-1])
    assert said['arch'] == 'aio_m2_omniplan' and said['weights'] == 'policy_ema' and said['row'] == 1080
    assert (out/'code/aio/m2_net.py').is_file()
    for f in (out/'code').rglob('*.py'):
        src = f.read_text(encoding='utf-8')
        assert '"""' not in src and '#' not in src and 'hflash' not in src and 'AuxWorldHeads' not in src, f
    # Verify README usage snippet (M.encode + M.Controller + step) AND #259 unit/age contract in isolated -I interpreter
    smoke = f"""
import sys
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, {str(out)!r})
import modeling_aio as M
net = M.load(device='cpu')
ctl = M.Controller(net)
y = np.array([0.48, 0.53])
sp = np.array([0.5, 0.5])
u = np.array([0.5])
du = np.array([0.05])
pkt = M.encode(
    values=y, previous=y, target=sp, last_target=sp, scale=np.ones(2),
    lower=sp - 0.2, upper=sp + 0.2, tracking=np.ones(2), command=u, last_command=u,
    u_low=np.zeros(1), u_high=np.ones(1), slew=du, pairing=[0], dt=60.0, sign=[1],
)
mv = ctl.step(pkt)
assert mv.shape == (1,) and np.isfinite(mv).all()

def _run_case(d, units_ctl=None, **age_kw):
    v = M.encode(
        values=[0.875, -0.625], previous=[0.875, -0.625], target=0.0, last_target=0.0,
        scale=1.0, lower=-2.0, upper=2.0, tracking=1.0, command=[0.0, 0.0], last_command=[0.0, 0.0],
        u_low=-d, u_high=d, slew=d / 8.0, pairing=[0, 1], dt=8.0, sign=[1, -1], **age_kw,
    )
    c = M.Controller(net)
    if units_ctl is not None:
        c.reset(SimpleNamespace(units=units_ctl))
    return c.step(v)

r_def1, r_def2 = _run_case(1.0, age=[2.0, 0.0]), _run_case(2.0, age=[2.0, 0.0])
r_phy1, r_phy2 = _run_case(1.0, 'physical', age=[2.0, 0.0]), _run_case(2.0, 'physical', age=[2.0, 0.0])
r_sec = _run_case(1.0, age_seconds=[2.0, 0.0])
assert np.array_equal(r_def1, r_def2)
assert np.array_equal(r_def1, r_phy1) and np.array_equal(r_phy1, r_phy2)
assert np.array_equal(r_def1, r_sec)
r_nrm1, r_nrm2 = _run_case(1.0, 'normalized', age=[2.0, 0.0]), _run_case(2.0, 'normalized', age=[2.0, 0.0])
r_stp = _run_case(1.0, age_steps=[2.0, 0.0])
assert np.array_equal(r_nrm1, r_nrm2)
assert np.array_equal(r_nrm1, r_stp)
"""
    subprocess.run((sys.executable, '-I', '-c', smoke), check=True, cwd=tmp_path)
    run(ROOT/'release/modelscope/build.py', '--hf', out, '--out', ms, '--ms-repo', 'M3rcyzzz/AIO1', cwd=tmp_path)
    assert (ms/'model.safetensors').read_bytes() == (out/'model.safetensors').read_bytes()
    assert 'Mirror of Hugging Face' in (ms/'README_en.md').read_text(encoding='utf-8')
    assert 'ModelScope 下载' in (ms/'README.md').read_text(encoding='utf-8')


def test_export_py310_syntax_and_inference_mode_parity(tmp_path):
    """Issue #202: every exported .py file must parse under Python 3.10/3.11 grammar and match bit-for-bit
    across default, torch.no_grad(), and torch.inference_mode() in an isolated out-of-repo interpreter."""
    import ast
    pytest.importorskip('safetensors')
    from aio import seqnet as SQ
    torch.manual_seed(7)
    net = SQ.SeqAIO('d32,l2,h4,m8,g2,q1,u1,f1,r2', w=32).eval()
    with torch.no_grad():
        net.actor.act[-1].weight.normal_(0, .1)
    torch.save(dict(model=dict(actor=net.actor.state_dict(), pairs=net.pairs.state_dict()), config=dict(unpaired=0.25), iter=1, hours=0.1),
               tmp_path/'seq_im.pt')
    out = tmp_path/'hf_im'
    run(ROOT/'release/huggingface/export.py', '--ckpt', tmp_path/'seq_im.pt', '--out', out, '--name', 'aio1-seq-im', cwd=tmp_path)
    py_files = sorted(out.rglob('*.py'))
    assert any(p.name == 'seqnet.py' for p in py_files)
    for pyf in py_files:
        src = pyf.read_text(encoding='utf-8')
        ast.parse(src, filename=str(pyf), feature_version=(3, 10))
        ast.parse(src, filename=str(pyf), feature_version=(3, 11))
    probe = '''
import sys, numpy as np, torch
sys.path.insert(0, sys.argv[1])
import modeling_aio as M
net = M.load(device='cpu')
pkt = M.encode(
    values=np.array([0.4, 0.6], np.float32), previous=np.array([0.39, 0.61], np.float32),
    target=np.array([0.5, 0.5], np.float32), last_target=np.array([0.5, 0.5], np.float32),
    scale=np.ones(2, np.float32), lower=np.zeros(2, np.float32), upper=np.ones(2, np.float32),
    tracking=np.ones(2, np.float32), command=np.array([0.5], np.float32), last_command=np.array([0.5], np.float32),
    u_low=np.zeros(1, np.float32), u_high=np.ones(1, np.float32), slew=np.array([0.05], np.float32),
    pairing=[0], dt=60.0, sign=[1],
)
c0, c1, c2 = M.Controller(net), M.Controller(net), M.Controller(net)
m0 = c0.step(pkt)
with torch.no_grad():
    m1 = c1.step(pkt)
with torch.inference_mode():
    m2 = c2.step(pkt)
assert np.array_equal(m0, m1) and np.array_equal(m0, m2)
'''
    r = subprocess.run((sys.executable, '-I', '-c', probe, str(out.resolve())), capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
