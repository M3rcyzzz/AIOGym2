"""Unit tests for monitoring.colab_job: row*.pt sync filtering, chunk SSL retry/backoff, and rollover upload."""
import json
from pathlib import Path
import pytest

from monitoring import colab_job as cj


def test_wants_sync_skips_historical_row_snapshots_by_default():
    assert cj.wants_sync('run/last.pt')
    assert cj.wants_sync('run/best.pt')
    assert cj.wants_sync('run/sub-a/last.pt')
    assert cj.wants_sync('run/sub-a/best.pt')
    assert cj.wants_sync('run/metrics.jsonl')
    assert cj.wants_sync('run/run.json')
    assert cj.wants_sync('run/alive')
    assert cj.wants_sync('run/stalls.txt')
    assert cj.wants_sync('run/check1.json')
    assert cj.wants_sync('run/check1.json.pt')

    assert not cj.wants_sync('run/row5.pt')
    assert not cj.wants_sync('run/row720.pt')
    assert not cj.wants_sync('run/sub-a/row100.pt')

    assert cj.wants_sync('run/row5.pt', sync_rows=True)
    assert cj.wants_sync('run/sub-a/row100.pt', sync_rows=True)


def test_sync_filters_row_checkpoints_and_persists_seen_incrementally(tmp_path, monkeypatch):
    monkeypatch.setattr(cj, 'ROOT', tmp_path)
    d = tmp_path / 'sq-pure-2'
    (d / 'run').mkdir(parents=True)
    job = {'name': 'sq-pure-2', 'session': 'sq-pure-2-1'}
    vm_files = {
        'run/row5.pt': [2140000000, 100.0],
        'run/row10.pt': [2140000000, 105.0],
        'run/best.pt': [2140000000, 105.0],
        'run/last.pt': [2140000000, 110.0],
        'run/metrics.jsonl': [12000, 110.0],
        'run/run.json': [9000, 100.0],
        'run/alive': [51, 110.0],
        'run/stalls.txt': [0, 100.0],
    }

    pulled = []

    def fake_rexec(s, j, code, timeout=180, **vals):
        assert code is cj.STATUS
        return {'files': vm_files, 'running': True, 'exit': None, 'gpu': '10,96,90'}

    def fake_pull(s, j, rels, tar):
        pulled.append((list(rels), tar))
        return {r: vm_files[r] for r in rels if r in vm_files} | ({'job.log': [100, 110.0]} if 'job.log' in rels else {})

    monkeypatch.setattr(cj, 'rexec', fake_rexec)
    monkeypatch.setattr(cj, 'pull', fake_pull)

    st, got = cj.sync(job, 'sq-pure-2-1')
    assert st['running'] is True
    assert pulled == [
        (['run/best.pt'], False),
        (['run/last.pt'], False),
        (['run/alive', 'run/metrics.jsonl', 'run/run.json', 'run/stalls.txt', 'job.log'], True),
    ]
    assert 'run/row5.pt' not in got and 'run/row10.pt' not in got
    assert 'run/last.pt' in got and 'run/best.pt' in got
    seen = json.loads((d / 'synced.json').read_text())
    assert set(seen) == {'run/best.pt', 'run/last.pt', 'run/alive', 'run/metrics.jsonl', 'run/run.json', 'run/stalls.txt'}

    # Opt-in --sync-rows pulls only the previously skipped rowN.pt snapshots
    pulled.clear()
    _, got_rows = cj.sync(job, 'sq-pure-2-1', sync_rows=True)
    assert pulled == [
        (['run/row10.pt'], False),
        (['run/row5.pt'], False),
        (['job.log'], True),
    ]
    assert 'run/row5.pt' in got_rows and 'run/row10.pt' in got_rows


def test_sync_incremental_seen_survives_second_pt_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(cj, 'ROOT', tmp_path)
    d = tmp_path / 'sq-pure-2'
    (d / 'run').mkdir(parents=True)
    job = {'name': 'sq-pure-2', 'session': 'sq-pure-2-1'}
    vm_files = {
        'run/best.pt': [100, 10.0],
        'run/last.pt': [100, 11.0],
        'run/metrics.jsonl': [50, 11.0],
    }

    monkeypatch.setattr(cj, 'rexec', lambda *a, **kw: {'files': vm_files, 'running': True, 'exit': None, 'gpu': ''})

    def fake_pull(s, j, rels, tar):
        if rels == ['run/last.pt']:
            raise RuntimeError('transient failure on last.pt')
        return {r: vm_files[r] for r in rels if r in vm_files}

    monkeypatch.setattr(cj, 'pull', fake_pull)
    with pytest.raises(RuntimeError, match='last.pt'):
        cj.sync(job, 'sq-pure-2-1')

    # best.pt was already persisted to synced.json so the retry won't re-download it
    seen = json.loads((d / 'synced.json').read_text())
    assert seen == {'run/best.pt': [100, 10.0]}


def test_download_part_retries_ssl_eof_and_truncation_with_backoff(tmp_path, monkeypatch):
    part = tmp_path / 'part'
    sleeps = []
    calls = []

    def fake_colab(*args, **kw):
        calls.append((args, kw))
        n = len(calls)
        if n == 1:
            part.write_bytes(b'partial')
            raise RuntimeError(
                "colab download -s sq-pure-1-2: [colab] Download failed: "
                "SSLError(SSLEOFError(8, '[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol'))"
            )
        if n == 2:
            # Silent truncation: exit 0 but short file
            part.write_bytes(b'short')
            return None
        part.write_bytes(b'0123456789')
        return None

    monkeypatch.setattr(cj, 'colab', fake_colab)
    cj.download_part('sq-pure-1-2', '/content/aio/sq-pure-1/.xfer/f.025', part,
                     expected_size=10, tries=5, backoff=5., sleep=sleeps.append)
    assert len(calls) == 3
    assert all(kw.get('tries') == 1 for _, kw in calls)
    assert sleeps == [5.0, 10.0]
    assert part.read_bytes() == b'0123456789'


def test_download_part_fails_fast_on_non_transient_error(tmp_path, monkeypatch):
    part = tmp_path / 'part'
    sleeps = []
    calls = []

    def fake_colab(*args, **kw):
        calls.append(args)
        raise RuntimeError('colab download -s s1: 404 Not Found')

    monkeypatch.setattr(cj, 'colab', fake_colab)
    with pytest.raises(RuntimeError, match='404 Not Found'):
        cj.download_part('s1', '/content/aio/x/.xfer/f.000', part, expected_size=10, tries=5, backoff=5., sleep=sleeps.append)
    assert len(calls) == 2
    assert sleeps == [5.0]
    assert not part.exists()


def test_pull_recovers_single_dropped_chunk_without_losing_prior_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(cj, 'ROOT', tmp_path)
    monkeypatch.setattr(cj, 'PART', 4)
    d = tmp_path / 'sq-pure-2'
    (d / 'run').mkdir(parents=True)
    job = {'name': 'sq-pure-2'}
    chunks = {'f.000': b'ABCD', 'f.001': b'EFGH', 'f.002': b'IJ'}
    f001_attempts = 0

    monkeypatch.setattr(
        cj, 'rexec',
        lambda *a, **kw: {'files': {'run/last.pt': [10, 1234.0]}, 'size': 10, 'parts': ['f.000', 'f.001', 'f.002']},
    )

    def fake_colab(*args, **kw):
        nonlocal f001_attempts
        assert args[0] == 'download'
        name = Path(args[3]).name
        dst = Path(args[4])
        if name == 'f.001' and f001_attempts == 0:
            f001_attempts += 1
            raise RuntimeError('SSLError: [SSL: UNEXPECTED_EOF_WHILE_READING]')
        dst.write_bytes(chunks[name])

    monkeypatch.setattr(cj, 'colab', fake_colab)
    monkeypatch.setattr(cj.time, 'sleep', lambda _: None)

    got = cj.pull('sq-pure-2-1', job, ['run/last.pt'], tar=False)
    assert got == {'run/last.pt': [10, 1234.0]}
    assert (d / 'run' / 'last.pt').read_bytes() == b'ABCDEFGHIJ'
    assert f001_attempts == 1


def test_launch_uploads_large_metrics_jsonl_and_last_pt_not_row_snapshots(tmp_path, monkeypatch):
    monkeypatch.setattr(cj, 'ROOT', tmp_path)
    monkeypatch.setattr(cj, 'SMALL', 100)
    d = tmp_path / 'sq-pure-2'
    (d / 'in').mkdir(parents=True)
    (d / 'run').mkdir(parents=True)
    (d / 'src.tgz').write_bytes(b'src')
    (d / 'in' / 'last.pt').write_bytes(b'init-ckpt')
    (d / 'run' / 'last.pt').write_bytes(b'resumed-ckpt')
    (d / 'run' / 'best.pt').write_bytes(b'best-ckpt')
    (d / 'run' / 'row5.pt').write_bytes(b'row5-ckpt')
    (d / 'run' / 'metrics.jsonl').write_bytes(b'x' * 500)   # > SMALL
    (d / 'run' / 'run.json').write_bytes(b'{}')
    job = {
        'name': 'sq-pure-2', 'ref': 'main', 'commit': 'abcdef123456',
        'gpu': 'G4', 'high_mem': False, 'pip': [], 'cmd': ['python', '-m', 'aio.train'],
        'pack': None, 'threads': None, 'mps': False, 'every': 600, 'max_hours': 23.0,
        'starts': [], 'made': 0.0,
    }
    uploaded = []
    monkeypatch.setattr(cj, 'put', lambda s, j, src, rel: uploaded.append(rel))
    monkeypatch.setattr(cj, 'rexec', lambda s, j, code, **kw: {'files': {'run/last.pt': [12, 1.0], 'run/metrics.jsonl': [500, 1.0], 'run/run.json': [2, 1.0]}} if code is cj.STATUS else 0)

    cj.launch(job, vm=('sq-pure-2-2', 'G4'))
    assert 'in/last.pt' in uploaded
    assert 'run/last.pt' in uploaded
    assert 'run/metrics.jsonl' in uploaded
    assert 'run/run.json' in uploaded
    assert 'run/row5.pt' not in uploaded
    assert 'run/best.pt' not in uploaded


def test_tunnel_job_skips_last_and_eval_by_default_and_allows_opt_in(tmp_path, monkeypatch):
    monkeypatch.setattr(cj, 'ROOT', tmp_path)
    d = tmp_path / 'sq-diloco'
    (d / 'run').mkdir(parents=True)
    vm_files = {
        'run/last.pt': [1_580_000_000, 100.0],
        'run/eval/row25.pt': [262_000_000, 100.0],
        'run/row10.pt': [1_580_000_000, 100.0],
        'run/metrics.jsonl': [4096, 100.0],
        'run/run.json': [512, 100.0],
    }
    pulled = []
    monkeypatch.setattr(cj, 'rexec', lambda *a, **kw: {'files': vm_files, 'running': True, 'exit': None, 'gpu': ''})
    monkeypatch.setattr(cj, 'pull', lambda s, j, rels, tar: (pulled.append((list(rels), tar)) or {r: vm_files[r] for r in rels if r in vm_files}))

    # DiLoCo (--tunnel) job skips both last.pt and eval/row*.pt by default
    tunnel_job = {'name': 'sq-diloco', 'session': 'sq-diloco-1', 'tunnel': 8770}
    assert cj.job_sync_last(tunnel_job) is False
    assert cj.job_sync_eval(tunnel_job) is False
    _, got = cj.sync(tunnel_job, 'sq-diloco-1')
    assert pulled == [(['run/metrics.jsonl', 'run/run.json', 'job.log'], True)]
    assert 'run/last.pt' not in got
    assert 'run/eval/row25.pt' not in got
    assert 'run/metrics.jsonl' in got

    # Explicit opt-in restores eval/row*.pt and last.pt sync
    pulled.clear()
    opt_in_job = dict(tunnel_job, sync_last=True, sync_eval=True)
    assert cj.job_sync_last(opt_in_job) is True
    assert cj.job_sync_eval(opt_in_job) is True
    _, got2 = cj.sync(opt_in_job, 'sq-diloco-1')
    assert 'run/eval/row25.pt' in got2
    assert 'run/last.pt' in got2


def test_ssh_xfer_pull_streaming_and_fallback_to_contents_api(tmp_path, monkeypatch):
    import sys, zipfile
    monkeypatch.setattr(cj, 'ROOT', tmp_path)
    monkeypatch.setattr(cj, 'SMALL', 4)
    monkeypatch.setattr(cj, 'PART', 8)
    d = tmp_path / 'sq-ssh'
    (d / 'run').mkdir(parents=True)

    # Create a real valid zip (.pt) file on local disk to simulate VM staged file
    src_pt = tmp_path / 'remote_staged.pt'
    with zipfile.ZipFile(src_pt, 'w', compression=zipfile.ZIP_STORED) as zf:
        zf.writestr('data.pkl', b'payload-' * 200)
    raw_bytes = src_pt.read_bytes()

    # Stub _ssh_cmd to execute the remote python3 -c command locally via `sh -c`
    monkeypatch.setattr(cj, '_ssh_cmd', lambda sess: ['sh', '-c'])

    # 1. Direct pull_via_ssh + put_via_ssh round-trip with real zlib(1) streaming
    out_pt = tmp_path / 'pulled.pt'
    cj.pull_via_ssh('s1', str(src_pt), out_pt, expected_size=len(raw_bytes), is_pt=True)
    assert out_pt.read_bytes() == raw_bytes

    uploaded_pt = tmp_path / 'uploaded.pt'
    cj.put_via_ssh('s1', out_pt, str(uploaded_pt), expected_size=len(raw_bytes))
    assert uploaded_pt.read_bytes() == raw_bytes

    # 2. pull() with ssh_xfer=True stages with SPLIT=False and falls back to chunked download if SSH raises
    stage_splits = []
    job = {'name': 'sq-ssh', 'ssh_xfer': True}

    def fake_rexec(s, j, code, timeout=300, **vals):
        stage_splits.append(vals.get('SPLIT'))
        if vals.get('SPLIT'):
            return {'files': {'run/last.pt': [10, 123.0]}, 'size': 10, 'parts': ['f.000', 'f.001']}
        return {'files': {'run/last.pt': [10, 123.0]}, 'size': 10, 'parts': ['f']}

    monkeypatch.setattr(cj, 'rexec', fake_rexec)
    monkeypatch.setattr(cj, 'pull_via_ssh', lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('429 ssh limit')))
    chunks = {'f.000': b'01234567', 'f.001': b'89'}
    monkeypatch.setattr(cj, 'colab', lambda *a, **kw: Path(a[4]).write_bytes(chunks[Path(a[3]).name]))

    got = cj.pull('s1', job, ['run/last.pt'], tar=False)
    assert got == {'run/last.pt': [10, 123.0]}
    assert stage_splits == [False, True]
    assert (d / 'run' / 'last.pt').read_bytes() == b'0123456789'


@pytest.mark.parametrize('scenario', [
    'truncate_during_launch',
    'truncate_after_launch',
    'truncate_after_first_sync',
    'same_length_rewrite_during_launch',
    'same_length_rewrite_after_first_sync_hashed',
])
def test_issue_505_resume_log_truncation_and_same_length_rewrite(tmp_path, monkeypatch, scenario):
    """Offline reproduction of all #505 resume sync timings without Colab or weights:
    - truncation before/during LAUNCH (previously stale across 3 syncs)
    - truncation after launch / after first sync
    - same-length rewrite with identical mtime during launch and after first sync (via STATUS hash)
    - zero subsequent evals after resume
    Also verifies heavy .pt weights are NOT re-downloaded and sync_attempt.json confirms cleanly.
    """
    import hashlib, os, shutil
    from aio.m4.train import _truncate_jsonl

    client_root = tmp_path / 'client'
    src = tmp_path / 'source'
    monkeypatch.setattr(cj, 'ROOT', client_root)
    job = {
        'name': 'demo', 'ref': 'main', 'commit': 'abcdef123456', 'gpu': 'CPU', 'high_mem': False,
        'pip': [], 'cmd': ['python', '-m', 'aio.m4.train', '--resume'], 'pack': None, 'threads': None,
        'mps': False, 'every': 600, 'max_hours': 23.0, 'starts': [], 'made': 0.0,
    }
    d = client_root / job['name']
    for p in (d / 'in', d / 'run', src / 'run'):
        p.mkdir(parents=True)
    rel = 'run/eval_history.jsonl'
    (d / 'run' / 'last.pt').write_bytes(b'ckpt-bytes')
    (d / rel).write_text('{"step": 3}\n{"step": 6}\n', encoding='utf-8')
    (d / 'src.tgz').write_bytes(b'src')

    use_hash = scenario == 'same_length_rewrite_after_first_sync_hashed'

    def meta(p: Path, r: str):
        st = p.stat()
        if use_hash and not r.endswith('.pt'):
            return [st.st_size, st.st_mtime, hashlib.sha256(p.read_bytes()).hexdigest()[:16]]
        return [st.st_size, st.st_mtime]

    pulled_history = []
    fixed_mtime = 1_797_800_000.0

    def rewrite_same_len(p: Path):
        p.write_text('{"step": 3}\n{"step": 5}\n', encoding='utf-8')
        os.utime(p, (fixed_mtime, fixed_mtime))

    def fake_rexec(s, j, cmd, **kw):
        if 'DIRS' in kw:
            return 0
        if cmd == cj.LAUNCH:
            if scenario == 'truncate_during_launch':
                _truncate_jsonl(src / rel, 3)
            elif scenario == 'same_length_rewrite_during_launch':
                os.utime(src / rel, (fixed_mtime, fixed_mtime))
                rewrite_same_len(src / rel)
            return 1
        if cmd == cj.STATUS:
            return {'files': {'run/' + p.name: meta(p, 'run/' + p.name) for p in (src / 'run').iterdir()}}
        raise AssertionError(f'unexpected rexec: {cmd[:40]}')

    def fake_put(s, j, local_p, remote_rel):
        dst = src / remote_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_p, dst)
        if remote_rel == rel:
            os.utime(dst, (fixed_mtime, fixed_mtime))

    def fake_pull(s, j, rs, tar):
        pulled_history.append(list(rs))
        out = {}
        for r in rs:
            sp = src / r
            if sp.is_file():
                dp = d / r
                dp.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(sp, dp)
                out[r] = meta(sp, r)
        return out

    monkeypatch.setattr(cj, 'rexec', fake_rexec)
    monkeypatch.setattr(cj, 'put', fake_put)
    monkeypatch.setattr(cj, 'pull', fake_pull)
    monkeypatch.setattr(cj, 'say', lambda *a, **kw: None)

    cj.launch(job, vm=('offline', 'CPU'))

    # Before first sync: attempt is pending confirmation for mutable logs, while last.pt is already stamped in seen.
    sa_before = cj.load_sync_attempt(d)
    assert sa_before is not None and sa_before['confirmed'] is False
    assert rel in sa_before['pending_logs']
    seen_before = json.loads((d / 'synced.json').read_text(encoding='utf-8'))
    assert 'run/last.pt' in seen_before
    assert rel not in seen_before

    if scenario == 'truncate_after_launch':
        _truncate_jsonl(src / rel, 3)

    # First sync confirms the attempt; heavy last.pt must NOT be re-downloaded.
    cj.sync(job, 'offline')
    assert all('run/last.pt' not in batch for batch in pulled_history)

    if scenario == 'truncate_after_first_sync':
        _truncate_jsonl(src / rel, 3)
    elif scenario == 'same_length_rewrite_after_first_sync_hashed':
        rewrite_same_len(src / rel)

    # Two more syncs with no subsequent evaluations produced.
    cj.sync(job, 'offline')
    cj.sync(job, 'offline')

    client_steps = [json.loads(ln)['step'] for ln in (d / rel).read_text(encoding='utf-8').splitlines()]
    source_steps = [json.loads(ln)['step'] for ln in (src / rel).read_text(encoding='utf-8').splitlines()]
    assert client_steps == source_steps
    assert (d / rel).read_bytes() == (src / rel).read_bytes()
    if 'same_length_rewrite' in scenario:
        assert client_steps == [3, 5]
    else:
        assert client_steps == [3]

    seen_after = json.loads((d / 'synced.json').read_text(encoding='utf-8'))
    assert seen_after[rel] == meta(src / rel, rel)
    sa_after = cj.load_sync_attempt(d)
    assert sa_after is not None and sa_after['confirmed'] is True
    assert sa_after['last_confirmed_attempt'] == 1
    assert all('run/last.pt' not in batch for batch in pulled_history)


def test_new_vm_fast_grabber_and_legacy_fallback(tmp_path, monkeypatch):
    """new_vm() uses monitoring/grab_g4.py by default and honors legacy_grab fallback."""
    monkeypatch.setattr(cj, 'ROOT', tmp_path)
    (tmp_path / 'g4job').mkdir(parents=True)
    job = {'name': 'g4job', 'gpu': 'G4', 'high_mem': False, 'starts': [], 'grab_workers': 4, 'grab_interval': 0.25}

    seen_cmds = []

    def fake_run(cmd, env=None, timeout=None):
        seen_cmds.append(list(cmd))
        out_p = Path(cmd[cmd.index('--out') + 1])
        out_p.write_text(json.dumps({'ok': True, 'session': 'g4job-1', 'gpu': 'G4', 'endpoint': 'gpu-g4-s-test'}), encoding='utf-8')
        return cj.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(cj, 'proxy_env', lambda: dict(cj.os.environ))
    monkeypatch.setattr(cj.subprocess, 'run', fake_run)
    sess, gpu = cj.new_vm(job, limit=60)
    assert (sess, gpu) == ('g4job-1', 'G4')
    assert seen_cmds and seen_cmds[0][1].endswith('grab_g4.py')
    assert '--workers' in seen_cmds[0] and seen_cmds[0][seen_cmds[0].index('--workers') + 1] == '4'
    assert '--interval' in seen_cmds[0] and seen_cmds[0][seen_cmds[0].index('--interval') + 1] == '0.25'

    # Legacy fallback path still works when legacy_grab=True
    job_legacy = {'name': 'g4job', 'gpu': 'G4', 'high_mem': False, 'starts': [], 'legacy_grab': True}
    colab_calls = []

    def fake_colab(*args, **kwargs):
        colab_calls.append(args)
        return cj.subprocess.CompletedProcess(['colab', *args], 0, '', '')

    monkeypatch.setattr(cj, 'colab', fake_colab)
    sess2, gpu2 = cj.new_vm(job_legacy, limit=60)
    assert (sess2, gpu2) == ('g4job-1', 'G4')
    assert colab_calls and colab_calls[0][:3] == ('new', '-s', 'g4job-1')


def test_pull_accepts_three_element_hashed_meta(tmp_path, monkeypatch):
    """pull() must unpack both 2-element [size, mtime] and 3-element [size, mtime, sha16] file metadata (#505)."""
    monkeypatch.setattr(cj, 'ROOT', tmp_path)
    (tmp_path / 'j3').mkdir(parents=True)
    payload = b'{"step": 1}\n'
    mtime = 1797800000.0

    def fake_rexec(s, job, code, timeout=300, **vals):
        return {'files': {'run/metrics.jsonl': [len(payload), mtime, 'deadbeef01234567']}, 'size': len(payload), 'parts': ['f']}

    def fake_download(s, remote_path, local_path, expected_size=None, **kw):
        Path(local_path).write_bytes(payload)

    monkeypatch.setattr(cj, 'rexec', fake_rexec)
    monkeypatch.setattr(cj, 'download_part', fake_download)
    got = cj.pull('sess', {'name': 'j3', 'ssh_xfer': False}, ['run/metrics.jsonl'], tar=False)
    assert got['run/metrics.jsonl'][0] == len(payload)
    assert (tmp_path / 'j3' / 'run' / 'metrics.jsonl').read_bytes() == payload



