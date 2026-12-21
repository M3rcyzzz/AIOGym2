"""Long jobs on Colab, driven from the Mac with the `colab` CLI. Standard library only.

  python3 -m monitoring.colab_job start NAME --ref BRANCH [--gpu G4,A100] [--put FILE]... -- \\
      python -m aio.train --out {run} --init {in}/FILE ... --resume
  python3 -m monitoring.colab_job status NAME
  python3 -m monitoring.colab_job stop NAME

start: a VM (--gpu: tried in the order given), the tree of --ref (git archive from here: no Git credentials
are needed on the VM), the --put files and, when the Mac has some of the run, its last.pt and small files; then the
command in the background there (setsid: apart from the kernel and from the Mac). {run} in it is the run's folder on the
VM, {in} the folder of the --put files. Then the watcher, in the background here (it keeps the Mac awake): every --every
seconds the run's new and changed files come back to ~/colab-runs/NAME/run; a VM that is gone, or older than
--max-hours, is replaced by a new one that goes on from the last last.pt that came back (aio.train --resume: with no
last.pt it starts from nothing, so one command serves every VM); when the command has ended its files come back and the
VM is stopped.
"""
import _codecs, argparse, collections, contextlib, fcntl, hashlib, inspect, json, os, pickle, re, shlex, shutil, subprocess, sys, tarfile, tempfile, threading, time, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('AIO_COLAB_ROOT', Path.home()/'colab-runs'))
VM = '/content/aio'
MARK = '@@aio@@'
PART = 40 << 20             # a request to the VM's contents API carries up to ~100 MB of base64: bigger files go in parts
SMALL = 1 << 20             # besides last.pt and metrics.jsonl, the run's files up to this size go to a new VM
UPLOADS = 4                 # parts sent at once: one stream from the Mac is slow
DOWNLOADS = UPLOADS         # parts pulled at once in pull(): matches put()
LAST_EVERY = 7200           # default seconds between heavy last.pt syncs (2 h for standalone jobs; disabled by default in --tunnel DiLoCo mode)
POLL = 120                  # seconds between the watcher's looks at whether the command has ended
AHEAD = 3                   # hours before a VM is too old (--max-hours) from which the next one is asked for, while it runs on
PIP = ['numpy>=2', 'scipy']  # Colab runtime packages (torch is the VM’s own)
ROW_CKPT = re.compile(r'^row\d+\.pt$')   # bulk historical snapshots from --save-every; skipped by sync unless --sync-rows
CKPT_BUNDLE_NAMES = ('replay_state.pt', 'replay_state.prev.pt', 'last.prev.pt', 'last.pt')
COMMITTED_MANIFEST_NAME = 'committed_gen.json'
_PULL_ROOT_OVERRIDE = None
TRANSIENT = (
    'SSLError', 'SSLEOFError', 'UNEXPECTED_EOF_WHILE_READING', 'EOF occurred in violation of protocol',
    'ConnectionError', 'ConnectionResetError', 'RemoteDisconnected', 'ChunkedEncodingError',
    'ProtocolError', 'ReadTimeout', 'ConnectTimeout', 'ProxyError', 'Max retries exceeded',
    'no answer in', 'token refresh failed', 'Bad Gateway', 'Service Unavailable', 'Gateway Timeout',
    '502', '503', '504',
)

RUNNER = r'''
import fcntl, json, os, subprocess, sys, threading, time
J = sys.argv[1]
held = open(J+'/runner.lock', 'w')
try:
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError:
    sys.exit('another runner has the job')
spec = json.load(open(J+'/job.json'))
subs = spec.get('pack') or [dict(name='', src='src', cmd=spec['cmd'])]   # a pack: its commands at once, run/NAME each
env = dict(os.environ, PYTHONUNBUFFERED='1')
if spec.get('threads'):
    env.update(OMP_NUM_THREADS=str(spec['threads']), MKL_NUM_THREADS=str(spec['threads']))
log, held_log = open(J+'/job.log', 'a', buffering=1, errors='replace'), threading.Lock()
def write(s):
    with held_log:
        log.write(time.strftime('%Y-%m-%dT%H:%M:%SZ ', time.gmtime())+s+'\n')
if spec.get('mps'):
    write('mps: %d' % subprocess.run(['nvidia-cuda-mps-control', '-d']).returncode)
codes, procs = {}, []
for s in subs:
    run, tag = J+'/run'+('/'+s['name'] if s['name'] else ''), ('[%s] ' % s['name'] if s['name'] else '')
    os.makedirs(run, exist_ok=True)
    cmd = [x.replace('{run}', run).replace('{in}', J+'/in') for x in s['cmd']]
    write(tag+'start '+json.dumps(cmd))
    try:
        p = subprocess.Popen(cmd, cwd=J+'/'+s['src'], env=dict(env, PYTHONPATH=J+'/'+s['src']), stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    except OSError as e:
        write(tag+'cannot start: %r' % e)
        codes[s['name']] = 127
        continue
    procs.append((s['name'], tag, p))
open(J+'/pid', 'w').write(' '.join(str(p.pid) for _, _, p in procs))
def pump(name, tag, p):
    for line in p.stdout:
        write(tag+line.rstrip('\n'))
    codes[name] = p.wait()
    write(tag+'exit %d' % codes[name])
threads = [threading.Thread(target=pump, args=x) for x in procs]
for t in threads:
    t.start()
for t in threads:
    t.join()
rc = next((c for c in codes.values() if c), 0)
json.dump(dict(code=rc, codes=codes, time=time.time()), open(J+'/exit', 'w'))
'''

STATUS = r'''
import hashlib, json, os, shutil, subprocess, time
def read(p):
    try:
        return open(p).read().strip()
    except OSError:
        return None
def meta(p, rel):
    st = os.stat(p)
    if (not rel.endswith('.pt')) and st.st_size <= 8 * 1024 * 1024:
        h = hashlib.sha256()
        with open(p, 'rb') as fp:
            for chunk in iter(lambda: fp.read(65536), b''):
                h.update(chunk)
        return [st.st_size, st.st_mtime, h.hexdigest()[:16]]
    return [st.st_size, st.st_mtime]
files = {}
for b, _, fs in os.walk(J+'/run'):
    for f in fs:
        p = os.path.join(b, f)
        rel = os.path.relpath(p, J)
        try:
            files[rel] = meta(p, rel)
        except OSError:
            continue
pids, ex = (read(J+'/pid') or '').split(), read(J+'/exit')
stats = [read('/proc/%s/stat' % p) for p in pids]
gpu = shutil.which('nvidia-smi')
gpu = subprocess.run([gpu, '--query-gpu=memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'],
                     capture_output=True, text=True).stdout.strip() if gpu else ''
print(MARK+json.dumps(dict(now=time.time(), files=files, exit=json.loads(ex) if ex else None, gpu=gpu,
                           running=any(s and s.rsplit(')', 1)[1].split()[0] not in 'ZX' for s in stats))))
'''

STAGE = r'''
import hashlib, json, os, shutil, subprocess, tarfile, time, zipfile
x = J+'/.xfer'
shutil.rmtree(x, ignore_errors=True)
os.makedirs(x)
def copy(r, dst, loose=False):
    """J/r to dst whole: nothing wrote it while it was copied, and a .pt (a zip) has its end -> meta, or None."""
    for _ in range(1 if loose else 40):
        a = os.stat(J+'/'+r)
        shutil.copyfile(J+'/'+r, dst)
        b = os.stat(J+'/'+r)
        if loose or ((a.st_size, a.st_mtime_ns) == (b.st_size, b.st_mtime_ns) and os.path.getsize(dst) == b.st_size
                     and (not r.endswith('.pt') or zipfile.is_zipfile(dst))):
            if (not r.endswith('.pt')) and r != 'job.log' and b.st_size <= 8 * 1024 * 1024:
                h = hashlib.sha256()
                with open(dst, 'rb') as fp:
                    for chunk in iter(lambda: fp.read(65536), b''):
                        h.update(chunk)
                return [b.st_size, b.st_mtime, h.hexdigest()[:16]]
            return [b.st_size, b.st_mtime]
        time.sleep(.5)
    return None
got = {}
if TAR:
    with tarfile.open(x+'/f', 'w:gz') as t:
        for r in RELS:
            v = os.path.exists(J+'/'+r) and copy(r, x+'/one', loose=r == 'job.log')
            if v:
                t.add(x+'/one', arcname=r)
                got[r] = v
else:
    v = copy(RELS[0], x+'/f')
    got = {RELS[0]: v} if v else {}
size, parts = os.path.getsize(x+'/f') if os.path.exists(x+'/f') else 0, ['f']
if got and SPLIT and size > PART:
    subprocess.run(['split', '-b', str(PART), '-d', '-a', '3', 'f', 'f.'], cwd=x, check=True)
    os.remove(x+'/f')
    parts = sorted(p for p in os.listdir(x) if p.startswith('f.'))
print(MARK+json.dumps(dict(files=got, size=size, parts=parts)))
'''

LAUNCH = r'''
import fcntl, os, subprocess, tarfile
busy = False
with open(J+'/runner.lock', 'a') as f:                  # a runner holds it while its command runs: not a second one
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(f, fcntl.LOCK_UN)
    except OSError:
        busy = True
if not busy:
    for src in SRCS:                                    # src.tgz -> src/, and a pack's src-COMMIT.tgz -> src-COMMIT/
        if not os.path.exists(J+'/'+src+'/.unpacked'):
            with tarfile.open(J+'/'+src+'.tgz') as t:
                try:
                    t.extractall(J+'/'+src, filter='data')
                except TypeError:
                    t.extractall(J+'/'+src)
            open(J+'/'+src+'/.unpacked', 'w').close()
    if PIPS and not os.path.exists(J+'/.pipped'):
        subprocess.run(['python3', '-m', 'pip', 'install', '-q', *PIPS], check=True)
        open(J+'/.pipped', 'w').close()
    open(J+'/runner.py', 'w').write(RUNNER)
    for f in ('exit', 'pid'):
        if os.path.exists(J+'/'+f):
            os.remove(J+'/'+f)
    subprocess.run(['bash', '-c', 'setsid nohup python3 "$0/runner.py" "$0" > /dev/null 2>&1 < /dev/null &', J], check=True)
print(MARK+str(int(busy)))
'''


def say(name, msg):
    line = time.strftime('%Y-%m-%d %H:%M:%S ')+msg
    print(line, flush=True)
    with open(ROOT/name/'watch.log', 'a') as f:
        f.write(line+'\n')


def load(name):
    return json.loads((ROOT/name/'job.json').read_text())


def save(job):
    p = ROOT/job['name']/'job.json'
    p.with_suffix('.tmp').write_text(json.dumps(job, indent=1))
    os.replace(p.with_suffix('.tmp'), p)


@contextlib.contextmanager
def lock(name):
    """One of start, a round of watch, sync, stop at a time on a job."""
    with open(ROOT/name/'.lock', 'w') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def proxy_env():
    """The environment for the `colab` CLI with the Mac's proxy as it is now (`scutil --proxy`), not as it was when a watcher
    started (11-24: the proxy app was changed, its port with it, and a watcher kept calling the old one for half an hour)."""
    e = dict(os.environ)
    if not shutil.which('scutil'):
        return e
    try:
        out = subprocess.run(['scutil', '--proxy'], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return e
    v = dict(re.findall(r'^\s*(\w+)\s*:\s*(\S+)\s*$', out, re.M))
    if v.get('HTTPSEnable') == '1' and v.get('HTTPSProxy') and v.get('HTTPSPort'):
        url = f'http://{v["HTTPSProxy"]}:{v["HTTPSPort"]}'
        for k in ('HTTPS_PROXY', 'HTTP_PROXY', 'https_proxy', 'http_proxy'):
            e[k] = url
    return e


def colab(*args, inp=None, timeout=900, tries=3):
    """The `colab` CLI; a failure is tried again (the network), then raised."""
    err = ''
    for i in range(tries):
        try:
            p = subprocess.run(['colab', *args], input=inp, stdin=None if inp is not None else subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=timeout, env=proxy_env())
            if p.returncode == 0:
                return p
            err = (p.stdout+p.stderr)[-1500:]
            if 'authorize colab-cli' in err:                    # the CLI asks for a login when one token refresh fails (the network);
                err = 'token refresh failed once (the network); the login is still there'   # the next call works
        except subprocess.TimeoutExpired:
            err = f'no answer in {timeout} s'
        if i+1 < tries:
            time.sleep(15*(i+1))
    raise RuntimeError(f'colab {" ".join(args[:3])}: {err}')


def rexec(s, job, code, timeout=180, **vals):
    """Python on the kernel of VM s, with J (the job's folder there), MARK and vals defined -> what it printed after MARK."""
    head = ''.join(f'{k} = {v!r}\n' for k, v in dict(J=f'{VM}/{job["name"]}', MARK=MARK, PART=PART, **vals).items())
    p = colab('exec', '-s', s, '--timeout', str(int(timeout)), inp=head+code, timeout=timeout+30, tries=2)
    got = [x[len(MARK):] for x in p.stdout.splitlines() if x.startswith(MARK)]
    if not got:
        raise RuntimeError(f'exec on {s}: no answer: {(p.stdout+p.stderr)[-1500:]}')
    return json.loads(got[-1])


def sessions():
    return set(re.findall(r'^\[([^\]]+)\] \S+ \|', colab('sessions', timeout=300).stdout, re.M))


@contextlib.contextmanager
def keepalive(s, job):
    """The kernel of VM s run a line every 4 min: uploads alone do not count as use, and Colab took back VMs being filled (11-21)."""
    stop = threading.Event()
    def beat():
        while not stop.wait(240):
            try:
                rexec(s, job, 'print(MARK+"0")', timeout=120)
            except Exception:
                pass
    t = threading.Thread(target=beat, daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()


def job_sync_last(job):
    """Whether periodic/rollover `last.pt` sync is enabled. Defaults to False in --tunnel (DiLoCo) mode where the
    local Mac Hub already persists `hub_last.pt` and workers pull fresh global weights via `GET /weights`."""
    if job.get('sync_last') is not None:
        return bool(job['sync_last'])
    return not bool(job.get('tunnel'))


def job_sync_eval(job):
    """Whether `eval/row*.pt` snapshots sync from the Colab VM. Defaults to False in --tunnel (DiLoCo) mode where
    the local Mac Hub already writes `eval/outer_r*.pt` directly for evaluation."""
    if job.get('sync_eval') is not None:
        return bool(job['sync_eval'])
    return not bool(job.get('tunnel'))


def _ssh_cmd(sess):
    """Base OpenSSH command to run a remote command over `colab ssh --proxy-mode`, or None if no SSH key exists."""
    priv, pub = _pick_ssh_identity()
    if not priv:
        return None
    colab_bin = shutil.which('colab') or 'colab'
    proxy_cmd = f'{colab_bin} ssh --proxy-mode -s {sess}' + (f' -i {pub}' if pub else '')
    return [
        'ssh', '-T', '-i', priv,
        '-o', 'BatchMode=yes',
        '-o', 'StrictHostKeyChecking=no',
        '-o', 'UserKnownHostsFile=/dev/null',
        '-o', 'ConnectTimeout=30',
        '-o', 'ServerAliveInterval=30',
        '-o', 'ServerAliveCountMax=3',
        '-o', f'ProxyCommand={proxy_cmd}',
        'root@colab',
    ]


def pull_via_ssh(s, remote_path, local_path, expected_size, is_pt=False, timeout=1800):
    """Stream a staged file over `colab ssh` with zlib(1) binary compression (avoids +33% Base64 JSON bloat)."""
    base = _ssh_cmd(s)
    if not base:
        raise RuntimeError('no ssh key available for ssh_xfer')
    py = (
        'import sys,zlib;'
        'c=zlib.compressobj(1);'
        'f=open(sys.argv[1],"rb");'
        'w=sys.stdout.buffer.write;'
        '[w(c.compress(b)) for b in iter(lambda:f.read(1<<20),b"")];'
        'w(c.flush());sys.stdout.buffer.flush();f.close()'
    )
    cmd = base + [f'python3 -c {shlex.quote(py)} {shlex.quote(remote_path)}']
    local_path = Path(local_path)
    if local_path.exists():
        local_path.unlink()
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=proxy_env())
    err_chunks = []

    def _drain_err():
        err_chunks.append(proc.stderr.read())

    et = threading.Thread(target=_drain_err, daemon=True)
    et.start()
    decomp = zlib.decompressobj()
    written = 0
    try:
        with open(local_path, 'wb') as out:
            while True:
                chunk = proc.stdout.read(1 << 20)
                if not chunk:
                    break
                dec = decomp.decompress(chunk)
                if dec:
                    out.write(dec)
                    written += len(dec)
            tail = decomp.flush()
            if tail:
                out.write(tail)
                written += len(tail)
        rc = proc.wait(timeout=min(60, timeout))
    except Exception:
        proc.kill()
        proc.wait()
        if local_path.exists():
            local_path.unlink()
        raise
    finally:
        et.join(timeout=5)
    if rc != 0:
        if local_path.exists():
            local_path.unlink()
        err = b''.join(err_chunks).decode('utf-8', errors='replace')[-500:]
        raise RuntimeError(f'ssh pull {remote_path} failed (rc={rc}): {err}')
    if expected_size is not None and written != expected_size:
        local_path.unlink(missing_ok=True)
        raise RuntimeError(f'ssh pull {remote_path} truncated ({written} of {expected_size} bytes)')
    if is_pt and not zipfile.is_zipfile(local_path):
        local_path.unlink(missing_ok=True)
        raise RuntimeError(f'ssh pull {remote_path} failed zip integrity check')


def put_via_ssh(s, local_path, remote_path, expected_size, timeout=1800):
    """Stream a local file to the VM over `colab ssh` with zlib(1) binary compression (avoids +33% Base64 JSON bloat)."""
    base = _ssh_cmd(s)
    if not base:
        raise RuntimeError('no ssh key available for ssh_xfer')
    py = (
        'import os,sys,zlib;'
        'p=sys.argv[1];t=p+".tmp";'
        'd=zlib.decompressobj();n=0;'
        'f=open(t,"wb");'
        'r=sys.stdin.buffer.read;'
        '[n:=n+f.write(d.decompress(b)) for b in iter(lambda:r(1<<20),b"")];'
        'n+=f.write(d.flush());f.close();'
        'os.replace(t,p);print(n)'
    )
    cmd = base + [f'python3 -c {shlex.quote(py)} {shlex.quote(remote_path)}']
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=proxy_env())
    out_chunks, err_chunks = [], []

    def _drain(stream, sink):
        sink.append(stream.read())

    ot = threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
    et = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
    ot.start()
    et.start()
    comp = zlib.compressobj(1)
    try:
        with open(local_path, 'rb') as inp:
            while True:
                chunk = inp.read(1 << 20)
                if not chunk:
                    break
                enc = comp.compress(chunk)
                if enc:
                    proc.stdin.write(enc)
            tail = comp.flush()
            if tail:
                proc.stdin.write(tail)
        proc.stdin.close()
        rc = proc.wait(timeout=timeout)
    except Exception:
        proc.kill()
        proc.wait()
        raise
    finally:
        ot.join(timeout=5)
        et.join(timeout=5)
    out = b''.join(out_chunks).decode('utf-8', errors='replace').strip()
    if rc != 0:
        err = b''.join(err_chunks).decode('utf-8', errors='replace')[-500:]
        raise RuntimeError(f'ssh put {remote_path} failed (rc={rc}): {err}')
    got = int(out.splitlines()[-1]) if out and out.splitlines()[-1].isdigit() else -1
    if got != expected_size:
        raise RuntimeError(f'ssh put {remote_path}: {got} bytes there, {expected_size} here')


def put(s, job, src, rel):
    """A local file to J/rel on the VM (compressed SSH stream when enabled for files > SMALL, else chunked contents API)."""
    dst, size = f'{VM}/{job["name"]}/{rel}', src.stat().st_size
    if job.get('ssh_xfer') and size > SMALL:
        try:
            with keepalive(s, job):
                put_via_ssh(s, src, dst, expected_size=size)
            return
        except Exception as e:
            say(job['name'], f'ssh put fallback for {rel}: {str(e)[-200:]}')
    if size <= PART:
        colab('upload', '-s', s, str(src), dst)
        return
    n = -(-size//PART)
    with tempfile.TemporaryDirectory() as d, keepalive(s, job):
        def one(i):
            p = Path(d)/f'p{i}'
            with open(src, 'rb') as f:
                f.seek(i*PART)
                p.write_bytes(f.read(PART))
            colab('upload', '-s', s, str(p), f'{dst}.{i:03d}')
            p.unlink()
        with ThreadPoolExecutor(UPLOADS) as ex:
            list(ex.map(one, range(n)))
    got = rexec(s, job, 'import os\nwith open(J+"/"+REL, "wb") as out:\n    for i in range(N):\n'
                '        p = J+"/"+REL+".%03d" % i\n        out.write(open(p, "rb").read())\n        os.remove(p)\n'
                'print(MARK+str(os.path.getsize(J+"/"+REL)))', REL=rel, N=n)
    if got != size:
        raise RuntimeError(f'{dst}: {got} bytes there, {size} here')


def wants_sync(rel, sync_rows=False, sync_last=True, sync_eval=True):
    """Whether a run file on the VM is pulled back to the Mac. Lightweight eval/row*.pt snapshots sync unless
    sync_eval=False (default in --tunnel DiLoCo mode where local Hub already writes eval/outer_r*.pt); bulk
    historical rowN.pt snapshots (2+ GB each) are skipped by default unless --sync-rows is set; heavy last.pt
    can be throttled via sync_last=False (default in --tunnel DiLoCo mode where Hub holds hub_last.pt)."""
    p = Path(rel)
    if p.suffix == '.tmp' or p.name.startswith('.') or p.name == COMMITTED_MANIFEST_NAME:
        return False
    if any(part.startswith('.') for part in p.parts):
        return False
    if p.parent.name == 'eval':
        return bool(sync_eval)
    if p.name in ('last.pt', 'last.prev.pt', 'actor.pt', 'replay_state.pt', 'replay_state.prev.pt') and not sync_last:
        return False
    if sync_rows:
        return True
    return not ROW_CKPT.match(p.name)


def is_transient(err):
    s = str(err)
    return any(tok in s for tok in TRANSIENT)


def download_part(s, remote_path, local_path, expected_size=None, tries=5, backoff=5., sleep=time.sleep):
    """Download one staged chunk from VM s, retrying transient SSL/network errors with exponential backoff."""
    local_path = Path(local_path)
    last_err = None
    for i in range(tries):
        if local_path.exists():
            local_path.unlink()
        try:
            colab('download', '-s', s, remote_path, str(local_path), tries=1)
            if not local_path.exists():
                raise RuntimeError(f'colab download -s {s}: {remote_path} missing after download')
            if expected_size is not None and local_path.stat().st_size != expected_size:
                got_sz = local_path.stat().st_size
                raise RuntimeError(f'colab download -s {s}: {remote_path} truncated ({got_sz} of {expected_size} bytes)')
            return
        except RuntimeError as e:
            last_err = e
            if local_path.exists():
                local_path.unlink()
            transient = is_transient(e) or 'truncated' in str(e) or 'missing after download' in str(e)
            if i + 1 >= tries or (not transient and i >= 1):
                raise
            sleep(backoff * (2 ** i))
    raise last_err


@contextlib.contextmanager
def _pull_into(dst_root):
    """Temporarily direct `pull()` output into an isolated staging root on the same filesystem (#309)."""
    global _PULL_ROOT_OVERRIDE
    prev = _PULL_ROOT_OVERRIDE
    _PULL_ROOT_OVERRIDE = Path(dst_root)
    try:
        yield
    finally:
        _PULL_ROOT_OVERRIDE = prev


def pull(s, job, rels, tar):
    """J/rels (each written by nobody for 5 s; job.log as it is) to the job's folder here -> {rel: [size, mtime] there}."""
    d = _PULL_ROOT_OVERRIDE if _PULL_ROOT_OVERRIDE is not None else (ROOT/job['name'])
    d.mkdir(parents=True, exist_ok=True)
    use_ssh = bool(job.get('ssh_xfer')) and (not tar) and len(rels) == 1
    st = rexec(s, job, STAGE, timeout=300, RELS=rels, TAR=tar, SPLIT=not use_ssh)
    if not st['files']:
        return {}
    parts = st['parts']
    with tempfile.TemporaryDirectory(dir=d) as td:
        whole = Path(td)/'whole'
        got_via_ssh = False
        if use_ssh and st['size'] > SMALL and parts == ['f']:
            try:
                with keepalive(s, job):
                    pull_via_ssh(s, f'{VM}/{job["name"]}/.xfer/f', whole, expected_size=st['size'],
                                 is_pt=rels[0].endswith('.pt'))
                got_via_ssh = True
            except Exception as e:
                say(job['name'], f'ssh pull fallback for {rels[0]}: {str(e)[-200:]}')
                if st['size'] > PART:
                    st = rexec(s, job, STAGE, timeout=300, RELS=rels, TAR=tar, SPLIT=True)
                    parts = st['parts']
        if not got_via_ssh:
            if len(parts) == 1:
                download_part(s, f'{VM}/{job["name"]}/.xfer/{parts[0]}', whole, expected_size=st['size'])
            else:
                def one(item):
                    idx, p = item
                    expected = PART if idx < len(parts) - 1 else st['size'] - PART * (len(parts) - 1)
                    part = Path(td)/f'part.{idx:03d}'
                    download_part(s, f'{VM}/{job["name"]}/.xfer/{p}', part, expected_size=expected)
                    return part
                with keepalive(s, job), ThreadPoolExecutor(min(DOWNLOADS, len(parts))) as ex:
                    got_parts = list(ex.map(one, enumerate(parts)))
                with open(whole, 'wb') as out:
                    for part in got_parts:
                        with open(part, 'rb') as inp:
                            shutil.copyfileobj(inp, out, 4 << 20)
                        part.unlink()
        if whole.stat().st_size != st['size']:
            raise RuntimeError(f'{rels[0]}...: {whole.stat().st_size} bytes came back, {st["size"]} there')
        if tar:
            with tarfile.open(whole) as t:
                _safe_extract_tar(t, d)
        else:
            (d/rels[0]).parent.mkdir(parents=True, exist_ok=True)
            os.replace(whole, d/rels[0])
    for r, meta in st['files'].items():
        mt = meta[1]
        os.utime(d/r, (mt, mt))
    return st['files']


def _safe_extract_tar(t, dest):
    """Extract tar members safely across Python 3.9+ (uses `filter='data'` when supported, else validates members)."""
    dest_root = Path(dest).resolve()
    try:
        sig = inspect.signature(t.extractall)
        has_filter = 'filter' in sig.parameters
    except (TypeError, ValueError):
        has_filter = False
    if has_filter:
        t.extractall(dest_root, filter='data')
        return
    safe_members = []
    for m in t.getmembers():
        if m.issym() or m.islnk() or m.isdev():
            raise RuntimeError(f'refusing unsafe tar member {m.name!r}')
        norm = Path(m.name)
        if norm.is_absolute() or '..' in norm.parts:
            raise RuntimeError(f'refusing unsafe tar path {m.name!r}')
        target = (dest_root / norm).resolve()
        if target != dest_root and dest_root not in target.parents:
            raise RuntimeError(f'refusing tar path escape {m.name!r}')
        safe_members.append(m)
    t.extractall(dest_root, members=safe_members)


SYNC_ATTEMPT_NAME = 'sync_attempt.json'


def save_seen(d, seen):
    p = d/'synced.json'
    tmp = p.with_suffix('.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(json.dumps(seen))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def load_sync_attempt(d):
    p = Path(d)/SYNC_ATTEMPT_NAME
    if not p.exists():
        return None
    try:
        obj = json.loads(p.read_text(encoding='utf-8'))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def save_sync_attempt(d, state):
    p = Path(d)/SYNC_ATTEMPT_NAME
    tmp = p.with_suffix('.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(json.dumps(state, indent=2, sort_keys=True))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _syncdir(folder):
    """Fsync a directory descriptor on POSIX so renames and creations are durable (#309)."""
    try:
        fd = os.open(str(folder), os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


@contextlib.contextmanager
def _writer_lock(run_sub):
    """Exclusive local POSIX writer lock around generation installation and selector updates (#309)."""
    gens_root = Path(run_sub)/'.gens'
    gens_root.mkdir(parents=True, exist_ok=True)
    with open(gens_root/'writer.lock', 'a+b') as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _atomic_install_file(src, dst, *, readonly=False):
    """Atomically copy `src` to `dst` as an independent inode on the same filesystem (#309).

    Never hard-links immutable `.gens/` archive files to mutable flat paths so in-place writes
    on flat `last.pt` cannot corrupt the committed generation archive.
    """
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return
    tmp = dst.with_name(f'.{dst.name}.{os.getpid()}.commit.tmp')
    try:
        with open(src, 'rb') as fin, open(tmp, 'wb') as fout:
            shutil.copyfileobj(fin, fout, 4 << 20)
            fout.flush()
            os.fsync(fout.fileno())
        st_s = src.stat()
        os.utime(tmp, (st_s.st_atime, st_s.st_mtime))
        if readonly:
            os.chmod(tmp, 0o444)
        os.replace(tmp, dst)
        _syncdir(dst.parent)
    finally:
        if tmp.exists():
            try:
                os.chmod(tmp, 0o600)
                tmp.unlink()
            except OSError:
                pass


def _rmtree_ro(path):
    """Remove a directory tree that may contain read-only immutable generation files."""
    p = Path(path)
    if not p.exists():
        return
    for root, dirs, files in os.walk(p, topdown=False):
        for fn in files:
            try:
                os.chmod(os.path.join(root, fn), 0o600)
            except OSError:
                pass
        for dn in dirs:
            try:
                os.chmod(os.path.join(root, dn), 0o700)
            except OSError:
                pass
    try:
        os.chmod(p, 0o700)
    except OSError:
        pass
    shutil.rmtree(p, ignore_errors=True)


class _TorchPickleStub:
    """Lightweight placeholder for non-stdlib objects (tensors, storages, numpy, RNGs) while reading
    metadata dicts from a PyTorch zip archive's `data.pkl` without importing `torch` or loading weights."""

    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return _TorchPickleStub()

    def __setstate__(self, state):
        pass

    def __setitem__(self, key, value):
        pass

    def __getitem__(self, key):
        return None

    def append(self, item):
        pass

    def extend(self, items):
        pass

    def update(self, *args, **kwargs):
        pass


_ALLOWED_PICKLE_GLOBALS = {
    ('builtins', 'dict'): dict,
    ('builtins', 'list'): list,
    ('builtins', 'tuple'): tuple,
    ('builtins', 'set'): set,
    ('builtins', 'frozenset'): frozenset,
    ('builtins', 'bytes'): bytes,
    ('builtins', 'bytearray'): bytearray,
    ('builtins', 'slice'): slice,
    ('builtins', 'complex'): complex,
    ('builtins', 'int'): int,
    ('builtins', 'float'): float,
    ('builtins', 'str'): str,
    ('builtins', 'bool'): bool,
    ('builtins', 'object'): object,
    ('collections', 'OrderedDict'): collections.OrderedDict,
    ('_codecs', 'encode'): _codecs.encode,
}


class _TorchZipMetaUnpickler(pickle.Unpickler):
    def persistent_load(self, pid):
        return None

    def find_class(self, module, name):
        return _ALLOWED_PICKLE_GLOBALS.get((module, name), _TorchPickleStub)


def _load_torch_zip_metadata(path):
    """Read top-level Python metadata from a PyTorch zip checkpoint (`*.pt`) using pure stdlib only.

    Works on stdlib-only watcher hosts (no `torch` required) and avoids loading multi-GB tensor
    storages into RAM during every periodic sync. Returns `None` if `path` is not a readable PyTorch
    zip checkpoint dict.
    """
    p = Path(path)
    if not zipfile.is_zipfile(p):
        return None
    try:
        with zipfile.ZipFile(p, 'r') as zf:
            pkl_members = [n for n in zf.namelist() if n == 'data.pkl' or n.endswith('/data.pkl')]
            if not pkl_members:
                return None
            pkl_name = min(pkl_members, key=lambda n: (n.count('/'), len(n)))
            with zf.open(pkl_name, 'r') as fp:
                obj = _TorchZipMetaUnpickler(fp).load()
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _inspect_trusted_ckpt(path):
    """Inspect a trusted own-job checkpoint for atomic generation verification (#309).

    Returns a dict with `{path, ckpt_sha, iter, consumed_ticket, replay_sha, recipe_sha, factory_sha,
    branch_id, mtime, verified_format}` or `None` if the file is unreadable/corrupt. Uses pure-stdlib
    PyTorch zip metadata extraction first so stdlib-only watcher hosts verify exact `replay_sha256`
    and `iter` without importing `torch` or allocating multi-GB tensor storage.
    """
    p = Path(path)
    if not p.is_file():
        return None
    try:
        ckpt_sha = _sha256_file(p)
        mtime = float(p.stat().st_mtime)
    except OSError:
        return None
    if not zipfile.is_zipfile(p):
        return None
    ck = _load_torch_zip_metadata(p)
    if ck is None:
        try:
            import torch
            ck = torch.load(p, map_location='cpu', weights_only=False)
        except Exception:
            return None
    if not isinstance(ck, dict):
        return None
    rs = ck.get('resume_state') if isinstance(ck.get('resume_state'), dict) else {}
    meta = ck.get('meta') if isinstance(ck.get('meta'), dict) else {}
    raw_iter = rs.get('iter', meta.get('iter', -1))
    try:
        iter_num = int(raw_iter)
    except (TypeError, ValueError):
        iter_num = -1
    raw_ticket = rs.get('consumed_ticket', -1)
    try:
        ticket_num = int(raw_ticket)
    except (TypeError, ValueError):
        ticket_num = -1
    return dict(
        path=p,
        ckpt_sha=ckpt_sha,
        iter=iter_num,
        consumed_ticket=ticket_num,
        replay_sha=str(rs.get('replay_sha256') or '').strip(),
        recipe_sha=str(rs.get('train_recipe_sha256') or '').strip(),
        factory_sha=str(rs.get('factory_cfg_sha256') or '').strip(),
        branch_id=str(rs.get('branch_id') or '').strip(),
        mtime=mtime,
        verified_format=True,
    )


def _verify_trusted_replay(path, expected_sha, *, expected_iter=None, expected_ticket=None):
    """Verify a trusted own-job replay sidecar matches `expected_sha`, schema, and cursors (#309)."""
    p = Path(path)
    if not p.is_file():
        return False
    try:
        if _sha256_file(p) != expected_sha:
            return False
    except OSError:
        return False
    obj = _load_torch_zip_metadata(p)
    if obj is None:
        try:
            import torch
            obj = torch.load(p, map_location='cpu', weights_only=False)
        except Exception:
            return False
    if not isinstance(obj, dict) or not ('episodes' in obj or 'replay' in obj):
        return False
    if expected_iter is not None and expected_iter >= 0 and 'iter' in obj:
        try:
            if int(obj['iter']) != int(expected_iter):
                return False
        except (TypeError, ValueError):
            return False
    if expected_ticket is not None and expected_ticket >= 0 and 'consumed_ticket' in obj:
        try:
            if int(obj['consumed_ticket']) != int(expected_ticket):
                return False
        except (TypeError, ValueError):
            return False
    return True


def _collect_local_replay_pool(run_sub):
    """Map `sha256 -> Path` for existing committed replay sidecars in `run_sub` and `run_sub/.gens`."""
    pool = {}
    candidates = [run_sub/'replay_state.pt', run_sub/'replay_state.prev.pt']
    gens = run_sub/'.gens'
    if gens.is_dir():
        for gd in sorted(gens.iterdir()):
            if gd.is_dir():
                candidates.append(gd/'replay_state.pt')
    for rp in candidates:
        if rp.is_file():
            try:
                sha = _sha256_file(rp)
                pool.setdefault(sha, rp)
            except OSError:
                pass
    return pool


def _collect_existing_verified_gens(run_sub, replay_pool):
    """Read already-committed verified generations from `run_sub` so an interrupted or mismatched sync never degrades them."""
    out = []
    seen_keys = set()
    cand_ckpts = []
    manifest_p = run_sub/COMMITTED_MANIFEST_NAME
    if manifest_p.is_file():
        try:
            man = json.loads(manifest_p.read_text(encoding='utf-8'))
            for slot in ('primary', 'prev'):
                ent = man.get(slot)
                if isinstance(ent, dict) and ent.get('gen_dir'):
                    cand_ckpts.append(run_sub/'.gens'/ent['gen_dir']/'last.pt')
        except Exception:
            pass
    cand_ckpts.extend([run_sub/'last.pt', run_sub/'last.prev.pt'])
    for cp in cand_ckpts:
        info = _inspect_trusted_ckpt(cp)
        if info is None:
            continue
        rsha = info['replay_sha']
        rp = None
        if rsha:
            rp = replay_pool.get(rsha)
            if rp is None or not _verify_trusted_replay(
                rp, rsha, expected_iter=info['iter'], expected_ticket=info['consumed_ticket']
            ):
                continue
        key = (info['ckpt_sha'], rsha)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        out.append(dict(info, replay_path=rp, from_stage=False, remote_meta={}))
    return out


def _commit_verified_generations(run_sub, primary, prev=None):
    """Atomically publish up to two verified immutable generations (`primary`, `prev`) into `run_sub/.gens`,
    `committed_gen.json`, and independent flat paths (`replay_state*.pt`, `last*.pt`) under writer lock (#309).

    Enforces monotonicity & lineage consistency against any existing committed generation so stale,
    cross-branch, or corrupted syncs can never move the active selector backwards.
    """
    gens_root = run_sub/'.gens'
    gens_root.mkdir(parents=True, exist_ok=True)
    mp = run_sub/COMMITTED_MANIFEST_NAME

    with _writer_lock(run_sub):
        old_man = None
        if mp.is_file():
            try:
                old_man = json.loads(mp.read_text(encoding='utf-8'))
            except Exception:
                old_man = None
        old_prim = old_man.get('primary') if isinstance(old_man, dict) else None
        if isinstance(old_prim, dict) and old_prim.get('gen_dir'):
            old_gdir = gens_root/old_prim['gen_dir']
            old_ck_ok = (old_gdir/'last.pt').is_file() and _sha256_file(old_gdir/'last.pt') == old_prim.get('ckpt_sha256')
            old_rp_ok = (not old_prim.get('has_replay')) or (
                (old_gdir/'replay_state.pt').is_file()
                and _sha256_file(old_gdir/'replay_state.pt') == old_prim.get('replay_sha256')
            )
            if old_ck_ok and old_rp_ok:
                same_primary = (
                    primary['ckpt_sha'] == old_prim.get('ckpt_sha256')
                    and primary['replay_sha'] == old_prim.get('replay_sha256', '')
                )
                if not same_primary:
                    # Lineage & monotonicity guard (#309): never move active pointer backwards or across branches
                    for fld, key in (
                        ('branch_id', 'branch_id'),
                        ('recipe_sha', 'train_recipe_sha256'),
                        ('factory_sha', 'factory_cfg_sha256'),
                    ):
                        ov = str(old_prim.get(key) or '').strip()
                        nv = str(primary.get(fld) or '').strip()
                        if ov and nv and ov != nv:
                            raise ValueError(f'lineage changed: {key}')
                    old_it = int(old_prim.get('iter', -1))
                    old_tk = int(old_prim.get('consumed_ticket', -1))
                    if old_it >= 0 and int(primary['iter']) >= 0 and int(primary['iter']) < old_it:
                        raise ValueError('stale generation: iter moved backwards')
                    if old_tk >= 0 and int(primary.get('consumed_ticket', -1)) >= 0 and int(primary['consumed_ticket']) < old_tk:
                        raise ValueError('stale generation: consumed_ticket moved backwards')

        published = {}
        keep_dirs = set()
        for slot, g in (('primary', primary), ('prev', prev)):
            if g is None:
                continue
            receipt = dict(
                format='colab_exact_pair_v1',
                iter=int(g['iter']),
                consumed_ticket=int(g.get('consumed_ticket', -1)),
                ckpt_sha256=g['ckpt_sha'],
                replay_sha256=g['replay_sha'],
                train_recipe_sha256=g['recipe_sha'],
                factory_cfg_sha256=g.get('factory_sha', ''),
                branch_id=g['branch_id'],
                has_replay=bool(g.get('replay_path') is not None),
            )
            raw_receipt = (json.dumps(receipt, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8')
            rec_key = hashlib.sha256(raw_receipt).hexdigest()[:16]
            gname = f'g{g["iter"]}_{rec_key}'
            gdir = gens_root/gname
            keep_dirs.add(gname)
            g_ckpt = gdir/'last.pt'
            g_rep = gdir/'replay_state.pt'
            if not (g_ckpt.is_file() and _sha256_file(g_ckpt) == g['ckpt_sha']):
                stage_dir = gens_root/f'.incoming_{os.getpid()}_{time.time_ns()}'
                stage_dir.mkdir(parents=True, exist_ok=True)
                try:
                    if g.get('replay_path') is not None:
                        _atomic_install_file(g['replay_path'], stage_dir/'replay_state.pt', readonly=True)
                        if g['replay_sha'] and _sha256_file(stage_dir/'replay_state.pt') != g['replay_sha']:
                            raise ValueError('replay checksum mismatch during install')
                    _atomic_install_file(g['path'], stage_dir/'last.pt', readonly=True)
                    if _sha256_file(stage_dir/'last.pt') != g['ckpt_sha']:
                        raise ValueError('checkpoint checksum mismatch during install')
                    with open(stage_dir/'receipt.json', 'wb') as rf:
                        rf.write(raw_receipt)
                        rf.flush()
                        os.fsync(rf.fileno())
                    os.chmod(stage_dir/'receipt.json', 0o444)
                    _syncdir(stage_dir)
                    if gdir.exists():
                        _rmtree_ro(gdir)
                    os.rename(stage_dir, gdir)
                    _syncdir(gens_root)
                finally:
                    if stage_dir.exists():
                        _rmtree_ro(stage_dir)
            published[slot] = dict(receipt, gen_dir=gname)
            # Update flat paths strictly as independent copies from immutable gen_dir (replay before ckpt!)
            if slot == 'primary':
                if g.get('replay_path') is not None:
                    _atomic_install_file(g_rep, run_sub/'replay_state.pt')
                _atomic_install_file(g_ckpt, run_sub/'last.pt')
            else:
                if g.get('replay_path') is not None:
                    _atomic_install_file(g_rep, run_sub/'replay_state.prev.pt')
                _atomic_install_file(g_ckpt, run_sub/'last.prev.pt')

        manifest = dict(
            schema='colab_committed_gen_v1',
            committed_at=time.time(),
            primary=published.get('primary'),
            prev=published.get('prev'),
        )
        mtmp = mp.with_suffix('.tmp')
        with open(mtmp, 'w', encoding='utf-8') as f:
            f.write(json.dumps(manifest, indent=1, sort_keys=True))
            f.flush()
            os.fsync(f.fileno())
        os.replace(mtmp, mp)
        _syncdir(run_sub)

        # Prune old generation snapshots no longer referenced by primary or prev
        for old in list(gens_root.iterdir()):
            if old.is_dir() and not old.name.startswith('.incoming_') and old.name not in keep_dirs:
                _rmtree_ro(old)
        return manifest


def _sync_ckpt_bundle_group(job, s, d, seen, st_files, parent_rel, changed_rels):
    """Transactionally stage, SHA-verify, and atomically commit checkpoint+replay generations (#309).

    Never overwrites existing committed `last*.pt` / `replay_state*.pt` in place during transfer.
    If transfer interrupts or source advances mid-sync, existing committed generations remain 100% intact;
    on source advance, performs one bounded replay re-fetch to pair newly saved checkpoints by exact SHA-256.
    """
    run_sub = d/parent_rel
    run_sub.mkdir(parents=True, exist_ok=True)
    order_idx = {nm: i for i, nm in enumerate(CKPT_BUNDLE_NAMES)}
    # Pull replay files strictly BEFORE checkpoint files into an isolated staging directory
    to_pull = sorted(
        changed_rels,
        key=lambda x: (order_idx.get(Path(x).name, 99), x),
    )
    stage_root = d/'.sync_stage'/f's_{os.getpid()}_{int(time.time()*1e6)}'
    (stage_root/parent_rel).mkdir(parents=True, exist_ok=True)
    got_group = {}
    pulled_meta = {}
    try:
        for r in to_pull:
            with _pull_into(stage_root):
                one = pull(s, job, [r], False)
            if one:
                pulled_meta.update(one)
        stage_sub = stage_root/parent_rel
        staged_pts = list(stage_sub.glob('*.pt'))
        if not staged_pts:
            # Mocked `pull()` in unit tests that does not write local files
            got_group.update(pulled_meta)
            seen.update(pulled_meta)
            save_seen(d, seen)
            return got_group

        # Build content-addressed replay pool from newly staged + existing committed replays
        replay_pool = _collect_local_replay_pool(run_sub)
        staged_replay_meta = {}  # sha -> (rel, meta)
        for rname in ('replay_state.pt', 'replay_state.prev.pt'):
            rp = stage_sub/rname
            if rp.is_file():
                rsha = _sha256_file(rp)
                replay_pool[rsha] = rp
                rrel = f'{parent_rel}/{rname}' if parent_rel != '.' else rname
                if rrel in pulled_meta:
                    staged_replay_meta[rsha] = (rrel, pulled_meta[rrel])

        # Inspect staged checkpoints
        staged_ckpts = []
        for cname in ('last.pt', 'last.prev.pt'):
            cp = stage_sub/cname
            if cp.is_file():
                info = _inspect_trusted_ckpt(cp)
                if info is not None:
                    crel = f'{parent_rel}/{cname}' if parent_rel != '.' else cname
                    info['rel'] = crel
                    info['meta'] = pulled_meta.get(crel)
                    staged_ckpts.append(info)

        # Bounded 1-round replay re-fetch when source saved a newer generation mid-transfer (#309)
        missing_shas = {
            c['replay_sha'] for c in staged_ckpts
            if c['replay_sha'] and c['replay_sha'] not in replay_pool
        }
        if missing_shas:
            refetch_root = stage_root/'_refetch'
            (refetch_root/parent_rel).mkdir(parents=True, exist_ok=True)
            for rname in ('replay_state.pt', 'replay_state.prev.pt'):
                rrel = f'{parent_rel}/{rname}' if parent_rel != '.' else rname
                if rrel not in st_files:
                    continue
                try:
                    with _pull_into(refetch_root):
                        one_r = pull(s, job, [rrel], False)
                except Exception:
                    one_r = {}
                rp_new = refetch_root/rrel
                if rp_new.is_file():
                    rsha = _sha256_file(rp_new)
                    replay_pool[rsha] = rp_new
                    if rrel in one_r:
                        staged_replay_meta[rsha] = (rrel, one_r[rrel])

        # Verify every candidate generation (both staged and previously committed)
        existing_gens = _collect_existing_verified_gens(run_sub, replay_pool)
        verified_map = {}
        unmatched_iters = []
        for g in existing_gens:
            verified_map[(g['ckpt_sha'], g['replay_sha'])] = g
        for c in staged_ckpts:
            rsha = c['replay_sha']
            rp = None
            if rsha:
                rp = replay_pool.get(rsha)
                if rp is None or not _verify_trusted_replay(
                    rp, rsha, expected_iter=c['iter'], expected_ticket=c['consumed_ticket']
                ):
                    unmatched_iters.append(c['iter'])
                    continue
            rm = {}
            if c.get('meta') is not None:
                rm[c['rel']] = c['meta']
            if rsha and rsha in staged_replay_meta:
                rr, rmeta = staged_replay_meta[rsha]
                rm[rr] = rmeta
            verified_map[(c['ckpt_sha'], rsha)] = dict(c, replay_path=rp, from_stage=True, remote_meta=rm)

        ranked = sorted(
            verified_map.values(),
            key=lambda g: (int(g['iter']), float(g['mtime']), g['ckpt_sha']),
            reverse=True,
        )
        if not ranked:
            # Non-torch/mock checkpoints with no verified generation: preserve prior state without corrupting
            if unmatched_iters:
                say(job['name'], f'new recovery point uncommitted (unmatched iters={unmatched_iters}); keeping prior committed state')
            return got_group

        best_primary = ranked[0]
        best_prev = ranked[1] if len(ranked) > 1 else None
        prev_keys = {(g['ckpt_sha'], g['replay_sha']) for g in existing_gens[:2]}
        new_keys = {(best_primary['ckpt_sha'], best_primary['replay_sha'])}
        if best_prev is not None:
            new_keys.add((best_prev['ckpt_sha'], best_prev['replay_sha']))

        if new_keys != prev_keys or not (run_sub/COMMITTED_MANIFEST_NAME).is_file():
            try:
                _commit_verified_generations(run_sub, best_primary, best_prev)
            except ValueError as e:
                say(job['name'], f'rejected checkpoint generation commit ({e}); keeping prior committed state')
                return got_group
            for g in (best_primary, best_prev):
                if g is not None and g.get('remote_meta'):
                    got_group.update(g['remote_meta'])
            if not unmatched_iters:
                # All staged bundle files reconciled cleanly into the committed generation(s)
                for r, m in pulled_meta.items():
                    if st_files.get(r) == m:
                        seen[r] = m
                save_seen(d, seen)
            else:
                # Commit verified subset, leave unmatched remote entries out of `seen` so next sync retries
                for g in (best_primary, best_prev):
                    if g is not None:
                        for r, m in g.get('remote_meta', {}).items():
                            if st_files.get(r) == m:
                                seen[r] = m
                save_seen(d, seen)
                say(job['name'], f'new recovery point partially uncommitted ({unmatched_iters}); committed gen {best_primary["iter"]}')
        elif unmatched_iters:
            say(job['name'], f'new recovery point uncommitted ({unmatched_iters}); keeping committed gen {best_primary["iter"]}')
        return got_group
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)


def sync(job, s, sync_rows=None, sync_last=None, sync_eval=None):
    """The run's new and changed files and job.log from VM s -> (its status, the files that came back). The .pt first:
    metrics.jsonl is not behind the last.pt here (a row more is done again after a resume). Checkpoint+replay bundles
    (`last*.pt`, `replay_state*.pt`) are staged, SHA-verified, and atomically committed per generation so interrupted
    transfers or mid-sync saves never corrupt previously verified recovery points (#309)."""
    if sync_rows is None:
        sync_rows = bool(job.get('sync_rows'))
    if sync_last is None:
        sync_last = job_sync_last(job)
    if sync_eval is None:
        sync_eval = job_sync_eval(job)
    d = ROOT/job['name']
    seen = json.loads((d/'synced.json').read_text()) if (d/'synced.json').exists() else {}
    st = rexec(s, job, STATUS, timeout=120)
    new = [r for r, v in st['files'].items()
           if seen.get(r) != v and wants_sync(r, sync_rows, sync_last=sync_last, sync_eval=sync_eval)]
    got = {}
    bundle_groups = {}
    other_pts = []
    for r in new:
        if not r.endswith('.pt'):
            continue
        if Path(r).name in CKPT_BUNDLE_NAMES:
            bundle_groups.setdefault(str(Path(r).parent), []).append(r)
        else:
            other_pts.append(r)
    for r in sorted(other_pts):
        one = pull(s, job, [r], False)
        got.update(one)
        if one:
            seen.update(one)
            save_seen(d, seen)
    for parent_rel, rels in sorted(bundle_groups.items()):
        got.update(_sync_ckpt_bundle_group(job, s, d, seen, st['files'], parent_rel, rels))
    small = pull(s, job, sorted(x for x in new if not x.endswith('.pt'))+['job.log'], True)
    got.update(small)
    seen.update((r, v) for r, v in small.items() if r != 'job.log')
    save_seen(d, seen)
    # Reconcile resume-attempt confirmation once mutable logs have been freshly pulled (#505).
    sa = load_sync_attempt(d)
    if sa is not None and not sa.get('confirmed'):
        rem = []
        confirmed_logs = dict(sa.get('confirmed_logs') or {})
        for r in list(sa.get('pending_logs') or ()):
            if r in small:
                confirmed_logs[r] = small[r]
            elif r not in st['files']:
                confirmed_logs[r] = None
            else:
                rem.append(r)
        sa['pending_logs'] = rem
        sa['confirmed_logs'] = confirmed_logs
        if not rem:
            sa['confirmed'] = True
            sa['confirmed_at'] = time.time()
            sa['last_confirmed_attempt'] = sa.get('attempt')
        save_sync_attempt(d, sa)
    return st, got


def shape(g):
    """`colab new` options for one entry of --gpu: a GPU (G4, A100, L4, ...), CPU (none), or a TPU host (V5E1, V6E1: many cores)."""
    g = g.upper()
    return [] if g == 'CPU' else ['--tpu', g] if g in ('V5E1', 'V6E1') else ['--gpu', g]


def _grab_g4_script():
    p = Path(__file__).resolve().with_name('grab_g4.py')
    return p if p.is_file() else None


def new_vm(job, limit=3600):
    """Acquire a VM matching `job['gpu']` -> `(session_name, gpu_label)`.

    Uses the high-speed persistent-session `monitoring/grab_g4.py` acquirer (in-process `colab_cli` SDK,
    keep-alive TLS pool, multi-worker staggered probes, duplicate-win auto-unassign, strict HTTP 429 backoff)
    when available, falling back to sequential `colab new` CLI retries if unavailable.
    """
    s = f'{job["name"]}-{len(job["starts"])+1}'
    grab_py = _grab_g4_script()
    if grab_py is not None and not job.get('legacy_grab'):
        out_json = ROOT / job['name'] / f'.grab-{s}.json'
        grab_log = ROOT / job['name'] / 'watch.log'
        workers = max(1, int(job.get('grab_workers', 3)))
        interval = max(0.05, float(job.get('grab_interval', 0.35)))
        req_timeout = max(10.0, float(job.get('grab_timeout', 45.0)))
        stagger_window = max(0.0, float(job.get('grab_stagger', 28.0)))
        cmd = [
            sys.executable, str(grab_py),
            '--session', s,
            '--gpus', str(job['gpu']),
            '--workers', str(workers),
            '--interval', str(interval),
            '--req-timeout', str(req_timeout),
            '--stagger-window', str(stagger_window),
            '--max-wait', str(float(limit)),
            '--log-every', '30',
            '--out', str(out_json),
            '--log', str(grab_log),
            '--quiet',
        ]
        if job.get('high_mem'):
            cmd.append('--high-mem')
        try:
            proc = subprocess.run(cmd, env=proxy_env(), timeout=limit + 60)
            if proc.returncode == 0 and out_json.is_file():
                res = json.loads(out_json.read_text(encoding='utf-8'))
                if res.get('ok') and res.get('session'):
                    out_json.unlink(missing_ok=True)
                    return str(res['session']), str(res.get('gpu') or job['gpu'].split(',')[0])
            # Reconcile in case the session was registered right as the process ended
            try:
                if s in sessions():
                    return s, job['gpu'].split(',')[0]
            except Exception:
                pass
            err_detail = ''
            if out_json.is_file():
                try:
                    info = json.loads(out_json.read_text(encoding='utf-8'))
                    err_detail = f" ({info.get('attempts', 0)} attempts, codes={info.get('status_counts')}, last={info.get('last_error')})"
                except Exception:
                    pass
                out_json.unlink(missing_ok=True)
            raise RuntimeError(f'no VM of {job["gpu"]} in {limit/60:.0f} min of fast asking{err_detail}')
        except FileNotFoundError:
            pass
    t, n = time.time(), 0
    while time.time()-t < limit:
        for g in job['gpu'].split(','):
            try:
                colab('new', '-s', s, *shape(g), *(['--high-mem'] if job['high_mem'] else []),
                      timeout=150, tries=1)
                return s, g
            except RuntimeError as e:
                try:
                    if s in sessions():                         # the request that was given up, or refused late, made the VM
                        return s, g
                except Exception:
                    pass
                n += 1
                if n <= 2 or n % 30 == 0:                       # (the log: the first refusals, then one in thirty)
                    say(job['name'], f'no {g} (asked {n} times): {str(e)[-300:]}')
            time.sleep(10)
    raise RuntimeError(f'no VM of {job["gpu"]} in {limit/60:.0f} min of asking')


def _cmd_words(cmd):
    out = []
    for x in cmd or ():
        out += x.split() if ' ' in x else [x]
    return out


def should_skip_in_pt(job, back, run_dir):
    """Skip uploading in/*.pt weights on rollover when run/last.pt is already in `back` and every command uses
    `--resume` (saves ~6.2 min / 1.16 CU per rollover without breaking fresh starts or non-resume jobs)."""
    if not back:
        return False
    back_rels = {str(Path('run')/f.relative_to(run_dir)) for f in back}
    subs = job.get('pack') or [dict(name='', cmd=job.get('cmd') or [])]
    for sub in subs:
        last_rel = f'run/{sub["name"]}/last.pt' if sub.get('name') else 'run/last.pt'
        if last_rel not in back_rels or '--resume' not in _cmd_words(sub.get('cmd')):
            return False
    return True


def prune_orphaned_tmps(job_dir):
    """Remove orphaned tmp* / .sync_stage staging directories left behind inside a job folder by interrupted pulls."""
    removed = []
    d = Path(job_dir)
    if not d.exists():
        return removed
    for p in sorted(d.iterdir()):
        if p.is_dir() and (p.name.startswith('tmp') or p.name == '.sync_stage'):
            shutil.rmtree(p, ignore_errors=True)
            removed.append(p.name)
    return removed


def _collect_launch_run_files(run):
    """Collect verified run files to upload to a fresh VM, honoring committed_gen.json when present (#309)."""
    if not run.exists():
        return []
    # Re-ensure flat paths match committed_gen.json in any sub-run directory that has one
    for mp in sorted(run.rglob(COMMITTED_MANIFEST_NAME)):
        if any(part.startswith('.') for part in mp.relative_to(run).parts):
            continue
        sub = mp.parent
        try:
            man = json.loads(mp.read_text(encoding='utf-8'))
        except Exception:
            continue
        for slot, ck_name, rp_name in (
            ('primary', 'last.pt', 'replay_state.pt'),
            ('prev', 'last.prev.pt', 'replay_state.prev.pt'),
        ):
            ent = man.get(slot)
            if not isinstance(ent, dict) or not ent.get('gen_dir'):
                continue
            gdir = sub/'.gens'/ent['gen_dir']
            g_ck = gdir/'last.pt'
            g_rp = gdir/'replay_state.pt'
            if g_ck.is_file() and _sha256_file(g_ck) == ent.get('ckpt_sha256'):
                if ent.get('has_replay') and g_rp.is_file() and _sha256_file(g_rp) == ent.get('replay_sha256'):
                    if not (sub/rp_name).is_file() or _sha256_file(sub/rp_name) != ent['replay_sha256']:
                        _atomic_install_file(g_rp, sub/rp_name)
                if not (sub/ck_name).is_file() or _sha256_file(sub/ck_name) != ent['ckpt_sha256']:
                    _atomic_install_file(g_ck, sub/ck_name)
    has_last = any(
        f.name == 'last.pt' and not any(part.startswith('.') for part in f.relative_to(run).parts)
        for f in run.rglob('last.pt') if f.is_file()
    )
    if not has_last:
        return []
    return sorted(
        (
            f for f in run.rglob('*')
            if f.is_file()
            and not f.name.startswith('.')
            and f.name != COMMITTED_MANIFEST_NAME
            and not any(part.startswith('.') for part in f.relative_to(run).parts)
            and (
                f.name in ('last.pt', 'last.prev.pt', 'replay_state.pt', 'replay_state.prev.pt', 'metrics.jsonl', 'eval_history.jsonl')
                or (f.suffix != '.pt' and f.stat().st_size <= SMALL)
            )
        ),
        key=lambda p: (p.name == 'last.pt', p.name == 'last.prev.pt', str(p)),
    )


def launch(job, vm=None):
    """A new VM for the job (vm: the one already there for it, `spare`), all it needs there, its command started."""
    name, d = job['name'], ROOT/job['name']
    s, g = vm or new_vm(job)
    job.pop('spare', None)
    job['session'] = s
    job['starts'].append(dict(time=time.time(), session=s, gpu=g))
    save(job)
    run = d/'run'
    back = _collect_launch_run_files(run)
    skip_in_pt = should_skip_in_pt(job, back, run)
    try:
        dirs = sorted({'in', 'run'} | {str(Path('run')/f.relative_to(run).parent) for f in back})
        rexec(s, job, 'import os\nfor p in DIRS:\n    os.makedirs(J+"/"+p, exist_ok=True)\nprint(MARK+"0")', DIRS=dirs)
        for src in srcs(job):
            put(s, job, d/f'{src}.tgz', f'{src}.tgz')
        for f in sorted((d/'in').iterdir()):
            if skip_in_pt and f.suffix == '.pt':
                continue
            put(s, job, f, f'in/{f.name}')
        for f in back:
            put(s, job, f, str(Path('run')/f.relative_to(run)))
        (d/'vm-job.json').write_text(json.dumps({k: job[k] for k in ('cmd', 'pack', 'threads', 'mps') if job.get(k)}))
        put(s, job, d/'vm-job.json', 'job.json')
        # Snapshot remote metadata BEFORE launching the trainer (#505):
        # - Heavy .pt weights are stamped into `seen` from the pre-LAUNCH snapshot so they are not re-downloaded.
        # - Lightweight mutable logs (metrics.jsonl, eval_history.jsonl, etc.) are popped from `seen` and tracked
        #   in `sync_attempt.json` so the first post-LAUNCH sync always re-fetches and confirms them even if the
        #   resumed trainer truncates or performs a same-length rewrite before or after STATUS.
        if back:
            seen = json.loads((d/'synced.json').read_text()) if (d/'synced.json').exists() else {}
            pre_files = rexec(s, job, STATUS, timeout=120)['files']
            back_rels = [str(Path('run')/f.relative_to(run)) for f in back]
            mutable_rels = []
            for r in back_rels:
                if r.endswith('.pt'):
                    if r in pre_files:
                        seen[r] = pre_files[r]
                else:
                    seen.pop(r, None)
                    mutable_rels.append(r)
            save_seen(d, seen)
            prev_sa = load_sync_attempt(d) or {}
            prev_conf = prev_sa.get('last_confirmed_attempt')
            if prev_conf is None and len(job['starts']) > 1:
                prev_conf = len(job['starts']) - 1
            save_sync_attempt(
                d,
                dict(
                    attempt=len(job['starts']),
                    session=s,
                    launched_at=job['starts'][-1]['time'],
                    pending_logs=sorted(mutable_rels),
                    confirmed_logs={},
                    confirmed=(len(mutable_rels) == 0),
                    last_confirmed_attempt=(len(job['starts']) if not mutable_rels else prev_conf),
                ),
            )
        rexec(s, job, LAUNCH, timeout=900, RUNNER=RUNNER, PIPS=PIP+job.get('pip', []), SRCS=srcs(job))
    except Exception:                                           # a VM that runs nothing costs the same
        stop_vm(job, s)
        job['fails'] = job.get('fails', 0)+1
        save(job)
        raise
    job['fails'] = 0
    save(job)
    what = ' '.join(job['cmd']) if job.get('cmd') else 'pack of '+', '.join(f'{x["name"]} ({x["commit"][:9]})' for x in job['pack'])
    say(name, f'started on {s} ({g}), commit {job["commit"] if job.get("pack") else job["commit"][:9]}, {len(back)} files of the run sent: {what}')
    return s


def srcs(job):
    """The source trees a job's VM has: src (from src.tgz) for one command, one per commit for a pack."""
    return sorted({x['src'] for x in job['pack']}) if job.get('pack') else ['src']


def stop_vm(job, s):
    try:
        colab('stop', '-s', s, timeout=300)
    except RuntimeError as e:
        say(job['name'], f'stop {s}: {e}')


def finish(job, s, code):
    time.sleep(10)                                              # what was written as it ended is not 'being written' any more
    try:
        for _ in range(3):
            if not sync(job, s)[1].keys()-{'job.log'}:
                break
    except Exception as e:
        say(job['name'], f'last sync: {type(e).__name__}: {str(e)[-500:]}')
    stop_vm(job, s)
    job['done'] = dict(time=time.time(), code=code)
    save(job)
    log = ROOT/job['name']/'job.log'
    tail = log.read_text(errors='replace').splitlines()[-3:] if log.exists() else []
    say(job['name'], f'ended with exit {code}; {s} stopped; files in {ROOT/job["name"]/"run"}; log ends: {" | ".join(tail)[-600:]}')


def watcher(job):
    pid = job.get('watcher')
    if not pid:
        return None
    p = subprocess.run(['ps', '-p', str(pid), '-o', 'command='], capture_output=True, text=True)
    return pid if 'colab_job watch' in p.stdout else None


def _stop_tunnel(tstate):
    proc = tstate.get('proc')
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    tstate['proc'] = None
    tstate['session'] = None


def _pick_ssh_identity():
    """Return `(priv_path, pub_path)` for `colab ssh --proxy-mode`, falling back to any existing ed25519 key."""
    ssh_dir = Path.home() / '.ssh'
    candidates = [ssh_dir / 'id_ed25519', ssh_dir / 'id_ecdsa']
    if ssh_dir.is_dir():
        candidates.extend(sorted(p.with_suffix('') for p in ssh_dir.glob('*ed25519*.pub')))
    for priv in candidates:
        pub = Path(str(priv) + '.pub')
        if priv.is_file() and pub.is_file():
            return str(priv), str(pub)
    return None, None


def ensure_tunnel(name, sess, port, tstate):
    """Maintain an authenticated reverse SSH tunnel (`-R 127.0.0.1:PORT:127.0.0.1:PORT`) over `colab ssh --proxy-mode`."""
    if not port or not sess:
        _stop_tunnel(tstate)
        return
    proc = tstate.get('proc')
    if tstate.get('session') == sess and proc is not None and proc.poll() is None:
        return
    _stop_tunnel(tstate)
    colab_bin = shutil.which('colab') or 'colab'
    priv, pub = _pick_ssh_identity()
    proxy_cmd = f'{colab_bin} ssh --proxy-mode -s {sess}' + (f' -i {pub}' if pub else '')
    cmd = [
        'ssh', '-N',
        *(('-i', priv) if priv else ()),
        '-o', 'BatchMode=yes',
        '-o', 'StrictHostKeyChecking=no',
        '-o', 'UserKnownHostsFile=/dev/null',
        '-o', 'ExitOnForwardFailure=yes',
        '-o', 'ServerAliveInterval=30',
        '-o', 'ServerAliveCountMax=3',
        '-o', f'ProxyCommand={proxy_cmd}',
        '-R', f'127.0.0.1:{int(port)}:127.0.0.1:{int(port)}',
        'root@colab',
    ]
    tlog = open(ROOT/name/'tunnel.log', 'a')
    tstate['proc'] = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=tlog, stderr=subprocess.STDOUT, env=proxy_env())
    tstate['session'] = sess
    tlog.close()
    say(name, f'tunnel: pid {tstate["proc"].pid} -> {sess} (127.0.0.1:{int(port)})')


def watch(name):
    """Until the job is done: sync every --every seconds, a new VM for one that is gone or too old, stop at the end."""
    with lock(name):
        job = load(name)
        pruned = prune_orphaned_tmps(ROOT/name)
        if pruned:
            say(name, f'watch: pruned {len(pruned)} orphaned tmp dir(s): {", ".join(pruned[:5])}')
        job['watcher'] = os.getpid()
        save(job)
    if shutil.which('caffeinate'):
        subprocess.Popen(['caffeinate', '-is', '-w', str(os.getpid())])
    say(name, f'watch: pid {os.getpid()}, every {job["every"]} s, last every {job.get("last_every", LAST_EVERY)} s, '
              f'sync_last={job_sync_last(job)}, sync_eval={job_sync_eval(job)}, ssh_xfer={bool(job.get("ssh_xfer"))}, '
              f'a new VM after {job["max_hours"]} h')
    gone = dead = 0
    synced = 0.
    last_synced = 0.
    wait = 0
    tstate = {'proc': None, 'session': None}
    try:
      while True:                                                 # (the nap first: a `continue` below still waits)
        time.sleep(wait)
        wait = min(job['every'], POLL)
        try:
            with lock(name):
                job = load(name)
                if job.get('done'):
                    say(name, 'watch: the job is done')
                    return
                if job.get('fails', 0) >= 3:                   # never given up: a VM that did not start costs nothing
                    say(name, 'watch: three new VMs in a row did not start; the next in 30 min')
                    job['fails'] = 0
                    save(job)
                    wait = 1800
                    continue
                if not job.get('session'):                     # no VM yet: the watcher gets the first one (start does not wait for it)
                    launch(job)
                    if job.get('tunnel') and job.get('session'):
                        ensure_tunnel(name, job['session'], job['tunnel'], tstate)
                    continue
                s, live = job['session'], sessions()
                spare = job.get('spare')                        # the next VM, taken while this one still runs (below)
                if spare and spare['session'] not in live:
                    spare = None
                    job.pop('spare')
                    save(job)
                for x in live:                                  # a VM of this job that is not its current one only costs
                    if x != s and not (spare and x == spare['session']) and re.fullmatch(re.escape(name)+r'-\d+', x):
                        say(name, f'{x} is not the job\'s VM ({s}): stopped')
                        stop_vm(job, x)
                if s not in live:
                    gone += 1
                    wait = 60
                    if gone >= 2:                               # twice, a minute apart: not a hiccup of the listing
                        say(name, f'{s} is gone: a new VM goes on from the last last.pt here')
                        _stop_tunnel(tstate)
                        launch(job)
                        if job.get('tunnel') and job.get('session'):
                            ensure_tunnel(name, job['session'], job['tunnel'], tstate)
                        gone = 0
                    continue
                gone = 0
                if job.get('tunnel'):
                    ensure_tunnel(name, s, job['tunnel'], tstate)
                age = (time.time()-job['starts'][-1]['time'])/3600
                allow_last = job_sync_last(job)
                if time.time()-synced >= job['every']:
                    last_every = job.get('last_every', LAST_EVERY)
                    need_last = allow_last and (bool(spare) or last_every <= 0 or (time.time()-last_synced >= last_every))
                    st, got = sync(job, s, sync_last=need_last, sync_eval=job_sync_eval(job))
                    synced = time.time()
                    if need_last and not spare:
                        last_synced = synced
                else:                                           # between syncs only whether it has ended: a VM idles less
                    st, got = rexec(s, job, STATUS, timeout=120), {}
                if st['exit'] is not None:
                    finish(job, s, st['exit']['code'])
                    return
                if not st['running']:                           # no exit written: the runner itself was ended
                    dead += 1
                    wait = 60
                    if dead >= 3:
                        job['revived'] = job.get('revived', 0)+1
                        save(job)
                        if job['revived'] > 2:
                            finish(job, s, None)
                            return
                        say(name, f'the command on {s} is not running and wrote no exit: started there again')
                        rexec(s, job, LAUNCH, timeout=900, RUNNER=RUNNER, PIPS=[], SRCS=srcs(job))
                        dead = 0
                    continue
                dead = 0
                # The next VM is asked for AHEAD hours before this one is too old, while this one goes on: it is stopped only
                # once the next is there (11-25: stopped first, then no card for over an hour and nothing trained).
                if age > job['max_hours']-AHEAD and not spare:
                    try:
                        vs, vg = new_vm(job, limit=300)
                        spare = job['spare'] = dict(session=vs, gpu=vg, time=time.time())
                        save(job)
                        say(name, f'{vs} ({vg}) is there for when {s} ({age:.1f} h) is stopped: at its next sync')
                        synced = 0.                             # the next round syncs
                        wait = 60
                    except RuntimeError as e:
                        if age > job['max_hours']:
                            say(name, f'{s} is {age:.1f} h old and no VM to go on with yet ({str(e)[-80:]}): it runs on')
                elif spare:
                    if (not allow_last) or any(k == 'run/last.pt' or k.endswith('/last.pt') for k in got) or time.time()-spare['time'] > 1800:
                        say(name, f'{s} is {age:.1f} h old: {spare["session"]} takes over')
                        _stop_tunnel(tstate)
                        stop_vm(job, s)
                        launch(job, (spare['session'], spare['gpu']))
                        if job.get('tunnel') and job.get('session'):
                            ensure_tunnel(name, job['session'], job['tunnel'], tstate)
                        last_synced = time.time()
                    else:
                        synced = 0.                             # for the next last.pt
                        wait = 60
        except Exception as e:                                  # the network, the VM: tried again next round
            say(name, f'watch: {type(e).__name__}: {str(e)[-800:]}')
            wait = min(wait, 120)
    finally:
        _stop_tunnel(tstate)


def resolve(ref):
    git = ['git', '-C', str(REPO)]
    subprocess.run(git+['fetch', '-q', 'origin', ref], capture_output=True)
    for r in (f'origin/{ref}', ref):
        p = subprocess.run(git+['rev-parse', '--verify', '-q', r+'^{commit}'], capture_output=True, text=True)
        if p.returncode == 0:
            return p.stdout.strip()
    raise SystemExit(f'no commit for {ref}')


def spawn_watch(name):
    if watcher(load(name)):
        return
    with open(ROOT/name/'watch.out', 'a') as out:
        p = subprocess.Popen([sys.executable, '-m', 'monitoring.colab_job', 'watch', name], cwd=REPO, stdin=subprocess.DEVNULL,
                             stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    print(f'watcher pid {p.pid}, log {ROOT/name/"watch.log"}')


def _validate_cmd_argv(cmd, *, context='command'):
    """Validate argv list BEFORE requesting any Colab VM (#554).

    Catches single-string shell commands passed after `--` (e.g. `"python3 -u -m aio.m4.train ..."`)
    which would otherwise pass directly to Popen([whole_string]) and fail with exit 127 AFTER
    acquiring a GPU, while preserving valid executable paths that legitimately contain spaces.
    """
    if not isinstance(cmd, (list, tuple)) or not cmd:
        raise SystemExit(f'{context}: empty or non-list argv: {cmd!r}')
    if not all(isinstance(x, str) and x != '' for x in cmd):
        raise SystemExit(f'{context}: every argv element must be a non-empty string: {cmd!r}')
    exe = cmd[0]
    if any(ch.isspace() for ch in exe):
        tokens = exe.split()
        looks_like_shell_cmd = (
            len(cmd) == 1
            or any(tok.startswith('-') for tok in tokens[1:])
            or tokens[0] in ('python', 'python3', 'bash', 'sh', 'env', 'uv', 'torchrun')
        )
        if looks_like_shell_cmd and not os.path.exists(exe):
            raise SystemExit(
                f'{context}: argv[0] looks like a quoted shell string with embedded arguments '
                f'({exe!r}); pass each argument separately after `--` (e.g. `-- python3 -u -m ...`) '
                f'so Popen executes the binary instead of failing with exit 127.'
            )
    return list(cmd)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='do', required=True)
    p = sub.add_parser('start', help='make the job (with a command) or start it again (without), and its watcher')
    p.add_argument('name')
    p.add_argument('--gpu', default='G4,A100', help='tried in this order: a GPU, CPU (none) or a TPU host V5E1 / V6E1; pick by the work')
    p.add_argument('--high-mem', action='store_true', help='with CPU: 8 cores, 51 GB (0.26 units an hour)')
    p.add_argument('--ref', default='main', help='branch or commit; the job keeps the commit it had at the start')
    p.add_argument('--put', action='append', default=[], help='a local file the command reads as {in}/NAME')
    p.add_argument('--pip', action='append', default=[], help='a package more to install on each VM')
    p.add_argument('--every', type=int, default=600, help='seconds between the watcher\'s rounds')
    p.add_argument('--last-every', type=int, default=LAST_EVERY,
                   help='seconds between heavy last.pt syncs (default 7200 = 2 h; disabled by default in --tunnel DiLoCo mode)')
    p.add_argument('--max-hours', type=float, default=23., help='a VM this old is replaced (Colab ends them at 24 h)')
    p.add_argument('--no-watch', action='store_true')
    p.add_argument('--pack', type=Path, help='instead of a command: a JSON list of {"name", "ref", "cmd"} run at once on the VM, '
                   'each in {run}=run/NAME on its own commit; one run alone leaves the G4 mostly idle')
    p.add_argument('--threads', type=int, help='OMP/MKL threads of each command')
    p.add_argument('--mps', action='store_true', help='NVIDIA MPS on the VM: the commands\' kernels share the GPU at once')
    p.add_argument('--sync-rows', action='store_true', help='also pull historical rowN.pt checkpoints (skipped by default to save Mac disk)')
    p.add_argument('--sync-last', dest='sync_last', action=argparse.BooleanOptionalAction, default=None,
                   help='pull heavy last.pt back to the Mac (default: True standalone, False in --tunnel DiLoCo mode)')
    p.add_argument('--sync-eval', dest='sync_eval', action=argparse.BooleanOptionalAction, default=None,
                   help='pull VM eval/row*.pt snapshots back to the Mac (default: True standalone, False in --tunnel DiLoCo mode)')
    p.add_argument('--no-ssh-xfer', action='store_true',
                   help='disable compressed binary SSH streaming for large files and use chunked contents API only')
    p.add_argument('--tunnel', type=int, default=0, help='reverse-forward Mac localhost:PORT into the Colab VM (e.g. 8770 for Elastic MuLoCo Hub)')
    p.add_argument('--grab-workers', type=int, default=3, help='concurrent keep-alive probe threads for fast GPU grabbing (default: 3)')
    p.add_argument('--grab-interval', type=float, default=0.35, help='per-worker delay between fast GPU probes in seconds (default: 0.35)')
    p.add_argument('--grab-timeout', type=float, default=45.0, help='per-request timeout in seconds for fast GPU grabbing (default: 45)')
    p.add_argument('--legacy-grab', action='store_true', help='use legacy sequential `colab new` CLI loop instead of fast grab_g4.py')
    for q in ('watch', 'sync', 'status', 'stop'):
        sp = sub.add_parser(q)
        sp.add_argument('name')
        if q == 'sync':
            sp.add_argument('--sync-rows', action='store_const', const=True, default=None,
                            help='also pull historical rowN.pt checkpoints for this sync')
            sp.add_argument('--no-last', action='store_true',
                            help='skip heavy last.pt during this manual sync (logs still sync)')
            sp.add_argument('--no-eval', action='store_true',
                            help='skip eval/row*.pt snapshots during this manual sync')
    argv = sys.argv[1:]
    cmd = argv[argv.index('--')+1:] if '--' in argv else []      # the command: all after --, with {run} and {in}
    a = ap.parse_args(argv[:argv.index('--')] if '--' in argv else argv)
    d = ROOT/a.name
    if a.do == 'start':
        if (d/'job.json').exists():
            if cmd:
                raise SystemExit(f'{a.name} is there ({d}): start it again without a command, or take another name')
            with lock(a.name):                                  # (not beside a watcher's own new VM)
                job = load(a.name)
                if job.get('pack'):
                    for item in job['pack']:
                        _validate_cmd_argv(item.get('cmd'), context=f"{a.name}[{item.get('name', '?')}]")
                else:
                    _validate_cmd_argv(job.get('cmd'), context=a.name)
                if not job.get('done') and job.get('session') and job['session'] in sessions():   # after the Mac was off: its watcher again
                    print(f'{a.name} runs on {job["session"]}')
                else:                                           # its watcher gets it a VM (11-23: a start that waited in the foreground for a G4 died with the shell it ran in)
                    job.pop('done', None)
                    job['fails'], job['session'] = 0, None
                    save(job)
                    print(f'{a.name}: its watcher gets it a VM')
            if not a.no_watch:
                spawn_watch(a.name)
            return
        else:
            if bool(cmd) == bool(a.pack):
                raise SystemExit('a command (after --) or --pack FILE, one of them')
            for x in ('in', 'run'):
                (d/x).mkdir(parents=True, exist_ok=True)
            pack = None
            if a.pack:
                pack = [dict(name=x['name'], commit=resolve(x['ref']), cmd=_validate_cmd_argv(x['cmd'], context=f"pack[{x['name']}]")) for x in json.loads(a.pack.read_text())]
                for x in pack:
                    x['src'] = f'src-{x["commit"][:9]}'
                    if not (d/f'{x["src"]}.tgz').exists():
                        subprocess.run(['git', '-C', str(REPO), 'archive', '--format=tar.gz', '-o', str(d/f'{x["src"]}.tgz'), x['commit']],
                                       check=True)
                commit = ','.join(sorted({x['commit'][:9] for x in pack}))
            else:
                cmd = _validate_cmd_argv(cmd, context=a.name)
                commit = resolve(a.ref)
                subprocess.run(['git', '-C', str(REPO), 'archive', '--format=tar.gz', '-o', str(d/'src.tgz'), commit], check=True)
            for f in a.put:
                shutil.copy2(Path(f).expanduser(), d/'in'/Path(f).name)
            job = dict(name=a.name, ref=a.ref, commit=commit, gpu=a.gpu, high_mem=a.high_mem, pip=a.pip, cmd=cmd, pack=pack,
                       threads=a.threads, mps=a.mps, every=a.every, max_hours=a.max_hours, sync_rows=a.sync_rows,
                       ssh_xfer=not a.no_ssh_xfer, starts=[], made=time.time())
            if a.tunnel:
                job['tunnel'] = int(a.tunnel)
            if a.sync_last is not None:
                job['sync_last'] = bool(a.sync_last)
            if a.sync_eval is not None:
                job['sync_eval'] = bool(a.sync_eval)
            if a.last_every != LAST_EVERY:
                job['last_every'] = a.last_every
            if a.grab_workers != 3:
                job['grab_workers'] = max(1, int(a.grab_workers))
            if abs(a.grab_interval - 0.35) > 1e-9:
                job['grab_interval'] = max(0.05, float(a.grab_interval))
            if abs(a.grab_timeout - 45.0) > 1e-9:
                job['grab_timeout'] = max(10.0, float(a.grab_timeout))
            if a.legacy_grab:
                job['legacy_grab'] = True
        job['session'] = None
        save(job)
        print(f'{a.name}: its watcher gets it a VM (watch.log)')
        if not a.no_watch:
            spawn_watch(a.name)
    elif a.do == 'watch':
        watch(a.name)
    elif a.do == 'sync':
        job = load(a.name)
        with lock(a.name):
            st, got = sync(
                job, job['session'],
                sync_rows=a.sync_rows,
                sync_last=False if a.no_last else None,
                sync_eval=False if a.no_eval else None,
            )
        print(json.dumps(dict(running=st['running'], exit=st['exit'], gpu=st['gpu'], came_back=sorted(got))))
    elif a.do == 'stop':
        job = load(a.name)
        with lock(a.name):
            if job.get('session'):
                try:
                    sync(job, job['session'])
                except Exception as e:
                    print(f'last sync: {e}')
                stop_vm(job, job['session'])
            job['done'] = dict(time=time.time(), code=None, stopped=True)
            save(job)
        say(a.name, f'stopped by hand; files in {d/"run"}')
    else:
        job = load(a.name)
        t = job['starts'][-1]['time'] if job['starts'] else job['made']
        print(f'{a.name}: commit {job["commit"] if job.get("pack") else job["commit"][:9]} ({job["ref"]}), VM {job.get("session")} ({len(job["starts"])} so far, '
              f'this one {(time.time()-t)/3600:.1f} h), watcher {watcher(job) or "none"}, '
              f'{"done "+json.dumps(job["done"]) if job.get("done") else "not done"}')
        if not job.get('done') and job.get('session'):
            try:
                st = rexec(job['session'], job, STATUS, timeout=120)
                print(f'  on the VM: running {st["running"]}, exit {st["exit"]}, GPU (MiB used, total, %) {st["gpu"]}')
            except RuntimeError as e:
                print(f'  VM: {e}')
        for f in ('job.log', 'run/metrics.jsonl'):
            if (d/f).exists():
                print(f'  {f}: '+(d/f).read_text(errors='replace').splitlines()[-1][:400] if (d/f).stat().st_size else f'  {f}: empty')
        print('  '+' | '.join(x.strip() for x in colab('usage', timeout=120).stdout.splitlines() if x.strip()))


if __name__ == '__main__':
    main()
