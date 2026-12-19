"""Publish https://m3rcyzzz.club/aio/ (bilingual English / 简体中文).

The page is the React app in monitoring/research-site, built to its dist/ folder
(`npm ci && npm run build` there; dist/ is committed so publishing needs no Node). `build`
copies dist/, the exam replays the notes list (--replay, else the live ones) and writes a fresh progress.json
(site_progress.py: curated notes and the training runs read from baolong over ssh).
`deploy` switches the site link atomically and removes the superseded release. If the new page does not load, the link goes back to
the previous release. Re-run both steps at every milestone (user request, 2026-11-02:
keep the site current).

  python -m experiments.shared_rl_view.publish_bilingual_site build  --work W --release R --host H [--baolong baolong|local] [--replay sim-replay.json ...]
  python -m experiments.shared_rl_view.publish_bilingual_site deploy --work W --release R --host H
`build` writes W/R for a local look; `deploy` uploads it. Python >= 3.10, no extra packages.
"""
import argparse
import hashlib
import re
import uuid
import json
import shutil
import sys
import subprocess
import time
import tarfile
from pathlib import Path

from . import site_i18n, site_progress

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'monitoring/research-site'
DIST = SOURCE / 'dist'
RELEASES = '/home/ubuntu/aio-releases'
LINK = '/home/ubuntu/decks/aio'
URL = 'https://m3rcyzzz.club/aio/'


def ssh(host, *cmd, timeout=180, **kw):
    return subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', host, *cmd], check=True, timeout=timeout, **kw)


def remote_python(host, code):
    try:
        r = ssh(host, 'python3', '-', input=code, text=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        if e.stderr:
            print(e.stderr.rstrip(), file=sys.stderr)
        raise
    return json.loads(r.stdout)


def note(problems, found):
    for pr in found:
        print(f"{pr['level']}: {pr['text']}", file=sys.stderr)
        problems.append(pr)


def write(path, data, ascii_only=False):
    # allow_nan=False: browsers refuse NaN/Infinity in JSON, so a non-finite number stops the build instead of the page
    path.write_text(json.dumps(data, ensure_ascii=ascii_only, separators=(',', ':'), allow_nan=False) + '\n', encoding='utf-8')


def strict_json(out):
    """Every JSON file in the release parses as browsers parse it: no NaN or Infinity (11-09, a -inf training
    return reached progress.json and the live page could not read it). Copied files are checked too."""
    def refuse(c):
        raise ValueError(f'{c} is not valid JSON for a browser')
    for f in sorted(out.rglob('*.json')):
        try:
            json.loads(f.read_text(encoding='utf-8'), parse_constant=refuse)
        except ValueError as e:
            sys.exit(f'{f.relative_to(out)}: {e}')


def build(a):
    work = Path(a.work); out = work / a.release
    if not (DIST / 'index.html').exists():
        sys.exit(f'{DIST} is missing: run `npm ci && npm run build` in {SOURCE}')
    work.mkdir(parents=True, exist_ok=True)
    live = remote_python(a.host, f"import json,pathlib;print(json.dumps(str(pathlib.Path({LINK!r}).resolve())))")
    name = Path(live).name
    assert name != a.release, 'release name is already live'
    with (work / 'live.tgz').open('wb') as f:
        ssh(a.host, 'tar', '-C', RELEASES, '-czf', '-', name, stdout=f)
    with tarfile.open(work / 'live.tgz') as tar:
        tar.extractall(work / 'live', **({'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}))
    old = work / 'live' / name
    previous_data = (old / 'progress.json').read_bytes()
    previous = json.loads(previous_data)
    progress = site_progress.build(a.baolong, previous)
    problems = progress['freshness']['problems']
    for pr in problems:
        print(f"{pr['level']}: {pr['text']}", file=sys.stderr)
    if any(pr['level'] == 'error' for pr in problems) and not a.allow_stale:
        sys.exit('refusing to build: the page would show out-of-date text (see the errors above; --allow-stale overrides)')
    shutil.copytree(DIST, out)  # fails if the release folder exists
    # the exam replays the page lists (notes `replays`, research_site_sim_replay): a file given with --replay, else the live one
    given = {Path(f).name: Path(f) for f in a.replay or []}
    names = [r['file'] for r in progress.get('replays') or []]
    assert set(given) <= set(names), f'--replay files not listed in the notes replays: {sorted(set(given) - set(names))}'
    for rep in names:
        src = given.get(rep) or old / rep
        if not src.exists():
            print(f'warning: replay {rep} is neither given nor live; the page shows it as unavailable', file=sys.stderr)
            continue
        d = json.loads(src.read_text(encoding='utf-8'))
        assert d.get('version') == 1 and d.get('process') == 'sim', f'{src} is not a replay of the core (research_site_sim_replay)'
        site_i18n.missing_zh(d, rep)
        write(out / rep, d, ascii_only=True)
    site_i18n.missing_zh(progress, 'progress.json')
    write(out / 'progress.json', progress)
    if getattr(a, 'train_status', None):
        ts_data = json.loads(Path(a.train_status).read_text(encoding='utf-8'))
        write(out / 'train-status.json', ts_data)
    html = (out / 'index.html').read_text(encoding='utf-8')
    assert 'RELEASE_ID' in html and 'UPDATE_TIME_ISO' in html, 'dist/index.html lacks the release placeholders'
    (out / 'index.html').write_text(html.replace('RELEASE_ID', a.release).replace('UPDATE_TIME_ISO', progress['generated_at']), encoding='utf-8')
    site_i18n.missing_tr(SOURCE / 'src')
    strict_json(out)
    files = sorted(str(p.relative_to(out)) for p in out.rglob('*') if p.is_file())
    manifest = dict(release=a.release, base=name, base_progress_sha256=hashlib.sha256(previous_data).hexdigest(),
                    scope='Research site: React page (dist), exam replays, progress.json',
                    training_through=progress['training_through'], files=files)
    (out / 'publication-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    # A checkout with umask 077 must not make the public release unreadable by the web server.
    out.chmod(0o755)
    for item in out.rglob('*'):
        item.chmod(0o755 if item.is_dir() else 0o644)
    print(json.dumps(dict(built=str(out), base=name, training_through=progress['training_through'], freshness=progress['freshness']['blocks'],
                          runs={r['id']: [(s['seed'], s['state'], s['samples']) for s in r['seeds']] for r in progress['runs']},
                          files=files)))


def live_check(release, tries=3, wait=5, run=subprocess.run, sleep=time.sleep):
    """The new index.html is served (it names its release). Retried: the site's tunnel sometimes
    stalls one response for 40 s (11-03), and a single stall must not roll back a good release."""
    for i in range(tries):
        try:
            # curl, not urllib: macOS Python may lack CA certificates. The query string skips
            # any CDN copy of the old file.
            r = run(['curl', '-fsS', '--max-time', '30', '-H', 'Cache-Control: no-cache',
                     f'{URL}index.html?release={release}'], capture_output=True, check=True)
            assert f'content="{release}"'.encode() in r.stdout, 'the site still serves the old page'
            return
        except Exception as e:
            if i == tries-1:
                raise
            print(f'live check {i+1}/{tries} failed ({type(e).__name__}); retrying in {wait} s', file=sys.stderr)
            sleep(wait)


def deploy(a):
    work = Path(a.work); out = work / a.release
    manifest = json.loads((out / 'publication-manifest.json').read_text(encoding='utf-8'))
    if manifest['release'] != a.release or manifest['base'] == a.release:
        raise ValueError('Build a new release before deploying')
    base_digest = manifest['base_progress_sha256']
    digest = hashlib.sha256((out / 'progress.json').read_bytes()).hexdigest()
    archive = work / (a.release + '.tar.gz')
    with tarfile.open(archive, 'w:gz') as tar:
        tar.add(out, arcname=a.release)
    upload = f'/home/ubuntu/{uuid.uuid4().hex}-{archive.name}'
    subprocess.run(['scp', '-o', 'BatchMode=yes', str(archive), f'{a.host}:{upload}'], check=True, timeout=180)
    # Serialize each mutation on the release directory. A newer deploy or an
    # in-place progress update invalidates this build, including during live checks.
    guard = f'''
import fcntl,hashlib,json,os,pathlib,shutil,tarfile
root=pathlib.Path({RELEASES!r})
link=pathlib.Path({LINK!r})
old=root/{manifest['base']!r}
new=root/{a.release!r}
fd=os.open(root,os.O_RDONLY)
fcntl.flock(fd,fcntl.LOCK_EX)
def require_live(path,digest):
    if (path.parent!=root or not link.is_symlink() or link.resolve()!=path
            or hashlib.sha256((path/'progress.json').read_bytes()).hexdigest()!=digest):
        raise SystemExit('Live release changed since build or switch. Refusing to modify it.')
def activate(target):
    tmp=link.with_name('aio.next')
    if tmp.is_symlink():tmp.unlink()
    tmp.symlink_to(target)
    os.replace(tmp,link)
'''
    switched = remote_python(a.host, guard + f'''
up=pathlib.Path({upload!r})
try:
    require_live(old,{base_digest!r})
    if new.parent!=root or new.exists() or new.is_symlink():
        raise SystemExit('Release destination is not a new directory')
    with tarfile.open(up) as t:
        t.extractall(root,**({{'filter':'data'}} if hasattr(tarfile,'data_filter') else {{}}))
finally:
    up.unlink(missing_ok=True)
live_status=old/'train-status.json'
if live_status.is_file() and not (new/'train-status.json').is_file():shutil.copy2(live_status,new/'train-status.json')
require_live(old,{base_digest!r})
activate(new)
print(json.dumps(dict(previous=str(old),live=str(new))))
''')
    try:
        live_check(a.release)
    except Exception:
        remote_python(a.host, guard + f'''
require_live(new,{digest!r})
if not old.is_dir() or old.is_symlink():
    raise SystemExit('Previous release no longer available for rollback')
activate(old)
shutil.rmtree(new)
print(json.dumps(dict(rolled_back_to=str(link.resolve()))))
''')
        raise
    retired = remote_python(a.host, guard + f'''
require_live(new,{digest!r})
removed=None
if old.parent==root and old!=new and old.is_dir() and not old.is_symlink():
    if hashlib.sha256((old/'progress.json').read_bytes()).hexdigest()=={base_digest!r}:
        shutil.rmtree(old)
        removed=str(old)
print(json.dumps(dict(live=str(new),removed=removed,remaining=sorted(p.name for p in root.iterdir()))))
''')
    print(json.dumps(dict(switched, **retired)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['build', 'deploy'])
    p.add_argument('--work', required=True); p.add_argument('--release', required=True)
    p.add_argument('--host', required=True, help='ssh destination of the site server, e.g. user@host')
    p.add_argument('--baolong', default='baolong', help="ssh destination of the training machine, or 'local' when publishing on it (build only)")
    p.add_argument('--allow-stale', action='store_true', help='build even when the notes are behind the data (build only)')
    p.add_argument('--replay', action='append', help='an exam replay from research_site_sim_replay, named as in the notes replays (repeatable; build only; default: keep the live one)')
    p.add_argument('--train-status', default='', help='optional fresh train-status.json to bundle into the release instead of inheriting the previous release copy (build only)')
    a = p.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', a.release):
        p.error('Choose a release name containing only letters, digits, dots, underscores and dashes')
    {'build': build, 'deploy': deploy}[a.command](a)
