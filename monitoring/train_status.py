"""The training runs' progress for the research site's progress bars: rows done of the planned rows, time per row, when
each run should end. Standard library only; runs on the Mac next to the Colab watchers.

  python3 -m monitoring.train_status                                   # print train-status.json
  python3 -m monitoring.train_status --workers guomao,baolong          # include local WSL2 GPU workers (10 s timeout)
  python3 -m monitoring.train_status --push HOST --every 600           # keep the live site's copy current

Reads every job in ~/colab-runs (AIO_COLAB_ROOT): job.json (the command, or the pack's commands, and the starts), each
run's metrics.jsonl (one line per row: iter, t_row, hours), optional sidecar eval.jsonl / best_eval.json, and the job's
end. When --workers is given, polls each remote WSL2 host with a 10 s timeout and gracefully falls back to cached stale
entries if a host is temporarily unreachable. --push writes the file into the live release on the server (HOST:DEST,
a temporary name, then a rename), so the page shows it without a new release; a deploy carries the live copy into the
new release.
"""
import argparse, base64, json, math, os, re, shlex, subprocess, sys, time
from datetime import datetime
from pathlib import Path

from aio.frozen_eval import verify_frozen_eval_manifest

ROOT = Path(os.environ.get('AIO_COLAB_ROOT', Path.home()/'colab-runs'))
DEST = '/home/ubuntu/decks/aio/train-status.json'
# Match the default --hours of each trainer unless the launcher overrides it.
TRAIN_HOURS = {'aio.train': 2., 'aio.nodiff_train': 24., 'aio.dense_train': 2.5,
               'aio.dense_v3_train': 36., 'aio.m2_train': 48., 'aio.m3_train': 72.}
TRAIN_MODULES = tuple(TRAIN_HOURS) + ('aio.m4.train',)
# Match aio.dense_train's frozen suites without importing the GPU training stack.
CANARY_SUITES = {'synth-12x5', 'shift-12x5', 'fault-12x5', 'unpaired-12x5', 'mech-heldout'}
MAIN_7_SUITES = (
    'synth-12x5', 'synth-24x10', 'synth-48x20',
    'shift-12x5', 'fault-12x5', 'mech-heldout', 'mech-industrial',
)
BLIND_UNPAIRED_SUITE = 'unpaired-12x5'
CANONICAL_8_SUITES = MAIN_7_SUITES + (BLIND_UNPAIRED_SUITE,)
FULL_SUITES = set(CANONICAL_8_SUITES)
WORKER_TIMEOUT = 15.0
WORKER_SSH_OPTS = (
    '-o', 'KexAlgorithms=curve25519-sha256',
    '-o', 'Ciphers=aes128-gcm@openssh.com',
    '-o', 'MACs=hmac-sha2-256',
    '-o', 'HostKeyAlgorithms=ssh-ed25519',
)
WORKER_WSL = {
    'guomao': ('Ubuntu-24.04', 'root'),
}
WORKER_WINDOWS = {
    'baolong': (r'D:\codebase\AIOGym2\.venv\Scripts\python.exe', (r'D:\aiogym2-runs',)),
}
WORKER_RUNS_ROOT = '/root/aio-runs'
WORKER_RUNS_ROOTS = ('/root/aio-runs', '/mnt/d/aiogym2-runs')


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _is_train_cmd(cmd):
    toks = words(cmd) if isinstance(cmd, str) else [str(t) for t in (cmd or ())]
    cleaned = [t.strip('\'"`;|&') for t in toks]
    if any(m in cleaned for m in TRAIN_MODULES):
        return True
    for i, tok in enumerate(cleaned):
        if tok == '-m' and i + 1 < len(cleaned) and cleaned[i + 1] in TRAIN_MODULES:
            return True
        if re.search(r'(?:^|/)aio/(?:m[234]/)?train\.py$', tok):
            return True
        if re.search(r'(?:^|/)run_m[234][^/]*\.py$', tok):
            return True
    return False


def _hours_limit(cmd):
    cap = flag(cmd, '--hours')
    if cap is not None:
        return cap
    h = next((v for m, v in TRAIN_HOURS.items() if m in cmd), None)
    if h is not None:
        return h
    if any(re.search(r'(?:^|/)run_m[23][^/]*\.py$', str(tok)) for tok in cmd):
        return 72.
    return None


def _row_t_row(r):
    if not isinstance(r, dict):
        return None
    if _finite(r.get('t_row')):
        return float(r['t_row'])
    dr, du = r.get('dt_roll'), r.get('dt_upd')
    if _finite(dr) and _finite(du):
        return float(dr) + float(du)
    return None


def _row_hours(r):
    if not isinstance(r, dict):
        return None
    if _finite(r.get('hours')):
        return float(r['hours'])
    if _finite(r.get('elapsed_min')):
        return round(float(r['elapsed_min']) / 60.0, 4)
    if _finite(r.get('elapsed_s')):
        return round(float(r['elapsed_s']) / 3600.0, 4)
    return None


def _row_elapsed_s(r):
    if not isinstance(r, dict):
        return None
    if _finite(r.get('elapsed_s')):
        return round(float(r['elapsed_s']), 3)
    if _finite(r.get('elapsed_min')):
        return round(float(r['elapsed_min']) * 60.0, 3)
    if _finite(r.get('hours')):
        return round(float(r['hours']) * 3600.0, 3)
    return None


def _parse_epoch_ts(v):
    if _finite(v) and float(v) > 1e9:
        return float(v)
    if isinstance(v, str) and v.strip():
        s = v.strip()
        if s.endswith('Z'):
            s = s[:-1] + '+00:00'
        try:
            dt = datetime.fromisoformat(s)
            ts = dt.timestamp()
            if math.isfinite(ts) and ts > 1e9:
                return float(ts)
        except ValueError:
            pass
    return None


def _row_progress_time(r, latest_start=None):
    """Best-effort training progress epoch time (distinct from local file sync mtime)."""
    if isinstance(r, dict):
        for k in ('progress_time', 'ts', 'timestamp', 'time', 'wall_time', 'at'):
            ep = _parse_epoch_ts(r.get(k))
            if ep is not None:
                return round(ep)
        el = _row_elapsed_s(r)
        if el is not None and el >= 0.0 and _finite(latest_start) and float(latest_start) > 1e9:
            return round(float(latest_start) + float(el))
    return None


def _row_step(r):
    if not isinstance(r, dict):
        return None
    for k in ('iter', 'step', 'row'):
        if _finite(r.get(k)):
            return int(r[k])
    return None


def _estimate_t_row(rows):
    t = [v for r in rows if (v := _row_t_row(r)) is not None]
    if t:
        return sum(t) / len(t)
    # M.4 metrics.jsonl records (step, elapsed_s); compute median/mean per-step delta ignoring long sleep gaps.
    dts = []
    for a, b in zip(rows, rows[1:]):
        sa, sb = _row_step(a), _row_step(b)
        ea, eb = a.get('elapsed_s'), b.get('elapsed_s')
        if sa is not None and sb is not None and sb > sa and _finite(ea) and _finite(eb):
            dt_step = (float(eb) - float(ea)) / (sb - sa)
            if 0.0 < dt_step < 1800.0:
                dts.append(dt_step)
    return (sum(dts) / len(dts)) if dts else None


def _total_rows(cmd):
    for opt in ('--rows', '--iters', '--max-iters'):
        v = flag(cmd, opt, int)
        if v is not None:
            return None if v >= 10**8 else v
    return None


def words(cmd):
    """cmd's words, a `bash -c "..."` script split too (a resumed run's command is one)."""
    if isinstance(cmd, str):
        cmd = [cmd]
    out = []
    for x in cmd or ():
        s = str(x)
        out += s.split() if ' ' in s else [s]
    return out


def flag(cmd, name, kind=float):
    for i, x in enumerate(cmd):
        if x == name and i+1 < len(cmd):
            return kind(cmd[i+1])
        if x.startswith(name+'='):
            return kind(x.split('=', 1)[1])
    return None


def tail(path, n=20):
    """The last n rows of a metrics.jsonl (a half-written last line is skipped)."""
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            size = f.tell()
            for chunk_bytes in (256 * 1024, 1024 * 1024, size):
                f.seek(max(0, size - chunk_bytes))
                lines = f.read().decode('utf-8', 'replace').splitlines()
                rows = []
                for x in lines:
                    if not x.strip():
                        continue
                    try:
                        r = json.loads(x)
                    except ValueError:
                        continue
                    if isinstance(r, dict) and any(k in r for k in ('iter', 'step', 'row')) and 'final' not in r:
                        rows.append(r)
                if len(rows) >= n or chunk_bytes >= size:
                    return rows[-n:]
    except OSError:
        return []
    return []


def _suite_score(v):
    if isinstance(v, dict):
        return v.get('pts') if _finite(v.get('pts')) else v.get('score')
    return v


def _is_tracks_eval_record(rec):
    if not isinstance(rec, dict):
        return False
    tracks = rec.get('tracks')
    if not isinstance(tracks, dict) or not tracks:
        return False
    if isinstance(rec.get('summary'), dict):
        return True
    return bool(set(tracks.keys()) & FULL_SUITES)


def _raw_track_metrics(tval):
    """Extract raw_loss, safe_rate, trip_rate from a RAW_ONLY / non-normalizable track entry."""
    raw_loss = None
    if _finite(tval.get('loss')):
        raw_loss = round(float(tval['loss']), 4)
    elif _finite(tval.get('raw_loss')):
        raw_loss = round(float(tval['raw_loss']), 4)

    safe_pct = round(float(tval['safe']), 2) if _finite(tval.get('safe')) else None
    if _finite(tval.get('safe_rate')):
        sr_val = float(tval['safe_rate'])
        safe_rate = round(sr_val / 100.0 if sr_val > 1.0 else sr_val, 4)
    elif safe_pct is not None:
        safe_rate = round(safe_pct / 100.0, 4)
    else:
        safe_rate = None

    trip_rate = None
    if _finite(tval.get('trip_rate')):
        tr_val = float(tval['trip_rate'])
        trip_rate = round(tr_val / 100.0 if tr_val > 1.0 else tr_val, 4)
    elif isinstance(tval.get('tripped_units'), list) and _finite(tval.get('n_units')) and int(tval['n_units']) > 0:
        trip_rate = round(len(tval['tripped_units']) / float(tval['n_units']), 4)
    elif safe_rate is not None:
        trip_rate = round(max(0.0, 1.0 - safe_rate), 4)

    out = {
        'status': str(tval.get('status') or 'raw_only'),
        'raw_loss': raw_loss,
        'safe_rate': safe_rate,
        'trip_rate': trip_rate,
    }
    if safe_pct is not None:
        out['safe_pct'] = safe_pct
    if _finite(tval.get('in_spec_pct')):
        out['in_spec_pct'] = round(float(tval['in_spec_pct']), 2)
    if _finite(tval.get('action_tv')):
        out['action_tv'] = round(float(tval['action_tv']), 4)
    if _finite(tval.get('n_units')):
        out['n_units'] = int(tval['n_units'])
    if isinstance(tval.get('tripped_units'), list):
        out['tripped_units'] = list(tval['tripped_units'])
    if isinstance(tval.get('failed_units'), list):
        out['failed_units'] = list(tval['failed_units'])
    if tval.get('norm_reason'):
        out['norm_reason'] = str(tval['norm_reason'])
    return out


def summarize_tracks_eval(rec):
    """Parse the new `tracks + summary` 8-track eval JSON honestly (#554).

    Always verifies the locked frozen-pack manifest via `aio.frozen_eval.verify_frozen_eval_manifest`
    (never trusting `summary` or track names/numbers alone). Any unverified, ad-hoc `--with-anchors`,
    or small-sample run returns `official_comparable=False, diagnostic_only=True, scope='diagnostic',
    pts=None` with null official means so it can never fill official scores or compete for best.

    For manifest-verified runs, distinguishes:
      - `tracks_completed` vs `tracks_total` (8 canonical tracks)
      - `normalizable_main_tracks` (out of 7 main tracks, excluding blind `unpaired-12x5`)
      - `partial_main_mean` + explicit `partial_main_denom` (e.g. `"6/7"`)
      - `main_7_mean` (`None` / JSON `null` whenever incomplete or any main track is RAW_ONLY)
      - `all_8_mean` (`None` / JSON `null` whenever incomplete or any track is RAW_ONLY)
      - blind `unpaired-12x5` separately from main tracks (`unpaired_score` & `unpaired`)
      - `raw_only_tracks` reporting `raw_loss`, `safe_rate`, `trip_rate` without polluting means
    """
    if not _is_tracks_eval_record(rec):
        return None
    tracks = rec['tracks']
    summary = rec.get('summary') if isinstance(rec.get('summary'), dict) else {}
    mv = verify_frozen_eval_manifest(rec)
    official_comparable = bool(mv['official_comparable'])
    diagnostic_only = bool(mv['diagnostic_only'])

    scored_map = {}
    raw_only_map = {}
    unreadable = []
    completed_canonical = set()

    for tname, tval in tracks.items():
        if not isinstance(tval, dict):
            continue
        st = str(tval.get('status') or '').lower()
        sc = _suite_score(tval)
        if st == 'unreadable':
            unreadable.append(str(tname))
            continue
        if st != 'raw_only' and _finite(sc):
            scored_map[str(tname)] = float(sc)
            if tname in FULL_SUITES:
                completed_canonical.add(str(tname))
        elif st in ('raw_only', 'raw') or _finite(tval.get('loss')) or _finite(tval.get('raw_loss')):
            raw_only_map[str(tname)] = _raw_track_metrics(tval)
            if tname in FULL_SUITES:
                completed_canonical.add(str(tname))

    main_total = len(MAIN_7_SUITES)
    tracks_total = len(CANONICAL_8_SUITES)
    tracks_completed = len(completed_canonical)

    if not official_comparable:
        out = {
            'schema': 'tracks_summary_v1',
            'official_comparable': False,
            'diagnostic_only': True,
            'manifest_version': None,
            'manifest_reasons': list(mv['reasons']),
            'verified_tracks': list(mv['verified_tracks']),
            'scope': 'diagnostic',
            'pts': None,
            'complete_8_tracks': False,
            'tracks_completed': int(tracks_completed),
            'tracks_total': int(tracks_total),
            'normalizable_main_tracks': 0,
            'main_tracks_total': int(main_total),
            'main_7_mean': None,
            'all_8_mean': None,
            'partial_main_mean': None,
            'partial_main_denom': None,
            'unpaired_score': None,
            'unpaired': None,
            'scored_tracks': [],
            'raw_only_tracks': raw_only_map,
            'missing_tracks': [t for t in CANONICAL_8_SUITES if t not in completed_canonical],
            'sizes': {},
        }
        if unreadable:
            out['unreadable_tracks'] = unreadable
        st_val = _record_step(rec)
        if st_val is not None:
            out['iter'] = st_val
        if _finite(rec.get('evaluated_at')):
            out['at'] = round(float(rec['evaluated_at']))
        return out

    scored_main_names = [t for t in MAIN_7_SUITES if t in scored_map]
    normalizable_main = len(scored_main_names)

    has_unpaired_scored = BLIND_UNPAIRED_SUITE in scored_map
    unpaired_score = round(scored_map[BLIND_UNPAIRED_SUITE], 2) if has_unpaired_scored else None
    unpaired_info = None
    if BLIND_UNPAIRED_SUITE in tracks and isinstance(tracks[BLIND_UNPAIRED_SUITE], dict):
        u_raw = tracks[BLIND_UNPAIRED_SUITE]
        unpaired_info = _raw_track_metrics(u_raw)
        unpaired_info['score'] = unpaired_score

    summary_blocks_full = (
        summary.get('complete_8_tracks') is False
        or summary.get('complete') is False
        or bool(summary.get('is_partial_suite_subset'))
        or bool(summary.get('duplicate_tracks'))
    )
    has_raw_only_canonical = any(t in raw_only_map for t in CANONICAL_8_SUITES)
    complete_8 = (
        official_comparable
        and normalizable_main == main_total
        and has_unpaired_scored
        and not has_raw_only_canonical
        and not unreadable
        and not summary_blocks_full
    )

    if complete_8:
        main_7_vals = [scored_map[t] for t in MAIN_7_SUITES]
        main_7_mean = round(sum(main_7_vals) / float(main_total), 2)
        all_8_mean = round((sum(main_7_vals) + scored_map[BLIND_UNPAIRED_SUITE]) / float(tracks_total), 2)
        partial_main_mean = None
        partial_main_denom = None
    else:
        main_7_mean = None
        all_8_mean = None
        if scored_main_names:
            partial_main_mean = round(
                sum(scored_map[t] for t in scored_main_names) / float(normalizable_main), 2
            )
            partial_main_denom = f'{normalizable_main}/{main_total}'
        else:
            partial_main_mean = None
            partial_main_denom = f'0/{main_total}'

    out = {
        'schema': 'tracks_summary_v1',
        'official_comparable': True,
        'diagnostic_only': diagnostic_only,
        'manifest_version': mv['manifest_version'],
        'verified_tracks': list(mv['verified_tracks']),
        'complete_8_tracks': bool(complete_8),
        'tracks_completed': int(tracks_completed),
        'tracks_total': int(tracks_total),
        'normalizable_main_tracks': int(normalizable_main),
        'main_tracks_total': int(main_total),
        'main_7_mean': main_7_mean,
        'all_8_mean': all_8_mean,
        'partial_main_mean': partial_main_mean,
        'partial_main_denom': partial_main_denom,
        'unpaired_score': unpaired_score,
        'unpaired': unpaired_info,
        'scored_tracks': [t for t in CANONICAL_8_SUITES if t in scored_map]
        + [t for t in scored_map if t not in FULL_SUITES],
        'raw_only_tracks': raw_only_map,
        'missing_tracks': [t for t in CANONICAL_8_SUITES if t not in completed_canonical],
        'sizes': {k: round(v, 2) for k, v in scored_map.items()},
    }
    if unreadable:
        out['unreadable_tracks'] = unreadable
    st_val = _record_step(rec)
    if st_val is not None:
        out['iter'] = st_val
    if _finite(rec.get('evaluated_at')):
        out['at'] = round(float(rec['evaluated_at']))
    return out


def _eval_result(rec):
    """Return a comparable scope and score, or None for incomplete/diagnostic evaluations."""
    if not isinstance(rec, dict):
        return None
    if _is_tracks_eval_record(rec):
        parsed = summarize_tracks_eval(rec)
        if (
            parsed
            and parsed.get('official_comparable') is True
            and parsed['complete_8_tracks']
            and _finite(parsed.get('main_7_mean'))
        ):
            return 'full_8', float(parsed['main_7_mean'])
        return None
    if rec.get('complete', True) is not True:
        return None
    if rec.get('partial') or rec.get('status') == 'partial' or rec.get('kind') in ('partial', 'dev_val'):
        return None
    bench = rec.get('kind') == 'bench' or 'classical_pathologies' in rec
    if bench or 'main_mean' in rec:
        suites = rec.get('suites')
        if not _finite(rec.get('main_mean')) or not isinstance(suites, dict) or not suites:
            return None
        if not all(_finite(_suite_score(v)) for v in suites.values()):
            return None
        if suites.keys() == FULL_SUITES:
            scope = 'full_8'
        elif suites.keys() == CANARY_SUITES and rec.get('complete') is True:
            scope = 'canary_5'
        elif bench or 'complete' in rec:
            # Before the completion flag, a partial eight-track M.2 evaluation
            # could have exactly the same keys as a five-track canary.
            return None
        else:
            scope = 'legacy'  # Older Dense logs used variable suite sets.
        return scope, float(rec['main_mean'])
    if _finite(rec.get('pts')):
        return 'sidecar', float(rec['pts'])
    val = rec.get('val')
    if isinstance(val, dict) and _finite(val.get('pts')):
        return 'sidecar', float(val['pts'])
    return None


def summarize_eval_records(rows, best_doc=None):
    """Report the latest valid score and the best score from the same evaluation scope."""
    latest = None
    best = {}
    latest_tracks_official_partial = None
    latest_tracks_diagnostic = None
    for r in rows or ():
        if _is_tracks_eval_record(r):
            tp = summarize_tracks_eval(r)
            if tp is not None and not tp['complete_8_tracks']:
                if tp.get('official_comparable') is True:
                    latest_tracks_official_partial = tp
                else:
                    latest_tracks_diagnostic = tp
        result = _eval_result(r)
        if result is None:
            continue
        scope, pts = result
        latest = r
        key = (scope, str(r.get('best_main_id') or ''))
        step_r = _record_step(r)
        if key not in best or pts > best[key][0]:
            best[key] = pts, step_r
    if _is_tracks_eval_record(best_doc):
        tp_best = summarize_tracks_eval(best_doc)
        if tp_best is not None and not tp_best['complete_8_tracks']:
            if tp_best.get('official_comparable') is True and latest_tracks_official_partial is None:
                latest_tracks_official_partial = tp_best
            elif tp_best.get('official_comparable') is not True and latest_tracks_diagnostic is None:
                latest_tracks_diagnostic = tp_best
    saved = _eval_result(best_doc)
    if latest is None:
        if saved is None:
            if latest_tracks_official_partial is not None:
                out_p = dict(latest_tracks_official_partial)
                out_p['scope'] = 'tracks_raw_only' if out_p['raw_only_tracks'] else 'tracks_partial'
                return out_p
            if latest_tracks_diagnostic is not None:
                out_d = dict(latest_tracks_diagnostic)
                out_d['scope'] = 'diagnostic'
                out_d['pts'] = None
                return out_d
            return None
        latest = best_doc
        scope, pts = saved
        key = (scope, str(latest.get('best_main_id') or ''))
        best[key] = pts, _record_step(latest)
    elif (saved is not None and (saved[0], str(best_doc.get('best_main_id') or '')) == key
          and saved[1] > best[key][0]):
        best[key] = saved[1], _record_step(best_doc)
    best_pts, best_iter = best[key]
    out = {'pts': round(pts, 2), 'best_pts': round(best_pts, 2)}
    if scope != 'sidecar':
        out['scope'] = scope
    parsed_tracks = summarize_tracks_eval(latest) if _is_tracks_eval_record(latest) else None
    if parsed_tracks is not None:
        out.update(parsed_tracks)
        out['main_tracks'] = parsed_tracks['normalizable_main_tracks']
    elif scope in ('canary_5', 'full_8'):
        # unpaired-12x5 is reported separately and excluded from main_mean.
        out['main_tracks'] = len(latest['suites']) - 1
    latest_step = _record_step(latest)
    if latest_step is not None:
        out['iter'] = int(latest_step)
    if best_iter is not None:
        out['best_iter'] = int(best_iter)
    if _finite(latest.get('evaluated_at')):
        out['at'] = round(float(latest['evaluated_at']))
    vs = latest.get('val_sizes') or latest.get('suites')
    if isinstance(vs, dict):
        sz = {str(k): round(float(p), 2) for k, v in vs.items() if _finite(p := _suite_score(v))}
        if sz:
            out['sizes'] = sz
    fam = latest.get('famexam')
    if isinstance(fam, dict) and _finite(fam.get('mean')):
        out['famexam_mean'] = round(float(fam['mean']), 2)
    return out


def _record_step(rec):
    if not isinstance(rec, dict):
        return None
    for k in ('iter', 'step', 'checkpoint_step', 'row'):
        if _finite(rec.get(k)):
            return int(rec[k])
    return None


def _wall_spent_hours(run_dir):
    """Sum cumulative GPU hours across all contiguous attempt segments in `wall.jsonl` (#505)."""
    p = Path(run_dir) / 'wall.jsonl'
    if not p.exists():
        return None
    total_s = 0.0
    cur_first = None
    cur_elapsed = 0.0
    saw_any = False
    try:
        for line in p.read_text(encoding='utf-8', errors='replace').splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not isinstance(r, dict) or not _finite(r.get('elapsed')):
                continue
            el = float(r['elapsed'])
            first = r.get('first')
            if not saw_any:
                cur_first = first
                cur_elapsed = el
                saw_any = True
            elif (first is not None and first != cur_first) or (el + 1e-6 < cur_elapsed):
                total_s += cur_elapsed
                cur_first = first
                cur_elapsed = el
            else:
                cur_elapsed = max(cur_elapsed, el)
    except OSError:
        return None
    if not saw_any:
        return None
    total_s += cur_elapsed
    return round(total_s / 3600.0, 4)


def _load_sync_attempt(job_dir):
    p = Path(job_dir) / 'sync_attempt.json'
    if not p.exists():
        return None
    try:
        obj = json.loads(p.read_text(encoding='utf-8'))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def _extract_dev_eval_metrics(rows, eval_rows=None, max_step=None):
    """Extract latest M.4 dev-val selection metrics (`dev_score`, `dev_hflash_score`, etc.)."""
    cand = None
    for src in (rows or (), eval_rows or ()):
        for r in src:
            if not isinstance(r, dict):
                continue
            if not any(_finite(r.get(k)) for k in ('dev_score', 'dev_hflash_score', 'dev_combined_score')):
                continue
            st = _record_step(r)
            if max_step is not None and st is not None and st > int(max_step):
                continue
            if cand is None:
                cand = r
            else:
                st_c = _record_step(cand)
                if st is not None and (st_c is None or st >= st_c):
                    cand = r
    if cand is None:
        return {}
    out = {}
    for k in ('dev_score', 'dev_hflash_score', 'dev_combined_score', 'best_dev', 'best_hflash'):
        if _finite(cand.get(k)):
            out[k] = round(float(cand[k]), 6)
    for k in ('best_step', 'best_hflash_step'):
        if _finite(cand.get(k)):
            out[k] = int(cand[k])
    st_ev = _record_step(cand)
    if st_ev is not None:
        out['dev_eval_step'] = int(st_ev)
    return out


def _read_eval_rows(run_dir, max_step=None):
    d = Path(run_dir)
    rows = []
    for fname in ('eval.jsonl', 'eval_history.jsonl'):
        eval_log = d / fname
        if eval_log.exists():
            try:
                for line in eval_log.read_text(encoding='utf-8', errors='replace').splitlines():
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(r, dict):
                        if max_step is not None:
                            st = _record_step(r)
                            if st is not None and st > int(max_step):
                                continue
                        rows.append(r)
            except OSError:
                pass
    return rows


def eval_summary(run_dir, max_step=None):
    """Read sidecar eval.jsonl / eval_history.jsonl / best_eval.json / hflash_eval.json without touching metrics.jsonl.

    When `max_step` is provided (e.g. after a resumed attempt rolled back to an earlier checkpoint),
    eval records strictly beyond `max_step` are excluded so stale post-rollback suffixes cannot
    contaminate active selection readouts (#505).
    """
    d = Path(run_dir)
    rows = _read_eval_rows(d, max_step=max_step)
    best_doc = None
    for fname in ('best_eval.json', 'hflash_eval.json'):
        best_file = d / fname
        if best_file.exists():
            try:
                cand = json.loads(best_file.read_text(encoding='utf-8'))
                if isinstance(cand, dict):
                    st = _record_step(cand)
                    if max_step is None or st is None or st <= int(max_step):
                        best_doc = cand
                        break
            except (OSError, ValueError):
                pass
    return summarize_eval_records(rows, best_doc)


def exits(job):
    """Each command's exit code from the job's job.log ('[name] exit N'; 'exit N' for a single command)."""
    out = {}
    try:
        lines = (ROOT/job/'job.log').read_text(errors='replace').splitlines()
    except OSError:
        return out
    for x in lines:
        m = re.match(r'\S+ (?:\[([^\]]+)\] )?exit (-?\d+)$', x)
        if m:
            out[m.group(1) or ''] = int(m.group(2))
    return out


def run_status(job, sub, now, keep_h=24.):
    name, cmd = sub.get('name') or job['name'], words(sub['cmd'])
    sub_name = sub.get('name') or ''
    job_dir = ROOT/job['name']
    d = job_dir/'run'/sub_name
    mp = d/'metrics.jsonl'
    if not mp.exists() and not sub_name and (job_dir/'metrics.jsonl').exists():
        d = job_dir
        mp = job_dir/'metrics.jsonl'
    rows = tail(mp)
    last = rows[-1] if rows else {}
    total = _total_rows(cmd)
    cap_h = _hours_limit(cmd)
    t_row = _estimate_t_row(rows)
    done_rows = _row_step(last) or 0
    hours = _row_hours(last)
    elapsed_s = _row_elapsed_s(last)
    spent_hours = _wall_spent_hours(d)
    if spent_hours is None and _finite(hours):
        spent_hours = round(float(hours), 4)
    seen = mp.stat().st_mtime if mp.exists() else None
    end = job.get('done')
    starts = job.get('starts') or []
    attempt = len(starts) if starts else None
    latest_start = max((s['time'] for s in starts if _finite(s.get('time'))), default=0)
    progress_time = _row_progress_time(last, latest_start=latest_start)
    sync_time = round(seen) if _finite(seen) else None
    latest = max(seen or 0, latest_start)
    code = exits(job['name']).get(sub_name, end.get('code') if end else None)
    if total and done_rows >= total:
        state = 'done'
    elif code is not None or end:
        state = 'done' if code == 0 else 'stopped'
    elif now-latest > max(4*(t_row or 0), 1800)+900:
        state = 'quiet'                                           # no new row for long: the VM, the Mac or the sync
    else:
        state = 'running'
    # A watcher interrupted before writing its exit record can leave an old job open.
    if state != 'running' and now - max(latest, (end or {}).get('time') or 0) > keep_h * 3600:
        return None
    sa = _load_sync_attempt(job_dir)
    sync_pending = bool(sa and attempt is not None and sa.get('attempt') == attempt and not sa.get('confirmed'))
    pending_logs = list(sa.get('pending_logs') or ()) if sync_pending else []
    rel_prefix = f'run/{sub_name}/' if sub_name else 'run/'
    metrics_pending = sync_pending and f'{rel_prefix}metrics.jsonl' in pending_logs
    eval_pending = sync_pending and any(
        f'{rel_prefix}{fn}' in pending_logs for fn in ('eval_history.jsonl', 'eval.jsonl', 'best_eval.json')
    )
    eta = None
    if (not metrics_pending) and state == 'running' and t_row and seen and seen >= latest_start:
        left = (total - done_rows) if total else None
        if cap_h is not None and _finite(hours):
            by_time = max(0., cap_h - hours)*3600/t_row
            left = by_time if left is None else min(left, by_time)
        if left is not None:
            eta = round(seen + left*t_row)
    resumed = bool((attempt or 0) > 1 or (sa is not None and (sa.get('attempt') or 0) > 1))
    prior_eval = None
    max_ev_step = (done_rows if (resumed and done_rows > 0 and not metrics_pending) else None)
    if eval_pending:
        prior_eval = eval_summary(d)
        ev = None
        dev_m = {}
    else:
        ev = eval_summary(d, max_step=max_ev_step)
        ev_rows = _read_eval_rows(d, max_step=max_ev_step)
        dev_m = _extract_dev_eval_metrics(
            [] if metrics_pending else rows,
            eval_rows=ev_rows,
            max_step=max_ev_step,
        )
    out = dict(name=name, job=job['name'], state=state,
               rows=(0 if metrics_pending else done_rows),
               prior_attempt_rows=(done_rows if metrics_pending else None),
               total=total, cap_hours=cap_h,
               hours=hours,
               elapsed_s=elapsed_s,
               gpu_hours_spent=spent_hours,
               attempt=attempt,
               confirmed_attempt=(sa.get('last_confirmed_attempt') if sa else None),
               sync_pending=(True if sync_pending else None),
               pending_logs=(pending_logs if sync_pending else None),
               t_row=round(t_row, 1) if t_row else None, eta=eta,
               row_at=sync_time,
               sync_time=sync_time,
               progress_time=(None if metrics_pending else progress_time),
               started=round(starts[0]['time']) if starts else None,
               ended=round(end['time']) if end and end.get('time') else None,
               eval=ev,
               prior_attempt_eval=prior_eval,
               **dev_m)
    return {k: v for k, v in out.items() if v is not None and not (isinstance(v, float) and not math.isfinite(v))}


def _worker_probe_script(runs_root=WORKER_RUNS_ROOT, runs_roots=None):
    if runs_roots is None:
        roots = list(WORKER_RUNS_ROOTS) if runs_root == WORKER_RUNS_ROOT else [runs_root]
    else:
        roots = list(runs_roots)
    return f'''python3 - <<'PY'
import json, os, shlex, subprocess, time
from pathlib import Path

roots = [Path(r) for r in {roots!r}]
train_mods = {list(TRAIN_MODULES)!r}

def rj(path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None

def tjl(path, n=6, require_iter=False):
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 256 * 1024))
            lines = f.read().decode('utf-8', 'replace').splitlines()
    except OSError:
        return []
    out = []
    for x in lines:
        try:
            r = json.loads(x)
        except ValueError:
            continue
        if isinstance(r, dict) and (not require_iter or (any(k in r for k in ('iter', 'step', 'row')) and 'final' not in r)):
            out.append(r)
    return out[-n:]

def is_quiet_log(log_path):
    try:
        with open(log_path, 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 4096))
            lines = [ln.strip() for ln in f.read().decode('utf-8', 'replace').splitlines() if ln.strip()]
        return bool(lines and '[quiet-hours]' in lines[-1] and 'sleeping' in lines[-1])
    except OSError:
        return False

def parse_run_sh(path):
    try:
        raw = path.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return None
    joined = raw.replace('\\\\\\n', ' ')
    for line in joined.splitlines():
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        if any(m in s for m in train_mods):
            if s.startswith('exec '):
                s = s[5:].strip()
            try:
                toks = shlex.split(s)
            except ValueError:
                toks = s.split()
            return toks
    return None

def live_proc_cmds():
    out = []
    proc = Path('/proc')
    if not proc.exists():
        return out
    for p in proc.iterdir():
        if not p.name.isdigit():
            continue
        try:
            st = (p / 'stat').read_text()
            if st.rsplit(')', 1)[1].split()[0] in 'ZX':
                continue
            raw = (p / 'cmdline').read_bytes().decode('utf-8', 'replace')
            toks = [x for x in raw.split('\\x00') if x]
            if any(m in toks for m in train_mods):
                out.append((toks, p.stat().st_mtime, (p / 'cwd').resolve()))
        except OSError:
            continue
    return out

def match_live_cmd(d, procs):
    targets = {{str(d)}}
    try:
        targets.add(str(d.resolve()))
    except OSError:
        pass
    for toks, p_start, cwd in procs:
        for i, tok in enumerate(toks):
            val = None
            if tok == '--out' and i + 1 < len(toks):
                val = toks[i + 1]
            elif tok.startswith('--out='):
                val = tok.split('=', 1)[1]
            if val is not None:
                cands = {{val.rstrip('/')}}
                try:
                    cands.add(str((cwd / val).resolve()))
                except OSError:
                    pass
                if targets & cands:
                    return toks, p_start
    return None, None

def probe_gpu():
    try:
        r = subprocess.run(
            ['nvidia-smi', '--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=3,
        )
        if r.returncode != 0:
            return None
        parts = [x.strip() for x in r.stdout.strip().splitlines()[0].split(',')]
        if len(parts) >= 5:
            return dict(
                temp_c=float(parts[0]),
                power_w=float(parts[1]),
                util_pct=float(parts[2]),
                mem_used_mb=float(parts[3]),
                mem_total_mb=float(parts[4]),
            )
    except Exception:
        return None
    return None

procs = live_proc_cmds()
gpu_cache = None
by_name = {{}}

for root in roots:
    if not root.exists():
        continue
    seen_dirs = set()
    for p in sorted(root.glob('*/job.json')):
        d = p.parent
        seen_dirs.add(d)
        # WSL recycles PIDs after restarts. Require a trainer whose --out
        # belongs to the job, including local_job.py's nested run directory.
        live_cmd, proc_started = match_live_cmd(d / 'run', procs)
        if live_cmd is None:
            live_cmd, proc_started = match_live_cmd(d, procs)
        alive = live_cmd is not None
        mp = (d/'run'/'metrics.jsonl') if (d/'run'/'metrics.jsonl').exists() else (d/'metrics.jsonl')
        ev_rows = tjl(d/'run'/'eval.jsonl', 64, require_iter=False) + tjl(d/'run'/'eval_history.jsonl', 64, require_iter=False) + tjl(d/'eval_history.jsonl', 64, require_iter=False)
        rec = dict(
            job=d.name,
            spec=rj(p),
            running=alive,
            proc_started=proc_started,
            exit=rj(d/'exit'),
            heartbeat=rj(d/'heartbeat.json'),
            metrics=tjl(mp, 20, require_iter=True),
            metrics_mtime=mp.stat().st_mtime if mp.exists() else None,
            quiet_hours=is_quiet_log(d / 'train.log'),
            eval_rows=ev_rows[-64:],
            best_eval=rj(d/'run'/'best_eval.json') or rj(d/'run'/'hflash_eval.json') or rj(d/'best_eval.json') or rj(d/'hflash_eval.json'),
        )
        prev = by_name.get(d.name)
        if prev is None or (rec['running'], rec['metrics_mtime'] or 0) > (prev['running'], prev['metrics_mtime'] or 0):
            by_name[d.name] = rec
    for mp in sorted(root.glob('*/metrics.jsonl')):
        d = mp.parent
        if d in seen_dirs:
            continue
        live_cmd, proc_started = match_live_cmd(d, procs)
        sh_cmd = parse_run_sh(d / 'run.sh')
        cmd = live_cmd or sh_cmd
        if not cmd:
            continue
        alive = live_cmd is not None
        hb = rj(d / 'heartbeat.json')
        if hb is None and alive:
            if gpu_cache is None:
                gpu_cache = probe_gpu() or {{}}
            if gpu_cache:
                hb = dict(gpu=gpu_cache)
        try:
            started = proc_started or (d / 'run.sh').stat().st_mtime
        except OSError:
            started = None
        ev_rows = tjl(d/'eval.jsonl', 64, require_iter=False) + tjl(d/'eval_history.jsonl', 64, require_iter=False)
        rec = dict(
            job=d.name,
            spec=dict(cmd=cmd, started=started),
            standalone=True,
            running=alive,
            proc_started=proc_started,
            exit=rj(d/'exit'),
            heartbeat=hb,
            metrics=tjl(mp, 20, require_iter=True),
            metrics_mtime=mp.stat().st_mtime if mp.exists() else None,
            quiet_hours=is_quiet_log(d / 'train.log'),
            eval_rows=ev_rows[-64:],
            best_eval=rj(d/'best_eval.json') or rj(d/'hflash_eval.json'),
        )
        prev = by_name.get(d.name)
        if prev is None or (rec['running'], rec['metrics_mtime'] or 0) > (prev['running'], prev['metrics_mtime'] or 0):
            by_name[d.name] = rec

print(json.dumps(dict(now=time.time(), train_modules=train_mods, jobs=list(by_name.values()))))
PY
'''


def _worker_run_status(host, rec, keep_h, now):
    spec = rec.get('spec') or {}
    cmd = words(spec.get('cmd') or [])
    is_train = _is_train_cmd(cmd)
    if cmd and not is_train:
        return None
    end = rec.get('exit')
    if rec.get('running'):
        end = None  # a resumed process supersedes the previous exit
    elif isinstance(end, dict) and _finite(end.get('time')) and now - end['time'] > keep_h * 3600:
        return None
    rows = rec.get('metrics') or []
    last = rows[-1] if rows else {}
    total = _total_rows(cmd) if cmd else None
    cap_h = _hours_limit(cmd) if is_train else None
    t_row = _estimate_t_row(rows)
    done_rows = _row_step(last) or 0
    hours = _row_hours(last)
    elapsed_s = _row_elapsed_s(last)
    seen = rec.get('metrics_mtime')
    proc_started = rec.get('proc_started')
    w_start = proc_started if _finite(proc_started) else spec.get('started')
    progress_time = _row_progress_time(last, latest_start=w_start)
    sync_time = round(seen) if _finite(seen) else None
    fresh_at = max([x for x in (seen, proc_started) if _finite(x)], default=None)
    if not rec.get('running') and not (isinstance(end, dict) and _finite(end.get('time'))):
        last_activity = seen if _finite(seen) else spec.get('started')
        if not _finite(last_activity) or now - last_activity > keep_h * 3600:
            return None
    code = end.get('code') if isinstance(end, dict) else None
    if total and done_rows >= total:
        state = 'done'
    elif code is not None:
        state = 'done' if code == 0 else 'stopped'
    elif not rec.get('running'):
        state = 'stopped'
    elif rec.get('quiet_hours'):
        state = 'quiet'
    elif fresh_at and now - fresh_at > max(4*(t_row or 0), 1800) + 900:
        state = 'quiet'
    else:
        state = 'running'
    eta = None
    if state == 'running' and t_row and seen and seen >= (proc_started or 0):
        left = (total - done_rows) if total else None
        if cap_h is not None and _finite(hours):
            by_time = max(0., cap_h - hours)*3600/t_row
            left = by_time if left is None else min(left, by_time)
        if left is not None:
            eta = round(seen + left*t_row)
    ev = summarize_eval_records(rec.get('eval_rows'), rec.get('best_eval'))
    dev_m = _extract_dev_eval_metrics(rows, eval_rows=rec.get('eval_rows'))
    hb = rec.get('heartbeat') if isinstance(rec.get('heartbeat'), dict) else {}
    gpu_raw = hb.get('gpu') if isinstance(hb.get('gpu'), dict) else {}
    gpu = {k: v for k, v in gpu_raw.items() if v is not None and (not isinstance(v, float) or math.isfinite(v))} or None
    out = dict(
        name=rec['job'], job=f'{host}:{rec["job"]}', host=host, state=state,
        rows=done_rows, total=total, cap_hours=cap_h, hours=hours, elapsed_s=elapsed_s,
        t_row=round(t_row, 1) if t_row else None, eta=eta,
        row_at=sync_time,
        sync_time=sync_time,
        progress_time=progress_time,
        started=round(spec['started']) if _finite(spec.get('started')) else None,
        ended=round(end['time']) if isinstance(end, dict) and _finite(end.get('time')) else None,
        eval=ev,
        gpu=gpu if rec.get('running') else None,
        thermal_warning=True if hb.get('thermal_warning') else None,
        **dev_m,
    )
    return {k: v for k, v in out.items() if v is not None and not (isinstance(v, float) and not math.isfinite(v))}


def _windows_probe_py(runs_roots):
    return f'''import json, os, re, shlex, subprocess, time
from pathlib import Path

roots = [Path(r) for r in {list(runs_roots)!r}]
train_mods = {list(TRAIN_MODULES)!r}

def rj(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return None

def tjl(path, n=6, require_iter=False):
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 256 * 1024))
            lines = f.read().decode('utf-8', 'replace').splitlines()
    except OSError:
        return []
    out = []
    for x in lines:
        try:
            r = json.loads(x)
        except ValueError:
            continue
        if isinstance(r, dict) and (not require_iter or (any(k in r for k in ('iter', 'step', 'row')) and 'final' not in r)):
            out.append(r)
    return out[-n:]

def live_proc_cmds():
    out = []
    try:
        r = subprocess.run(
            ['powershell', '-NoProfile', '-Command',
             "Get-CimInstance Win32_Process -Filter \\"Name='python.exe'\\" | Select-Object CommandLine | ConvertTo-Json -Compress"],
            capture_output=True, text=True, timeout=6,
        )
        raw = (r.stdout or '').strip()
        if not raw:
            return out
        items = json.loads(raw)
        if isinstance(items, dict):
            items = [items]
        for it in items:
            cl = (it or {{}}).get('CommandLine') or ''
            if any(m in cl for m in train_mods):
                try:
                    toks = shlex.split(cl, posix=False)
                except ValueError:
                    toks = cl.split()
                toks = [t.strip('"').strip("'") for t in toks]
                out.append((toks, time.time()))
    except Exception:
        pass
    return out

def norm_p(p):
    return os.path.normcase(os.path.normpath(str(p).strip('"').strip("'")))

def match_live_cmd(d, procs):
    target = norm_p(d)
    for toks, p_start in procs:
        for i, tok in enumerate(toks):
            val = None
            if tok == '--out' and i + 1 < len(toks):
                val = toks[i + 1]
            elif tok.startswith('--out='):
                val = tok.split('=', 1)[1]
            if val is not None and norm_p(val) == target:
                return toks, p_start
    return None, None

def parse_launch_cmd(path):
    try:
        raw = path.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return None
    joined = re.sub(r'\\^\\r?\\n', ' ', raw)
    for line in joined.splitlines():
        s = line.strip()
        if any(m in s for m in train_mods):
            s = re.sub(r'>>.*$', '', s).strip()
            try:
                toks = shlex.split(s, posix=False)
            except ValueError:
                toks = s.split()
            return [t.strip('"').strip("'") for t in toks]
    return None

def probe_gpu():
    try:
        r = subprocess.run(
            ['nvidia-smi', '--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=3,
        )
        if r.returncode != 0:
            return None
        parts = [x.strip() for x in r.stdout.strip().splitlines()[0].split(',')]
        if len(parts) >= 5:
            return dict(
                temp_c=float(parts[0]), power_w=float(parts[1]),
                util_pct=float(parts[2]), mem_used_mb=float(parts[3]), mem_total_mb=float(parts[4]),
            )
    except Exception:
        return None
    return None

procs = live_proc_cmds()
gpu_cache = None
by_name = {{}}
for root in roots:
    if not root.exists():
        continue
    for mp in sorted(root.glob('*/metrics.jsonl')):
        d = mp.parent
        live_cmd, proc_started = match_live_cmd(d, procs)
        sh_cmd = parse_launch_cmd(d / 'launch.cmd')
        cmd = live_cmd or sh_cmd
        if not cmd:
            continue
        alive = live_cmd is not None
        hb = rj(d / 'heartbeat.json')
        if hb is None and alive:
            if gpu_cache is None:
                gpu_cache = probe_gpu() or {{}}
            if gpu_cache:
                hb = dict(gpu=gpu_cache)
        try:
            started = (d / 'recipe.json').stat().st_mtime if (d / 'recipe.json').exists() else mp.stat().st_ctime
        except OSError:
            started = proc_started
        eff_proc_started = started if alive else None
        ev_rows = tjl(d/'eval.jsonl', 64, require_iter=False) + tjl(d/'eval_history.jsonl', 64, require_iter=False)
        by_name[d.name] = dict(
            job=d.name, spec=dict(cmd=cmd, started=started), standalone=True,
            running=alive, proc_started=eff_proc_started, exit=rj(d/'exit'),
            heartbeat=hb, metrics=tjl(mp, 20, require_iter=True),
            metrics_mtime=mp.stat().st_mtime if mp.exists() else None,
            eval_rows=ev_rows[-64:], best_eval=rj(d/'best_eval.json') or rj(d/'hflash_eval.json'),
        )
print(json.dumps(dict(now=time.time(), train_modules=train_mods, jobs=list(by_name.values()))))
'''


def poll_worker(host, keep_h=24., now=None, timeout=WORKER_TIMEOUT):
    """Poll one remote WSL2/Linux or native Windows worker over SSH with strict timeout -> list of TrainRun dicts."""
    now = now or time.time()
    base_ssh = [
        'ssh', '-o', 'BatchMode=yes', '-o', f'ConnectTimeout={max(1, int(timeout))}',
        *WORKER_SSH_OPTS, host,
    ]
    if host in WORKER_WINDOWS:
        win_py, win_roots = WORKER_WINDOWS[host]
        b64 = base64.b64encode(_windows_probe_py(win_roots).encode('utf-8')).decode('ascii')
        p = subprocess.run(
            base_ssh + [f'{win_py} -c "import base64; exec(base64.b64decode(\'{b64}\').decode())"'],
            stdin=subprocess.DEVNULL, text=True, encoding='utf-8', errors='replace',
            capture_output=True, timeout=timeout, check=True,
        )
        lines = [ln for ln in (p.stdout or '').strip().splitlines() if ln.strip()]
        payload = json.loads(lines[-1])
        runs = []
        for rec in payload.get('jobs') or ():
            item = _worker_run_status(host, rec, keep_h, now)
            if item is not None:
                runs.append(item)
        return runs

    def _wrap(cmd_str):
        if host in WORKER_WSL:
            distro, user = WORKER_WSL[host]
            return base_ssh + [f'wsl -d {distro} -u {user} -- {cmd_str}']
        return base_ssh + [cmd_str]

    # MTU-safe fast path (~90B request, zero stdin): avoids dropping large stdin scripts on low-MTU VPN/Tailscale links
    p = subprocess.run(
        _wrap('PYTHONPATH=/root/AIOGym2 python3 -m monitoring.train_status --worker-probe'),
        stdin=subprocess.DEVNULL, text=True, encoding='utf-8', errors='replace',
        capture_output=True, timeout=timeout,
    )
    lines = [ln for ln in (p.stdout or '').strip().splitlines() if ln.strip()]
    payload = None
    if getattr(p, 'returncode', 0) == 0 and lines and lines[-1].lstrip().startswith('{'):
        try:
            payload = json.loads(lines[-1])
        except ValueError:
            pass
    # An old worker can return valid JSON while silently missing newer trainers.
    if not payload or not set(TRAIN_MODULES).issubset(payload.get('train_modules', [])):
        p = subprocess.run(
            _wrap('bash -s'), input=_worker_probe_script(), text=True, encoding='utf-8', errors='replace',
            capture_output=True, timeout=timeout, check=True,
        )
        lines = [ln for ln in (p.stdout or '').strip().splitlines() if ln.strip()]
        payload = json.loads(lines[-1])
    runs = []
    for rec in payload.get('jobs') or ():
        item = _worker_run_status(host, rec, keep_h, now)
        if item is not None:
            runs.append(item)
    return runs


def _load_worker_cache(path):
    if not path or not Path(path).exists():
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_worker_cache(path, cache):
    if not path:
        return
    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.tmp')
        tmp.write_text(json.dumps(cache, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        os.replace(tmp, p)
    except OSError:
        pass


def collect(keep_h=24., now=None, workers=None, worker_timeout=WORKER_TIMEOUT, cache_path=None, poll_fn=None):
    now = now or time.time()
    runs = []
    for p in sorted(ROOT.glob('*/job.json')):
        try:
            job = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        end = job.get('done')
        if end and end.get('time') and now-end['time'] > keep_h*3600:
            continue
        subs = job.get('pack') or [dict(name='', cmd=job.get('cmd') or [])]
        for s in subs:
            wds = words(s.get('cmd', []))
            if not _is_train_cmd(wds):
                continue                                          # rereads and benches are not training
            try:
                item = run_status(job, s, now, keep_h)
                if item is not None:
                    runs.append(item)
            except Exception as e:                                # one odd job does not stop the rest
                print(f'{p.parent.name}/{s.get("name")}: {type(e).__name__}: {e}', file=sys.stderr)

    worker_list = [w.strip() for w in (workers.split(',') if isinstance(workers, str) else (workers or ())) if w.strip()]
    worker_meta = None
    if worker_list:
        cpath = cache_path if cache_path is not None else (ROOT/'.worker-status-cache.json')
        cache = _load_worker_cache(cpath)
        poller = poll_fn or poll_worker
        worker_meta = {}
        for host in worker_list:
            try:
                wruns = poller(host, keep_h=keep_h, now=now, timeout=worker_timeout)
                runs.extend(wruns)
                cache[host] = dict(updated=round(now), runs=wruns)
                worker_meta[host] = dict(ok=True, stale=False, updated=round(now), runs=len(wruns))
            except Exception as e:
                cached = cache.get(host) or {}
                stale_runs = []
                if now - (cached.get('updated') or 0) <= keep_h * 3600:
                    stale_runs = [dict(r, stale=True) for r in cached.get('runs') or ()]
                for copy in stale_runs:
                    if copy.get('state') == 'running':
                        copy['state'] = 'quiet'
                runs.extend(stale_runs)
                worker_meta[host] = dict(
                    ok=False, stale=True, updated=cached.get('updated'),
                    runs=len(stale_runs), error=type(e).__name__,
                )
        _save_worker_cache(cpath, cache)

    order = dict(running=0, quiet=0, stopped=1, done=1)
    runs.sort(key=lambda r: (order.get(r['state'], 2), -(r.get('started') or 0), r['name']))
    out = dict(updated=round(now), source='fleet' if worker_list else 'colab', runs=runs)
    if worker_meta is not None:
        out['workers'] = worker_meta
    return out


def push(host, dest, data):
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    tmp = dest+'.tmp'
    subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', host,
                    f'cat > {shlex.quote(tmp)} && mv {shlex.quote(tmp)} {shlex.quote(dest)}'],
                   input=body.encode(), check=True, timeout=60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--push', metavar='HOST', help='ssh destination of the site server')
    ap.add_argument('--dest', default=DEST)
    ap.add_argument('--every', type=int, default=0, help='seconds between pushes (0: once)')
    ap.add_argument('--keep', type=float, default=24., help='hours a finished job stays listed')
    ap.add_argument('--workers', default='', help='comma-separated WSL2 worker hosts to poll (e.g. guomao,baolong)')
    ap.add_argument('--worker-timeout', type=float, default=WORKER_TIMEOUT, help='per-worker SSH timeout in seconds (default 10)')
    ap.add_argument('--worker-cache', type=Path, default=None, help='path for graceful stale worker cache fallback')
    ap.add_argument('--worker-probe', action='store_true', help='run local worker probe and print JSON (MTU-safe zero-stdin path)')
    a = ap.parse_args()
    if a.worker_probe:
        subprocess.run(['bash', '-s'], input=_worker_probe_script(), text=True, check=True)
        return
    while True:
        data = collect(a.keep, workers=a.workers, worker_timeout=a.worker_timeout, cache_path=a.worker_cache)
        if a.push:
            try:
                push(a.push, a.dest, data)
                print(time.strftime('%H:%M:%S'), 'pushed', len(data['runs']), 'runs', flush=True)
            except Exception as e:                                # the network: tried again next round
                print(time.strftime('%H:%M:%S'), f'push failed: {type(e).__name__}: {e}', flush=True)
        else:
            print(json.dumps(data, ensure_ascii=False, indent=1))
        if not a.every:
            return
        time.sleep(a.every)


if __name__ == '__main__':
    main()
