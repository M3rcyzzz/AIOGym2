"""The training runs' progress for the research site's progress bars: rows done of the planned rows, time per row, when
each run should end. Standard library only; runs on the Mac next to the Colab watchers.

  python3 -m monitoring.train_status                                   # print train-status.json
  python3 -m monitoring.train_status --workers guomao,baolong          # include local WSL2 GPU workers (15 s timeout)
  python3 -m monitoring.train_status --linux-workers alias:cloud-g4:/path/to/runs  # native Linux SSH GPU host (sanitized label)
  python3 -m monitoring.train_status --push HOST --every 600           # keep the live site's copy current

Reads every job in ~/colab-runs (AIO_COLAB_ROOT): job.json (the command, or the pack's commands, and the starts), each
run's metrics.jsonl (one line per row: iter, t_row, hours), optional sidecar eval.jsonl / best_eval.json, and the job's
end. When --workers is given, polls each remote WSL2 host with a 10 s timeout and gracefully falls back to cached stale
entries if a host is temporarily unreachable. --push writes the file into the live release on the server (HOST:DEST,
a temporary name, then a rename), so the page shows it without a new release; a deploy carries the live copy into the
new release.
"""
import argparse, hashlib, json, math, os, re, shlex, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from aio.frozen_eval import verify_frozen_eval_manifest

ROOT = Path(os.environ.get('AIO_COLAB_ROOT', Path.home()/'colab-runs'))
DEST = '/home/ubuntu/decks/aio/train-status.json'
# Match the default --hours of each trainer unless the launcher overrides it.
TRAIN_HOURS = {'aio.train': 2., 'aio.nodiff_train': 24., 'aio.dense_train': 2.5,
               'aio.dense_v3_train': 36., 'aio.m2_train': 48., 'aio.m3_train': 72.}
TRAIN_MODULES = tuple(TRAIN_HOURS) + (
    'aio.m4.train',
    'scripts.train_m5',
    'scripts.train_m5_search',
    'scripts.train_m5_v5',
    'scripts.train_m5_v5_stage1',
    'scripts.train_m6',
    'scripts.train_m6_rloo_v2',
    'aio.m6.trainer',
    'aio.m6.rloo_v2_trainer',
    'scripts.train_m7',
    'aio.m7.trainer',
)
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
COLAB_TIMEOUT = 20.0
DEFAULT_COLAB_G4_CU_PER_HR = 12.35
COLAB_PROBE_MARK = '@@AIO_COLAB_PROBE@@'
COLAB_RUNS_ROOTS = ('/content/runs', '/content/AIOGym2/runs', '/content/aio')
CURVE_MAX_TRAIN_POINTS = 120
CURVE_OP_EMA_ALPHA = 0.10
PAYLOAD_BUDGET_BYTES = 145_000
M5_SIZE_PARAMS = {'tiny': '0.9M', 'small': '7.8M', 'medium': '25.2M', 'large': '60.6M', 'xl100m': '100.6M'}
M6_SIZE_PARAMS = {'small': '7M', 'base': '26M', 'large': '39M', 'xl': '56M', 'flagship': '250M'}
M7_SIZE_PARAMS = {'tiny': '31M', 'pilot': '55M', 'medium': '109M', 'flagship': '250M'}
DEV_LOG_RE = re.compile(
    r'\[m[567](?:_search)? dev-(screen|full720) @ step (\d+)\]\s+'
    r'dev_(?:screen|full720)_score=([^\s]+).*?'
    r'loss=([^\s]+)\s+in_band=([^\s%]+)%\s+safe=([^\s%]+)%'
)
DEV_BENCH_LOG_RE = re.compile(
    r'\[m[567](?:_search)? dev-(screen|full720) @ step (\d+)\]\s+'
    r'score=([^\s/]+)/100\s+safe=([^\s%]+)%(?:\s+\(loss=([^\s,)]+)(?:,\s*ib=([^\s%)]+)%)?[^)]*\))?'
)
DEV_BENCH_REFS_PATH = Path(__file__).resolve().parents[1] / 'aio' / 'm4' / 'dev_bench_refs.json'
DEV_BENCH_SCORE_MIN = -100.0
DEV_BENCH_SCORE_MAX = 120.0
_DEV_BENCH_REFS_CACHE = {}
_DEV_BENCH_REFS_SHA_CACHE = {}
WORKER_SSH_OPTS = (
    '-o', 'Compression=yes',
    '-o', 'KexAlgorithms=curve25519-sha256',
    '-o', 'Ciphers=aes128-gcm@openssh.com',
    '-o', 'MACs=hmac-sha2-256',
    '-o', 'HostKeyAlgorithms=ssh-ed25519',
)
WORKER_WSL = {
    'guomao': ('Ubuntu-24.04', 'root'),
    'baolong': ('Ubuntu', 'root'),
}
WORKER_WINDOWS = {}
WORKER_RUNS_ROOT = '/root/aio-runs'
WORKER_RUNS_ROOTS = ('/root/aio-runs', '/mnt/d/aiogym2-runs')


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _safe_float(x):
    if _finite(x):
        return float(x)
    if isinstance(x, str):
        s = x.strip()
        if not s or s.startswith('[') or s.lower() in ('n/a', 'na', 'nan', 'inf', '-inf', 'none', 'null'):
            return None
        try:
            v = float(s)
            return v if math.isfinite(v) else None
        except ValueError:
            return None
    return None


def _rfloat(x, ndigits=4):
    v = _safe_float(x)
    return round(v, ndigits) if v is not None else None


def _sanitize_json(obj):
    """Recursively convert non-finite floats (NaN/Inf/-Inf) to None for RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _cfg_get(cfg, key):
    """Read a config key from top-level config.json or nested M.5/M.6 train_cfg/m5_cfg/m6_cfg blocks."""
    if not isinstance(cfg, dict):
        return None
    if cfg.get(key) is not None:
        return cfg.get(key)
    for sub in ('train_cfg', 'm5_cfg', 'm6_cfg', 'm7_cfg'):
        sc = cfg.get(sub)
        if isinstance(sc, dict) and sc.get(key) is not None:
            return sc.get(key)
    return None


def _is_privileged_diag_record(rec):
    if not isinstance(rec, dict):
        return False
    if bool(rec.get('privileged_teacher_diag_only')) or rec.get('deployable_public_score') is False:
        return True
    de = rec.get('dev_eval')
    if isinstance(de, dict) and (bool(de.get('privileged_teacher_diag_only')) or de.get('deployable_public_score') is False):
        return True
    return False


def _is_privileged_teacher_run(run):
    if not isinstance(run, dict):
        return False
    nm = str(run.get('name') or '').strip().lower()
    if 'priv_teacher' in nm or 'privileged_teacher' in nm:
        return True
    tr = str(run.get('trainer') or '').strip().lower()
    if tr == 'm6_priv_teacher' or 'priv_teacher' in tr:
        return True
    cmd = str(run.get('cmd') or '').lower()
    if 'train_m6_priv_teacher' in cmd:
        return True
    return False


def _is_train_cmd(cmd):
    toks = words(cmd) if isinstance(cmd, str) else [str(t) for t in (cmd or ())]
    cleaned = [t.strip('\'"`;|&') for t in toks]
    if any('train_m6_priv_teacher' in tok for tok in cleaned):
        return False
    if any(m in cleaned for m in TRAIN_MODULES):
        return True
    for i, tok in enumerate(cleaned):
        if tok == '-m' and i + 1 < len(cleaned) and cleaned[i + 1] in TRAIN_MODULES:
            return True
        if re.search(r'(?:^|[/\\])aio[/\\](?:m[234567][/\\])?train\.py$', tok):
            return True
        if re.search(r'(?:^|[/\\])aio[/\\]m[67][/\\](?:rloo_v2_)?trainer\.py$', tok):
            return True
        if re.search(r'(?:^|[/\\])run_m[234567][^/\\]*\.py$', tok):
            return True
        if re.search(r'(?:^|[/\\])train_m5(?:_search|_v5(?:_stage1)?)?\.py$', tok):
            return True
        if re.search(r'(?:^|[/\\])train_m[67](?:_[^/\\]*)?\.py$', tok):
            return True
    return False


def _is_m7_cmd(cmd):
    toks = words(cmd) if isinstance(cmd, str) else [str(t) for t in (cmd or ())]
    cleaned = [t.strip('\'"`;|&') for t in toks]
    m7_mods = ('scripts.train_m7', 'aio.m7.trainer')
    for i, tok in enumerate(cleaned):
        if tok in m7_mods or (
            tok == '-m' and i + 1 < len(cleaned) and cleaned[i + 1] in m7_mods
        ):
            return True
        if re.search(r'(?:^|[/\\])train_m7(?:_[^/\\]*)?\.py$', tok):
            return True
        if re.search(r'(?:^|[/\\])aio[/\\]m7[/\\]train(?:er)?\.py$', tok):
            return True
    return False


def _is_m7_run(name, cmd=None, rows=None, config=None, ledger=None):
    if cmd and _is_m7_cmd(cmd):
        return True
    if isinstance(config, dict):
        if 'm7_cfg' in config or str(config.get('trainer') or '').strip().lower().startswith('m7'):
            return True
        mn = str(config.get('model_name') or '').strip()
        if re.match(r'^aio[\s._-]*m\.?7(?:\b|[._-])', mn, re.I):
            return True
    if isinstance(ledger, dict) and str(ledger.get('schema') or '').strip().lower().startswith('aio-m7-'):
        return True
    if isinstance(name, str) and re.match(r'^(?:m7[_-]|aio[-_.]?m\.?7)', name.strip(), re.I):
        return True
    return False


def _parse_m7_label(name, cmd=None, config=None):
    """Build canonical neutral EN/ZH display labels for AIO M.7 (OmniGrow) runs."""
    cfg = config if isinstance(config, dict) else {}
    toks = words(cmd) if cmd else []
    raw_name = str(name or '').strip()
    parts = [p.lower() for p in re.split(r'[_\-]+', raw_name) if p]
    dot_parts = [p.lower() for p in re.split(r'[._\-]+', raw_name) if p]
    model_name = cfg.get('model_name') if isinstance(cfg.get('model_name'), str) and cfg.get('model_name').strip() else None
    param_tag = _format_m6_params_tag(_cfg_get(cfg, 'params')) or _format_m6_params_tag(_cfg_get(cfg, 'n_params'))
    if not param_tag:
        size = str(_cfg_get(cfg, 'size') or '').strip().lower() or None
        if not size and toks:
            s_flag = flag(toks, '--size', str)
            if s_flag:
                size = s_flag.strip().lower()
        if not size:
            for sz in ('tiny', 'pilot', 'medium', 'flagship'):
                if sz in parts or sz in dot_parts:
                    size = sz
                    break
        if size in M7_SIZE_PARAMS:
            param_tag = M7_SIZE_PARAMS[size]
    seed = None
    cfg_seed = _cfg_get(cfg, 'seed')
    if _finite(cfg_seed):
        seed = int(cfg_seed)
    elif toks:
        try:
            sf = flag(toks, '--seed', int)
            if sf is not None:
                seed = sf
        except (TypeError, ValueError):
            pass
    if seed is None:
        m_seed = re.search(r'(?:^|[_\-])s(\d+)$', raw_name, re.I)
        if m_seed:
            seed = int(m_seed.group(1))
    arch = str(_cfg_get(cfg, 'arch') or '').strip().lower()
    if not arch and toks:
        a_flag = flag(toks, '--arch', str)
        if a_flag:
            arch = a_flag.strip().lower()
    is_deep = (
        arch == 'm7_deep'
        or 'm7_deep' in raw_name.lower()
        or (isinstance(model_name, str) and '.deep' in model_name.lower())
    )
    if is_deep:
        base = model_name if model_name else (f'AIO M.7.{param_tag}.Deep' if param_tag else 'AIO M.7.Deep')
        stage = str(_cfg_get(cfg, 'stage') or '').strip().lower()
        if not stage and toks:
            st_flag = flag(toks, '--stage', str)
            if st_flag:
                stage = st_flag.strip().lower()
        if stage == 'phase1':
            en_stage, zh_stage = 'Phase 1 Pretraining', '一阶段预训练'
        elif stage == 'phase2':
            en_stage, zh_stage = 'Phase 2 Black-Box RL', '二阶段纯黑盒强化学习'
        else:
            en_stage, zh_stage = 'Phase 1–2 Mainline', '一至二阶段主线训练'
        en_bits = [base, en_stage]
        zh_bits = [base, zh_stage]
    else:
        base = model_name if model_name else (f'AIO M.7.{param_tag}.OmniGrow' if param_tag else 'AIO M.7.OmniGrow')
        en_bits = [base, 'OmniGrow Residual RL']
        zh_bits = [base, '残差扩容基线对比强化学习']
    if seed is not None:
        en_bits.append(f'seed {seed}')
        zh_bits.append(f'种子 {seed}')
    return ' · '.join(en_bits), ' · '.join(zh_bits)


def _is_m6_rloo_v2_cmd(cmd):
    toks = words(cmd) if isinstance(cmd, str) else [str(t) for t in (cmd or ())]
    cleaned = [t.strip('\'"`;|&') for t in toks]
    rloo_v2_mods = ('scripts.train_m6_rloo_v2', 'aio.m6.rloo_v2_trainer')
    for i, tok in enumerate(cleaned):
        if tok in rloo_v2_mods or (
            tok == '-m' and i + 1 < len(cleaned) and cleaned[i + 1] in rloo_v2_mods
        ):
            return True
        if re.search(r'(?:^|[/\\])train_m6_rloo_v2\.py$', tok):
            return True
        if re.search(r'(?:^|[/\\])aio[/\\]m6[/\\]rloo_v2_trainer\.py$', tok):
            return True
    return False


def _is_m6_cmd(cmd):
    toks = words(cmd) if isinstance(cmd, str) else [str(t) for t in (cmd or ())]
    cleaned = [t.strip('\'"`;|&') for t in toks]
    if _is_m6_rloo_v2_cmd(cleaned):
        return True
    m6_mods = ('scripts.train_m6', 'aio.m6.trainer')
    for i, tok in enumerate(cleaned):
        if tok in m6_mods or (
            tok == '-m' and i + 1 < len(cleaned) and cleaned[i + 1] in m6_mods
        ):
            return True
        if re.search(r'(?:^|[/\\])train_m6(?:_[^/\\]*)?\.py$', tok):
            return True
        if re.search(r'(?:^|[/\\])aio[/\\]m6[/\\]train(?:er)?\.py$', tok):
            return True
    return False


def _is_m6_run(name, cmd=None, rows=None, config=None, ledger=None):
    if cmd and _is_m6_cmd(cmd):
        return True
    if isinstance(config, dict):
        if 'm6_cfg' in config or str(config.get('trainer') or '').strip().lower().startswith('m6'):
            return True
        mn = str(config.get('model_name') or '').strip()
        if re.match(r'^aio[\s._-]*m\.?6(?:\b|[._-])', mn, re.I):
            return True
    if isinstance(ledger, dict) and str(ledger.get('schema') or '').strip().lower().startswith('aio-m6-'):
        return True
    for r in (rows or ()):
        if isinstance(r, dict) and str(r.get('phase2_algo') or '').strip().lower() == 'rloo_v2':
            return True
    if isinstance(name, str) and (
        re.match(r'^(?:m6(?:\.?\d+)?[_-]|aio[-_.]?m\.?6)', name.strip(), re.I)
        or re.search(r'(?:^|[_\-])rloo[_\-]?v2(?:$|[_\-])', name.strip(), re.I)
    ):
        return True
    return False


def _is_m5_cmd(cmd):
    toks = words(cmd) if isinstance(cmd, str) else [str(t) for t in (cmd or ())]
    cleaned = [t.strip('\'"`;|&') for t in toks]
    m5_mods = ('scripts.train_m5', 'scripts.train_m5_search', 'scripts.train_m5_v5', 'scripts.train_m5_v5_stage1')
    for i, tok in enumerate(cleaned):
        if tok in m5_mods or (
            tok == '-m' and i + 1 < len(cleaned) and cleaned[i + 1] in m5_mods
        ):
            return True
        if re.search(r'(?:^|[/\\])train_m5(?:_search|_v5(?:_stage1)?)?\.py$', tok):
            return True
    return False


def _is_m5_run(name, cmd=None, rows=None, config=None, ledger=None):
    if cmd and _is_m5_cmd(cmd):
        return True
    if isinstance(config, dict):
        if 'm5_cfg' in config or 'search_cfg' in config or str(config.get('trainer') or '').startswith('m5_') or any(
            _cfg_get(config, k) is not None for k in ('temporal_mode', 'pair_mem_mode', 'use_aux_sysid', 'use_work_order', 'eval_suites', 'n_candidates')
        ):
            return True
    if isinstance(ledger, dict) and str(ledger.get('schema') or '').startswith('aio-m5-'):
        return True
    for r in (rows or ()):
        if isinstance(r, dict) and ('mean_raw_op' in r or 'aux_sign_acc' in r or 'search_improv_pct' in r or 'distill_loss' in r or ('replay_error' in r and 'wired' in r)):
            return True
    if isinstance(name, str) and re.match(r'^(?:m5[_-]|aio[-_.]?m\.?5)', name.strip(), re.I):
        return True
    return False


def _parse_m5_label(name, cmd=None, config=None):
    """Build clean neutral EN/ZH display labels for M.5 runs from config, cmd flags, or dir name."""
    cfg = config if isinstance(config, dict) else {}
    toks = words(cmd) if cmd else []
    raw_name = str(name or '').strip()
    parts = [p.lower() for p in re.split(r'[_\-]+', raw_name) if p]
    dot_parts = [p.lower() for p in re.split(r'[._\-]+', raw_name) if p]

    model_name = cfg.get('model_name') if isinstance(cfg.get('model_name'), str) and cfg.get('model_name').strip() else None

    size = str(_cfg_get(cfg, 'size') or '').strip().lower() or None
    if not size and toks:
        s_flag = flag(toks, '--size', str)
        if s_flag:
            size = s_flag.strip().lower()
    if not size:
        for sz in ('tiny', 'small', 'medium', 'large', 'xl100m'):
            if sz in parts or sz in dot_parts:
                size = sz
                break
    if not size:
        if any(p in ('8m', '7.8m') for p in parts) or '8m' in dot_parts:
            size = 'small'
        elif any(p in ('25m', '25.2m') for p in parts) or '25m' in dot_parts:
            size = 'medium'
        elif any(p in ('60m', '61m', '60.6m') for p in parts) or any(p in ('60m', '61m') for p in dot_parts):
            size = 'large'
        elif any(p in ('100m', '101m', '100.6m') for p in parts) or any(p in ('100m', '101m') for p in dot_parts):
            size = 'xl100m'

    seed = None
    cfg_seed = _cfg_get(cfg, 'seed')
    if _finite(cfg_seed):
        seed = int(cfg_seed)
    elif toks:
        try:
            sf = flag(toks, '--seed', int)
            if sf is not None:
                seed = sf
        except (TypeError, ValueError):
            pass
    if seed is None:
        m_seed = re.search(r'(?:^|[_\-])s(\d+)$', raw_name, re.I)
        if m_seed:
            seed = int(m_seed.group(1))

    if model_name:
        clean_name = re.sub(r'\.PureNeural$', '', model_name).strip()
        base_en = clean_name
        base_zh = clean_name
    elif size == 'xl100m':
        base_en = 'AIO M.5.101M'
        base_zh = 'AIO M.5.101M'
    elif size in M5_SIZE_PARAMS:
        sz_cap = size.capitalize()
        pm_str = M5_SIZE_PARAMS[size]
        base_en = f'AIO M.5 {sz_cap} ({pm_str})'
        base_zh = f'AIO M.5 {sz_cap}（{pm_str}）'
    else:
        base_en = 'AIO M.5'
        base_zh = 'AIO M.5'

    en_bits = [base_en]
    zh_bits = [base_zh]
    if seed is not None:
        en_bits.append(f'seed {seed}')
        zh_bits.append(f'种子 {seed}')
    return ' · '.join(en_bits), ' · '.join(zh_bits)


def _format_m6_params_tag(raw_params):
    if _finite(raw_params) and float(raw_params) > 0:
        val = float(raw_params)
        pm = val / 1e6 if val >= 100_000.0 else val
        return f'{int(round(pm))}M' if pm >= 0.95 else f'{pm:.1f}M'
    if isinstance(raw_params, str):
        m = re.match(r'^\s*(\d+(?:\.\d+)?)\s*m\s*$', raw_params, re.I)
        if m:
            pm = float(m.group(1))
            return f'{int(round(pm))}M' if abs(pm - round(pm)) < 1e-6 else f'{pm:g}M'
    return None


def _bool_flag(toks, pos_flag, neg_flag):
    val = None
    for t in toks:
        if t == pos_flag:
            val = True
        elif t == neg_flag:
            val = False
    return val


def _parse_m6_label(name, cmd=None, config=None, rows=None, done_rows=None):
    """Build canonical neutral EN/ZH display labels for M.6 / M.6.1 / M.6.2 / M.6.3 runs from config, cmd flags, or dir name."""
    cfg = config if isinstance(config, dict) else {}
    toks = words(cmd) if cmd else []
    raw_name = str(name or '').strip()
    parts = [p.lower() for p in re.split(r'[_\-]+', raw_name) if p]
    dot_parts = [p.lower() for p in re.split(r'[._\-]+', raw_name) if p]

    model_name = cfg.get('model_name') if isinstance(cfg.get('model_name'), str) and cfg.get('model_name').strip() else None

    cfg_b3 = _cfg_get(cfg, 'phase1_best_of_3')
    cmd_b3 = _bool_flag(toks, '--phase1-best-of-3', '--no-phase1-best-of-3')
    if cfg_b3 is not None:
        raw_b3 = bool(cfg_b3)
    elif cmd_b3 is not None:
        raw_b3 = bool(cmd_b3)
    else:
        raw_b3 = ('b3' in parts) or ('bestof3' in parts)

    cfg_handover = _cfg_get(cfg, 'handover_curriculum')
    if cfg_handover is None:
        cfg_handover = _cfg_get(cfg, 'use_handover_curriculum')
    cmd_handover = _bool_flag(toks, '--handover-curriculum', '--no-handover-curriculum')
    if cmd_handover is None:
        cmd_handover = _bool_flag(toks, '--use-handover-curriculum', '--no-use-handover-curriculum')
    if cfg_handover is not None:
        raw_handover = bool(cfg_handover)
    elif cmd_handover is not None:
        raw_handover = bool(cmd_handover)
    else:
        raw_handover = ('handover' in parts)

    cfg_edge_margin = _cfg_get(cfg, 'edge_log_n_margin')
    cmd_edge_margin = _bool_flag(toks, '--edge-log-n-margin', '--no-edge-log-n-margin')
    has_edge_margin = bool(cfg_edge_margin) if cfg_edge_margin is not None else (cmd_edge_margin is True)

    trainer_str = str(cfg.get('trainer') or '').strip().lower()
    is_rloo_v2_trainer = (
        trainer_str == 'm6_rloo_v2'
        or _is_m6_rloo_v2_cmd(toks)
        or bool(re.search(r'(?:^|[_\-])rloo[_\-]?v2(?:$|[_\-])', raw_name, re.I))
        or any(isinstance(r, dict) and str(r.get('phase2_algo') or '').strip().lower() == 'rloo_v2' for r in (rows or ()))
    )

    init_from_raw = str(_cfg_get(cfg, 'init_from') or (flag(toks, '--init-from', str) if toks else '') or '').strip()
    init_from_is_m63 = bool(
        init_from_raw
        and re.search(r'(?:^|[/\\._\-])m\.?6\.?3(?:$|[/\\._\-])|(?:^|[/\\._\-])s6209(?:$|[/\\._\-])', init_from_raw, re.I)
    )

    is_m63 = (
        ('m63' in parts)
        or bool(re.search(r'(?:^|[._\-\s])m\.?6\.3(?:$|[._\-\s])', raw_name, re.I))
        or bool(model_name and re.search(r'\bm\.?6\.3\b', model_name, re.I))
        or raw_b3
        or raw_handover
        or has_edge_margin
        or init_from_is_m63
        or is_rloo_v2_trainer
    )

    cfg_obs_v = str(_cfg_get(cfg, 'obs_version') or '').strip().lower()
    cfg_act_s = str(_cfg_get(cfg, 'action_space') or '').strip().lower()
    cfg_eg_m = str(_cfg_get(cfg, 'edge_gate_mode') or '').strip().lower()
    cmd_obs_v = str(flag(toks, '--obs-version', str) or '').strip().lower() if toks else ''
    cmd_act_s = str(flag(toks, '--action-space', str) or '').strip().lower() if toks else ''
    cmd_eg_m = str(flag(toks, '--edge-gate-mode', str) or '').strip().lower() if toks else ''
    is_m62 = (not is_m63) and (
        cfg_obs_v == 'clean_v2'
        or cfg_act_s == 'box_v2'
        or cfg_eg_m == 'softmax_sink'
        or cmd_obs_v == 'clean_v2'
        or cmd_act_s == 'box_v2'
        or cmd_eg_m == 'softmax_sink'
        or ('m62' in parts)
        or bool(re.search(r'(?:^|[._\-\s])m\.?6\.2(?:$|[._\-\s])', raw_name, re.I))
        or bool(model_name and re.search(r'\bm\.?6\.2\b', model_name, re.I))
    )

    cfg_selective = (
        bool(cfg.get('selective_graph'))
        or (isinstance(cfg.get('m6_cfg'), dict) and bool(cfg['m6_cfg'].get('selective_graph')))
        or (isinstance(cfg.get('train_cfg'), dict) and bool(cfg['train_cfg'].get('selective_graph')))
    )
    cmd_selective = _bool_flag(toks, '--selective-graph', '--no-selective-graph')
    is_m61 = (not is_m63) and (not is_m62) and (
        cfg_selective
        or (cmd_selective is True)
        or ('m61' in parts)
        or bool(re.search(r'(?:^|[._\-\s])m\.?6\.1(?:$|[._\-\s])', raw_name, re.I))
        or bool(model_name and re.search(r'\bm\.?6\.1\b', model_name, re.I))
    )

    param_tag = _format_m6_params_tag(_cfg_get(cfg, 'params'))
    if not param_tag:
        param_tag = _format_m6_params_tag(_cfg_get(cfg, 'n_params'))

    if not param_tag and raw_name:
        tail_name = re.sub(r'^(?:aio[-_.\s]*)?m\.?6(?:\.?\d+)?(?:[._\-]+|$)', '', raw_name, flags=re.I)
        m_pm = re.search(r'(?:^|[._\-a-z])(\d+(?:\.\d+)?)m(?=$|[._\-])', tail_name, re.I)
        if m_pm:
            pm = float(m_pm.group(1))
            param_tag = f'{int(round(pm))}M' if abs(pm - round(pm)) < 1e-6 else f'{pm:g}M'

    if not param_tag:
        size = str(_cfg_get(cfg, 'size') or '').strip().lower() or None
        if not size and toks:
            s_flag = flag(toks, '--size', str) or flag(toks, '--model-size', str)
            if s_flag:
                size = s_flag.strip().lower()
            elif '--m6-flagship' in toks:
                size = 'flagship'
        if not size:
            for sz in ('small', 'base', 'large', 'xl', 'flagship'):
                if sz in parts or sz in dot_parts:
                    size = sz
                    break
        if size in M6_SIZE_PARAMS:
            param_tag = M6_SIZE_PARAMS[size]
        elif size:
            m_sz = re.search(r'(?:^|[a-z])(\d+(?:\.\d+)?)m$', size, re.I)
            if m_sz:
                pm = float(m_sz.group(1))
                param_tag = f'{int(round(pm))}M' if abs(pm - round(pm)) < 1e-6 else f'{pm:g}M'

    if not param_tag and init_from_raw:
        m_init_pm = re.search(r'(?:^|[/\\._\-a-z])(\d+(?:\.\d+)?)m(?=$|[/\\._\-])', init_from_raw, re.I)
        if m_init_pm:
            pm = float(m_init_pm.group(1))
            param_tag = f'{int(round(pm))}M' if abs(pm - round(pm)) < 1e-6 else f'{pm:g}M'
        elif re.search(r'(?:^|[/\\._\-])flagship(?:$|[/\\._\-])', init_from_raw, re.I):
            param_tag = M6_SIZE_PARAMS['flagship']

    seed = None
    cfg_seed = _cfg_get(cfg, 'seed')
    if _finite(cfg_seed):
        seed = int(cfg_seed)
    elif toks:
        try:
            sf = flag(toks, '--seed', int)
            if sf is not None:
                seed = sf
        except (TypeError, ValueError):
            pass
    if seed is None:
        m_seed = re.search(r'(?:^|[_\-])s(\d+)$', raw_name, re.I)
        if not m_seed:
            m_seed = re.search(r'(?:^|[_\-])s(\d+)(?=[_\-])', raw_name, re.I)
        if m_seed:
            seed = int(m_seed.group(1))

    series = 'AIO M.6.3' if is_m63 else ('AIO M.6.2' if is_m62 else ('AIO M.6.1' if is_m61 else 'AIO M.6'))
    if model_name:
        clean_name = re.sub(r'\.PureNeural$', '', model_name).strip()
        clean_name = re.sub(r'^AIO[-_\s]+M\.?6(?=[.\s]|$)', 'AIO M.6', clean_name, flags=re.I)
        if is_m63:
            clean_name = re.sub(r'\.ZeroKnob\b', '', clean_name, flags=re.I)
            if not re.match(r'^AIO M\.6\.3(?=[.\s]|$)', clean_name, flags=re.I):
                clean_name = re.sub(r'^AIO M\.6(?:\.[12])?(?=[.\s]|$)', 'AIO M.6.3', clean_name, flags=re.I)
        elif is_m62:
            if not re.match(r'^AIO M\.6\.2(?=[.\s]|$)', clean_name, flags=re.I):
                clean_name = re.sub(r'^AIO M\.6(?:\.1)?(?=[.\s]|$)', 'AIO M.6.2', clean_name, flags=re.I)
            if not re.search(r'\.ZeroKnob\b', clean_name, flags=re.I):
                clean_name = f'{clean_name}.ZeroKnob'
        elif is_m61 and not re.match(r'^AIO M\.6\.1(?=[.\s]|$)', clean_name, flags=re.I):
            clean_name = re.sub(r'^AIO M\.6(?=[.\s]|$)', 'AIO M.6.1', clean_name, flags=re.I)
        base_en = clean_name
        base_zh = clean_name
    elif is_m63:
        base_en = f'AIO M.6.3.{param_tag}' if param_tag else 'AIO M.6.3'
        base_zh = base_en
    elif is_m62:
        base_en = f'AIO M.6.2.{param_tag}.ZeroKnob' if param_tag else 'AIO M.6.2.ZeroKnob'
        base_zh = base_en
    elif param_tag:
        base_en = f'{series}.{param_tag}'
        base_zh = f'{series}.{param_tag}'
    else:
        base_en = series
        base_zh = series

    stage = str(_cfg_get(cfg, 'stage') or '').strip().strip('\'"').lower()
    if not stage and toks:
        stage_flag = flag(toks, '--stage', str)
        if stage_flag:
            stage = str(stage_flag).strip().strip('\'"').lower()
    if stage == 'all':
        live_phase = ''
        for r in reversed(rows or ()):
            if isinstance(r, dict) and r.get('phase'):
                live_phase = str(r['phase']).strip().lower()
                break
        if not live_phase and _finite(done_rows):
            p1_cfg = _cfg_get(cfg, 'phase1_iters')
            p1_it = int(p1_cfg) if _finite(p1_cfg) else _int_flag(toks, '--phase1-iters')
            if p1_it is not None and int(done_rows) > p1_it:
                live_phase = 'phase2'
        if live_phase in ('phase1', 'phase2'):
            stage = live_phase
    phase1_teacher = str(_cfg_get(cfg, 'phase1_teacher') or '').strip().strip('\'"').lower()
    if not phase1_teacher and toks:
        p1t_flag = flag(toks, '--phase1-teacher', str)
        if p1t_flag:
            phase1_teacher = str(p1t_flag).strip().strip('\'"').lower()
    cfg_wcl = _cfg_get(cfg, 'wired_closed_loop_oracle')
    cmd_wcl = _bool_flag(toks, '--wired-closed-loop-oracle', '--no-wired-closed-loop-oracle')
    if cfg_wcl is not None:
        is_wcl_oracle = bool(cfg_wcl)
    elif cmd_wcl is not None:
        is_wcl_oracle = bool(cmd_wcl)
    else:
        is_wcl_oracle = ('wcl' in parts)
    phase2_algo = str(_cfg_get(cfg, 'phase2_algo') or '').strip().lower()
    if not phase2_algo and toks:
        p2_flag = flag(toks, '--phase2-algo', str)
        if p2_flag:
            phase2_algo = str(p2_flag).strip().strip('\'"').lower()
    is_explicit_p1 = (stage == 'phase1')
    is_explicit_p2 = (stage == 'phase2')
    is_p2_aac = (not is_explicit_p1) and (
        ('aac' in parts)
        or (phase2_algo == 'aac' and (is_explicit_p2 or stage == ''))
    )
    is_p2_rloo = (not is_explicit_p1) and (not is_p2_aac) and (
        is_rloo_v2_trainer
        or ('rloo' in parts)
        or ('p2' in parts and any(p in parts for p in ('rl', 'rloo', 'ppo', 'fork')))
        or (str(_cfg_get(cfg, 'rl_mode') or '').strip().lower() == 'rloo')
        or (phase2_algo == 'rloo' and is_explicit_p2)
    )
    include_siso = bool(_cfg_get(cfg, 'include_siso')) or ('--include-siso' in toks)
    is_p1_siso = (not is_p2_aac) and (not is_p2_rloo) and (
        ('siso' in parts) or (include_siso and stage in ('', 'phase1'))
    )
    is_p1_aux_siso = is_p1_siso and ('aux' in parts)
    cfg_dual = _cfg_get(cfg, 'phase1_dual_rollout')
    cmd_dual = _bool_flag(toks, '--phase1-dual-rollout', '--no-phase1-dual-rollout')
    if cfg_dual is not None:
        raw_dual = bool(cfg_dual)
    elif cmd_dual is not None:
        raw_dual = bool(cmd_dual)
    else:
        raw_dual = ('dual' in parts)
    is_p1_dual = (not is_explicit_p2) and (not is_p2_aac) and (not is_p2_rloo) and raw_dual
    is_p1_b3 = (not is_explicit_p2) and (not is_p2_aac) and (not is_p2_rloo) and raw_b3
    is_p1_handover = (not is_explicit_p2) and (not is_p2_aac) and (not is_p2_rloo) and raw_handover
    en_bits = [base_en]
    zh_bits = [base_zh]
    if is_m63:
        if is_p2_aac:
            en_bits.append('Phase 2 Closed-Loop RL')
            zh_bits.append('二阶段闭环强化学习')
        elif is_p2_rloo:
            en_bits.append('Phase 2 Black-Box RL')
            zh_bits.append('二阶段纯黑盒强化学习')
        elif is_p1_b3 and is_p1_handover:
            en_bits.append('Phase 1 Best-of-3 & Handover')
            zh_bits.append('一阶段三选一闭环与通用交接')
        elif is_p1_b3:
            en_bits.append('Phase 1 Best-of-3 Rollout')
            zh_bits.append('一阶段三选一闭环训练')
        elif is_p1_handover:
            en_bits.append('Phase 1 Generalized Handover')
            zh_bits.append('一阶段通用交接课程训练')
        elif is_p1_dual:
            en_bits.append('Phase 1 Dual-Rollout')
            zh_bits.append('一阶段双轨闭环分歧训练')
        elif phase1_teacher in ('omniplan', 'priv_teacher'):
            if is_p1_siso:
                en_bits.append('Phase 1 Distillation + SISO')
                zh_bits.append('一阶段蒸馏（含 SISO 覆盖）')
            else:
                en_bits.append('Phase 1 Distillation')
                zh_bits.append('一阶段蒸馏')
        elif is_explicit_p1 or phase1_teacher == 'oracle':
            en_bits.append('Phase 1')
            zh_bits.append('一阶段')
    elif is_m62:
        if is_p2_aac:
            en_bits.append('Phase 2 Closed-Loop RL')
            zh_bits.append('二阶段闭环强化学习')
        elif is_p2_rloo:
            en_bits.append('Phase 2 Black-Box RL')
            zh_bits.append('二阶段纯黑盒强化学习')
        elif is_p1_dual:
            en_bits.append('Phase 1 Dual-Rollout')
            zh_bits.append('一阶段双轨闭环分歧训练')
        elif phase1_teacher in ('omniplan', 'priv_teacher'):
            if is_p1_siso:
                en_bits.append('Phase 1 Distillation + SISO')
                zh_bits.append('一阶段蒸馏（含 SISO 覆盖）')
            else:
                en_bits.append('Phase 1 Distillation')
                zh_bits.append('一阶段蒸馏')
        elif is_explicit_p1 or phase1_teacher == 'oracle':
            en_bits.append('Phase 1')
            zh_bits.append('一阶段')
    elif is_m61:
        if is_p2_aac:
            en_bits.append('Selective Null-Slot · Phase 2 Closed-Loop RL')
            zh_bits.append('选择性空槽跨回路 · 二阶段闭环强化学习')
        elif is_p2_rloo:
            en_bits.append('Selective Null-Slot · Phase 2 Black-Box RL')
            zh_bits.append('选择性空槽跨回路 · 二阶段纯黑盒强化学习')
        elif is_wcl_oracle and phase1_teacher in ('', 'oracle'):
            en_bits.append('Selective Null-Slot + Closed-Loop Oracle')
            zh_bits.append('选择性空槽跨回路 + 闭环串级教师')
        elif phase1_teacher in ('omniplan', 'priv_teacher'):
            if is_p1_siso:
                en_bits.append('Selective Null-Slot · Phase 1 Distillation + SISO')
                zh_bits.append('选择性空槽跨回路 · 一阶段蒸馏（含 SISO 覆盖）')
            else:
                en_bits.append('Selective Null-Slot · Phase 1 Distillation')
                zh_bits.append('选择性空槽跨回路 · 一阶段蒸馏')
        elif is_p1_siso:
            en_bits.append('Selective Null-Slot + SISO')
            zh_bits.append('选择性空槽跨回路 + SISO')
        elif is_explicit_p1 or phase1_teacher == 'oracle':
            en_bits.append('Selective Null-Slot · Phase 1')
            zh_bits.append('选择性空槽跨回路 · 一阶段')
        else:
            en_bits.append('Selective Null-Slot')
            zh_bits.append('选择性空槽跨回路')
    elif is_p2_aac:
        en_bits.append('Phase 2 Closed-Loop RL')
        zh_bits.append('二阶段闭环强化学习')
    elif is_p2_rloo:
        en_bits.append('Phase 2 Black-Box RL')
        zh_bits.append('二阶段纯黑盒强化学习')
    elif is_p1_aux_siso:
        en_bits.append('Phase 1 Distillation + SISO + Physics Aux')
        zh_bits.append('一阶段蒸馏（SISO + 全量物理辅助监督）')
    elif is_p1_siso:
        en_bits.append('Phase 1 Distillation + SISO')
        zh_bits.append('一阶段蒸馏（含 SISO 覆盖）')
    if seed is not None:
        en_bits.append(f'seed {seed}')
        zh_bits.append(f'种子 {seed}')
    return ' · '.join(en_bits), ' · '.join(zh_bits)


_GPU_NUMERIC_KEYS = frozenset((
    'temp_c', 'power_w', 'util_pct', 'gpu_util_pct',
    'mem_used_mb', 'mem_total_mb', 'vram_used_gb', 'vram_total_gb',
))
LINUX_WORKER_LABEL_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
_IPV4_LABEL_RE = re.compile(r'^(?:\d{1,3}\.){3}\d{1,3}$')


def _sanitize_gpu_name(raw):
    name = str(raw or '').strip()
    if not name:
        return None
    # Strip vGPU / MIG slice suffixes (e.g. "DC-2-48Q") and normalize Blackwell PRO casing.
    name = re.sub(r'\s+DC-\d+-\d+[A-Z]*$', '', name, flags=re.I).strip()
    name = re.sub(r'\bRTX\s+Pro\s+6000\b', 'RTX PRO 6000', name)
    return name or None


def _clean_gpu_dict(gpu_raw):
    if not isinstance(gpu_raw, dict):
        return None
    out = {}
    for k, v in gpu_raw.items():
        if v is None:
            continue
        if k in ('gpu_name', 'name'):
            sv = _sanitize_gpu_name(v)
            if sv is not None:
                out[k] = sv
        elif k in _GPU_NUMERIC_KEYS:
            fv = _safe_float(v)
            if fv is not None:
                out[k] = fv
        elif isinstance(v, float):
            if math.isfinite(v):
                out[k] = v
        else:
            out[k] = v
    return out or None


def _classify_host_tier(gpu_name=None, session=None, host=None, job_gpu=None):
    gn = str(gpu_name or '').lower()
    if gn:
        if any(k in gn for k in ('blackwell', 'rtx pro 6000', 'b200', 'h100', 'h200')):
            return 'flagship_g4'
        if any(k in gn for k in ('4090', '5090', '3090', 'l4', 't4', 'v100', 'a10g')):
            return 'worker'
    if str(job_gpu or '').strip().upper() == 'G4':
        return 'flagship_g4'
    sn = str(session or '').lower()
    if sn and ('g4' in sn):
        return 'flagship_g4'
    hn = str(host or '').lower()
    if hn and ('blackwell' in hn or re.search(r'(?:^|[-_:])g4(?:$|[-_:])', hn)):
        return 'flagship_g4'
    return 'worker'


def _normalize_hardware(gpu_raw, *, running=True, session=None, host=None, job_gpu=None):
    g = gpu_raw if isinstance(gpu_raw, dict) else {}
    gpu_name = _sanitize_gpu_name(g.get('gpu_name') or g.get('name'))
    if not gpu_name and str(job_gpu or '').strip():
        jg = str(job_gpu).strip()
        gpu_name = 'RTX PRO 6000 Blackwell (G4)' if jg.upper() == 'G4' else jg
    vram_total_gb = _safe_float(g.get('vram_total_gb'))
    if vram_total_gb is None and _safe_float(g.get('mem_total_mb')) is not None:
        vram_total_gb = _safe_float(g.get('mem_total_mb')) / 1024.0
    vram_used_gb = _safe_float(g.get('vram_used_gb'))
    if vram_used_gb is None and _safe_float(g.get('mem_used_mb')) is not None:
        vram_used_gb = _safe_float(g.get('mem_used_mb')) / 1024.0
    gpu_util_pct = _safe_float(g.get('gpu_util_pct'))
    if gpu_util_pct is None:
        gpu_util_pct = _safe_float(g.get('util_pct'))
    power_w = _safe_float(g.get('power_w'))
    temp_c = _safe_float(g.get('temp_c'))
    host_tier = _classify_host_tier(gpu_name=gpu_name, session=session, host=host, job_gpu=job_gpu)

    if not any(v is not None for v in (gpu_name, vram_total_gb, vram_used_gb, gpu_util_pct, power_w, temp_c)) and host_tier == 'worker':
        return None
    return {
        'gpu_name': gpu_name,
        'gpu_util_pct': round(gpu_util_pct, 1) if (running and gpu_util_pct is not None) else None,
        'vram_used_gb': round(vram_used_gb, 2) if (running and vram_used_gb is not None) else None,
        'vram_total_gb': round(vram_total_gb, 1) if vram_total_gb is not None else None,
        'power_w': round(power_w, 1) if (running and power_w is not None) else None,
        'temp_c': round(temp_c, 1) if (running and temp_c is not None) else None,
        'host_tier': host_tier,
    }


def _hours_limit(cmd):
    cap = flag(cmd, '--hours')
    if cap is not None:
        return cap
    h = next((v for m, v in TRAIN_HOURS.items() if m in cmd), None)
    if h is not None:
        return h
    if any(re.search(r'(?:^|[/\\])run_m[23][^/\\]*\.py$', str(tok)) for tok in cmd):
        return 72.
    return None


def _row_t_row(r):
    if not isinstance(r, dict):
        return None
    if _finite(r.get('t_row')):
        return float(r['t_row'])
    if _finite(r.get('step_s')):
        return float(r['step_s'])
    dr, du = r.get('dt_roll'), r.get('dt_upd')
    if _finite(dr) and _finite(du):
        return float(dr) + float(du)
    st = r.get('step_timers')
    if isinstance(st, dict):
        vals = [float(v) for k, v in st.items() if k != 't_eval_s' and _finite(v) and float(v) >= 0.0]
        if vals:
            tot = sum(vals)
            if tot > 0.0:
                return tot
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


def _int_flag(toks, name):
    raw = flag(toks, name, str)
    if raw is None:
        return None
    try:
        return int(str(raw).strip('\'"'))
    except (TypeError, ValueError):
        return None


def _m5_v5_cmd_total(toks):
    """Resolve planned total steps from M.5 V5 CLI flags (`train_m5_v5.py` / `train_m5_v5_stage1.py`)."""
    cleaned = [str(t).strip('\'"`;|&') for t in (toks or ())]
    if _is_m6_cmd(cleaned) or _is_m7_cmd(cleaned) or any(
        t in ('--m6-flagship', '--m7-flagship', '--phase1-iters', '--phase2-iters')
        or t.startswith('--phase1-iters=') or t.startswith('--phase2-iters=')
        for t in cleaned
    ):
        return None
    is_v5_unified = False
    is_v5_stage1 = False
    for i, tok in enumerate(cleaned):
        if tok == 'scripts.train_m5_v5' or (tok == '-m' and i + 1 < len(cleaned) and cleaned[i + 1] == 'scripts.train_m5_v5'):
            is_v5_unified = True
        elif tok == 'scripts.train_m5_v5_stage1' or (tok == '-m' and i + 1 < len(cleaned) and cleaned[i + 1] == 'scripts.train_m5_v5_stage1'):
            is_v5_stage1 = True
        elif re.search(r'(?:^|[/\\])train_m5_v5\.py$', tok):
            is_v5_unified = True
        elif re.search(r'(?:^|[/\\])train_m5_v5_stage1\.py$', tok):
            is_v5_stage1 = True

    has_flagship = '--v5-flagship' in cleaned
    raw_stage = flag(cleaned, '--stage', str)
    stage = str(raw_stage).strip('\'"').strip().lower() if raw_stage is not None else None
    s1a = _int_flag(cleaned, '--stage1a-iters')
    s1b = _int_flag(cleaned, '--stage1b-iters')
    s3a = _int_flag(cleaned, '--stage3a-iters')
    s3b = _int_flag(cleaned, '--stage3b-iters')
    stop_after = _int_flag(cleaned, '--stop-after')

    has_v5_flags = (
        has_flagship
        or (stage in ('1', '3a', '3b', 'all'))
        or any(v is not None for v in (s1a, s1b, s3a, s3b))
    )
    if not (is_v5_unified or is_v5_stage1 or has_v5_flags):
        return None

    if is_v5_stage1 and not is_v5_unified:
        tot = max(0, 200 if s1a is None else s1a) + max(0, 100 if s1b is None else s1b)
    elif is_v5_unified or has_flagship or stage in ('1', '3a', '3b', 'all') or s3a is not None or s3b is not None:
        eff_stage = stage if stage in ('1', '3a', '3b', 'all') else 'all'
        v_s1a = max(0, 80 if s1a is None else s1a)
        v_s1b = max(0, 80 if s1b is None else s1b)
        v_s3a = max(0, 180 if s3a is None else s3a)
        v_s3b = max(0, 100 if s3b is None else s3b)
        if eff_stage == '1':
            tot = v_s1a + v_s1b
        elif eff_stage == '3a':
            tot = v_s3a
        elif eff_stage == '3b':
            tot = v_s3b
        else:
            tot = v_s1a + v_s1b + v_s3a + v_s3b
    else:
        tot = max(0, 0 if s1a is None else s1a) + max(0, 0 if s1b is None else s1b)

    if stop_after is not None and stop_after > 0:
        tot = min(tot, stop_after)
    return tot if 0 < tot < 10**8 else None


def _m5_v5_config_total(config):
    """Resolve planned total steps from an M.5 V5 `config.json`."""
    if not isinstance(config, dict):
        return None
    pts = _cfg_get(config, 'planned_total_steps')
    if _finite(pts) and 0 < int(pts) < 10**8:
        tot = int(pts)
        sa = _cfg_get(config, 'stop_after')
        if _finite(sa) and 0 < int(sa) < tot:
            tot = int(sa)
        return tot

    trainer = str(config.get('trainer') or '').strip().lower()
    stage = str(_cfg_get(config, 'stage') or '').strip().lower()
    s1a = _cfg_get(config, 'stage1a_iters')
    s1b = _cfg_get(config, 'stage1b_iters')
    s3a = _cfg_get(config, 'stage3a_iters')
    s3b = _cfg_get(config, 'stage3b_iters')
    has_s1 = _finite(s1a) or _finite(s1b)
    has_s3 = _finite(s3a) or _finite(s3b)
    if not (has_s1 or has_s3):
        return None

    v_s1a = max(0, int(s1a)) if _finite(s1a) else 0
    v_s1b = max(0, int(s1b)) if _finite(s1b) else 0
    v_s3a = max(0, int(s3a)) if _finite(s3a) else 0
    v_s3b = max(0, int(s3b)) if _finite(s3b) else 0

    if stage == '1' or (trainer == 'm5_v5_stage1_dagger' and not has_s3):
        tot = v_s1a + v_s1b
    elif stage == '3a':
        tot = v_s3a
    elif stage == '3b':
        tot = v_s3b
    elif has_s1 and has_s3:
        tot = v_s1a + v_s1b + v_s3a + v_s3b
    elif has_s3:
        step_off = _cfg_get(config, 'step_offset')
        tot = (max(0, int(step_off)) if _finite(step_off) else 0) + v_s3a + v_s3b
    else:
        tot = v_s1a + v_s1b

    sa = _cfg_get(config, 'stop_after')
    if _finite(sa) and 0 < int(sa) < tot:
        tot = int(sa)
    return tot if 0 < tot < 10**8 else None


def _m6_cmd_total(toks):
    """Resolve planned total steps from M.6 / M.7 CLI flags (`--stage`, `--phase1-iters`, `--phase2-iters`, or RLOO v2 `--steps`)."""
    cleaned = [str(t).strip('\'"`;|&') for t in (toks or ())]
    if _is_m6_rloo_v2_cmd(cleaned):
        st = _int_flag(cleaned, '--steps')
        return st if (st is not None and 0 < st < 10**8) else None
    if not (
        _is_m6_cmd(cleaned)
        or _is_m7_cmd(cleaned)
        or any(
            t in ('--m6-flagship', '--m7-flagship', '--phase1-iters', '--phase2-iters')
            or t.startswith('--phase1-iters=') or t.startswith('--phase2-iters=')
            for t in cleaned
        )
    ):
        return None
    raw_stage = flag(cleaned, '--stage', str)
    stage = str(raw_stage).strip('\'"').strip().lower() if raw_stage is not None else 'all'
    p1 = _int_flag(cleaned, '--phase1-iters')
    p2 = _int_flag(cleaned, '--phase2-iters')
    stop_after = _int_flag(cleaned, '--stop-after')
    tot = None
    if stage == 'phase1':
        if p1 is not None:
            tot = max(0, p1)
    elif stage == 'phase2':
        if p2 is not None:
            tot = max(0, p2)
    else:
        if p1 is not None and p2 is not None:
            tot = max(0, p1) + max(0, p2)
    if tot is None:
        return None
    if stop_after is not None and stop_after > 0:
        tot = min(tot, stop_after)
    return tot if 0 < tot < 10**8 else None


def _total_rows(cmd, config=None):
    toks = words(cmd) if cmd else []
    for opt in ('--rows', '--iters', '--max-iters'):
        v = _int_flag(toks, opt)
        if v is not None:
            return None if v >= 10**8 else v
    m6_cmd_tot = _m6_cmd_total(toks)
    if m6_cmd_tot is not None:
        return m6_cmd_tot
    v5_cmd_tot = _m5_v5_cmd_total(toks)
    if v5_cmd_tot is not None:
        return v5_cmd_tot
    if isinstance(config, dict):
        pts = _cfg_get(config, 'planned_total_steps')
        if _finite(pts) and 0 < int(pts) < 10**8:
            tot = int(pts)
            sa = _cfg_get(config, 'stop_after')
            if _finite(sa) and 0 < int(sa) < tot:
                tot = int(sa)
            return tot
        for k in ('iters', 'rows', 'max_iters'):
            v = _cfg_get(config, k)
            if _finite(v) and 0 < int(v) < 10**8:
                return int(v)
        if str(config.get('trainer') or '').strip().lower() == 'm6_rloo_v2':
            v = _cfg_get(config, 'steps')
            if _finite(v) and 0 < int(v) < 10**8:
                return int(v)
        v5_cfg_tot = _m5_v5_config_total(config)
        if v5_cfg_tot is not None:
            return v5_cfg_tot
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


def _unwrap_dev_eval(r):
    if not isinstance(r, dict):
        return None
    if isinstance(r.get('dev_eval'), dict):
        merged = dict(r['dev_eval'])
        for k in ('step', 'iter', 'checkpoint_step', 'row'):
            if k not in merged and r.get(k) is not None:
                merged[k] = r[k]
        return merged
    return r


def _load_dev_bench_refs(path=None):
    """Load cached Pure-DEV Hflash Bench 0-100 reference baselines (stdlib-only, zero torch/numpy)."""
    p = Path(path) if path is not None else DEV_BENCH_REFS_PATH
    try:
        if not p.is_file():
            return None
        key = str(p.resolve())
        mtime = p.stat().st_mtime
        cached = _DEV_BENCH_REFS_CACHE.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        raw = p.read_bytes()
        data = json.loads(raw.decode('utf-8'))
        if not isinstance(data, dict) or not isinstance(data.get('modes'), dict):
            return None
        sha = hashlib.sha256(raw).hexdigest()
        _DEV_BENCH_REFS_CACHE[key] = (mtime, data)
        _DEV_BENCH_REFS_SHA_CACHE[key] = (mtime, sha)
        return data
    except (OSError, ValueError):
        return None


def _dev_bench_refs_sha256(path=None, refs=None):
    """Return exact SHA-256 hex digest of the loaded `aio/m4/dev_bench_refs.json` (or canonical digest for custom dict)."""
    if isinstance(refs, dict):
        if path is None:
            loaded = _load_dev_bench_refs()
            try:
                key = str(DEV_BENCH_REFS_PATH.resolve())
            except OSError:
                key = None
            if (
                loaded is not None
                and key is not None
                and key in _DEV_BENCH_REFS_CACHE
                and key in _DEV_BENCH_REFS_SHA_CACHE
                and (refs is _DEV_BENCH_REFS_CACHE[key][1] or refs == _DEV_BENCH_REFS_CACHE[key][1])
            ):
                return _DEV_BENCH_REFS_SHA_CACHE[key][1]
        try:
            canon = json.dumps(refs, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
            return hashlib.sha256(canon.encode('utf-8')).hexdigest()
        except (TypeError, ValueError):
            return None
    data = _load_dev_bench_refs(path=path)
    if not isinstance(data, dict):
        return None
    p = Path(path) if path is not None else DEV_BENCH_REFS_PATH
    try:
        key = str(p.resolve())
        cached = _DEV_BENCH_REFS_CACHE.get(key)
        sha_cached = _DEV_BENCH_REFS_SHA_CACHE.get(key)
        if cached is not None and sha_cached is not None and cached[1] is data:
            return sha_cached[1]
    except OSError:
        pass
    try:
        canon = json.dumps(data, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
        return hashlib.sha256(canon.encode('utf-8')).hexdigest()
    except (TypeError, ValueError):
        return None


def _smooth_neg_floor(s):
    """Exact `hflash.bench.scale.smooth_negative_floor` (stdlib math)."""
    return s if s >= 0.0 else -100.0 * math.tanh(-s / 100.0)


def _resolve_dev_bench_mode_key(mode=None, steps=None, n_scale=None):
    st = _safe_float(steps)
    ns = _safe_float(n_scale)
    m = str(mode or '').strip().lower()
    m_key = None
    if m in ('full_720', 'full720', 'full'):
        m_key = 'full_720'
    elif m in ('screen', 'screen_384', 'dev_screen', 'fast'):
        m_key = 'screen_384'
    if st is not None or ns is not None:
        if st is None or ns is None:
            return None
        if int(round(st)) == 720 and abs(ns - 1.0) <= 1e-6:
            cfg_key = 'full_720'
        elif int(round(st)) == 384 and abs(ns - 0.5) <= 1e-6:
            cfg_key = 'screen_384'
        else:
            return None
        if m_key is not None and m_key != cfg_key:
            return None
        return cfg_key
    return m_key


def _extract_unit_losses_payload(report):
    """Extract compact per-unit scored losses payload from a full `dev_diag_720` report dict."""
    if not isinstance(report, dict) or not isinstance(report.get('suites'), dict):
        return None
    cfg = report.get('config') if isinstance(report.get('config'), dict) else {}

    def _unit_losses(entry):
        units = entry.get('units')
        if not isinstance(units, list) or not units:
            return None
        flbl = entry.get('full_window_label')
        out = []
        for u in units:
            uwins = u.get('windows') if isinstance(u, dict) else None
            if not isinstance(uwins, dict):
                return None
            w = uwins.get(flbl) if isinstance(flbl, str) else None
            if not isinstance(w, dict):
                w = next((wv for wv in uwins.values() if isinstance(wv, dict) and wv.get('slot') == 'full'), None)
            if not isinstance(w, dict):
                return None
            v = _safe_float(w.get('scored_loss'))
            if v is None:
                v = _safe_float(w.get('loss'))
            if v is None:
                return None
            out.append(v)
        return out

    suites = {}
    batch_sha256 = {}
    for sname, sres in report['suites'].items():
        if not isinstance(sres, dict):
            continue
        s_str = str(sname)
        sha = sres.get('batch_sha256')
        if isinstance(sha, str) and sha:
            batch_sha256[s_str] = sha
        if sres.get('kind') == 'blind_counterfactual' or 'arms' in sres:
            arms = sres.get('arms') if isinstance(sres.get('arms'), dict) else {}
            arm_out = {}
            for aname in ('real_history', 'no_probe', 'allow_probe'):
                ares = arms.get(aname)
                if isinstance(ares, dict):
                    ul = _unit_losses(ares)
                    if ul is not None:
                        arm_out[aname] = ul
            if arm_out:
                suites[s_str] = arm_out
        else:
            ul = _unit_losses(sres)
            if ul is not None:
                suites[s_str] = ul
    if not suites:
        return None
    payload = {'suites': suites}
    if batch_sha256:
        payload['batch_sha256'] = batch_sha256
    st = _safe_float(cfg.get('steps'))
    ns = _safe_float(cfg.get('n_scale'))
    if st is not None:
        payload['steps'] = int(round(st))
    if ns is not None:
        payload['n_scale'] = float(ns)
    return payload


def _expected_normalizable_spec(ref_suites):
    """Return `(expected_normalizable_suites, expected_normalizable_arms)` for a mode's `ref_suites`."""
    expected_normalizable_suites = []
    expected_normalizable_arms = {}
    if not isinstance(ref_suites, dict):
        return expected_normalizable_suites, expected_normalizable_arms
    for sname, sref in ref_suites.items():
        if not isinstance(sref, dict) or not bool(sref.get('normalizable', False)):
            continue
        s_str = str(sname)
        expected_normalizable_suites.append(s_str)
        if isinstance(sref.get('arms'), dict):
            rarms = sref['arms']
            prim = sref.get('primary_arms')
            if isinstance(prim, (list, tuple)) and prim:
                arm_order = [str(a) for a in prim]
            else:
                arm_order = [a for a in ('real_history', 'no_probe', 'allow_probe') if a in rarms]
                for a in rarms:
                    if str(a) not in arm_order:
                        arm_order.append(str(a))
            norm_arms = [
                a for a in arm_order
                if isinstance(rarms.get(a), dict) and bool(rarms[a].get('normalizable', False))
            ]
            if not norm_arms:
                return [], {}
            expected_normalizable_arms[s_str] = norm_arms
    return expected_normalizable_suites, expected_normalizable_arms


def _clean_loss_vec(seq):
    if not isinstance(seq, (list, tuple)) or not seq:
        return None
    out = []
    for x in seq:
        v = _safe_float(x)
        if v is None:
            return None
        out.append(v)
    return out


def _inspect_unit_losses_payload_refs(unit_payload, mode=None, steps=None, n_scale=None, refs=None):
    """Inspect a `unit_scored_losses` payload for structure completeness and exact `batch_sha256` match against current refs."""
    empty = {
        'complete_structure': False,
        'all_sha_present': False,
        'sha_mismatch': False,
        'refs_match_current': False,
    }
    if not isinstance(unit_payload, dict) or not isinstance(unit_payload.get('suites'), dict):
        return empty
    eff_steps = unit_payload.get('steps') if unit_payload.get('steps') is not None else steps
    eff_n_scale = unit_payload.get('n_scale') if unit_payload.get('n_scale') is not None else n_scale
    mkey = _resolve_dev_bench_mode_key(mode=mode, steps=eff_steps, n_scale=eff_n_scale)
    ref_data = refs if isinstance(refs, dict) else _load_dev_bench_refs()
    if mkey is None or not isinstance(ref_data, dict):
        return empty
    mode_ref = (ref_data.get('modes') or {}).get(mkey)
    if not isinstance(mode_ref, dict):
        return empty
    ref_suites = mode_ref.get('suites')
    if not isinstance(ref_suites, dict) or not ref_suites:
        return empty

    expected_normalizable_suites, expected_normalizable_arms = _expected_normalizable_spec(ref_suites)
    if not expected_normalizable_suites:
        return empty

    payload_suites = {str(k): v for k, v in unit_payload['suites'].items()}
    payload_shas = {}
    for sha_key in ('batch_sha256', 'suite_batch_sha256'):
        raw_shas = unit_payload.get(sha_key)
        if isinstance(raw_shas, dict):
            for sk, sv in raw_shas.items():
                if isinstance(sv, str) and sv:
                    payload_shas[str(sk)] = sv

    sha_mismatch = False
    for s_str, sref in ref_suites.items():
        if not isinstance(sref, dict):
            continue
        exp_sha = sref.get('batch_sha256')
        if not (isinstance(exp_sha, str) and exp_sha):
            continue
        got_top = payload_shas.get(str(s_str))
        if isinstance(got_top, str) and got_top != exp_sha:
            sha_mismatch = True
        raw_s = payload_suites.get(str(s_str))
        if isinstance(raw_s, dict):
            got_inline = raw_s.get('batch_sha256')
            if isinstance(got_inline, str) and got_inline != exp_sha:
                sha_mismatch = True

    complete_structure = True
    all_sha_present = True
    for s_str in expected_normalizable_suites:
        sref = ref_suites[s_str]
        exp_sha = sref.get('batch_sha256')
        raw_s = payload_suites.get(s_str)
        got_sha = payload_shas.get(s_str)
        if not (isinstance(got_sha, str) and got_sha) and isinstance(raw_s, dict):
            got_inline = raw_s.get('batch_sha256')
            if isinstance(got_inline, str) and got_inline:
                got_sha = got_inline
        if not (isinstance(exp_sha, str) and exp_sha and isinstance(got_sha, str) and got_sha == exp_sha):
            all_sha_present = False
        if s_str not in payload_suites:
            complete_structure = False
            continue
        if s_str in expected_normalizable_arms:
            if not isinstance(raw_s, dict):
                complete_structure = False
                continue
            rarms = sref['arms']
            for aname in expected_normalizable_arms[s_str]:
                if aname not in raw_s:
                    complete_structure = False
                    continue
                aref = rarms[aname]
                arm_raw = raw_s[aname]
                if isinstance(arm_raw, dict):
                    got_asha = arm_raw.get('batch_sha256')
                    exp_asha = aref.get('batch_sha256')
                    if isinstance(got_asha, str) and isinstance(exp_asha, str) and got_asha != exp_asha:
                        sha_mismatch = True
                    arm_vec = arm_raw.get('losses') if 'losses' in arm_raw else None
                else:
                    arm_vec = arm_raw
                ul = _clean_loss_vec(arm_vec)
                hl = aref.get('hold_losses')
                ol = aref.get('oracle_losses')
                exp_n = aref.get('n_units')
                if (
                    ul is None
                    or not isinstance(hl, list)
                    or not isinstance(ol, list)
                    or len(ul) != len(hl)
                    or len(ul) != len(ol)
                    or (exp_n is not None and len(ul) != int(exp_n))
                ):
                    complete_structure = False
        else:
            ul_raw = raw_s.get('losses') if isinstance(raw_s, dict) and 'losses' in raw_s else raw_s
            ul = _clean_loss_vec(ul_raw)
            hl = sref.get('hold_losses')
            ol = sref.get('oracle_losses')
            exp_n = sref.get('n_units')
            if (
                ul is None
                or not isinstance(hl, list)
                or not isinstance(ol, list)
                or len(ul) != len(hl)
                or len(ul) != len(ol)
                or (exp_n is not None and len(ul) != int(exp_n))
            ):
                complete_structure = False

    return {
        'complete_structure': complete_structure,
        'all_sha_present': all_sha_present,
        'sha_mismatch': sha_mismatch,
        'refs_match_current': bool(complete_structure and all_sha_present and not sha_mismatch),
    }


def _check_scalar_batch_sha256(sha_map, mode=None, steps=None, n_scale=None, refs=None):
    """Return `(all_normalizable_match, any_sha_mismatch)` for a suite `batch_sha256` dict."""
    if not isinstance(sha_map, dict) or not sha_map:
        return False, False
    mkey = _resolve_dev_bench_mode_key(mode=mode, steps=steps, n_scale=n_scale)
    ref_data = refs if isinstance(refs, dict) else _load_dev_bench_refs()
    if mkey is None or not isinstance(ref_data, dict):
        return False, False
    mode_ref = (ref_data.get('modes') or {}).get(mkey)
    if not isinstance(mode_ref, dict):
        return False, False
    ref_suites = mode_ref.get('suites')
    if not isinstance(ref_suites, dict) or not ref_suites:
        return False, False
    expected_normalizable_suites, _ = _expected_normalizable_spec(ref_suites)
    if not expected_normalizable_suites:
        return False, False
    clean_shas = {str(k): v for k, v in sha_map.items() if isinstance(v, str) and v}
    sha_mismatch = False
    for s_str, sref in ref_suites.items():
        if not isinstance(sref, dict):
            continue
        exp_sha = sref.get('batch_sha256')
        got_sha = clean_shas.get(str(s_str))
        if isinstance(exp_sha, str) and exp_sha and isinstance(got_sha, str) and got_sha != exp_sha:
            sha_mismatch = True
    all_match = all(
        isinstance(ref_suites[s_str].get('batch_sha256'), str)
        and bool(ref_suites[s_str].get('batch_sha256'))
        and clean_shas.get(s_str) == ref_suites[s_str].get('batch_sha256')
        for s_str in expected_normalizable_suites
    )
    return bool(all_match and not sha_mismatch), sha_mismatch


def _score_unit_losses_payload_stdlib(unit_payload, mode=None, steps=None, n_scale=None, refs=None):
    """Exact stdlib-only per-unit 0-100 scoring from a compact `unit_scored_losses` payload.

    Enforces strict suite, multi-arm, unit-count, and `batch_sha256` completeness against
    `ref_suites`: returns `None` whenever ANY expected normalizable suite or normalizable arm
    is missing, has a mismatched unit count, or has a `batch_sha256` mismatch.
    """
    if not isinstance(unit_payload, dict) or not isinstance(unit_payload.get('suites'), dict):
        return None
    eff_steps = unit_payload.get('steps') if unit_payload.get('steps') is not None else steps
    eff_n_scale = unit_payload.get('n_scale') if unit_payload.get('n_scale') is not None else n_scale
    mkey = _resolve_dev_bench_mode_key(mode=mode, steps=eff_steps, n_scale=eff_n_scale)
    ref_data = refs if isinstance(refs, dict) else _load_dev_bench_refs()
    if mkey is None or not isinstance(ref_data, dict):
        return None
    mode_ref = (ref_data.get('modes') or {}).get(mkey)
    if not isinstance(mode_ref, dict):
        return None
    ref_suites = mode_ref.get('suites')
    if not isinstance(ref_suites, dict) or not ref_suites:
        return None

    expected_normalizable_suites, expected_normalizable_arms = _expected_normalizable_spec(ref_suites)
    if not expected_normalizable_suites:
        return None

    payload_suites = {str(k): v for k, v in unit_payload['suites'].items()}

    # Digest guard: if `batch_sha256` is present on both payload and ref for any suite, reject mismatches.
    payload_shas = {}
    for sha_key in ('batch_sha256', 'suite_batch_sha256'):
        raw_shas = unit_payload.get(sha_key)
        if isinstance(raw_shas, dict):
            for sk, sv in raw_shas.items():
                if isinstance(sv, str) and sv:
                    payload_shas[str(sk)] = sv
    for s_str, sref in ref_suites.items():
        if not isinstance(sref, dict):
            continue
        exp_sha = sref.get('batch_sha256')
        if not (isinstance(exp_sha, str) and exp_sha):
            continue
        got_top = payload_shas.get(str(s_str))
        if isinstance(got_top, str) and got_top != exp_sha:
            return None
        raw_s = payload_suites.get(str(s_str))
        if isinstance(raw_s, dict):
            got_inline = raw_s.get('batch_sha256')
            if isinstance(got_inline, str) and got_inline != exp_sha:
                return None

    def _vec_score(ul, hl, ol, tf):
        denom_f = max(_safe_float(tf) or 1e-9, 1e-9)
        tot = 0.0
        for j, h, o in zip(ul, hl, ol):
            raw_s = 100.0 * (float(h) - float(j)) / max(float(h) - float(o), denom_f)
            shaped = _smooth_neg_floor(raw_s)
            if shaped > DEV_BENCH_SCORE_MAX:
                shaped = DEV_BENCH_SCORE_MAX
            elif shaped < DEV_BENCH_SCORE_MIN:
                shaped = DEV_BENCH_SCORE_MIN
            tot += shaped
        return tot / float(len(ul))

    suite_scores = []
    for s_str in expected_normalizable_suites:
        if s_str not in payload_suites:
            return None
        sref = ref_suites[s_str]
        raw_s = payload_suites[s_str]
        if s_str in expected_normalizable_arms:
            if not isinstance(raw_s, dict):
                return None
            rarms = sref['arms']
            arm_vals = []
            for aname in expected_normalizable_arms[s_str]:
                if aname not in raw_s:
                    return None
                aref = rarms[aname]
                arm_raw = raw_s[aname]
                if isinstance(arm_raw, dict):
                    got_asha = arm_raw.get('batch_sha256')
                    exp_asha = aref.get('batch_sha256')
                    if isinstance(got_asha, str) and isinstance(exp_asha, str) and got_asha != exp_asha:
                        return None
                    arm_vec = arm_raw.get('losses') if 'losses' in arm_raw else None
                else:
                    arm_vec = arm_raw
                ul = _clean_loss_vec(arm_vec)
                hl = aref.get('hold_losses')
                ol = aref.get('oracle_losses')
                exp_n = aref.get('n_units')
                if (
                    ul is None
                    or not isinstance(hl, list)
                    or not isinstance(ol, list)
                    or len(ul) != len(hl)
                    or len(ul) != len(ol)
                    or (exp_n is not None and len(ul) != int(exp_n))
                ):
                    return None
                arm_vals.append(_vec_score(ul, hl, ol, aref.get('tau_floor')))
            if len(arm_vals) != len(expected_normalizable_arms[s_str]):
                return None
            suite_scores.append(round(sum(arm_vals) / float(len(arm_vals)), 4))
        else:
            ul_raw = raw_s.get('losses') if isinstance(raw_s, dict) and 'losses' in raw_s else raw_s
            ul = _clean_loss_vec(ul_raw)
            hl = sref.get('hold_losses')
            ol = sref.get('oracle_losses')
            exp_n = sref.get('n_units')
            if (
                ul is None
                or not isinstance(hl, list)
                or not isinstance(ol, list)
                or len(ul) != len(hl)
                or len(ul) != len(ol)
                or (exp_n is not None and len(ul) != int(exp_n))
            ):
                return None
            suite_scores.append(round(_vec_score(ul, hl, ol, sref.get('tau_floor')), 4))
    if len(suite_scores) != len(expected_normalizable_suites):
        return None
    return round(sum(suite_scores) / float(len(suite_scores)), 2)


def _score_dev_report_per_unit_stdlib(report, refs=None):
    """Exact stdlib-only per-unit 0-100 scoring for a full `dev_diag_720` report dict."""
    payload = _extract_unit_losses_payload(report)
    if payload is None:
        return None
    return _score_unit_losses_payload_stdlib(payload, refs=refs)


def _bench_refs_payload(refs=None):
    """Build compact top-level `bench_refs` object for `train-status.json` reference lines."""
    ref_data = refs if isinstance(refs, dict) else _load_dev_bench_refs()
    if not isinstance(ref_data, dict):
        return {'hold': 0.0, 'oracle': 100.0}
    modes = ref_data.get('modes') or {}
    full_s = (modes.get('full_720') or {}).get('summary') or {}
    scr_s = (modes.get('screen_384') or {}).get('summary') or {}
    out = {
        'hold': 0.0,
        'oracle': 100.0,
        'refs_sha256': _dev_bench_refs_sha256(refs=ref_data),
        'omniplan_dev_full720': _rfloat(full_s.get('omniplan_score'), 2),
        'static_mpc_dev_full720': _rfloat(full_s.get('static_mpc_score'), 2),
        'omniplan_dev_screen384': _rfloat(scr_s.get('omniplan_score'), 2),
        'static_mpc_dev_screen384': _rfloat(scr_s.get('static_mpc_score'), 2),
        'omniplan_safe_full720': _rfloat(full_s.get('omniplan_safe_pct'), 2),
        'static_mpc_safe_full720': _rfloat(full_s.get('static_mpc_safe_pct'), 2),
        'omniplan_safe_screen384': _rfloat(scr_s.get('omniplan_safe_pct'), 2),
        'static_mpc_safe_screen384': _rfloat(scr_s.get('static_mpc_safe_pct'), 2),
    }
    return {k: v for k, v in out.items() if v is not None}


def _resolve_eval_record_mode(r, default_mode=None):
    raw_mode = str(r.get('mode') or r.get('eval_mode') or default_mode or '').strip().lower()
    if raw_mode in ('full_720', 'full720', 'full'):
        return 'full_720'
    if raw_mode in ('screen', 'screen_384', 'dev_screen', 'fast'):
        return 'screen'
    if _safe_float(r.get('dev_full720_score')) is not None:
        return 'full_720'
    if (_safe_float(r.get('steps')) or 0) >= 720 and (_safe_float(r.get('n_scale')) or 1.0) >= 1.0:
        return 'full_720'
    return 'screen'


def _extract_record_refs_sha256(raw, r):
    """Extract an explicit `bench_refs_sha256` / `refs_sha256` digest string if present on a record."""
    sources = []
    if isinstance(r, dict):
        sources.append(r)
        if isinstance(r.get('bench_refs'), dict):
            sources.append(r['bench_refs'])
    if isinstance(raw, dict) and raw is not r:
        sources.append(raw)
        if isinstance(raw.get('bench_refs'), dict):
            sources.append(raw['bench_refs'])
    for src in sources:
        for k in ('bench_refs_sha256', 'refs_sha256'):
            val = src.get(k)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _is_approx_bench_score(raw, r, rep=None):
    for src in (r, raw, rep):
        if isinstance(src, dict) and bool(src.get('bench_score_approx')):
            return True
    return False


def _extract_exact_bench_score_with_meta(raw, r, mode=None, refs=None):
    """Return `(bench_score, is_recomputed, refs_match_current, bench_refs_sha256, historical_ref_mismatch)`.

    Enforces strict suite/arm/unit-count completeness (PR #835) and same-version immutability
    (#8278799194):
    - Incomplete payloads or records carrying explicit `complete_suite_set=False` / non-empty
      `batch_sha256_mismatches` ALWAYS return `bench_score=None`.
    - Complete payloads whose `batch_sha256` is present AND matches ALL expected normalizable
      suites of current `dev_bench_refs.json` (with zero digest mismatches) recompute the exact
      per-unit score against current refs and stamp `refs_match_current=True,
      historical_ref_mismatch=False, bench_refs_sha256=<current_sha>`.
    - Complete payloads with unknown (`batch_sha256` missing/partial) or mismatched
      `batch_sha256` are NEVER recomputed against current refs: they preserve the archived
      stored `bench_score` verbatim ONLY if finite and not approximated (`bench_score_approx`
      not truthy), else `None`, stamped `refs_match_current=False, historical_ref_mismatch=True`.
    """
    current_refs_sha = _dev_bench_refs_sha256(refs=refs)
    rec_refs_sha = _extract_record_refs_sha256(raw, r)
    old_sha = rec_refs_sha if (isinstance(rec_refs_sha, str) and rec_refs_sha and rec_refs_sha != current_refs_sha) else None

    if (isinstance(raw, dict) and raw.get('complete_suite_set') is False) or r.get('complete_suite_set') is False:
        return None, True, False, old_sha, False
    raw_mm = raw.get('batch_sha256_mismatches') if isinstance(raw, dict) else None
    r_mm = r.get('batch_sha256_mismatches')
    if (isinstance(raw_mm, dict) and raw_mm) or (isinstance(r_mm, dict) and r_mm):
        return None, True, False, old_sha, True

    rep = (raw.get('report') if isinstance(raw, dict) else None) or r.get('report')
    approx_score = _is_approx_bench_score(raw, r, rep)
    usl = None
    eff_mode = mode
    eff_steps = r.get('steps')
    eff_n_scale = r.get('n_scale')
    if isinstance(rep, dict) and isinstance(rep.get('suites'), dict):
        if rep.get('complete_suite_set') is False:
            return None, True, False, old_sha, False
        rep_mm = rep.get('batch_sha256_mismatches')
        if isinstance(rep_mm, dict) and rep_mm:
            return None, True, False, old_sha, True
        usl = _extract_unit_losses_payload(rep)
        if usl is None:
            return None, True, False, old_sha, False
        eff_mode = None
        eff_steps = usl.get('steps')
        eff_n_scale = usl.get('n_scale')
    else:
        cand_usl = (raw.get('unit_scored_losses') if isinstance(raw, dict) else None) or r.get('unit_scored_losses')
        if isinstance(cand_usl, dict) and isinstance(cand_usl.get('suites'), dict):
            usl = cand_usl

    if usl is not None:
        usl_for_check = usl
        sha_conflict = False
        top_sha_map = r.get('batch_sha256') if isinstance(r.get('batch_sha256'), dict) else (
            raw.get('batch_sha256') if isinstance(raw, dict) and isinstance(raw.get('batch_sha256'), dict) else None
        )
        if isinstance(top_sha_map, dict) and top_sha_map:
            existing_shas = {}
            for sha_key in ('batch_sha256', 'suite_batch_sha256'):
                raw_shas = usl.get(sha_key)
                if isinstance(raw_shas, dict):
                    for sk, sv in raw_shas.items():
                        if isinstance(sv, str) and sv:
                            existing_shas[str(sk)] = sv
            merged_shas = dict(existing_shas)
            for sk, sv in top_sha_map.items():
                if not (isinstance(sv, str) and sv):
                    continue
                s_key = str(sk)
                if s_key in existing_shas and existing_shas[s_key] != sv:
                    sha_conflict = True
                elif s_key not in merged_shas:
                    merged_shas[s_key] = sv
            if merged_shas != existing_shas:
                usl_for_check = dict(usl)
                usl_for_check['batch_sha256'] = merged_shas

        insp = _inspect_unit_losses_payload_refs(
            usl_for_check,
            mode=eff_mode,
            steps=eff_steps,
            n_scale=eff_n_scale,
            refs=refs,
        )
        if not insp['complete_structure']:
            return None, True, False, old_sha, False
        # Same-version gate BEFORE recomputation (#8278799194):
        # Only recompute per-unit bench_score against current refs when suite structure is
        # complete AND `batch_sha256` is present and matches current refs on ALL required suites.
        # Unknown-version (missing/partial `batch_sha256`) or mismatched-version complete records
        # NEVER recompute against current refs — preserve non-approx stored `bench_score` verbatim
        # (or `None` if absent/approx) with `refs_match_current=False, historical_ref_mismatch=True`.
        if not insp['refs_match_current'] or sha_conflict:
            stored_bs = None
            if not approx_score:
                stored_bs = _safe_float(r.get('bench_score'))
                if stored_bs is None and isinstance(raw, dict):
                    stored_bs = _safe_float(raw.get('bench_score'))
                if stored_bs is None and isinstance(rep, dict):
                    stored_bs = _safe_float(rep.get('bench_score'))
            return stored_bs, (stored_bs is not None), False, old_sha, True
        bs = _score_unit_losses_payload_stdlib(
            usl_for_check,
            mode=eff_mode,
            steps=eff_steps,
            n_scale=eff_n_scale,
            refs=refs,
        )
        if bs is None:
            return None, True, False, old_sha, False
        return bs, True, True, current_refs_sha, False

    recomp = bool(
        (raw.get('_bench_score_recomputed') if isinstance(raw, dict) else False)
        or r.get('_bench_score_recomputed')
    )
    bs = None if approx_score else _safe_float(r.get('bench_score'))
    if bs is None and not approx_score and isinstance(raw, dict):
        bs = _safe_float(raw.get('bench_score'))
    raw_sha_map = r.get('batch_sha256') if isinstance(r.get('batch_sha256'), dict) else (
        raw.get('batch_sha256') if isinstance(raw, dict) and isinstance(raw.get('batch_sha256'), dict) else None
    )
    if isinstance(raw_sha_map, dict) and raw_sha_map:
        all_sha, sha_mm = _check_scalar_batch_sha256(
            raw_sha_map,
            mode=mode,
            steps=r.get('steps'),
            n_scale=r.get('n_scale'),
            refs=refs,
        )
        if sha_mm:
            return bs, recomp, False, old_sha, True
        if all_sha and current_refs_sha:
            return bs, recomp, True, current_refs_sha, False

    explicit_disavow = (
        r.get('refs_match_current') is False
        or r.get('historical_ref_mismatch') is True
        or (isinstance(raw, dict) and (raw.get('refs_match_current') is False or raw.get('historical_ref_mismatch') is True))
    )
    explicit_match = bool(
        not explicit_disavow
        and current_refs_sha
        and isinstance(rec_refs_sha, str)
        and rec_refs_sha == current_refs_sha
    )
    out_sha = current_refs_sha if explicit_match else old_sha
    hist_mm = bool((not explicit_match) and (bs is not None or old_sha is not None or explicit_disavow))
    return bs, recomp, explicit_match, out_sha, hist_mm


def _extract_exact_bench_score_with_source(raw, r, mode=None):
    """Return `(bench_score, is_recomputed)` preferring live per-unit recomputation over a stored scalar."""
    bs, is_recomp, _, _, _ = _extract_exact_bench_score_with_meta(raw, r, mode=mode)
    return bs, is_recomp


def _extract_exact_bench_score(raw, r, mode=None):
    """Return exact per-unit `bench_score` preferring `report` / `unit_scored_losses` over stored scalar (NEVER suite means)."""
    bs, _ = _extract_exact_bench_score_with_source(raw, r, mode=mode)
    return bs


def _extract_dev_eval_metrics(rows, eval_rows=None, max_step=None, eval_curve=None, invalidated_keys=None):
    """Extract latest M.4 / M.5 pure-DEV metrics (`bench_score` strictly exact per-unit, `safe_pct`, raw diagnostics).

    Never backfills `bench_score` from suite-level `suite_losses`, never accepts partial/digest-mismatched
    per-unit payloads, and never mixes exam modes when selecting the top-level `bench_score` (prefers
    exact `full_720` over exact `screen`). Prefers recomputed per-unit scores over stale scalar
    `bench_score` entries at the same step.
    """
    legacy_cand = None
    safe_cand = None
    candidates_by_mode = {}
    invalidated = set(invalidated_keys or ())
    for is_curve, src in ((False, rows or ()), (False, eval_rows or ()), (True, eval_curve or ())):
        for raw in src:
            if _is_privileged_diag_record(raw):
                continue
            r = _unwrap_dev_eval(raw)
            if not isinstance(r, dict) or _is_tracks_eval_record(r) or _is_privileged_diag_record(r):
                continue
            st = _record_step(r)
            if max_step is not None and st is not None and st > int(max_step):
                continue
            if not is_curve:
                has_legacy = any(_finite(r.get(k)) for k in ('dev_score', 'dev_hflash_score', 'dev_combined_score'))
                if has_legacy:
                    if legacy_cand is None:
                        legacy_cand = r
                    else:
                        st_c = _record_step(legacy_cand)
                        if st is not None and (st_c is None or st >= st_c):
                            legacy_cand = r
            sf = _safe_float(r.get('safe_pct'))
            if sf is None:
                sf = _safe_float(r.get('mean_safe_pct'))
            if sf is not None and (not is_curve or safe_cand is None):
                if safe_cand is None or (st is not None and (safe_cand[0] is None or st >= safe_cand[0])):
                    safe_cand = (st, sf)
            mode = _resolve_eval_record_mode(r)
            bs, is_recomp, refs_match, refs_sha, hist_mm = _extract_exact_bench_score_with_meta(raw, r, mode=mode)
            if bs is None:
                if is_recomp:
                    invalidated.add((mode, st))
                continue
            mode_cands = candidates_by_mode.setdefault(mode, {})
            prev = mode_cands.get(st)
            if prev is None:
                mode_cands[st] = (is_recomp, bs, sf, refs_match, refs_sha, hist_mm)
            else:
                prev_recomp = prev[0]
                if is_recomp or is_curve or not prev_recomp:
                    use_recomp = is_recomp or (is_curve and prev_recomp)
                    use_match = refs_match if (is_recomp or is_curve or not prev[3]) else prev[3]
                    use_sha = refs_sha if (is_recomp or is_curve or not prev[4]) else prev[4]
                    use_hist = (not use_match) if (is_recomp or is_curve) else (prev[5] if prev[3] else hist_mm)
                    mode_cands[st] = (use_recomp, bs, sf if sf is not None else prev[2], use_match, use_sha, use_hist)
    bench_by_mode = {}
    for mode, mode_cands in candidates_by_mode.items():
        best = None
        for st, (is_recomp, bs, sf, refs_match, refs_sha, hist_mm) in mode_cands.items():
            if (mode, st) in invalidated:
                continue
            if best is None:
                best = (st, is_recomp, bs, sf, refs_match, refs_sha, hist_mm)
            else:
                prev_st = best[0]
                if st is not None and (prev_st is None or st > prev_st):
                    best = (st, is_recomp, bs, sf, refs_match, refs_sha, hist_mm)
        if best is not None:
            bench_by_mode[mode] = best
    if legacy_cand is None and safe_cand is None and not bench_by_mode:
        return {}
    out = {}
    if legacy_cand is not None:
        for k in ('dev_score', 'dev_hflash_score', 'dev_combined_score', 'best_dev', 'best_hflash'):
            if _finite(legacy_cand.get(k)):
                out[k] = round(float(legacy_cand[k]), 6)
        for k in ('best_step', 'best_hflash_step'):
            if _finite(legacy_cand.get(k)):
                out[k] = int(legacy_cand[k])
    chosen_mode = 'full_720' if 'full_720' in bench_by_mode else ('screen' if 'screen' in bench_by_mode else None)
    chosen_bench = bench_by_mode.get(chosen_mode) if chosen_mode is not None else None
    if chosen_bench is not None:
        out['bench_score'] = round(float(chosen_bench[2]), 2)
        out['bench_score_mode'] = chosen_mode
        out['refs_match_current'] = bool(chosen_bench[4])
        out['historical_ref_mismatch'] = bool(not chosen_bench[4])
        if isinstance(chosen_bench[5], str) and chosen_bench[5]:
            out['bench_refs_sha256'] = chosen_bench[5]
        if chosen_bench[3] is not None:
            out['safe_pct'] = round(float(chosen_bench[3]), 2)
    if 'safe_pct' not in out and safe_cand is not None:
        out['safe_pct'] = round(float(safe_cand[1]), 2)
    st_ev = None
    if chosen_bench is not None and chosen_bench[0] is not None:
        st_ev = chosen_bench[0]
    elif legacy_cand is not None:
        st_ev = _record_step(legacy_cand)
    elif safe_cand is not None:
        st_ev = safe_cand[0]
    if st_ev is not None:
        out['dev_eval_step'] = int(st_ev)
    return out


def _read_all_metrics(path, max_step=None):
    """Stream all valid metric rows from metrics.jsonl (skipping malformed/final lines)."""
    rows = []
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(r, dict) or 'final' in r:
                    continue
                st = _row_step(r)
                if st is None:
                    continue
                if max_step is not None and st > int(max_step):
                    continue
                rows.append(r)
    except OSError:
        return []
    return rows


def _downsample_train_metrics(rows, max_points=CURVE_MAX_TRAIN_POINTS, alpha=CURVE_OP_EMA_ALPHA):
    """Build compact, strictly finite learning-curve train points with EMA-smoothed op_cost.

    Preserves the first step and the latest step, computes sequential `op_ema` over all raw rows
    prior to downsampling, and averages non-null values inside interior bins so sparse fields such
    as `aux_sign_acc` (null on mechanistic batches) plot cleanly without NaNs.
    """
    by_step = {}
    last_step = None
    for r in rows or ():
        if not isinstance(r, dict):
            continue
        st = _row_step(r)
        if st is None:
            continue
        st = int(st)
        # When a resumed run appends from an earlier checkpoint (e.g., OOM at step 98 ->
        # resume from step 75), prune abandoned forward steps (>= st) so ghost steps from
        # the crashed branch never linger past the active step or distort sequential op_ema.
        if last_step is not None and st <= last_step:
            by_step = {k: v for k, v in by_step.items() if k < st}
        last_step = st
        op_cost = _safe_float(r.get('op_cost'))
        if op_cost is None:
            op_cost = _safe_float(r.get('mean_raw_op'))
        if op_cost is None:
            op_cost = _safe_float(r.get('raw_op'))
        loss_total = _safe_float(r.get('loss_total'))
        if loss_total is None:
            loss_total = _safe_float(r.get('loss'))
        trip_rate = _safe_float(r.get('trip_rate'))
        aux_sign_acc = _safe_float(r.get('aux_sign_acc'))
        kl_ema = _safe_float(r.get('kl_ema'))
        if kl_ema is None:
            kl_ema = _safe_float(r.get('kl'))
        grad_norm = _safe_float(r.get('grad_norm'))
        step_s = _safe_float(r.get('step_s'))
        if step_s is None:
            step_s = _row_t_row(r)
        # Skip rows that have no plottable training dynamics at all.
        if all(v is None for v in (op_cost, loss_total, trip_rate, aux_sign_acc, kl_ema, grad_norm, step_s)):
            continue
        by_step[int(st)] = {
            'step': int(st),
            'op_cost': op_cost,
            'loss_total': loss_total,
            'trip_rate': trip_rate,
            'aux_sign_acc': aux_sign_acc,
            'kl_ema': kl_ema,
            'grad_norm': grad_norm,
            'step_s': step_s,
        }
    if not by_step:
        return []
    ordered = [by_step[k] for k in sorted(by_step)]

    # Compute exact sequential EMA over all raw steps before any downsampling.
    ema = None
    a = float(alpha)
    for pt in ordered:
        op = pt['op_cost']
        if op is not None:
            ema = op if ema is None else (1.0 - a) * ema + a * op
        pt['op_ema'] = ema

    def _fmt(pt):
        return {
            'step': int(pt['step']),
            'op_cost': round(pt['op_cost'], 3) if pt['op_cost'] is not None else None,
            'op_ema': round(pt['op_ema'], 3) if pt['op_ema'] is not None else None,
            'loss_total': round(pt['loss_total'], 3) if pt['loss_total'] is not None else None,
            'trip_rate': round(pt['trip_rate'], 4) if pt['trip_rate'] is not None else None,
            'aux_sign_acc': round(pt['aux_sign_acc'], 4) if pt['aux_sign_acc'] is not None else None,
            'kl_ema': round(pt['kl_ema'], 4) if pt['kl_ema'] is not None else None,
            'grad_norm': round(pt['grad_norm'], 3) if pt['grad_norm'] is not None else None,
            'step_s': round(pt['step_s'], 2) if pt['step_s'] is not None else None,
        }

    cap = max(3, int(max_points))
    if len(ordered) <= cap:
        return [_fmt(p) for p in ordered]

    out = [_fmt(ordered[0])]
    interior = ordered[1:-1]
    n_bins = cap - 2
    m = len(interior)

    def _mean(bucket, key):
        vals = [b[key] for b in bucket if b[key] is not None]
        return (sum(vals) / len(vals)) if vals else None

    for i in range(n_bins):
        lo = (i * m) // n_bins
        hi = ((i + 1) * m) // n_bins
        if hi <= lo:
            continue
        bucket = interior[lo:hi]
        out.append(_fmt({
            'step': bucket[-1]['step'],
            'op_cost': _mean(bucket, 'op_cost'),
            'op_ema': bucket[-1]['op_ema'],
            'loss_total': _mean(bucket, 'loss_total'),
            'trip_rate': _mean(bucket, 'trip_rate'),
            'aux_sign_acc': _mean(bucket, 'aux_sign_acc'),
            'kl_ema': _mean(bucket, 'kl_ema'),
            'grad_norm': _mean(bucket, 'grad_norm'),
            'step_s': _mean(bucket, 'step_s'),
        }))
    out.append(_fmt(ordered[-1]))
    return out


def _extract_eval_point_with_prov(rec, default_mode=None):
    """Extract `(point, bench_score_recomputed)` for one pure-DEV eval record.

    Historical points containing only suite-level `suite_losses` keep their raw fields (`mean_loss`,
    `safe_pct`, `dev_score`, etc.) with `bench_score=None` and are NEVER backfilled from suite means.
    """
    if _is_privileged_diag_record(rec):
        return None, False
    r = _unwrap_dev_eval(rec)
    if not isinstance(r, dict):
        return None, False
    if _is_tracks_eval_record(r) or _is_privileged_diag_record(r):
        return None, False
    st = _record_step(r)
    if st is None:
        return None, False
    dev_score = _safe_float(r.get('dev_score'))
    if dev_score is None:
        dev_score = _safe_float(r.get('dev_full720_score'))
    if dev_score is None:
        dev_score = _safe_float(r.get('dev_screen_score'))
    mean_loss = _safe_float(r.get('mean_loss'))
    if mean_loss is None and isinstance(r.get('suite_losses'), dict):
        l_vals = [_safe_float(v) for v in r['suite_losses'].values()]
        l_clean = [v for v in l_vals if v is not None]
        if l_clean:
            mean_loss = sum(l_clean) / float(len(l_clean))
    mean_in_band_pct = _safe_float(r.get('mean_in_band_pct'))
    safe_pct = _safe_float(r.get('safe_pct'))
    if safe_pct is None:
        safe_pct = _safe_float(r.get('mean_safe_pct'))
    if safe_pct is None and isinstance(r.get('suite_safe_pct'), dict):
        s_vals = [_safe_float(v) for v in r['suite_safe_pct'].values()]
        s_clean = [v for v in s_vals if v is not None]
        if s_clean:
            safe_pct = sum(s_clean) / float(len(s_clean))

    mode = _resolve_eval_record_mode(r, default_mode=default_mode)
    bench_score, is_recomp, refs_match, refs_sha, hist_mm = _extract_exact_bench_score_with_meta(rec, r, mode=mode)

    if bench_score is None and not is_recomp and not hist_mm and dev_score is None and mean_loss is None and safe_pct is None:
        return None, False

    pt = {
        'step': int(st),
        'mode': mode,
        'bench_score': round(bench_score, 2) if bench_score is not None else None,
        'safe_pct': round(safe_pct, 2) if safe_pct is not None else None,
        'dev_score': round(dev_score, 4) if dev_score is not None else None,
        'mean_loss': round(mean_loss, 3) if mean_loss is not None else None,
        'mean_in_band_pct': round(mean_in_band_pct, 2) if mean_in_band_pct is not None else None,
        'mean_safe_pct': round(safe_pct, 2) if safe_pct is not None else None,
        'refs_match_current': bool(refs_match),
        'historical_ref_mismatch': bool(hist_mm),
    }
    if isinstance(refs_sha, str) and refs_sha:
        pt['bench_refs_sha256'] = refs_sha
    return pt, is_recomp


def _extract_eval_point(rec, default_mode=None):
    """Extract one normalized pure-DEV eval point with strictly exact per-unit `bench_score` and `safe_pct`.

    Historical points containing only suite-level `suite_losses` keep their raw fields (`mean_loss`,
    `safe_pct`, `dev_score`, etc.) with `bench_score=None` and are NEVER backfilled from suite means.
    """
    pt, _ = _extract_eval_point_with_prov(rec, default_mode=default_mode)
    return pt


def _merge_eval_point(prev, curr, *, preserve_bench_score=False, force_bench_score=False):
    """Merge duplicate `(step, mode)` eval points without losing richer or recomputed `bench_score` / ref-version metadata."""
    if prev is None:
        return curr
    merged = dict(prev)
    ref_keys = ('refs_match_current', 'historical_ref_mismatch', 'bench_refs_sha256')
    for k, v in curr.items():
        if k == 'bench_score':
            if force_bench_score:
                merged['bench_score'] = v
                continue
            if preserve_bench_score:
                continue
        if k in ref_keys:
            continue
        if v is not None:
            merged[k] = v
    if force_bench_score:
        merged['refs_match_current'] = bool(curr.get('refs_match_current', False))
        merged['historical_ref_mismatch'] = bool(curr.get('historical_ref_mismatch', False))
        if isinstance(curr.get('bench_refs_sha256'), str) and curr['bench_refs_sha256']:
            merged['bench_refs_sha256'] = curr['bench_refs_sha256']
        else:
            merged.pop('bench_refs_sha256', None)
    elif preserve_bench_score:
        pass
    else:
        prev_match = prev.get('refs_match_current') is True
        curr_match = curr.get('refs_match_current') is True
        curr_sha = curr.get('bench_refs_sha256') if isinstance(curr.get('bench_refs_sha256'), str) and curr.get('bench_refs_sha256') else None
        if curr_match:
            merged['refs_match_current'] = True
            merged['historical_ref_mismatch'] = False
            if curr_sha:
                merged['bench_refs_sha256'] = curr_sha
        elif prev_match and not curr_sha:
            merged['refs_match_current'] = True
            merged['historical_ref_mismatch'] = False
        else:
            merged['refs_match_current'] = False
            merged['historical_ref_mismatch'] = bool(
                prev.get('historical_ref_mismatch') or curr.get('historical_ref_mismatch')
            )
            if curr_sha:
                merged['bench_refs_sha256'] = curr_sha
    return merged


def _normalize_eval_curve_with_invalidated(eval_rows=None, full_eval_docs=None, best_docs=None, log_text=None, max_step=None):
    """Merge, deduplicate, and sort all pure-DEV eval points alongside `(mode, step)` keys invalidated by incomplete/mismatched payloads."""
    by_key = {}
    recomputed_keys = set()
    invalidated_keys = set()
    if isinstance(log_text, str) and log_text:
        for m in DEV_LOG_RE.finditer(log_text):
            mode = 'full_720' if m.group(1) == 'full720' else 'screen'
            st = int(m.group(2))
            if max_step is not None and st > int(max_step):
                continue
            ds = _safe_float(m.group(3))
            ml = _safe_float(m.group(4))
            ib = _safe_float(m.group(5))
            sf = _safe_float(m.group(6))
            if ds is None and ml is None:
                continue
            by_key[(st, mode)] = _merge_eval_point(by_key.get((st, mode)), {
                'step': st,
                'mode': mode,
                'bench_score': None,
                'safe_pct': round(sf, 2) if sf is not None else None,
                'dev_score': round(ds, 4) if ds is not None else None,
                'mean_loss': round(ml, 3) if ml is not None else None,
                'mean_in_band_pct': round(ib, 2) if ib is not None else None,
                'mean_safe_pct': round(sf, 2) if sf is not None else None,
                'refs_match_current': False,
                'historical_ref_mismatch': False,
            })
        for m in DEV_BENCH_LOG_RE.finditer(log_text):
            mode = 'full_720' if m.group(1) == 'full720' else 'screen'
            st = int(m.group(2))
            if max_step is not None and st > int(max_step):
                continue
            bs = _safe_float(m.group(3))
            sf = _safe_float(m.group(4))
            ml = _safe_float(m.group(5))
            ib = _safe_float(m.group(6))
            if bs is None and sf is None:
                continue
            by_key[(st, mode)] = _merge_eval_point(by_key.get((st, mode)), {
                'step': st,
                'mode': mode,
                'bench_score': round(bs, 2) if bs is not None else None,
                'safe_pct': round(sf, 2) if sf is not None else None,
                'dev_score': None,
                'mean_loss': round(ml, 3) if ml is not None else None,
                'mean_in_band_pct': round(ib, 2) if ib is not None else None,
                'mean_safe_pct': round(sf, 2) if sf is not None else None,
                'refs_match_current': False,
                'historical_ref_mismatch': bool(bs is not None),
            })
    for src, def_mode in ((eval_rows or (), None), (full_eval_docs or (), 'full_720'), (best_docs or (), None)):
        for rec in src:
            pt, is_recomp = _extract_eval_point_with_prov(rec, default_mode=def_mode)
            if pt is None:
                continue
            if max_step is not None and pt['step'] > int(max_step):
                continue
            key = (pt['step'], pt['mode'])
            preserve = (key in recomputed_keys) and not is_recomp
            by_key[key] = _merge_eval_point(
                by_key.get(key),
                pt,
                preserve_bench_score=preserve,
                force_bench_score=is_recomp,
            )
            if is_recomp:
                recomputed_keys.add(key)
                if pt.get('bench_score') is None:
                    invalidated_keys.add((pt['mode'], pt['step']))
                else:
                    invalidated_keys.discard((pt['mode'], pt['step']))
    keys = sorted(by_key, key=lambda k: (k[0], 0 if k[1] == 'screen' else 1))
    pts = [
        by_key[k] for k in keys
        if any(by_key[k].get(f) is not None for f in ('bench_score', 'safe_pct', 'dev_score', 'mean_loss'))
    ]
    return pts, invalidated_keys


def _normalize_eval_curve(eval_rows=None, full_eval_docs=None, best_docs=None, log_text=None, max_step=None):
    """Merge, deduplicate, and sort all pure-DEV eval points (screen & full_720)."""
    pts, _ = _normalize_eval_curve_with_invalidated(
        eval_rows=eval_rows,
        full_eval_docs=full_eval_docs,
        best_docs=best_docs,
        log_text=log_text,
        max_step=max_step,
    )
    return pts


def _read_json_if_small(path, max_bytes=50 * 1024 * 1024):
    try:
        p = Path(path)
        if not p.is_file() or p.stat().st_size > max_bytes:
            return None
        obj = json.loads(p.read_text(encoding='utf-8', errors='replace'))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def _read_tail_text(path, max_bytes=256 * 1024):
    try:
        with open(path, 'rb') as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            return fh.read().decode('utf-8', 'replace')
    except OSError:
        return ''


def _strip_report_to_unit_losses(doc):
    """Replace heavy embedded `report` with compact `unit_scored_losses` + explicit failure flags."""
    if not isinstance(doc, dict):
        return doc
    rep = doc.pop('report', None)
    if isinstance(rep, dict) and isinstance(rep.get('suites'), dict):
        ev_target = doc.get('dev_eval') if isinstance(doc.get('dev_eval'), dict) else doc
        if rep.get('bench_score_approx'):
            ev_target['bench_score_approx'] = True
        elif ev_target.get('bench_score') is None and _safe_float(rep.get('bench_score')) is not None:
            ev_target['bench_score'] = _safe_float(rep.get('bench_score'))
        if rep.get('complete_suite_set') is False:
            ev_target['complete_suite_set'] = False
        rep_mm = rep.get('batch_sha256_mismatches')
        if isinstance(rep_mm, dict) and rep_mm:
            ev_target['batch_sha256_mismatches'] = rep_mm
        usl = _extract_unit_losses_payload(rep)
        if usl is not None:
            ev_target['unit_scored_losses'] = usl
        else:
            ev_target['complete_suite_set'] = False
    return doc


def _read_m5_eval_bundle(run_dir, max_step=None):
    d = Path(run_dir)
    eval_rows = _read_eval_rows(d, max_step=max_step)
    full_docs = []
    for fp in sorted(d.glob('eval_full_720_step*.json')):
        doc = _read_json_if_small(fp)
        if doc is not None:
            full_docs.append(_strip_report_to_unit_losses(doc))
    best_docs = []
    for fname in ('best_eval.json', 'best_full720_eval.json'):
        doc = _read_json_if_small(d / fname)
        if doc is not None:
            doc = _strip_report_to_unit_losses(doc)
            if fname == 'best_full720_eval.json':
                full_docs.append(doc)
            else:
                best_docs.append(doc)
    log_text = ''
    for lfn in ('train.log', 'job.log'):
        if (d / lfn).is_file():
            log_text += '\n' + _read_tail_text(d / lfn)
    return _normalize_eval_curve_with_invalidated(
        eval_rows=eval_rows,
        full_eval_docs=full_docs,
        best_docs=best_docs,
        log_text=log_text,
        max_step=max_step,
    )


def _reconcile_run_ref_version(run, current_refs_sha=None):
    """Stamp & verify same-version benchmark ref metadata on a run dict and every eval curve point.

    Ensures even stale/cached runs loaded verbatim from `.worker-status-cache.json` across a
    `dev_bench_refs.json` re-anchor immediately reflect `refs_match_current=False` and
    `historical_ref_mismatch=True` while preserving their historical `bench_score` verbatim.
    """
    if not isinstance(run, dict):
        return run
    cur_sha = current_refs_sha if isinstance(current_refs_sha, str) and current_refs_sha else _dev_bench_refs_sha256()
    out = dict(run)
    curves = out.get('curves')
    eval_pts = []
    if isinstance(curves, dict):
        curves_copy = dict(curves)
        raw_eval = curves.get('eval')
        if isinstance(raw_eval, list):
            for raw_pt in raw_eval:
                if not isinstance(raw_pt, dict):
                    continue
                pt = dict(raw_pt)
                pt_sha = pt.get('bench_refs_sha256')
                pt_sha = pt_sha.strip() if isinstance(pt_sha, str) and pt_sha.strip() else None
                matched = bool(
                    cur_sha
                    and pt.get('refs_match_current') is True
                    and pt.get('historical_ref_mismatch') is not True
                    and pt_sha == cur_sha
                )
                pt['refs_match_current'] = matched
                pt['historical_ref_mismatch'] = bool(
                    (not matched)
                    and (pt.get('bench_score') is not None or pt.get('historical_ref_mismatch') is True or pt_sha is not None)
                )
                if matched:
                    pt['bench_refs_sha256'] = cur_sha
                elif pt_sha and pt_sha != cur_sha:
                    pt['bench_refs_sha256'] = pt_sha
                else:
                    pt.pop('bench_refs_sha256', None)
                eval_pts.append(pt)
            curves_copy['eval'] = eval_pts
        out['curves'] = curves_copy

    scored_pts = [p for p in eval_pts if p.get('bench_score') is not None]
    if scored_pts:
        mode = out.get('bench_score_mode')
        mode_pts = [p for p in scored_pts if p.get('mode') == mode] if mode else []
        check_pts = mode_pts if mode_pts else scored_pts
        run_matches = all(p.get('refs_match_current') is True for p in check_pts)
        out['refs_match_current'] = run_matches
        out['historical_ref_mismatch'] = not run_matches
        if run_matches and cur_sha:
            out['bench_refs_sha256'] = cur_sha
        else:
            shas = {
                p.get('bench_refs_sha256')
                for p in check_pts
                if isinstance(p.get('bench_refs_sha256'), str) and p.get('bench_refs_sha256')
            }
            if len(shas) == 1:
                only_sha = next(iter(shas))
                if only_sha != cur_sha:
                    out['bench_refs_sha256'] = only_sha
                else:
                    out.pop('bench_refs_sha256', None)
            else:
                out.pop('bench_refs_sha256', None)
    elif out.get('bench_score') is not None:
        r_sha = out.get('bench_refs_sha256')
        r_sha = r_sha.strip() if isinstance(r_sha, str) and r_sha.strip() else None
        run_matches = bool(
            cur_sha
            and out.get('refs_match_current') is True
            and out.get('historical_ref_mismatch') is not True
            and r_sha == cur_sha
        )
        out['refs_match_current'] = run_matches
        out['historical_ref_mismatch'] = not run_matches
        if run_matches:
            out['bench_refs_sha256'] = cur_sha
        elif r_sha and r_sha != cur_sha:
            out['bench_refs_sha256'] = r_sha
        else:
            out.pop('bench_refs_sha256', None)
    elif eval_pts:
        out['refs_match_current'] = False
        out['historical_ref_mismatch'] = False
        out.pop('bench_refs_sha256', None)
    else:
        out['refs_match_current'] = True
        out['historical_ref_mismatch'] = False
        if cur_sha:
            out['bench_refs_sha256'] = cur_sha
    return out


def _read_m5_eval_curve_from_dir(run_dir, max_step=None):
    pts, _ = _read_m5_eval_bundle(run_dir, max_step=max_step)
    return pts


def _sanitize_curve_point(pt):
    if not isinstance(pt, dict):
        return None
    st = _row_step(pt)
    if st is None:
        return None
    return {
        'step': int(st),
        'op_cost': _rfloat(pt.get('op_cost'), 3),
        'op_ema': _rfloat(pt.get('op_ema'), 3),
        'loss_total': _rfloat(pt.get('loss_total'), 3),
        'trip_rate': _rfloat(pt.get('trip_rate'), 4),
        'aux_sign_acc': _rfloat(pt.get('aux_sign_acc'), 4),
        'kl_ema': _rfloat(pt.get('kl_ema'), 4),
        'grad_norm': _rfloat(pt.get('grad_norm'), 3),
        'step_s': _rfloat(pt.get('step_s'), 2),
    }


def build_learning_curves(train_points=None, raw_metrics=None, eval_points=None, hardware=None, max_step=None):
    """Assemble the compact, strict-JSON `curves` object (`train`, `eval`, `hardware`)."""
    if train_points is not None:
        by_step = {}
        last_step = None
        for raw in train_points:
            p = _sanitize_curve_point(raw)
            if p is None:
                continue
            st = p['step']
            if max_step is not None and st > int(max_step):
                continue
            if last_step is not None and st <= last_step:
                by_step = {k: v for k, v in by_step.items() if k < st}
            last_step = st
            by_step[st] = p
        train = [by_step[k] for k in sorted(by_step)]
    elif raw_metrics:
        filtered = (
            [r for r in raw_metrics if _row_step(r) is not None and _row_step(r) <= int(max_step)]
            if max_step is not None
            else raw_metrics
        )
        train = _downsample_train_metrics(filtered)
    else:
        train = []
    ev = _normalize_eval_curve(eval_rows=eval_points or (), max_step=max_step)
    if not train and not ev:
        return None
    out = {'train': train, 'eval': ev}
    if hardware is not None:
        out['hardware'] = hardware
    return out


def _thin_train_curve(pts, max_points):
    """Thin an already-downsampled train curve to at most `max_points`, keeping first & last."""
    if not isinstance(pts, list) or len(pts) <= max_points or max_points < 3:
        return pts
    out = [pts[0]]
    interior = pts[1:-1]
    n_keep = max_points - 2
    step = len(interior) / float(n_keep)
    for i in range(n_keep):
        out.append(interior[min(len(interior) - 1, int(round(i * step)))])
    out.append(pts[-1])
    return out


def _enforce_payload_budget(data, max_bytes=PAYLOAD_BUDGET_BYTES):
    """Guarantee strict-JSON payload stays compact (< 150 KB) even with many concurrent runs."""
    data = _sanitize_json(data)

    def _size():
        return len(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8'))

    if _size() <= max_bytes:
        return data
    runs = data.get('runs') or []
    for target_non_run in (60, 36, 20):
        for r in runs:
            if r.get('state') != 'running' and isinstance(r.get('curves'), dict):
                r['curves']['train'] = _thin_train_curve(r['curves'].get('train') or [], target_non_run)
        if _size() <= max_bytes:
            return data
    for target_all in (80, 50, 30):
        for r in runs:
            if isinstance(r.get('curves'), dict):
                r['curves']['train'] = _thin_train_curve(r['curves'].get('train') or [], target_all)
        if _size() <= max_bytes:
            return data
    return data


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
                        if _is_privileged_diag_record(r):
                            continue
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
    cfg = _read_json_if_small(d / 'config.json') or _read_json_if_small(d / 'recipe.json')
    ledger = _read_json_if_small(d / 'coverage_ledger.json')
    total = _total_rows(cmd, config=cfg)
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
        eval_curve = []
    else:
        ev = eval_summary(d, max_step=max_ev_step)
        ev_rows = _read_eval_rows(d, max_step=max_ev_step)
        eval_curve, invalidated_eval_keys = _read_m5_eval_bundle(d, max_step=max_ev_step)
        dev_m = _extract_dev_eval_metrics(
            [] if metrics_pending else rows,
            eval_rows=ev_rows,
            max_step=max_ev_step,
            eval_curve=eval_curve,
            invalidated_keys=invalidated_eval_keys,
        )
    is_m7 = _is_m7_run(name, cmd=cmd, rows=rows, config=cfg, ledger=ledger)
    is_m6 = (not is_m7) and _is_m6_run(name, cmd=cmd, rows=rows, config=cfg, ledger=ledger)
    is_m5 = (not is_m7) and (not is_m6) and _is_m5_run(name, cmd=cmd, rows=rows, config=cfg, ledger=ledger)
    if is_m7:
        lbl_en, lbl_zh = _parse_m7_label(name, cmd=cmd, config=cfg)
    elif is_m6:
        lbl_en, lbl_zh = _parse_m6_label(name, cmd=cmd, config=cfg, rows=rows, done_rows=done_rows)
    elif is_m5:
        lbl_en, lbl_zh = _parse_m5_label(name, cmd=cmd, config=cfg)
    else:
        lbl_en, lbl_zh = None, None
    job_gpu = job.get('gpu') or next((s.get('gpu') for s in reversed(starts) if s.get('gpu')), None)
    hw = _normalize_hardware(None, running=(state == 'running'), job_gpu=job_gpu)
    all_rows = [] if metrics_pending else (_read_all_metrics(mp, max_step=max_ev_step) if mp.exists() else [])
    curves = build_learning_curves(raw_metrics=all_rows, eval_points=eval_curve, hardware=hw)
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
               trainer=('m7' if is_m7 else ('m6' if is_m6 else ('m5' if is_m5 else None))),
               label=lbl_en,
               label_zh=lbl_zh,
               hardware=hw,
               curves=curves,
               eval=ev,
               prior_attempt_eval=prior_eval,
               **dev_m)
    clean = {k: v for k, v in out.items() if v is not None and not (isinstance(v, float) and not math.isfinite(v))}
    return _reconcile_run_ref_version(clean)


_REMOTE_CURVE_HELPERS = r'''
import math as _math
import re as _re

_DEV_LOG_RE = _re.compile(
    r'\[m[567](?:_search)? dev-(screen|full720) @ step (\d+)\]\s+'
    r'dev_(?:screen|full720)_score=([^\s]+).*?'
    r'loss=([^\s]+)\s+in_band=([^\s%]+)%\s+safe=([^\s%]+)%'
)
_DEV_BENCH_LOG_RE = _re.compile(
    r'\[m[567](?:_search)? dev-(screen|full720) @ step (\d+)\]\s+'
    r'score=([^\s/]+)/100\s+safe=([^\s%]+)%(?:\s+\(loss=([^\s,)]+)(?:,\s*ib=([^\s%)]+)%)?[^)]*\))?'
)

def _sf(x):
    if isinstance(x, (int, float)) and not isinstance(x, bool) and _math.isfinite(x):
        return float(x)
    if isinstance(x, str):
        s = x.strip()
        if not s or s.startswith('[') or s.lower() in ('n/a', 'na', 'nan', 'inf', '-inf', 'none', 'null'):
            return None
        try:
            v = float(s)
            return v if _math.isfinite(v) else None
        except ValueError:
            return None
    return None

def _sanitize_json(obj):
    if isinstance(obj, float):
        return obj if _math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj

def _is_train_toks(toks, train_mods):
    cleaned = [str(t).strip('\'"`;|&') for t in (toks or ())]
    if any(m in cleaned for m in train_mods):
        return True
    for i, tok in enumerate(cleaned):
        if tok == '-m' and i + 1 < len(cleaned) and cleaned[i + 1] in train_mods:
            return True
        if _re.search(r'(?:^|[/\\])aio[/\\](?:m[234567][/\\])?train\.py$', tok):
            return True
        if _re.search(r'(?:^|[/\\])aio[/\\]m[67][/\\](?:rloo_v2_)?trainer\.py$', tok):
            return True
        if _re.search(r'(?:^|[/\\])run_m[234567][^/\\]*\.py$', tok):
            return True
        if _re.search(r'(?:^|[/\\])train_m5(?:_search|_v5(?:_stage1)?)?\.py$', tok):
            return True
        if _re.search(r'(?:^|[/\\])train_m[67](?:_[^/\\]*)?\.py$', tok):
            return True
    return False

def _extract_out_flags(toks):
    vals = []
    for i, tok in enumerate(toks or ()):
        if tok in ('--out', '--out-dir') and i + 1 < len(toks):
            vals.append(toks[i + 1])
        elif tok.startswith('--out='):
            vals.append(tok.split('=', 1)[1])
        elif tok.startswith('--out-dir='):
            vals.append(tok.split('=', 1)[1])
    if not vals and any(_re.search(r'(?:^|[/\\])train_m5_v5\.py$', str(t)) or t == 'scripts.train_m5_v5' for t in (toks or ())):
        vals.append('runs/m5_v5')
    elif not vals and any(_re.search(r'(?:^|[/\\])train_m5_v5_stage1\.py$', str(t)) or t == 'scripts.train_m5_v5_stage1' for t in (toks or ())):
        vals.append('runs/m5_v5_stage1')
    elif not vals and any(_re.search(r'(?:^|[/\\])train_m5_search\.py$', str(t)) or t == 'scripts.train_m5_search' for t in (toks or ())):
        vals.append('runs/m5_search_distill')
    elif not vals and any(_re.search(r'(?:^|[/\\])train_m5\.py$', str(t)) or t == 'scripts.train_m5' for t in (toks or ())):
        vals.append('runs/m5_pure_rl')
    elif not vals and any(_re.search(r'(?:^|[/\\])train_m6_rloo_v2\.py$', str(t)) or t in ('scripts.train_m6_rloo_v2', 'aio.m6.rloo_v2_trainer') for t in (toks or ())):
        vals.append('runs/m6_rloo_v2')
    elif not vals and any(_re.search(r'(?:^|[/\\])train_m6(?:_[^/\\]*)?\.py$', str(t)) or t in ('scripts.train_m6', 'aio.m6.trainer') for t in (toks or ())):
        vals.append('runs/m6')
    elif not vals and any(_re.search(r'(?:^|[/\\])train_m7(?:_[^/\\]*)?\.py$', str(t)) or t in ('scripts.train_m7', 'aio.m7.trainer') for t in (toks or ())):
        vals.append('runs/m7')
    return vals

def _looks_m5_dir(d, tail_rows, cfg, ledger):
    if isinstance(cfg, dict):
        if (
            'm5_cfg' in cfg
            or 'm6_cfg' in cfg
            or 'm7_cfg' in cfg
            or 'search_cfg' in cfg
            or str(cfg.get('trainer') or '').strip().lower().startswith(('m5_', 'm6', 'm7'))
            or _re.match(r'^aio[\s._-]*m\.?[67](?:\b|[._-])', str(cfg.get('model_name') or '').strip(), _re.I)
            or any(k in cfg for k in ('temporal_mode', 'pair_mem_mode', 'use_aux_sysid', 'use_work_order', 'n_candidates'))
        ):
            return True
        tc = cfg.get('train_cfg')
        if isinstance(tc, dict) and any(k in tc for k in ('temporal_mode', 'pair_mem_mode', 'use_aux_sysid', 'use_work_order', 'n_candidates')):
            return True
    if isinstance(ledger, dict) and str(ledger.get('schema') or '').strip().lower().startswith(('aio-m5-', 'aio-m6-', 'aio-m7-')):
        return True
    for r in tail_rows or ():
        if isinstance(r, dict) and (
            'mean_raw_op' in r
            or 'aux_sign_acc' in r
            or 'search_improv_pct' in r
            or 'distill_loss' in r
            or 'win_vs_base_pct' in r
            or str(r.get('phase2_algo') or '').strip().lower() == 'rloo_v2'
            or ('replay_error' in r and 'wired' in r)
        ):
            return True
    return bool(
        _re.match(r'^(?:m[567][_-]|aio[-_.]?m\.?[567])', d.name, _re.I)
        or _re.search(r'(?:^|[_\-])rloo[_\-]?v2(?:$|[_\-])', d.name, _re.I)
    )

def _build_train_curve(mp, max_points=120, alpha=0.10):
    by_step = {}
    last_step = None
    try:
        with open(mp, 'r', encoding='utf-8', errors='replace') as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(r, dict) or 'final' in r:
                    continue
                st = None
                for k in ('iter', 'step', 'row'):
                    v = _sf(r.get(k))
                    if v is not None:
                        st = int(v)
                        break
                if st is None:
                    continue
                if last_step is not None and st <= last_step:
                    by_step = {k: v for k, v in by_step.items() if k < st}
                last_step = st
                op = _sf(r.get('op_cost'))
                if op is None:
                    op = _sf(r.get('mean_raw_op'))
                if op is None:
                    op = _sf(r.get('raw_op'))
                loss = _sf(r.get('loss_total'))
                if loss is None:
                    loss = _sf(r.get('distill_loss'))
                if loss is None:
                    loss = _sf(r.get('loss'))
                trip = _sf(r.get('trip_rate'))
                aux = _sf(r.get('aux_sign_acc'))
                kl = _sf(r.get('kl_ema'))
                if kl is None:
                    kl = _sf(r.get('ema_loss'))
                if kl is None:
                    kl = _sf(r.get('kl'))
                gn = _sf(r.get('grad_norm'))
                ss = _sf(r.get('step_s'))
                if ss is None:
                    ss = _sf(r.get('t_row'))
                if ss is None:
                    dr, du = _sf(r.get('dt_roll')), _sf(r.get('dt_upd'))
                    if dr is not None and du is not None:
                        ss = dr + du
                if ss is None and isinstance(r.get('step_timers'), dict):
                    st_vals = [
                        float(raw_v)
                        for k, raw_v in r['step_timers'].items()
                        if k != 't_eval_s'
                        and isinstance(raw_v, (int, float))
                        and not isinstance(raw_v, bool)
                        and _math.isfinite(raw_v)
                        and float(raw_v) >= 0.0
                    ]
                    if st_vals:
                        st_tot = sum(st_vals)
                        if st_tot > 0.0:
                            ss = st_tot
                if all(v is None for v in (op, loss, trip, aux, kl, gn, ss)):
                    continue
                by_step[st] = dict(step=st, op_cost=op, loss_total=loss, trip_rate=trip, aux_sign_acc=aux, kl_ema=kl, grad_norm=gn, step_s=ss)
    except OSError:
        return []
    if not by_step:
        return []
    ordered = [by_step[k] for k in sorted(by_step)]
    ema = None
    for pt in ordered:
        if pt['op_cost'] is not None:
            ema = pt['op_cost'] if ema is None else (1.0 - alpha) * ema + alpha * pt['op_cost']
        pt['op_ema'] = ema
    def _fmt(pt):
        return dict(
            step=int(pt['step']),
            op_cost=round(pt['op_cost'], 3) if pt['op_cost'] is not None else None,
            op_ema=round(pt['op_ema'], 3) if pt['op_ema'] is not None else None,
            loss_total=round(pt['loss_total'], 3) if pt['loss_total'] is not None else None,
            trip_rate=round(pt['trip_rate'], 4) if pt['trip_rate'] is not None else None,
            aux_sign_acc=round(pt['aux_sign_acc'], 4) if pt['aux_sign_acc'] is not None else None,
            kl_ema=round(pt['kl_ema'], 4) if pt['kl_ema'] is not None else None,
            grad_norm=round(pt['grad_norm'], 3) if pt['grad_norm'] is not None else None,
            step_s=round(pt['step_s'], 2) if pt['step_s'] is not None else None,
        )
    cap = max(3, int(max_points))
    if len(ordered) <= cap:
        return [_fmt(p) for p in ordered]
    out = [_fmt(ordered[0])]
    interior = ordered[1:-1]
    n_bins = cap - 2
    m = len(interior)
    def _avg(b, k):
        vs = [x[k] for x in b if x[k] is not None]
        return (sum(vs) / len(vs)) if vs else None
    for i in range(n_bins):
        lo = (i * m) // n_bins
        hi = ((i + 1) * m) // n_bins
        if hi <= lo:
            continue
        bk = interior[lo:hi]
        out.append(_fmt(dict(
            step=bk[-1]['step'],
            op_cost=_avg(bk, 'op_cost'),
            op_ema=bk[-1]['op_ema'],
            loss_total=_avg(bk, 'loss_total'),
            trip_rate=_avg(bk, 'trip_rate'),
            aux_sign_acc=_avg(bk, 'aux_sign_acc'),
            kl_ema=_avg(bk, 'kl_ema'),
            grad_norm=_avg(bk, 'grad_norm'),
            step_s=_avg(bk, 'step_s'),
        )))
    out.append(_fmt(ordered[-1]))
    return out

def _extract_unit_losses_payload(report):
    if not isinstance(report, dict) or not isinstance(report.get('suites'), dict):
        return None
    cfg = report.get('config') if isinstance(report.get('config'), dict) else {}
    def _ul(entry):
        units = entry.get('units')
        if not isinstance(units, list) or not units:
            return None
        flbl = entry.get('full_window_label')
        out = []
        for u in units:
            uwins = u.get('windows') if isinstance(u, dict) else None
            if not isinstance(uwins, dict):
                return None
            w = uwins.get(flbl) if isinstance(flbl, str) else None
            if not isinstance(w, dict):
                w = next((wv for wv in uwins.values() if isinstance(wv, dict) and wv.get('slot') == 'full'), None)
            if not isinstance(w, dict):
                return None
            v = _sf(w.get('scored_loss'))
            if v is None:
                v = _sf(w.get('loss'))
            if v is None:
                return None
            out.append(round(v, 6))
        return out
    suites = {}
    batch_sha256 = {}
    for sname, sres in report['suites'].items():
        if not isinstance(sres, dict):
            continue
        s_str = str(sname)
        sha = sres.get('batch_sha256')
        if isinstance(sha, str) and sha:
            batch_sha256[s_str] = sha
        if sres.get('kind') == 'blind_counterfactual' or 'arms' in sres:
            arms = sres.get('arms') if isinstance(sres.get('arms'), dict) else {}
            arm_out = {}
            for aname in ('real_history', 'no_probe', 'allow_probe'):
                ares = arms.get(aname)
                if isinstance(ares, dict):
                    ul = _ul(ares)
                    if ul is not None:
                        arm_out[aname] = ul
            if arm_out:
                suites[s_str] = arm_out
        else:
            ul = _ul(sres)
            if ul is not None:
                suites[s_str] = ul
    if not suites:
        return None
    out = {'suites': suites}
    if batch_sha256:
        out['batch_sha256'] = batch_sha256
    st = _sf(cfg.get('steps'))
    ns = _sf(cfg.get('n_scale'))
    if st is not None:
        out['steps'] = int(round(st))
    if ns is not None:
        out['n_scale'] = float(ns)
    return out

def _build_eval_curve(d):
    by_key = {}
    def _merge_pt(key, pt):
        prev = by_key.get(key)
        if prev is None:
            by_key[key] = pt
            return
        merged = dict(prev)
        for k, v in pt.items():
            if k == 'unit_scored_losses' and isinstance(prev.get(k), dict) and isinstance(prev[k].get('batch_sha256'), dict):
                if not (isinstance(v, dict) and isinstance(v.get('batch_sha256'), dict)):
                    continue
            if v is not None:
                merged[k] = v
        by_key[key] = merged
    for lfn in ('train.log', 'job.log'):
        lp = d / lfn
        if lp.is_file():
            try:
                with open(lp, 'rb') as fh:
                    fh.seek(0, 2)
                    fh.seek(max(0, fh.tell() - 256 * 1024))
                    txt = fh.read().decode('utf-8', 'replace')
                for m in _DEV_LOG_RE.finditer(txt):
                    mode = 'full_720' if m.group(1) == 'full720' else 'screen'
                    st = int(m.group(2))
                    ds, ml, ib, sf = _sf(m.group(3)), _sf(m.group(4)), _sf(m.group(5)), _sf(m.group(6))
                    if ds is not None or ml is not None:
                        _merge_pt((st, mode), dict(
                            step=st, mode=mode,
                            bench_score=None,
                            safe_pct=round(sf, 2) if sf is not None else None,
                            dev_score=round(ds, 4) if ds is not None else None,
                            mean_loss=round(ml, 3) if ml is not None else None,
                            mean_in_band_pct=round(ib, 2) if ib is not None else None,
                            mean_safe_pct=round(sf, 2) if sf is not None else None,
                        ))
                for m in _DEV_BENCH_LOG_RE.finditer(txt):
                    mode = 'full_720' if m.group(1) == 'full720' else 'screen'
                    st = int(m.group(2))
                    bs, sf, ml, ib = _sf(m.group(3)), _sf(m.group(4)), _sf(m.group(5)), _sf(m.group(6))
                    if bs is not None or sf is not None:
                        _merge_pt((st, mode), dict(
                            step=st, mode=mode,
                            bench_score=round(bs, 2) if bs is not None else None,
                            safe_pct=round(sf, 2) if sf is not None else None,
                            dev_score=None,
                            mean_loss=round(ml, 3) if ml is not None else None,
                            mean_in_band_pct=round(ib, 2) if ib is not None else None,
                            mean_safe_pct=round(sf, 2) if sf is not None else None,
                        ))
            except OSError:
                pass
    def _ingest(rec, def_mode=None):
        if not isinstance(rec, dict):
            return
        if isinstance(rec.get('tracks'), dict) and rec['tracks']:
            return
        if bool(rec.get('privileged_teacher_diag_only')) or rec.get('deployable_public_score') is False:
            return
        r = dict(rec['dev_eval']) if isinstance(rec.get('dev_eval'), dict) else dict(rec)
        if bool(r.get('privileged_teacher_diag_only')) or r.get('deployable_public_score') is False:
            return
        for k in ('step', 'iter', 'checkpoint_step', 'row'):
            if k not in r and rec.get(k) is not None:
                r[k] = rec[k]
        st = None
        for k in ('iter', 'step', 'checkpoint_step', 'row'):
            v = _sf(r.get(k))
            if v is not None:
                st = int(v)
                break
        if st is None:
            return
        is_approx = bool(rec.get('bench_score_approx')) or bool(r.get('bench_score_approx'))
        bs = None if is_approx else _sf(r.get('bench_score'))
        if bs is None and not is_approx:
            bs = _sf(rec.get('bench_score'))
        ds = _sf(r.get('dev_score'))
        if ds is None:
            ds = _sf(r.get('dev_full720_score'))
        if ds is None:
            ds = _sf(r.get('dev_screen_score'))
        ml = _sf(r.get('mean_loss'))
        if ml is None and isinstance(r.get('suite_losses'), dict):
            l_clean = [v for raw_v in r['suite_losses'].values() if (v := _sf(raw_v)) is not None]
            if l_clean:
                ml = sum(l_clean) / float(len(l_clean))
        ib = _sf(r.get('mean_in_band_pct'))
        sf = _sf(r.get('safe_pct'))
        if sf is None:
            sf = _sf(r.get('mean_safe_pct'))
        if sf is None and isinstance(r.get('suite_safe_pct'), dict):
            s_clean = [v for raw_v in r['suite_safe_pct'].values() if (v := _sf(raw_v)) is not None]
            if s_clean:
                sf = sum(s_clean) / float(len(s_clean))
        usl = rec.get('unit_scored_losses') if isinstance(rec.get('unit_scored_losses'), dict) else (r.get('unit_scored_losses') if isinstance(r.get('unit_scored_losses'), dict) else None)
        rep = rec.get('report') if isinstance(rec.get('report'), dict) else (r.get('report') if isinstance(r.get('report'), dict) else None)
        if usl is None and isinstance(rep, dict):
            usl = _extract_unit_losses_payload(rep)
        if bs is None and ds is None and ml is None and sf is None and usl is None:
            return
        rm = str(r.get('mode') or r.get('eval_mode') or def_mode or '').strip().lower()
        if rm in ('full_720', 'full720', 'full') or _sf(r.get('dev_full720_score')) is not None:
            mode = 'full_720'
        elif rm in ('screen', 'screen_384', 'dev_screen', 'fast'):
            mode = 'screen'
        elif (_sf(r.get('steps')) or 0) >= 720 and (_sf(r.get('n_scale')) or 1.0) >= 1.0:
            mode = 'full_720'
        else:
            mode = 'screen'
        pt = dict(
            step=st, mode=mode,
            bench_score=round(bs, 2) if bs is not None else None,
            safe_pct=round(sf, 2) if sf is not None else None,
            dev_score=round(ds, 4) if ds is not None else None,
            mean_loss=round(ml, 3) if ml is not None else None,
            mean_in_band_pct=round(ib, 2) if ib is not None else None,
            mean_safe_pct=round(sf, 2) if sf is not None else None,
        )
        if usl is not None:
            pt['unit_scored_losses'] = usl
        if is_approx or (isinstance(rep, dict) and bool(rep.get('bench_score_approx'))):
            pt['bench_score'] = None
            pt['bench_score_approx'] = True
        if rec.get('complete_suite_set') is False or r.get('complete_suite_set') is False or (isinstance(rep, dict) and rep.get('complete_suite_set') is False):
            pt['complete_suite_set'] = False
        for mm_src in (rec, r, rep):
            if isinstance(mm_src, dict) and isinstance(mm_src.get('batch_sha256_mismatches'), dict) and mm_src['batch_sha256_mismatches']:
                pt['batch_sha256_mismatches'] = mm_src['batch_sha256_mismatches']
                break
        for sha_src in (r, rec, r.get('bench_refs') if isinstance(r.get('bench_refs'), dict) else None, rec.get('bench_refs') if isinstance(rec.get('bench_refs'), dict) else None):
            if isinstance(sha_src, dict):
                rsha = sha_src.get('bench_refs_sha256') or sha_src.get('refs_sha256')
                if isinstance(rsha, str) and rsha.strip():
                    pt['bench_refs_sha256'] = rsha.strip()
                    break
        if isinstance(r.get('batch_sha256'), dict) and r['batch_sha256']:
            pt['batch_sha256'] = r['batch_sha256']
        elif isinstance(rec.get('batch_sha256'), dict) and rec['batch_sha256']:
            pt['batch_sha256'] = rec['batch_sha256']
        _merge_pt((st, mode), pt)
    for fn in ('eval.jsonl', 'eval_history.jsonl'):
        ep = d / fn
        if ep.is_file():
            try:
                for line in ep.read_text(encoding='utf-8', errors='replace').splitlines():
                    try:
                        _ingest(json.loads(line))
                    except ValueError:
                        pass
            except OSError:
                pass
    for fn in ('best_eval.json', 'best_full720_eval.json'):
        bp = d / fn
        if bp.is_file():
            try:
                if bp.stat().st_size <= 5 * 1024 * 1024:
                    doc = json.loads(bp.read_text(encoding='utf-8', errors='replace'))
                    if isinstance(doc, dict):
                        rep = doc.pop('report', None)
                        if isinstance(rep, dict):
                            ev_t = doc.get('dev_eval') if isinstance(doc.get('dev_eval'), dict) else doc
                            if rep.get('bench_score_approx'):
                                doc['bench_score_approx'] = True
                            elif ev_t.get('bench_score') is None and _sf(rep.get('bench_score')) is not None:
                                ev_t['bench_score'] = _sf(rep.get('bench_score'))
                            if rep.get('complete_suite_set') is False:
                                doc['complete_suite_set'] = False
                            if isinstance(rep.get('batch_sha256_mismatches'), dict) and rep['batch_sha256_mismatches']:
                                doc['batch_sha256_mismatches'] = rep['batch_sha256_mismatches']
                            usl = _extract_unit_losses_payload(rep)
                            if usl is not None:
                                doc['unit_scored_losses'] = usl
                        _ingest(doc, def_mode=('full_720' if fn == 'best_full720_eval.json' else None))
            except Exception:
                pass
    for fp in sorted(d.glob('eval_full_720_step*.json')):
        try:
            m_st = _re.match(r'^eval_full_720_step(\d+)\.json$', fp.name)
            if m_st:
                existing = by_key.get((int(m_st.group(1)), 'full_720'))
                if isinstance(existing, dict) and isinstance(existing.get('unit_scored_losses'), dict) and isinstance(existing['unit_scored_losses'].get('batch_sha256'), dict):
                    continue
            if fp.stat().st_size <= 50 * 1024 * 1024:
                doc = json.loads(fp.read_text(encoding='utf-8', errors='replace'))
                if isinstance(doc, dict):
                    rep = doc.pop('report', None)
                    if isinstance(rep, dict):
                        ev_t = doc.get('dev_eval') if isinstance(doc.get('dev_eval'), dict) else doc
                        if rep.get('bench_score_approx'):
                            doc['bench_score_approx'] = True
                        elif ev_t.get('bench_score') is None and _sf(rep.get('bench_score')) is not None:
                            ev_t['bench_score'] = _sf(rep.get('bench_score'))
                        if rep.get('complete_suite_set') is False:
                            doc['complete_suite_set'] = False
                        if isinstance(rep.get('batch_sha256_mismatches'), dict) and rep['batch_sha256_mismatches']:
                            doc['batch_sha256_mismatches'] = rep['batch_sha256_mismatches']
                        usl = _extract_unit_losses_payload(rep)
                        if usl is not None:
                            doc['unit_scored_losses'] = usl
                    _ingest(doc, def_mode='full_720')
        except Exception:
            pass
    return [by_key[k] for k in sorted(by_key, key=lambda k: (k[0], 0 if k[1] == 'screen' else 1))]

def _probe_gpu_full():
    try:
        r = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,temperature.gpu,power.draw,utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=3,
        )
        if r.returncode != 0 or not (r.stdout or '').strip():
            return None
        parts = [x.strip() for x in r.stdout.strip().splitlines()[0].split(',')]
        if len(parts) >= 6:
            mem_used = _sf(parts[4])
            if mem_used is None:
                try:
                    rc = subprocess.run(
                        ['nvidia-smi', '--query-compute-apps=used_gpu_memory', '--format=csv,noheader,nounits'],
                        capture_output=True, text=True, timeout=3,
                    )
                    if rc.returncode == 0 and (rc.stdout or '').strip():
                        vals = [v for ln in rc.stdout.strip().splitlines() if (v := _sf(ln)) is not None]
                        if vals:
                            mem_used = round(sum(vals), 1)
                except Exception:
                    pass
            return dict(
                gpu_name=parts[0] or None,
                temp_c=_sf(parts[1]),
                power_w=_sf(parts[2]),
                util_pct=_sf(parts[3]),
                mem_used_mb=mem_used,
                mem_total_mb=_sf(parts[5]),
            )
    except Exception:
        return None
    return None
'''


def _worker_probe_script(runs_root=WORKER_RUNS_ROOT, runs_roots=None, keep_h=None):
    if runs_roots is None:
        roots = list(WORKER_RUNS_ROOTS) if runs_root == WORKER_RUNS_ROOT else [runs_root]
    else:
        roots = list(runs_roots)
    keep_h_val = float(keep_h) if (_finite(keep_h) and float(keep_h) > 0) else None
    body = r'''python3 - <<'PY'
import json, os, shlex, subprocess, time
from pathlib import Path

roots = [Path(r).expanduser() for r in __ROOTS__]
train_mods = __TRAIN_MODS__
keep_h = __KEEP_H__
probe_now = time.time()
__CURVE_HELPERS__

def rj(path):
    try:
        return json.loads(path.read_text(encoding='utf-8', errors='replace'))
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
    joined = raw.replace('\\\n', ' ')
    for line in joined.splitlines():
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        if s.startswith('exec '):
            s = s[5:].strip()
        try:
            toks = shlex.split(s)
        except ValueError:
            toks = s.split()
        if _is_train_toks(toks, train_mods):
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
            toks = [x for x in raw.split('\x00') if x]
            if _is_train_toks(toks, train_mods):
                try:
                    cwd = (p / 'cwd').resolve()
                except OSError:
                    cwd = Path('.')
                out.append((toks, p.stat().st_mtime, cwd))
        except OSError:
            continue
    out.sort(key=lambda x: x[1])
    return out

def match_live_cmd(d, procs):
    targets = {str(d)}
    try:
        targets.add(str(d.resolve()))
    except OSError:
        pass
    for toks, p_start, cwd in procs:
        for val in _extract_out_flags(toks):
            cands = {val.rstrip('/')}
            try:
                cands.add(str((cwd / val).resolve()))
            except OSError:
                pass
            if targets & cands:
                return toks, p_start
    return None, None

procs = live_proc_cmds()
gpu_cache = _probe_gpu_full() or {}
by_name = {}

def is_expired_inactive(d, rdir, mp):
    if keep_h is None or keep_h <= 0:
        return False
    mtimes = []
    for fp in (
        mp,
        d / 'exit',
        d / 'heartbeat.json',
        d / 'train.log',
        d / 'job.json',
        d / 'run.sh',
        rdir / 'eval.jsonl',
        rdir / 'eval_history.jsonl',
        rdir / 'best_eval.json',
        rdir / 'best_full720_eval.json',
    ):
        try:
            mtimes.append(fp.stat().st_mtime)
        except OSError:
            pass
    return bool(mtimes) and (probe_now - max(mtimes) > keep_h * 3600.0 + 300.0)

for root in roots:
    if not root.exists():
        continue
    seen_dirs = set()
    for p in sorted(root.glob('*/job.json')):
        d = p.parent
        seen_dirs.add(d)
        live_cmd, proc_started = match_live_cmd(d / 'run', procs)
        if live_cmd is None:
            live_cmd, proc_started = match_live_cmd(d, procs)
        alive = live_cmd is not None
        rdir = (d / 'run') if (d / 'run' / 'metrics.jsonl').exists() else d
        mp = rdir / 'metrics.jsonl'
        if not alive and is_expired_inactive(d, rdir, mp):
            continue
        ev_rows = tjl(d/'run'/'eval.jsonl', 64, require_iter=False) + tjl(d/'run'/'eval_history.jsonl', 64, require_iter=False) + tjl(d/'eval_history.jsonl', 64, require_iter=False)
        hb = rj(d/'heartbeat.json')
        if alive and gpu_cache:
            if hb is None:
                hb = dict(gpu=gpu_cache)
            elif isinstance(hb.get('gpu'), dict) and not hb['gpu'].get('gpu_name') and gpu_cache.get('gpu_name'):
                hb = dict(hb, gpu=dict(gpu_cache, **hb['gpu']))
        rec = dict(
            job=d.name,
            spec=rj(p),
            running=alive,
            proc_started=proc_started,
            exit=rj(d/'exit'),
            heartbeat=hb,
            gpu_info=gpu_cache or None,
            config=rj(rdir/'config.json') or rj(rdir/'recipe.json'),
            ledger=rj(rdir/'coverage_ledger.json'),
            metrics=tjl(mp, 20, require_iter=True),
            metrics_mtime=mp.stat().st_mtime if mp.exists() else None,
            train_curve=_build_train_curve(mp, __MAX_PTS__, __ALPHA__) if mp.exists() else [],
            eval_curve=_build_eval_curve(rdir),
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
        alive = live_cmd is not None
        if not alive and is_expired_inactive(d, d, mp):
            continue
        sh_cmd = parse_run_sh(d / 'run.sh')
        cmd = live_cmd or sh_cmd
        cfg = rj(d / 'config.json') or rj(d / 'recipe.json')
        ledger = rj(d / 'coverage_ledger.json')
        tail_m = tjl(mp, 20, require_iter=True)
        if not cmd and not _looks_m5_dir(d, tail_m, cfg, ledger):
            continue
        hb = rj(d / 'heartbeat.json')
        if hb is None and alive and gpu_cache:
            hb = dict(gpu=gpu_cache)
        elif alive and isinstance(hb, dict) and isinstance(hb.get('gpu'), dict) and not hb['gpu'].get('gpu_name') and gpu_cache.get('gpu_name'):
            hb = dict(hb, gpu=dict(gpu_cache, **hb['gpu']))
        try:
            started = proc_started or ((d / 'run.sh').stat().st_mtime if (d / 'run.sh').exists() else mp.stat().st_ctime)
        except OSError:
            started = None
        ev_rows = tjl(d/'eval.jsonl', 64, require_iter=False) + tjl(d/'eval_history.jsonl', 64, require_iter=False)
        rec = dict(
            job=d.name,
            spec=dict(cmd=cmd or [], started=started),
            standalone=True,
            running=alive,
            proc_started=proc_started,
            exit=rj(d/'exit'),
            heartbeat=hb,
            gpu_info=gpu_cache or None,
            config=cfg,
            ledger=ledger,
            metrics=tail_m,
            metrics_mtime=mp.stat().st_mtime if mp.exists() else None,
            train_curve=_build_train_curve(mp, __MAX_PTS__, __ALPHA__),
            eval_curve=_build_eval_curve(d),
            quiet_hours=is_quiet_log(d / 'train.log'),
            eval_rows=ev_rows[-64:],
            best_eval=rj(d/'best_eval.json') or rj(d/'hflash_eval.json'),
        )
        prev = by_name.get(d.name)
        if prev is None or (rec['running'], rec['metrics_mtime'] or 0) > (prev['running'], prev['metrics_mtime'] or 0):
            by_name[d.name] = rec

print(json.dumps(_sanitize_json(dict(now=time.time(), train_modules=train_mods, probe_keep_h=keep_h, gpu=gpu_cache or None, jobs=list(by_name.values()))), allow_nan=False))
PY
'''
    return (
        body
        .replace('__ROOTS__', repr(roots))
        .replace('__TRAIN_MODS__', repr(list(TRAIN_MODULES)))
        .replace('__KEEP_H__', repr(keep_h_val))
        .replace('__CURVE_HELPERS__', _REMOTE_CURVE_HELPERS)
        .replace('__MAX_PTS__', repr(CURVE_MAX_TRAIN_POINTS))
        .replace('__ALPHA__', repr(CURVE_OP_EMA_ALPHA))
    )


def _worker_run_status(host, rec, keep_h, now):
    spec = rec.get('spec') or {}
    cmd = words(spec.get('cmd') or [])
    is_train = _is_train_cmd(cmd)
    rows = rec.get('metrics') or []
    cfg = rec.get('config') if isinstance(rec.get('config'), dict) else None
    ledger = rec.get('ledger') if isinstance(rec.get('ledger'), dict) else None
    is_m7 = _is_m7_run(rec.get('job'), cmd=cmd, rows=rows, config=cfg, ledger=ledger)
    is_m6 = (not is_m7) and _is_m6_run(rec.get('job'), cmd=cmd, rows=rows, config=cfg, ledger=ledger)
    is_m5 = (not is_m7) and (not is_m6) and _is_m5_run(rec.get('job'), cmd=cmd, rows=rows, config=cfg, ledger=ledger)
    if cmd and not is_train and not is_m7 and not is_m6 and not is_m5:
        return None
    end = rec.get('exit')
    if rec.get('running'):
        end = None  # a resumed process supersedes the previous exit
    elif isinstance(end, dict) and _finite(end.get('time')) and now - end['time'] > keep_h * 3600:
        return None
    last = rows[-1] if rows else {}
    total = _total_rows(cmd, config=cfg) if (cmd or cfg) else None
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
    max_curve_step = done_rows if done_rows > 0 else None
    ev = summarize_eval_records(rec.get('eval_rows'), rec.get('best_eval'))
    eval_curve, invalidated_eval_keys = _normalize_eval_curve_with_invalidated(
        eval_rows=list(rec.get('eval_curve') or ()) + list(rec.get('eval_rows') or ()),
        best_docs=[rec['best_eval']] if isinstance(rec.get('best_eval'), dict) else None,
        max_step=max_curve_step,
    )
    dev_m = _extract_dev_eval_metrics(
        rows,
        eval_rows=list(rec.get('eval_curve') or ()) + list(rec.get('eval_rows') or ()) + ([rec['best_eval']] if isinstance(rec.get('best_eval'), dict) else []),
        max_step=max_curve_step,
        eval_curve=eval_curve,
        invalidated_keys=invalidated_eval_keys,
    )
    hb = rec.get('heartbeat') if isinstance(rec.get('heartbeat'), dict) else {}
    gpu_raw = hb.get('gpu') if isinstance(hb.get('gpu'), dict) else (rec.get('gpu_info') if isinstance(rec.get('gpu_info'), dict) else {})
    gpu = _clean_gpu_dict(gpu_raw)
    hw = _normalize_hardware(gpu_raw, running=bool(rec.get('running')), host=host)
    train_curve = rec.get('train_curve') if isinstance(rec.get('train_curve'), list) else None
    curves = build_learning_curves(
        train_points=train_curve,
        raw_metrics=None if train_curve is not None else rows,
        eval_points=eval_curve,
        hardware=hw,
        max_step=max_curve_step,
    )
    if is_m7:
        lbl_en, lbl_zh = _parse_m7_label(rec['job'], cmd=cmd, config=cfg)
    elif is_m6:
        lbl_en, lbl_zh = _parse_m6_label(rec['job'], cmd=cmd, config=cfg, rows=rows, done_rows=done_rows)
    elif is_m5:
        lbl_en, lbl_zh = _parse_m5_label(rec['job'], cmd=cmd, config=cfg)
    else:
        lbl_en, lbl_zh = None, None
    out = dict(
        name=rec['job'], job=f'{host}:{rec["job"]}', host=host, state=state,
        rows=done_rows, total=total, cap_hours=cap_h, hours=hours, elapsed_s=elapsed_s,
        t_row=round(t_row, 1) if t_row else None, eta=eta,
        row_at=sync_time,
        sync_time=sync_time,
        progress_time=progress_time,
        started=round(spec['started']) if _finite(spec.get('started')) else None,
        ended=round(end['time']) if isinstance(end, dict) and _finite(end.get('time')) else None,
        trainer=('m7' if is_m7 else ('m6' if is_m6 else ('m5' if is_m5 else None))),
        label=lbl_en,
        label_zh=lbl_zh,
        hardware=hw,
        curves=curves,
        eval=ev,
        gpu=gpu if rec.get('running') else None,
        thermal_warning=True if hb.get('thermal_warning') else None,
        **dev_m,
    )
    clean = {k: v for k, v in out.items() if v is not None and not (isinstance(v, float) and not math.isfinite(v))}
    return _reconcile_run_ref_version(clean)


def _windows_probe_py(runs_roots):
    body = r'''import json, os, re, shlex, subprocess, time
from pathlib import Path

roots = [Path(r) for r in __ROOTS__]
train_mods = __TRAIN_MODS__
__CURVE_HELPERS__

def rj(path):
    try:
        return json.loads(path.read_text(encoding='utf-8', errors='replace'))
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
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select-Object CommandLine | ConvertTo-Json -Compress"],
            capture_output=True, text=True, timeout=6,
        )
        raw = (r.stdout or '').strip()
        if not raw:
            return out
        items = json.loads(raw)
        if isinstance(items, dict):
            items = [items]
        for it in items:
            cl = (it or {}).get('CommandLine') or ''
            try:
                toks = shlex.split(cl, posix=False)
            except ValueError:
                toks = cl.split()
            toks = [t.strip('"').strip("'") for t in toks]
            if _is_train_toks(toks, train_mods):
                out.append((toks, time.time()))
    except Exception:
        pass
    return out

def norm_p(p):
    return os.path.normcase(os.path.normpath(str(p).strip('"').strip("'")))

def match_live_cmd(d, procs):
    target = norm_p(d)
    for toks, p_start in procs:
        for val in _extract_out_flags(toks):
            if norm_p(val) == target:
                return toks, p_start
    return None, None

def parse_launch_cmd(path):
    try:
        raw = path.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return None
    joined = re.sub(r'\^\r?\n', ' ', raw)
    for line in joined.splitlines():
        s = line.strip()
        s = re.sub(r'>>.*$', '', s).strip()
        try:
            toks = shlex.split(s, posix=False)
        except ValueError:
            toks = s.split()
        toks = [t.strip('"').strip("'") for t in toks]
        if _is_train_toks(toks, train_mods):
            return toks
    return None

procs = live_proc_cmds()
gpu_cache = _probe_gpu_full() or {}
by_name = {}
for root in roots:
    if not root.exists():
        continue
    for mp in sorted(root.glob('*/metrics.jsonl')):
        d = mp.parent
        live_cmd, proc_started = match_live_cmd(d, procs)
        sh_cmd = parse_launch_cmd(d / 'launch.cmd')
        cmd = live_cmd or sh_cmd
        cfg = rj(d / 'config.json') or rj(d / 'recipe.json')
        ledger = rj(d / 'coverage_ledger.json')
        tail_m = tjl(mp, 20, require_iter=True)
        if not cmd and not _looks_m5_dir(d, tail_m, cfg, ledger):
            continue
        alive = live_cmd is not None
        hb = rj(d / 'heartbeat.json')
        if hb is None and alive and gpu_cache:
            hb = dict(gpu=gpu_cache)
        try:
            started = (d / 'recipe.json').stat().st_mtime if (d / 'recipe.json').exists() else mp.stat().st_ctime
        except OSError:
            started = proc_started
        eff_proc_started = started if alive else None
        ev_rows = tjl(d/'eval.jsonl', 64, require_iter=False) + tjl(d/'eval_history.jsonl', 64, require_iter=False)
        by_name[d.name] = dict(
            job=d.name, spec=dict(cmd=cmd or [], started=started), standalone=True,
            running=alive, proc_started=eff_proc_started, exit=rj(d/'exit'),
            heartbeat=hb, gpu_info=gpu_cache or None, config=cfg, ledger=ledger,
            metrics=tail_m,
            metrics_mtime=mp.stat().st_mtime if mp.exists() else None,
            train_curve=_build_train_curve(mp, __MAX_PTS__, __ALPHA__),
            eval_curve=_build_eval_curve(d),
            eval_rows=ev_rows[-64:], best_eval=rj(d/'best_eval.json') or rj(d/'hflash_eval.json'),
        )
print(json.dumps(_sanitize_json(dict(now=time.time(), train_modules=train_mods, gpu=gpu_cache or None, jobs=list(by_name.values()))), allow_nan=False))
'''
    return (
        body
        .replace('__ROOTS__', repr(list(runs_roots)))
        .replace('__TRAIN_MODS__', repr(list(TRAIN_MODULES)))
        .replace('__CURVE_HELPERS__', _REMOTE_CURVE_HELPERS)
        .replace('__MAX_PTS__', repr(CURVE_MAX_TRAIN_POINTS))
        .replace('__ALPHA__', repr(CURVE_OP_EMA_ALPHA))
    )


def _colab_bin():
    found = shutil.which('colab')
    if found:
        return found
    local = Path.home() / '.local' / 'bin' / 'colab'
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    return 'colab'


def _colab_env():
    env = dict(os.environ)
    if not shutil.which('scutil'):
        return env
    try:
        out = subprocess.run(['scutil', '--proxy'], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return env
    vals = dict(re.findall(r'^\s*(\w+)\s*:\s*(\S+)\s*$', out, re.M))
    if vals.get('HTTPSEnable') == '1' and vals.get('HTTPSProxy') and vals.get('HTTPSPort'):
        url = f'http://{vals["HTTPSProxy"]}:{vals["HTTPSPort"]}'
        for k in ('HTTPS_PROXY', 'HTTP_PROXY', 'https_proxy', 'http_proxy'):
            env[k] = url
    return env


def discover_colab_sessions(timeout=15.0):
    """Discover active Colab GPU sessions via `colab sessions`, with sessions.json fallback on CLI failure."""
    sessions = []
    try:
        p = subprocess.run(
            [_colab_bin(), 'sessions'],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=timeout,
            env=_colab_env(),
        )
        if p.returncode == 0:
            for m in re.finditer(
                r'^\[([^\]]+)\]\s+(\S+)\s+\|\s+Hardware:\s*([^\s|]+)(?:.*?Variant:\s*([^\s|]+))?',
                p.stdout or '',
                re.M,
            ):
                sessions.append(dict(
                    name=m.group(1).strip(),
                    endpoint=m.group(2).strip(),
                    hardware=m.group(3).strip(),
                    variant=(m.group(4) or '').strip(),
                ))
            sessions.sort(key=lambda s: (0 if ('g4' in s['hardware'].lower() or 'g4' in s['name'].lower()) else 1, s['name']))
            return sessions
    except Exception:
        pass
    # Fallback: known persistent sessions from ~/.config/colab-cli/sessions.json
    cfg_path = Path.home() / '.config' / 'colab-cli' / 'sessions.json'
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding='utf-8', errors='replace'))
            if isinstance(raw, dict):
                for name, meta in raw.items():
                    if not isinstance(meta, dict):
                        continue
                    hw = str(meta.get('accelerator') or meta.get('hardware') or '')
                    sessions.append(dict(
                        name=str(meta.get('name') or name),
                        endpoint=str(meta.get('endpoint') or ''),
                        hardware=hw,
                        variant=str(meta.get('variant') or ''),
                    ))
        except (OSError, ValueError):
            pass
    sessions.sort(key=lambda s: (0 if ('g4' in s['hardware'].lower() or 'g4' in s['name'].lower()) else 1, s['name']))
    return sessions


def parse_colab_usage_output(stdout):
    """Parse `colab usage` CLI text output into numeric compute-unit balance, hourly rate, and assignment count."""
    if not stdout:
        return None
    m_bal = re.search(r'Current\s+balance:\s*([-+]?\d+(?:\.\d+)?)\s*compute\s+units', stdout, re.I)
    if not m_bal:
        return None
    bal = float(m_bal.group(1))
    if not math.isfinite(bal) or bal < 0.0:
        return None
    m_rate = re.search(r'Usage\s+rate:\s*([-+]?\d+(?:\.\d+)?)\s*/\s*hr', stdout, re.I)
    rate = float(m_rate.group(1)) if m_rate else 0.0
    if not math.isfinite(rate) or rate < 0.0:
        rate = 0.0
    m_cnt = re.search(r'Active\s+assignments:\s*(\d+)', stdout, re.I)
    cnt = int(m_cnt.group(1)) if m_cnt else 0
    return dict(
        compute_units_balance=round(bal, 2),
        usage_rate_cu_per_hr=round(rate, 2),
        active_assignments=max(0, cnt),
    )


def poll_colab_usage(timeout=15.0):
    """Query Colab compute-unit balance & live burn rate via `colab usage` (read-only, zero account PII)."""
    p = subprocess.run(
        [_colab_bin(), 'usage'],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        timeout=timeout,
        env=_colab_env(),
    )
    if p.returncode != 0:
        err = (p.stderr or p.stdout or '').strip().splitlines()
        raise RuntimeError(err[-1] if err else f'colab usage exited {p.returncode}')
    parsed = parse_colab_usage_output(p.stdout or '')
    if parsed is None:
        raise RuntimeError('unparseable colab usage output')
    return parsed


def _build_colab_quota_payload(raw_usage, *, now, prev_cached=None, has_g4_session=False):
    """Build sanitized `colab_quota` telemetry with estimated remaining Blackwell G4 hours."""
    bal = max(0.0, float(raw_usage.get('compute_units_balance') or 0.0))
    rate = max(0.0, float(raw_usage.get('usage_rate_cu_per_hr') or 0.0))
    n_act = max(0, int(raw_usage.get('active_assignments') or 0))
    if not math.isfinite(bal):
        return None
    if not math.isfinite(rate):
        rate = 0.0

    prev_rate = None
    if isinstance(prev_cached, dict):
        pr = prev_cached.get('g4_rate_cu_per_hr')
        if isinstance(pr, (int, float)) and math.isfinite(pr) and float(pr) > 0.0:
            prev_rate = float(pr)

    if n_act >= 1 and rate > 0.0 and (has_g4_session or n_act == 1):
        g4_rate = round(rate / float(n_act), 2)
        rate_source = 'live'
    elif prev_rate is not None:
        g4_rate = round(prev_rate, 2)
        rate_source = 'cached'
    else:
        g4_rate = DEFAULT_COLAB_G4_CU_PER_HR
        rate_source = 'reference'

    g4_hours = round(bal / g4_rate, 1) if g4_rate > 0.0 else None
    return dict(
        ok=True,
        stale=False,
        updated=round(now),
        compute_units_balance=round(bal, 2),
        usage_rate_cu_per_hr=round(rate, 2),
        g4_rate_cu_per_hr=g4_rate,
        g4_hours_remaining=g4_hours,
        active_assignments=n_act,
        rate_source=rate_source,
    )


def _colab_probe_script(runs_roots=COLAB_RUNS_ROOTS, max_points=CURVE_MAX_TRAIN_POINTS, alpha=CURVE_OP_EMA_ALPHA):
    """Pure-stdlib read-only Colab VM probe (ZERO torch/cuda imports, never interferes with training)."""
    body = r'''import json, os, shlex, subprocess, time
from pathlib import Path

roots = [Path(r) for r in __ROOTS__]
train_mods = __TRAIN_MODS__
MARK = __MARK__
__CURVE_HELPERS__

def rj(path):
    try:
        return json.loads(path.read_text(encoding='utf-8', errors='replace'))
    except Exception:
        return None

def tjl(path, n=20, require_iter=False):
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
    proc = Path('/proc')
    if proc.exists():
        for p in proc.iterdir():
            if not p.name.isdigit():
                continue
            try:
                st = (p / 'stat').read_text()
                if st.rsplit(')', 1)[1].split()[0] in 'ZX':
                    continue
                raw = (p / 'cmdline').read_bytes().decode('utf-8', 'replace')
                toks = [x for x in raw.split('\x00') if x]
                if _is_train_toks(toks, train_mods):
                    try:
                        cwd = (p / 'cwd').resolve()
                    except OSError:
                        cwd = Path('/content')
                    out.append((toks, p.stat().st_mtime, cwd))
            except OSError:
                continue
    if not out:
        try:
            r = subprocess.run(['ps', '-eo', 'pid,etimes,args'], capture_output=True, text=True, timeout=3)
            now_t = time.time()
            for ln in (r.stdout or '').splitlines()[1:]:
                parts = ln.strip().split(None, 2)
                if len(parts) < 3:
                    continue
                try:
                    et = float(parts[1])
                except ValueError:
                    et = 0.0
                try:
                    toks = shlex.split(parts[2])
                except ValueError:
                    toks = parts[2].split()
                if _is_train_toks(toks, train_mods):
                    out.append((toks, now_t - et, Path('/content')))
        except Exception:
            pass
    return out

def match_live_cmd(d, procs):
    targets = {str(d)}
    try:
        targets.add(str(d.resolve()))
    except OSError:
        pass
    for toks, p_start, cwd in procs:
        for val in _extract_out_flags(toks):
            cands = {val.rstrip('/')}
            try:
                cands.add(str((cwd / val).resolve()))
            except OSError:
                pass
            if targets & cands:
                return toks, p_start
            if val.rstrip('/').endswith('/' + d.name) and d.parent.name == 'runs':
                return toks, p_start
    return None, None

def parse_run_sh(path):
    try:
        raw = path.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return None
    joined = raw.replace('\\\n', ' ')
    for line in joined.splitlines():
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        if s.startswith('exec '):
            s = s[5:].strip()
        try:
            toks = shlex.split(s)
        except ValueError:
            toks = s.split()
        if _is_train_toks(toks, train_mods):
            return toks
    return None

procs = live_proc_cmds()
gpu = _probe_gpu_full()
seen_real = set()
by_name = {}

def _inspect_dir(d, job_json_path=None):
    try:
        real = str(d.resolve())
    except OSError:
        real = str(d)
    if real in seen_real:
        return
    seen_real.add(real)
    mp = d / 'metrics.jsonl'
    if not mp.is_file() and job_json_path is None:
        return
    spec = rj(job_json_path) if job_json_path is not None else None
    live_cmd, proc_started = match_live_cmd(d, procs)
    sh_cmd = parse_run_sh(d / 'run.sh')
    cmd = live_cmd or (spec.get('cmd') if isinstance(spec, dict) else None) or sh_cmd or []
    cfg = rj(d / 'config.json') or rj(d / 'recipe.json')
    ledger = rj(d / 'coverage_ledger.json')
    tail_m = tjl(mp, 20, require_iter=True) if mp.is_file() else []
    if not cmd and not _looks_m5_dir(d, tail_m, cfg, ledger) and not tail_m:
        return
    alive = live_cmd is not None
    run_name = d.parent.name if (d.name == 'run' and job_json_path is not None) else d.name
    try:
        mtime = mp.stat().st_mtime if mp.is_file() else None
        ctime = mp.stat().st_ctime if mp.is_file() else None
    except OSError:
        mtime, ctime = None, None
    started = proc_started or (spec.get('started') if isinstance(spec, dict) else None) or ctime
    ev_rows = tjl(d/'eval.jsonl', 64, require_iter=False) + tjl(d/'eval_history.jsonl', 64, require_iter=False)
    ex = rj(d/'exit') or (rj(d.parent/'exit') if d.name == 'run' else None)
    rec = dict(
        job=run_name,
        run_dir=str(d),
        spec=dict(cmd=cmd, started=started),
        running=alive,
        proc_started=proc_started,
        exit=ex,
        config=cfg,
        ledger=ledger,
        metrics=tail_m,
        metrics_mtime=mtime,
        train_curve=_build_train_curve(mp, __MAX_PTS__, __ALPHA__) if mp.is_file() else [],
        eval_curve=_build_eval_curve(d),
        eval_rows=ev_rows[-64:],
        best_eval=rj(d/'best_eval.json') or rj(d/'hflash_eval.json'),
    )
    prev = by_name.get(run_name)
    if prev is None or (rec['running'], rec['metrics_mtime'] or 0) > (prev['running'], prev['metrics_mtime'] or 0):
        by_name[run_name] = rec

for root in roots:
    if not root.exists():
        continue
    for jp in sorted(root.glob('*/job.json')):
        rdir = (jp.parent / 'run') if (jp.parent / 'run' / 'metrics.jsonl').is_file() else jp.parent
        _inspect_dir(rdir, job_json_path=jp)
    for mp in sorted(root.glob('*/metrics.jsonl')):
        _inspect_dir(mp.parent)

print(MARK + json.dumps(_sanitize_json(dict(now=time.time(), gpu=gpu, jobs=list(by_name.values()))), allow_nan=False))
'''
    return (
        body
        .replace('__ROOTS__', repr(list(runs_roots)))
        .replace('__TRAIN_MODS__', repr(list(TRAIN_MODULES)))
        .replace('__MARK__', repr(COLAB_PROBE_MARK))
        .replace('__CURVE_HELPERS__', _REMOTE_CURVE_HELPERS)
        .replace('__MAX_PTS__', repr(max_points))
        .replace('__ALPHA__', repr(alpha))
    )


def parse_colab_probe_output(stdout):
    """Extract the strict-JSON probe payload from `colab exec` stdout, ignoring CLI banners."""
    hits = [ln[len(COLAB_PROBE_MARK):] for ln in (stdout or '').splitlines() if ln.startswith(COLAB_PROBE_MARK)]
    if not hits:
        raise ValueError('colab probe produced no marked JSON payload')
    return _sanitize_json(json.loads(hits[-1]))


def _colab_run_status(session, rec, session_gpu, keep_h, now, hw_hint=None):
    """Convert one Colab probe job record into a normalized TrainRun dict with live learning curves."""
    spec = rec.get('spec') or {}
    cmd = words(spec.get('cmd') or [])
    is_train = _is_train_cmd(cmd)
    rows = rec.get('metrics') or []
    cfg = rec.get('config') if isinstance(rec.get('config'), dict) else None
    ledger = rec.get('ledger') if isinstance(rec.get('ledger'), dict) else None
    is_m7 = _is_m7_run(rec.get('job'), cmd=cmd, rows=rows, config=cfg, ledger=ledger)
    is_m6 = (not is_m7) and _is_m6_run(rec.get('job'), cmd=cmd, rows=rows, config=cfg, ledger=ledger)
    is_m5 = (not is_m7) and (not is_m6) and _is_m5_run(rec.get('job'), cmd=cmd, rows=rows, config=cfg, ledger=ledger)
    if cmd and not is_train and not is_m7 and not is_m6 and not is_m5:
        return None
    end = rec.get('exit')
    alive = bool(rec.get('running'))
    if alive:
        end = None
    elif isinstance(end, dict) and _finite(end.get('time')) and now - end['time'] > keep_h * 3600:
        return None

    last = rows[-1] if rows else {}
    total = _total_rows(cmd, config=cfg) if (cmd or cfg) else None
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

    if not alive and not (isinstance(end, dict) and _finite(end.get('time'))):
        last_activity = seen if _finite(seen) else spec.get('started')
        if not _finite(last_activity) or now - last_activity > keep_h * 3600:
            return None

    code = end.get('code') if isinstance(end, dict) else None
    if total and done_rows >= total:
        state = 'done'
    elif code is not None:
        state = 'done' if code == 0 else 'stopped'
    elif not alive:
        state = 'stopped'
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

    max_curve_step = done_rows if done_rows > 0 else None
    ev = summarize_eval_records(rec.get('eval_rows'), rec.get('best_eval'))
    eval_curve, invalidated_eval_keys = _normalize_eval_curve_with_invalidated(
        eval_rows=list(rec.get('eval_curve') or ()) + list(rec.get('eval_rows') or ()),
        best_docs=[rec['best_eval']] if isinstance(rec.get('best_eval'), dict) else None,
        max_step=max_curve_step,
    )
    dev_m = _extract_dev_eval_metrics(
        rows,
        eval_rows=list(rec.get('eval_curve') or ()) + list(rec.get('eval_rows') or ()) + ([rec['best_eval']] if isinstance(rec.get('best_eval'), dict) else []),
        max_step=max_curve_step,
        eval_curve=eval_curve,
        invalidated_keys=invalidated_eval_keys,
    )
    hw = _normalize_hardware(session_gpu, running=alive, session=session, job_gpu=hw_hint)
    train_curve = rec.get('train_curve') if isinstance(rec.get('train_curve'), list) else None
    curves = build_learning_curves(
        train_points=train_curve,
        raw_metrics=None if train_curve is not None else rows,
        eval_points=eval_curve,
        hardware=hw,
        max_step=max_curve_step,
    )
    if is_m7:
        lbl_en, lbl_zh = _parse_m7_label(rec['job'], cmd=cmd, config=cfg)
    elif is_m6:
        lbl_en, lbl_zh = _parse_m6_label(rec['job'], cmd=cmd, config=cfg, rows=rows, done_rows=done_rows)
    elif is_m5:
        lbl_en, lbl_zh = _parse_m5_label(rec['job'], cmd=cmd, config=cfg)
    else:
        lbl_en, lbl_zh = None, None
    gpu_clean = _clean_gpu_dict(session_gpu)
    out = dict(
        name=rec['job'],
        job=f'colab:{session}:{rec["job"]}',
        host=f'colab:{session}',
        session=session,
        state=state,
        rows=done_rows,
        total=total,
        cap_hours=cap_h,
        hours=hours,
        elapsed_s=elapsed_s,
        t_row=round(t_row, 1) if t_row else None,
        eta=eta,
        row_at=sync_time,
        sync_time=sync_time,
        progress_time=progress_time,
        started=round(spec['started']) if _finite(spec.get('started')) else None,
        ended=round(end['time']) if isinstance(end, dict) and _finite(end.get('time')) else None,
        trainer=('m7' if is_m7 else ('m6' if is_m6 else ('m5' if is_m5 else None))),
        label=lbl_en,
        label_zh=lbl_zh,
        hardware=hw,
        curves=curves,
        eval=ev,
        gpu=gpu_clean if alive else None,
        **dev_m,
    )
    clean = {k: v for k, v in out.items() if v is not None and not (isinstance(v, float) and not math.isfinite(v))}
    return _reconcile_run_ref_version(clean)


def poll_colab_session(session, keep_h=24., now=None, timeout=COLAB_TIMEOUT, hw_hint=None):
    """Poll one live Colab VM via non-blocking read-only `colab exec` -> list of TrainRun dicts."""
    now = now or time.time()
    p = subprocess.run(
        [_colab_bin(), 'exec', '-s', session, '--timeout', str(max(1, int(timeout)))],
        input=_colab_probe_script(),
        text=True,
        encoding='utf-8',
        errors='replace',
        capture_output=True,
        timeout=float(timeout) + 15.0,
        check=True,
        env=_colab_env(),
    )
    payload = parse_colab_probe_output(p.stdout)
    session_gpu = payload.get('gpu') if isinstance(payload.get('gpu'), dict) else None
    runs = []
    for rec in payload.get('jobs') or ():
        item = _colab_run_status(session, rec, session_gpu, keep_h, now, hw_hint=hw_hint)
        if item is not None:
            runs.append(item)
    return runs


def poll_worker(host, keep_h=24., now=None, timeout=WORKER_TIMEOUT):
    """Poll one remote WSL2/Linux or native Windows worker over SSH with strict timeout -> list of TrainRun dicts."""
    now = now or time.time()
    base_ssh = [
        'ssh', '-o', 'BatchMode=yes', '-o', f'ConnectTimeout={max(1, int(timeout))}',
        *WORKER_SSH_OPTS, host,
    ]
    if host in WORKER_WINDOWS:
        win_py, win_roots = WORKER_WINDOWS[host]
        py_cmd = f'"{win_py}" -' if ' ' in win_py else f'{win_py} -'
        p = subprocess.run(
            base_ssh + [py_cmd],
            input=_windows_probe_py(win_roots),
            text=True, encoding='utf-8', errors='replace',
            capture_output=True, timeout=timeout, check=True,
        )
        lines = [ln for ln in (p.stdout or '').strip().splitlines() if ln.strip()]
        payload = _sanitize_json(json.loads(lines[-1]))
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
    probe_cmd = 'PYTHONPATH=/root/AIOGym2 python3 -m monitoring.train_status --worker-probe'
    if _finite(keep_h) and abs(float(keep_h) - 24.0) > 1e-6:
        probe_cmd += f' --keep {float(keep_h):g}'
    p = subprocess.run(
        _wrap(probe_cmd),
        stdin=subprocess.DEVNULL, text=True, encoding='utf-8', errors='replace',
        capture_output=True, timeout=timeout,
    )
    lines = [ln for ln in (p.stdout or '').strip().splitlines() if ln.strip()]
    payload = None
    if getattr(p, 'returncode', 0) == 0 and lines and lines[-1].lstrip().startswith('{'):
        try:
            payload = _sanitize_json(json.loads(lines[-1]))
        except ValueError:
            pass
    # An old worker can return valid JSON while silently missing newer trainers.
    if not payload or not set(TRAIN_MODULES).issubset(payload.get('train_modules', [])):
        p = subprocess.run(
            _wrap('bash -s'), input=_worker_probe_script(keep_h=keep_h), text=True, encoding='utf-8', errors='replace',
            capture_output=True, timeout=timeout, check=True,
        )
        lines = [ln for ln in (p.stdout or '').strip().splitlines() if ln.strip()]
        payload = _sanitize_json(json.loads(lines[-1]))
    runs = []
    for rec in payload.get('jobs') or ():
        item = _worker_run_status(host, rec, keep_h, now)
        if item is not None:
            runs.append(item)
    return runs


def parse_linux_workers(linux_workers):
    """Parse `--linux-workers` entries (`ssh_alias:public_host_label:runs_root`).

    Returns a list of `(ssh_alias, public_host_label, runs_roots_tuple)` tuples.
    Requires an explicit, sanitized `public_host_label` (rejecting omitted labels, raw IPv4
    addresses, or `user@host` strings) so private SSH aliases and remote paths never leak into
    public `train-status.json`.
    """
    if not linux_workers:
        return []
    if isinstance(linux_workers, str):
        raw_items = [tok.strip() for tok in linux_workers.split(',') if tok.strip()]
    else:
        raw_items = list(linux_workers)
    specs = []
    seen_labels = set()
    for item in raw_items:
        if isinstance(item, str):
            parts = item.split(':', 2)
            if len(parts) < 2:
                raise ValueError(
                    'Invalid --linux-workers entry (expected ssh_alias:public_host_label:runs_root)'
                )
            ssh_alias = parts[0].strip()
            public_label = parts[1].strip()
            if len(parts) == 3:
                raw_roots = [r.strip() for r in parts[2].split(';') if r.strip()]
                if not raw_roots:
                    raise ValueError(
                        f'Invalid --linux-workers runs_root for public label {public_label!r}'
                    )
            else:
                raw_roots = ['~/runs']
        elif isinstance(item, (tuple, list)) and len(item) in (2, 3):
            ssh_alias = str(item[0] or '').strip()
            public_label = str(item[1] or '').strip()
            if len(item) == 3:
                rval = item[2]
                raw_roots = (
                    [r.strip() for r in rval.split(';') if r.strip()]
                    if isinstance(rval, str)
                    else [str(r).strip() for r in (rval or ()) if str(r).strip()]
                )
                if not raw_roots:
                    raise ValueError(
                        f'Invalid --linux-workers runs_root for public label {public_label!r}'
                    )
            else:
                raw_roots = ['~/runs']
        elif isinstance(item, dict):
            ssh_alias = str(item.get('ssh_alias') or item.get('ssh') or '').strip()
            public_label = str(item.get('public_host') or item.get('label') or '').strip()
            rval = item.get('runs_roots', item.get('runs_root'))
            if rval is None:
                raw_roots = ['~/runs']
            elif isinstance(rval, str):
                raw_roots = [r.strip() for r in rval.split(';') if r.strip()]
            else:
                raw_roots = [str(r).strip() for r in rval if str(r).strip()]
            if not raw_roots:
                raise ValueError(
                    f'Invalid --linux-workers runs_root for public label {public_label!r}'
                )
        else:
            raise ValueError('Invalid --linux-workers entry format')

        if not ssh_alias or any(ch.isspace() for ch in ssh_alias):
            raise ValueError('Invalid --linux-workers ssh_alias')
        if (
            not public_label
            or not LINUX_WORKER_LABEL_RE.match(public_label)
            or _IPV4_LABEL_RE.match(public_label)
        ):
            raise ValueError(
                f'Invalid --linux-workers public_host_label {public_label!r} '
                '(must be a generic alphanumeric/hyphen label, never an IP or user@host)'
            )
        if public_label in seen_labels:
            raise ValueError(f'Duplicate --linux-workers public_host_label {public_label!r}')
        seen_labels.add(public_label)
        specs.append((ssh_alias, public_label, tuple(raw_roots)))
    return specs


def poll_linux_worker(ssh_alias, public_host, runs_roots, keep_h=24., now=None, timeout=WORKER_TIMEOUT):
    """Poll one native Linux GPU host over SSH via read-only stdlib metadata probe.

    Only `public_host` (never `ssh_alias` or `runs_roots`) is emitted into returned TrainRun dicts.
    Reads tiny text metadata and `nvidia-smi` only; never touches or transfers `.pt` checkpoints.
    """
    now = now or time.time()
    roots = [runs_roots] if isinstance(runs_roots, str) else list(runs_roots or ())
    if not roots:
        roots = ['~/runs']
    base_ssh = [
        'ssh', '-o', 'BatchMode=yes', '-o', f'ConnectTimeout={max(1, int(timeout))}',
        *WORKER_SSH_OPTS, ssh_alias,
    ]
    p = subprocess.run(
        base_ssh + ['bash -s'],
        input=_worker_probe_script(runs_roots=roots, keep_h=keep_h),
        text=True, encoding='utf-8', errors='replace',
        capture_output=True, timeout=timeout, check=True,
    )
    lines = [ln for ln in (p.stdout or '').strip().splitlines() if ln.strip()]
    if not lines:
        raise ValueError('linux worker probe produced empty output')
    payload = _sanitize_json(json.loads(lines[-1]))
    runs = []
    for rec in payload.get('jobs') or ():
        item = _worker_run_status(public_host, rec, keep_h, now)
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
        tmp.write_text(json.dumps(_sanitize_json(cache), ensure_ascii=False, allow_nan=False), encoding='utf-8')
        os.replace(tmp, p)
    except OSError:
        pass


def _is_flagship_g4_run(r):
    if not isinstance(r, dict):
        return False
    hw = r.get('hardware') or (r.get('curves') or {}).get('hardware')
    if isinstance(hw, dict) and hw.get('host_tier') == 'flagship_g4':
        return True
    return False


def _dedupe_runs(runs):
    """Deduplicate identical run names when both local ~/colab-runs and live Colab sessions report them."""
    best = {}
    order = []
    for r in runs:
        key = (r.get('name'), r.get('host') if r.get('host') and not str(r.get('host')).startswith('colab:') else 'colab')
        score = (
            0 if r.get('stale') else 1,
            1 if r.get('session') else 0,
            1 if r.get('curves') else 0,
            int(r.get('rows') or 0),
            int(r.get('sync_time') or 0),
        )
        if key not in best:
            best[key] = (score, r)
            order.append(key)
        elif score > best[key][0]:
            best[key] = (score, r)
    return [best[k][1] for k in order]


def _resolve_colab_sessions(colab_raw, *, keep_h, now, colab_timeout, cache, colab_discover_fn=None):
    resolved_sessions = []  # list of (session_name, hw_hint)
    seen_s = set()
    for tok in colab_raw:
        if tok.lower() == 'auto':
            disc_fn = colab_discover_fn or discover_colab_sessions
            try:
                found = disc_fn(timeout=min(15.0, float(colab_timeout))) or ()
            except Exception:
                found = ()
            for entry in found:
                if isinstance(entry, dict):
                    sname = str(entry.get('name') or '').strip()
                    hw_hint = entry.get('hardware') or None
                else:
                    sname = str(entry).strip()
                    hw_hint = None
                if sname and sname not in seen_s:
                    seen_s.add(sname)
                    resolved_sessions.append((sname, hw_hint))
            # If auto-discovery returned nothing, recover any recent cached Colab sessions as stale candidates.
            if not resolved_sessions and isinstance(cache, dict):
                for ck, cv in cache.items():
                    if ck.startswith('colab:') and isinstance(cv, dict) and now - (cv.get('updated') or 0) <= keep_h * 3600:
                        sname = ck[len('colab:'):]
                        if sname and sname not in seen_s:
                            seen_s.add(sname)
                            resolved_sessions.append((sname, None))
        else:
            if tok not in seen_s:
                seen_s.add(tok)
                resolved_sessions.append((tok, None))
    return resolved_sessions


def collect(
    keep_h=24.,
    now=None,
    workers=None,
    worker_timeout=WORKER_TIMEOUT,
    cache_path=None,
    poll_fn=None,
    colab_sessions=None,
    colab_timeout=COLAB_TIMEOUT,
    colab_poll_fn=None,
    colab_discover_fn=None,
    colab_usage_fn=None,
    linux_workers=None,
    linux_poll_fn=None,
):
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
    linux_specs = parse_linux_workers(linux_workers)
    worker_set = set(worker_list)
    for _ssh_alias, public_host, _runs_roots in linux_specs:
        if public_host in worker_set:
            raise ValueError(f'Duplicate worker public host label {public_host!r}')
    colab_raw = [c.strip() for c in (colab_sessions.split(',') if isinstance(colab_sessions, str) else (colab_sessions or ())) if c.strip()]

    has_workers = bool(worker_list or linux_specs)
    cpath = cache_path if cache_path is not None else (ROOT/'.worker-status-cache.json')
    cache = _load_worker_cache(cpath) if (has_workers or colab_raw) else None

    worker_meta = {} if has_workers else None
    colab_meta = {} if colab_raw else None
    colab_quota = None
    resolved_sessions = []

    if has_workers or colab_raw:
        # Warm the read-only DEV benchmark reference cache once on the main thread before probing concurrently.
        _load_dev_bench_refs()
        poller = poll_fn or poll_worker
        l_poller = linux_poll_fn or poll_linux_worker
        c_poller = colab_poll_fn or poll_colab_session
        should_poll_usage = bool(colab_raw and (colab_usage_fn is not None or colab_poll_fn is None))
        u_fn = colab_usage_fn or poll_colab_usage
        has_auto_colab = any(tok.lower() == 'auto' for tok in colab_raw)

        if colab_raw and not has_auto_colab:
            resolved_sessions = _resolve_colab_sessions(
                colab_raw,
                keep_h=keep_h,
                now=now,
                colab_timeout=colab_timeout,
                cache=cache,
                colab_discover_fn=colab_discover_fn,
            )

        # ThreadPoolExecutor creates threads lazily, so sizing generously avoids queueing discovered sessions
        # without spawning unused threads on small fleets.
        est_colab = max(len(resolved_sessions), len(colab_raw) + (16 if has_auto_colab else 0))
        max_workers = max(1, min(32, len(worker_list) + len(linux_specs) + est_colab + (1 if should_poll_usage else 0)))

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            worker_futs = [
                (host, pool.submit(poller, host, keep_h=keep_h, now=now, timeout=worker_timeout))
                for host in worker_list
            ]
            linux_futs = [
                (
                    public_host,
                    pool.submit(
                        l_poller,
                        ssh_alias,
                        public_host,
                        runs_roots,
                        keep_h=keep_h,
                        now=now,
                        timeout=worker_timeout,
                    ),
                )
                for ssh_alias, public_host, runs_roots in linux_specs
            ]
            usage_fut = (
                pool.submit(u_fn, timeout=min(15.0, float(colab_timeout)))
                if should_poll_usage
                else None
            )
            # Run Colab session auto-discovery while worker & usage probes are already in flight.
            if colab_raw and has_auto_colab:
                resolved_sessions = _resolve_colab_sessions(
                    colab_raw,
                    keep_h=keep_h,
                    now=now,
                    colab_timeout=colab_timeout,
                    cache=cache,
                    colab_discover_fn=colab_discover_fn,
                )
            colab_futs = [
                (sname, hw_hint, pool.submit(c_poller, sname, keep_h=keep_h, now=now, timeout=colab_timeout, hw_hint=hw_hint))
                for sname, hw_hint in resolved_sessions
            ]

            # Harvest probe futures on the main thread in strict deterministic input order.
            for host, fut in worker_futs + linux_futs:
                try:
                    wruns = [r for r in fut.result() if not _is_privileged_teacher_run(r)]
                    runs.extend(wruns)
                    cache[host] = dict(updated=round(now), runs=wruns)
                    worker_meta[host] = dict(ok=True, stale=False, updated=round(now), runs=len(wruns))
                except Exception as e:
                    cached = cache.get(host) or {}
                    stale_runs = []
                    if now - (cached.get('updated') or 0) <= keep_h * 3600:
                        stale_runs = [
                            dict(r, stale=(r.get('state') != 'done'))
                            for r in (cached.get('runs') or ())
                            if not _is_privileged_teacher_run(r)
                        ]
                    for copy in stale_runs:
                        if copy.get('state') == 'running':
                            copy['state'] = 'quiet'
                    runs.extend(stale_runs)
                    worker_meta[host] = dict(
                        ok=False, stale=True, updated=cached.get('updated'),
                        runs=len(stale_runs), error=type(e).__name__,
                    )

            for sname, _hw_hint, fut in colab_futs:
                ckey = f'colab:{sname}'
                try:
                    cruns = [
                        r for r in fut.result()
                        if not _is_privileged_teacher_run(r)
                    ]
                    runs.extend(cruns)
                    cache[ckey] = dict(updated=round(now), runs=cruns)
                    colab_meta[sname] = dict(ok=True, stale=False, updated=round(now), runs=len(cruns))
                except Exception as e:
                    cached = cache.get(ckey) or {}
                    stale_runs = []
                    if now - (cached.get('updated') or 0) <= keep_h * 3600:
                        stale_runs = [
                            dict(r, stale=(r.get('state') != 'done'))
                            for r in (cached.get('runs') or ())
                            if not _is_privileged_teacher_run(r)
                        ]
                    for copy in stale_runs:
                        if copy.get('state') == 'running':
                            copy['state'] = 'quiet'
                    runs.extend(stale_runs)
                    colab_meta[sname] = dict(
                        ok=False, stale=True, updated=cached.get('updated'),
                        runs=len(stale_runs), error=type(e).__name__,
                    )

            if colab_raw:
                # If a fresh Colab VM just booted with zero runs yet, keep recent completed flagship G4 runs
                # from cache so live curves do not flicker empty between VM release and next run launch.
                if not any(_is_flagship_g4_run(r) for r in runs) and isinstance(cache, dict):
                    for ck, cv in cache.items():
                        if not (ck.startswith('colab:') and isinstance(cv, dict)):
                            continue
                        if now - (cv.get('updated') or 0) > keep_h * 3600:
                            continue
                        for r in (cv.get('runs') or ()):
                            if (
                                isinstance(r, dict)
                                and r.get('state') == 'done'
                                and _is_flagship_g4_run(r)
                                and not _is_privileged_teacher_run(r)
                            ):
                                runs.append(dict(r, stale=False))

            if usage_fut is not None:
                prev_q = cache.get('colab_quota') if isinstance(cache, dict) else None
                has_g4_session = any(
                    ('g4' in str(s or '').lower() or 'g4' in str(hw or '').lower())
                    for s, hw in resolved_sessions
                ) or any(_is_flagship_g4_run(r) for r in runs)
                try:
                    raw_u = usage_fut.result()
                    if isinstance(raw_u, dict):
                        colab_quota = _build_colab_quota_payload(
                            raw_u, now=now, prev_cached=prev_q, has_g4_session=has_g4_session,
                        )
                        if colab_quota is not None and isinstance(cache, dict):
                            cache['colab_quota'] = dict(colab_quota)
                except Exception as e:
                    if isinstance(prev_q, dict) and now - (prev_q.get('updated') or 0) <= keep_h * 3600:
                        colab_quota = dict(prev_q, ok=False, stale=True, error=type(e).__name__)

    if cache is not None:
        _save_worker_cache(cpath, cache)

    bench_refs = _bench_refs_payload()
    current_refs_sha = bench_refs.get('refs_sha256') if isinstance(bench_refs, dict) else None
    runs = [
        _reconcile_run_ref_version(r, current_refs_sha=current_refs_sha)
        for r in _dedupe_runs([r for r in runs if not _is_privileged_teacher_run(r)])
    ]
    order = dict(running=0, quiet=0, stopped=1, done=1)
    runs.sort(key=lambda r: (
        order.get(r['state'], 2),
        0 if _is_flagship_g4_run(r) else 1,
        -(r.get('started') or r.get('sync_time') or 0),
        r['name'],
    ))
    out = dict(updated=round(now), source='fleet' if has_workers else 'colab', bench_refs=bench_refs, runs=runs)
    if worker_meta is not None:
        out['workers'] = worker_meta
    if colab_meta is not None:
        out['colab_sessions'] = colab_meta
    if colab_quota is not None:
        out['colab_quota'] = colab_quota
    return _enforce_payload_budget(out, max_bytes=PAYLOAD_BUDGET_BYTES)


def push(host, dest, data):
    body = json.dumps(_sanitize_json(data), ensure_ascii=False, allow_nan=False, separators=(',', ':'))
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
    ap.add_argument(
        '--linux-workers',
        default='',
        help='comma-separated native Linux SSH GPU hosts as ssh_alias:public_host_label:runs_root (only public_host_label is emitted)',
    )
    ap.add_argument('--worker-timeout', type=float, default=WORKER_TIMEOUT, help='per-worker SSH timeout in seconds (default 15)')
    ap.add_argument('--colab-sessions', default='', help='comma-separated Colab session names or "auto" for live G4 discovery')
    ap.add_argument('--colab-timeout', type=float, default=COLAB_TIMEOUT, help='per-Colab-session exec timeout in seconds (default 20)')
    ap.add_argument('--worker-cache', type=Path, default=None, help='path for graceful stale worker/Colab cache fallback')
    ap.add_argument('--worker-probe', action='store_true', help='run local worker probe and print JSON (MTU-safe zero-stdin path)')
    a = ap.parse_args()
    if a.worker_probe:
        subprocess.run(['bash', '-s'], input=_worker_probe_script(keep_h=a.keep), text=True, check=True)
        return
    while True:
        data = collect(
            a.keep,
            workers=a.workers,
            worker_timeout=a.worker_timeout,
            cache_path=a.worker_cache,
            colab_sessions=a.colab_sessions,
            colab_timeout=a.colab_timeout,
            linux_workers=a.linux_workers,
        )
        if a.push:
            try:
                push(a.push, a.dest, data)
                print(time.strftime('%H:%M:%S'), 'pushed', len(data['runs']), 'runs', flush=True)
            except Exception as e:                                # the network: tried again next round
                print(time.strftime('%H:%M:%S'), f'push failed: {type(e).__name__}: {e}', flush=True)
        else:
            print(json.dumps(_sanitize_json(data), ensure_ascii=False, allow_nan=False, indent=1))
        if not a.every:
            return
        time.sleep(a.every)


if __name__ == '__main__':
    main()
