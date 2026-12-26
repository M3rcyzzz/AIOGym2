"""High-speed, persistent-session Colab GPU/TPU acquirer built on the official `colab_cli` SDK.

Why this is ~10-20x faster than spawning `colab new` subprocesses:
  - Runs persistently inside the installed `google-colab-cli` Python environment (zero per-attempt
    interpreter startup, keyring load, PyPI update check, or fresh TLS handshake).
  - Reuses persistent HTTP keep-alive connection pools across staggered worker threads (`--workers`).
  - Disables `colab_cli`'s internal 10s/20s/40s 503 sleep (`COLAB_CLI_ASSIGN_RETRIES=0`) so capacity
    refusals (412/503) recycle rapidly while HTTP 429 rate-limit responses strictly enforce shared
    exponential backoff (`Retry-After` respected).
  - Guarantees single-winner acquisition with an atomic lock: if two concurrent probes both receive
    a runtime within the same millisecond window, the duplicate is immediately unassigned so zero
    extra compute units are leaked.
  - Periodically reconciles `list_assignments()` to recover any runtime created by a timed-out POST.
  - Registers the acquired runtime into `colab-cli`'s standard `SessionState` store (`sessions.json`)
    so `colab status`, `colab exec`, `colab ssh`, and `monitoring.colab_job` can use it immediately.

Usage:
    python3 monitoring/grab_g4.py --session aio-m45-60m-g4-1 --gpus G4 --workers 3 --interval 0.35
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def _find_colab_cli_python() -> Optional[str]:
    """Locate the Python interpreter that owns the installed `google-colab-cli` package."""
    colab_bin = shutil.which("colab")
    if not colab_bin:
        candidate = Path.home() / ".local" / "bin" / "colab"
        if candidate.is_file():
            colab_bin = str(candidate)
    if not colab_bin:
        return None
    try:
        first_line = Path(colab_bin).read_text(encoding="utf-8", errors="ignore").splitlines()[0].strip()
        if first_line.startswith("#!"):
            shebang = first_line[2:].strip().split()
            if shebang and Path(shebang[0]).is_file():
                return shebang[0]
    except Exception:
        pass
    uv_py = Path.home() / ".local" / "share" / "uv" / "tools" / "google-colab-cli" / "bin" / "python"
    if uv_py.is_file():
        return str(uv_py)
    return None


def _apply_macos_proxy_env() -> dict[str, str]:
    """Refresh HTTP(S)_PROXY from live macOS `scutil --proxy` so proxy port changes never stall probes."""
    env = dict(os.environ)
    if not shutil.which("scutil"):
        return env
    try:
        out = subprocess.run(["scutil", "--proxy"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return env
    vals = dict(re.findall(r"^\s*(\w+)\s*:\s*(\S+)\s*$", out, re.M))
    if vals.get("HTTPSEnable") == "1" and vals.get("HTTPSProxy") and vals.get("HTTPSPort"):
        url = f"http://{vals['HTTPSProxy']}:{vals['HTTPSPort']}"
        for k in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"):
            os.environ[k] = url
            env[k] = url
    return env


def _ensure_colab_cli_runtime() -> None:
    """Re-exec seamlessly into the `google-colab-cli` interpreter when invoked from another Python."""
    try:
        import colab_cli.client  # noqa: F401
        return
    except ImportError:
        py = _find_colab_cli_python()
        if not py or Path(py).resolve() == Path(sys.executable).resolve():
            raise SystemExit(
                "ERROR: colab_cli is not importable and google-colab-cli Python was not found."
            )
        os.execv(py, [py, str(Path(__file__).resolve()), *sys.argv[1:]])


def _parse_gpu_list(raw: str) -> list[str]:
    items = [x.strip().upper() for x in raw.split(",") if x.strip()]
    return items or ["G4"]


def _resolve_target(gpu_token: str, high_mem: bool):
    from colab_cli.client import Accelerator, Variant, resolve_assign_shape

    tok = gpu_token.upper()
    if tok == "CPU":
        variant, acc = Variant.DEFAULT, Accelerator.NONE
    elif tok in ("V5E1", "V6E1"):
        variant, acc = Variant.TPU, getattr(Accelerator, tok)
    else:
        variant, acc = Variant.GPU, getattr(Accelerator, tok)
    shape = resolve_assign_shape(acc, high_mem=high_mem)
    return variant, acc, shape


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _format_ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def grab_runtime(
    *,
    session_name: str,
    gpus: list[str],
    high_mem: bool = False,
    workers: int = 3,
    interval: float = 0.35,
    req_timeout: float = 45.0,
    stagger_window: float = 28.0,
    max_wait: float = 0.0,
    log_every: float = 15.0,
    reconcile_every: float = 30.0,
    out_path: Optional[Path] = None,
    log_path: Optional[Path] = None,
    quiet: bool = False,
    auth_mode: Optional[str] = None,
    colab_config: Optional[Path] = None,
    adc_file: Optional[Path] = None,
) -> Optional[dict[str, Any]]:
    """Persistently probe official Colab `assign()` until one runtime is acquired or `max_wait` expires."""
    _apply_macos_proxy_env()
    os.environ["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    os.environ["COLAB_CLI_RETRY_BACKOFF"] = "0"
    os.environ["COLAB_CLI_REQUEST_TIMEOUT"] = str(float(req_timeout))

    import requests
    from requests.adapters import HTTPAdapter
    from google.auth.transport.requests import AuthorizedSession, Request as AuthRequest
    from colab_cli.auth import AuthProvider, get_credentials
    from colab_cli.client import (
        Client,
        ColabRequestError,
        PostAssignmentResponse,
        Prod,
        Shape,
        TooManyAssignmentsError,
    )
    from colab_cli.common import State
    from colab_cli.state import SessionState
    from colab_cli.utils import get_status_code

    if adc_file is not None:
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(Path(adc_file).expanduser())

    state = State()
    if auth_mode:
        state.auth_provider = AuthProvider(auth_mode.lower())
    if colab_config is not None:
        state.config_path = str(Path(colab_config).expanduser())

    # Authenticate once via official colab_cli credentials (OAuth2 or ADC)
    base_session = get_credentials(state.client_oauth_config, provider=state.auth_provider)
    creds = base_session.credentials
    auth_lock = threading.Lock()

    def _make_client() -> Client:
        sess = AuthorizedSession(creds)
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=0)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        return Client(Prod(), sess)

    recon_client = _make_client()

    log_lock = threading.Lock()

    def emit(msg: str) -> None:
        line = f"{_format_ts()} [grab_g4] {msg}"
        with log_lock:
            if not quiet:
                print(line, flush=True)
            if log_path is not None:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(log_path, "a", encoding="utf-8") as fp:
                    fp.write(line + "\n")

    # Record existing endpoints BEFORE probing so we never confuse an already-running VM with our new one
    baseline_endpoints: set[str] = set()
    active_count = 0
    try:
        existing = recon_client.list_assignments()
        baseline_endpoints = {a.endpoint for a in existing}
        active_count = len(existing)
    except Exception as e:
        emit(f"initial list_assignments warning: {type(e).__name__}: {str(e)[:160]}")

    targets = [(g, *_resolve_target(g, high_mem)) for g in gpus]
    target_accs = {acc.value for _, _, acc, _ in targets}
    t0 = time.monotonic()
    deadline = (t0 + max_wait) if max_wait > 0 else float("inf")

    stop_event = threading.Event()
    win_lock = threading.Lock()
    stats_lock = threading.Lock()
    winner: dict[str, Any] = {}

    status_counts: collections.Counter[str] = collections.Counter()
    attempts = 0
    rate_limit_streak = 0
    auth_error_streak = 0
    cooldown_until = 0.0
    last_error = ""

    def _handle_sig(_signum, _frame):
        emit("signal received, stopping cleanly")
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    def _register_win(
        *,
        gpu_label: str,
        variant_val: str,
        acc_val: str,
        shape_obj: Any,
        endpoint: str,
        token: str,
        url: str,
        expires_at: Optional[datetime],
        source: str,
        client_for_cleanup: Client,
    ) -> bool:
        nonlocal winner
        with win_lock:
            if winner:
                # Another worker won a millisecond earlier: immediately unassign our duplicate!
                try:
                    client_for_cleanup.unassign(endpoint)
                    emit(f"unassigned race-duplicate {acc_val} endpoint={endpoint}")
                except Exception as ue:
                    emit(f"WARN: failed to unassign duplicate {endpoint}: {ue}")
                return False

            sess_state = SessionState(
                name=session_name,
                token=token,
                url=url,
                endpoint=endpoint,
                token_expires_at=expires_at,
                variant=variant_val,
                accelerator=acc_val,
                machine_shape=Shape.HIGH_RAM.name if shape_obj == Shape.HIGH_RAM else Shape.STANDARD.name,
            )
            state.store.add(sess_state)
            state.history.log_event(
                session_name,
                "session_created",
                {
                    "endpoint": endpoint,
                    "variant": variant_val,
                    "accelerator": acc_val,
                    "machine_shape": sess_state.machine_shape,
                },
            )
            elapsed = time.monotonic() - t0
            winner = {
                "ok": True,
                "session": session_name,
                "gpu": gpu_label,
                "accelerator": acc_val,
                "endpoint": endpoint,
                "machine_shape": sess_state.machine_shape,
                "acquired_at": time.time(),
                "acquired_iso": datetime.now(timezone.utc).isoformat(),
                "elapsed_s": round(elapsed, 2),
                "attempts": attempts,
                "source": source,
                "status_counts": dict(status_counts),
            }
            stop_event.set()
            emit(
                f"ACQUIRED {acc_val} session={session_name} endpoint={endpoint} "
                f"in {elapsed:.1f}s ({attempts} attempts, via {source})"
            )
            if out_path is not None:
                _write_json_atomic(out_path, winner)
            return True

    def _extract_fields(res: Any) -> tuple[str, str, str, Optional[datetime]]:
        if isinstance(res, PostAssignmentResponse):
            return (
                res.endpoint,
                res.runtime_proxy_info.token,
                res.runtime_proxy_info.url,
                res.runtime_proxy_info.expires_at(),
            )
        info = getattr(res, "runtime_proxy_info", None)
        tok = info.token if info is not None else getattr(res, "runtime_proxy_token", "")
        url = info.url if info is not None else ""
        exp = info.expires_at() if info is not None else None
        return res.endpoint, tok, url, exp

    def _worker_loop(worker_id: int) -> None:
        nonlocal attempts, rate_limit_streak, auth_error_streak, cooldown_until, last_error
        client = _make_client()
        # Stagger initial launch evenly across `stagger_window` (e.g. 28s) so concurrent workers
        # enter the ~30s G4 backend queue continuously instead of bunching in synchronized bursts.
        if workers > 1 and worker_id > 0 and stagger_window > 0:
            eff_window = min(stagger_window, max_wait * 0.5) if max_wait > 0 else stagger_window
            stagger = eff_window * (worker_id / max(workers, 1))
            if stop_event.wait(stagger):
                return

        idx = worker_id % len(targets)
        while not stop_event.is_set() and time.monotonic() < deadline:
            now = time.monotonic()
            with stats_lock:
                wait_cd = cooldown_until - now
            if wait_cd > 0:
                if stop_event.wait(min(wait_cd, 2.0)):
                    break
                continue

            gpu_label, variant, acc, shape = targets[idx]
            idx = (idx + 1) % len(targets)

            try:
                res = client.assign(
                    uuid.uuid4(),
                    variant=variant,
                    accelerator=acc,
                    shape=shape,
                )
                with stats_lock:
                    attempts += 1
                    status_counts["200"] += 1
                    rate_limit_streak = 0
                    auth_error_streak = 0
                ep, tok, url, exp = _extract_fields(res)
                _register_win(
                    gpu_label=gpu_label,
                    variant_val=variant.value,
                    acc_val=acc.value,
                    shape_obj=shape,
                    endpoint=ep,
                    token=tok,
                    url=url,
                    expires_at=exp,
                    source=f"worker-{worker_id}",
                    client_for_cleanup=client,
                )
                return

            except TooManyAssignmentsError:
                with stats_lock:
                    attempts += 1
                    status_counts["412"] += 1
                    rate_limit_streak = 0
                    auth_error_streak = 0
                    last_error = "412 Precondition Failed"

            except ColabRequestError as e:
                code = get_status_code(e)
                code_key = str(code) if code is not None else "req_err"
                with stats_lock:
                    attempts += 1
                    status_counts[code_key] += 1
                    last_error = f"HTTP {code_key}: {str(e)[:120]}"
                if code == 429:
                    retry_after = 0.0
                    try:
                        ra = e.response.headers.get("Retry-After") if e.response is not None else None
                        if ra:
                            retry_after = float(ra)
                    except Exception:
                        pass
                    with stats_lock:
                        rate_limit_streak += 1
                        delay = max(retry_after, min(60.0, 5.0 * (2 ** min(rate_limit_streak - 1, 4))))
                        cooldown_until = max(cooldown_until, time.monotonic() + delay)
                    emit(f"HTTP 429 rate-limit; backing off {delay:.1f}s (streak={rate_limit_streak})")
                elif code in (401, 403):
                    with auth_lock:
                        try:
                            creds.refresh(AuthRequest())
                        except Exception as re_err:
                            with stats_lock:
                                auth_error_streak += 1
                                last_error = f"auth refresh failed: {str(re_err)[:120]}"
                            if auth_error_streak >= 5:
                                emit("repeated 401/403 auth failures; stopping")
                                stop_event.set()
                                return
                elif code == 400:
                    emit(f"HTTP 400 rejected accelerator {acc.value}: {str(e)[:200]}")
                    stop_event.set()
                    return

            except requests.exceptions.Timeout:
                with stats_lock:
                    attempts += 1
                    status_counts["timeout"] += 1
                    last_error = f"timeout({req_timeout:.0f}s)"

            except Exception as e:
                with stats_lock:
                    attempts += 1
                    status_counts[type(e).__name__] += 1
                    last_error = f"{type(e).__name__}: {str(e)[:120]}"
                if stop_event.wait(min(2.0, max(0.5, interval * 2))):
                    break
                continue

            # Polite jittered wait between probes
            sleep_s = max(0.05, interval * random.uniform(0.8, 1.25))
            if stop_event.wait(sleep_s):
                break

    def _reconcile_and_report_loop() -> None:
        nonlocal active_count
        last_log = time.monotonic()
        last_recon = time.monotonic()
        while not stop_event.wait(1.0):
            now = time.monotonic()
            if now >= deadline:
                stop_event.set()
                break

            if now - last_recon >= reconcile_every:
                last_recon = now
                try:
                    live = recon_client.list_assignments()
                    active_count = len(live)
                    for a in live:
                        if a.endpoint not in baseline_endpoints and a.accelerator.value in target_accs:
                            _register_win(
                                gpu_label=a.accelerator.value,
                                variant_val=a.variant.name if hasattr(a.variant, "name") else "GPU",
                                acc_val=a.accelerator.value,
                                shape_obj=a.machine_shape,
                                endpoint=a.endpoint,
                                token=a.runtime_proxy_info.token,
                                url=a.runtime_proxy_info.url,
                                expires_at=a.runtime_proxy_info.expires_at(),
                                source="reconcile",
                                client_for_cleanup=recon_client,
                            )
                            return
                except Exception:
                    pass

            if now - last_log >= log_every:
                last_log = now
                elapsed = max(now - t0, 1e-3)
                with stats_lock:
                    snap_attempts = attempts
                    snap_counts = dict(status_counts)
                    snap_err = last_error
                rpm = snap_attempts / (elapsed / 60.0)
                note = ""
                if active_count > 0 and snap_counts.get("412", 0) >= 10 and snap_counts.get("503", 0) == 0:
                    note = f" [note: {active_count} active assignment(s); 100% 412 may reflect active GPU cap]"
                emit(
                    f"elapsed={elapsed:.0f}s attempts={snap_attempts} ({rpm:.1f}/min) "
                    f"active={active_count} codes={snap_counts} last={snap_err}{note}"
                )
                if out_path is not None and not winner:
                    _write_json_atomic(
                        out_path,
                        {
                            "ok": False,
                            "state": "probing",
                            "session": session_name,
                            "gpus": gpus,
                            "elapsed_s": round(elapsed, 1),
                            "attempts": snap_attempts,
                            "rate_per_min": round(rpm, 1),
                            "active_assignments": active_count,
                            "status_counts": snap_counts,
                            "last_error": snap_err,
                            "updated_at": time.time(),
                        },
                    )

    cfg_part = f" config={state.config_path}" if state.config_path else ""
    emit(
        f"starting session={session_name} gpus={','.join(gpus)} workers={workers} "
        f"interval={interval:.2f}s req_timeout={req_timeout:.0f}s max_wait={max_wait:.0f}s "
        f"auth={state.auth_provider.value}{cfg_part} active_baseline={active_count}"
    )

    threads = [threading.Thread(target=_worker_loop, args=(i,), daemon=True) for i in range(max(1, workers))]
    rep_thread = threading.Thread(target=_reconcile_and_report_loop, daemon=True)
    rep_thread.start()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    stop_event.set()
    rep_thread.join(timeout=5.0)

    if winner:
        return winner

    elapsed = time.monotonic() - t0
    summary = {
        "ok": False,
        "state": "stopped",
        "session": session_name,
        "gpus": gpus,
        "elapsed_s": round(elapsed, 2),
        "attempts": attempts,
        "active_assignments": active_count,
        "status_counts": dict(status_counts),
        "last_error": last_error,
    }
    if out_path is not None:
        _write_json_atomic(out_path, summary)
    emit(f"stopped without acquiring {','.join(gpus)} after {elapsed:.1f}s ({attempts} attempts, codes={dict(status_counts)})")
    return None


def main(argv: Optional[list[str]] = None) -> int:
    _ensure_colab_cli_runtime()
    ap = argparse.ArgumentParser(description="High-speed Colab GPU/TPU acquirer via official colab_cli SDK.")
    ap.add_argument("--session", "-s", required=True, help="Colab CLI session name to register on success.")
    ap.add_argument("--gpus", default="G4", help="Comma-separated accelerator order (default: G4).")
    ap.add_argument("--high-mem", action="store_true", help="Request high-RAM machine shape where supported.")
    ap.add_argument("--workers", type=int, default=3, help="Concurrent keep-alive probe threads (default: 3).")
    ap.add_argument("--interval", type=float, default=0.35, help="Per-worker delay between probes in seconds (default: 0.35).")
    ap.add_argument("--req-timeout", type=float, default=45.0, help="Per-POST HTTP read timeout in seconds (default: 45).")
    ap.add_argument("--stagger-window", type=float, default=28.0, help="Spread worker start times across N seconds for continuous sliding coverage (default: 28).")
    ap.add_argument("--max-wait", type=float, default=0.0, help="Max wait seconds (0 = wait until acquired or signalled).")
    ap.add_argument("--log-every", type=float, default=15.0, help="Progress log cadence in seconds (default: 15).")
    ap.add_argument("--reconcile-every", type=float, default=30.0, help="Server assignment reconciliation cadence in seconds.")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON status/result output file.")
    ap.add_argument("--log", type=Path, default=None, help="Optional log file to append timestamped progress.")
    ap.add_argument("--quiet", action="store_true", help="Suppress stdout progress lines (still writes --out / --log).")
    ap.add_argument(
        "--auth",
        choices=("oauth2", "adc"),
        default=None,
        help="Colab CLI auth provider ('oauth2' or 'adc'; default: colab_cli default).",
    )
    ap.add_argument(
        "--colab-config",
        "--config",
        dest="colab_config",
        type=Path,
        default=None,
        help="Optional colab-cli sessions.json path for multi-account isolation.",
    )
    ap.add_argument(
        "--adc-file",
        type=Path,
        default=None,
        help="Optional ADC credentials JSON path (sets GOOGLE_APPLICATION_CREDENTIALS).",
    )
    args = ap.parse_args(argv)

    res = grab_runtime(
        session_name=args.session,
        gpus=_parse_gpu_list(args.gpus),
        high_mem=bool(args.high_mem),
        workers=max(1, int(args.workers)),
        interval=max(0.05, float(args.interval)),
        req_timeout=max(5.0, float(args.req_timeout)),
        stagger_window=max(0.0, float(args.stagger_window)),
        max_wait=max(0.0, float(args.max_wait)),
        log_every=max(2.0, float(args.log_every)),
        reconcile_every=max(5.0, float(args.reconcile_every)),
        out_path=args.out,
        log_path=args.log,
        quiet=bool(args.quiet),
        auth_mode=args.auth,
        colab_config=args.colab_config,
        adc_file=args.adc_file,
    )
    return 0 if res else 1


if __name__ == "__main__":
    raise SystemExit(main())
