"""Cross-platform zero-dependency Web Studio HTTP server for Hflash (`macOS` / `Windows` / `Linux`).

Uses only Python's standard library (`http.server.ThreadingHTTPServer`) to serve the pre-built
static Tier0 frontend bundle alongside the strict RFC-8259 JSON simulation API.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import socket
import sys
import threading
import traceback
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.parse import urlparse

from hflash.bench.scale import dumps_strict
from hflash.studio.catalog import build_catalog_payload
from hflash.studio.session import SessionManager, run_arena, run_conformance

STATIC_DIR: Path = Path(__file__).resolve().parent / "static"

_EXTRA_MIME: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
}


class StudioState:
    """Shared server state holding the cached catalog and active simulation sessions."""

    def __init__(self, *, static_dir: Optional[Path] = None, max_sessions: int = 16) -> None:
        self.static_dir = Path(static_dir) if static_dir is not None else STATIC_DIR
        self.sessions = SessionManager(max_sessions=max_sessions)
        self._catalog_lock = threading.Lock()
        self._catalog_bytes: Optional[bytes] = None

    def catalog_json_bytes(self) -> bytes:
        with self._catalog_lock:
            if self._catalog_bytes is None:
                self._catalog_bytes = dumps_strict(build_catalog_payload()).encode("utf-8")
            return self._catalog_bytes


class StudioHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server configured for crisp cross-platform restartability."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], handler_cls: type[BaseHTTPRequestHandler], state: StudioState) -> None:
        self.studio_state = state
        super().__init__(server_address, handler_cls)


def _make_handler(cors_dev: bool = False) -> type[BaseHTTPRequestHandler]:
    class StudioHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep terminal quiet except startup banner and real errors
            return

        def _send_headers(self, status: int, content_type: str, length: int, extra: Optional[dict[str, str]] = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            if cors_dev:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
            if extra:
                for k, v in extra.items():
                    self.send_header(k, v)
            self.end_headers()

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            raw = payload if isinstance(payload, (bytes, bytearray)) else dumps_strict(payload).encode("utf-8")
            self._send_headers(int(status), "application/json; charset=utf-8", len(raw))
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            cl_str = self.headers.get("Content-Length", "0")
            try:
                length = int(cl_str)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header") from exc
            if length <= 0:
                return {}
            if length > 4 * 1024 * 1024:
                raise ValueError("Request payload too large (> 4 MB)")
            body = self.rfile.read(length)
            data = json.loads(body.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Expected JSON object body")
            return data

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._send_headers(int(HTTPStatus.NO_CONTENT), "text/plain; charset=utf-8", 0)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            state: StudioState = self.server.studio_state  # type: ignore[attr-defined]

            try:
                if path == "/api/health":
                    from hflash import __version__

                    self._send_json({"ok": True, "service": "hflash-studio", "version": __version__})
                    return

                if path == "/api/catalog":
                    self._send_json(state.catalog_json_bytes())
                    return

                if path.startswith("/api/session/"):
                    sid = path[len("/api/session/") :].strip("/")
                    sess = state.sessions.get(sid)
                    self._send_json(sess.snapshot(include_history=True))
                    return

                if path.startswith("/api/"):
                    self._send_json({"error": f"Unknown API endpoint: {path}"}, status=HTTPStatus.NOT_FOUND)
                    return

                self._serve_static(path, state.static_dir)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc), "detail": traceback.format_exc(limit=3)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            state: StudioState = self.server.studio_state  # type: ignore[attr-defined]

            try:
                body = self._read_json_body()

                if path == "/api/session/create":
                    sess = state.sessions.create(
                        target_id=str(body.get("target_id", "FCCU-v1")),
                        seed=int(body.get("seed", 0)),
                        units="normalized" if body.get("units") == "normalized" else "physical",
                        controller_id=str(body.get("controller_id", "static_mpc")),
                        dims=body.get("dims"),
                        horizon=int(body.get("horizon", 360)),
                        unpaired=bool(body.get("unpaired", False)),
                        permute_slots=bool(body.get("permute_slots", False)),
                        include_contrib=bool(body.get("include_contrib", True)),
                    )
                    self._send_json(sess.snapshot(include_history=True))
                    return

                if path == "/api/session/step":
                    sess = state.sessions.get(str(body["session_id"]))
                    out = sess.step_many(
                        n_steps=int(body.get("steps", 1)),
                        controller_id=body.get("controller_id"),
                        manual_action=body.get("manual_action"),
                        manual_u_target=body.get("manual_u_target"),
                    )
                    self._send_json(out)
                    return

                if path == "/api/session/controller":
                    sess = state.sessions.get(str(body["session_id"]))
                    sess.switch_controller(str(body["controller_id"]))
                    self._send_json(sess.snapshot(include_history=False))
                    return

                if path == "/api/session/units":
                    sess = state.sessions.get(str(body["session_id"]))
                    u_mode = "normalized" if body.get("units") == "normalized" else "physical"
                    sess.set_units(u_mode)
                    self._send_json(sess.snapshot(include_history=True))
                    return

                if path == "/api/session/inject_fault":
                    sess = state.sessions.get(str(body["session_id"]))
                    out = sess.inject_fault(
                        kind=str(body["kind"]),
                        slot_idx=int(body.get("slot_idx", 0)),
                        dur=int(body.get("dur", 30)),
                        param=float(body.get("param", 0.0)),
                        flagged=bool(body.get("flagged", True)),
                    )
                    self._send_json(out)
                    return

                if path == "/api/session/clear_faults":
                    sess = state.sessions.get(str(body["session_id"]))
                    self._send_json(sess.clear_faults())
                    return

                if path == "/api/session/nudge":
                    sess = state.sessions.get(str(body["session_id"]))
                    out = sess.nudge_setpoint(
                        cv_slot=int(body.get("cv_slot", 0)),
                        delta_bands=float(body.get("delta_bands", 1.5)),
                    )
                    self._send_json(out)
                    return

                if path == "/api/session/next_window":
                    sess = state.sessions.get(str(body["session_id"]))
                    self._send_json(sess.next_window())
                    return

                if path == "/api/arena/run":
                    res = run_arena(
                        target_id=str(body.get("target_id", "FCCU-v1")),
                        seed=int(body.get("seed", 0)),
                        steps=int(body.get("steps", 160)),
                        units="normalized" if body.get("units") == "normalized" else "physical",
                        unpaired=bool(body.get("unpaired", False)),
                        dims=body.get("dims"),
                        controllers=body.get("controllers", ["hold", "simc_pi", "static_mpc", "adaptive_mpc"]),
                        include_contrib=bool(body.get("include_contrib", True)),
                    )
                    self._send_json(res)
                    return

                if path == "/api/conform":
                    res = run_conformance(steps=int(body.get("steps", 16)))
                    self._send_json(res)
                    return

                self._send_json({"error": f"Unknown API endpoint: {path}"}, status=HTTPStatus.NOT_FOUND)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": str(exc), "detail": traceback.format_exc(limit=4)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def _serve_static(self, req_path: str, static_dir: Path) -> None:
            rel = req_path.lstrip("/") or "index.html"
            root = static_dir.resolve()
            candidate = (root / rel).resolve()
            if root not in candidate.parents and candidate != root:
                self._send_json({"error": "Forbidden path"}, status=HTTPStatus.FORBIDDEN)
                return
            if not candidate.is_file():
                # SPA fallback for client routes
                fallback = root / "index.html"
                if fallback.is_file():
                    candidate = fallback
                else:
                    msg = (
                        "Hflash Studio static bundle not found. "
                        "Build the frontend via `cd studio && npm ci && npm run build`."
                    ).encode("utf-8")
                    self._send_headers(int(HTTPStatus.SERVICE_UNAVAILABLE), "text/plain; charset=utf-8", len(msg))
                    self.wfile.write(msg)
                    return

            data = candidate.read_bytes()
            ext = candidate.suffix.lower()
            ctype = _EXTRA_MIME.get(ext) or mimetypes.guess_type(str(candidate))[0] or "application/octet-stream"
            cache = "public, max-age=31536000, immutable" if "/assets/" in candidate.as_posix() else "no-cache"
            self.send_response(int(HTTPStatus.OK))
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(data)

    return StudioHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 7860,
    *,
    strict_port: bool = False,
    cors_dev: bool = False,
    static_dir: Optional[Path] = None,
) -> StudioHTTPServer:
    """Create and bind a `StudioHTTPServer`, auto-probing nearby ports if `port` is busy."""
    state = StudioState(static_dir=static_dir)
    handler = _make_handler(cors_dev=cors_dev)
    attempts = [int(port)] if (strict_port or int(port) == 0) else list(range(int(port), int(port) + 25))
    last_exc: Optional[OSError] = None
    for p in attempts:
        try:
            return StudioHTTPServer((host, p), handler, state)
        except OSError as exc:
            last_exc = exc
            if strict_port:
                raise
    raise OSError(f"Unable to bind Hflash Studio server on {host}:{port}..{attempts[-1]}") from last_exc


def launch(
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    open_browser: bool = True,
    strict_port: bool = False,
    cors_dev: bool = False,
) -> int:
    """Run the Hflash Studio web server until interrupted (`Ctrl+C`)."""
    srv = create_server(host=host, port=port, strict_port=strict_port, cors_dev=cors_dev)
    actual_host, actual_port = srv.server_address[0], int(srv.server_address[1])
    display_host = "127.0.0.1" if actual_host in ("0.0.0.0", "") else actual_host
    url = f"http://{display_host}:{actual_port}"
    print(f"Hflash Studio running at {url}  (press Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.35, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Hflash Studio.", flush=True)
    finally:
        srv.server_close()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="hflash-studio",
        description="Launch Hflash Studio — cross-platform Web UI for interactive process control & AIOGym-Bench H5.",
    )
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1; use 0.0.0.0 for LAN/SSH)")
    ap.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860; auto-increments if busy)")
    ap.add_argument("--strict-port", action="store_true", help="Fail instead of trying the next free port")
    ap.add_argument("--no-browser", action="store_true", help="Do not open the system web browser automatically")
    ap.add_argument("--cors-dev", action="store_true", help="Enable permissive CORS headers for Vite dev server")
    args = ap.parse_args(argv)
    return launch(
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        strict_port=args.strict_port,
        cors_dev=args.cors_dev,
    )


if __name__ == "__main__":
    raise SystemExit(main())
