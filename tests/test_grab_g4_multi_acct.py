"""Unit tests for multi-account CLI flags and State/ADC wiring in monitoring.grab_g4."""
from __future__ import annotations

import enum
import os
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from monitoring import grab_g4


def test_main_cli_defaults_and_multi_account_flags(monkeypatch):
    calls: list[dict] = []

    monkeypatch.setattr(grab_g4, "_ensure_colab_cli_runtime", lambda: None)
    monkeypatch.setattr(
        grab_g4,
        "grab_runtime",
        lambda **kw: calls.append(kw) or {"ok": True},
    )

    rc_default = grab_g4.main(["--session", "acct1-g4"])
    assert rc_default == 0
    assert calls[-1]["auth_mode"] is None
    assert calls[-1]["colab_config"] is None
    assert calls[-1]["adc_file"] is None

    rc_multi = grab_g4.main(
        [
            "--session",
            "acct2-g4",
            "--auth",
            "adc",
            "--colab-config",
            "~/alt/sessions.json",
            "--adc-file",
            "~/alt/adc.json",
        ]
    )
    assert rc_multi == 0
    assert calls[-1]["auth_mode"] == "adc"
    assert calls[-1]["colab_config"] == Path("~/alt/sessions.json")
    assert calls[-1]["adc_file"] == Path("~/alt/adc.json")

    rc_alias = grab_g4.main(
        ["--session", "acct2-g4", "--config", "/tmp/custom-sessions.json"]
    )
    assert rc_alias == 0
    assert calls[-1]["colab_config"] == Path("/tmp/custom-sessions.json")

    with pytest.raises(SystemExit) as exc:
        grab_g4.main(["--session", "bad", "--auth", "invalid"])
    assert exc.value.code == 2


def _install_fake_colab_stack(monkeypatch, *, win_endpoint: str = "ep-1"):
    """Stub requests, google.auth, and colab_cli in sys.modules for offline unit tests."""
    events: dict[str, object] = {}

    class AuthProvider(str, enum.Enum):
        OAUTH2 = "oauth2"
        ADC = "adc"

    class FakeState:
        def __init__(self):
            self.client_oauth_config = "~/.colab-cli-oauth-config.json"
            self.config_path = None
            self.auth_provider = AuthProvider.OAUTH2
            self.added = []
            self.logged = []
            self.store = SimpleNamespace(add=lambda s: self.added.append(s))
            self.history = SimpleNamespace(
                log_event=lambda name, ev, data: self.logged.append((name, ev, data))
            )
            events["state"] = self

    def fake_get_credentials(config_path=None, provider=AuthProvider.OAUTH2):
        events["get_credentials_args"] = (config_path, provider)
        events["adc_env_at_get_credentials"] = os.environ.get(
            "GOOGLE_APPLICATION_CREDENTIALS"
        )
        return SimpleNamespace(credentials=object())

    class FakeVariant(enum.Enum):
        DEFAULT = "DEFAULT"
        GPU = "GPU"
        TPU = "TPU"

    class FakeAccelerator(enum.Enum):
        NONE = "NONE"
        G4 = "G4"

    class FakeShape(enum.Enum):
        STANDARD = 1
        HIGH_RAM = 2

    class FakePostAssignmentResponse:
        def __init__(self, endpoint: str):
            self.endpoint = endpoint
            self.runtime_proxy_info = SimpleNamespace(
                token="tok-123",
                url="https://example.invalid/proxy",
                expires_at=lambda: datetime(2030, 1, 1, tzinfo=timezone.utc),
            )

    class FakeClient:
        def __init__(self, prod, sess):
            self.prod = prod
            self.sess = sess

        def list_assignments(self):
            return []

        def assign(self, _uid, *, variant, accelerator, shape):
            return FakePostAssignmentResponse(win_endpoint)

        def unassign(self, _endpoint):
            return None

    class FakeSessionState:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

    # Stub requests + adapters + exceptions
    req_mod = types.ModuleType("requests")
    req_mod.exceptions = SimpleNamespace(Timeout=TimeoutError)
    req_adapters_mod = types.ModuleType("requests.adapters")
    req_adapters_mod.HTTPAdapter = lambda **kw: object()

    # Stub google.auth.transport.requests
    google_mod = types.ModuleType("google")
    google_auth_mod = types.ModuleType("google.auth")
    google_auth_tr_mod = types.ModuleType("google.auth.transport")
    google_auth_tr_req_mod = types.ModuleType("google.auth.transport.requests")

    class FakeAuthorizedSession:
        def __init__(self, creds):
            self.creds = creds

        def mount(self, _prefix, _adapter):
            return None

    google_auth_tr_req_mod.AuthorizedSession = FakeAuthorizedSession
    google_auth_tr_req_mod.Request = object

    # Stub colab_cli.*
    colab_cli_mod = types.ModuleType("colab_cli")
    colab_auth_mod = types.ModuleType("colab_cli.auth")
    colab_auth_mod.AuthProvider = AuthProvider
    colab_auth_mod.get_credentials = fake_get_credentials

    colab_client_mod = types.ModuleType("colab_cli.client")
    colab_client_mod.Accelerator = FakeAccelerator
    colab_client_mod.Variant = FakeVariant
    colab_client_mod.resolve_assign_shape = lambda acc, high_mem=False: (
        FakeShape.HIGH_RAM if high_mem else FakeShape.STANDARD
    )
    colab_client_mod.Client = FakeClient
    colab_client_mod.ColabRequestError = RuntimeError
    colab_client_mod.PostAssignmentResponse = FakePostAssignmentResponse
    colab_client_mod.Prod = lambda: object()
    colab_client_mod.Shape = FakeShape
    colab_client_mod.TooManyAssignmentsError = type(
        "TooManyAssignmentsError", (Exception,), {}
    )

    colab_common_mod = types.ModuleType("colab_cli.common")
    colab_common_mod.State = FakeState

    colab_state_mod = types.ModuleType("colab_cli.state")
    colab_state_mod.SessionState = FakeSessionState

    colab_utils_mod = types.ModuleType("colab_cli.utils")
    colab_utils_mod.get_status_code = lambda e: None

    modules = {
        "requests": req_mod,
        "requests.adapters": req_adapters_mod,
        "google": google_mod,
        "google.auth": google_auth_mod,
        "google.auth.transport": google_auth_tr_mod,
        "google.auth.transport.requests": google_auth_tr_req_mod,
        "colab_cli": colab_cli_mod,
        "colab_cli.auth": colab_auth_mod,
        "colab_cli.client": colab_client_mod,
        "colab_cli.common": colab_common_mod,
        "colab_cli.state": colab_state_mod,
        "colab_cli.utils": colab_utils_mod,
    }
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setattr(grab_g4, "_apply_macos_proxy_env", lambda: {})
    return events, AuthProvider


def test_grab_runtime_default_preserves_oauth2_and_default_config(tmp_path, monkeypatch):
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    events, AuthProvider = _install_fake_colab_stack(monkeypatch, win_endpoint="ep-default")
    log_path = tmp_path / "grab_default.log"

    res = grab_g4.grab_runtime(
        session_name="s-default",
        gpus=["G4"],
        workers=1,
        max_wait=5.0,
        log_path=log_path,
        quiet=True,
    )

    assert res is not None and res["endpoint"] == "ep-default"
    state = events["state"]
    assert state.auth_provider is AuthProvider.OAUTH2
    assert state.config_path is None
    assert events["get_credentials_args"] == (
        "~/.colab-cli-oauth-config.json",
        AuthProvider.OAUTH2,
    )
    assert events["adc_env_at_get_credentials"] is None
    log_text = log_path.read_text(encoding="utf-8")
    assert "auth=oauth2" in log_text
    assert "config=" not in log_text


def test_grab_runtime_multi_account_wires_adc_and_config(tmp_path, monkeypatch):
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    events, AuthProvider = _install_fake_colab_stack(monkeypatch, win_endpoint="ep-acct2")
    cfg_path = tmp_path / "acct2" / "sessions.json"
    adc_path = tmp_path / "acct2" / "adc.json"
    log_path = tmp_path / "grab_acct2.log"

    res = grab_g4.grab_runtime(
        session_name="s-acct2",
        gpus=["G4"],
        workers=1,
        max_wait=5.0,
        log_path=log_path,
        quiet=True,
        auth_mode="adc",
        colab_config=cfg_path,
        adc_file=adc_path,
    )

    assert res is not None and res["endpoint"] == "ep-acct2"
    state = events["state"]
    assert state.auth_provider is AuthProvider.ADC
    assert state.config_path == str(cfg_path)
    assert events["get_credentials_args"] == (
        "~/.colab-cli-oauth-config.json",
        AuthProvider.ADC,
    )
    assert events["adc_env_at_get_credentials"] == str(adc_path)
    assert os.environ["GOOGLE_APPLICATION_CREDENTIALS"] == str(adc_path)
    assert len(state.added) == 1
    assert state.added[0].name == "s-acct2"
    log_text = log_path.read_text(encoding="utf-8")
    assert f"auth=adc config={cfg_path}" in log_text
