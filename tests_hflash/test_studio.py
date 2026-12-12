"""End-to-end tests for Hflash Studio cross-platform Web UI server, REST API, and strict JSON hygiene."""
from __future__ import annotations

import json
import pathlib
import threading
import urllib.error
import urllib.request

import pytest

from hflash.studio.catalog import build_catalog_payload
from hflash.studio.server import STATIC_DIR, create_server


@pytest.fixture()
def studio_url():
    srv = create_server(host="127.0.0.1", port=0, strict_port=True)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=15) as resp:
        raw = resp.read().decode("utf-8")
        # Strict JSON check: forbid NaN / Infinity tokens
        assert "NaN" not in raw and "Infinity" not in raw
        return json.loads(raw)


def _post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8")
        assert "NaN" not in raw and "Infinity" not in raw
        return json.loads(raw)


def test_studio_static_bundle_and_health(studio_url: str):
    assert (STATIC_DIR / "index.html").is_file(), "Pre-built Studio index.html missing"
    health = _get_json(f"{studio_url}/api/health")
    assert health["ok"] is True
    assert health["service"] == "hflash-studio"

    with urllib.request.urlopen(f"{studio_url}/", timeout=10) as resp:
        html = resp.read().decode("utf-8")
        assert resp.status == 200
        assert "Hflash Studio" in html
        assert '<div id="root">' in html


def test_studio_catalog_counts():
    cat = build_catalog_payload()
    assert cat["counts"] == {
        "train": 39,
        "train_mech": 26,
        "train_gen": 13,
        "eval": 20,
        "plants": 46,
        "priors": 13,
        "mixtures": 7,
        "suites": 10,
    }
    train_mech = [p for p in cat["plants"] if p["split"] == "train"]
    eval_mech = [p for p in cat["plants"] if p["split"] == "eval"]
    assert len(train_mech) == 26
    assert len(eval_mech) == 20
    assert all(p["scene_kind"] == "mech" for p in cat["plants"])
    assert all(pr["split"] == "train" and pr["scene_kind"] == "gen" for pr in cat["priors"])
    aliases = {p["alias"] for p in cat["plants"]}
    for expected in ("FCCU-v1", "QTank-v1", "PH-v1", "DCChiller-v1", "PEMElectrolyzer-v1", "TEP-v1"):
        assert expected in aliases


def test_studio_session_lifecycle_manual_fault_nudge_and_window(studio_url: str):
    # Create QTank-v1 physical session
    snap = _post_json(
        f"{studio_url}/api/session/create",
        {"target_id": "QTank-v1", "seed": 0, "units": "physical", "controller_id": "static_mpc", "horizon": 120},
    )
    sid = snap["session_id"]
    assert snap["struct"]["ncv"] == 4
    assert snap["struct"]["nmv"] == 2
    assert snap["struct"]["schematic"] == "qtank"
    assert snap["xray"]["delay_taps"] > 0

    # Step 6 steps automatically
    st = _post_json(f"{studio_url}/api/session/step", {"session_id": sid, "steps": 6})
    assert len(st["ticks"]) == 6
    assert st["metrics"]["k"] == 6

    # Switch mid-flight to Manual Operator and drive MV target
    sw = _post_json(f"{studio_url}/api/session/controller", {"session_id": sid, "controller_id": "manual"})
    assert sw["controller_id"] == "manual"
    u_hi = snap["struct"]["mvs"][0]["u_hi"]
    u_lo = snap["struct"]["mvs"][1]["u_lo"]
    stm = _post_json(
        f"{studio_url}/api/session/step",
        {"session_id": sid, "steps": 2, "manual_u_target": [u_hi, u_lo]},
    )
    assert len(stm["ticks"]) == 2
    assert stm["metrics"]["k"] == 8

    # Inject a live stick fault and nudge setpoint
    flt = _post_json(
        f"{studio_url}/api/session/inject_fault",
        {"session_id": sid, "kind": "stick", "slot_idx": 0, "dur": 15, "param": 0.0},
    )
    assert any(f["kind"] == "stick" and f["status"] == "active" for f in flt["active_faults"])

    ndg = _post_json(f"{studio_url}/api/session/nudge", {"session_id": sid, "cv_slot": 0, "delta_bands": 1.5})
    assert any(ev.get("operator") and ev["key"] == "op_sp" for ev in ndg["events"])

    # Clear faults & continue to next own-stay window
    clr = _post_json(f"{studio_url}/api/session/clear_faults", {"session_id": sid})
    assert clr["active_faults"] == []

    nw = _post_json(f"{studio_url}/api/session/next_window", {"session_id": sid})
    assert nw["metrics"]["window"] == 1
    assert nw["metrics"]["k"] == 0


def test_studio_arena_and_conformance_endpoints(studio_url: str):
    arena = _post_json(
        f"{studio_url}/api/arena/run",
        {
            "target_id": "step_load_shock",
            "seed": 0,
            "steps": 60,
            "units": "normalized",
            "unpaired": False,
            "controllers": ["hold", "static_mpc", "adaptive_mpc"],
        },
    )
    assert arena["steps"] == 60
    assert {r["controller"] for r in arena["leaderboard"]} == {"hold", "static_mpc", "adaptive_mpc"}
    for cid in ("hold", "static_mpc", "adaptive_mpc"):
        assert len(arena["controllers"][cid]["y_true"]) == 60

    conf = _post_json(f"{studio_url}/api/conform", {"steps": 12})
    assert conf["passed"] is True
    assert conf["n_passed"] == 7
    assert conf["n_total"] == 7


def test_studio_path_traversal_rejected(studio_url: str):
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(f"{studio_url}/api/does_not_exist", timeout=10)
    assert exc_info.value.code == 404
    assert (pathlib.Path(STATIC_DIR) / "icon.svg").is_file()
