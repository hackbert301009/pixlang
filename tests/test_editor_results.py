"""The editor serves measurements, checks and the verdict with a run."""
from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

pytest.importorskip("flask")

from pixlang.editor.server import create_app  # noqa: E402

TOKEN = "results-token"

INSPECT = ('LOAD "in.png"\nMEASURE w width px\nCHECK $w == 30 "width $w"\n'
           'CHECK 5 <= $w <= 25 "width $w:.1f out of range"\n')


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    (root / "lib").mkdir(parents=True)
    cv2.imwrite(str(root / "in.png"), np.full((20, 30, 3), 90, np.uint8))
    (root / "lib" / "gauge.pxl").write_text(
        "EXPORT FUNC gauge(v)\n  MEASURE reading $v mm\n  RETURN $v\nENDFUNC\n")
    return root


@pytest.fixture
def client(ws):
    app = create_app(ws, token=TOKEN, run_timeout=10.0)
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.environ_base["HTTP_X_PIXLANG_TOKEN"] = TOKEN
        yield c
    app.config["PIXLANG_DEBUG"].stop_all()


def run(client, code, **body):
    return client.post("/api/run", json={"code": code, **body}).get_json()


def test_run_payload_carries_results_checks_and_verdict(client):
    payload = run(client, INSPECT)
    assert payload["verdict"] == "FAIL"
    assert payload["results"] == [
        {"name": "w", "value": 30, "unit": "px", "line": 2, "file": None}]
    first, second = payload["checks"]
    assert first["passed"] and first["message"] is None and first["line"] == 3
    assert not second["passed"] and second["message"] == "width 30.0 out of range"
    assert second["operands"] == [5, 30, 25]


def test_passing_run_reports_pass(client):
    payload = run(client, 'LOAD "in.png"\nCHECK width == 30')
    assert payload["verdict"] == "PASS" and payload["ok"] is True


def test_failed_assert_is_a_fail_with_the_assert_as_a_check(client):
    payload = run(client, 'LOAD "in.png"\nASSERT width == 99 "wrong width"')
    assert payload["verdict"] == "FAIL"
    assert payload["checks"][0]["message"] == "wrong width"
    assert payload["error"] is not None


def test_runtime_error_is_error_and_keeps_earlier_results(client):
    payload = run(client, 'LOAD "in.png"\nMEASURE w width\nSET x ($nope + 1)')
    assert payload["verdict"] == "ERROR"
    assert [r["name"] for r in payload["results"]] == ["w"]


def test_syntax_error_is_error_with_no_results(client):
    payload = run(client, "MEASURE")
    assert payload["verdict"] == "ERROR"
    assert payload["results"] == [] and payload["checks"] == []


def test_results_from_an_imported_module_name_a_workspace_relative_file(client, ws):
    code = 'IMPORT "lib/gauge.pxl" AS g\nSET r g.gauge(4)\n'
    payload = run(client, code, path="main.pxl")
    (measure,) = payload["results"]
    assert measure["file"] == "lib/gauge.pxl" and measure["line"] == 2
    assert str(ws) not in str(payload["results"])


def test_debugger_final_payload_has_the_verdict(client):
    r = client.post("/api/debug/start", json={"code": INSPECT})
    snap = r.get_json()
    client.post(f"/api/debug/{snap['session_id']}/control", json={"action": "continue"})
    deadline = time.monotonic() + 8
    while snap["state"] not in ("finished", "error") and time.monotonic() < deadline:
        snap = client.get(f"/api/debug/{snap['session_id']}/state"
                          f"?wait={snap['seq']}&timeout=1").get_json()
    result = snap["result"]
    assert result["verdict"] == "FAIL"
    assert [c["passed"] for c in result["checks"]] == [True, False]
    assert result["results"][0]["name"] == "w"


def test_flow_tree_labels_the_result_statements(client):
    tree = client.post("/api/parse", json={"code": INSPECT + 'VERDICT FAIL "no"\n'}).get_json()["tree"]
    labels = [(n["name"], n["type"], n["args"]) for n in tree if n["name"] != "LOAD"]
    assert labels == [
        ("MEASURE", "measure", "w = width px"),
        ("CHECK", "check", "$w == 30"),
        ("CHECK", "check", "5 <= $w <= 25"),
        ("VERDICT", "verdict", 'FAIL "no"'),
    ]
