"""A crash is never reported like a verdict, and never loses the requested reports."""
import json

import pytest

from pixlang import cli
from pixlang.display import short_repr
from pixlang.executor.reports import csv_cell, format_value, json_value

HUGE_LITERAL = "0x" + "F" * 4000       # 16000 bits: the longest literal the parser accepts, still too long to print
HUGE = f"MEASURE n {HUGE_LITERAL}\nCHECK $n > 0\n"


def run_cli(tmp_path, source, *argv):
    pipeline = tmp_path / "p.pxl"
    pipeline.write_text(source)
    try:
        cli.main(["run", str(pipeline), *argv])
    except SystemExit as stop:
        return stop.code
    return 0


def test_huge_integers_have_a_size_text_instead_of_crashing():
    value = 1 << 20000
    assert format_value(value) == "<int, 20001 bits>"
    assert csv_cell(value) == "<int, 20001 bits>"
    assert json_value(value) == "<int, 20001 bits>"
    assert short_repr(value) == "<int, 20001 bits>"
    assert json_value(2 ** 62) == 2 ** 62 and format_value(12345) == "12345"


def test_a_huge_measurement_still_gives_a_verdict_and_reports(tmp_path, capsys):
    code = run_cli(tmp_path, HUGE, "--report", str(tmp_path / "r.json"),
                   "--report", str(tmp_path / "r.csv"))
    assert code in (0, 2)             # a verdict or an error, never a traceback with exit 1
    out = capsys.readouterr()
    assert "Traceback" not in out.out + out.err
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["verdict"] in ("PASS", "ERROR")
    assert (tmp_path / "r.csv").exists()


def test_an_unexpected_exception_exits_2_not_1(tmp_path, monkeypatch, capsys):
    def explode(*args, **kwargs):
        raise ValueError("boom from a bug")
    monkeypatch.setattr("pixlang.executor.reports.format_summary", explode)
    assert run_cli(tmp_path, "SET a 1\nCHECK $a == 1\n") == 2
    assert "Unexpected ValueError: boom from a bug" in capsys.readouterr().err


def test_a_python_error_inside_a_command_is_an_error_verdict_with_a_report(tmp_path, monkeypatch):
    from pixlang.commands import registry

    def broken(image, _ctx=None):
        raise ZeroDivisionError("division in a plugin")
    monkeypatch.setitem(registry._commands, "BROKEN", registry.get_info("GRAYSCALE").__class__(
        name="BROKEN", fn=broken, source="test", accepts_ctx=True))
    code = run_cli(tmp_path, "BROKEN\n", "--report", str(tmp_path / "r.json"))
    assert code == 2
    doc = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert doc["verdict"] == "ERROR" and "division in a plugin" in doc["error"]


def test_the_editor_returns_a_structured_error_when_the_payload_cannot_be_built(tmp_path, monkeypatch):
    pytest.importorskip("flask")
    from pixlang.editor import server
    from pixlang.editor.server import create_app

    def explode(**kwargs):
        raise ValueError("cannot encode")
    monkeypatch.setattr(server, "build_run_payload", explode)
    app = create_app(tmp_path, token="t")
    with app.test_client() as client:
        client.environ_base["HTTP_X_PIXLANG_TOKEN"] = "t"
        response = client.post("/api/run", json={"code": "SET a 1\n"})
        assert response.status_code == 200
        body = response.get_json()
        assert body["ok"] is False and "cannot encode" in body["error"]
        assert body["error_info"]["kind"] == "runtime" and body["verdict"] == "ERROR"


def test_the_editor_survives_a_huge_integer_measurement(tmp_path):
    pytest.importorskip("flask")
    from pixlang.editor.server import create_app
    app = create_app(tmp_path, token="t")
    with app.test_client() as client:
        client.environ_base["HTTP_X_PIXLANG_TOKEN"] = "t"
        response = client.post("/api/run", json={"code": HUGE})
        assert response.status_code == 200
        assert response.get_json()["verdict"] in ("PASS", "ERROR")


def test_the_debugger_shows_a_huge_integer_variable(tmp_path):
    pytest.importorskip("flask")
    from pixlang.editor.server import create_app
    app = create_app(tmp_path, token="t")
    with app.test_client() as client:
        client.environ_base["HTTP_X_PIXLANG_TOKEN"] = "t"
        response = client.post("/api/debug/start", json={
            "code": f"SET n {HUGE_LITERAL}\nSET m 1\n", "breakpoints": [2]})
        assert response.status_code == 200
        assert "<int, 16000 bits>" in response.get_data(as_text=True)
        client.post("/api/debug/stop", json={})
