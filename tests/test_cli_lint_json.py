"""`pixlang lint --format json` is the machine-readable output editors read."""
import json

import pytest

from pixlang import cli


@pytest.fixture
def run_lint(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def run(source, *extra):
        path = tmp_path / "p.pxl"
        path.write_text(source)
        with pytest.raises(SystemExit) as exit_info:
            cli.main(["lint", str(path), "--format", "json", *extra])
        return exit_info.value.code, capsys.readouterr()

    return run


def test_clean_file_prints_an_empty_list_and_exits_zero(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "p.pxl"
    path.write_text('LOAD "in.png"\nSAVE "out.png"\n')
    cli.main(["lint", str(path), "--format", "json"])
    doc = json.loads(capsys.readouterr().out)
    assert doc == {"file": str(path), "diagnostics": []}


def test_diagnostics_carry_position_severity_and_code(run_lint):
    code, captured = run_lint('LOAD "in.png"\nRESIZE $w $h\n')
    assert code == 1
    doc = json.loads(captured.out)
    issue = next(d for d in doc["diagnostics"] if "'$w'" in d["message"])
    assert issue["code"] == "PX005"
    assert issue["line"] == 2
    assert issue["severity"] == "error"
    assert set(issue) == {"code", "severity", "message", "line", "col", "file"}


def test_syntax_error_is_a_parse_diagnostic_not_a_stderr_message(run_lint):
    code, captured = run_lint('LOAD "in.png"\nIF\n')
    assert code == 1
    doc = json.loads(captured.out)
    assert [d["code"] for d in doc["diagnostics"]] == ["PARSE"]
    assert doc["diagnostics"][0]["severity"] == "error"
    assert doc["diagnostics"][0]["line"] >= 1


def test_warnings_alone_do_not_fail(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "p.pxl"
    path.write_text('LOAD "in.png"\nBLUR 3\n')
    cli.main(["lint", str(path), "--format", "json"])
    doc = json.loads(capsys.readouterr().out)
    assert [d["severity"] for d in doc["diagnostics"]] == ["warning"]


def test_missing_file_still_exits_two_without_json(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["lint", "nope.pxl", "--format", "json"])
    assert exit_info.value.code == 2
    assert capsys.readouterr().out == ""


def test_default_output_is_unchanged(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "p.pxl"
    path.write_text('LOAD "in.png"\nSAVE "out.png"\n')
    cli.main(["lint", str(path)])
    assert "No issues found" in capsys.readouterr().out
