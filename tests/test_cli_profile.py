"""`pixlang run --profile`: the table on the console and the profile section of the reports."""
import json

import cv2
import numpy as np
import pytest

from pixlang import cli

SOURCE = 'LOAD "in.png"\nREPEAT 2\nBLUR 3\nEND\nGRAYSCALE\nCHECK width == 30\n'


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    cv2.imwrite(str(tmp_path / "in.png"), np.full((20, 30, 3), 90, np.uint8))
    (tmp_path / "p.pxl").write_text(SOURCE)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run_cli(*argv):
    try:
        cli.main(["run", "p.pxl", *argv])
    except SystemExit as exit_info:
        return exit_info.code
    return 0


def test_profile_prints_a_row_per_line_with_the_slowest_lines(workdir, capsys):
    assert run_cli("--profile") == 0
    out = capsys.readouterr().out
    table = out[out.index("Profile"):]
    assert [row.split()[2] for row in table.splitlines()[2:5]] == ["LOAD", "BLUR", "GRAYSCALE"]
    assert "BLUR" in table and "calls" in table and "slowest: line" in table
    assert "total " in table and "in 4 commands" in table


def test_without_profile_nothing_is_printed_or_written(workdir, capsys):
    assert run_cli("--report", "r.json") == 0
    assert "Profile" not in capsys.readouterr().out
    assert "profile" not in json.loads((workdir / "r.json").read_text(encoding="utf-8"))


def test_a_json_report_gets_the_profile_only_when_asked(workdir):
    assert run_cli("--profile", "--report", "r.json") == 0
    data = json.loads((workdir / "r.json").read_text(encoding="utf-8"))
    rows = data["profile"]["lines"]
    assert [(r["line"], r["command"], r["calls"]) for r in rows] == [
        (1, "LOAD", 1), (3, "BLUR", 2), (5, "GRAYSCALE", 1)]
    assert rows[0]["shape"] == [20, 30, 3] and rows[0]["file"] is None
    assert data["profile"]["commands"] == 4 and len(data["profile"]["slowest"]) == 3


def test_the_text_report_gets_the_table(workdir):
    assert run_cli("--profile", "--report", "r.txt") == 0
    assert "slowest: line" in (workdir / "r.txt").read_text(encoding="utf-8")


def test_the_csv_report_is_unchanged(workdir):
    assert run_cli("--report", "plain.csv") == 0
    assert run_cli("--profile", "--report", "profiled.csv") == 0
    assert (workdir / "plain.csv").read_bytes() == (workdir / "profiled.csv").read_bytes()


def test_a_failed_run_still_shows_what_ran_so_far(workdir, capsys):
    (workdir / "p.pxl").write_text('LOAD "in.png"\nBLUR 3\nLOAD "missing.png"\n')
    assert run_cli("--profile") == 2
    out = capsys.readouterr().out
    assert "BLUR" in out[out.index("Profile"):]


def test_a_batch_pipeline_is_refused(workdir, capsys):
    (workdir / "p.pxl").write_text('LOAD_GLOB "*.png"\nBLUR 3\n')
    assert run_cli("--profile") == 2
    assert "--profile" in capsys.readouterr().err
