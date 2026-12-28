"""`pixlang run` and `batch`: verdict, exit codes, summary and --report files."""
import csv
import json

import cv2
import numpy as np
import pytest

from pixlang import cli

INSPECT = """LOAD "in.png"
MEASURE w width px
CHECK $w == {expected} "width $w, expected {expected}"
CHECK height == 20
SAVE "annotated.png"
"""


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    cv2.imwrite(str(tmp_path / "in.png"), np.full((20, 30, 3), 90, np.uint8))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def invoke(*argv):
    try:
        cli.main(list(argv))
    except SystemExit as exc:
        return exc.code or 0
    return 0


def write(workdir, source, name="p.pxl"):
    (workdir / name).write_text(source)
    return name


def test_passing_run_exits_zero_and_prints_results_without_verbose(workdir, capsys):
    write(workdir, INSPECT.format(expected=30))
    assert invoke("run", "p.pxl") == 0
    out = capsys.readouterr().out
    assert "w  30 px" in out
    assert "Verdict: PASS" in out
    assert "\033[" not in out


def test_rejected_part_exits_one_still_saves_and_names_every_failure(workdir, capsys):
    write(workdir, INSPECT.format(expected=99) + "CHECK $w > 100 \"also bad\"\n")
    assert invoke("run", "p.pxl") == 1
    captured = capsys.readouterr()
    assert (workdir / "annotated.png").exists()
    assert "width 30, expected 99" in captured.out and "also bad" in captured.out
    assert "Verdict: FAIL" in captured.out


def test_failed_assert_exits_one_with_its_message_on_stderr(workdir, capsys):
    write(workdir, 'LOAD "in.png"\nASSERT width == 99 "wrong width"\nMEASURE never 1\n')
    assert invoke("run", "p.pxl") == 1
    captured = capsys.readouterr()
    assert "wrong width" in captured.err and "Traceback" not in captured.err
    assert "Verdict: FAIL" in captured.out and "never" not in captured.out


@pytest.mark.parametrize("source", [
    'LOAD "in.png"\nSET n 1\nSET n ($n / 0)\n',
    'LOAD "missing.png"\n',
    'LOAD "in.png"\nCHECK $nothing > 1\n',
])
def test_runtime_errors_exit_two_with_verdict_error(workdir, capsys, source):
    write(workdir, source)
    assert invoke("run", "p.pxl") == 2
    captured = capsys.readouterr()
    assert "Verdict: ERROR" in captured.out and captured.err.strip()


def test_syntax_error_and_missing_file_and_preflight_exit_two(workdir):
    write(workdir, "@@@\n")
    assert invoke("run", "p.pxl") == 2
    assert invoke("run", "absent.pxl") == 2
    write(workdir, 'LOAD "in.png"\nTRESHOLD 5\n')
    assert invoke("run", "p.pxl") == 2


def test_error_after_a_failed_check_is_still_error(workdir):
    write(workdir, 'CHECK 1 == 2\nSET x ($y + 1)\n')
    assert invoke("run", "p.pxl") == 2


def test_internal_bug_is_an_error_not_a_rejection(workdir, monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise KeyError("internal bug")

    monkeypatch.setattr("pixlang.executor.Executor.run", boom)
    write(workdir, 'LOAD "in.png"\n')
    assert invoke("run", "p.pxl") == 2
    assert "Verdict: ERROR" in capsys.readouterr().out


def test_report_files_are_chosen_by_extension_and_repeatable(workdir):
    write(workdir, INSPECT.format(expected=99))
    assert invoke("run", "p.pxl", "--report", "out/r.json", "--report", "out/r.csv",
                  "--report", "out/r.txt") == 1
    data = json.loads((workdir / "out" / "r.json").read_text(encoding="utf-8"))
    assert data["verdict"] == "FAIL" and data["pipeline"].endswith("p.pxl")
    assert data["results"][0]["name"] == "w" and data["results"][0]["value"] == 30
    assert [c["passed"] for c in data["checks"]] == [False, True]
    with (workdir / "out" / "r.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["input", "verdict", "checks_evaluated", "w", "failed_checks", "error"]
    assert rows[1][1:4] == ["FAIL", "2", "30"]
    assert "Verdict: FAIL" in (workdir / "out" / "r.txt").read_text(encoding="utf-8")


def test_report_is_written_for_an_error_run(workdir):
    write(workdir, 'LOAD "missing.png"\n')
    assert invoke("run", "p.pxl", "--report", "r.json") == 2
    data = json.loads((workdir / "r.json").read_text(encoding="utf-8"))
    assert data["verdict"] == "ERROR" and "missing.png" in data["error"]


def test_report_template_uses_the_pipeline_name(workdir):
    write(workdir, INSPECT.format(expected=30), name="gauge.pxl")
    assert invoke("run", "gauge.pxl", "--report", "{stem}.json") == 0
    assert (workdir / "gauge.json").exists()


def test_unknown_report_format_stops_before_anything_runs(workdir, capsys):
    write(workdir, INSPECT.format(expected=30))
    assert invoke("run", "p.pxl", "--report", "r.xml") == 2
    assert ".json, .csv or .txt" in capsys.readouterr().err
    assert not (workdir / "annotated.png").exists()


def test_unwritable_report_is_an_error(workdir, capsys):
    write(workdir, INSPECT.format(expected=30))
    (workdir / "blocked").write_text("a file, not a directory")
    assert invoke("run", "p.pxl", "--report", "blocked/r.json") == 2
    assert "report" in capsys.readouterr().err.lower()


def test_bad_var_spec_is_a_usage_error_with_exit_two(workdir):
    write(workdir, 'LOAD "in.png"\n')
    assert invoke("run", "p.pxl", "--var", "nokey") == 2


@pytest.fixture
def batch_dir(workdir):
    (workdir / "in").mkdir()
    for name, width in (("a", 4), ("b", 5), ("c", 4)):
        cv2.imwrite(str(workdir / "in" / f"{name}.png"), np.zeros((6, width), np.uint8))
    return workdir


BATCH = """LOAD_GLOB "in/*.png"
MEASURE w width px
CHECK $w == 4 "$stem is $w wide"
SAVE_EACH "out/{stem}.png"
"""


def test_batch_with_all_files_passing_exits_zero(batch_dir, capsys):
    write(batch_dir, BATCH.replace("== 4", ">= 4"))
    assert invoke("batch", "p.pxl") == 0
    assert "3 files: 3 pass, 0 fail, 0 error" in capsys.readouterr().out


def test_batch_runs_every_file_and_saves_rejected_parts(batch_dir, capsys):
    write(batch_dir, BATCH)
    assert invoke("batch", "p.pxl") == 1
    out = capsys.readouterr().out
    assert "3 files: 2 pass, 1 fail, 0 error" in out
    assert sorted(p.name for p in (batch_dir / "out").iterdir()) == ["a.png", "b.png", "c.png"]
    assert out.count("PASS") >= 2 and "FAIL" in out and "[2/3] b.png" in out


def test_batch_error_wins_over_fail_and_never_stops_the_batch(batch_dir, capsys):
    (batch_dir / "in" / "b.png").write_bytes(b"not an image")
    (batch_dir / "in" / "c.png").unlink()
    cv2.imwrite(str(batch_dir / "in" / "d.png"), np.zeros((6, 9), np.uint8))
    write(batch_dir, BATCH)
    assert invoke("batch", "p.pxl") == 2
    assert "3 files: 1 pass, 1 fail, 1 error" in capsys.readouterr().out


def test_batch_csv_aggregates_one_row_per_input(batch_dir):
    write(batch_dir, BATCH)
    invoke("batch", "p.pxl", "--report", "rep.csv")
    with (batch_dir / "rep.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["input", "verdict", "checks_evaluated", "w", "failed_checks", "error"]
    assert [(r[1], r[3]) for r in rows[1:]] == [("PASS", "4"), ("FAIL", "5"), ("PASS", "4")]
    assert rows[2][0].endswith("b.png") and rows[2][4] == "b is 5 wide"


def test_batch_report_templates_write_one_file_per_input(batch_dir):
    write(batch_dir, BATCH)
    invoke("batch", "p.pxl", "--report", "reps/{stem}.json")
    names = sorted(p.name for p in (batch_dir / "reps").iterdir())
    assert names == ["a.json", "b.json", "c.json"]
    assert json.loads((batch_dir / "reps" / "b.json").read_text(encoding="utf-8"))["verdict"] == "FAIL"


def test_batch_json_without_template_lists_every_run(batch_dir):
    write(batch_dir, BATCH)
    invoke("batch", "p.pxl", "--report", "rep.json")
    runs = json.loads((batch_dir / "rep.json").read_text(encoding="utf-8"))
    assert [r["verdict"] for r in runs] == ["PASS", "FAIL", "PASS"]
    assert all(r["input"].endswith(".png") for r in runs)


def test_batch_without_glob_is_a_usage_error_with_exit_two(workdir):
    write(workdir, 'LOAD "in.png"\n')
    assert invoke("batch", "p.pxl") == 2
