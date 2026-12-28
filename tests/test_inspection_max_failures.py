"""--max-failures stops a run early and never lets the partial result pass for a full one."""
import json

import pytest
from inspection_data import BAR_PIPELINE, LENIENT_PIPELINE, make_bars, write_pipeline

from pixlang import cli
from pixlang.testing import DatasetError, run_dataset


@pytest.fixture
def bars(tmp_path):
    return make_bars(tmp_path / "bars")


@pytest.fixture
def lenient(tmp_path):
    return write_pipeline(tmp_path, LENIENT_PIPELINE)


def invoke(*argv):
    try:
        cli.main(["test", *map(str, argv)])
    except SystemExit as exc:
        return exc.code or 0
    return 0


def test_run_stops_after_n_mismatches_and_counts_the_images_left(bars, lenient):
    result = run_dataset(lenient, bars, max_failures=2)
    assert [i.sample.label for i in result.images][-2:] == ["fail/bar_00_w48.png",
                                                            "fail/bar_01_w52.png"]
    assert len(result.images) == 7 and result.not_run == 2
    assert not result.complete and not result.ok
    assert result.summary["not_run"] == 2 and result.exit_code == 1


def test_without_the_option_every_image_runs(bars, lenient):
    result = run_dataset(lenient, bars)
    assert len(result.images) == 9 and result.not_run == 0 and result.complete


def test_a_limit_that_is_not_reached_changes_nothing(bars):
    result = run_dataset(BAR_PIPELINE, bars, max_failures=1)
    assert result.ok and result.complete and len(result.images) == 9


def test_the_last_image_failing_still_counts_as_a_complete_run(bars, lenient):
    result = run_dataset(lenient, bars, max_failures=4)
    assert result.complete and result.not_run == 0 and len(result.images) == 9


def test_an_error_counts_as_a_failure_and_keeps_exit_code_two(tmp_path, bars):
    pipeline = write_pipeline(tmp_path, "LOAD $input\nASSERT $nope > 1\n")
    result = run_dataset(pipeline, bars, max_failures=1)
    assert len(result.images) == 1 and result.not_run == 8 and result.exit_code == 2


@pytest.mark.parametrize("value", [0, -1])
def test_a_limit_below_one_is_refused(bars, value):
    with pytest.raises(DatasetError, match="--max-failures"):
        run_dataset(BAR_PIPELINE, bars, max_failures=value)


def test_cli_marks_the_run_incomplete_on_stdout(bars, lenient, capsys):
    assert invoke(lenient, "--dataset", bars, "--max-failures", "2") == 1
    out = capsys.readouterr().out
    assert "INCOMPLETE: stopped after 2 mismatches, 2 of 9 images not run" in out
    assert "7 images:" in out and "FAILED" in out


def test_reports_carry_the_incomplete_state(tmp_path, bars, lenient, capsys):
    report = tmp_path / "out" / "r.json"
    text = tmp_path / "out" / "r.txt"
    csv_path = tmp_path / "out" / "r.csv"
    assert invoke(lenient, "--dataset", bars, "--max-failures", "2", "--report", report,
                  "--report", text, "--report", csv_path) == 1
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["summary"]["not_run"] == 2 and data["summary"]["complete"] is False
    assert len(data["images"]) == 7
    assert "INCOMPLETE" in text.read_text(encoding="utf-8")


def test_a_complete_run_says_so_in_json(bars, tmp_path, capsys):
    report = tmp_path / "r.json"
    assert invoke(BAR_PIPELINE, "--dataset", bars, "--report", report) == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["summary"]["complete"] is True and data["summary"]["not_run"] == 0


def test_cli_rejects_a_limit_below_one(bars, capsys):
    assert invoke(BAR_PIPELINE, "--dataset", bars, "--max-failures", "0") == 2
    assert "--max-failures" in capsys.readouterr().err


def test_the_csv_report_marks_every_row_of_a_cut_short_run(tmp_path, bars, lenient):
    import csv
    report = tmp_path / "r.csv"
    assert invoke(lenient, "--dataset", bars, "--max-failures", 2, "--report", report) == 1
    rows = list(csv.DictReader(report.read_text(encoding="utf-8").splitlines()))
    assert len(rows) == 7 and {row["complete"] for row in rows} == {"false"}


def test_the_csv_report_of_a_full_run_says_complete(tmp_path, bars):
    import csv
    report = tmp_path / "r.csv"
    assert invoke(BAR_PIPELINE, "--dataset", bars, "--report", report) == 0
    rows = list(csv.DictReader(report.read_text(encoding="utf-8").splitlines()))
    assert {row["complete"] for row in rows} == {"true"}
