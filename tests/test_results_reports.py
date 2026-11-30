"""Report rendering and writing: console summary, JSON, CSV, text."""
import csv
import json
import os
from pathlib import Path

import pytest

from pixlang.commands.confine import PathConfinementError, PathGuard
from pixlang.executor import Check, Measurement, RunReport, Verdict
from pixlang.executor.reports import (
    REPORT_SCHEMA,
    ReportError,
    format_summary,
    plain_style,
    validate_report_spec,
    write_reports,
)


def make_report(input_path="part.png", verdict=Verdict.PASS, results=None, error=None,
                pipeline="insp.pxl"):
    if results is None:
        results = (
            Measurement("width_mm", 15.0123456, "mm", 12, None),
            Check("14.75 <= $width_mm <= 15.25", True, None, (14.75, 15.0123456, 15.25), 13, None),
        )
    return RunReport(pipeline=pipeline, input=input_path, verdict=verdict,
                     duration_ms=12.34, results=tuple(results), error=error)


def failing_report(input_path="bad.png"):
    return make_report(input_path, Verdict.FAIL, (
        Measurement("width_mm", 16.0, "mm", 12, None),
        Check("14.75 <= $width_mm <= 15.25", False, "width 16.000 out of tolerance",
              (14.75, 16.0, 15.25), 13, None),
        Check("contour_count == 7", False, None, (5, 7), 14, None),
    ))


def test_summary_lists_measures_checks_and_verdict():
    text = format_summary(make_report(), plain_style())
    assert "width_mm" in text and "15.0123 mm" in text
    assert "✓" in text and "14.75 <= $width_mm <= 15.25" in text
    assert text.rstrip().splitlines()[-1].strip() == "Verdict: PASS"


def test_summary_of_a_rejected_part_shows_message_and_values():
    text = format_summary(failing_report(), plain_style())
    assert "✗" in text and "width 16.000 out of tolerance" in text
    assert "14.75, 16, 15.25" in text
    assert text.rstrip().endswith("Verdict: FAIL")


def test_summary_without_results_still_states_the_verdict():
    text = format_summary(make_report(results=()), plain_style())
    assert text.strip() == "Verdict: PASS"


def test_summary_is_plain_when_the_style_has_no_colour(monkeypatch):
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert "\033[" not in format_summary(failing_report(), plain_style())


def test_json_report_follows_the_documented_schema(tmp_path):
    target = tmp_path / "out" / "r.json"
    write_reports([str(target)], [make_report()])
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data == {
        "schema": REPORT_SCHEMA, "pipeline": "insp.pxl", "input": "part.png",
        "verdict": "PASS", "duration_ms": 12.3,
        "results": [{"name": "width_mm", "value": 15.0123456, "unit": "mm",
                     "line": 12, "file": None}],
        "checks": [{"text": "14.75 <= $width_mm <= 15.25", "passed": True,
                    "message": None, "operands": [14.75, 15.0123456, 15.25],
                    "line": 13, "file": None}],
        "error": None,
    }


def test_json_names_the_file_only_for_statements_outside_the_pipeline(tmp_path):
    report = make_report(results=(
        Measurement("a", 1, "", 1, "insp.pxl"),
        Measurement("b", 2, "", 3, "lib.pxl"),
    ))
    write_reports([str(tmp_path / "r.json")], [report])
    entries = json.loads((tmp_path / "r.json").read_text())["results"]
    assert [e["file"] for e in entries] == [None, "lib.pxl"]
    assert entries[0]["unit"] is None


def test_json_of_an_error_run_carries_the_message(tmp_path):
    report = make_report(verdict=Verdict.ERROR, results=(), error="[LOAD] missing")
    write_reports([str(tmp_path / "r.json")], [report])
    data = json.loads((tmp_path / "r.json").read_text())
    assert (data["verdict"], data["error"]) == ("ERROR", "[LOAD] missing")


def test_json_never_contains_non_finite_numbers(tmp_path):
    report = make_report(results=(Measurement("x", float("nan"), "", 1, None),))
    write_reports([str(tmp_path / "r.json")], [report])
    assert json.loads((tmp_path / "r.json").read_text())["results"][0]["value"] is None


def test_csv_has_one_row_per_input_and_the_union_of_measure_names(tmp_path):
    first = make_report("a.png")
    second = make_report("b.png", Verdict.FAIL, (
        Measurement("height_mm", 9.0, "mm", 4, None),
        Measurement("width_mm", 16.0, "mm", 5, None),
        Check("x", False, "too wide", (1,), 6, None),
    ))
    errored = make_report("c.png", Verdict.ERROR, (), error="boom\nsecond line")
    write_reports([str(tmp_path / "r.csv")], [first, second, errored], batch=True)
    with (tmp_path / "r.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["input", "verdict", "width_mm", "height_mm", "failed_checks", "error"]
    assert rows[1] == ["a.png", "PASS", "15.0123456", "", "", ""]
    assert rows[2] == ["b.png", "FAIL", "16.0", "9.0", "too wide", ""]
    assert rows[3] == ["c.png", "ERROR", "", "", "", "boom"]


def test_csv_keeps_the_last_value_of_a_measure_recorded_in_a_loop(tmp_path):
    report = make_report(results=(Measurement("m", 1, "", 1, None), Measurement("m", 2, "", 1, None)))
    write_reports([str(tmp_path / "r.csv")], [report])
    with (tmp_path / "r.csv").open() as f:
        assert list(csv.reader(f))[1][2] == "2"


def test_csv_columns_never_collide_with_a_measure_called_verdict(tmp_path):
    report = make_report(results=(Measurement("verdict", 3, "", 1, None),))
    write_reports([str(tmp_path / "r.csv")], [report])
    header = (tmp_path / "r.csv").read_text().splitlines()[0].split(",")
    assert len(header) == len(set(header)) and "measure_verdict" in header


def test_text_report_is_the_summary_per_input(tmp_path):
    write_reports([str(tmp_path / "r.txt")], [make_report("a.png"), failing_report("b.png")],
                  batch=True)
    text = (tmp_path / "r.txt").read_text(encoding="utf-8")
    assert "a.png" in text and "b.png" in text
    assert "Verdict: PASS" in text and "Verdict: FAIL" in text


def test_batch_json_without_template_is_a_list_of_runs(tmp_path):
    write_reports([str(tmp_path / "r.json")], [make_report("a.png"), make_report("b.png")],
                  batch=True)
    data = json.loads((tmp_path / "r.json").read_text())
    assert [run["input"] for run in data] == ["a.png", "b.png"]


def test_templates_write_one_file_per_input(tmp_path):
    reports = [make_report(str(tmp_path / "in" / "a.png")), make_report("b.jpg")]
    write_reports([str(tmp_path / "rep" / "{stem}_{index}.json")], reports, batch=True)
    assert sorted(p.name for p in (tmp_path / "rep").iterdir()) == ["a_0.json", "b_1.json"]
    assert json.loads((tmp_path / "rep" / "a_0.json").read_text())["input"].endswith("a.png")


def test_single_run_template_uses_the_pipeline_name(tmp_path):
    write_reports([str(tmp_path / "{name}.json")], [make_report(None, pipeline="insp.pxl")])
    assert (tmp_path / "insp.json").exists()


def test_several_report_targets_are_all_written(tmp_path):
    write_reports([str(tmp_path / "r.json"), str(tmp_path / "r.csv")], [make_report()])
    assert (tmp_path / "r.json").exists() and (tmp_path / "r.csv").exists()


def test_write_is_atomic_when_the_final_rename_fails(tmp_path, monkeypatch):
    target = tmp_path / "r.json"
    target.write_text("old")

    def broken(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(OSError):
        write_reports([str(target)], [make_report()])
    assert target.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["r.json"]


@pytest.mark.parametrize("spec", ["r.xml", "r", "r.JSONL"])
def test_unknown_report_format_is_rejected_up_front(spec):
    with pytest.raises(ReportError, match=r"\.json, \.csv or \.txt"):
        validate_report_spec(spec)


def test_extension_is_case_insensitive():
    assert validate_report_spec("R.JSON") == "json"


def test_bad_template_field_is_a_readable_error(tmp_path):
    with pytest.raises(ReportError, match="template"):
        write_reports([str(tmp_path / "{nope}.json")], [make_report()])


def test_confined_writes_stay_inside_the_guard(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    guard = PathGuard(root, [root], [root])
    write_reports(["out/r.json"], [make_report()], guard=guard)
    assert (root / "out" / "r.json").exists()
    with pytest.raises(PathConfinementError):
        write_reports([str(tmp_path / "escape.json")], [make_report()], guard=guard)
    assert not (tmp_path / "escape.json").exists()


def test_templated_paths_are_confined_after_expansion(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    guard = PathGuard(root, [root], [root])
    sneaky = make_report(input_path="../../etc/x")
    with pytest.raises(PathConfinementError):
        write_reports(["{dir}/r.json"], [sneaky], guard=guard)


def test_relative_paths_resolve_against_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_reports(["r.json"], [make_report()])
    assert Path("r.json").exists()

