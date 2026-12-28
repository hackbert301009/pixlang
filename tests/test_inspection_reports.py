"""Report files of a dataset run: JSON schema, CSV columns, text, atomic writes."""
import csv
import json

import pytest
from inspection_data import LENIENT_PIPELINE, make_bars, write_pipeline

from pixlang.executor.reports import ReportError
from pixlang.testing import result_dict, run_dataset, write_dataset_reports


@pytest.fixture
def lenient(tmp_path):
    bars = make_bars(tmp_path / "bars", good=(60,), bad=(52,))
    return run_dataset(write_pipeline(tmp_path, LENIENT_PIPELINE), bars, repeat=2)


def test_json_document_has_the_documented_shape(lenient):
    doc = json.loads(json.dumps(result_dict(lenient), allow_nan=False))
    assert list(doc) == ["schema", "pipeline", "dataset", "summary", "images"]
    assert doc["schema"] == 1
    assert doc["summary"] == {
        "images": 2, "complete": True, "not_run": 0, "passed": 1, "failed": 1, "errors": 0, "true_accepts": 1,
        "true_rejects": 0, "false_accepts": 1, "false_rejects": 0, "pass_rate": 0.5}
    good, bad = doc["images"]
    assert set(good) == {"input", "expected", "verdict", "outcome", "matched", "measures",
                         "mismatches", "repeat", "golden"}
    assert good["input"] == "pass/bar_00_w60.png" and good["matched"] is True
    assert good["measures"] == {"width_px": 60}
    assert bad["outcome"] == "false_accept" and bad["matched"] is False
    assert bad["mismatches"][0]["kind"] == "verdict"
    assert good["repeat"] == {"runs": 2, "deterministic": True, "verdicts": ["PASS", "PASS"],
                              "image_stable": True, "unstable": []}


def test_files_are_written_by_extension_into_new_folders(lenient, tmp_path):
    target = tmp_path / "deep" / "dir"
    paths = write_dataset_reports([str(target / "r.json"), str(target / "r.csv"),
                                   str(target / "r.txt")], lenient)
    assert [p.name for p in paths] == ["r.json", "r.csv", "r.txt"]
    assert json.loads(paths[0].read_text(encoding="utf-8"))["summary"]["false_accepts"] == 1
    assert "FALSE ACCEPT" in paths[2].read_text(encoding="utf-8") and "\033[" not in paths[2].read_text(encoding="utf-8")
    assert not list(target.glob(".*.tmp"))


def test_csv_has_one_row_per_image_with_measure_columns(lenient, tmp_path):
    (path,) = write_dataset_reports([str(tmp_path / "r.csv")], lenient)
    rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
    assert rows[0] == ["input", "expected", "verdict", "outcome", "matched",
                       "complete", "width_px", "mismatches"]
    assert rows[1][:5] == ["pass/bar_00_w60.png", "PASS", "PASS", "true_accept", "true"]
    assert rows[2][:5] == ["fail/bar_00_w52.png", "FAIL", "PASS", "false_accept", "false"]
    assert "too lenient" in rows[2][-1]


def test_measure_named_like_a_fixed_column_is_prefixed(tmp_path):
    bars = make_bars(tmp_path / "bars", good=(60,), bad=(48,))
    pipeline = write_pipeline(tmp_path, "LOAD $input\nMEASURE verdict 1\n")
    result = run_dataset(pipeline, bars)
    (path,) = write_dataset_reports([str(tmp_path / "r.csv")], result)
    assert "measure_verdict" in path.read_text(encoding="utf-8").splitlines()[0]


def test_non_finite_measures_become_null_in_json(tmp_path):
    bars = make_bars(tmp_path / "bars", good=(60,), bad=(48,))
    pipeline = write_pipeline(tmp_path, "LOAD $input\nMEASURE ratio (1e308 * 10)\n")
    doc = result_dict(run_dataset(pipeline, bars))
    assert doc["images"][0]["measures"] == {"ratio": None}
    json.dumps(doc, allow_nan=False)


def test_unknown_extension_is_refused_and_writes_nothing(lenient, tmp_path):
    with pytest.raises(ReportError, match=r"\.json, \.csv or \.txt"):
        write_dataset_reports([str(tmp_path / "ok.json"), str(tmp_path / "r.xml")], lenient)
    assert not (tmp_path / "ok.json").exists()



def test_a_mismatch_text_that_looks_like_a_formula_is_quoted_in_the_csv(lenient, tmp_path):
    from dataclasses import replace

    from pixlang.testing.results import Mismatch
    images = list(lenient.images)
    images[0] = replace(images[0], mismatches=(Mismatch("verdict", '=HYPERLINK("http://x")'),))
    (path,) = write_dataset_reports([str(tmp_path / "r.csv")], replace(lenient, images=tuple(images)))
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[1][-1] == '\'=HYPERLINK("http://x")'
    (raw,) = write_dataset_reports([str(tmp_path / "r.json")], replace(lenient, images=tuple(images)))
    assert json.loads(raw.read_text(encoding="utf-8"))["images"][0]["mismatches"][0]["message"] == '=HYPERLINK("http://x")'
