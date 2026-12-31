"""`pixlang test` through cli.main: output, exit codes, options and report files."""
import csv
import json

import pytest
from inspection_data import BAR_PIPELINE, LENIENT_PIPELINE, make_bars, write_pipeline

from pixlang import cli, registry


@pytest.fixture
def bars(tmp_path):
    return make_bars(tmp_path / "bars")


def invoke(*argv):
    try:
        cli.main(["test", *map(str, argv)])
    except SystemExit as exc:
        return exc.code or 0
    return 0


def test_matching_dataset_exits_zero_and_prints_the_totals(bars, capsys):
    assert invoke(BAR_PIPELINE, "--dataset", bars) == 0
    out = capsys.readouterr().out
    assert "9 images: 9 as expected (100%), 0 false accept, 0 false reject, 0 error" in out
    assert "\033[" not in out


def test_false_accept_exits_one_and_is_printed_first(tmp_path, bars, capsys):
    pipeline = write_pipeline(tmp_path, LENIENT_PIPELINE)
    assert invoke(pipeline, "--dataset", bars) == 1
    out = capsys.readouterr().out
    first = out.splitlines()[0]
    assert "✗" in first and "fail/bar_00_w48.png" in first and "FALSE ACCEPT" in first
    assert "4 false accept" in out


def test_error_exits_two(tmp_path, bars, capsys):
    pipeline = write_pipeline(tmp_path, "LOAD $input\nASSERT $nope > 1\n")
    assert invoke(pipeline, "--dataset", bars) == 2
    assert "error" in capsys.readouterr().out


@pytest.mark.parametrize("layout", ["missing", "empty"])
def test_unusable_dataset_exits_two_with_a_message(tmp_path, capsys, layout):
    root = tmp_path / "data"
    if layout == "empty":
        (root / "pass").mkdir(parents=True)
        (root / "fail").mkdir()
    assert invoke(BAR_PIPELINE, "--dataset", root) == 2
    assert "Dataset" in capsys.readouterr().err


def test_dataset_is_required(capsys):
    assert invoke(BAR_PIPELINE) == 2
    assert "--dataset" in capsys.readouterr().err


def test_var_and_input_var_reach_the_pipeline(tmp_path, bars):
    pipeline = write_pipeline(tmp_path, LENIENT_PIPELINE.replace("$input", "$part")
                              .replace("40 <=", "58 <=").replace("<= 90", "<= $limit"))
    assert invoke(pipeline, "--dataset", bars, "--input-var", "part", "--var", "limit=90") == 1
    assert invoke(pipeline, "--dataset", bars, "--input-var", "part", "--var", "limit=62") == 0


def test_expect_golden_and_repeat_options(tmp_path, bars, capsys):
    expect = tmp_path / "expect.csv"
    expect.write_text("input,measure,expected,tol\npass/*,width_px,60,2%\n")
    golden, artifacts = tmp_path / "golden", tmp_path / "artifacts"
    common = [BAR_PIPELINE, "--dataset", bars, "--expect", expect, "--golden", golden]
    assert invoke(*common, "--update-golden", "--repeat", "2") == 0
    assert "wrote  golden" in capsys.readouterr().out
    assert invoke(*common, "--repeat", "2", "--artifacts", artifacts) == 0
    (golden / "pass" / "bar_00_w59.png").unlink()
    assert invoke(*common, "--artifacts", artifacts) == 1
    assert "--update-golden" in capsys.readouterr().out


def test_expect_deviation_exits_one(tmp_path, bars, capsys):
    expect = tmp_path / "expect.csv"
    expect.write_text("input,measure,expected,tol\npass/*,width_px,60,0\n")
    assert invoke(BAR_PIPELINE, "--dataset", bars, "--expect", expect) == 1
    assert "width_px is 59, expected 60 ± 0" in capsys.readouterr().out


def test_report_files_by_extension(tmp_path, bars):
    out = tmp_path / "out"
    assert invoke(BAR_PIPELINE, "--dataset", bars, "--report", out / "r.json",
                  "--report", out / "r.csv", "--report", out / "r.txt") == 0
    doc = json.loads((out / "r.json").read_text(encoding="utf-8"))
    assert doc["schema"] == 1 and doc["summary"]["images"] == 9
    rows = list(csv.DictReader((out / "r.csv").read_text(encoding="utf-8").splitlines()))
    assert rows[0]["input"] == "pass/bar_00_w59.png" and float(rows[0]["width_px"]) == 59
    assert "9 images" in (out / "r.txt").read_text(encoding="utf-8")


def test_unknown_report_format_is_refused_before_running(bars, tmp_path, capsys):
    assert invoke(BAR_PIPELINE, "--dataset", bars, "--report", tmp_path / "r.xml") == 2
    assert "Unknown report format" in capsys.readouterr().err


@pytest.fixture
def forget_local_cmd():
    yield
    registry.unregister("LOCAL_CMD")       # the trusted run registers it globally


def test_untrusted_plugin_hint_and_error(tmp_path, bars, capsys, forget_local_cmd):
    pipeline = write_pipeline(tmp_path, "LOAD $input\nLOCAL_CMD\n")
    (tmp_path / "inspect.plugins.py").write_text(
        "def register(registry):\n"
        "    @registry.register('LOCAL_CMD')\n"
        "    def local(image):\n        return image\n")
    assert invoke(pipeline, "--dataset", bars) == 2
    assert "untrusted" in capsys.readouterr().err
    assert invoke(pipeline, "--dataset", bars, "--trust-plugins") == 1


def test_working_directory_does_not_matter(tmp_path, bars, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert invoke(BAR_PIPELINE, "--dataset", bars.relative_to(tmp_path)) == 0
