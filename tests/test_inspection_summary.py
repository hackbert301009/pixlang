"""The closing summary of `pixlang test`: counts per folder, the slowest images, the total time."""
import itertools

import pytest
from inspection_data import BAR_PIPELINE, LENIENT_PIPELINE, make_bars, write_pipeline

from pixlang import cli
from pixlang.testing import format_console, format_timing, result_dict, run_dataset


@pytest.fixture
def bars(tmp_path):
    return make_bars(tmp_path / "bars")


def invoke(*argv):
    try:
        cli.main(["test", *map(str, argv)])
    except SystemExit as exc:
        return exc.code or 0
    return 0


def ticking(step_for):
    """A clock that advances by step_for(call number), so durations are chosen by the test."""
    now = [0.0]
    calls = itertools.count()

    def clock():
        now[0] += step_for(next(calls))
        return now[0]
    return clock


def test_every_image_and_the_run_carry_their_duration(bars):
    result = run_dataset(BAR_PIPELINE, bars, clock=ticking(lambda n: 1.0))
    assert all(image.seconds == 1.0 for image in result.images)
    assert result.seconds == 2 * len(result.images) + 1


def test_console_lists_the_counts_per_folder(tmp_path, bars):
    result = run_dataset(write_pipeline(tmp_path, LENIENT_PIPELINE), bars)
    text = format_console(result)
    assert "  pass/  5 images, 5 as expected" in text
    assert "  fail/  4 images, 0 as expected, 4 mismatched" in text


def test_console_without_timing_is_the_same_on_every_run(bars):
    first = format_console(run_dataset(BAR_PIPELINE, bars))
    second = format_console(run_dataset(BAR_PIPELINE, bars))
    assert first == second
    assert "slowest" not in first and "total time" not in first


def test_timing_lists_the_five_slowest_images_and_the_total(bars):
    durations = iter([0.1, 0.5, 0.2, 0.9, 0.3, 0.4, 0.8, 0.6, 0.7])

    def clock():
        return next(clock_state)

    start = 0.0
    times = [start]
    for d in durations:
        times.extend([times[-1], times[-1] + d])
    times.append(times[-1])
    clock_state = iter(times)
    result = run_dataset(BAR_PIPELINE, bars, clock=clock)
    text = format_timing(result)
    block = text.split("slowest 5 images")[1].splitlines()[1:6]
    assert [line.split()[0] for line in block] == ["0.90", "0.80", "0.70", "0.60", "0.50"]
    assert block[0].endswith("pass/bar_03_w61.png")
    assert f"total time {result.seconds:.2f} s" in text


def test_slowest_ties_keep_dataset_order(bars):
    text = format_timing(run_dataset(BAR_PIPELINE, bars, clock=lambda: 0.0))
    block = text.split("slowest 5 images")[1].splitlines()[1:6]
    assert [line.split()[-1] for line in block] == [
        "pass/bar_00_w59.png", "pass/bar_01_w60.png", "pass/bar_02_w60.png",
        "pass/bar_03_w61.png", "pass/bar_04_w60.png"]


def test_cli_prints_timing_on_stderr_and_keeps_it_out_of_stdout_and_report_files(tmp_path, bars, capsys):
    report = tmp_path / "r.json"
    text = tmp_path / "r.txt"
    assert invoke(BAR_PIPELINE, "--dataset", bars, "--report", report, "--report", text) == 0
    captured = capsys.readouterr()
    assert "slowest 5 images" in captured.err and "total time" in captured.err
    assert "slowest" not in captured.out and "total time" not in captured.out
    assert "slowest" not in text.read_text(encoding="utf-8") and "total time" not in text.read_text(encoding="utf-8")
    assert "seconds" not in report.read_text(encoding="utf-8")
    assert "  pass/  5 images, 5 as expected" in text.read_text(encoding="utf-8")


def test_exit_codes_are_unchanged_by_the_summary(tmp_path, bars):
    assert invoke(BAR_PIPELINE, "--dataset", bars) == 0
    assert invoke(write_pipeline(tmp_path, LENIENT_PIPELINE), "--dataset", bars) == 1
    assert invoke(write_pipeline(tmp_path, "LOAD $input\nASSERT $x > 1\n", "e.pxl"),
                  "--dataset", bars) == 2


def test_result_dict_has_no_timing(bars):
    assert "seconds" not in str(result_dict(run_dataset(BAR_PIPELINE, bars)))


def test_quiet_leaves_stderr_empty(bars, capsys):
    assert invoke(BAR_PIPELINE, "--dataset", bars, "--quiet") == 0
    assert capsys.readouterr().err == ""


def test_stdout_is_identical_from_run_to_run(bars, capsys):
    invoke(BAR_PIPELINE, "--dataset", bars)
    first = capsys.readouterr().out
    invoke(BAR_PIPELINE, "--dataset", bars)
    assert capsys.readouterr().out == first
