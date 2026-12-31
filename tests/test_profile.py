"""Per-command timing and memory of a run: the collector, its table and the executor hook."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from helpers import pxl_path

from pixlang.commands import registry
from pixlang.executor import profile as profile_module
from pixlang.executor.engine import Executor
from pixlang.executor.profile import MIB, Profiler, format_table, peak_rss_bytes, profile_dict
from pixlang.parser import parse

PIXELS = np.zeros((10, 20, 3), np.uint8)


def fake_peak(*values):
    """A peak-RSS probe that returns *values* in turn, then the last one for good."""
    queue = list(values)
    return lambda: queue.pop(0) if len(queue) > 1 else queue[0]


def pretend_getrusage(monkeypatch, platform, ru_maxrss):
    probe = SimpleNamespace(RUSAGE_SELF=0, getrusage=lambda who: SimpleNamespace(ru_maxrss=ru_maxrss))
    monkeypatch.setattr(profile_module, "resource", probe)
    monkeypatch.setattr(profile_module.sys, "platform", platform)


@pytest.mark.parametrize("platform,reported,expected", [
    ("linux", 2048, 2048 * 1024),            # KiB
    ("darwin", 2048 * 1024, 2048 * 1024),    # bytes
])
def test_the_peak_is_in_bytes_whatever_unit_the_platform_reports(monkeypatch, platform, reported, expected):
    pretend_getrusage(monkeypatch, platform, reported)
    assert peak_rss_bytes() == expected


def test_there_is_no_peak_without_getrusage(monkeypatch):
    monkeypatch.setattr(profile_module, "resource", None)
    assert peak_rss_bytes() is None


def record(profiler, line, name, ms, image=PIXELS, file=None):
    profiler.begin()
    profiler.record(file, line, name, ms, image)


def test_a_line_that_runs_in_a_loop_is_one_row_with_a_call_count():
    p = Profiler(peak_rss=fake_peak(0))
    for _ in range(3):
        record(p, 4, "BLUR", 2.0)
    (row,) = p.snapshot().lines
    assert (row.line, row.command, row.calls, row.total_ms) == (4, "BLUR", 3, 6.0)


def test_rows_are_sorted_by_line_and_remember_the_step_of_their_first_run():
    p = Profiler(peak_rss=fake_peak(0))
    record(p, 7, "INVERT", 1.0)
    record(p, 3, "BLUR", 1.0)
    record(p, 7, "INVERT", 1.0)
    rows = p.snapshot().lines
    assert [(r.line, r.first_step) for r in rows] == [(3, 2), (7, 1)]


def test_growth_is_how_far_a_command_pushed_the_process_peak():
    p = Profiler(peak_rss=fake_peak(10 * MIB, 10 * MIB,      # LOAD: before, after
                                    10 * MIB, 30 * MIB,      # BLUR: +20
                                    30 * MIB, 30 * MIB))     # INVERT: below the old peak
    record(p, 1, "LOAD", 1.0)
    record(p, 2, "BLUR", 1.0)
    record(p, 3, "INVERT", 1.0)
    profile = p.snapshot()
    assert [r.growth_bytes for r in profile.lines] == [0, 20 * MIB, 0]
    assert profile.peak_bytes == 30 * MIB


def test_without_a_probe_memory_is_unknown_and_never_zero():
    p = Profiler(peak_rss=lambda: None)
    record(p, 1, "LOAD", 1.0)
    profile = p.snapshot()
    assert profile.peak_bytes is None and profile.lines[0].growth_bytes is None
    assert format_table(profile).splitlines()[1].split()[-1] == "-"


def test_image_size_comes_from_the_array_after_the_last_call():
    p = Profiler(peak_rss=fake_peak(0))
    record(p, 1, "LOAD", 1.0, image=np.zeros((2, 3), np.uint16))
    record(p, 1, "LOAD", 1.0, image={"_image": np.zeros((4, 5, 3), np.float32)})
    (row,) = p.snapshot().lines
    assert (row.shape, row.dtype, row.image_bytes) == ((4, 5, 3), "float32", 4 * 5 * 3 * 4)


def test_a_command_without_an_image_has_no_image_columns():
    p = Profiler(peak_rss=fake_peak(0))
    record(p, 1, "PRINT_INFO", 1.0, image=None)
    (row,) = p.snapshot().lines
    assert row.shape is None and row.image_bytes == 0


def test_the_three_slowest_lines_are_ranked_by_total_time():
    p = Profiler(peak_rss=fake_peak(0))
    for line, ms in ((1, 5.0), (2, 9.0), (3, 1.0), (4, 7.0), (5, 2.0)):
        record(p, line, "BLUR", ms)
    record(p, 5, "BLUR", 20.0)
    profile = p.snapshot()
    assert [r.line for r in profile.slowest(3)] == [5, 2, 4]
    assert profile.total_ms == pytest.approx(44.0)


def test_lines_of_other_files_keep_their_file_and_do_not_merge():
    p = Profiler(peak_rss=fake_peak(0))
    record(p, 2, "BLUR", 1.0, file="lib.pxl")
    record(p, 2, "BLUR", 1.0, file=None)
    assert [(r.file, r.calls) for r in p.snapshot().lines] == [(None, 1), ("lib.pxl", 1)]


def test_the_table_has_one_row_per_line_a_total_and_the_slowest_lines():
    p = Profiler(peak_rss=fake_peak(0, 50 * MIB))
    record(p, 1, "LOAD", 12.5, image=np.zeros((480, 640, 3), np.uint8))
    text = format_table(p.snapshot())
    lines = text.splitlines()
    assert lines[0].split() == ["step", "line", "command", "calls", "ms", "image", "MB", "peak", "+MB"]
    assert "LOAD" in lines[1] and "12.5" in lines[1] and "480x640x3 uint8" in lines[1]
    assert "0.9" in lines[1] and "50.0" in lines[1]
    assert "total 12.5 ms in 1 command" in text and "peak RSS 50 MB" in text
    assert "slowest: line 1 LOAD 12.5 ms" in text


def test_the_dict_form_lists_the_same_numbers_for_the_json_report():
    p = Profiler(peak_rss=fake_peak(0, 20 * MIB))
    record(p, 1, "LOAD", 3.14159, image=np.zeros((4, 4), np.uint8), file="a.pxl")
    d = profile_dict(p.snapshot())
    assert d["total_ms"] == 3.1 and d["commands"] == 1 and d["peak_rss_bytes"] == 20 * MIB
    assert d["lines"] == [{
        "step": 1, "line": 1, "file": "a.pxl", "command": "LOAD", "calls": 1, "ms": 3.1,
        "shape": [4, 4], "dtype": "uint8", "image_bytes": 16, "peak_growth_bytes": 20 * MIB}]
    assert d["slowest"] == [{"line": 1, "file": "a.pxl", "command": "LOAD", "ms": 3.1}]



class TestExecutor:
    @pytest.fixture
    def source(self, tmp_path):
        path = tmp_path / "in.png"
        cv2.imwrite(str(path), np.random.default_rng(0).integers(0, 256, (16, 24, 3), dtype=np.uint8))
        return path.as_posix()

    def run(self, code, **kw):
        profiler = Profiler(peak_rss=fake_peak(0))
        ex = Executor(registry, profiler=profiler, **kw)
        ex.run(parse(code))
        return ex, profiler.snapshot()

    def test_each_registry_command_is_recorded_by_line(self, source):
        _, profile = self.run(f'LOAD "{pxl_path(source)}"\nREPEAT 3\nBLUR 3\nEND\nGRAYSCALE')
        rows = {r.line: (r.command, r.calls, r.shape) for r in profile.lines}
        assert rows == {1: ("LOAD", 1, (16, 24, 3)), 3: ("BLUR", 3, (16, 24, 3)),
                        5: ("GRAYSCALE", 1, (16, 24))}
        assert all(r.total_ms >= 0 for r in profile.lines)

    def test_it_is_off_by_default(self, source):
        ex = Executor(registry)
        assert ex.profiler is None
        ex.run(parse(f'LOAD "{pxl_path(source)}"'))
        assert ex.report().profile is None

    def test_the_report_carries_the_profile_when_there_is_one(self, source):
        ex, profile = self.run(f'LOAD "{pxl_path(source)}"')
        assert ex.report().profile == profile

    def test_a_failing_command_is_not_recorded(self):
        profiler = Profiler(peak_rss=fake_peak(0))
        ex = Executor(registry, profiler=profiler)
        with pytest.raises(RuntimeError):
            ex.run(parse("BLUR 3"))
        assert profiler.snapshot().lines == ()

    def test_commands_of_the_entry_file_carry_no_file_name(self, source, tmp_path):
        entry = tmp_path / "main.pxl"
        code = f'LOAD "{pxl_path(source)}"\nBLUR 3'
        entry.write_text(code)
        profiler = Profiler(peak_rss=fake_peak(0))
        ex = Executor(registry, profiler=profiler, pipeline_path=entry)
        ex.run(parse(code, filename=str(entry)))
        assert {r.file for r in profiler.snapshot().lines} == {None}
