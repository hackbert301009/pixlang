"""`pixlang watch` prints the same results and verdict as `pixlang run` and keeps going."""
import io
import os

import pytest

from pixlang import cli
from pixlang.commands import registry
from pixlang.watcher import Watcher, engine

PASSING = "ALLOC img 8 8 1 u8 9\nUSE img\nMEASURE w width px\nCHECK $w == 8\n"
FAILING = "ALLOC img 8 8 1 u8 9\nUSE img\nMEASURE w width px\nCHECK $w == 9 \"width $w\"\n"
BROKEN = "ALLOC img 8 8 1 u8 9\nUSE img\nSET x ($nothing + 1)\n"


def watch_once(path):
    out = io.StringIO()
    watcher = Watcher(path, registry, lint=False, stream=out)
    return watcher.run_once(), out.getvalue()


@pytest.fixture
def pipeline(tmp_path):
    def write(source, name="p.pxl"):
        path = tmp_path / name
        path.write_text(source)
        return path
    return write


def test_passing_run_prints_measurements_and_pass(pipeline):
    ok, text = watch_once(pipeline(PASSING))
    assert ok is True
    assert "Verdict: PASS" in text and "w  8 px" in text


def test_rejected_run_prints_the_failed_check_and_fail(pipeline):
    ok, text = watch_once(pipeline(FAILING))
    assert ok is False
    assert "Verdict: FAIL" in text and "width 8" in text


def test_run_that_cannot_finish_prints_error(pipeline):
    ok, text = watch_once(pipeline(BROKEN))
    assert ok is False
    assert "Verdict: ERROR" in text


def test_summary_is_the_one_run_prints(pipeline, capsys, monkeypatch):
    path = pipeline(FAILING)
    with pytest.raises(SystemExit):
        cli.main(["run", str(path)])
    ran = capsys.readouterr().out
    summary = ran[ran.index("  ✗") if "  ✗" in ran else ran.index("  width"):]
    _, watched = watch_once(path)
    assert summary.strip() in watched


def keep_watching(monkeypatch, path, *edits):
    """Make each poll wait apply the next edit, then interrupt like Ctrl-C."""
    pending = list(edits)

    def fake_sleep(_seconds):
        if not pending:
            raise KeyboardInterrupt
        path.write_text(pending.pop(0))
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))

    monkeypatch.setattr(engine.time, "sleep", fake_sleep)


def test_loop_survives_fail_and_error_and_stops_cleanly_on_ctrl_c(pipeline, monkeypatch):
    path = pipeline(FAILING)
    keep_watching(monkeypatch, path, BROKEN, PASSING)
    out = io.StringIO()
    Watcher(path, registry, lint=False, stream=out).run()
    text = out.getvalue()
    assert [text.count(f"Verdict: {v}") for v in ("FAIL", "ERROR", "PASS")] == [1, 1, 1]
    assert "Run #3" in text and "Watch stopped" in text


def test_ctrl_c_exits_zero_through_the_cli(pipeline, monkeypatch, capsys):
    path = pipeline(PASSING)
    keep_watching(monkeypatch, path)
    try:
        cli.main(["watch", str(path), "--no-lint"])
    except SystemExit as stop:
        assert stop.code in (0, None)
    assert "Verdict: PASS" in capsys.readouterr().out


def test_missing_file_exits_with_the_error_code(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["watch", str(tmp_path / "nope.pxl")])
    assert exit_info.value.code == 2


def test_batch_run_with_a_rejected_file_reports_fail_and_does_not_stop(pipeline, tmp_path):
    import cv2
    import numpy as np
    cv2.imwrite(str(tmp_path / "a.png"), np.full((6, 6), 5, np.uint8))
    path = pipeline('LOAD_GLOB "*.png"\nMEASURE w width px\nCHECK $w == 7\n', "batch.pxl")
    ok, text = watch_once(path)
    assert ok is False
    assert "1 files: 0 pass, 1 fail, 0 error" in text
