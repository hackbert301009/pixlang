"""Progress of `pixlang test` on stderr: live line on a terminal, plain lines in CI, never on stdout."""
import io
import os
import re
import subprocess
import sys

import pytest
from helpers import write_named
from inspection_data import BAR_PIPELINE, LENIENT_PIPELINE, ROOT, make_bars, write_pipeline

from pixlang import cli
from pixlang.testing import run_dataset
from pixlang.testing.progress import PLAIN_EVERY, Progress

# A pseudo-terminal needs the pty module, which Windows does not have.
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="needs a pseudo-terminal")


@pytest.fixture
def bars(tmp_path):
    return make_bars(tmp_path / "bars")


def invoke(*argv):
    try:
        cli.main(["test", *map(str, argv)])
    except SystemExit as exc:
        return exc.code or 0
    return 0


def finished(dataset, pipeline=BAR_PIPELINE):
    seen = []
    run_dataset(pipeline, dataset, on_image=lambda done, total, image: seen.append((done, total, image)))
    return seen


def test_runner_reports_every_image_in_dataset_order(bars):
    seen = finished(bars)
    assert [(done, total) for done, total, _ in seen] == [(n, 9) for n in range(1, 10)]
    labels = [image.sample.label for _, _, image in seen]
    assert labels == sorted(labels, key=lambda label: (label.startswith("fail/"), label))


def test_plain_progress_prints_every_nth_image_and_every_mismatch(tmp_path):
    seen = finished(make_bars(tmp_path / "d"), write_pipeline(tmp_path, LENIENT_PIPELINE))
    out = io.StringIO()
    progress = Progress(out, live=False)
    for done, total, image in seen:
        progress.update(done, total, image)
    progress.close()
    lines = out.getvalue().splitlines()
    assert lines[0] == "[6/9] fail/bar_00_w48.png  ✓ 5 ✗ 1  MISMATCH"
    assert lines[-1].startswith("[9/9] fail/bar_03_w72.png  ✓ 5 ✗ 4")
    assert len(lines) == 4
    assert "\r" not in out.getvalue() and "ETA" not in out.getvalue()


def test_plain_progress_skips_quiet_images(bars):
    out = io.StringIO()
    progress = Progress(out, live=False, every=4)
    for done, total, image in finished(bars):
        progress.update(done, total, image)
    assert [line[:5] for line in out.getvalue().splitlines()] == ["[4/9]", "[8/9]", "[9/9]"]


def test_live_progress_rewrites_one_line_with_eta_and_clears_it(bars):
    ticks = iter(range(0, 1000, 2))
    out = io.StringIO()
    progress = Progress(out, live=True, clock=lambda: next(ticks), columns=80)
    for done, total, image in finished(bars):
        progress.update(done, total, image)
    progress.close()
    text = out.getvalue()
    assert "\n" not in text
    frames = [f for f in text.split("\r") if f]
    assert frames[0].startswith("[1/9] pass/bar_00_w59.png  ✓ 1 ✗ 0  ETA 0:")
    assert text.endswith("\r\x1b[K")
    assert "ETA" not in frames[-2]


def test_live_progress_never_exceeds_the_terminal_width(bars):
    out = io.StringIO()
    progress = Progress(out, live=True, columns=30)
    for done, total, image in finished(bars)[:2]:
        progress.update(done, total, image)
    for frame in out.getvalue().split("\r"):
        assert len(frame.replace("\x1b[K", "")) <= 29


def test_file_names_are_shown_with_control_characters_written_out(tmp_path):
    data = make_bars(tmp_path / "d")
    source = next((data / "pass").iterdir())
    hostile = data / "pass" / "a\x1b[2J\rb.png"
    write_named(hostile, source.read_bytes())
    for live in (False, True):
        out = io.StringIO()
        progress = Progress(out, live=live, every=1, columns=120)
        for done, total, image in finished(data):
            progress.update(done, total, image)
        assert "\x1b[2J" not in out.getvalue()
        assert "a\\x1b[2J\\x0db.png" in out.getvalue()


def test_progress_goes_to_stderr_and_stdout_stays_identical(bars, capsys):
    assert invoke(BAR_PIPELINE, "--dataset", bars, "--progress", "never") == 0
    quiet = capsys.readouterr()
    assert "[" not in quiet.err
    assert invoke(BAR_PIPELINE, "--dataset", bars, "--progress", "always") == 0
    loud = capsys.readouterr()
    assert loud.out == quiet.out
    assert "[9/9] fail/bar_03_w72.png  ✓ 9 ✗ 0" in loud.err
    assert "\r" not in loud.err


def test_auto_is_silent_for_a_dataset_that_ends_at_once_and_plain_for_a_large_one(tmp_path, capsys):
    small = make_bars(tmp_path / "small")
    assert invoke(BAR_PIPELINE, "--dataset", small) == 0
    assert "[9/9]" not in capsys.readouterr().err
    large = make_bars(tmp_path / "large", good=[60] * PLAIN_EVERY)
    assert invoke(BAR_PIPELINE, "--dataset", large) in (0, 1)
    err = capsys.readouterr().err
    assert re.search(r"^\[10/\d+\] ", err, re.M)


def test_quiet_turns_progress_off_even_when_asked_for_it(bars, capsys):
    assert invoke(BAR_PIPELINE, "--dataset", bars, "--progress", "always", "--quiet") == 0
    assert capsys.readouterr().err == ""


@posix_only
def test_on_a_terminal_the_progress_is_one_updating_line(tmp_path):
    import pty
    import select
    data = make_bars(tmp_path / "d")
    master, slave = pty.openpty()
    proc = subprocess.Popen(
        [sys.executable, "-m", "pixlang.cli", "test", str(BAR_PIPELINE), "--dataset", str(data)],
        stdout=subprocess.PIPE, stderr=slave, cwd=ROOT, env={**os.environ, "COLUMNS": "100"})
    os.close(slave)
    chunks = []
    while True:
        ready, _, _ = select.select([master], [], [], 30)
        if not ready:
            break
        try:
            data_read = os.read(master, 4096)
        except OSError:
            break
        if not data_read:
            break
        chunks.append(data_read)
    os.close(master)
    stdout = proc.communicate(timeout=30)[0].decode()
    assert proc.returncode == 0
    err = b"".join(chunks).decode()
    assert "\r" in err and err.count("[9/9]") == 1
    assert "\r\x1b[K  slowest 5 images" in err
    assert "\x1b" not in stdout and "[9/9]" not in stdout


def test_quiet_lists_only_the_images_that_did_not_match(tmp_path, bars, capsys):
    pipeline = write_pipeline(tmp_path, LENIENT_PIPELINE)
    assert invoke(pipeline, "--dataset", bars, "--quiet") == 1
    out = capsys.readouterr().out
    assert "pass/bar_00_w59.png" not in out
    assert "fail/bar_00_w48.png" in out and "9 images: 5 as expected" in out


@posix_only
def test_live_line_fits_the_terminal_that_shows_it_not_the_redirected_stdout(tmp_path):
    import fcntl
    import pty
    import select
    import struct
    import termios
    columns = 40
    data = make_bars(tmp_path / "d")
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, columns, 0, 0))
    env = {k: v for k, v in os.environ.items() if k != "COLUMNS"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "pixlang.cli", "test", str(BAR_PIPELINE), "--dataset", str(data)],
        stdout=subprocess.PIPE, stderr=slave, cwd=ROOT, env=env)
    os.close(slave)
    chunks = []
    while True:
        ready, _, _ = select.select([master], [], [], 30)
        if not ready:
            break
        try:
            data_read = os.read(master, 4096)
        except OSError:
            break
        if not data_read:
            break
        chunks.append(data_read)
    os.close(master)
    proc.communicate(timeout=30)
    assert proc.returncode == 0
    drawn = [part.replace("\x1b[K", "") for part in b"".join(chunks).decode().split("\r") if "[" in part]
    progress_lines = [part for part in drawn if part.startswith("[")]
    assert progress_lines and max(len(part) for part in progress_lines) < columns
