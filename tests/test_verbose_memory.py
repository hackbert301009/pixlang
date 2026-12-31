"""--verbose says how big the image is after each command and how much memory the process has reached."""
import cv2
import numpy as np
import pytest
from helpers import pxl_path

from pixlang.commands import registry
from pixlang.executor import engine
from pixlang.executor.engine import Executor
from pixlang.executor.profile import MIB, size_text
from pixlang.parser import parse


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "in.png"
    cv2.imwrite(str(path), np.zeros((16, 24, 3), np.uint8))
    return path.as_posix()


def command_lines(capsys):
    return [line for line in capsys.readouterr().out.splitlines() if "✓" in line]


def test_each_command_line_shows_shape_depth_image_size_and_peak(source, capsys, monkeypatch):
    monkeypatch.setattr(engine, "peak_rss_bytes", lambda: 123 * MIB)
    Executor(registry, verbose=True).run(parse(f'LOAD "{pxl_path(source)}"\nGRAYSCALE'))
    load, gray = command_lines(capsys)
    assert "(16, 24, 3)" in load and "uint8" in load and "1.1 KB" in load
    assert "(16, 24)" in gray and "384 B" in gray
    assert load.rstrip().endswith("peak 123 MB") and "ms" in load


def test_the_peak_is_left_out_where_the_platform_gives_none(source, capsys, monkeypatch):
    monkeypatch.setattr(engine, "peak_rss_bytes", lambda: None)
    Executor(registry, verbose=True).run(parse(f'LOAD "{pxl_path(source)}"'))
    (load,) = command_lines(capsys)
    assert load.rstrip().endswith(" ms")


def test_sizes_switch_unit_at_one_megabyte():
    assert [size_text(n) for n in (0, 383, 1024, 1_000_000, MIB, 57 * MIB + MIB // 5)] == [
        "0 B", "383 B", "1.0 KB", "976.6 KB", "1.0 MB", "57.2 MB"]
