"""File names that are not valid UTF-8 must never reach OpenCV's C-string path API,
which crashes the whole process on them (and with it the editor)."""
from __future__ import annotations

import cv2
import numpy as np
from helpers import odd_named_file, run_isolated

READ = """
import sys
from pixlang.commands.image import read_image
img = read_image(sys.argv[1])
print(None if img is None else img.shape)
"""

WRITE = """
import sys, numpy as np
from pixlang.commands.image import write_image
write_image("SAVE", sys.argv[1], np.zeros((4, 6), np.uint8))
"""


def test_read_image_decodes_a_file_with_a_non_utf8_name(tmp_path):
    path = odd_named_file(tmp_path)
    path.write_bytes(cv2.imencode(".png", np.full((5, 7), 9, np.uint8))[1].tobytes())
    done = run_isolated(READ, str(path))
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "(5, 7)"


def test_read_image_reports_unreadable_files_as_none(tmp_path):
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not an image")
    for target in (empty, junk, tmp_path / "missing.png", tmp_path):
        done = run_isolated(READ, str(target))
        assert done.returncode == 0 and done.stdout.strip() == "None", (target, done.stderr)


def test_write_image_to_a_non_utf8_name(tmp_path):
    path = odd_named_file(tmp_path, b"out\xfe.png")
    done = run_isolated(WRITE, str(path))
    assert done.returncode == 0, done.stderr
    assert path.stat().st_size > 0
