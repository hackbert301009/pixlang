"""A pipeline file that is not UTF-8 is reported with its name and the offending byte."""
import subprocess
import sys

import cv2
import numpy as np
import pytest

BAD = b'LOAD "a.png"\nPRINT_INFO\n# \xff\xfe caf\xe9\n'


def pixlang(*args, cwd=None):
    return subprocess.run([sys.executable, "-m", "pixlang.cli", *map(str, args)],
                          capture_output=True, text=True, cwd=cwd, encoding="utf-8",
                          errors="replace")


@pytest.fixture
def bad(tmp_path):
    path = tmp_path / "latin.pxl"
    path.write_bytes(BAD)
    return path


def dataset(tmp_path):
    for name in ("pass", "fail"):
        (tmp_path / name).mkdir(parents=True)
        cv2.imwrite(str(tmp_path / name / "a.png"), np.zeros((4, 4), np.uint8))
    return tmp_path


@pytest.mark.parametrize("command", ["run", "lint", "validate", "link"])
def test_the_command_names_the_file_and_the_encoding(command, bad):
    result = pixlang(command, bad)
    text = result.stdout + result.stderr
    assert "latin.pxl" in text
    assert "UTF-8" in text
    assert "Unexpected" not in text and "Traceback" not in text
    assert result.returncode in (1, 2)


def test_the_test_command_names_the_file_and_the_encoding(bad, tmp_path):
    result = pixlang("test", bad, "--dataset", dataset(tmp_path / "ds"))
    text = result.stdout + result.stderr
    assert "latin.pxl" in text and "UTF-8" in text
    assert "Unexpected" not in text and "Traceback" not in text


def test_the_location_points_at_the_line_and_byte(bad):
    text = pixlang("validate", bad).stderr + pixlang("validate", bad).stdout
    assert "latin.pxl:3:3" in text
    assert "0xff" in text


def test_an_included_file_is_named_not_the_includer(tmp_path):
    (tmp_path / "part.pxl").write_bytes(b"# \xe9\n")
    main = tmp_path / "main.pxl"
    main.write_text('INCLUDE "part.pxl"\n', encoding="utf-8")
    result = pixlang("run", main)
    assert "part.pxl" in result.stdout + result.stderr
    assert "Unexpected" not in result.stdout + result.stderr


def test_an_imported_file_is_named_too(tmp_path):
    (tmp_path / "lib.pxl").write_bytes(b"# \xe9\n")
    main = tmp_path / "main.pxl"
    main.write_text('IMPORT "lib.pxl" AS lib\nLOAD "a.png"\n', encoding="utf-8")
    result = pixlang("lint", main)
    assert "lib.pxl" in result.stdout + result.stderr
    assert "Unexpected" not in result.stdout + result.stderr
