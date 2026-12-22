"""Output never crashes on a console that cannot encode the check marks."""
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent


def cli(*args, cwd, encoding):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = encoding
    env.pop("PYTHONUTF8", None)
    return subprocess.run([sys.executable, "-m", "pixlang.cli", *args], cwd=cwd,
                          capture_output=True, env=env)


@pytest.mark.parametrize("encoding", ["ascii", "cp1252"])
def test_run_summary_survives_a_console_without_unicode(tmp_path, encoding):
    cv2.imwrite(str(tmp_path / "in.png"), np.full((20, 30, 3), 90, np.uint8))
    (tmp_path / "p.pxl").write_text('LOAD "in.png"\nCHECK 1 == 1 "ok"\nSAVE "o.png"\n')
    result = cli("run", "p.pxl", cwd=tmp_path, encoding=encoding)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert b"Unexpected" not in result.stderr
    assert b"PASS" in result.stdout


def test_error_message_survives_a_console_without_unicode(tmp_path):
    (tmp_path / "p.pxl").write_text('LOAD "gone.png"\n')
    result = cli("run", "p.pxl", cwd=tmp_path, encoding="ascii")
    assert result.returncode == 2
    assert b"Unexpected" not in result.stderr and b"Error" in result.stderr


def test_lint_clean_mark_survives_ascii(tmp_path):
    (tmp_path / "p.pxl").write_text('LOAD "in.png"\nSAVE "o.png"\n')
    result = cli("lint", "p.pxl", cwd=tmp_path, encoding="ascii")
    assert result.returncode == 0 and b"Unexpected" not in result.stderr
