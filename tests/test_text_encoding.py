"""Files are read and written as UTF-8 whatever the platform's default text encoding is.

On Windows that default is a legacy code page, so a comment with an umlaut, or the dash in a
generated file, must not depend on it. Linux reproduces the same default with the C locale.
"""
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
COMMENT = "# Prüfung: Kante 3 µm — 日本語\n"


def legacy_env():
    env = {k: v for k, v in os.environ.items()
           if k not in ("LANG", "LANGUAGE", "PYTHONIOENCODING", "FORCE_COLOR")
           and not k.startswith("LC_")}
    env.update(LC_ALL="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0",
               PYTHONPATH=str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    return env


def pixlang(*args, cwd):
    return subprocess.run([sys.executable, "-m", "pixlang.cli", *args], cwd=cwd, env=legacy_env(),
                          capture_output=True, text=True, errors="replace", timeout=120)


def test_the_child_really_has_a_legacy_default_encoding(tmp_path):
    out = subprocess.run([sys.executable, "-c", "import locale; print(locale.getpreferredencoding(False))"],
                         env=legacy_env(), capture_output=True, text=True).stdout.strip().lower()
    if out.replace("-", "") in ("utf8", "utf8mode"):
        pytest.skip("this platform's default encoding is UTF-8 already")


@pytest.fixture
def project(tmp_path):
    cv2.imwrite(str(tmp_path / "in.png"), np.full((20, 30, 3), 90, np.uint8))
    (tmp_path / "lib.pxl").write_bytes((COMMENT + "FUNC twice(x)\n  RETURN x * 2\nENDFUNC\n").encode())
    (tmp_path / "p.pxl").write_bytes((COMMENT + 'IMPORT "lib.pxl" AS lib\nLOAD "in.png"\n'
                                      'SET n lib.twice(2)\nCHECK $n == 4 "ok"\nSAVE "o.png"\n').encode())
    return tmp_path


@pytest.mark.parametrize("command", ["run", "lint", "validate", "link"])
def test_a_pipeline_with_a_non_ascii_comment_is_read_as_utf8(project, command):
    done = pixlang(command, "p.pxl", cwd=project)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Unexpected" not in done.stderr


def test_a_dataset_run_reads_the_pipeline_as_utf8(project):
    for folder in ("pass", "fail"):
        (project / "data" / folder).mkdir(parents=True)
        cv2.imwrite(str(project / "data" / folder / "a.png"), np.full((20, 30, 3), 90, np.uint8))
    (project / "t.pxl").write_bytes((COMMENT + "CHECK width == 30 \"w\"\n").encode())
    done = pixlang("test", "t.pxl", "--dataset", "data", "--allow-no-checks", cwd=project)
    assert "Unexpected" not in done.stderr, done.stderr


def test_the_watcher_reads_the_pipeline_and_its_dependencies_as_utf8(project):
    code = ("from pathlib import Path\n"
            "from pixlang.watcher.engine import scan_dependencies, scan_loads\n"
            "p = Path('p.pxl')\n"
            "assert [d.name for d in scan_dependencies(p)] == ['lib.pxl']\n"
            "assert {d.name for d in scan_loads(p)} == {'in.png'}\n")
    done = subprocess.run([sys.executable, "-c", code], cwd=project, env=legacy_env(),
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_new_writes_utf8_files(tmp_path):
    done = pixlang("new", "Demo", cwd=tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    for name in ("pipeline.pxl", "pipeline.plugins.py", "pixlang.toml", "README.md"):
        (tmp_path / "demo" / name).read_bytes().decode("utf-8")
    run = pixlang("run", "pipeline.pxl", cwd=tmp_path / "demo")
    assert run.returncode == 0, run.stdout + run.stderr
    assert "Could not parse" not in run.stderr


def test_a_c_array_export_is_written_as_utf8(project):
    (project / "e.pxl").write_bytes((COMMENT + 'LOAD "in.png"\nGRAYSCALE\nEXPORT_C_ARRAY "img.h" demo gray8\n').encode())
    done = pixlang("run", "e.pxl", cwd=project)
    assert done.returncode == 0, done.stdout + done.stderr
    (project / "img.h").read_bytes().decode("utf-8")
