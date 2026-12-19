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


CLI = """
import sys
from pixlang.cli import main
sys.exit(main(sys.argv[1:]))
"""


def _project(tmp_path):
    odd_named_file(tmp_path).write_bytes(cv2.imencode(".png", np.full((5, 7), 9, np.uint8))[1].tobytes())
    pipeline = tmp_path / "p.pxl"
    pipeline.write_text('LOAD_GLOB "*.png"\nASSERT mean() > 1\n')
    return pipeline


def test_load_glob_refuses_a_non_utf8_name_without_crashing(tmp_path):
    pipeline = _project(tmp_path)
    done = run_isolated(CLI, "run", str(pipeline))
    assert done.returncode in (1, 2), done.stderr
    assert "not valid UTF-8" in done.stdout + done.stderr


def test_batch_refuses_a_non_utf8_name_without_crashing(tmp_path):
    pipeline = _project(tmp_path)
    done = run_isolated(CLI, "batch", str(pipeline))
    assert done.returncode in (1, 2), done.stderr
    assert "not valid UTF-8" in done.stdout + done.stderr


def test_dataset_with_a_non_utf8_name_is_a_dataset_error(tmp_path):
    for folder in ("pass", "fail"):
        (tmp_path / "set" / folder).mkdir(parents=True)
    odd_named_file(tmp_path / "set" / "pass").write_bytes(
        cv2.imencode(".png", np.full((5, 7), 9, np.uint8))[1].tobytes())
    pipeline = tmp_path / "p.pxl"
    pipeline.write_text('LOAD "x.png"\n')
    done = run_isolated(CLI, "test", str(pipeline), "--dataset", str(tmp_path / "set"))
    assert done.returncode == 2, done.stdout + done.stderr
    assert "not valid UTF-8" in done.stdout + done.stderr
    assert "bad\\udcff.png" in done.stdout + done.stderr


def test_editor_survives_a_non_utf8_workspace_file(tmp_path):
    import pytest
    pytest.importorskip("flask")
    from pixlang.editor.server import create_app
    odd_named_file(tmp_path)
    (tmp_path / "ok.png").write_bytes(cv2.imencode(".png", np.full((5, 7), 9, np.uint8))[1].tobytes())
    app = create_app(tmp_path, token="t", run_timeout=5.0)
    app.config["TESTING"] = True
    with app.test_client() as client:
        client.environ_base["HTTP_X_PIXLANG_TOKEN"] = "t"
        res = client.post("/api/run", json={"code": 'LOAD_GLOB "*.png"'}).get_json()
        assert not res["ok"] and "not valid UTF-8" in res["error"]
        again = client.post("/api/run", json={"code": 'LOAD "ok.png"'}).get_json()
        assert again["ok"]


def test_confine_refuses_a_non_utf8_path(tmp_path):
    import pytest

    from pixlang.commands.confine import PathConfinementError, confine
    bad = odd_named_file(tmp_path)
    with pytest.raises(PathConfinementError, match="not valid UTF-8"):
        confine(bad, [tmp_path])


def test_an_image_that_does_not_decode_is_an_error_for_that_image(tmp_path):
    from inspection_data import BAR_PIPELINE, make_bars

    from pixlang.executor.results import Verdict
    from pixlang.testing import run_dataset
    bars = make_bars(tmp_path / "bars", good=(60,), bad=())
    (bars / "pass" / "broken.png").write_bytes(b"not a png at all")
    (bars / "pass" / "empty.png").write_bytes(b"")
    result = run_dataset(BAR_PIPELINE, bars)
    by_name = {i.sample.name: i for i in result.images}
    assert by_name["broken.png"].report.verdict is Verdict.ERROR
    assert by_name["empty.png"].report.verdict is Verdict.ERROR
    assert by_name["bar_00_w60.png"].matched
    assert result.exit_code == 2
