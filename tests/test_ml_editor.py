"""The editor lists the ML commands, runs INFER inside its workspace and refuses models outside it."""
import os

import cv2
import numpy as np
import onnx_builders as models
import pytest
from helpers import pxl_path, symlink

pytest.importorskip("flask")

from pixlang.editor.server import create_app  # noqa: E402

TOKEN = "ml-token"
OUTSIDE_MSG = "outside the editor workspace"
ML_COMMANDS = ["CLASSIFY_TO_VARS", "CROP_DETECTION", "DETECTIONS_TO_VARS", "DRAW_DETECTIONS",
               "FILTER_DETECTIONS", "INFER"]


@pytest.fixture
def dirs(tmp_path):
    ws, outside = tmp_path / "ws", tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    cv2.imwrite(str(ws / "in.png"), np.full((100, 200, 3), 90, np.uint8))
    tensor = models.yolo8([(0, (320, 320, 320, 160), 0.9)])
    models.constant(ws / "m.onnx", tensor)
    models.constant(outside / "m.onnx", tensor)
    (outside / "my.names").write_text("thing\n")
    return ws, outside


@pytest.fixture
def client(dirs):
    app = create_app(dirs[0], token=TOKEN, run_timeout=20.0)
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.environ_base["HTTP_X_PIXLANG_TOKEN"] = TOKEN
        yield c


def run(client, code):
    return client.post("/api/run", json={"code": code}).get_json()


def test_the_ml_commands_are_listed_in_their_category(client):
    listed = {c["name"]: c for c in client.get("/api/language").get_json()["commands"]}
    assert sorted(n for n, c in listed.items() if c["category"] == "ML") == ML_COMMANDS
    assert listed["INFER"]["usage"].startswith("INFER <model:str>")
    assert [(p["name"], p["optional"]) for p in listed["INFER"]["params"]] == [
        ("model", False), ("conf", True), ("iou", True), ("labels", True)]
    assert listed["DETECTIONS_TO_VARS"]["defines"][0] == "{prefix}_count"


def test_a_model_inside_the_workspace_runs(client):
    res = run(client, 'LOAD "in.png"\nINFER "m.onnx"\nDRAW_DETECTIONS\nASSERT detection_count == 1')
    assert res["ok"], res["error"]


def test_the_variables_of_detections_to_vars_are_usable_in_the_same_run(client):
    code = ('LOAD "in.png"\nINFER "m.onnx"\nDETECTIONS_TO_VARS\n'
            'ASSERT $det_count == 1\nASSERT $det_best_label == "person"')
    res = run(client, code)
    assert res["ok"], res["error"]


@pytest.mark.parametrize("stmt", ['INFER "{out}/m.onnx"', 'INFER "../outside/m.onnx"',
                                  'INFER "m.onnx" 0.25 0.45 "{out}/my.names"'])
def test_a_model_or_labels_file_outside_the_workspace_is_refused(client, dirs, stmt):
    res = run(client, 'LOAD "in.png"\n' + stmt.format(out=pxl_path(dirs[1])))
    assert not res["ok"]
    assert OUTSIDE_MSG in res["error"]
    assert res["error_info"]["line"] == 2


def test_a_symlinked_model_pointing_out_is_refused(client, dirs):
    ws, outside = dirs
    symlink(outside / "m.onnx", ws / "link.onnx")
    res = run(client, 'LOAD "in.png"\nINFER "link.onnx"')
    assert not res["ok"] and OUTSIDE_MSG in res["error"]
