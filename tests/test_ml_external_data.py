"""A model in the workspace must not pull a file from outside it through its external data.

onnxruntime before 1.24.1 follows an initializer's ``location`` to any path; the editor
therefore refuses such a model on those versions, and the CLI keeps running it.
"""
import cv2
import numpy as np
import onnx_builders as models
import pytest
from helpers import pxl_path
from onnx import TensorProto, helper
from onnx.external_data_helper import set_external_data

import pixlang.commands.ml as ml

pytest.importorskip("flask")

from pixlang.editor.server import create_app  # noqa: E402

TOKEN = "ext-data-token"
TENSOR = models.yolo8([(0, (320, 320, 320, 160), 0.9)])


def external_model(path, location):
    """A detector whose output is an initializer stored in the file *location* names."""
    value = TensorProto(name="value", data_type=TensorProto.FLOAT, dims=list(TENSOR.shape))
    value.raw_data = TENSOR.tobytes()
    set_external_data(value, location=location, offset=0, length=TENSOR.nbytes)
    value.ClearField("raw_data")
    value.data_location = TensorProto.EXTERNAL
    graph = helper.make_graph(
        [helper.make_node("Identity", ["value"], ["output0"])], "external",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, list(models.demo.INPUT_SHAPE))],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(TENSOR.shape))],
        initializer=[value])
    return models.save(helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", models.demo.OPSET)],
        ir_version=models.demo.IR_VERSION), path)


@pytest.fixture
def dirs(tmp_path):
    ws, outside = tmp_path / "ws", tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    cv2.imwrite(str(ws / "in.png"), np.full((100, 200, 3), 90, np.uint8))
    (outside / "weights.bin").write_bytes(TENSOR.tobytes())
    (ws / "weights.bin").write_bytes(TENSOR.tobytes())
    external_model(ws / "ext.onnx", "../outside/weights.bin")
    external_model(ws / "ext_abs.onnx", pxl_path(outside / "weights.bin"))
    external_model(ws / "local.onnx", "weights.bin")
    models.constant(ws / "plain.onnx", TENSOR)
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


@pytest.fixture
def old_onnxruntime(monkeypatch):
    monkeypatch.setattr("onnxruntime.__version__", "1.19.2")


@pytest.mark.parametrize("model", ["ext.onnx", "ext_abs.onnx", "local.onnx"])
def test_external_data_is_refused_on_an_old_onnxruntime(client, old_onnxruntime, model):
    res = run(client, f'LOAD "in.png"\nINFER "{model}"\nASSERT detection_count == 1')
    assert not res["ok"]
    assert "1.19.2" in res["error"] and "1.24.1" in res["error"]
    assert "pixlang run" in res["error"] and "Python 3.11" in res["error"]
    assert res["error_info"]["line"] == 2


@pytest.mark.parametrize("model", ["ext.onnx", "ext_abs.onnx"])
def test_a_file_outside_the_workspace_is_never_read_whatever_the_version(client, model):
    res = run(client, f'LOAD "in.png"\nINFER "{model}"\nASSERT detection_count == 1')
    assert not res["ok"]


def test_a_model_without_external_data_still_runs_on_an_old_onnxruntime(client, old_onnxruntime):
    res = run(client, 'LOAD "in.png"\nINFER "plain.onnx"\nASSERT detection_count == 1')
    assert res["ok"], res["error"]


def test_the_cli_runs_a_model_with_external_data_on_an_old_onnxruntime(dirs, old_onnxruntime):
    ws, _ = dirs
    ctx = {}
    assert ml._session(ctx, str(ws / "local.onnx"))[0] is not None


@pytest.mark.parametrize("version,expected", [
    ("1.19.2", (1, 19, 2)), ("1.24.1", (1, 24, 1)), ("1.25.0.dev20250101", (1, 25, 0)),
    ("2.0", (2, 0)), ("weird", ()),
])
def test_versions_are_read_leniently(version, expected):
    assert ml._version_tuple(version) == expected


def test_the_key_is_found_across_a_chunk_boundary(tmp_path, old_onnxruntime, monkeypatch):
    monkeypatch.setattr(ml, "SCAN_CHUNK_BYTES", 16)
    path = tmp_path / "m.onnx"
    path.write_bytes(b"x" * 13 + b"location" + b"y" * 40)

    class Ort:
        __version__ = "1.19.2"

    with pytest.raises(ml.CommandError, match="external data"):
        ml._refuse_external_data(Ort, "m.onnx", path)
