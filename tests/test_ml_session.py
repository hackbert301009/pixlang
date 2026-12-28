"""Loading models: caching, the optional dependency and the messages for what can go wrong."""
import os
import sys

import cv2
import numpy as np
import onnx_builders as models
import onnxruntime
import pytest
from helpers import pxl_path
from onnx import TensorProto, helper

from pixlang.batch.engine import BatchRunner
from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse

PERSON_BOX = (320, 320, 320, 160)


@pytest.fixture
def model(tmp_path):
    return models.constant(tmp_path / "m.onnx", models.yolo8([(0, PERSON_BOX, 0.9)]))


@pytest.fixture
def sessions(monkeypatch):
    """Every InferenceSession onnxruntime is asked to create."""
    created = []
    real = onnxruntime.InferenceSession

    def counting(*args, **kwargs):
        created.append(args[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(onnxruntime, "InferenceSession", counting)
    return created


def image():
    return np.full((100, 200, 3), 90, np.uint8)


def test_the_test_runner_loads_the_model_once_for_the_whole_dataset(tmp_path, model, sessions):
    from pixlang.testing import run_dataset

    data = tmp_path / "data"
    for folder in ("pass", "fail"):
        (data / folder).mkdir(parents=True)
        for i in range(2):
            cv2.imwrite(str(data / folder / f"s{i}.png"), image())
    pxl = tmp_path / "p.pxl"
    pxl.write_text(f'LOAD $input\nINFER "{pxl_path(model)}"\nCHECK detection_count == 1\n')
    result = run_dataset(pxl, data, repeat=2)
    assert result.images and not result.exit_code == 2
    assert len(sessions) == 1


def test_a_model_is_loaded_once_for_a_whole_repeat_loop(tmp_path, model, sessions):
    cv2.imwrite(str(tmp_path / "scene.png"), image())
    ex = Executor(registry=registry)
    ex.run(parse(f'LOAD "{pxl_path(tmp_path / "scene.png")}"\nREPEAT 3\n  INFER "{pxl_path(model)}"\nEND\n'))
    assert len(sessions) == 1
    assert len(ex.context["stats"]["command_times"]["INFER"]) == 3


def test_a_batch_loads_the_model_once_for_all_its_images(tmp_path, model, sessions):
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"f{i}.png"), image())
    pxl = tmp_path / "p.pxl"
    pxl.write_text(f'LOAD_GLOB "{pxl_path(tmp_path)}/f*.png"\nINFER "{pxl_path(model)}"\nASSERT detection_count == 1\n')
    summary = BatchRunner(parse(pxl.read_text(encoding="utf-8")), registry, pipeline_path=pxl).run()
    assert summary["ok"] == 3
    assert len(sessions) == 1


def test_two_models_each_get_their_own_session(tmp_path, model, sessions):
    other = models.constant(tmp_path / "other.onnx", models.yolo8([(0, PERSON_BOX, 0.9)]))
    ctx = {}
    for path in (model, other, model):
        registry.invoke("INFER", image(), [str(path)], ctx)
    assert len(sessions) == 2


def test_a_model_file_that_changed_is_loaded_again(tmp_path, model, sessions):
    ctx = {}
    first = registry.invoke("INFER", image(), [str(model)], ctx)
    models.constant(model, models.yolo8([(16, PERSON_BOX, 0.9)]))
    stat = model.stat()
    os.utime(model, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))
    second = registry.invoke("INFER", image(), [str(model)], ctx)
    assert len(sessions) == 2
    assert [d["label"] for d in first["detections"]] == ["person"]
    assert [d["label"] for d in second["detections"]] == ["dog"]


def test_the_same_model_through_another_spelling_shares_the_session(tmp_path, model, sessions):
    ctx = {}
    registry.invoke("INFER", image(), [str(model)], ctx)
    registry.invoke("INFER", image(), [str(tmp_path / "." / "m.onnx")], ctx)
    assert len(sessions) == 1


def test_without_onnxruntime_the_error_says_how_to_install_it(tmp_path, model, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(RuntimeError) as caught:
        registry.invoke("INFER", image(), [str(model)], {})
    assert str(caught.value) == ("[INFER] onnxruntime is not installed. "
                                 "Install it with 'pip install onnxruntime' "
                                 "(from a source checkout: 'pip install -e \".[ml]\"')")


def test_a_missing_model_is_reported_with_its_name(tmp_path):
    with pytest.raises(ValueError, match=r"\[INFER\] model file not found: 'nope.onnx'"):
        registry.invoke("INFER", image(), ["nope.onnx"], {})


def test_a_file_that_is_not_a_model_is_reported(tmp_path):
    path = tmp_path / "text.onnx"
    path.write_text("this is not a model")
    with pytest.raises(ValueError, match=r"\[INFER\] cannot load .*text.onnx.* as an ONNX model"):
        registry.invoke("INFER", image(), [str(path)], {})


def test_a_missing_labels_file_is_reported(model):
    with pytest.raises(ValueError, match=r"\[INFER\] cannot read the labels file 'nope.names'"):
        registry.invoke("INFER", image(), [str(model), 0.25, 0.45, "nope.names"], {})


@pytest.mark.parametrize("args", [[1.5], [0.25, -0.1]])
def test_thresholds_outside_zero_to_one_are_refused(model, args):
    with pytest.raises(ValueError, match=r"\[INFER\] (conf|iou) must be between 0 and 1"):
        registry.invoke("INFER", image(), [str(model), *args], {})


def test_inference_needs_an_image():
    with pytest.raises(RuntimeError, match="No image loaded"):
        registry.invoke("INFER", None, ["m.onnx"], {})


def test_an_integer_input_is_explained(tmp_path):
    path = models.echo(tmp_path / "ints.onnx", (1, 3, 32, 32), np.int64)
    with pytest.raises(ValueError, match=r"\[INFER\] the model input is tensor\(int64\)"):
        registry.invoke("INFER", image(), [str(path)], {})


def test_a_model_with_two_inputs_is_explained(tmp_path):
    info = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 3, 8, 8]) for n in "ab"]
    graph = helper.make_graph([helper.make_node("Add", ["a", "b"], ["c"])], "two", info,
                              [helper.make_tensor_value_info("c", TensorProto.FLOAT, [1, 3, 8, 8])])
    path = models.save(helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", models.demo.OPSET)],
        ir_version=models.demo.IR_VERSION), tmp_path / "two.onnx")
    with pytest.raises(ValueError, match=r"\[INFER\] the model has 2 inputs"):
        registry.invoke("INFER", image(), [str(path)], {})


def test_the_pipeline_error_names_the_line_and_the_problem(tmp_path):
    cv2.imwrite(str(tmp_path / "scene.png"), image())
    source = f'LOAD "{pxl_path(tmp_path / "scene.png")}"\nINFER "{pxl_path(tmp_path / "gone.onnx")}"\n'
    with pytest.raises(PixRuntimeError, match=r"line 2.*\[INFER\] model file not found"):
        Executor(registry=registry).run(parse(source))
