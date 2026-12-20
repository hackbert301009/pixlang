"""Tiny ONNX models for the ML tests; importing this module skips the tests without onnx."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from onnx import helper  # noqa: E402

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "make_demo_onnx.py"
_spec = importlib.util.spec_from_file_location("make_demo_onnx", SCRIPT)
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)


def save(model, path: Path) -> Path:
    onnx.save(model, str(path))
    return path


def constant(path: Path, output: np.ndarray, input_shape=demo.INPUT_SHAPE) -> Path:
    return save(demo.constant_model(output, input_shape), path)


def echo(path: Path, shape, dtype=np.float32) -> Path:
    """A model that returns its input, so a test can see what INFER fed it."""
    elem = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    graph = helper.make_graph(
        [helper.make_node("Identity", ["images"], ["output0"])], "echo",
        [helper.make_tensor_value_info("images", elem, list(shape))],
        [helper.make_tensor_value_info("output0", elem, list(shape))])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", demo.OPSET)], ir_version=demo.IR_VERSION)
    return save(model, path)


def yolo8(detections, class_count=80, candidates=20) -> np.ndarray:
    """``detections`` rows are (class id, (cx, cy, w, h), confidence) in network pixels."""
    return demo.yolo_tensor(detections, class_count, candidates)


def endless_loop(path: Path, trips: int = 2 ** 40) -> Path:
    """A model whose only node is a Loop with a huge trip count: it runs until it is terminated."""
    one = helper.make_tensor("one", onnx.TensorProto.FLOAT, [1], [1.0])
    body = helper.make_graph(
        [helper.make_node("Identity", ["cond_in"], ["cond_out"]),
         helper.make_node("Add", ["v_in", "one"], ["v_out"])], "body",
        [helper.make_tensor_value_info("iter", onnx.TensorProto.INT64, []),
         helper.make_tensor_value_info("cond_in", onnx.TensorProto.BOOL, []),
         helper.make_tensor_value_info("v_in", onnx.TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("cond_out", onnx.TensorProto.BOOL, []),
         helper.make_tensor_value_info("v_out", onnx.TensorProto.FLOAT, [1])],
        [one])

    def constant(name, array):
        return helper.make_node("Constant", [], [name], value=onnx.numpy_helper.from_array(array))

    graph = helper.make_graph(
        [constant("trips", np.array(trips, np.int64)), constant("go", np.array(True)),
         constant("start", np.zeros(1, np.float32)),
         helper.make_node("Loop", ["trips", "go", "start"], ["output0"], body=body)], "loop",
        [helper.make_tensor_value_info("images", onnx.TensorProto.FLOAT, list(demo.INPUT_SHAPE))],
        [helper.make_tensor_value_info("output0", onnx.TensorProto.FLOAT, [1])])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", demo.OPSET)], ir_version=demo.IR_VERSION)
    return save(model, path)


def amplifier(path: Path, dims=(1, 3, 20000, 20000)) -> Path:
    """A tiny model whose single ConstantOfShape node produces an enormous output."""
    shape = onnx.numpy_helper.from_array(np.array(dims, np.int64))
    zero = onnx.numpy_helper.from_array(np.zeros(1, np.float32))
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["shape"], value=shape),
         helper.make_node("ConstantOfShape", ["shape"], ["output0"], value=zero)], "amplifier",
        [helper.make_tensor_value_info("images", onnx.TensorProto.FLOAT, list(demo.INPUT_SHAPE))],
        [helper.make_tensor_value_info("output0", onnx.TensorProto.FLOAT, None)])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", demo.OPSET)], ir_version=demo.IR_VERSION)
    return save(model, path)


CLASSIFIER_SIZE = 32


def colour_classifier(path: Path, class_count: int = 3, gain: float = 10.0) -> Path:
    """A softmax classifier on the mean colour: class 0 is red, 1 green, 2 blue, further classes score 0.

    The image is averaged per channel, a weight matrix turns the three means
    (0..1, RGB) into one logit per class, and Softmax makes them probabilities,
    so the graph is a real classifier whose answer depends on the picture.
    """
    weights = np.zeros((3, class_count), np.float32)
    for channel in range(min(3, class_count)):
        weights[channel, channel] = gain

    def constant(name, array):
        return helper.make_node("Constant", [], [name], value=onnx.numpy_helper.from_array(array))

    graph = helper.make_graph(
        [constant("weights", weights),
         helper.make_node("ReduceMean", ["images"], ["means"], axes=[2, 3], keepdims=0),
         helper.make_node("MatMul", ["means", "weights"], ["logits"]),
         helper.make_node("Softmax", ["logits"], ["output0"], axis=1)], "colour_classifier",
        [helper.make_tensor_value_info(
            "images", onnx.TensorProto.FLOAT, [1, 3, CLASSIFIER_SIZE, CLASSIFIER_SIZE])],
        [helper.make_tensor_value_info("output0", onnx.TensorProto.FLOAT, [1, class_count])])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", demo.OPSET)], ir_version=demo.IR_VERSION)
    return save(model, path)
