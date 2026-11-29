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
