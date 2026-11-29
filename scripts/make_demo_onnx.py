"""Write a tiny ONNX "detector" for trying out INFER without downloading a model.

The file is NOT a trained network. Its graph is a single Constant node that
returns the same hand-written YOLOv8-style tensor whatever image it is given:
a person, a dog and one candidate below the default confidence threshold. It
exercises the whole pipeline (letterboxing, decoding, NMS, drawing), but the
boxes say nothing about the picture you feed it.

    python scripts/make_demo_onnx.py models/demo_detector.onnx
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# Old enough for onnxruntime 1.17, which rejects models newer than its own IR
IR_VERSION = 8
OPSET = 13

INPUT_SIZE = 640
INPUT_SHAPE = (1, 3, INPUT_SIZE, INPUT_SIZE)
CLASS_COUNT = 80
CANDIDATES = 100
PERSON, DOG, CAT = 0, 16, 15

# class id, (cx, cy, w, h) in input pixels, confidence
DEMO_DETECTIONS = (
    (PERSON, (200.0, 320.0, 160.0, 400.0), 0.90),
    (DOG, (480.0, 400.0, 200.0, 150.0), 0.75),
    (CAT, (320.0, 100.0, 80.0, 80.0), 0.10),
)


def yolo_tensor(detections=DEMO_DETECTIONS, class_count: int = CLASS_COUNT,
                candidates: int = CANDIDATES) -> np.ndarray:
    """A ``[1, 4 + class_count, candidates]`` tensor with one column per detection."""
    out = np.zeros((1, 4 + class_count, candidates), np.float32)
    for column, (class_id, box, confidence) in enumerate(detections):
        out[0, :4, column] = box
        out[0, 4 + class_id, column] = confidence
    return out


def constant_model(output: np.ndarray, input_shape: Sequence[int] = INPUT_SHAPE) -> onnx.ModelProto:
    value = numpy_helper.from_array(output, name="value")
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["output0"], value=value)],
        "constant_detector",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, list(input_shape))],
        [helper.make_tensor_value_info(
            "output0", helper.np_dtype_to_tensor_dtype(output.dtype), list(output.shape))])
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=IR_VERSION)


def write_demo_detector(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(constant_model(yolo_tensor()), str(path))
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="where to write the .onnx file")
    args = parser.parse_args(argv)
    print(f"wrote {write_demo_detector(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
