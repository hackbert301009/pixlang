# pixlang/commands/ml.py
"""
Object detection and classification with ONNX models.

INFER runs a model and leaves the image alone; what it found travels in the
image metadata as ``detections`` (boxes in the pixels of the image INFER saw).
The other commands filter, draw, crop and summarise that list. onnxruntime is
an optional dependency, imported when INFER first runs.
"""
from __future__ import annotations

import colorsys
import math
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .builtin import CATEGORIES, _color, _color_canvas, _command, _match_channels, _put_text
from .cancel import RunCancelled, cancel_event, check_cancel
from .errors import CommandError
from .image import require_image, to_u8, unwrap, where, wrap
from .limits import check_array, check_elements
from .metrology import MISSING, _mark_missing
from .registry import CommandRegistry

CATEGORIES.update({
    "INFER": "ML", "DRAW_DETECTIONS": "ML", "FILTER_DETECTIONS": "ML",
    "CROP_DETECTION": "ML", "DETECTIONS_TO_VARS": "ML", "CLASSIFY_TO_VARS": "ML",
})

SESSIONS_KEY = "_onnx_sessions"
FIRST_SAFE_ORT = (1, 24, 1)          # first release that rejects external-data paths outside the model's folder
EXTERNAL_DATA_KEY = b"location"      # the key of an initializer's external-data entry
SCAN_CHUNK_BYTES = 1 << 20
INSTALL_HINT = ("onnxruntime is not installed. Install it with 'pip install onnxruntime' "
                "(from a source checkout: 'pip install -e \".[ml]\"')")
ORT_LOG_ERRORS_ONLY = 3

PAD_VALUE = 114                  # the gray YOLO training pads with
PAD_MULTIPLE = 32                # the largest stride of the usual detectors
MAX_DYNAMIC_SIDE = 1280
MAX_CANDIDATES = 3000            # kept for NMS, best first, so a noisy tensor stays cheap
MAX_DETECTIONS = 300
TOP_CLASSES = 5
# a probability that rounding pushed just past 0 or 1 is still a probability, not a logit
RANGE_TOLERANCE = 1e-6
CLASS_RANKS = 3                  # ranked classes CLASSIFY_TO_VARS writes, best first
CONFIDENCE_DIGITS = 4
NORMALISED_TOLERANCE = 1e-3
IMAGE_CHANNELS = (1, 3)
NMS_COLUMNS = 6                  # x1 y1 x2 y2 score class
COCO_CLASS_COUNT = 80
YOLOV8_COCO_CHANNELS = 4 + COCO_CLASS_COUNT
YOLOV5_COCO_CHANNELS = 5 + COCO_CLASS_COUNT
VALUE_SCALE = 255.0
MAX_LABEL_BYTES = 1024 * 1024
MAX_LABEL_LINES = 10_000

ONNX_ITEMSIZES = {
    "float": 4, "float16": 2, "double": 8, "bfloat16": 2, "bool": 1,
    "int8": 1, "uint8": 1, "int16": 2, "uint16": 2, "int32": 4, "uint32": 4,
    "int64": 8, "uint64": 8,
}

ONNX_DTYPES = {
    "tensor(float)": np.float32, "tensor(float16)": np.float16,
    "tensor(double)": np.float64, "tensor(uint8)": np.uint8,
}

COCO_LABELS = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)

BOX_HUE_STEP = 0.618033988749895     # golden ratio: neighbouring class ids get distant hues
BOX_SATURATION = 0.85
CHIP_FONT = cv2.FONT_HERSHEY_SIMPLEX
CHIP_SCALE = 0.5
CHIP_TEXT_THICKNESS = 1
CHIP_PADDING_PX = 3
DARK_TEXT_LUMINANCE = 140.0          # chips brighter than this get black text
VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class InputSpec:
    name: str
    dtype: Any
    channels: int
    channels_first: bool
    batched: bool
    size: Optional[Tuple[int, int]]      # (height, width); None when the model takes any size


@dataclass(frozen=True)
class Letterbox:
    scale: float
    pad_x: int
    pad_y: int


@dataclass(frozen=True)
class Candidates:
    corners: np.ndarray                  # (n, 4) x1 y1 x2 y2 in network pixels
    scores: np.ndarray
    classes: np.ndarray
    class_count: Optional[int]


def _import_onnxruntime():
    try:
        import onnxruntime
        from onnxruntime.capi import onnxruntime_pybind11_state
    except ImportError:
        raise RuntimeError(f"[INFER] {INSTALL_HINT}") from None
    errors = tuple(v for v in vars(onnxruntime_pybind11_state).values()
                   if isinstance(v, type) and issubclass(v, Exception)
                   and v.__module__ == onnxruntime_pybind11_state.__name__)
    return onnxruntime, errors


def _version_tuple(text: str) -> Tuple[int, ...]:
    parts = []
    for piece in text.split(".")[:3]:
        digits = re.match(r"\d+", piece)
        if digits is None:
            break
        parts.append(int(digits.group()))
    return tuple(parts)


def _refuse_external_data(ort, model: str, path: Path) -> None:
    """Stop a model in the editor from naming a data file outside the workspace.

    onnxruntime before 1.24.1 follows the ``location`` of an initializer's external data to
    any path, so a model inside the workspace could feed a file from anywhere into a result
    the pipeline then shows. A model can only do that when the file holds the key
    ``location``, so the scan leaves every other model usable on an old onnxruntime.
    """
    if _version_tuple(ort.__version__) >= FIRST_SAFE_ORT:
        return
    with open(path, "rb") as handle:
        tail = b""
        while True:
            chunk = handle.read(SCAN_CHUNK_BYTES)
            if not chunk:
                return
            if EXTERNAL_DATA_KEY in tail + chunk:
                break
            tail = chunk[-len(EXTERNAL_DATA_KEY):]
    raise CommandError(
        "INFER", f"{model!r} refers to external data, and onnxruntime {ort.__version__} would read "
                 f"it from any path; the editor needs onnxruntime "
                 f"{'.'.join(map(str, FIRST_SAFE_ORT))} or newer for such a model (Python 3.11 "
                 f"or newer) or a model that holds its weights itself. `pixlang run` still runs it")


def _session(ctx: dict, model: str):
    ort, ort_errors = _import_onnxruntime()
    path = Path(model)
    if not path.is_file():
        raise CommandError("INFER", f"model file not found: {model!r} ({where(model)})")
    key = str(path.resolve())
    stamp = path.stat().st_mtime_ns
    cache = ctx.setdefault(SESSIONS_KEY, {})
    cached = cache.get(key)
    if cached is not None and cached[0] == stamp:
        return cached[1], ort_errors
    if ctx.get("path_guard") is not None:
        _refuse_external_data(ort, model, path)
    options = ort.SessionOptions()
    options.log_severity_level = ORT_LOG_ERRORS_ONLY
    # Folding runs at load time, before any output shape can be checked; older
    # releases fold a ConstantOfShape of any size and exhaust memory right there.
    options.add_session_config_entry("optimization.disable_specified_optimizers", "ConstantFolding")
    try:
        session = ort.InferenceSession(key, sess_options=options,
                                       providers=["CPUExecutionProvider"])
    except ort_errors as exc:
        raise CommandError("INFER", f"cannot load {model!r} as an ONNX model: "
                                    f"{_first_line(exc)}") from None
    cache[key] = (stamp, session)
    return session, ort_errors


WATCH_INTERVAL_S = 0.1       # how often the watcher looks at the run's cancel event


def _run_model(ort, session, ort_errors, feed: dict, ctx: dict):
    """``session.run`` that stops when the run is cancelled.

    onnxruntime checks ``RunOptions.terminate`` between nodes and inside
    ``Loop`` iterations, so a watcher thread can end a model that would
    otherwise run for hours. A single huge node still finishes first.
    """
    check_cancel(ctx)
    event = cancel_event(ctx)
    options = ort.RunOptions()
    finished = threading.Event()

    def watch() -> None:
        while not finished.is_set():
            if event.wait(WATCH_INTERVAL_S):
                options.terminate = True
                return

    watcher = None
    if event is not None:
        watcher = threading.Thread(target=watch, name="pixlang-infer-watch", daemon=True)
        watcher.start()
    try:
        return session.run(None, feed, run_options=options)
    except ort_errors:
        if event is not None and event.is_set():
            raise RunCancelled("Run cancelled (time limit reached)") from None
        raise
    finally:
        finished.set()
        if watcher is not None:
            watcher.join()


def _first_line(exc: BaseException) -> str:
    lines = str(exc).strip().splitlines()
    return lines[0] if lines else type(exc).__name__


def _check_declared_outputs(session) -> None:
    """Refuse a model whose declared output shapes already need more than the array limits.

    Only fully static shapes can be judged before the run; see the INFER
    documentation for what stays unbounded.
    """
    for declared in session.get_outputs():
        kind = declared.type[len("tensor("):-1] if declared.type.startswith("tensor(") else ""
        itemsize = ONNX_ITEMSIZES.get(kind)
        shape = declared.shape
        if itemsize is None or not shape or not all(isinstance(d, int) and d >= 0 for d in shape):
            continue
        check_elements("INFER", f"the model's output {declared.name!r} {list(shape)}",
                       math.prod(shape), itemsize)


def _input_spec(session) -> InputSpec:
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise CommandError("INFER", f"the model has {len(inputs)} inputs; "
                                    "only models with a single image input are supported")
    declared = inputs[0]
    shape = list(declared.shape)
    dtype = ONNX_DTYPES.get(declared.type)
    if dtype is None:
        raise CommandError("INFER", f"the model input is {declared.type}; supported: "
                                    f"{', '.join(ONNX_DTYPES)}")
    if len(shape) not in (3, 4):
        raise CommandError("INFER", f"the model input has shape {shape}; "
                                    "expected an image tensor of rank 3 or 4")
    first, middle, last = shape[-3:]
    if first in IMAGE_CHANNELS:
        channels_first, channels, spatial = True, first, (middle, last)
    elif last in IMAGE_CHANNELS:
        channels_first, channels, spatial = False, last, (first, middle)
    else:
        raise CommandError("INFER", f"the model input has shape {shape}; expected 1 or 3 "
                                    "channels, either first (NCHW) or last (NHWC)")
    static = all(isinstance(d, int) and d > 0 for d in spatial)
    return InputSpec(declared.name, dtype, channels, channels_first, len(shape) == 4,
                     (int(spatial[0]), int(spatial[1])) if static else None)


def _round_up(value: int, multiple: int) -> int:
    return int(math.ceil(value / multiple) * multiple)


def _letterbox(img: np.ndarray, spec: InputSpec) -> Tuple[np.ndarray, Letterbox]:
    """Scale to fit and centre on a gray canvas; returns HWC uint8 and how it was placed."""
    height, width = img.shape[:2]
    if spec.size is not None:
        target_h, target_w = spec.size
        scale = min(target_h / height, target_w / width)
    else:
        scale = min(1.0, MAX_DYNAMIC_SIDE / max(height, width))
    new_h = max(1, round(height * scale))
    new_w = max(1, round(width * scale))
    if spec.size is None:
        target_h, target_w = _round_up(new_h, PAD_MULTIPLE), _round_up(new_w, PAD_MULTIPLE)
    check_array("INFER", target_h, target_w, spec.channels, np.dtype(spec.dtype).itemsize)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_h, target_w, spec.channels), PAD_VALUE, np.uint8)
    top, left = (target_h - new_h) // 2, (target_w - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized.reshape(new_h, new_w, spec.channels)
    return canvas, Letterbox(scale, left, top)


def _preprocess(img: np.ndarray, spec: InputSpec) -> Tuple[np.ndarray, Letterbox]:
    prepared = _match_channels(to_u8(img), spec.channels)
    if spec.channels == 3:
        prepared = cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB)
    canvas, placement = _letterbox(prepared, spec)
    if spec.dtype == np.uint8:
        tensor = canvas
    else:
        tensor = (canvas.astype(np.float32) / VALUE_SCALE).astype(spec.dtype)
    if spec.channels_first:
        tensor = tensor.transpose(2, 0, 1)
    if spec.batched:
        tensor = tensor[np.newaxis]
    return np.ascontiguousarray(tensor), placement


def read_labels(path: str) -> List[str]:
    try:
        with open(path, "rb") as handle:
            raw = handle.read(MAX_LABEL_BYTES + 1)
        text = raw.decode("utf-8-sig")
    except (OSError, UnicodeDecodeError):
        raise CommandError("INFER", f"cannot read the labels file {path!r} as UTF-8 text") from None
    if len(raw) > MAX_LABEL_BYTES:
        raise CommandError("INFER", f"the labels file {path!r} is larger than "
                                    f"{MAX_LABEL_BYTES // 1024} KiB; it should hold one class name per line")
    # str.splitlines also breaks at U+2028, \x0b, \x1c and others, which would shift every later class number
    lines = re.split(r"\r?\n", text)
    if len(lines) > MAX_LABEL_LINES:
        raise CommandError("INFER", f"the labels file {path!r} has more than {MAX_LABEL_LINES} lines")
    names = [line.strip() for line in lines]
    while names and not names[-1]:
        names.pop()
    # A blank name would read as "no class" while still taking a class number.
    for number, name in enumerate(names, 1):
        if not name:
            raise CommandError("INFER", f"line {number} is blank in the labels file {path!r}; "
                                        "every class needs a name, one per line")
    return names


def _label(class_id: int, names: Sequence[str]) -> str:
    return names[class_id] if 0 <= class_id < len(names) else f"class_{class_id}"


def _layout(shape: Tuple[int, int], label_count: int) -> Optional[Tuple[str, bool]]:
    """``(kind, channels_first)`` of a two-dimensional detector output.

    The channel dimension is the one matching the labels file, else the one of
    the 80-class models, else the shorter one: a tensor with fewer candidates
    than channels is therefore misread.
    """
    rows, cols = shape
    sizes = [(4 + label_count, "v8"), (5 + label_count, "v5")] if label_count else []
    sizes += [(YOLOV8_COCO_CHANNELS, "v8"), (YOLOV5_COCO_CHANNELS, "v5")]
    for channels, kind in sizes:
        if cols == channels:
            return kind, False
        if rows == channels:
            return kind, True
    if cols == NMS_COLUMNS:
        return "nms", False
    if min(rows, cols) < 5:
        return None
    return "v8", rows < cols


def _candidates(table: np.ndarray, kind: str, conf: float,
                input_size: Tuple[int, int]) -> Candidates:
    """Rows above *conf* of an ``(n, channels)`` table, as corner boxes in network pixels."""
    if kind == "nms":
        scores, classes, class_count = table[:, 4], table[:, 5].astype(np.int64), None
    elif kind == "v8":
        per_class = table[:, 4:]
        classes = per_class.argmax(axis=1)
        scores = per_class.max(axis=1)
        class_count = per_class.shape[1]
    else:
        per_class = table[:, 5:]
        classes = per_class.argmax(axis=1)
        scores = table[:, 4] * per_class.max(axis=1)
        class_count = per_class.shape[1]
    keep = np.isfinite(table[:, :4]).all(axis=1) & (scores >= conf)
    boxes = table[keep, :4].astype(np.float64)
    if boxes.size and boxes.max() <= 1.0 + NORMALISED_TOLERANCE:
        height, width = input_size
        boxes = boxes * np.array([width, height, width, height])
    if kind != "nms":
        centre, size = boxes[:, :2], boxes[:, 2:]
        boxes = np.hstack([centre - size / 2, centre + size / 2])
    return Candidates(boxes, scores[keep].astype(np.float64), classes[keep], class_count)


def _suppress(found: Candidates, iou: float) -> np.ndarray:
    """Indices that survive class-wise non-maximum suppression, best score first."""
    order = np.argsort(-found.scores, kind="stable")[:MAX_CANDIDATES]
    if not order.size:
        return order
    corners = found.corners
    # moving each class far from the others makes one pass equal to per-class suppression
    span = float(corners.max() - corners.min()) + 1.0
    shifted = corners + (found.classes.astype(np.float64) * span)[:, None]
    areas = (shifted[:, 2] - shifted[:, 0]) * (shifted[:, 3] - shifted[:, 1])
    kept: List[int] = []
    while order.size and len(kept) < MAX_DETECTIONS:
        best, rest = order[0], order[1:]
        kept.append(int(best))
        overlap_w = np.minimum(shifted[best, 2], shifted[rest, 2]) - np.maximum(
            shifted[best, 0], shifted[rest, 0])
        overlap_h = np.minimum(shifted[best, 3], shifted[rest, 3]) - np.maximum(
            shifted[best, 1], shifted[rest, 1])
        inter = np.clip(overlap_w, 0, None) * np.clip(overlap_h, 0, None)
        union = areas[best] + areas[rest] - inter
        order = rest[inter <= iou * np.maximum(union, np.finfo(np.float64).tiny)]
    return np.array(kept, dtype=np.int64)


def _detections(found: Candidates, picked: np.ndarray, placement: Letterbox,
                image_size: Tuple[int, int], names: Sequence[str]) -> List[dict]:
    height, width = image_size
    shift = np.array([placement.pad_x, placement.pad_y] * 2)
    corners = (found.corners[picked] - shift) / placement.scale
    corners = np.clip(corners, 0, [width, height, width, height])
    boxes = np.rint(corners).astype(np.int64)
    out = []
    for (x1, y1, x2, y2), index in zip(boxes, picked):
        if x2 <= x1 or y2 <= y1:
            continue
        class_id = int(found.classes[index])
        out.append({"class_id": class_id, "label": _label(class_id, names),
                    "confidence": round(float(found.scores[index]), CONFIDENCE_DIGITS),
                    "bbox": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)]})
    return out


def _confidences(scores: np.ndarray) -> np.ndarray:
    """Scores inside 0..1 are kept as they are, anything else is a logit vector and gets a softmax.

    The sum is not a usable test: multi-label (sigmoid) outputs do not sum to 1, and
    quantised or fp16 probabilities drift from it. Non-finite scores stay NaN.

    Logits that happen to all lie in 0..1 (``[0.2, 0.9]``) cannot be told from probabilities and
    are kept as they are, which overstates their confidence; put a softmax into the model graph.
    """
    if not np.all(np.isfinite(scores)):
        return np.full(scores.shape, math.nan)
    if scores.min() >= -RANGE_TOLERANCE and scores.max() <= 1 + RANGE_TOLERANCE:
        return np.clip(scores, 0.0, 1.0)
    exp = np.exp(scores - scores.max())
    return exp / exp.sum()


def _classification(scores: np.ndarray, names: Sequence[str]) -> List[dict]:
    scores = _confidences(scores)
    best = np.argsort(-scores, kind="stable")[:TOP_CLASSES]
    return [{"class_id": int(i), "label": _label(int(i), names),
             "confidence": round(float(scores[i]), CONFIDENCE_DIGITS)} for i in best]


def _read_output(output: np.ndarray, conf: float, iou: float, input_size: Tuple[int, int],
                 placement: Letterbox, image_size: Tuple[int, int],
                 label_names: Sequence[str]) -> Tuple[List[dict], Optional[List[dict]], str]:
    """``(detections, classification, note)`` for the model's first output."""
    values = np.asarray(output, dtype=np.float32)
    flat = values.squeeze()
    if values.ndim in (1, 2, 4) and flat.ndim <= 1 and flat.size >= 1:
        return [], _classification(np.atleast_1d(flat).astype(np.float64), label_names), ""
    table = values[0] if values.ndim == 3 else values
    layout = _layout(table.shape, len(label_names)) if table.ndim == 2 else None
    if layout is None:
        return [], None, f"output of shape {list(values.shape)} is not recognised as detections"
    kind, channels_first = layout
    found = _candidates(table.T if channels_first else table, kind, conf, input_size)
    if found.class_count == COCO_CLASS_COUNT and not label_names:
        label_names = COCO_LABELS
    return _detections(found, _suppress(found, iou), placement, image_size, label_names), None, ""


def _check_probability(cmd: str, name: str, value: float) -> float:
    if not 0.0 <= value <= 1.0:
        raise CommandError(cmd, f"{name} must be between 0 and 1, got {value}")
    return value


def _detections_of(cmd: str, meta: dict) -> List[dict]:
    if "detections" not in meta:
        raise CommandError(
            cmd, "the image has no detections: run INFER first, and after any command "
                 "that moves pixels (RESIZE, CROP, ROTATE, ...), because those drop them")
    return meta["detections"]


def box_color(class_id: int) -> Tuple[int, int, int]:
    """BGR in 8-bit units, the same for a class every time."""
    hue = (class_id * BOX_HUE_STEP) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, BOX_SATURATION, 1.0)
    return int(blue * 255), int(green * 255), int(red * 255)


def _text_color(background: Tuple[int, int, int]) -> Tuple[int, int, int]:
    blue, green, red = background
    luminance = 0.114 * blue + 0.587 * green + 0.299 * red
    return (0, 0, 0) if luminance > DARK_TEXT_LUMINANCE else (255, 255, 255)


def _by_confidence(detections: List[dict]) -> List[dict]:
    return sorted(detections, key=lambda d: -d["confidence"])


def register(r: CommandRegistry) -> None:
    @_command(r, "INFER", paths={"model": "read", "labels": "read"})
    def cmd_infer(image, model: str, conf: float = 0.25, iou: float = 0.45,
                  labels: str = None, _ctx: dict = None):
        """INFER model [conf] [iou] [labels]  — run an ONNX detector or classifier; boxes go to the image's detections.

        Reads the model's input (NCHW or NHWC, float32/float16/float64/uint8, 1 or
        3 channels) and prepares the image to match: BGR to RGB, 0..1 scaling,
        letterboxed to a fixed input size or padded to a multiple of 32 for a
        model that takes any size. Understands YOLOv8/v11 [1, 4+classes, N] (also
        transposed), YOLOv5 [1, N, 5+classes] and already-suppressed
        [N, 6] rows (x1 y1 x2 y2 score class). A single score vector becomes the
        top-5 "classification". With fewer candidates than channels the layout is
        guessed wrong: pass labels (one name per line) or use a model with more.

        A model is code: run only models you trust. Declared output shapes above
        the array limits are refused and the run stops when it is cancelled, but
        memory a model allocates for undeclared sizes during the run is not bounded.

        The image is not changed. Metadata: detections (class_id, label,
        confidence, bbox [x, y, w, h] in image pixels), inference, outputs.

        Args:
            model: path of the .onnx model.
            conf: smallest confidence of a detection that is kept, 0 to 1.
            iou: boxes of one class that overlap a better one by more than this fraction (0 to 1) are dropped.
            labels: text file with one class name per line, in class order; without it an 80-class model uses the COCO names, else class_<id>.
        """
        require_image("INFER", image)
        _check_probability("INFER", "conf", conf)
        _check_probability("INFER", "iou", iou)
        ctx = _ctx if _ctx is not None else {}
        ort, _ = _import_onnxruntime()
        session, ort_errors = _session(ctx, model)
        names = read_labels(labels) if labels else []
        img, _ = unwrap(image)
        spec = _input_spec(session)
        tensor, placement = _preprocess(img, spec)
        _check_declared_outputs(session)
        started = time.perf_counter()
        try:
            outputs = _run_model(ort, session, ort_errors, {spec.name: tensor}, ctx)
        except ort_errors as exc:
            raise CommandError("INFER", f"the model failed on a {list(tensor.shape)} input: "
                                        f"{_first_line(exc)}") from None
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        arrays = [np.asarray(o) for o in outputs]
        input_size = tensor.shape[-2:] if spec.channels_first else tensor.shape[-3:-1]
        detections, classification, note = _read_output(
            arrays[0], conf, iou, (int(input_size[0]), int(input_size[1])), placement,
            img.shape[:2], names)
        info: Dict[str, Any] = {
            "model": str(model), "input_shape": [int(d) for d in tensor.shape],
            "outputs": [{"shape": [int(d) for d in a.shape], "dtype": str(a.dtype)}
                        for a in arrays],
            "ms": round(elapsed_ms, 3),
        }
        if note:
            info["note"] = note
        result = wrap(image, {"detections": detections, "inference": info, "outputs": arrays})
        result.pop("classification", None)
        if classification is not None:
            result["classification"] = classification
        return result

    @_command(r, "DRAW_DETECTIONS")
    def cmd_draw_detections(image, thickness: int = 2, min_conf: float = 0.0):
        """DRAW_DETECTIONS [thickness] [min_conf]  — draw every detection's box and a "label 0.87" chip, one colour per class.

        Args:
            thickness (px): line width of the boxes; 1 or more.
            min_conf: detections below this confidence (0 to 1) are not drawn.
        """
        require_image("DRAW_DETECTIONS", image)
        if thickness < 1:
            raise CommandError("DRAW_DETECTIONS", f"thickness must be >= 1, got {thickness}")
        img, meta = unwrap(image)
        detections = _detections_of("DRAW_DETECTIONS", meta)
        canvas = _color_canvas(img)
        height, width = canvas.shape[:2]
        for det in detections:
            if det["confidence"] < min_conf:
                continue
            x, y, w, h = det["bbox"]
            background = box_color(det["class_id"])
            colour = _color(canvas, *background)
            cv2.rectangle(canvas, (x, y), (x + w, y + h), colour, thickness)
            text = f"{det['label']} {det['confidence']:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(
                text, CHIP_FONT, CHIP_SCALE, CHIP_TEXT_THICKNESS)
            chip_w = text_w + 2 * CHIP_PADDING_PX
            chip_h = text_h + baseline + 2 * CHIP_PADDING_PX
            left = max(0, min(x, width - chip_w))
            top = y - chip_h if y - chip_h >= 0 else y
            cv2.rectangle(canvas, (left, top), (left + chip_w, top + chip_h), colour, cv2.FILLED)
            canvas = _put_text(canvas, text, (left + CHIP_PADDING_PX, top + CHIP_PADDING_PX + text_h),
                               CHIP_FONT, CHIP_SCALE, _color(canvas, *_text_color(background)),
                               CHIP_TEXT_THICKNESS)
        return wrap(canvas, meta)

    @_command(r, "FILTER_DETECTIONS")
    def cmd_filter_detections(image, label: str, min_conf: float = 0.0):
        """FILTER_DETECTIONS label [min_conf]  — keep detections of one label or class id ("*" for any) above min_conf.

        Args:
            label: label text or class number to keep; * keeps every class.
            min_conf: detections below this confidence (0 to 1) are dropped.
        """
        require_image("FILTER_DETECTIONS", image)
        img, meta = unwrap(image)
        detections = _detections_of("FILTER_DETECTIONS", meta)
        wanted = str(label).strip().lower()
        kept = [d for d in detections
                if d["confidence"] >= min_conf
                and wanted in ("*", d["label"].lower(), str(d["class_id"]))]
        return wrap(img, {**meta, "detections": kept})

    @_command(r, "CROP_DETECTION")
    def cmd_crop_detection(image, index: int = 0, padding: int = 0):
        """CROP_DETECTION [index] [padding]  — crop to the index-th most confident detection (0 is the best), grown by padding pixels.

        Args:
            index: which detection to crop to, most confident first: 0 is the best.
            padding (px): margin added around the box, limited by the image edges; 0 or more.
        """
        require_image("CROP_DETECTION", image)
        if index < 0 or padding < 0:
            raise CommandError("CROP_DETECTION", f"index and padding must be >= 0, "
                                                 f"got index {index} and padding {padding}")
        img, meta = unwrap(image)
        ranked = _by_confidence(_detections_of("CROP_DETECTION", meta))
        if index >= len(ranked):
            have = (f"only {len(ranked)} detection(s)" if ranked else "no detections")
            raise CommandError("CROP_DETECTION", f"index {index} asked for, but the image has {have}")
        x, y, w, h = ranked[index]["bbox"]
        height, width = img.shape[:2]
        x1, y1 = max(0, x - padding), max(0, y - padding)
        x2, y2 = min(width, x + w + padding), min(height, y + h + padding)
        if x2 <= x1 or y2 <= y1:
            raise CommandError("CROP_DETECTION", f"the box {ranked[index]['bbox']} lies outside "
                                                 f"the {width}x{height} image")
        channels = 1 if img.ndim == 2 else img.shape[2]
        check_array("CROP_DETECTION", y2 - y1, x2 - x1, channels, img.itemsize)
        return img[y1:y2, x1:x2].copy()

    @_command(r, "DETECTIONS_TO_VARS",
              defines=("{prefix}_count", "{prefix}_best_conf", "{prefix}_best_label",
                       "{prefix}_best_x", "{prefix}_best_y", "{prefix}_best_w",
                       "{prefix}_best_h"))
    def cmd_detections_to_vars(image, prefix: str = "det", _ctx: dict = None):
        """DETECTIONS_TO_VARS [prefix]  — store the count and the best detection in variables.

        Sets $<prefix>_count and, for the most confident detection,
        $<prefix>_best_conf, $<prefix>_best_label, $<prefix>_best_x,
        $<prefix>_best_y, $<prefix>_best_w and $<prefix>_best_h. With nothing
        detected the numbers are NaN, so a CHECK on them fails, and the label
        is empty; test $<prefix>_count before using them in arithmetic.

        Args:
            prefix: start of every variable name written: det gives det_count, det_best_conf, det_best_label and det_best_x/y/w/h.
        """
        require_image("DETECTIONS_TO_VARS", image)
        if not VARIABLE_NAME.fullmatch(str(prefix)):
            raise CommandError("DETECTIONS_TO_VARS", f"invalid variable prefix {prefix!r}")
        _, meta = unwrap(image)
        ranked = _by_confidence(_detections_of("DETECTIONS_TO_VARS", meta))
        best = ranked[0] if ranked else {"confidence": MISSING, "label": "", "bbox": [MISSING] * 4}
        variables = _ctx.setdefault("vars", {})
        variables[f"{prefix}_count"] = len(ranked)
        variables[f"{prefix}_best_conf"] = best["confidence"]
        variables[f"{prefix}_best_label"] = best["label"]
        for name, value in zip("xywh", best["bbox"]):
            variables[f"{prefix}_best_{name}"] = value
        if not ranked:
            _mark_missing(_ctx, [f"{prefix}_best_{name}" for name in ("conf", "x", "y", "w", "h")],
                          "nothing was detected")
        return image

    rank_names = tuple(f"{{prefix}}_{rank}_{field}" for rank in range(1, CLASS_RANKS + 1)
                       for field in ("label", "conf", "index"))

    @_command(r, "CLASSIFY_TO_VARS", defines=("{prefix}_label", "{prefix}_conf", "{prefix}_index",
                                              *rank_names))
    def cmd_classify_to_vars(image, prefix: str = "cls", _ctx: dict = None):
        """CLASSIFY_TO_VARS [prefix]  — store the best classes of a classifier model in variables.

        Works on the score vector INFER read (the labels come from INFER's labels
        file, else class_<id>). Scores inside 0..1 are used as they are
        (probabilities, sigmoid outputs, quantised values); a vector with any
        score outside 0..1 (by more than 1e-6) is taken as logits and gets a
        softmax. Logits that all happen to lie in 0..1 cannot be told apart and
        are kept as probabilities, which can overstate the confidence: end the
        model with a softmax to be sure. Sets
        $<prefix>_label, $<prefix>_conf (the confidence) and $<prefix>_index (the class number) for the best class,
        and, for the three best classes, $<prefix>_1_label, $<prefix>_1_conf,
        $<prefix>_1_index, $<prefix>_2_label, $<prefix>_2_conf, $<prefix>_2_index,
        $<prefix>_3_label, $<prefix>_3_conf and $<prefix>_3_index (rank 1 is the
        best again).
        A rank the model cannot fill (it has fewer classes) or scores that are
        not numbers leave the label empty and conf and index NaN, so a CHECK on
        them fails.

        Args:
            prefix: start of every variable name written: cls gives cls_label, cls_conf, cls_index and cls_1_label ... cls_3_index.
        """
        require_image("CLASSIFY_TO_VARS", image)
        if not VARIABLE_NAME.fullmatch(str(prefix)):
            raise CommandError("CLASSIFY_TO_VARS", f"invalid variable prefix {prefix!r}")
        _, meta = unwrap(image)
        if "classification" not in meta:
            if "detections" in meta:
                raise CommandError("CLASSIFY_TO_VARS", "the model's output is not a classification "
                                   "(one vector of class scores); use DETECTIONS_TO_VARS for a detector")
            raise CommandError("CLASSIFY_TO_VARS", "the image has no classification: run INFER with a "
                                                   "classifier model first")
        ranked = meta["classification"]
        variables = _ctx.setdefault("vars", {})
        for rank in range(1, CLASS_RANKS + 1):
            entry = ranked[rank - 1] if rank <= len(ranked) else None
            usable = entry is not None and math.isfinite(entry["confidence"])
            label, conf, index = ((entry["label"], entry["confidence"], entry["class_id"])
                                  if usable else ("", MISSING, MISSING))
            names = [f"{prefix}_{rank}_{field}" for field in ("label", "conf", "index")]
            if rank == 1:
                names += [f"{prefix}_{field}" for field in ("label", "conf", "index")]
            for name, value in zip(names, [label, conf, index] * 2):
                variables[name] = value
            if not usable:
                reason = ("the model gave no usable class score" if entry is not None
                          else f"the model has only {len(ranked)} classes")
                _mark_missing(_ctx, [n for n in names if not n.endswith("label")], reason)
        return image
