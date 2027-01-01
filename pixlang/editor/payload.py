"""Data the editor sends to the browser about a run: errors, images, results, stats.

Shared by the HTTP routes (server) and the step debugger so neither imports
the other.
"""
from __future__ import annotations

import base64
import logging
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

from pixlang.commands.confine import is_within
from pixlang.commands.image import to_display, unwrap
from pixlang.commands.limits import ArrayLimits
from pixlang.executor.capture import CapturingExecutor
from pixlang.executor.profile import profile_dict
from pixlang.executor.reports import report_dict
from pixlang.executor.results import RunReport, verdict_of
from pixlang.parser.errors import PixAssertionError

log = logging.getLogger(__name__)

PREVIEW_MAX_SIDE   = 1200                   # legacy image_b64 downscale
FULL_MAX_SIDE      = 4096                   # /api/result full-size cap
THUMB_MAX_SIDE     = 160
RESULT_CACHE_RUNS  = 3
RESULT_CACHE_BYTES = 192 * 1024 * 1024
EDITOR_LIMITS      = ArrayLimits(max_pixels=32_000_000, max_bytes=256 * 1024 * 1024,
                                 max_total_bytes=512 * 1024 * 1024,
                                 max_text_bytes=32 * 1024 * 1024)
DEFAULT_TIMEOUT_S  = 30.0


def _pipeline_body(pipeline: Any) -> list:
    for attr in ("commands", "body", "statements"):
        val = getattr(pipeline, attr, None)
        if isinstance(val, list):
            return val
    return []


_LINE_RE = re.compile(r"\b[Ll]ine\s+(\d+)")


_TAG_RE = re.compile(r"^\s*(\[[^\]]+\]\s*)+")


def _clean_message(msg: str) -> str:
    """Strip '[PixLang Parser] Line 3:' noise for display."""
    first = msg.strip().splitlines()[0] if msg.strip() else msg
    first = _TAG_RE.sub("", first)
    first = re.sub(r"^[Ll]ine\s+\d+\s*:\s*", "", first)
    first = re.sub(r"^Error at line \d+\s*(\([^)]*\))?\s*:\s*", "", first)
    first = _TAG_RE.sub("", first)
    return first.strip() or msg.strip()


def _guess_col(code: str, line: int, msg: str) -> int | None:
    """Locate the offending token inside the source line (1-based col)."""
    lines = code.splitlines()
    if not (1 <= line <= len(lines)):
        return None
    text = lines[line - 1]
    for pat in (r"got '[A-Z_]+' '((?:[^'\\]|\\.)*)'", r"[Uu]nexpected character '((?:[^'\\]|\\.)*)'",
                r"token '[A-Z_]+' '((?:[^'\\]|\\.)*)'"):
        m = re.search(pat, msg)
        if m:
            idx = text.find(m.group(1))
            if idx >= 0:
                return idx + 1
    stripped = len(text) - len(text.lstrip())
    return stripped + 1


def error_info(exc: BaseException, code: str, kind: str,
               fallback_line: int | None = None) -> dict:
    msg = str(exc)
    line = getattr(exc, "lineno", None) if isinstance(exc, SyntaxError) else None
    line = line or getattr(exc, "line", None)
    if not isinstance(line, int):
        line = None
    col = getattr(exc, "offset", None) if isinstance(exc, SyntaxError) else None
    col = col or getattr(exc, "col", None)
    if not isinstance(col, int):
        col = None
    efile = getattr(exc, "filename", None) if isinstance(exc, SyntaxError) else None
    efile = efile or getattr(exc, "file", None)
    if not line:
        m = _LINE_RE.search(msg)
        if m:
            line = int(m.group(1))
    if not line and exc.__cause__ is not None:
        m = _LINE_RE.search(str(exc.__cause__))
        if m:
            line = int(m.group(1))
    if not line:
        line = fallback_line
    if line and not col:
        col = _guess_col(code, line, msg)
    if isinstance(exc, AssertionError):
        kind = "assert"
    return {"kind": kind, "message": _clean_message(msg), "raw": msg.strip(),
            "line": line or None, "col": col or None,
            "file": str(efile) if efile else None,
            "type": type(exc).__name__}


def _as_array(image: Any) -> Any:
    """Extract an ndarray from ndarray / wrapped dict / (img, meta) tuple."""
    import numpy as np
    if image is None:
        return None
    if isinstance(image, tuple) and image and isinstance(image[0], np.ndarray):
        return image[0]
    try:
        img, _ = unwrap(image)
    except KeyError:      # a dict without "_image" is not an image
        return None
    return img if isinstance(img, np.ndarray) else None


def _encode_png(img: Any, max_side: int) -> bytes | None:
    import cv2
    try:
        ok, buf = cv2.imencode(".png", to_display(img, max_side))
    except (cv2.error, OSError) as exc:
        # A value that cannot be shown must not break the run response; the
        # client gets no image and the cause stays in the server log.
        log.warning("Cannot encode image for display: %s", exc)
        return None
    return buf.tobytes() if ok else None


def _image_to_b64(image: Any) -> str | None:
    """Convert a pixlang image (ndarray or wrapped dict) to a base64 PNG string."""
    img = _as_array(image)
    if img is None:
        return None
    data = _encode_png(img, PREVIEW_MAX_SIDE)
    return base64.b64encode(data).decode("ascii") if data else None


def _image_meta(img: Any) -> dict:
    ch = 1 if img.ndim == 2 else int(img.shape[2])
    dt = {"uint8": "u8", "uint16": "u16", "float32": "f32", "float64": "f64",
          "int32": "i32", "int16": "i16", "bool": "bool"}.get(str(img.dtype), str(img.dtype))
    return {"width": int(img.shape[1]), "height": int(img.shape[0]),
            "channels": ch, "dtype": dt}


class ResultStore:
    """Display-sized copies of the images of the last few runs; PNGs are encoded lazily.

    Full-size arrays are never kept: a run's result is reduced to 8-bit and at
    most FULL_MAX_SIDE pixels on its long side, and the oldest runs go first
    once the budget is exceeded.
    """

    def __init__(self, max_runs: int = RESULT_CACHE_RUNS,
                 max_bytes: int = RESULT_CACHE_BYTES) -> None:
        self._runs: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()
        self._max = max_runs
        self._max_bytes = max_bytes

    def put(self, run_id: str, images: dict[str, Any]) -> None:
        shown = {name: to_display(arr, FULL_MAX_SIDE) for name, arr in images.items()}
        with self._lock:
            self._runs[run_id] = {"arrays": shown, "png": {},
                                  "bytes": sum(a.nbytes for a in shown.values())}
            while len(self._runs) > self._max or (
                    len(self._runs) > 1 and sum(r["bytes"] for r in self._runs.values())
                    > self._max_bytes):
                self._runs.popitem(last=False)

    def png(self, run_id: str, name: str, thumb: bool) -> bytes | None:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return None
            key = name + (".thumb" if thumb else "")
            if key in run["png"]:
                return run["png"][key]
            arr = run["arrays"].get(name)
        if arr is None:
            return None
        data = _encode_png(arr, THUMB_MAX_SIDE if thumb else FULL_MAX_SIDE)
        with self._lock:
            if run_id in self._runs and data is not None:
                self._runs[run_id]["png"][key] = data
        return data


def _same_file(a: str | os.PathLike, b: Path | None) -> bool:
    return b is not None and Path(a).resolve() == b.resolve()


def _display_path(file: str, root: Path) -> str:
    p = Path(file)
    return p.resolve().relative_to(root).as_posix() if is_within(p, root) else p.name


def without_root(text: str, root: Path | str, sep: str = os.sep) -> str:
    """*text* with the workspace folder cut from the paths in it.

    A path inside a message is often a repr, which doubles every Windows backslash, so both
    spellings go.
    """
    prefix = f"{root}{sep}"
    return text.replace(prefix.replace("\\", "\\\\"), "").replace(prefix, "")


def _gate_info(kind: str, message: Any) -> dict:
    return {"kind": kind, "message": str(message), "line": None, "col": None, "file": None,
            "raw": "", "type": kind.capitalize()}


def empty_run_payload(run_id: str) -> dict:
    """The /api/run response skeleton for a run that produced nothing."""
    return {"run_id": run_id, "ok": False, "image_b64": None, "image": None,
            "before": None, "checkpoints": [], "partial": False, "stdout": "",
            "stats": {"commands_executed": 0, "total_ms": 0.0, "command_times": {},
                      "line_times": {}},
            "visited_lines": [], "error": None, "error_info": None,
            "verdict": "ERROR", "results": [], "checks": [], "checks_evaluated": 0}


def _inspection(executor: CapturingExecutor, err: str | None, exc: BaseException | None,
                root: Path) -> dict:
    """Verdict, measurements and checks of the run, with workspace-relative file names."""
    failure = None
    if err is not None and not isinstance(exc, PixAssertionError):
        failure = exc if exc is not None else RuntimeError(err)
    report = RunReport(pipeline=str(executor.pipeline_path or ""), input=None,
                       verdict=verdict_of(executor.results, failure),
                       duration_ms=0.0, results=executor.results,
                       checks_evaluated=executor.context["checks_evaluated"])
    doc = report_dict(report)
    for entry in doc["results"] + doc["checks"]:
        if entry["file"]:
            entry["file"] = _display_path(entry["file"], root)
    return {"verdict": doc["verdict"], "results": doc["results"], "checks": doc["checks"],
            "checks_evaluated": doc["checks_evaluated"]}


def build_run_payload(*, run_id: str, executor: CapturingExecutor, code: str,
                      exc: BaseException | None, timed_out: bool = False,
                      timeout: float = DEFAULT_TIMEOUT_S, stdout: str = "",
                      wall_ms: float = 0.0, results: ResultStore, root: Path,
                      pipeline_path: Path | None, loader: Any = None,
                      info_override: dict | None = None, abandoned: bool = False) -> dict:
    """Assemble the JSON body describing a finished (or failed) run.

    Image arrays are registered in *results* under *run_id* so the
    ``/api/result/<run_id>/<name>.png`` route can serve them lazily.
    """
    err = None
    info = None
    if info_override is not None:
        info = info_override
        err = info["message"]
    elif timed_out:
        verdict = ("and could not be stopped: it is stuck inside a command and was abandoned"
                   if abandoned else "and was stopped")
        info = {"kind": "timeout", "line": executor.current_line, "col": None,
                "file": None, "type": "Timeout", "raw": "",
                "message": f"Run exceeded the {timeout:g}s time limit {verdict}"}
        err = info["message"]
    elif exc is not None:
        info = error_info(exc, code, "runtime", fallback_line=executor.current_line)
        if info.get("file") and not _same_file(info["file"], pipeline_path):
            # the failing line belongs to another file: mark where the edited file called it
            info.update(file_line=info["line"], line=executor.current_line, col=None,
                        file=_display_path(info["file"], root))
        elif info.get("file"):
            info["file"] = _display_path(info["file"], root)
        for key in ("message", "raw"):
            info[key] = without_root(info[key], root)
        err = str(exc)

    raw_stats = executor.context.get("stats", {})
    stats = {
        "commands_executed": int(raw_stats.get("commands_executed", 0)),
        "total_ms": float(raw_stats.get("total_ms", 0.0) or wall_ms),
        "wall_ms": wall_ms,
        "command_times": {k: [float(v) for v in vs]
                          for k, vs in raw_stats.get("command_times", {}).items()},
        "line_times": {str(k): {"ms": float(v["ms"]), "count": int(v["count"]),
                                "name": v["name"]}
                       for k, v in sorted(executor.line_times.items())},
    }

    final = executor.final_image
    if err is not None and executor.last_image is not None:
        final = executor.last_image
    arrays: dict[str, Any] = {}
    final_arr = _as_array(final)
    before_arr = _as_array(executor.before_image)
    if final_arr is not None:
        arrays["final"] = final_arr
    if before_arr is not None:
        arrays["before"] = before_arr
    cps = []
    cp_items = list(executor.context.get("checkpoints", {}).items())
    for i, (name, val) in enumerate(cp_items[:24]):
        arr = _as_array(val)
        if arr is None:
            continue
        key = f"cp{i}"
        arrays[key] = arr
        cps.append({"name": str(name), "key": key, **_image_meta(arr),
                    "url": f"/api/result/{run_id}/{key}.png",
                    "thumb_url": f"/api/result/{run_id}/{key}.thumb.png"})
    results.put(run_id, arrays)

    def ref(key: str, arr: Any) -> dict | None:
        if arr is None:
            return None
        return {**_image_meta(arr), "url": f"/api/result/{run_id}/{key}.png",
                "thumb_url": f"/api/result/{run_id}/{key}.thumb.png"}

    plugin_errors = []
    if loader is not None:
        for m in getattr(loader, "manifests", []):
            e = getattr(m, "error", None)
            if e and "already registered" not in str(e):
                plugin_errors.append(f"{m.name}: {e}")

    payload = {
        "run_id": run_id,
        "ok": err is None,
        **_inspection(executor, err, exc, root),
        "image_b64": _image_to_b64(final_arr),
        "image": ref("final", final_arr),
        "before": ref("before", before_arr),
        "checkpoints": cps,
        "partial": err is not None and final_arr is not None,
        "stdout": stdout,
        "stats": stats,
        "visited_lines": sorted(executor.visited),
        "error": err,
        "error_info": info,
        "plugin_errors": plugin_errors,
        "file": (pipeline_path.resolve().relative_to(root.resolve()).as_posix()
                 if pipeline_path is not None and is_within(pipeline_path, root) else None),
    }
    if executor.profiler is not None:
        payload["profile"] = profile_dict(executor.profiler.snapshot())
    return payload
