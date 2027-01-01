# pixlang/editor/server.py
"""
PixLang Visual Editor — Flask backend.

The editor is a local, single-user tool.  Every API call is protected by:

* a Host allow-list (localhost / 127.0.0.1 / ::1)  -> blocks DNS rebinding
* an Origin / Sec-Fetch-Site check                -> blocks cross-site requests
* strict ``application/json`` bodies on POST       -> no "simple" CSRF forms
* a per-process random token, injected into index.html and required in the
  ``X-PixLang-Token`` header                       -> blocks blind CSRF
* a launch secret: the page (and with it the token) is served only to a browser
  that holds the session cookie, which it gets by presenting the secret from the
  URL that ``pixlang editor`` printed -> other local users get no token

File operations are confined to a *workspace root* (default: the CWD the
editor was started from).  Pipelines run in a worker thread with a deadline.

Use :func:`create_app` to build an app; ``app`` is a default instance kept for
the CLI and backwards compatibility.
"""
from __future__ import annotations

import hashlib
import inspect
import io
import json
import logging
import math
import os
import re
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field, is_dataclass
from dataclasses import fields as dc_fields
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit

from flask import Flask, Response, abort, jsonify, make_response, request
from flask.json.provider import DefaultJSONProvider

from pixlang.commands import registry as pxl_registry
from pixlang.commands.confine import PathConfinementError, PathGuard, is_within, refuse_windows_path
from pixlang.commands.registry import CommandInfo, CommandRegistry, split_param_docs
from pixlang.executor.capture import CapturingExecutor
from pixlang.executor.profile import Profiler
from pixlang.linker import MAX_LINKED_FILE_BYTES, oversize_message
from pixlang.linter import Linter
from pixlang.parser import parse as pxl_parse
from pixlang.parser.ast_nodes import (
    AllocStmt,
    AssertStmt,
    ASTNode,
    BareIdent,
    CheckStmt,
    Command,
    Expr,
    ForBlock,
    FrameBlock,
    FuncDef,
    IfBlock,
    IncludeStmt,
    MeasureStmt,
    RepeatBlock,
    RoiBlock,
    SetVar,
    VarRef,
    VerdictStmt,
    WhileBlock,
    expr_source,
)

from .debugger import (
    DEFAULT_IDLE_TIMEOUT_S,
    DebugError,
    DebugManager,
    normalize_breakpoints,
    normalize_file_breakpoints,
    normalize_watch,
)
from .payload import (  # noqa: F401  (re-exported: tests and embedders import them from here)
    DEFAULT_TIMEOUT_S,
    EDITOR_LIMITS,
    FULL_MAX_SIDE,
    PREVIEW_MAX_SIDE,
    RESULT_CACHE_BYTES,
    RESULT_CACHE_RUNS,
    THUMB_MAX_SIDE,
    ResultStore,
    _gate_info,
    _image_to_b64,
    _pipeline_body,
    build_run_payload,
    empty_run_payload,
    error_info,
)
from .rungate import RunBlocked, RunGate, capture_thread_stdout

log = logging.getLogger(__name__)

_default_app: Flask | None = None

STATIC_DIR     = Path(__file__).parent / "static"
# One file for every workspace and every editor instance: the last save wins. The bundled page
# does not call /api/workspace/*; they exist for embedders that want a place to keep UI state.
WORKSPACE_FILE = Path.home() / ".pixlang_editor_workspace.json"

PACKAGED_EXAMPLES = Path(__file__).parent.parent / "examples"      # copied in by setup.py
CHECKOUT_EXAMPLES = Path(__file__).parent.parent.parent / "examples"
# An editable install has no packaged copy; the checkout's examples/ is the source of truth.
EXAMPLES_DIR = PACKAGED_EXAMPLES if PACKAGED_EXAMPLES.is_dir() else CHECKOUT_EXAMPLES

SAMPLE_IMAGE = EXAMPLES_DIR / "sample.jpg"

TOKEN_HEADER       = "X-PixLang-Token"
MAX_CONTENT_LENGTH = 2 * 1024 * 1024        # request body cap
MAX_CODE_CHARS     = 512 * 1024             # pipeline source cap
MAX_LISTED_FILES   = 500
LAUNCH_PATH        = "/launch"
LAUNCH_FRAGMENT    = "launch"               # the page's address ends in #launch=<secret>
MAX_SESSIONS       = 64                     # cookies handed out per editor process

_ALLOWED_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}
_SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".tox",
              ".mypy_cache", ".pytest_cache", "build", "dist", ".idea", ".vscode"}

_COMMAND_CATEGORIES: dict[str, list[str]] = {
    "IO":          ["LOAD", "SAVE", "PRINT_INFO", "LOAD_GLOB", "SAVE_EACH"],
    "Geometry":    ["RESIZE", "RESIZE_PERCENT", "CROP", "ROTATE", "FLIP", "AUTO_CROP"],
    "Color":       ["GRAYSCALE", "INVERT", "NORMALIZE", "EQUALIZE_HIST", "HEATMAP"],
    "Threshold":   ["THRESHOLD", "THRESHOLD_OTSU", "ADAPTIVE_THRESHOLD"],
    "Filter":      ["BLUR", "MEDIAN_BLUR", "SHARPEN", "CANNY"],
    "Morphology":  ["DILATE", "ERODE"],
    "Analysis":    ["FIND_CONTOURS", "DRAW_BOUNDING_BOXES", "DRAW_CONTOURS",
                    "COMPARE", "HISTOGRAM_SAVE", "PIPELINE_STATS"],
    "Composition": ["CHECKPOINT", "OVERLAY", "BLEND"],
    "Annotation":  ["DRAW_TEXT"],
}
_CMD_TO_CATEGORY: dict[str, str] = {
    cmd: cat for cat, cmds in _COMMAND_CATEGORIES.items() for cmd in cmds
}

_OPERATORS = ["==", "!=", "<=", ">=", "<", ">", "+", "-", "*", "/", "%",
              "&", "|", "^", "~", "<<", ">>", "=", "&&", "||", "!"]


def fmt_value(v: Any, depth: int = 0) -> str:
    """Render an AST argument the way it would be written in PixLang."""
    if depth > 6:
        return "…"
    if isinstance(v, VarRef):
        return f"${v.var_name}"
    if isinstance(v, BareIdent):
        return v.name
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, int):
        return str(v)
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return " ".join(fmt_value(x, depth + 1) for x in v)
    if isinstance(v, Expr):
        return expr_source(v)
    if isinstance(v, ASTNode) or is_dataclass(v):
        return _fmt_expr_node(v, depth + 1)
    return str(v)


def _simple_fields(node: Any) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    if not is_dataclass(node):
        return out
    for f in dc_fields(node):
        if f.name in ("line", "col", "end_line", "end_col", "file", "filename"):
            continue
        val = getattr(node, f.name, None)
        if isinstance(val, list) and any(isinstance(x, ASTNode) for x in val):
            continue
        out.append((f.name, val))
    return out


def _fmt_expr_node(node: Any, depth: int) -> str:
    """Best-effort rendering of (possibly unknown) expression nodes."""
    g = lambda *names: next((getattr(node, n) for n in names if hasattr(node, n)), None)  # noqa: E731
    op = g("op", "operator")
    left, right = g("left", "lhs"), g("right", "rhs")
    if op is not None and left is not None and right is not None:
        return f"{fmt_value(left, depth)} {op} {fmt_value(right, depth)}"
    operand = g("operand", "expr", "target")
    if op is not None and operand is not None:
        return f"{op}{fmt_value(operand, depth)}"
    name = g("name", "var_name", "func", "func_name")
    args = g("args", "arguments")
    if isinstance(name, str) and isinstance(args, list):
        return f"{name}(" + ", ".join(fmt_value(a, depth) for a in args) + ")"
    if isinstance(name, str):
        return name
    value = g("value")
    if value is not None:
        return fmt_value(value, depth)
    parts = [fmt_value(v, depth) for _, v in _simple_fields(node)]
    parts = [p for p in parts if p]
    return " ".join(parts) or type(node).__name__


def _kw_from_class(node: Any) -> str:
    name = type(node).__name__
    for suf in ("Statement", "Stmt", "Block", "Node", "Def", "Decl"):
        if name.endswith(suf) and len(name) > len(suf):
            name = name[: -len(suf)]
            break
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).upper()


_BRANCH_LABELS = {"body": "body", "else_body": "else", "orelse": "else",
                  "then_body": "then", "elifs": "elif", "branches": "branch"}


class FlowBuilder:
    """Turns an AST into (a) a nested tree for the UI and (b) a flat node/edge
    graph (kept for API compatibility).  Instances are per-request, so ids are
    thread-safe."""

    def __init__(self) -> None:
        self._n = 0

    def new_id(self, prefix: str = "n") -> str:
        self._n += 1
        return f"{prefix}_{self._n}"

    def tree(self, stmts: Iterable[Any]) -> list[dict]:
        return [self._item(s) for s in stmts if s is not None]

    def _item(self, s: Any) -> dict:
        line = int(s.line or 0)
        end_line = int(getattr(s, "end_line", 0) or 0) or None
        if isinstance(s, Command):
            args = " ".join([fmt_value(a) for a in s.args]
                            + [f"{key}={fmt_value(value)}" for key, value in s.named.items()])
            return {"id": self.new_id("cmd"), "kind": "stmt", "type": "command",
                    "name": s.name, "label": s.name, "args": args, "line": line,
                    "category": self.category(s.name)}
        if isinstance(s, SetVar):
            return {"id": self.new_id("set"), "kind": "stmt", "type": "setvar",
                    "name": "SET", "label": "SET",
                    "args": f"{s.var_name} = {fmt_value(s.value)}",
                    "line": line, "category": "Variable"}
        if isinstance(s, IncludeStmt):
            return {"id": self.new_id("inc"), "kind": "stmt", "type": "include",
                    "name": "INCLUDE", "label": "INCLUDE", "args": fmt_value(s.path),
                    "line": line, "category": "Include"}
        if isinstance(s, AssertStmt):
            a = s.cond_text or f"{s.subject} {s.op} {fmt_value(s.expected)}"
            return {"id": self.new_id("assert"), "kind": "stmt", "type": "assert",
                    "name": "ASSERT", "label": "ASSERT", "args": a,
                    "line": line, "category": "Assert"}
        if isinstance(s, MeasureStmt):
            a = f"{s.name} = {fmt_value(s.value)}" + (f" {s.unit}" if s.unit else "")
            return {"id": self.new_id("measure"), "kind": "stmt", "type": "measure",
                    "name": "MEASURE", "label": "MEASURE", "args": a,
                    "line": line, "category": "Variable"}
        if isinstance(s, CheckStmt):
            return {"id": self.new_id("check"), "kind": "stmt", "type": "check",
                    "name": "CHECK", "label": "CHECK", "args": s.cond_text,
                    "line": line, "category": "Assert"}
        if isinstance(s, VerdictStmt):
            return {"id": self.new_id("verdict"), "kind": "stmt", "type": "verdict",
                    "name": "VERDICT", "label": "VERDICT",
                    "args": f"FAIL {fmt_value(s.message)}" if s.reject else "",
                    "line": line, "category": "Assert"}
        if isinstance(s, IfBlock):
            cond = s.cond_text or f"{s.var_name} {s.op} {fmt_value(s.cmp_value)}"
            branches = [("then", line, s.body)]
            for e in s.elifs:
                branches.append((f"elif {fmt_value(e.cond)}", e.line, e.body))
            branches.append(("else", None, s.else_body))
            return self._block(s, "if", "IF", cond, "Control", line, end_line,
                               branches, "ENDIF")
        if isinstance(s, WhileBlock):
            cond = s.cond_text or fmt_value(s.cond)
            return self._block(s, "while", "WHILE", cond, "Control", line, end_line,
                               [("body", line, s.body)], "END", loop=True)
        if isinstance(s, ForBlock):
            rng = f"{s.var_name} = {fmt_value(s.start)} TO {fmt_value(s.stop)}"
            if s.step is not None:
                rng += f" STEP {fmt_value(s.step)}"
            return self._block(s, "for", "FOR", rng, "Control", line, end_line,
                               [("body", line, s.body)], "END", loop=True)
        if isinstance(s, AllocStmt):
            dims = "×".join(fmt_value(x) for x in (s.width, s.height, s.channels))
            return {"id": self.new_id("alloc"), "kind": "stmt", "type": "alloc",
                    "name": "ALLOC", "label": "ALLOC",
                    "args": f"{s.name}: {dims} {s.dtype}", "line": line,
                    "category": "Memory"}
        if isinstance(s, RepeatBlock):
            return self._block(s, "repeat", "REPEAT", fmt_value(s.count), "Control",
                               line, end_line, [("body", line, s.body)], "END", loop=True)
        if isinstance(s, RoiBlock):
            args = f"{fmt_value(s.x)} {fmt_value(s.y)} {fmt_value(s.w)} {fmt_value(s.h)}"
            return self._block(s, "roi", "ROI", args, "ROI", line, end_line,
                               [("region", line, s.body)], "ROI_RESET")
        if isinstance(s, FrameBlock):
            origin = f"{fmt_value(s.x)} {fmt_value(s.y)}"
            if s.angle != 0:
                origin += f" angle={fmt_value(s.angle)}"
            return self._block(s, "frame", "FRAME", origin, "ROI",
                               line, end_line, [("body", line, s.body)], "END")
        return self._generic(s, line, end_line)

    def _block(self, s, prefix, kw, args, cat, line, end_line, branches,
               footer, loop=False) -> dict:
        return {
            "id": self.new_id(prefix), "kind": "block", "type": prefix,
            "name": kw, "label": kw, "args": args, "line": line,
            "end_line": end_line, "category": cat, "loop": loop,
            "footer": footer,
            "branches": [{"label": lbl, "line": bl, "items": self.tree(body)}
                         for lbl, bl, body in branches],
        }

    def _generic(self, s: Any, line: int, end_line: int | None) -> dict:
        """Unknown node: label from class name + simple fields; every list
        attribute holding AST nodes becomes a nested branch."""
        kw = _kw_from_class(s)
        name = getattr(s, "name", None) or getattr(s, "func_name", None)
        params = getattr(s, "params", None)
        if isinstance(s, FuncDef):
            args = f"{s.name}({s.signature})"
        elif isinstance(name, str) and isinstance(params, list):
            args = f"{name}(" + ", ".join(fmt_value(p) if not isinstance(p, str) else p
                                          for p in params) + ")"
        else:
            parts = []
            for _, v in _simple_fields(s):
                t = fmt_value(v)
                if t:
                    parts.append(t)
            args = " ".join(parts)
        branches = []
        if is_dataclass(s):
            for f in dc_fields(s):
                val = getattr(s, f.name, None)
                if not isinstance(val, list) or not val:
                    if isinstance(val, list) and f.name in ("body", "then_body"):
                        branches.append({"label": _BRANCH_LABELS.get(f.name, f.name),
                                         "line": line, "items": []})
                    continue
                if all(isinstance(x, (tuple, list)) for x in val):
                    # e.g. elifs = [(cond, body), ...]
                    for tup in val:
                        cond = next((x for x in tup if not isinstance(x, list)), None)
                        body = next((x for x in tup if isinstance(x, list)), [])
                        branches.append({"label": "elif " + fmt_value(cond) if cond is not None else "elif",
                                         "line": getattr(cond, "line", None),
                                         "items": self.tree(body)})
                    continue
                if not any(isinstance(x, ASTNode) for x in val):
                    continue
                if all(isinstance(x, ASTNode) and isinstance(getattr(x, "body", None), list)
                       and not isinstance(x, (IfBlock, RepeatBlock, RoiBlock))
                       and f.name in ("elifs", "branches", "cases", "arms") for x in val):
                    for br in val:
                        cond = [fmt_value(v) for _, v in _simple_fields(br)]
                        lbl = _BRANCH_LABELS.get(f.name, f.name)
                        branches.append({"label": (lbl + " " + " ".join(c for c in cond if c)).strip(),
                                         "line": getattr(br, "line", None),
                                         "items": self.tree(br.body)})
                    continue
                branches.append({"label": _BRANCH_LABELS.get(f.name, f.name),
                                 "line": line if f.name in ("body", "then_body") else None,
                                 "items": self.tree(val)})
        kind = "block" if branches else "stmt"
        item = {"id": self.new_id(kw.lower() or "node"), "kind": kind,
                "type": kw.lower(), "name": kw, "label": kw, "args": args,
                "line": line, "category": self.category_for_kw(kw)}
        if kind == "block":
            low = kw.lower()
            if low == "if" and not any(b["label"] == "else" for b in branches):
                branches.append({"label": "else", "line": None, "items": []})
            item.update({
                "end_line": end_line, "branches": branches,
                "loop": low in ("while", "for", "repeat", "loop", "foreach"),
                "func": low in ("func", "function", "def"),
                "footer": {"if": "ENDIF", "func": "ENDFUNC", "roi": "ROI_RESET"}.get(low, "END"),
            })
        return item

    @staticmethod
    def category(name: str) -> str:
        return _CMD_TO_CATEGORY.get(name, "Other")

    @staticmethod
    def category_for_kw(kw: str) -> str:
        if kw in ("IF", "ELIF", "ELSE", "WHILE", "FOR", "REPEAT", "BREAK", "CONTINUE",
                  "RETURN", "LOOP"):
            return "Control"
        if kw in ("FUNC", "FUNCTION", "CALL"):
            return "Function"
        return "Statement"

    def flat(self, stmts: list) -> tuple[list, list, str | None, str | None]:
        return _flatten(self.tree(stmts), self)


def _flatten(items: list[dict], b: FlowBuilder) -> tuple[list, list, str | None, str | None]:
    nodes: list[dict] = []
    edges: list[dict] = []
    first: str | None = None
    last: str | None = None

    def chain(to: str) -> None:
        nonlocal first, last
        if last is not None:
            edges.append({"from": last, "to": to})
        if first is None:
            first = to

    legacy_type = {"if": ("if_header", "if_footer"),
                   "repeat": ("repeat_header", "repeat_footer"),
                   "roi": ("roi_header", "roi_footer")}
    for it in items:
        label = (it["label"] + (" " + it["args"] if it.get("args") else "")).strip()
        if it["kind"] == "stmt":
            node = {"id": it["id"], "type": it["type"], "label": label,
                    "line": it["line"], "category": it["category"]}
            if it["type"] == "command":
                node["name"] = it["name"]
            nodes.append(node)
            chain(it["id"])
            last = it["id"]
            continue
        htype, ftype = legacy_type.get(it["type"], (it["type"] + "_header", it["type"] + "_footer"))
        hid, fid = it["id"], b.new_id("end")
        nodes.append({"id": hid, "type": htype, "label": label, "line": it["line"],
                      "category": it["category"]})
        chain(hid)
        nodes.append({"id": fid, "type": ftype, "label": it.get("footer") or "END",
                      "line": it.get("end_line") or it["line"], "category": it["category"]})
        for br in it["branches"]:
            sn, se, bf, bl = _flatten(br["items"], b)
            nodes.extend(sn)
            edges.extend(se)
            lbl = {"then": "true", "else": "false", "body": "body"}.get(br["label"], br["label"])
            if bf:
                edges.append({"from": hid, "to": bf, "label": lbl})
                edges.append({"from": bl, "to": fid})
                if it.get("loop"):
                    edges.append({"from": fid, "to": bf, "label": "loop"})
            else:
                edges.append({"from": hid, "to": fid, "label": lbl})
        if it.get("loop"):
            edges.append({"from": hid, "to": fid, "label": "exit"})
        last = fid
    return nodes, edges, first, last


# Legacy module-level helpers (thread-local so concurrent requests don't clash)
_tls = threading.local()


def _builder() -> FlowBuilder:
    b = getattr(_tls, "builder", None)
    if b is None:
        b = _tls.builder = FlowBuilder()
    return b


def _reset_id() -> None:
    _tls.builder = FlowBuilder()


def _serialize_stmts(stmts: list) -> tuple[list, list, str | None, str | None]:
    return _builder().flat(stmts)
























def _param_list(info: CommandInfo) -> list[dict]:
    out = []
    docs = info.param_docs
    for p, (_name, type_name, _default) in zip(info.arguments, info.params):
        variadic = p.kind is p.VAR_POSITIONAL
        has_default = p.default is not inspect.Parameter.empty
        doc = docs.get(p.name)
        out.append({"name": p.name + ("…" if variadic else ""),
                    "type": type_name,
                    "default": fmt_default(p.default) if has_default and p.default is not None
                    else None,
                    "optional": has_default or variadic,
                    "choices": list(info.choices.get(p.name, ())),
                    "unit": doc.unit if doc else "",
                    "doc": doc.text if doc else ""})
    return out


def fmt_default(v: Any) -> str:
    if isinstance(v, str):
        return f'"{v}"'
    if v is None:
        return "none"
    return str(v)


def _command_meta(info: Any) -> dict:
    full_doc = split_param_docs(info.fn.__doc__ or "")[0] if getattr(info, "fn", None) else ""
    lines = [ln.strip() for ln in full_doc.splitlines() if ln.strip()]
    first = lines[0] if lines else ""
    usage = getattr(info, "usage", None)
    summary = getattr(info, "summary", "") or first
    if " — " in first:
        head, _, tail = first.partition(" — ")
        summary = tail.strip()
        if not usage and head.strip().upper().startswith(info.name):
            usage = head.strip()
    elif first.upper().startswith(info.name):
        if not usage:
            usage = first
        summary = ""
    params = _param_list(info)
    if not usage:
        usage = info.name + "".join(
            f" [{p['name']}]" if p["optional"] else f" {p['name']}" for p in params)
    category = info.category or "Other"
    doc_body = "\n".join(lines[1:]) if len(lines) > 1 else ""
    return {
        "name": info.name,
        "category": category,
        "usage": usage,
        "summary": summary or (getattr(info, "doc", "") or ""),
        "doc": doc_body,
        "params": params,
        "source": getattr(info, "source", "builtin"),
        "defines": list(info.defines),
        "choices": {name: list(words) for name, words in info.choices.items()},
        "buffers": list(info.buffers),
    }


def _keywords() -> list[str]:
    from pixlang.parser.lexer import KEYWORDS
    return sorted(KEYWORDS)


def new_file_template(file_dir: Path, workspace_root: Path) -> str:
    """A pipeline that runs out of the box from ``file_dir``."""
    if SAMPLE_IMAGE.exists():
        try:
            rel = os.path.relpath(SAMPLE_IMAGE.resolve(), file_dir.resolve())
        except ValueError:
            rel = str(SAMPLE_IMAGE.resolve())
        src = rel.replace(os.sep, "/")
    else:
        src = "input.jpg"
    return f"""# New pipeline — edit and press Ctrl/Cmd+Enter to run
SET size 640

LOAD "{src}"
RESIZE $size 480
CHECKPOINT "original"

GRAYSCALE
BLUR 5
CANNY 60 160
DILATE 3 1

OVERLAY "original" 0.6

SAVE "out/result.png"
"""














def _finite(value: Any) -> Any:
    """*value* with every NaN or infinity replaced by ``None``: the bare tokens are not JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


class _StrictJsonProvider(DefaultJSONProvider):
    """Responses a browser's JSON.parse always accepts."""

    def dumps(self, obj: Any, **kwargs: Any) -> str:
        return super().dumps(_finite(obj), **kwargs)


class TooLarge(ValueError):
    """A file is larger than the editor serves."""


def read_capped(path: Path) -> str:
    """The text of *path*, or :class:`TooLarge` when it exceeds the linker's file limit.

    The read itself stops one byte past the limit, so a file that grows between a size check
    and the read cannot fill memory either.
    """
    with path.open("rb") as handle:
        data = handle.read(MAX_LINKED_FILE_BYTES + 1)
    if len(data) > MAX_LINKED_FILE_BYTES:
        raise TooLarge(oversize_message(path) or f"'{path.name}' is too large")
    # The editor's line endings are LF whatever the file holds: the page and `read_text` always were.
    return data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def _err(msg: str, status: int) -> Any:
    return jsonify({"error": msg}), status


def _body() -> dict:
    raw = request.get_data()                 # raises 413 for an oversized or chunked body
    if not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        abort(make_response(*_err("Request body is not valid JSON", 400)))
    if not isinstance(data, dict):
        abort(make_response(*_err("Request body must be a JSON object", 400)))
    return data

def _code(data: dict) -> str:
    code = data.get("code", "")
    if not isinstance(code, str):
        abort(400)
    if len(code) > MAX_CODE_CHARS:
        abort(413)
    return code


class _Workspace:
    """The workspace root and the examples directory, and the paths a request may name in them."""

    def __init__(self, root: Path, ex_dir: Path) -> None:
        self.root = root
        self.ex_dir = ex_dir

    def ws_path(self, rel: Any, must_exist: bool = False) -> Path | None:
        """Resolve a workspace-relative .pxl path, or None when invalid."""
        if not isinstance(rel, str) or not rel.strip():
            return None
        rel = rel.strip().replace("\\", "/")
        if rel.startswith("/") or re.match(r"^[A-Za-z]:", rel) or "\x00" in rel:
            return None
        try:
            refuse_windows_path(rel)        # a device name or alternate stream is no workspace file
        except PathConfinementError:
            return None
        p = (self.root / rel).resolve()
        if not is_within(p, self.root) or p.suffix.lower() != ".pxl":
            return None
        if must_exist and not p.is_file():
            return None
        return p

    def example_path(self, name: Any) -> Path | None:
        if not isinstance(name, str):
            return None
        safe = "".join(c for c in name if c.isalnum() or c in "_-")
        if not safe or safe != name:
            return None
        p = self.ex_dir / f"{safe}.pxl"
        return p if p.is_file() else None

    def rel(self, p: Path) -> str:
        return p.resolve().relative_to(self.root).as_posix()

    def listed(self, p: Path) -> bool:
        """A symlink that leads out of the workspace (or nowhere) is not a workspace file."""
        return p.is_file() and is_within(p, self.root)

    def locate(self, data: dict) -> tuple[Path | None, PathGuard]:
        """Where does a request's pipeline "live", and what may it touch?"""
        example = self.example_path(data.get("example")) if data.get("example") else None
        if example is not None:
            # examples name their inputs from the repo root but must write into the workspace
            return example, PathGuard(self.ex_dir.parent, [self.root, self.ex_dir], [self.root],
                                      write_base=self.root, fallback_dir=self.root)
        p = self.ws_path(data.get("path") or data.get("filename"))
        base = p.parent if p is not None else self.root
        return p, PathGuard(base, [self.root, self.ex_dir], [self.root], fallback_dir=self.root)


def launch_url(port: int, secret: str) -> str:
    """The address to open: the secret sits in the fragment, which a browser never sends to
    the server, so it stays out of request logs and Referer headers."""
    return f"http://localhost:{port}/#{LAUNCH_FRAGMENT}={secret}"


_LOCKED_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>PixLang editor - locked</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,"></head>
<body style="font: 16px/1.5 system-ui, sans-serif; max-width: 40rem; margin: 3rem auto; padding: 0 1rem">
<h1>This editor is locked</h1>
<p id="launch-status">The editor opens only from the address that <code>pixlang editor</code>
printed in your terminal. It ends in <code>#launch=</code> followed by a code. Copy that whole
address into this browser. If you closed the editor and started it again, use the new address.</p>
<script src="/static/js/launch.js"></script>
</body></html>
"""


@dataclass
class _EditorState:
    """What the route groups of one editor app share."""

    root: Path
    ex_dir: Path
    token: str
    reg: CommandRegistry
    plugins: bool
    results: ResultStore
    gate: RunGate
    dbg: DebugManager
    ws: _Workspace
    launch_secret: str | None = None
    sessions: set[str] = field(default_factory=set)

    @property
    def cookie_name(self) -> str:
        """Tied to the secret, so editors on two ports (same host, cookies ignore ports) keep apart."""
        digest = hashlib.sha256((self.launch_secret or "").encode("utf-8")).hexdigest()
        return f"pixlang_session_{digest[:10]}"

    def has_session(self) -> bool:
        if self.launch_secret is None:
            return True
        sent = request.cookies.get(self.cookie_name, "")
        return any(secrets.compare_digest(sent.encode("utf-8"), known.encode("utf-8"))
                   for known in list(self.sessions))


def _add_request_guards(app: Flask, st: _EditorState) -> None:
    api_token = st.token

    def _host_ok(host: str | None) -> bool:
        if not host:
            return False
        try:
            hostname = urlsplit("//" + host).hostname
        except ValueError:
            return False
        return hostname in _ALLOWED_HOSTS

    @app.before_request
    def _guard() -> Any:
        if not _host_ok(request.host):
            return _err("Host not allowed", 403)
        origin = request.headers.get("Origin")
        if origin is not None:
            if origin == "null" or not _host_ok(urlsplit(origin).netloc):
                return _err("Cross-origin request rejected", 403)
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            return _err("Cross-site request rejected", 403)
        path = request.path
        if path.startswith("/api/") and not path.startswith("/api/result/"):
            sent = request.headers.get(TOKEN_HEADER, "").encode("utf-8")
            if not secrets.compare_digest(sent, api_token.encode("utf-8")):
                return _err("Missing or invalid editor token", 403)
        if (path.startswith("/api/") or path == LAUNCH_PATH) and request.method == "POST" \
                and request.mimetype != "application/json":
            return _err("Content-Type must be application/json", 415)
        return None

    @app.after_request
    def _headers(resp: Response) -> Response:
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self'; font-src 'self'; connect-src 'self'; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'none'; object-src 'none'")
        if request.path.startswith("/api/") and not request.path.startswith("/api/result/"):
            resp.headers.setdefault("Cache-Control", "no-store")
        return resp


def _add_index_route(app: Flask, st: _EditorState) -> None:
    api_token = st.token

    @app.route(LAUNCH_PATH, methods=["POST"])
    def launch() -> Any:
        if st.launch_secret is None:
            abort(404)
        sent = _body().get("secret")
        if not isinstance(sent, str) or not secrets.compare_digest(
                sent.encode("utf-8"), st.launch_secret.encode("utf-8")):
            return _err("Wrong launch secret: use the address that `pixlang editor` printed", 403)
        session = secrets.token_urlsafe(32)
        if len(st.sessions) >= MAX_SESSIONS:
            st.sessions.clear()
        st.sessions.add(session)
        resp = Response(status=204)
        # no Secure flag: the editor speaks plain http on the loopback address
        resp.set_cookie(st.cookie_name, session, httponly=True, samesite="Strict", path="/")
        return resp

    @app.route("/")
    def index() -> Any:
        if not st.has_session():
            locked = Response(_LOCKED_PAGE, status=403, mimetype="text/html")
            locked.headers["Cache-Control"] = "no-store"
            return locked
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        html = html.replace("{{PIXLANG_TOKEN}}", api_token)
        resp = Response(html, mimetype="text/html")
        resp.headers["Cache-Control"] = "no-store"
        return resp


def _add_language_routes(app: Flask, st: _EditorState) -> None:
    root, ex_dir, reg = st.root, st.ex_dir, st.reg

    @app.route("/api/info")
    def api_info() -> Any:
        return jsonify({"workspace": str(root), "workspace_name": root.name or str(root),
                        "examples_dir": str(ex_dir), "run_timeout": app.config["PIXLANG_RUN_TIMEOUT"],
                        "command_count": len(reg)})

    @app.route("/api/language")
    def api_language() -> Any:
        cmds = [_command_meta(i) for i in reg.list_info()]
        cats = sorted({c["category"] for c in cmds})
        return jsonify({"keywords": _keywords(), "commands": cmds, "categories": cats,
                        "operators": _OPERATORS,
                        "builtin_vars": ["ITER", "ITER1"]})

    @app.route("/api/commands")
    def api_commands() -> Any:
        result = []
        for info in reg.list_info():
            meta = _command_meta(info)
            parts = []
            for p in meta["params"]:
                s = p["name"] + (f": {p['type']}" if p["type"] else "")
                if p["default"] is not None:
                    s += f"={p['default']}"
                parts.append(s)
            sig = info.name + (" " + "  ".join(parts) if parts else "")
            result.append({"name": info.name, "category": meta["category"], "signature": sig,
                           "doc": meta["summary"], "example": meta["usage"],
                           "usage": meta["usage"], "params": meta["params"]})
        return jsonify({"commands": result})


def _add_analysis_routes(app: Flask, st: _EditorState) -> None:
    reg = st.reg

    @app.route("/api/lint", methods=["POST"])
    def api_lint() -> Any:
        code = _code(_body())
        try:
            pipeline = pxl_parse(code)
        except SyntaxError as exc:
            info = error_info(exc, code, "syntax")
            return jsonify({"issues": [{
                "line": info["line"] or 1, "col": info["col"], "severity": "error",
                "code": "PARSE", "message": info["message"]}]})
        try:
            diags = Linter(reg).lint(pipeline)
        except Exception as exc:  # request boundary: a linter bug must never break the editor
            log.exception("Linter failed")
            return jsonify({"issues": [], "warning": f"linter failed: {exc}"})
        issues = [{"line": d.line, "col": getattr(d, "col", None),
                   "severity": d.severity.value, "code": d.code, "message": d.message}
                  for d in diags]
        return jsonify({"issues": issues})

    @app.route("/api/parse", methods=["POST"])
    def api_parse() -> Any:
        code = _code(_body())
        if not code.strip():
            return jsonify({"nodes": [], "edges": [], "tree": []})
        try:
            pipeline = pxl_parse(code)
        except SyntaxError as exc:
            info = error_info(exc, code, "syntax")
            return jsonify({"error": info["message"], "error_info": info,
                            "nodes": [], "edges": [], "tree": []})
        body = _pipeline_body(pipeline)
        tree = FlowBuilder().tree(body)
        nodes, edges, _, _ = _flatten(tree, FlowBuilder())
        return jsonify({"nodes": nodes, "edges": edges, "tree": tree})


def _add_run_routes(app: Flask, st: _EditorState) -> None:
    root, reg, plugins, results, gate, dbg, ws = st.root, st.reg, st.plugins, st.results, st.gate, st.dbg, st.ws

    @app.route("/api/run", methods=["POST"])
    def api_run() -> Any:
        data = _body()
        code = _code(data)
        run_id = uuid.uuid4().hex

        pipeline_path, guard = ws.locate(data)
        empty = empty_run_payload(run_id)

        try:
            pipeline = pxl_parse(code)
        except SyntaxError as exc:
            info = error_info(exc, code, "syntax")
            return jsonify({**empty, "error": str(exc), "error_info": info})

        try:
            ticket = gate.acquire(timeout=2.0)
        except RunBlocked as exc:
            return jsonify({**empty, "error": str(exc), "error_info": _gate_info("stuck", exc)})
        if ticket is None:
            msg = "Another run is still in progress"
            return jsonify({**empty, "error": msg, "error_info": _gate_info("busy", msg)})

        loader = None
        if plugins:
            try:
                from pixlang.plugins import PluginLoader
                loader = PluginLoader(reg)
            except Exception:
                loader = None
        cancel = threading.Event()
        executor = CapturingExecutor(
            registry=reg, verbose=False, plugin_loader=loader,
            pipeline_path=pipeline_path, path_guard=guard, cancel=cancel,
            array_limits=EDITOR_LIMITS,
            profiler=Profiler() if data.get("profile") is True else None)

        stdout_buf = io.StringIO()
        outcome: dict[str, Any] = {}

        def work() -> None:
            try:
                with capture_thread_stdout(stdout_buf):
                    executor.run(pipeline)
            except BaseException as exc:  # noqa: BLE001 — thread boundary: report everything
                outcome["exc"] = exc
            finally:
                ticket.release()

        worker = threading.Thread(target=work, name=f"pixlang-run-{run_id[:8]}", daemon=True)
        t0 = time.perf_counter()
        worker.start()
        timeout = app.config["PIXLANG_RUN_TIMEOUT"]
        worker.join(timeout)
        timed_out = worker.is_alive()
        abandoned = False
        if timed_out:
            cancel.set()
            worker.join(gate.grace)
            if worker.is_alive():
                ticket.abandon(worker)
                abandoned = True
        wall_ms = (time.perf_counter() - t0) * 1000

        try:
            payload = build_run_payload(
                run_id=run_id, executor=executor, code=code, exc=outcome.get("exc"),
                timed_out=timed_out, timeout=timeout, stdout=stdout_buf.getvalue(),
                wall_ms=wall_ms, results=results, root=root, pipeline_path=pipeline_path,
                loader=loader, abandoned=abandoned)
        except Exception as exc:  # noqa: BLE001 — a value the pipeline made must not turn into HTTP 500
            message = f"The result could not be built: {type(exc).__name__}: {exc}"
            payload = {**empty, "error": message,
                       "error_info": {"kind": "runtime", "message": message, "line": None,
                                      "col": None, "file": None, "raw": "", "type": "Error"}}
        return jsonify(payload)

    @app.route("/api/result/<run_id>/<name>")
    def api_result(run_id: str, name: str) -> Any:
        m = re.fullmatch(r"([a-z0-9]{1,16})(\.thumb)?\.png", name)
        if not re.fullmatch(r"[0-9a-f]{32}", run_id) or not m:
            abort(404)
        data = results.png(run_id, m.group(1), bool(m.group(2)))
        if data is None:
            data = dbg.png(run_id, m.group(1), bool(m.group(2)))
        if data is None:
            abort(404)
        resp = Response(data, mimetype="image/png")
        resp.headers["Cache-Control"] = "private, max-age=3600, immutable"
        return resp


def _add_debug_routes(app: Flask, st: _EditorState) -> None:
    dbg, ws = st.dbg, st.ws

    def _session(sid: str) -> Any:
        s = dbg.get(sid) if re.fullmatch(r"[0-9a-f]{32}", sid) else None
        if s is None:
            abort(404)
        return s

    @app.route("/api/debug/start", methods=["POST"])
    def api_debug_start() -> Any:
        data = _body()
        code = _code(data)
        try:
            bps = normalize_breakpoints(data.get("breakpoints", data.get("lines")))
            file_bps = normalize_file_breakpoints(data.get("file_breakpoints"))
            watch = normalize_watch(data.get("watch"))
        except DebugError as exc:
            return _err(str(exc), 400)
        entry = data.get("stop_on_entry")
        if entry is not None and not isinstance(entry, bool):
            return _err("stop_on_entry must be a boolean", 400)
        pipeline_path, guard = ws.locate(data)
        try:
            pipeline = pxl_parse(code)
        except SyntaxError as exc:
            return jsonify(dbg.failed(code=code, exc=exc).view())
        try:
            sess = dbg.start(code=code, pipeline=pipeline, pipeline_path=pipeline_path,
                             guard=guard, breakpoints=bps, watch=watch, stop_on_entry=entry,
                             file_breakpoints=file_bps)
        except RuntimeError as exc:
            return _err(str(exc), 409)
        return jsonify(sess.wait_for_change(1, 1.0))

    @app.route("/api/debug/stop", methods=["POST"])
    def api_debug_stop() -> Any:
        """Stop whatever session is active (used when a page reloads)."""
        active = dbg.active()
        if active is not None:
            active.stop()
        return jsonify({"ok": True, "session_id": active.id if active else None})

    @app.route("/api/debug/<sid>/state")
    def api_debug_state(sid: str) -> Any:
        s = _session(sid)
        try:
            after = int(request.args.get("wait", ""))
            timeout = min(30.0, max(0.0, float(request.args.get("timeout", "25"))))
        except ValueError:
            after, timeout = None, 0.0
        if after is None:
            return jsonify(s.view())
        return jsonify(s.wait_for_change(after, timeout))

    @app.route("/api/debug/<sid>/control", methods=["POST"])
    def api_debug_control(sid: str) -> Any:
        s = _session(sid)
        data = _body()
        try:
            return jsonify(s.control(str(data.get("action", "")),
                                     settle=min(5.0, max(0.0, float(data.get("settle", 1.0))))))
        except DebugError as exc:
            return _err(str(exc), 400)
        except (TypeError, ValueError):
            return _err("settle must be a number", 400)
        except PermissionError as exc:
            return _err(str(exc), 409)

    @app.route("/api/debug/<sid>/breakpoints", methods=["POST"])
    def api_debug_breakpoints(sid: str) -> Any:
        s = _session(sid)
        data = _body()
        try:
            items = normalize_breakpoints(data.get("breakpoints", data.get("lines")))
            file_items = (normalize_file_breakpoints(data["file_breakpoints"])
                          if "file_breakpoints" in data else None)
        except DebugError as exc:
            return _err(str(exc), 400)
        s.set_breakpoints(items, file_items)
        return jsonify(s.view())

    @app.route("/api/debug/<sid>/source")
    def api_debug_source(sid: str) -> Any:
        """Text of a file the session linked (an IMPORTed or INCLUDEd one)."""
        found = _session(sid).source(request.args.get("file", ""))
        if found is None:
            return _err("No such file in this debug session", 404)
        return jsonify(found)

    @app.route("/api/debug/<sid>/watch", methods=["POST"])
    def api_debug_watch(sid: str) -> Any:
        s = _session(sid)
        data = _body()
        try:
            exprs = normalize_watch(data.get("exprs", data.get("watch")))
        except DebugError as exc:
            return _err(str(exc), 400)
        s.set_watch(exprs)
        return jsonify(s.view())

    @app.route("/api/debug/<sid>/evaluate", methods=["POST"])
    def api_debug_evaluate(sid: str) -> Any:
        """Evaluate one expression in the paused frame (read-only)."""
        s = _session(sid)
        expr = _body().get("expr")
        if not isinstance(expr, str):
            return _err("expr must be a string", 400)
        return jsonify(s.evaluate_paused(expr))


def _add_file_routes(app: Flask, st: _EditorState) -> None:
    root, ws = st.root, st.ws

    @app.route("/api/files")
    def api_files() -> Any:
        files: list[dict] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames
                                 if not d.startswith(".") and d not in _SKIP_DIRS)
            for fn in sorted(filenames):
                if fn.lower().endswith(".pxl"):
                    p = Path(dirpath) / fn
                    try:
                        st = p.stat()
                    except OSError:
                        continue
                    if not ws.listed(p):
                        continue
                    files.append({"path": p.relative_to(root).as_posix(), "name": fn, "size": st.st_size,
                                  "mtime": st.st_mtime})
                    if len(files) >= MAX_LISTED_FILES:
                        break
            if len(files) >= MAX_LISTED_FILES:
                break
        return jsonify({"root": str(root), "name": root.name or str(root), "files": files,
                        "truncated": len(files) >= MAX_LISTED_FILES})

    @app.route("/api/files/read", methods=["POST"])
    def api_files_read() -> Any:
        p = ws.ws_path(_body().get("path"), must_exist=True)
        if p is None:
            return _err("File not found or outside the workspace", 404)
        try:
            return jsonify({"path": ws.rel(p), "code": read_capped(p)})
        except TooLarge as exc:
            return _err(f"Cannot open {exc}", 413)
        except (OSError, UnicodeDecodeError) as exc:
            return _err(f"Could not read file: {exc.__class__.__name__}", 400)

    @app.route("/api/files/save", methods=["POST"])
    def api_files_save() -> Any:
        data = _body()
        code = _code(data)
        p = ws.ws_path(data.get("path"))
        if p is None:
            return _err("Path must be a .pxl file inside the workspace", 400)
        if data.get("create") and p.exists():
            return _err("A file with that name already exists", 409)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(code, encoding="utf-8")
        except OSError as exc:
            return _err(f"Could not save: {exc.strerror or exc}", 500)
        return jsonify({"ok": True, "path": ws.rel(p)})

    @app.route("/api/template", methods=["POST"])
    def api_template() -> Any:
        rel = _body().get("path")
        p = ws.ws_path(rel) if rel else None
        d = p.parent if p is not None else root
        return jsonify({"code": new_file_template(d, root)})


def _add_example_routes(app: Flask, st: _EditorState) -> None:
    ex_dir = st.ex_dir

    @app.route("/api/examples")
    def api_examples() -> Any:
        examples = []
        for p in sorted(ex_dir.glob("*.pxl")):
            desc = ""
            try:
                text = read_capped(p)
            except TooLarge:
                text = ""       # the listing must not stall on a file the editor would not open
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("#"):
                    d = stripped.lstrip("#").strip().strip("─").strip()
                    if d and not d.lower().startswith(("file:", "run:")):
                        desc = d
                        break
            examples.append({"name": p.stem, "description": desc})
        return jsonify({"examples": examples})

    @app.route("/api/examples/<name>")
    def api_example_code(name: str) -> Any:
        safe = "".join(c for c in name if c.isalnum() or c == "_")
        path = ex_dir / f"{safe}.pxl"
        if not path.is_file():
            return jsonify({"error": f"Example '{safe}' not found"}), 404
        try:
            return jsonify({"code": read_capped(path), "name": safe})
        except TooLarge as exc:
            return _err(f"Cannot open {exc}", 413)


def _add_workspace_state_routes(app: Flask, st: _EditorState) -> None:
    @app.route("/api/workspace/save", methods=["POST"])
    def api_workspace_save() -> Any:
        workspace = _body().get("workspace", {})
        try:
            WS = _workspace_file()
            WS.write_text(json.dumps(workspace, indent=2), encoding="utf-8")
            return jsonify({"ok": True})
        except (OSError, TypeError, ValueError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 500

    @app.route("/api/workspace/load")
    def api_workspace_load() -> Any:
        WS = _workspace_file()
        if not WS.exists():
            return jsonify({"workspace": None})
        try:
            return jsonify({"workspace": json.loads(WS.read_text(encoding="utf-8"))})
        except (json.JSONDecodeError, OSError):
            return jsonify({"workspace": None})


def _add_error_handlers(app: Flask, st: _EditorState) -> None:
    @app.errorhandler(RecursionError)
    def _too_deep(_e: Any) -> Any:
        return _err("The pipeline is nested too deeply to be analysed", 400)

    @app.errorhandler(413)
    def _too_large(_e: Any) -> Any:
        return _err("Request too large", 413)

    @app.errorhandler(400)
    def _bad(_e: Any) -> Any:
        return _err("Bad request", 400)


def create_app(workspace: str | os.PathLike | None = None, *,
               token: str | None = None,
               run_timeout: float = DEFAULT_TIMEOUT_S,
               plugins: bool = True,
               registry: CommandRegistry | None = None,
               examples_dir: Path | None = None,
               debug_idle_timeout: float | None = None,
               require_launch_secret: bool = True,
               launch_secret: str | None = None) -> Flask:
    """Build an editor app.

    workspace    — root directory for file browsing / saving (default: CWD)
    token        — API token (default: random per process)
    run_timeout  — seconds before a pipeline run is reported as timed out
    plugins      — load local/entry-point plugins for runs (into a private
                   copy of the registry, never the global one)
    debug_idle_timeout — seconds a paused debug session may sit untouched
                   before it is stopped (default: 10 minutes)
    require_launch_secret — serve the page (and its API token) only to a browser
                   that presented the launch secret (``app.config["PIXLANG_LAUNCH_SECRET"]``,
                   or *launch_secret*) and holds the cookie that gives; ``pixlang editor``
                   prints the address carrying it. Turn it off only for an embedder that
                   puts its own authentication in front of the editor.
    """
    root = Path(workspace or os.getcwd()).resolve()
    ex_dir = (examples_dir or EXAMPLES_DIR).resolve()
    api_token = token or secrets.token_urlsafe(32)
    reg = (registry or pxl_registry).copy() if plugins else (registry or pxl_registry)

    app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
    app.json = _StrictJsonProvider(app)
    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
    app.config["PIXLANG_TOKEN"] = api_token
    secret = (launch_secret or secrets.token_urlsafe(24)) if require_launch_secret else None
    app.config["PIXLANG_LAUNCH_SECRET"] = secret
    app.config["PIXLANG_WORKSPACE"] = root
    app.config["PIXLANG_RUN_TIMEOUT"] = float(run_timeout)

    results = ResultStore()
    gate = RunGate()
    app.config["PIXLANG_GATE"] = gate

    dbg = DebugManager(
        registry=reg, root=root, gate=gate, results=results, plugins=plugins,
        timeout_fn=lambda: app.config["PIXLANG_RUN_TIMEOUT"],
        idle_timeout=DEFAULT_IDLE_TIMEOUT_S if debug_idle_timeout is None
        else float(debug_idle_timeout))
    app.config["PIXLANG_DEBUG"] = dbg

    st = _EditorState(root=root, ex_dir=ex_dir, token=api_token, reg=reg, plugins=plugins,
                      results=results, gate=gate, dbg=dbg, ws=_Workspace(root, ex_dir),
                      launch_secret=secret)
    _add_request_guards(app, st)
    _add_index_route(app, st)
    _add_language_routes(app, st)
    _add_analysis_routes(app, st)
    _add_run_routes(app, st)
    _add_debug_routes(app, st)
    _add_file_routes(app, st)
    _add_example_routes(app, st)
    _add_workspace_state_routes(app, st)
    _add_error_handlers(app, st)

    return app


def _workspace_file() -> Path:
    # looked up at call time so tests can monkeypatch WORKSPACE_FILE
    return WORKSPACE_FILE


def default_app() -> Flask:
    """The shared default app, built on first use with the workspace set to
    the CWD at that moment, not the CWD at import time."""
    global _default_app
    if _default_app is None:
        _default_app = create_app()
    return _default_app


def __getattr__(name: str) -> Any:
    if name == "app":
        return default_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
