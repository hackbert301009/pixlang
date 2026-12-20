"""An Executor that keeps what an embedder shows afterwards: images, timing, visited lines."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Optional

from pixlang.commands.cancel import CANCEL_KEY, check_cancel
from pixlang.commands.confine import PathConfinementError
from pixlang.parser.ast_nodes import Command, IncludeStmt, Pipeline

from .engine import Executor


class CapturingExecutor(Executor):
    """Executor that retains the final / partial / first-LOAD images, per-line
    timing, visited lines, and supports cooperative cancellation."""

    def __init__(self, *args: Any, cancel: Optional[threading.Event] = None,
                 **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.final_image: Any = None
        self.last_image: Any = None
        self.before_image: Any = None
        self.cancel = cancel or threading.Event()
        self.context[CANCEL_KEY] = self.cancel
        self.line_times: dict[int, dict] = {}
        self.visited: set[int] = set()
        self.current_line: Optional[int] = None

    def _check_cancel(self) -> None:
        check_cancel(self.context)

    def on_statement(self, stmt: Any) -> None:
        self._check_cancel()
        if self.include_depth == 0 and stmt.file is None:     # lines of the edited file only
            line = stmt.line
            if isinstance(line, int) and line > 0:
                self.visited.add(line)
                self.current_line = line

    def run(self, pipeline: Pipeline) -> Any:
        result = super().run(pipeline)
        if result is not None:
            self.final_image = result
        return result

    def before_command(self, cmd: Command) -> Command:
        self._check_cancel()
        return cmd

    def after_command(self, cmd: Command, elapsed_ms: float) -> None:
        if cmd.file is None and cmd.line:      # a line number means nothing without its file
            rec = self.line_times.setdefault(cmd.line, {"ms": 0.0, "count": 0, "name": cmd.name})
            rec["ms"] += elapsed_ms
            rec["count"] += 1
        self.last_image = self.image
        if self.before_image is None and cmd.name == "LOAD" and self.image is not None:
            self.before_image = self.image

    def check_include_path(self, inc_path: Path, stmt: IncludeStmt) -> None:
        if self.path_guard is None:
            return
        try:
            self.path_guard.check_module(inc_path)
        except PathConfinementError as exc:
            raise RuntimeError(f"[INCLUDE] {exc} (line {stmt.line})") from None

    def include_error(self, exc: SyntaxError, stmt: IncludeStmt) -> BaseException:
        return RuntimeError(f"[INCLUDE] Syntax error in '{stmt.path}' (line {stmt.line})")
