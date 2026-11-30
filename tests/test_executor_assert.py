"""ASSERT: every subject, pass, fail and custom message."""
import numpy as np
import pytest
from helpers import bgr, gray

from pixlang.batch import register_batch_commands
from pixlang.commands.builtin import _wrap, register_all, register_v03, register_v04
from pixlang.commands.registry import CommandRegistry
from pixlang.executor import Executor


@pytest.fixture
def reg():
    r = CommandRegistry()
    register_all(r)
    register_v03(r)
    register_v04(r)
    register_batch_commands(r)
    return r


class TestExecutorAssert:

    def _make_ctx(self):
        return {"checkpoints": {}, "vars": {}, "stats": {
            "commands_executed": 0, "total_ms": 0.0, "command_times": {}}}

    def _run_assert(self, reg, img, subject, op, expected, message=""):
        from pixlang.parser.ast_nodes import AssertStmt
        stmt = AssertStmt(subject=subject, op=op, expected=expected,
                          message=message, line=1)
        ex = Executor(registry=reg)
        return ex._exec_assert(stmt, img)

    def test_assert_width_pass(self, reg):
        img = bgr(100, 200)
        self._run_assert(reg, img, "width", "==", 200)  # no exception

    def test_assert_width_fail(self, reg):
        img = bgr(100, 200)
        with pytest.raises(AssertionError, match="width"):
            self._run_assert(reg, img, "width", "==", 999)

    def test_assert_height_pass(self, reg):
        img = bgr(120, 80)
        self._run_assert(reg, img, "height", "==", 120)

    def test_assert_channels_bgr(self, reg):
        img = bgr(80, 100)
        self._run_assert(reg, img, "channels", "==", 3)

    def test_assert_channels_gray(self, reg):
        img = gray(80, 100)
        self._run_assert(reg, img, "channels", "==", 1)

    def test_assert_min(self, reg):
        img = np.full((50, 50, 3), 10, dtype=np.uint8)
        self._run_assert(reg, img, "min", ">=", 5)

    def test_assert_max(self, reg):
        img = np.full((50, 50, 3), 200, dtype=np.uint8)
        self._run_assert(reg, img, "max", "<=", 255)

    def test_assert_contour_count(self, reg):
        wrapped = _wrap(gray(80, 100))
        wrapped["contours"] = ["c1", "c2", "c3"]
        from pixlang.parser.ast_nodes import AssertStmt
        stmt = AssertStmt(subject="contour_count", op="==", expected=3, line=1)
        ex = Executor(registry=reg)
        ex._exec_assert(stmt, wrapped)  # no exception

    def test_assert_custom_message_in_error(self, reg):
        img = bgr(100, 200)
        with pytest.raises(AssertionError, match="Must be 999 wide"):
            self._run_assert(reg, img, "width", "==", 999, "Must be 999 wide")

    def test_assert_all_ops(self, reg):
        img = bgr(100, 200)  # width=200
        cases = [
            ("width", "==",  200, True),
            ("width", "!=",  100, True),
            ("width", ">",   100, True),
            ("width", "<",   300, True),
            ("width", ">=",  200, True),
            ("width", "<=",  200, True),
            ("width", "==",  999, False),
        ]
        for subject, op, val, should_pass in cases:
            if should_pass:
                self._run_assert(reg, img, subject, op, val)
            else:
                with pytest.raises(AssertionError):
                    self._run_assert(reg, img, subject, op, val)

    def test_assert_unknown_subject_raises(self, reg):
        from pixlang.parser.ast_nodes import AssertStmt
        stmt = AssertStmt(subject="pixel_density", op="==", expected=1, line=1)
        ex = Executor(registry=reg)
        with pytest.raises(RuntimeError, match="Unknown subject"):
            ex._exec_assert(stmt, bgr(80, 100))

    def test_assert_no_image_raises(self, reg):
        from pixlang.parser.ast_nodes import AssertStmt
        stmt = AssertStmt(subject="width", op="==", expected=100, line=1)
        ex = Executor(registry=reg)
        with pytest.raises(RuntimeError):
            ex._exec_assert(stmt, None)
