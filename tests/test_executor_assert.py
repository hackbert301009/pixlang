"""ASSERT: every subject, pass, fail and custom message."""
import cv2
import numpy as np
import pytest
from helpers import bgr, gray

from pixlang.batch import register_batch_commands
from pixlang.commands.builtin import register_all, register_v03, register_v04
from pixlang.commands.registry import CommandRegistry
from pixlang.executor import Executor, Verdict
from pixlang.parser import PixAssertionError, PixRuntimeError, parse


@pytest.fixture
def reg():
    r = CommandRegistry()
    register_all(r)
    register_v03(r)
    register_v04(r)
    register_batch_commands(r)
    return r


class TestExecutorAssert:

    def _run_assert(self, reg, tmp_path, img, subject, op, expected, message=""):
        """Run ``LOAD`` + ``ASSERT`` on *img*; a passing ASSERT records nothing."""
        path = tmp_path / "img.png"
        cv2.imwrite(str(path), img)
        note = f' "{message}"' if message else ""
        ex = Executor(registry=reg)
        ex.run(parse(f'LOAD "{path}"\nASSERT {subject} {op} {expected}{note}\n'))
        return ex

    def _assert_passed(self, ex, img):
        assert ex.verdict is Verdict.PASS
        assert ex.results == ()
        assert np.array_equal(ex.image, img)

    def test_assert_width_pass(self, reg, tmp_path):
        img = bgr(100, 200)
        self._assert_passed(self._run_assert(reg, tmp_path, img, "width", "==", 200), img)

    def test_assert_width_fail(self, reg, tmp_path):
        img = bgr(100, 200)
        with pytest.raises(PixAssertionError, match="width"):
            self._run_assert(reg, tmp_path, img, "width", "==", 999)

    def test_assert_height_pass(self, reg, tmp_path):
        img = bgr(120, 80)
        self._assert_passed(self._run_assert(reg, tmp_path, img, "height", "==", 120), img)

    def test_assert_channels_bgr(self, reg, tmp_path):
        img = bgr(80, 100)
        self._assert_passed(self._run_assert(reg, tmp_path, img, "channels", "==", 3), img)

    def test_assert_channels_gray(self, reg, tmp_path):
        img = gray(80, 100)
        self._assert_passed(self._run_assert(reg, tmp_path, img, "channels", "==", 1), img)

    def test_assert_min(self, reg, tmp_path):
        img = np.full((50, 50, 3), 10, dtype=np.uint8)
        self._assert_passed(self._run_assert(reg, tmp_path, img, "min", ">=", 5), img)

    def test_assert_max(self, reg, tmp_path):
        img = np.full((50, 50, 3), 200, dtype=np.uint8)
        self._assert_passed(self._run_assert(reg, tmp_path, img, "max", "<=", 255), img)

    def test_assert_contour_count(self, reg, tmp_path):
        canvas = np.zeros((80, 100), np.uint8)
        for x in (5, 40, 75):
            cv2.rectangle(canvas, (x, 10), (x + 10, 30), 255, -1)
        path = tmp_path / "three.png"
        cv2.imwrite(str(path), canvas)
        ex = Executor(registry=reg)
        ex.run(parse(f'LOAD "{path}"\nFIND_CONTOURS\nASSERT contour_count == 3\n'))
        assert ex.verdict is Verdict.PASS
        assert ex.results == ()

    def test_assert_custom_message_in_error(self, reg, tmp_path):
        img = bgr(100, 200)
        with pytest.raises(PixAssertionError, match="Must be 999 wide"):
            self._run_assert(reg, tmp_path, img, "width", "==", 999, "Must be 999 wide")

    def test_failed_assert_is_recorded_with_its_message(self, reg, tmp_path):
        ex = Executor(registry=reg)
        path = tmp_path / "img.png"
        cv2.imwrite(str(path), bgr(100, 200))
        with pytest.raises(PixAssertionError):
            ex.run(parse(f'LOAD "{path}"\nASSERT width == 999 "Must be 999 wide"\n'))
        (check,) = ex.results
        assert not check.passed and check.message == "Must be 999 wide"
        assert check.operands == (200, 999)
        assert ex.verdict is Verdict.FAIL

    def test_assert_all_ops(self, reg, tmp_path):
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
                self._assert_passed(self._run_assert(reg, tmp_path, img, subject, op, val), img)
            else:
                with pytest.raises(PixAssertionError):
                    self._run_assert(reg, tmp_path, img, subject, op, val)

    def test_assert_unknown_subject_raises(self, reg, tmp_path):
        with pytest.raises(PixRuntimeError, match="Unknown subject"):
            self._run_assert(reg, tmp_path, bgr(80, 100), "pixel_density", "==", 1)

    def test_assert_no_image_raises(self, reg):
        with pytest.raises(PixRuntimeError, match="No image"):
            Executor(registry=reg).run(parse("ASSERT width == 100\n"))
