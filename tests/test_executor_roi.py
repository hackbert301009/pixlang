"""ROI: crop, run body, paste back, shape handling, bounds."""
import numpy as np
import pytest
from helpers import bgr

from pixlang.batch import register_batch_commands
from pixlang.commands.builtin import _unwrap, register_all, register_v03, register_v04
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


class TestExecutorROI:

    def test_roi_processes_region_only(self, reg):
        """Commands inside ROI should only modify the specified region."""
        # White image — invert inside top-left quarter should make it black there
        img = np.full((100, 100, 3), 255, dtype=np.uint8)

        @reg.register("MAKE_BLACK", source="test")
        def _black(image):
            img_in, meta = _unwrap(image)
            return np.zeros_like(img_in)

        from pixlang.parser.ast_nodes import Command, RoiBlock
        roi = RoiBlock(x=0, y=0, w=50, h=50, line=1,
                       body=[Command(name="MAKE_BLACK", args=[], line=2)])
        ex = Executor(registry=reg)
        result = ex._exec_roi(roi, img)
        out, _ = _unwrap(result)

        # Top-left region should now be black
        assert out[:50, :50].max() == 0
        # Rest should remain white
        assert out[50:, 50:].min() == 255

    def test_roi_pastes_result_back(self, reg):
        """Full image shape must be preserved after ROI."""
        img    = bgr(200, 300)
        from pixlang.parser.ast_nodes import Command, RoiBlock
        roi = RoiBlock(x=10, y=10, w=50, h=40, line=1,
                       body=[Command(name="GRAYSCALE", args=[], line=2)])
        ex = Executor(registry=reg)
        result = ex._exec_roi(roi, img)
        out, _ = _unwrap(result)
        assert out.shape[:2] == (200, 300)

    def test_roi_out_of_bounds_raises(self, reg):
        img = bgr(50, 50)
        from pixlang.parser.ast_nodes import RoiBlock
        roi = RoiBlock(x=100, y=100, w=200, h=200, line=1, body=[])
        ex = Executor(registry=reg)
        with pytest.raises(RuntimeError, match="outside image bounds"):
            ex._exec_roi(roi, img)

    def test_roi_var_resolved(self, reg):
        """ROI coordinates can be $variables."""
        from pixlang.parser.ast_nodes import Command, RoiBlock, VarRef
        img = bgr(100, 100)
        roi = RoiBlock(
            x=VarRef(var_name="rx", line=1),
            y=VarRef(var_name="ry", line=1),
            w=40, h=40, line=1,
            body=[Command(name="GRAYSCALE", args=[], line=2)]
        )
        ex = Executor(registry=reg)
        ex.context["vars"]["rx"] = 10
        ex.context["vars"]["ry"] = 10
        result = ex._exec_roi(roi, img)
        out, _ = _unwrap(result)
        assert out.shape[:2] == (100, 100)

    def test_roi_clamps_to_bounds(self, reg):
        """ROI that extends past image edge should be clamped."""
        img = bgr(50, 50)
        from pixlang.parser.ast_nodes import Command, RoiBlock
        # x=30, y=30, w=100, h=100 — extends well past 50x50
        roi = RoiBlock(x=30, y=30, w=100, h=100, line=1,
                       body=[Command(name="BLUR", args=[3], line=2)])
        ex = Executor(registry=reg)
        result = ex._exec_roi(roi, img)
        out, _ = _unwrap(result)
        assert out.shape[:2] == (50, 50)

    def test_roi_no_image_raises(self, reg):
        from pixlang.parser.ast_nodes import RoiBlock
        roi = RoiBlock(x=0, y=0, w=10, h=10, line=1, body=[])
        ex = Executor(registry=reg)
        with pytest.raises(RuntimeError):
            ex._exec_roi(roi, None)
