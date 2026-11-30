"""ROI: crop, run body, paste back, shape handling, bounds."""
import cv2
import numpy as np
import pytest
from helpers import bgr

from pixlang.batch import register_batch_commands
from pixlang.commands.builtin import register_all, register_v03, register_v04
from pixlang.commands.image import unwrap
from pixlang.commands.registry import CommandRegistry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse


@pytest.fixture
def reg():
    r = CommandRegistry()
    register_all(r)
    register_v03(r)
    register_v04(r)
    register_batch_commands(r)
    return r


def run_roi(reg, tmp_path, img, source):
    """LOAD *img* from disk, run *source* on it and return the resulting image."""
    path = tmp_path / "in.png"
    cv2.imwrite(str(path), img)
    ex = Executor(registry=reg)
    ex.run(parse(f'LOAD "{path}"\n{source}\n'))
    return unwrap(ex.image)[0]


class TestExecutorROI:

    def test_roi_processes_region_only(self, reg, tmp_path):
        """Commands inside ROI should only modify the specified region."""
        img = np.full((100, 100, 3), 255, dtype=np.uint8)

        @reg.register("MAKE_BLACK", source="test")
        def _black(image):
            img_in, meta = unwrap(image)
            return np.zeros_like(img_in)

        out = run_roi(reg, tmp_path, img, "ROI 0 0 50 50\nMAKE_BLACK\nROI_RESET")
        assert out[:50, :50].max() == 0
        assert out[50:, 50:].min() == 255

    def test_roi_pastes_result_back(self, reg, tmp_path):
        """Full image shape must be preserved after ROI."""
        img = bgr(200, 300)
        out = run_roi(reg, tmp_path, img, "ROI 10 10 50 40\nGRAYSCALE\nROI_RESET")
        assert out.shape[:2] == (200, 300)
        assert np.array_equal(out[60:, :], img[60:, :])
        region = out[10:50, 10:60]
        assert (region[:, :, 0] == region[:, :, 1]).all() and (region[:, :, 1] == region[:, :, 2]).all()

    def test_roi_out_of_bounds_raises(self, reg, tmp_path):
        with pytest.raises(PixRuntimeError, match="outside image bounds"):
            run_roi(reg, tmp_path, bgr(50, 50), "ROI 100 100 200 200\nROI_RESET")

    def test_roi_var_resolved(self, reg, tmp_path):
        """ROI coordinates can be $variables."""
        img = bgr(100, 100)
        out = run_roi(reg, tmp_path, img,
                      "SET rx 10\nSET ry 10\nROI $rx $ry 40 40\nGRAYSCALE\nROI_RESET")
        assert out.shape[:2] == (100, 100)
        assert np.array_equal(out[:10, :], img[:10, :])
        assert not np.array_equal(out[10:50, 10:50], img[10:50, 10:50])

    def test_roi_clamps_to_bounds(self, reg, tmp_path):
        """ROI that extends past image edge should be clamped."""
        img = bgr(50, 50)
        out = run_roi(reg, tmp_path, img, "ROI 30 30 100 100\nBLUR 3\nROI_RESET")
        assert out.shape[:2] == (50, 50)
        assert np.array_equal(out[:30, :], img[:30, :])

    def test_roi_no_image_raises(self, reg):
        with pytest.raises(PixRuntimeError):
            Executor(registry=reg).run(parse("ROI 0 0 10 10\nROI_RESET\n"))
