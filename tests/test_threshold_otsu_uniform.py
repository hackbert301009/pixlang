"""An image with a single value has no Otsu level, so nothing is foreground."""
import numpy as np
import pytest
from helpers import pxl_path

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import parse


@pytest.mark.parametrize("value", [0, 1, 100, 255])
def test_uniform_image_gives_an_empty_mask(value):
    img = np.full((20, 30), value, np.uint8)
    out = registry.invoke("THRESHOLD_OTSU", img, [], {})
    assert out.shape == img.shape and not out.any()


def test_uniform_colour_image_gives_an_empty_mask():
    out = registry.invoke("THRESHOLD_OTSU", np.full((8, 8, 3), 90, np.uint8), [], {})
    assert not out.any()


def test_two_valued_image_still_splits():
    img = np.zeros((10, 10), np.uint8)
    img[:, 5:] = 200
    out = registry.invoke("THRESHOLD_OTSU", img, [], {})
    assert out[:, :5].max() == 0 and out[:, 5:].min() == 255


def test_empty_scene_counts_no_blobs(tmp_path):
    import cv2
    path = tmp_path / "empty.png"
    cv2.imwrite(str(path), np.full((40, 40), 120, np.uint8))
    ex = Executor(registry=registry)
    ex.run(parse(f'LOAD "{pxl_path(path)}"\nTHRESHOLD_OTSU\nBLOBS 10\n'))
    assert ex.context["vars"]["blobs_n"] == 0
