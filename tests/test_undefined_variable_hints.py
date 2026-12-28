"""An undefined variable says what usually defines it."""
import numpy as np
import pytest
from helpers import pxl_path

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse


def fail(source):
    ex = Executor(registry=registry)
    with pytest.raises(PixRuntimeError) as info:
        ex.run(parse(source))
    return str(info.value)


def test_calibrated_name_points_at_the_missing_scale():
    message = fail("CHECK $cal_dist_mm < 5\n")
    assert "mm_per_px is not set" in message
    assert "CALIBRATE" in message and "SET mm_per_px" in message


def test_calibrated_name_does_not_blame_the_scale_when_it_is_set():
    message = fail("CALIBRATE 0.1\nCHECK $nothing_mm < 5\n")
    assert "mm_per_px is not set" not in message


def test_input_points_at_var_and_pixlang_test():
    message = fail("SET a $input\n")
    assert "--var input=" in message and "pixlang test" in message


def test_if_on_an_image_property_suggests_the_underscore_form(tmp_path):
    import cv2
    path = tmp_path / "a.png"
    cv2.imwrite(str(path), np.zeros((4, 6), np.uint8))
    message = fail(f'LOAD "{pxl_path(path)}"\nIF width > 100\nPRINT_INFO\nENDIF\n')
    assert "_.width" in message
