"""DRAW_TEXT names the parameter when a position cannot be drawn, with or without a rotated FRAME."""
import cv2
import numpy as np
import pytest

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse

NOT_A_NUMBER = "SET n (1e300 * 1e300 - 1e300 * 1e300)\n"
INFINITY = "SET n (1e300 * 1e300)\n"


def failure(tmp_path, body):
    cv2.imwrite(str(tmp_path / "part.png"), np.zeros((60, 60, 3), np.uint8))
    ex = Executor(registry=registry)
    with pytest.raises(PixRuntimeError) as err:
        ex.run(parse(f'LOAD "{(tmp_path / "part.png").as_posix()}"\n{body}'))
    return str(err.value)


@pytest.mark.parametrize("position", ["1e300", "-1e300", "3000000000"])
def test_a_position_beyond_the_pixel_range_is_named(tmp_path, position):
    message = failure(tmp_path, f'DRAW_TEXT "a" {position} 5')
    assert "[DRAW_TEXT] x must be a whole number of pixels within" in message
    assert "OpenCV" not in message and "overload" not in message


def test_the_y_position_is_checked_too(tmp_path):
    assert "[DRAW_TEXT] y must be a whole number of pixels within" in failure(tmp_path, 'DRAW_TEXT "a" 5 1e300')


@pytest.mark.parametrize("setup, shown", [(NOT_A_NUMBER, "nan"), (INFINITY, "inf")])
def test_a_non_finite_position_in_a_rotated_frame_names_the_parameter(tmp_path, setup, shown):
    message = failure(tmp_path, f'{setup}FRAME 5 5 angle=30\nDRAW_TEXT "a" $n 5\nEND')
    assert f"[DRAW_TEXT] parameter 'x' is {shown}, not a position that can be turned" in message
    assert "cannot convert" not in message
