"""A frame angle is taken modulo a full turn before it is converted, so huge angles stay accurate."""
import math

import pytest

from pixlang.commands.frames import Frame, sin_cos


def image_point(angle):
    return Frame(0.0, 0.0, angle).to_image(10.0, 3.0)


@pytest.mark.parametrize("angle", [30.0, -45.0, 135.0, 89.5])
@pytest.mark.parametrize("turns", [1, -3, 1000, 10 ** 6])
def test_whole_turns_do_not_change_the_result(angle, turns):
    expected = image_point(angle)
    got = image_point(angle + 360.0 * turns)
    assert got == pytest.approx(expected, abs=1e-6)


def test_a_huge_angle_equals_its_remainder():
    huge = 1e19
    assert sin_cos(huge) == sin_cos(math.remainder(huge, 360.0))
    assert image_point(huge) == image_point(math.remainder(huge, 360.0))


@pytest.mark.parametrize("angle, expected", [
    (90.0, (-3.0, 10.0)), (90.0 + 360.0 * 10 ** 6, (-3.0, 10.0)),
    (-90.0 - 360.0 * 10 ** 6, (3.0, -10.0)), (180.0 + 360.0 * 10 ** 9, (-10.0, -3.0)),
])
def test_quarter_turns_stay_exact_after_many_turns(angle, expected):
    assert image_point(angle) == expected
