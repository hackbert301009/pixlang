"""Whole-pixel rounding of a FRAME offset: nearest pixel, exact halves go up."""
import pytest

from pixlang.commands.frames import whole_pixels


@pytest.mark.parametrize("value,expected", [
    (0.49999999999999994, 0),
    (0.5, 1),
    (0.5000000000000001, 1),
    (-0.5, 0),
    (-0.5000000000000001, -1),
    (-0.49999999999999994, 0),
    (2.5, 3),
    (-2.5, -2),
    (1.4999999999999998, 1),
    (0, 0),
    (7, 7),
    (-3.2, -3),
    (4503599627370497.0, 4503599627370497),
])
def test_boundaries(value, expected):
    assert whole_pixels(value) == expected
