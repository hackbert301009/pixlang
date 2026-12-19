"""Small language-core messages: names on fixed-shape statements, huge values, empty means."""
import math
import warnings

import pytest

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, PixSyntaxError, parse


def run(source):
    ex = Executor(registry)
    ex.run(parse(source))
    return ex


@pytest.mark.parametrize("source", [
    "ROI x=1 y=2 w=3 h=4\nROI_RESET",
    "ROI 1 2 3 h=4\nROI_RESET",
    "ROI 1 2 3 4 h=4\nROI_RESET",
    "FRAME x=1 y=2\nEND",
    "FRAME 1 y=2\nEND",
])
def test_fixed_shape_statements_say_they_take_no_names(source):
    with pytest.raises(PixSyntaxError, match="does not take names"):
        parse(source)


def test_mean_of_an_empty_region_is_nan_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ex = run("ALLOC b 4 4\nSET m mean(b[2:2, :])\n")
    assert math.isnan(ex.context["vars"]["m"])


def test_roi_error_shortens_a_huge_coordinate():
    with pytest.raises(PixRuntimeError) as err:
        run("USE ZEROS(10, 10)\nROI 1e308 0 5 5\nROI_RESET\n")
    assert len(str(err.value)) < 200


def test_nested_frames_that_overflow_are_rejected():
    with pytest.raises(PixRuntimeError, match=r"\[FRAME\].*finite"):
        run("USE ZEROS(4, 4)\nFRAME 1e308 0\n FRAME 1e308 0\n  BLUR 3\n END\nEND\n")
