"""CALIBRATE and CALIBRATE_FROM set the pixel scale used by measuring commands."""
import math

import numpy as np
import pytest

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import parse


def invoke(name, *args, image=None):
    ctx = {"vars": {}, "checkpoints": {}}
    out = registry.invoke(name, image, list(args), ctx)
    return ctx["vars"], out


def test_calibrate_sets_both_scales():
    v, _ = invoke("CALIBRATE", 0.04)
    assert v["mm_per_px"] == 0.04
    assert v["px_per_mm"] == pytest.approx(25.0)


def test_calibrate_does_not_need_an_image_and_passes_it_through():
    img = np.zeros((4, 4), np.uint8)
    _, out = invoke("CALIBRATE", 0.5, image=img)
    assert out is img


@pytest.mark.parametrize("bad", [0, -0.1])
def test_calibrate_rejects_non_positive_scales(bad):
    with pytest.raises(ValueError, match=r"\[CALIBRATE\] mm_per_px must be > 0"):
        invoke("CALIBRATE", bad)


@pytest.mark.parametrize("bad", [math.inf, math.nan])
def test_calibrate_rejects_non_finite_scales(bad):
    with pytest.raises(TypeError, match=r"\[CALIBRATE\] parameter 'mm_per_px'.*finite"):
        invoke("CALIBRATE", bad)


def test_calibrate_from_two_points_of_a_known_distance():
    # a 3-4-5 triangle: 50 px long, 20 mm
    v, _ = invoke("CALIBRATE_FROM", 10, 20, 40, 60, 20)
    assert v["mm_per_px"] == pytest.approx(0.4)
    assert v["px_per_mm"] == pytest.approx(2.5)


def test_calibrate_from_identical_points_and_bad_length():
    with pytest.raises(ValueError, match="points are identical"):
        invoke("CALIBRATE_FROM", 5, 5, 5, 5, 10)
    with pytest.raises(ValueError, match="known_mm must be > 0"):
        invoke("CALIBRATE_FROM", 0, 0, 10, 0, 0)


def test_variables_are_usable_in_a_pipeline():
    ex = Executor(registry=registry)
    ex.run(parse("CALIBRATE_FROM 0 0 200 0 10\nSET width_mm 80 * $mm_per_px\n"))
    assert ex.context["vars"]["width_mm"] == pytest.approx(4.0)
