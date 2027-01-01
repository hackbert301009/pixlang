"""A NaN or infinite float argument is refused, naming the command and the parameter."""
import math

import numpy as np
import pytest

from pixlang.commands import registry
from pixlang.commands.binding import ArgumentError
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse

NONFINITE = [math.nan, math.inf, -math.inf]


def image():
    return np.random.default_rng(0).integers(0, 256, (16, 16, 3), dtype=np.uint8)


@pytest.mark.parametrize("value", NONFINITE, ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("command,args,param", [
    ("ROTATE", [None], "angle"),
    ("GAMMA", [None], "g"),
    ("THRESHOLD", [None], "value"),
    ("CALIPER", [0, 0, 16, 16, "h", "any", 20, None], "sigma"),
    ("CALIPER", [0, 0, 16, 16, "h", "any", None], "threshold"),
])
def test_a_nonfinite_float_is_refused(command, args, param, value):
    args = [value if a is None else a for a in args]
    with pytest.raises(ArgumentError) as raised:
        registry.invoke(command, image(), args, {})
    assert command in str(raised.value)
    assert f"'{param}'" in str(raised.value)
    assert "finite" in str(raised.value)


@pytest.mark.parametrize("command", ["ROTATE", "GAMMA", "THRESHOLD"])
def test_a_missing_measurement_cannot_reach_an_image_command(command):
    source = ('SET m (1e308*10 - 1e308*10)\nALLOC b 16 16 3 u8 0\nUSE b\n'
              f"{command} $m\n")
    with pytest.raises(PixRuntimeError, match=f"{command}.*finite"):
        Executor(registry=registry).run(parse(source))


def test_text_that_reads_as_nan_is_refused_too():
    with pytest.raises(ArgumentError, match="finite"):
        registry.invoke("GAMMA", image(), ["nan"], {})


def test_finite_floats_still_work():
    registry.invoke("GAMMA", image(), [1.5], {})
    registry.invoke("ROTATE", image(), [-12.5], {})
