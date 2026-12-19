"""Integer buffers raise on // and % by zero like integer scalars; float buffers follow NumPy."""
import numpy as np
import pytest

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse


def run(source):
    ex = Executor(registry)
    ex.run(parse(source))
    return ex.context["vars"]


@pytest.mark.parametrize("dtype", ["u8", "i8", "u16", "i32", "u32"])
@pytest.mark.parametrize("op", ["//", "%"])
def test_integer_buffer_by_zero_scalar_raises(dtype, op):
    with pytest.raises(PixRuntimeError, match="division by zero"):
        run(f"ALLOC a 2 2 1 {dtype} 7\nSET r (a {op} 0)\n")


@pytest.mark.parametrize("op", ["//", "%"])
def test_integer_buffer_by_buffer_with_a_zero_element_raises(op):
    with pytest.raises(PixRuntimeError, match="division by zero"):
        run(f"ALLOC a 2 2 1 u8 7\nALLOC z 2 2 1 u8 1\nSET z[0, 1] 0\nSET r (a {op} z)\n")


def test_scalar_by_zero_buffer_raises():
    with pytest.raises(PixRuntimeError, match="division by zero"):
        run("ALLOC z 2 2 1 u8 0\nSET r (9 // z)\n")


def test_integer_buffer_by_nonzero_still_divides():
    v = run("ALLOC a 2 2 1 u8 7\nSET r (a // 2)\nSET x r[0, 0]\n")
    assert v["x"] == 3


@pytest.mark.parametrize("op", ["//", "%", "/"])
def test_float_buffer_by_zero_follows_numpy(op):
    v = run(f"ALLOC a 2 2 1 f32 7\nSET r (a {op} 0)\nSET x r[0, 0]\n")
    assert not np.isfinite(v["x"])


def test_integer_true_division_by_zero_is_not_an_error():
    v = run("ALLOC a 2 2 1 u8 7\nSET r (a / 0)\nSET x r[0, 0]\n")
    assert v["x"] == float("inf")
