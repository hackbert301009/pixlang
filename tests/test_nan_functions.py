"""A builtin function returns NaN when a scalar argument is NaN, whatever the argument order."""
import math

import numpy as np
import pytest

from pixlang.commands import registry
from pixlang.commands.functions import BUILTIN_FUNCTIONS as FUNCTIONS
from pixlang.executor import Executor
from pixlang.executor.results import Verdict
from pixlang.parser import PixRuntimeError, parse

NAN = math.nan


@pytest.mark.parametrize("name", ["min", "max"])
@pytest.mark.parametrize("args", [
    (NAN, 3), (3, NAN), (NAN, NAN),
    (1, 2, NAN), (NAN, 1, 2), (1, NAN, 2), (NAN, 1.5, 2),
])
def test_scalar_min_and_max_with_a_nan_argument_are_nan(name, args):
    assert math.isnan(FUNCTIONS[name](*args))


@pytest.mark.parametrize("args", [(NAN, 0, 10), (5, NAN, 10), (5, 0, NAN), (NAN, NAN, NAN)])
def test_scalar_clamp_with_a_nan_argument_is_nan(args):
    assert math.isnan(FUNCTIONS["clamp"](*args))


@pytest.mark.parametrize("name,args,expected", [
    ("min", (3, 1, 2), 1), ("max", (3, 1, 2), 3), ("min", (2.5, 7), 2.5),
    ("clamp", (5, 0, 3), 3), ("clamp", (-5, 0, 3), 0), ("clamp", (1.5, 0, 3), 1.5),
])
def test_numbers_are_unchanged(name, args, expected):
    assert FUNCTIONS[name](*args) == expected


F32 = np.array([1, NAN, 3], np.float32)


@pytest.mark.parametrize("call", [
    lambda: FUNCTIONS["min"](F32), lambda: FUNCTIONS["max"](F32),
    lambda: FUNCTIONS["sum"](F32), lambda: FUNCTIONS["mean"](F32),
])
def test_buffer_reductions_propagate_nan(call):
    assert math.isnan(call())


@pytest.mark.parametrize("name", ["abs", "sqrt"])
def test_scalar_unary_functions_keep_nan(name):
    assert math.isnan(FUNCTIONS[name](NAN))


@pytest.mark.parametrize("name", ["min", "max"])
@pytest.mark.parametrize("swap", [False, True])
def test_element_wise_min_and_max_keep_the_nan_element(name, swap):
    args = (2, F32) if swap else (F32, 2)
    out = FUNCTIONS[name](*args)
    assert np.isnan(out[1]) and not np.isnan(out[[0, 2]]).any()


@pytest.mark.parametrize("bounds", [(NAN, 2), (0, NAN)])
def test_a_nan_bound_on_an_integer_buffer_is_an_error(bounds):
    with pytest.raises(ValueError, match="NaN bound"):
        FUNCTIONS["clamp"](np.array([1, 2, 3], np.uint8), *bounds)


@pytest.mark.parametrize("name", ["round", "floor", "ceil", "int"])
def test_rounding_a_nan_is_an_error_not_a_number(name):
    with pytest.raises(ValueError):
        FUNCTIONS[name](NAN)


def test_a_clamped_missing_distance_cannot_pass_a_limit():
    source = "SET m (1e308*10 - 1e308*10)\nSET w clamp($m, 0, 10)\nMEASURE w $w\nCHECK $w < 6\n"
    ex = Executor(registry=registry)
    ex.run(parse(source))
    assert ex.verdict is Verdict.FAIL
    assert math.isnan(ex.context["vars"]["w"])


def test_the_runtime_names_the_function_for_a_nan_round():
    with pytest.raises(PixRuntimeError, match="round"):
        Executor(registry=registry).run(parse("SET m (1e308*10 - 1e308*10)\nSET r round($m)\n"))
