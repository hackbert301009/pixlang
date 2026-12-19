"""Integers and strings stop growing at a fixed size, before the work is done."""
import time

import pytest

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.memory import MAX_INT_BITS, MAX_STRING_CHARS, binop
from pixlang.parser import PixRuntimeError, parse


def run(source):
    ex = Executor(registry=registry)
    ex.run(parse(source))
    return ex.context["vars"]


def error_of(source):
    with pytest.raises(PixRuntimeError) as err:
        run(source)
    return str(err.value)


def test_the_limits_are_named_constants():
    assert MAX_INT_BITS == 4096 and MAX_STRING_CHARS == 16 * 1024 * 1024


@pytest.mark.parametrize("expression", [
    "(1 << 5000) * 2", "(1 << 64000000) * 3", "1 << 4000000000", "1 << 5000",
    "((1 << 3000) + 1) * ((1 << 3000) + 1)",
])
def test_oversized_integers_fail_fast_with_the_limit_named(expression):
    started = time.perf_counter()
    message = error_of(f"SET x {expression}\n")
    assert time.perf_counter() - started < 1.0
    assert "4096 bits" in message


def test_the_squaring_attack_never_reaches_the_multiplication():
    started = time.perf_counter()
    message = error_of("SET x ((1 << 64000000) - 1)\n")
    assert "4096 bits" in message and time.perf_counter() - started < 1.0


def test_string_doubling_stops_at_the_cap():
    message = error_of('SET s "ab"\nREPEAT 40\n  SET s $s + $s\nEND\n')
    assert "16,777,216 characters" in message


def test_ordinary_arithmetic_is_untouched():
    v = run("SET a (1 << 62)\nSET b $a * 4\nSET c (1 << 4000)\nSET d 3 * 7\nSET e 0 * (1 << 4000)\n"
            'SET f "x" + "y"\n')
    assert v["b"] == 1 << 64 and v["c"] == 1 << 4000 and v["d"] == 21 and v["e"] == 0 and v["f"] == "xy"


def test_the_boundary_is_exact():
    assert binop("<<", 1, MAX_INT_BITS - 1) == 1 << (MAX_INT_BITS - 1)
    with pytest.raises(OverflowError):
        binop("<<", 1, MAX_INT_BITS)
    assert binop("*", 1 << 2000, 1 << 2000).bit_length() == 4001


def test_numpy_integers_are_checked_like_python_ones():
    import numpy as np
    with pytest.raises(OverflowError):
        binop("<<", np.int64(1), 5000)

