"""Expression values agree with Python on precedence, associativity, chains and short-circuiting."""
import math

import pytest
from hypothesis import given
from hypothesis import strategies as st
from strategies import (
    evaluate,
    expression_trees,
    layered_trees,
    property_settings,
    render,
    render_full,
)

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse

PYTHON_ERRORS = (ZeroDivisionError, OverflowError, ValueError, TypeError)


def pixlang_value(text):
    ex = Executor(registry)
    ex.run(parse(f"SET r_ ({text})\n"))
    return ex.context["vars"]["r_"]


def same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return (math.isnan(a) and math.isnan(b)) or (
            a == b and math.copysign(1, a) == math.copysign(1, b))
    return a == b


def assert_agrees(tree):
    try:
        expected = ("ok", evaluate(tree))
    except PYTHON_ERRORS as exc:
        expected = ("error", exc)
    for text in (render(tree), render_full(tree)):
        try:
            got = ("ok", pixlang_value(text))
        except PixRuntimeError as exc:
            got = ("error", exc)
        assert got[0] == expected[0], (text, expected, got)
        if got[0] == "ok":
            assert same(got[1], expected[1]), (text, expected[1], got[1])


ARITHMETIC = ["+", "-", "*", "/", "//", "%", "&", "|", "^"]


@property_settings(150)
@given(expression_trees(ops=ARITHMETIC, bools=False, logic=False, comparisons=False))
def test_arithmetic_matches_python(tree):
    assert_agrees(tree)


@property_settings(150)
@given(expression_trees(ops=["+", "-", "*", "/", "//", "%"], bools=False, logic=False,
                        comparisons=False))
def test_float_heavy_arithmetic_matches_python(tree):
    assert_agrees(tree)


@property_settings(150)
@given(layered_trees())
def test_comparison_chains_and_logic_match_python(tree):
    assert_agrees(tree)


SHIFT = st.builds(lambda a, op, b: ("bin", op, ("lit", a), ("lit", b)),
                  st.integers(-2**70, 2**70), st.sampled_from(["<<", ">>"]),
                  st.integers(-3, 200))


@property_settings(150)
@given(SHIFT)
def test_shifts_match_python(tree):
    assert_agrees(tree)


@pytest.mark.parametrize("text,expected", [
    ("2 + 3 * 4", 14),
    ("2 * 3 + 4", 10),
    ("10 - 4 - 3", 3),
    ("100 / 10 / 5", 2.0),
    ("-7 // 2", -4),
    ("-7 % 3", 2),
    ("7 % -3", -2),
    ("1 << 2 + 1", 8),
    ("1 | 2 & 3", 3),
    ("1 < 2 < 3", True),
    ("3 > 2 > 2", False),
    ("1 and 0 or 5", 5),
    ("not 0 == 1", True),
])
def test_documented_precedence(text, expected):
    assert same(pixlang_value(text), expected)
