"""Printing a parsed expression and parsing it again gives the same tree."""
import pytest
from hypothesis import given
from strategies import EXPRESSION_SOURCE, ast_shape, property_settings

from pixlang.parser import PixSyntaxError, parse_expression
from pixlang.parser.ast_nodes import expr_source


def roundtrip(source):
    first = parse_expression(source)
    return first, parse_expression(expr_source(first))


@pytest.mark.parametrize("source", [
    '"a\\rb"',
    "(~.5 AS i16).x",
    "(~.5 AS i16)[0]",
    "1 + (a AS u8)",
    "(a AS u8) + 1",
    "-(a AS u8)",
    "x == (a AS u8)",
    "1 < (a AS u8) < 3",
    "1e400",
    "-1e400",
    "(not a) == b",
    "a == (not b)",
    "(not a) < b < c",
    "not a == b",
    "(-5).x",
    "(1.5).x",
    "f(a AS u8, b)[1:2].x",
    "a AS u8 AS i16",
    "not (a AS u8)",
    "1 < (-not 0) < 2",
    "not not a",
    "- -a",
])
def test_known_defects_round_trip(source):
    first, second = roundtrip(source)
    assert ast_shape(first) == ast_shape(second)


@property_settings(150)
@given(EXPRESSION_SOURCE)
def test_any_parsable_expression_round_trips(source):
    try:
        first = parse_expression(source)
    except PixSyntaxError:
        return
    printed = expr_source(first)
    assert ast_shape(parse_expression(printed)) == ast_shape(first), printed
