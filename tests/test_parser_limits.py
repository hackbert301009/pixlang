"""Literal length and nesting depth are limited with a syntax error, never a Python crash."""
import pytest

from pixlang.parser import (
    MAX_INT_LITERAL_DIGITS,
    MAX_NESTING,
    PixSyntaxError,
    parse,
    parse_expression,
)


def test_a_long_integer_literal_is_a_syntax_error():
    with pytest.raises(PixSyntaxError, match=f"limit {MAX_INT_LITERAL_DIGITS}"):
        parse("SET x " + "1" * (MAX_INT_LITERAL_DIGITS + 1))


def test_an_integer_literal_at_the_limit_parses():
    digits = "9" * MAX_INT_LITERAL_DIGITS
    assert parse(f"SET x {digits}").commands[0].value == int(digits)
    assert parse(f"SET x -{digits}").commands[0].value == -int(digits)


@pytest.mark.parametrize("prefix", ["0x", "0b"])
def test_the_limit_covers_hex_and_binary(prefix):
    with pytest.raises(PixSyntaxError, match="limit"):
        parse(f"SET x {prefix}" + "1" * (MAX_INT_LITERAL_DIGITS + 1))


def test_a_long_literal_in_an_argument_and_an_expression():
    big = "1" * (MAX_INT_LITERAL_DIGITS + 1)
    with pytest.raises(PixSyntaxError, match="limit"):
        parse(f"RESIZE {big} 2")
    with pytest.raises(PixSyntaxError, match="limit"):
        parse_expression(f"1 + {big}")


NESTED = {
    "parentheses": lambda n: "SET x " + "(" * n + "1" + ")" * n + "\n",
    "not": lambda n: "SET x " + "not " * n + "1\n",
    "negation": lambda n: "SET x " + "- " * n + "1\n",
    "index": lambda n: "SET x " + "a[" * n + "1" + "]" * n + "\n",
    "call": lambda n: "SET x " + "f(" * n + "1" + ")" * n + "\n",
    "repeat": lambda n: "REPEAT 1\n" * n + "END\n" * n,
    "if": lambda n: "IF 1\n" * n + "ENDIF\n" * n,
    "for": lambda n: "FOR i = 1 TO 2\n" * n + "END\n" * n,
    "roi": lambda n: "ROI 1 1 2 2\n" * n + "ROI_RESET\n" * n,
}


@pytest.mark.parametrize("shape", sorted(NESTED))
def test_nesting_past_the_limit_is_a_syntax_error(shape):
    with pytest.raises(PixSyntaxError, match=f"nested too deeply \\(limit {MAX_NESTING}\\)"):
        parse(NESTED[shape](MAX_NESTING + 1))
    with pytest.raises(PixSyntaxError, match="nested too deeply"):
        parse(NESTED[shape](5000))


@pytest.mark.parametrize("shape", sorted(NESTED))
def test_ordinary_nesting_parses(shape):
    parse(NESTED[shape](MAX_NESTING // 2))


def test_the_expression_entry_point_is_guarded_too():
    with pytest.raises(PixSyntaxError, match="nested too deeply"):
        parse_expression("(" * 5000 + "1" + ")" * 5000)
