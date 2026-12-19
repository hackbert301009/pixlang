"""Two strings compare as text; a string against a number coerces plain decimal text only."""
import pytest

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import parse


def value(expr):
    ex = Executor(registry)
    ex.run(parse(f"SET r_ ({expr})\n"))
    return ex.context["vars"]["r_"]


@pytest.mark.parametrize("expr,expected", [
    ('"1.0" == "1"', False),
    ('"10" < "9"', True),
    ('"inf" == "Infinity"', False),
    ('"1_0" == "10"', False),
    ('"١" == "1"', False),
    ('"a" < "b"', True),
    ('"abc" == "abc"', True),
])
def test_two_strings_compare_as_text(expr, expected):
    assert value(expr) is expected


@pytest.mark.parametrize("expr,expected", [
    ('"120" > 100', True),
    ('"1.5" == 1.5', True),
    ('" 7 " == 7', True),
    ('"1e3" == 1000', True),
    ('"-2" < 0', True),
    ('".5" == 0.5', True),
])
def test_string_against_number_coerces_plain_decimal_text(expr, expected):
    assert value(expr) is expected


@pytest.mark.parametrize("text", ["1_0", "inf", "Infinity", "nan", "١٠", "0x10", "１０"])
def test_other_numeric_looking_text_is_not_a_number(text):
    assert value(f'"{text}" == 10') is False
    assert value(f'"{text}" != 10') is True
