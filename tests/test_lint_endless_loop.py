"""PX020: a WHILE whose condition nothing in the body can change."""
import pytest

from pixlang.commands import registry
from pixlang.linter import Linter, Severity
from pixlang.parser import parse

HEAD = 'LOAD "a.png"\nSET c 0\n'


def px020(source):
    found = Linter(registry).lint(parse(HEAD + source + 'SAVE "o.png"\n'))
    return [d for d in found if d.code == "PX020"]


def test_condition_variable_never_changes():
    found = px020("WHILE $c < 3\n  BLUR 3\nEND\n")
    assert len(found) == 1 and found[0].line == 3 and found[0].severity is Severity.WARNING
    assert "$c" in found[0].message


def test_constant_true_condition_without_a_way_out():
    assert len(px020("WHILE 1\n  BLUR 3\nEND\n")) == 1


@pytest.mark.parametrize("body", [
    "SET c ($c + 1)",
    "MEASURE c 1",
    "BLOBS 100\n  SET c 1 + $blobs_n * 0",
    "IF $c == 0\n    SET c 1\n  ENDIF",
    "BREAK",
    "IF $c == 0\n    BREAK\n  ENDIF",
])
def test_a_body_that_changes_or_leaves_is_fine(body):
    assert px020(f"WHILE $c < 3\n  {body}\nEND\n") == []


def test_declared_command_result_in_the_condition():
    assert px020("WHILE $blobs_n < 3\n  BLOBS 100\nEND\n") == []


def test_func_call_may_change_anything():
    source = "FUNC BUMP()\n  CALIPER 0 0 5 5\nENDFUNC\nWHILE $c < 3\n  BUMP\nEND\n"
    assert px020(source) == []


def test_condition_with_an_image_property_is_not_judged():
    assert px020("WHILE _.width < 3\n  BLUR 3\nEND\n") == []


def test_condition_that_is_constant_false_is_not_this_rule():
    assert px020("WHILE 0\n  BLUR 3\nEND\n") == []


def test_nested_loop_variable_counts_as_a_change():
    assert px020("WHILE $c < 3\n  FOR c = 1 TO 2\n    BLUR 3\n  END\nEND\n") == []


@pytest.mark.parametrize("cond", ["true", "1 == 1", "2 > 1", "not false", "true and 1", "1 < 2 < 3", "-1"])
def test_a_constant_true_condition_of_any_shape_never_ends(cond):
    assert len(px020(f"WHILE {cond}\n  BLUR 3\nEND\n")) == 1


@pytest.mark.parametrize("cond", ["false", "1 == 2", "0", "not true", "true and 0", "2 < 1", "1 / 0"])
def test_a_constant_false_or_unevaluable_condition_is_not_reported(cond):
    assert px020(f"WHILE {cond}\n  BLUR 3\nEND\n") == []


def test_a_constant_true_condition_with_a_break_is_fine():
    assert px020("WHILE true\n  BREAK\nEND\n") == []
