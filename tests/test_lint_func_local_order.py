"""Inside a FUNC a name is defined from the statement that sets it on, not from the start of the body."""
import pytest

from pixlang.commands import registry
from pixlang.linter import Linter, Severity
from pixlang.parser import parse


def px005(source):
    found = Linter(registry).lint(parse('LOAD "a.png"\n' + source + 'SAVE "o.png"\n'))
    return [d for d in found if d.code == "PX005"]


@pytest.mark.parametrize("body", [
    "SET a $b\nSET b 1\nRETURN 1\n",
    "SET a $a\nRETURN 1\n",
    "SET a ($b + 1)\nSET b 1\nRETURN $a\n",
])
def test_reading_a_name_the_body_sets_later_is_an_error(body):
    (diag,) = px005(f"FUNC f()\n{body}ENDFUNC\nSET q f()\n")
    assert diag.severity is Severity.ERROR
    assert "SET later" in diag.message or "never defined" in diag.message


def test_the_message_says_the_set_comes_later_in_the_body():
    (diag,) = px005("FUNC f()\nSET a $b\nSET b 1\nRETURN 1\nENDFUNC\nSET q f()\n")
    assert "later in this FUNC" in diag.message


def test_a_write_in_one_arm_then_a_read_is_a_warning():
    source = "FUNC f(p)\nIF $p > 1\nSET b 1\nENDIF\nSET a $b\nRETURN 1\nENDFUNC\nSET q f(2)\n"
    (diag,) = px005(source)
    assert diag.severity is Severity.WARNING


@pytest.mark.parametrize("body", [
    "SET b 1\nSET a $b\nRETURN $a\n",
    "SET a ($p + 1)\nRETURN $a\n",
    "SET g 1\nSET a $g\nRETURN $a\n",
])
def test_order_respecting_bodies_are_clean(body):
    assert px005(f"FUNC f(p)\n{body}ENDFUNC\nSET q f(1)\n") == []


def test_a_global_of_the_file_may_be_read_before_the_body_sets_a_local_of_that_name():
    source = "SET b 5\nFUNC f()\nSET a $b\nSET b 1\nRETURN $a\nENDFUNC\nSET q f()\n"
    assert px005(source) == []


def test_a_name_another_func_writes_through_global_may_be_read():
    source = ("FUNC SETUP()\nGLOBAL b\nSET b 1\nENDFUNC\nFUNC f()\nGLOBAL b\nSET a $b\nSET b 2\n"
              "RETURN $a\nENDFUNC\nSETUP\nSET q f()\n")
    assert px005(source) == []


def test_a_loop_carried_value_in_a_body_is_not_reported():
    source = "FUNC f()\nSET t 0\nREPEAT 3\nSET t ($t + 1)\nEND\nRETURN $t\nENDFUNC\nSET q f()\n"
    assert px005(source) == []
