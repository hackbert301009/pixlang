"""PX005: a variable set on only some paths is reported as maybe undefined."""
import pytest

from pixlang.commands import registry
from pixlang.linter import Linter, Severity
from pixlang.parser import parse

HEAD = 'LOAD "a.png"\nSET c 1\n'


def px005(source):
    found = Linter(registry).lint(parse(HEAD + source + 'SAVE "o.png"\n'))
    return [d for d in found if d.code == "PX005"]


def maybe(source):
    found = px005(source)
    assert [d.severity for d in found] == [Severity.WARNING], found
    assert "may be undefined" in found[0].message
    return found[0]


def test_write_in_one_branch_read_after_endif_is_a_warning():
    found = maybe("IF $c == 1\n  SET x 1\nENDIF\nSET y $x\n")
    assert found.line == 6 and "$x" in found.message


def test_write_in_every_branch_is_defined():
    assert px005("IF $c == 1\n  SET x 1\nELIF $c == 2\n  SET x 2\nELSE\n  SET x 3\nENDIF\nSET y $x\n") == []


def test_elif_without_else_leaves_a_gap():
    maybe("IF $c == 1\n  SET x 1\nELIF $c == 2\n  SET x 2\nENDIF\nSET y $x\n")


def test_branch_that_leaves_the_loop_does_not_count():
    source = "REPEAT 3\n  IF $c == 1\n    BREAK\n  ELSE\n    SET x 1\n  ENDIF\n  SET y $x\nEND\n"
    assert px005(source) == []


def test_branch_that_continues_does_not_count():
    source = "REPEAT 3\n  IF $c == 1\n    CONTINUE\n  ENDIF\n  SET x 1\nEND\n"
    assert px005(source) == []


def test_read_in_the_same_branch_is_fine():
    assert px005("IF $c == 1\n  SET x 1\n  SET y $x\nENDIF\n") == []


def test_branch_does_not_see_the_writes_of_its_sibling():
    found = px005("IF $c == 1\n  SET x 1\nELSE\n  SET y $x\nENDIF\n")
    assert [d.severity for d in found] == [Severity.ERROR]


def test_same_condition_guards_the_read():
    assert px005("IF $c == 1\n  SET x 1\nENDIF\nIF $c == 1\n  SET y $x\nENDIF\n") == []


def test_other_condition_does_not_guard_the_read():
    maybe("IF $c == 1\n  SET x 1\nENDIF\nIF $c == 2\n  SET y $x\nENDIF\n")


def test_later_unconditional_set_ends_the_doubt():
    assert px005("IF $c == 1\n  SET x 1\nENDIF\nSET x 2\nSET y $x\n") == []


def test_value_is_reported_once():
    found = px005("IF $c == 1\n  SET x 1\nENDIF\nSET y $x\nSET z $x\n")
    assert len(found) == 1


def test_command_result_written_in_one_branch():
    maybe("IF $c == 1\n  CALIPER 0 0 50 20 h any 20 1.5\nENDIF\nSET y $cal_dist\n")


def test_measure_in_one_branch():
    maybe("IF $c == 1\n  MEASURE w 3\nENDIF\nSET y $w\n")


@pytest.mark.parametrize("header", ["REPEAT 3", "REPEAT 1 AS k", "FOR i = 1 TO 3",
                                     "FOR i = 3 TO 1 STEP -1", "WHILE 1"])
def test_loop_that_surely_runs_defines_what_its_body_sets(header):
    assert px005(f"{header}\n  SET x 1\n  BREAK\nEND\nSET y $x\n") == []


def test_if_with_a_constant_condition_takes_one_side():
    assert px005("IF 1\n  SET x 1\nENDIF\nSET y $x\n") == []
    assert px005("IF 0\n  SET x 1\nELSE\n  SET z 1\nENDIF\nSET y $z\n") == []


@pytest.mark.parametrize("header", ["REPEAT $c", "REPEAT 0", "FOR i = 3 TO 1", "FOR i = 1 TO $c * 0",
                                     "WHILE $c < 0"])
def test_loop_that_may_not_run_leaves_the_variable_maybe_undefined(header):
    maybe(f"{header}\n  SET x 1\nEND\nSET y $x\n")


def test_break_before_the_write_leaves_it_maybe_undefined():
    maybe("REPEAT 3\n  IF $c == 1\n    BREAK\n  ENDIF\n  SET x 1\nEND\nSET y $x\n")


def test_conditional_write_read_later_in_the_same_iteration():
    maybe("REPEAT 3\n  IF $ITER == 1\n    SET x 1\n  ENDIF\n  SET y $x\nEND\n")


def test_variable_set_after_the_read_in_a_loop_stays_accepted():
    assert px005("REPEAT 3\n  IF $ITER > 0\n    SET y $x\n  ENDIF\n  SET x 1\nEND\n") == []


def test_func_that_writes_only_on_one_path():
    source = ("FUNC F(a)\n  IF $a == 1\n    CALIPER 0 0 50 20 h any 20 1.5\n  ENDIF\nENDFUNC\n"
              "F 1\nSET y $cal_dist\n")
    maybe(source)


def test_func_that_always_writes_defines_it():
    source = ("FUNC F(a)\n  IF $a == 1\n    CALIPER 0 0 50 20 h any 20 1.5\n  ELSE\n"
              "    CALIPER 0 0 60 20 h any 20 1.5\n  ENDIF\nENDFUNC\nF 1\nSET y $cal_dist\n")
    assert px005(source) == []
