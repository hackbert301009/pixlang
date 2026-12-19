"""PX019: a statement that no path reaches."""
import pytest

from pixlang.commands import registry
from pixlang.linter import Linter, Severity
from pixlang.parser import parse

HEAD = 'LOAD "a.png"\nSET c 1\n'


def px019(source):
    found = Linter(registry).lint(parse(HEAD + source + 'SAVE "o.png"\n'))
    return [d for d in found if d.code == "PX019"]


@pytest.mark.parametrize("leave", ["BREAK", "CONTINUE"])
def test_statement_after_leaving_a_loop_is_reported(leave):
    found = px019(f"REPEAT 3\n  {leave}\n  BLUR 3\nEND\n")
    assert len(found) == 1
    assert found[0].severity is Severity.WARNING and found[0].line == 5
    assert leave in found[0].message


def test_statement_after_return_is_reported():
    found = px019("FUNC F()\n  RETURN 1\n  SET z 2\nENDFUNC\nSET y F()\n")
    assert [d.line for d in found] == [5]


def test_reported_once_per_block():
    assert len(px019("REPEAT 3\n  BREAK\n  BLUR 3\n  BLUR 5\nEND\n")) == 1


def test_if_whose_every_arm_leaves():
    source = "REPEAT 3\n  IF $c == 1\n    BREAK\n  ELSE\n    CONTINUE\n  ENDIF\n  BLUR 3\nEND\n"
    assert [d.line for d in px019(source)] == [9]


def test_leave_inside_a_roi_body():
    assert len(px019("REPEAT 3\n  ROI 0 0 5 5\n    BREAK\n    BLUR 3\n  ROI_RESET\nEND\n")) == 1


def test_if_without_else_can_fall_through():
    assert px019("REPEAT 3\n  IF $c == 1\n    BREAK\n  ENDIF\n  BLUR 3\nEND\n") == []


def test_if_where_one_arm_continues_on():
    assert px019("REPEAT 3\n  IF $c == 1\n    BREAK\n  ELSE\n    BLUR 5\n  ENDIF\n  BLUR 3\nEND\n") == []


def test_the_last_statement_of_a_block_is_fine():
    assert px019("REPEAT 3\n  BLUR 3\n  BREAK\nEND\nBLUR 5\n") == []


def test_func_definition_after_a_return_is_not_code():
    assert px019("FUNC F()\n  RETURN 1\nENDFUNC\nSET y F()\n") == []
