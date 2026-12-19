"""PX014: a MEASURE name recorded again on the same path, also across block boundaries."""
import pytest

from pixlang.commands import registry
from pixlang.linter import Linter
from pixlang.parser import parse

HEAD = 'LOAD "a.png"\nSET c 1\n'


def px014(source):
    found = Linter(registry).lint(parse(HEAD + source + 'SAVE "o.png"\n'))
    return [d for d in found if d.code == "PX014"]


@pytest.mark.parametrize("inner", [
    "REPEAT 2\n  MEASURE a 2\nEND\n",
    "IF $c == 1\n  MEASURE a 2\nENDIF\n",
    "IF $c == 1\n  PRINT_INFO\nELSE\n  MEASURE a 2\nENDIF\n",
    "ROI 0 0 5 5\n  MEASURE a 2\nROI_RESET\n",
    "FOR i = 1 TO 2\n  IF $i > 1\n    MEASURE a 2\n  ENDIF\nEND\n",
])
def test_measure_repeated_inside_a_block_after_the_outer_one(inner):
    found = px014("MEASURE a 1\n" + inner)
    assert len(found) == 1 and found[0].line > 3 and "line 3" in found[0].message


def test_measure_repeated_after_a_roi_body():
    found = px014("ROI 0 0 5 5\n  MEASURE a 1\nROI_RESET\nMEASURE a 2\n")
    assert [d.line for d in found] == [6]


def test_the_same_block_is_reported_once():
    assert len(px014("MEASURE a 1\nMEASURE a 2\n")) == 1


def test_a_different_name_is_fine():
    assert px014("MEASURE a 1\nREPEAT 2\n  MEASURE b 2\nEND\n") == []


def test_one_branch_then_the_outer_one_is_not_certain_enough_to_report():
    assert px014("IF $c == 1\n  MEASURE a 1\nENDIF\nMEASURE a 2\n") == []


def test_branches_that_exclude_each_other_are_fine():
    assert px014("IF $c == 1\n  MEASURE a 1\nELSE\n  MEASURE a 2\nENDIF\n") == []


def test_a_func_body_is_its_own_scope():
    assert px014("FUNC F()\n  MEASURE a 2\nENDFUNC\nMEASURE a 1\nF\n") == []
