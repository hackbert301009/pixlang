"""A path that skips the write is a path, even when the read sits under the same outer IF."""
import pytest

from pixlang.commands import registry
from pixlang.linter import Linter, Severity
from pixlang.parser import parse

HEAD = 'LOAD "a.png"\nSET c 2\nSET d 0\n'


def findings(code, source):
    found = Linter(registry).lint(parse(HEAD + source + 'SAVE "o.png"\n'))
    return [d for d in found if d.code == code]


SKIPPING = {
    "repeat": "REPEAT $d\n  SET x 3\nEND\n",
    "while": "WHILE $d > 5\n  SET x 3\nEND\n",
    "for": "FOR i 1 TO $d\n  SET x 3\nEND\n",
    "elif without else": "IF $d == 1\n  SET x 3\nELIF $d == 2\n  SET x 4\nENDIF\n",
    "if without else": "IF $d == 1\n  SET x 3\nENDIF\n",
}


@pytest.mark.parametrize("shape", SKIPPING)
def test_a_skippable_write_under_an_outer_if_is_still_maybe_undefined(shape):
    source = f"IF $c == 2\n{SKIPPING[shape]}  SET y $x\nENDIF\n"
    (diag,) = findings("PX005", source)
    assert diag.severity is Severity.WARNING and "may be undefined" in diag.message


@pytest.mark.parametrize("shape", SKIPPING)
def test_the_same_holds_two_levels_down(shape):
    source = f"IF $c == 2\n  IF $c > 1\n{SKIPPING[shape]}    SET y $x\n  ENDIF\nENDIF\n"
    (diag,) = findings("PX005", source)
    assert diag.severity is Severity.WARNING


def test_a_read_under_the_condition_of_the_write_itself_is_still_accepted():
    source = "IF $c == 2\n  SET x 3\nENDIF\nIF $c == 2\n  SET y $x\nENDIF\n"
    assert findings("PX005", source) == []


def test_an_inner_condition_of_the_write_is_kept():
    source = ("IF $c == 2\n  IF $d == 0\n    SET x 3\n  ENDIF\n  IF $d == 0\n    SET y $x\n"
              "  ENDIF\nENDIF\n")
    assert findings("PX005", source) == []


@pytest.mark.parametrize("shape", ["repeat", "while", "for"])
def test_a_checkpoint_in_a_skippable_loop_under_an_outer_if_may_not_exist(shape):
    body = {"repeat": "REPEAT $d\n", "while": "WHILE $d > 5\n", "for": "FOR i 1 TO $d\n"}[shape]
    source = f"IF $c == 2\n  {body}  CHECKPOINT snap\n  END\n  OVERLAY snap 0.5\nENDIF\n"
    (diag,) = findings("PX004", source)
    assert diag.severity is Severity.WARNING
