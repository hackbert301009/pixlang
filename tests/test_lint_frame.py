"""The linter looks into FRAME blocks and warns about an origin taken from a result that may be missing."""
from pixlang.commands import registry
from pixlang.linter import Linter, Severity
from pixlang.parser import parse

HEAD = 'LOAD "a.png"\nSAVE "o.png"\n'


def lint(source, code):
    return [d for d in Linter(registry).lint(parse(HEAD + source)) if d.code == code]


def test_origin_from_a_template_position_without_the_found_test_warns_at_the_locate():
    (diag,) = lint('FIND_TEMPLATE "t.png"\nFRAME $tpl_x $tpl_y\n  CALIPER 5 5 50 20\nEND\n', "PX016")
    assert diag.severity is Severity.WARNING and diag.line == 3
    assert "$tpl_x" in diag.message and "$tpl_y" in diag.message and "tpl_found" in diag.message


def test_testing_tpl_found_before_the_frame_silences_it():
    source = ('FIND_TEMPLATE "t.png"\nIF $tpl_found == 0\n  VERDICT FAIL "no fixture"\nENDIF\n'
              "FRAME $tpl_x $tpl_y\n  CALIPER 5 5 50 20\nEND\n")
    assert lint(source, "PX016") == []


def test_origin_that_does_not_come_from_a_missing_value_is_fine():
    assert lint("SET ox 10\nFRAME $ox 0\n  CALIPER 5 5 50 20\nEND\n", "PX016") == []


def test_caliper_without_the_edge_count_test_inside_a_frame_still_warns():
    source = "FRAME 10 10\n  CALIPER 0 0 50 20 min_edges=0\nEND\nASSERT $cal_dist < 6\n"
    assert len(lint(source, "PX016")) == 1


def test_an_undefined_variable_in_an_origin_is_reported():
    (diag,) = lint("FRAME $nope 0\nEND\n", "PX005")
    assert "'$nope'" in diag.message


def test_variables_defined_inside_a_frame_are_known_after_it():
    assert lint("FRAME 0 0\n  STATS prefix=hole\nEND\nASSERT $hole_mean > 0\n", "PX005") == []


def test_commands_inside_a_frame_are_checked_like_any_other():
    (diag,) = lint("FRAME 0 0\n  CALIPR 1 2 3 4\nEND\n", "PX011")
    assert "Did you mean: CALIPER" in diag.message and diag.line == 4
