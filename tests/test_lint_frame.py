"""The linter looks into FRAME blocks and warns about an origin taken from a result that may be missing."""
import pytest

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


def refusals(source):
    return lint(source, "PX021")


def test_a_crop_inside_a_rotated_frame_is_an_error_before_the_run():
    (diag,) = refusals("FRAME 100 100 angle=30\n  CROP 0 0 20 20\nEND\n")
    assert diag.severity is Severity.ERROR and diag.line == 4
    assert "CROP" in diag.message and "FRAME rotated by 30" in diag.message and "ROTATE" in diag.message


def test_a_roi_inside_a_rotated_frame_is_an_error_too():
    (diag,) = refusals("FRAME 100 100 angle=-45\n  ROI 0 0 20 20\n  ROI_RESET\nEND\n")
    assert "ROI" in diag.message and diag.line == 4


def test_a_template_window_is_only_a_problem_when_it_is_given():
    assert refusals('FRAME 1 1 angle=30\n  FIND_TEMPLATE "t.png"\nEND\n') == []
    (diag,) = refusals('FRAME 1 1 angle=30\n  FIND_TEMPLATE "t.png" 0.8 search_x=0 search_y=0\nEND\n')
    assert "FIND_TEMPLATE" in diag.message


@pytest.mark.parametrize("source", [
    "FRAME 1 1\n  CROP 0 0 20 20\nEND\n",
    "FRAME 1 1 angle=0\n  CROP 0 0 20 20\nEND\n",
    "FRAME 1 1 angle=360\n  CROP 0 0 20 20\nEND\n",
    "FRAME 1 1 angle=30\n  FRAME 0 0 angle=-30\n    CROP 0 0 20 20\n  END\nEND\n",
    "FRAME 1 1 angle=30\n  CALIPER 0 0 20 20\n  LINE_PROFILE 0 0 9 9\n  DRAW_TEXT \"a\" 1 1\nEND\n",
    "CROP 0 0 20 20\nFRAME 1 1 angle=30\nEND\n",
    "FRAME 1 1 angle=$a\n  CROP 0 0 20 20\nEND\n",
])
def test_nothing_to_report_when_the_frame_is_not_rotated_or_the_command_follows_it(source):
    assert refusals("SET a 30\n" + source) == []


def test_angles_of_nested_frames_add_up_and_blocks_are_searched():
    source = ("FRAME 1 1 angle=20\n  REPEAT 2\n    IF 1 == 1\n      FRAME 2 2 angle=10\n"
              "        CROP 0 0 5 5\n      END\n    ENDIF\n  END\nEND\n")
    (diag,) = refusals(source)
    assert diag.line == 7


def test_a_roi_body_has_coordinates_of_its_own_so_it_is_not_searched():
    source = "ROI 0 0 50 50\n  FRAME 1 1 angle=30\n  END\n  CROP 0 0 5 5\nROI_RESET\n"
    assert refusals(source) == []


def test_a_command_func_called_in_a_rotated_frame_is_searched():
    source = "FUNC TRIM()\n  CROP 0 0 5 5\nENDFUNC\nFRAME 1 1 angle=30\n  TRIM\nEND\n"
    (diag,) = refusals(source)
    assert diag.line == 4 and "CROP" in diag.message
    assert "TRIM" in diag.message and "line 7" in diag.message     # the call that brings the rotation in


def test_an_expression_func_called_in_a_rotated_frame_is_searched():
    source = "FUNC cut()\n  CROP 0 0 5 5\n  RETURN 1\nENDFUNC\nFRAME 1 1 angle=30\n  SET a cut()\nEND\n"
    (diag,) = refusals(source)
    assert diag.line == 4 and "cut" in diag.message and "line 8" in diag.message


def test_a_func_reached_through_another_func_is_searched_once_per_command():
    source = ("FUNC INNER()\n  CROP 0 0 5 5\nENDFUNC\nFUNC OUTER()\n  INNER\nENDFUNC\n"
              "FRAME 1 1 angle=30\n  OUTER\n  OUTER\nEND\n")
    assert len(refusals(source)) == 1


def test_a_func_called_only_outside_the_frame_or_in_a_levelled_one_is_quiet():
    funcs = "FUNC TRIM()\n  CROP 0 0 5 5\nENDFUNC\n"
    assert refusals(funcs + "TRIM\nFRAME 1 1 angle=30\nEND\n") == []
    assert refusals(funcs + "FRAME 1 1 angle=30\n  FRAME 0 0 angle=-30\n    TRIM\n  END\nEND\n") == []


def test_a_func_with_its_own_frame_adds_its_angle_to_the_callers():
    source = "FUNC TRIM()\n  FRAME 0 0 angle=-30\n    CROP 0 0 5 5\n  END\nENDFUNC\nFRAME 1 1 angle=30\n  TRIM\nEND\n"
    assert refusals(source) == []


def test_a_frame_written_inside_a_func_is_searched_in_the_context_of_its_call():
    body = "FUNC TRIM()\n  FRAME 0 0 angle=30\n    CROP 0 0 5 5\n  END\nENDFUNC\n"
    assert len(refusals(body + "TRIM\n")) == 1
    assert refusals(body.replace("angle=30", "angle=-30") + "FRAME 0 0 angle=30\n  TRIM\nEND\n") == []
    assert refusals(body) == []                      # never called: no context to judge by


def test_a_recursive_func_does_not_loop_the_linter():
    source = "FUNC SPIN(n)\n  SPIN $n\n  CROP 0 0 5 5\nENDFUNC\nFRAME 1 1 angle=30\n  SPIN 1\nEND\n"
    assert len(refusals(source)) == 1


def test_a_roi_has_coordinates_of_its_own_for_the_funcs_called_inside_it():
    funcs = "FUNC TRIM()\n  CROP 0 0 5 5\nENDFUNC\n"
    found = refusals(funcs + "FRAME 1 1 angle=30\n  ROI 0 0 50 50\n    TRIM\n  ROI_RESET\nEND\n")
    assert ["ROI" in d.message and "CROP" not in d.message for d in found] == [True]


def test_variables_in_the_angle_are_read():
    assert lint("SET a 30\nFRAME 1 1 angle=$a\nEND\n", "PX005") == []
    (diag,) = lint("FRAME 1 1 angle=$nope\nEND\n", "PX005")
    assert "'$nope'" in diag.message
