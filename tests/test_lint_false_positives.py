"""Lint rules must not flag pipelines that run, and must catch arity mistakes before the run."""
import pytest

from pixlang.commands import registry
from pixlang.linter import Linter, Severity
from pixlang.parser import parse

HEAD = 'LOAD "a.png"\n'


def lint(source, code=None):
    found = Linter(registry).lint(parse(HEAD + source + 'SAVE "o.png"\n'))
    return [d for d in found if code is None or d.code == code]


MEASURING_FUNC = "FUNC M()\n  CALIPER 10 20 250 50 h any 20 1.0\nENDFUNC\n"


def test_variables_written_by_a_called_func_are_defined_after_the_call():
    assert lint(MEASURING_FUNC + "M\nMEASURE w $cal_dist\n", "PX005") == []


def test_the_func_is_followed_through_other_funcs():
    source = ("FUNC INNER()\n  CALIPER 10 20 250 50\nENDFUNC\n"
              "FUNC OUTER()\n  INNER\nENDFUNC\nOUTER\nMEASURE w $cal_dist\n")
    assert lint(source, "PX005") == []


def test_recursive_funcs_do_not_loop_the_linter():
    source = "FUNC A()\n  B\nENDFUNC\nFUNC B()\n  A\nENDFUNC\nA\nMEASURE w $cal_dist\n"
    assert len(lint(source, "PX005")) <= 1


def test_a_variable_is_still_undefined_before_the_call():
    found = lint(MEASURING_FUNC + "MEASURE w $cal_dist\nM\n", "PX005")
    assert len(found) == 1 and "cal_dist" in found[0].message


def test_buffers_declared_by_commands_are_not_typos():
    assert lint("LINE_PROFILE 0 0 9 0\nSET v profile[0, 3]\n", "PX012") == []


@pytest.mark.parametrize("before,flagged_lines", [("", [2]), ("THRESHOLD 100\n", [2]), ("GRAYSCALE\n", []),
                                                  ("CVT_COLOR hsv\n", [3])])
def test_threshold_is_only_flagged_for_a_possibly_colour_image(before, flagged_lines):
    found = lint(before + "THRESHOLD 128\n", "PX010")
    assert [d.line for d in found] == flagged_lines
    assert all(d.severity is Severity.INFO for d in found)


@pytest.mark.parametrize("gray_maker", ["GRAYSCALE", "EXTRACT_CHANNEL 0", "CVT_COLOR gray",
                                        "CVT_COLOR space=gray"])
def test_every_way_to_gray_clears_the_threshold_note(gray_maker):
    assert lint(gray_maker + "\nTHRESHOLD 128\n", "PX010") == []


def test_identical_commands_in_different_blocks_are_not_duplicates():
    source = "BLUR 3\nROI 0 0 5 5\n  BLUR 3\nROI_RESET\n"
    assert lint(source, "PX006") == []
    source = "REPEAT 2\n  BLUR 3\nEND\nBLUR 3\n"
    assert lint(source, "PX006") == []


def test_real_duplicates_in_one_block_are_still_reported():
    assert len(lint("BLUR 3\nBLUR 3\n", "PX006")) == 1
    assert len(lint("REPEAT 2\n  BLUR 3\n  BLUR 3\nEND\n", "PX006")) == 1


def test_too_few_positional_arguments_are_an_error_before_the_run():
    (diag,) = lint("CALIPER 10 20 300\n", "PX017")
    assert diag.severity is Severity.ERROR
    assert "CALIPER expects 4-10 argument(s), got 3" in diag.message and "\n" not in diag.message
    assert diag.line == 2


def test_too_many_positional_arguments_are_an_error_too():
    assert len(lint("BLUR 3 4 5 6\n", "PX017")) == 1


def test_func_calls_are_checked_against_their_parameters():
    (diag,) = lint("FUNC F(a, b)\nENDFUNC\nF 1\n", "PX017")
    assert "F expects 2 argument(s), got 1" in diag.message


def test_correct_calls_stay_quiet():
    assert lint("CALIPER 10 20 300 50\nBLUR 3\nFUNC F(a)\nENDFUNC\nF 1\n", "PX017") == []
