"""The linter knows what DETECTIONS_TO_VARS writes and when its results need a guard."""
import pytest

from pixlang.commands import registry
from pixlang.linter import Linter, Severity
from pixlang.parser import parse

HEAD = 'LOAD "a.png"\nINFER "m.onnx"\n'


def codes(source, code):
    return [d for d in Linter(registry).lint(parse(HEAD + source + 'SAVE "o.png"\n')) if d.code == code]


def test_the_variables_it_writes_are_defined_after_it():
    source = ("DETECTIONS_TO_VARS\nIF $det_count > 0\n  SET s ($det_best_x + $det_best_w + $det_best_h"
              " + $det_best_y)\n  PRINT_INFO\nENDIF\nSET c $det_best_conf\nSET l $det_best_label\n")
    assert codes(source, "PX005") == []


def test_reading_them_before_it_runs_is_an_error():
    found = codes("SET n $det_count\nDETECTIONS_TO_VARS\n", "PX005")
    assert len(found) == 1 and found[0].severity is Severity.ERROR
    assert "$det_count" in found[0].message


def test_a_prefix_changes_the_names_that_are_defined():
    assert codes("DETECTIONS_TO_VARS pet\nSET n $pet_count\n", "PX005") == []
    assert len(codes("DETECTIONS_TO_VARS pet\nSET n $det_count\n", "PX005")) == 1


def test_a_best_value_used_without_the_count_warns():
    found = codes("DETECTIONS_TO_VARS\nCROP $det_best_x $det_best_y 10 10\n", "PX016")
    assert len(found) == 1 and found[0].severity is Severity.WARNING
    assert "$det_count" in found[0].message and "$det_best_x" in found[0].message
    assert found[0].line == 3


def test_the_warning_follows_the_prefix():
    found = codes("DETECTIONS_TO_VARS pet\nSET x $pet_best_x\n", "PX016")
    assert len(found) == 1 and "$pet_count" in found[0].message


def test_testing_the_count_first_silences_it():
    source = "DETECTIONS_TO_VARS\nIF $det_count > 0\n  SET x $det_best_x\nENDIF\n"
    assert codes(source, "PX016") == []


def test_the_count_of_another_prefix_does_not_count():
    source = "DETECTIONS_TO_VARS pet\nSET n 1\nIF $det_count > 0\n  SET x $pet_best_x\nENDIF\n"
    assert len(codes(source, "PX016")) == 1


@pytest.mark.parametrize("source", ["DETECTIONS_TO_VARS\n", "DETECTIONS_TO_VARS\nSET n $det_count\n"])
def test_nothing_to_guard_when_only_the_count_is_used_or_nothing_is(source):
    assert codes(source, "PX016") == []
