"""PX016: a result that reads NaN when nothing was found must be guarded."""
import pytest

from pixlang.commands import registry
from pixlang.linter import Linter, Severity
from pixlang.linter.engine import MISSING_VALUE_GUARDS
from pixlang.parser import parse

HEAD = 'LOAD "a.png"\nSAVE "o.png"\n'
CALIPER = "CALIPER 0 0 50 20 h any 20 1.5 {}\n"


def px016(source):
    return [d for d in Linter(registry).lint(parse(HEAD + source)) if d.code == "PX016"]


@pytest.mark.parametrize("spelling", ["0", "0.0", '"0"', "-0", "(1 - 1)", "0x0"])
def test_caliper_with_no_required_edges_warns_when_cal_n_is_never_read(spelling):
    found = px016(CALIPER.format(spelling) + "ASSERT $cal_dist < 6.1\n")
    assert len(found) == 1
    assert found[0].severity is Severity.WARNING and found[0].line == 3
    assert "cal_n" in found[0].message and "min_edges" in found[0].message


def test_reading_cal_n_after_the_call_silences_it():
    assert px016(CALIPER.format(0) + "IF $cal_n == 2\n  ASSERT $cal_dist < 6.1\nENDIF\n") == []


def test_cal_n_read_as_a_bare_name_counts():
    assert px016(CALIPER.format(0) + "ASSERT cal_n == 2\n") == []


def test_cal_n_read_before_the_call_does_not_count():
    assert len(px016("SET cal_n 2\nIF $cal_n == 2\n  PRINT_INFO\nENDIF\n" + CALIPER.format(0))) == 1


@pytest.mark.parametrize("spelling", ["1", "2", "$n"])
def test_caliper_that_raises_on_missing_edges_is_fine(spelling):
    assert px016("SET n 1\n" + CALIPER.format(spelling) + "ASSERT $cal_dist < 6.1\n") == []


def test_default_min_edges_is_fine():
    assert px016("CALIPER 0 0 50 20\nASSERT $cal_dist < 6.1\n") == []


def test_each_call_is_judged_until_the_next_call():
    source = (CALIPER.format(0) + "IF $cal_n > 0\n  PRINT_INFO\nENDIF\n"
              + CALIPER.format(0) + "ASSERT $cal_dist < 6.1\n")
    assert [d.line for d in px016(source)] == [7]


def test_template_position_read_without_found_warns():
    found = px016('FIND_TEMPLATE "t.png"\nCALIPER ($tpl_x + 5) 0 50 20\n')
    assert len(found) == 1 and "tpl_found" in found[0].message and found[0].line == 3


def test_template_score_alone_counts_as_unguarded():
    assert len(px016('FIND_TEMPLATE "t.png"\nASSERT $tpl_score > 0.5\n')) == 1


def test_template_position_read_with_found_tested_is_fine():
    source = 'FIND_TEMPLATE "t.png"\nASSERT $tpl_found == 1\nSET x ($tpl_x + 1)\n'
    assert px016(source) == []


def test_template_without_any_read_is_fine():
    assert px016('FIND_TEMPLATE "t.png"\n') == []


def test_reads_in_a_func_body_count():
    source = ('FIND_TEMPLATE "t.png"\nFUNC place()\n  SET x ($tpl_x + 1)\n'
              '  RETURN $tpl_found\nENDFUNC\nSET y place()\n')
    assert px016(source) == []


def test_guards_name_real_variables_and_parameters():
    for command, guard in MISSING_VALUE_GUARDS.items():
        info = registry.get_info(command)
        assert guard.variable in info.defines
        if guard.parameter:
            assert guard.parameter in [name for name, _, _ in info.params]


@pytest.mark.parametrize("setup, spelling", [
    ("SET n 0\n", "$n"),
    ("SET n 0\nSET n 2\n", "$n"),
    ("SET n 0\nSET m $n\n", "$m"),
    ("", "($ITER - 1)"),
    ("SET n ($k + 1)\n", "$n"),
])
def test_caliper_with_a_min_edges_that_can_be_zero_warns(setup, spelling):
    found = px016(setup + CALIPER.format(spelling) + "ASSERT $cal_dist < 6.1\n")
    assert len(found) == 1 and "cal_n" in found[0].message and "can be 0" in found[0].message


def test_named_min_edges_from_a_variable_warns():
    found = px016("SET n 0\nCALIPER 0 0 50 20 min_edges=$n\nASSERT $cal_dist < 6.1\n")
    assert len(found) == 1


def test_min_edges_from_a_variable_that_is_never_zero_is_fine():
    assert px016("SET n 2\nSET m $n\n" + CALIPER.format("$m") + "ASSERT $cal_dist < 6.1\n") == []


def test_min_edges_from_outside_the_pipeline_is_not_guessed():
    assert px016(CALIPER.format("$wanted") + "ASSERT $cal_dist < 6.1\n") == []


def test_variable_min_edges_with_cal_n_read_is_fine():
    source = "SET n 0\n" + CALIPER.format("$n") + "IF $cal_n == 2\n  ASSERT $cal_dist < 6.1\nENDIF\n"
    assert px016(source) == []


def test_self_referencing_assignment_does_not_loop():
    assert len(px016("SET n 0\nSET n ($n)\n" + CALIPER.format("$n") + "ASSERT $cal_dist < 1\n")) == 1
