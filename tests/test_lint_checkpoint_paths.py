"""PX004 follows the paths of the pipeline: a checkpoint made on only some of them may not exist."""
from pixlang.commands import registry
from pixlang.linter import Linter, Severity
from pixlang.parser import parse


def lint(source):
    return [d for d in Linter(registry).lint(parse('LOAD "a.png"\n' + source + 'SAVE "o.png"\n'))
            if d.code == "PX004"]


def test_checkpoint_in_one_branch_may_not_exist():
    (diag,) = lint("SET k 1\nIF $k > 0\nCHECKPOINT snap\nENDIF\nOVERLAY snap 0.5\n")
    assert diag.severity is Severity.WARNING
    assert diag.line == 6
    assert "may not exist" in diag.message and "'snap'" in diag.message


def test_checkpoint_in_every_branch_exists():
    src = "SET k 1\nIF $k > 0\nCHECKPOINT snap\nELSE\nCHECKPOINT snap\nENDIF\nOVERLAY snap 0.5\n"
    assert lint(src) == []


def test_checkpoint_in_a_loop_that_may_not_run_may_not_exist():
    (diag,) = lint("SET n 0\nREPEAT $n\nCHECKPOINT snap\nEND\nBLEND snap 0.5\n")
    assert diag.severity is Severity.WARNING


def test_checkpoint_in_a_loop_that_surely_runs_exists():
    assert lint("REPEAT 2\nCHECKPOINT snap\nEND\nOVERLAY snap 0.5\n") == []


def test_use_before_any_creation_stays_an_error():
    (diag,) = lint("OVERLAY snap 0.5\nCHECKPOINT snap\n")
    assert diag.severity is Severity.ERROR
    assert "has not been created yet" in diag.message


def test_use_in_the_first_pass_of_a_loop_is_an_error_but_a_guarded_one_is_not():
    (diag,) = lint("REPEAT 3\nOVERLAY snap 0.5\nCHECKPOINT snap\nEND\n")
    assert diag.severity is Severity.ERROR
    assert lint("REPEAT 3\nIF ITER > 0\nOVERLAY snap 0.5\nENDIF\nCHECKPOINT snap\nEND\n") == []


def test_the_same_condition_guards_creation_and_use():
    src = "SET k 1\nIF $k > 0\nCHECKPOINT snap\nENDIF\nIF $k > 0\nOVERLAY snap 0.5\nENDIF\n"
    assert lint(src) == []


def test_may_not_exist_is_reported_once_per_name():
    src = "SET k 1\nIF $k > 0\nCHECKPOINT snap\nENDIF\nOVERLAY snap 0.5\nBLEND snap 0.5\n"
    assert len(lint(src)) == 1


def test_a_func_that_creates_the_checkpoint_counts_on_its_call():
    assert lint("FUNC MK()\nCHECKPOINT snap\nENDFUNC\nMK\nOVERLAY snap 0.5\n") == []


def test_a_checkpoint_with_a_computed_name_silences_the_rule():
    assert lint("SET n \"a\"\nCHECKPOINT $n\nOVERLAY a 0.5\n") == []


def test_compare_makes_diff_and_buffers_count():
    assert lint("CHECKPOINT ref\nCOMPARE ref\nOVERLAY diff 0.5\n") == []
    assert lint("BUF snap\nOVERLAY snap 0.5\n") == []
