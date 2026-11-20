"""Lint rules for MEASURE, CHECK and VERDICT."""
from pixlang.commands import registry
from pixlang.linter import Linter
from pixlang.parser import parse

HEAD = 'LOAD "a.png"\nSAVE "o.png"\n'


def lint(source):
    return Linter(registry).lint(parse(HEAD + source))


def codes(source):
    return [d.code for d in lint(source)]


def test_measure_defines_its_variable_for_later_statements():
    assert "PX005" not in codes("MEASURE w 5 mm\nCHECK $w > 1\nSET x ($w * 2)\n")


def test_variable_used_before_its_measure_is_still_undefined():
    assert codes("CHECK $w > 1\nMEASURE w 5\n").count("PX005") == 1


def test_measure_inside_a_func_defines_for_the_body():
    assert "PX005" not in codes("FUNC gauge(v)\n  MEASURE r $v\n  CHECK $r > 0\nENDFUNC\n")


def test_undefined_variable_in_a_check_is_reported():
    assert "PX005" in codes("CHECK $nothing > 1\n")


def test_duplicate_measure_name_in_one_scope_warns_at_the_second():
    diags = [d for d in lint("MEASURE w 1\nMEASURE w 2\n") if d.code == "PX014"]
    assert len(diags) == 1 and diags[0].line == 4 and "w" in diags[0].message


def test_same_measure_name_in_different_branches_is_fine():
    source = "SET n 1\nIF $n > 0\n  MEASURE w 1\nELSE\n  MEASURE w 2\nENDIF\n"
    assert "PX014" not in codes(source)


def test_measure_in_a_loop_body_once_is_fine():
    assert "PX014" not in codes("REPEAT 3\n  MEASURE w 1\nEND\n")


def test_constant_check_condition_warns_and_points_to_verdict_fail():
    for source in ("CHECK 1 == 1\n", "CHECK 1 == 2\n", "CHECK false\n"):
        found = [d for d in lint(source) if d.code == "PX015"]
        assert len(found) == 1 and "same result" in found[0].message
        assert "VERDICT FAIL" in found[0].message


def test_check_on_a_variable_or_image_subject_is_not_constant():
    source = "SET n 1\nCHECK $n == 1\nCHECK width > 0\nCHECK abs($n) > 0\n"
    assert "PX015" not in codes(source)


def test_verdict_fail_is_not_flagged():
    assert "PX015" not in codes('IF 1 == 1\n  VERDICT FAIL "reject"\nENDIF\n')
