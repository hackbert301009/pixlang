"""MEASURE, CHECK and VERDICT statements: grammar and AST."""
import pytest

from pixlang.parser import KEYWORDS, PixSyntaxError, parse
from pixlang.parser.ast_nodes import (
    BareIdent,
    Binary,
    Chain,
    CheckStmt,
    MeasureStmt,
    VarRef,
    VerdictStmt,
)


def one(source):
    (stmt,) = parse(source).commands
    return stmt


def test_statement_words_are_keywords():
    assert {"MEASURE", "CHECK", "VERDICT"} <= KEYWORDS


def test_measure_with_parenthesised_expression_and_unit():
    stmt = one("MEASURE width_mm ($px * $mm_per_px) mm")
    assert isinstance(stmt, MeasureStmt)
    assert (stmt.name, stmt.unit) == ("width_mm", "mm")
    assert isinstance(stmt.value, Binary) and stmt.value.op == "*"


def test_measure_without_unit_and_with_bare_expression():
    stmt = one("MEASURE ratio $a / $b")
    assert stmt.unit == "" and isinstance(stmt.value, Binary)


def test_measure_unit_may_be_a_string_for_symbols():
    assert one('MEASURE fill ($a / $b * 100) "%"').unit == "%"


def test_measure_bare_names_are_image_subjects_not_strings():
    stmt = one("MEASURE parts contour_count")
    assert isinstance(stmt.value, BareIdent) and stmt.value.strict == "measure"


@pytest.mark.parametrize("source,fragment", [
    ("MEASURE", "measurement name"),
    ("MEASURE width", "needs a value"),
    ("MEASURE _ 5", "image"),
    ("MEASURE and 5", "measurement name"),
    ("MEASURE w 5 mm extra", "after MEASURE"),
])
def test_measure_errors_are_readable(source, fragment):
    with pytest.raises(PixSyntaxError) as exc:
        parse(source)
    assert fragment in str(exc.value)


def test_check_takes_chained_conditions_and_a_message():
    stmt = one('CHECK 14.75 <= $w <= 15.25 "width $w:.3f out of tolerance"')
    assert isinstance(stmt, CheckStmt)
    assert isinstance(stmt.cond, Chain)
    assert stmt.cond_text == "14.75 <= $w <= 15.25"
    assert stmt.message == "width $w:.3f out of tolerance"


def test_check_message_is_optional():
    stmt = one("CHECK $n == 7")
    assert stmt.message == "" and isinstance(stmt.cond.left, VarRef)


def test_check_image_subject_is_marked_like_assert():
    assert one("CHECK contour_count == 7").cond.left.strict == "check"


@pytest.mark.parametrize("source,fragment", [
    ("CHECK", "missing condition"),
    ('CHECK $a == 1 "x" "y"', "single string literal"),
    ("CHECK $a == 1 extra", "single string literal"),
])
def test_check_errors_are_readable(source, fragment):
    with pytest.raises(PixSyntaxError) as exc:
        parse(source)
    assert fragment in str(exc.value)


def test_bare_verdict_is_a_marker():
    stmt = one("VERDICT")
    assert isinstance(stmt, VerdictStmt) and not stmt.reject


def test_verdict_fail_carries_a_reason():
    stmt = one('VERDICT FAIL "scratch on part $i"')
    assert stmt.reject and stmt.message == "scratch on part $i"


@pytest.mark.parametrize("source", ["VERDICT PASS", "VERDICT FAIL 3", "VERDICT now"])
def test_verdict_accepts_only_fail_with_a_string(source):
    with pytest.raises(PixSyntaxError, match="VERDICT"):
        parse(source)


def test_statements_nest_in_blocks_and_funcs():
    pipeline = parse("FUNC f(x)\n  CHECK $x > 0\nENDFUNC\nIF 1 == 1\n  MEASURE a 1\nENDIF\n")
    assert len(pipeline.commands) == 2
