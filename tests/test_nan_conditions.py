"""A NaN anywhere in the evaluated operands of a condition decides it: CHECK and ASSERT fail, IF and WHILE are false."""
import pytest

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.executor.results import Verdict
from pixlang.parser import PixAssertionError, parse

SETUP = """\
ALLOC b 2 2 1 f32 0
ALLOC c 2 2 1 f32 0
SET b[0,0] (1e308*10)
SET b[0,1] (b[0,0]-b[0,0])
SET n b[0,1]
SET k 0
"""

# Each shape is true when x is 0, so the clean run proves the shape is sound and the
# NaN run proves that only the NaN makes it fail.
SHAPES = [
    "not ({x} > 5)",
    "not ({x} < -5)",
    "not not ({x} == 0)",
    "not ({x} > 5 or {x} > 6)",
    "{x} != 5",
    "({x} != 5) and true",
    "true and ({x} != 5)",
    "({x} > 5) == false",
    "({x} < 1) == true",
    "{x} != 5 or 1 > 2",
    "1 > 2 or {x} == 0",
    "1 > 2 or {x} != 5",
    "-1 < {x} < 1",
    "{x} != 1 != 2",
    "{x} == 0 and {x} != 1",
    "{x} + 1 == 1",
    "{x} * 0 == 0",
    "{x} - {x} == 0",
    "abs({x}) < 1",
    "min({x}, 3) < 1",
    "max(-3, {x}) < 1",
    "clamp({x}, -1, 1) == 0",
    "not ({x} > 5) and not ({x} > 6)",
    "((({x} != 5)))",
    "not (({x} > 5) or (1 > 2))",
    "({x} > 5 or {x} < 1) and ({x} != 3)",
    "not {x}",
    "{x} or true",
    "true and not {x}",
    "(not {x}) == true",
    "len(str({x} + 1)) >= 1 and {x} != 2",
    "not ({x} > 5 > -1)",
]

NAN_SOURCES = ["$n", "mean(b)", "b[0,1]", "($n * 2)", "max($n, 1)", "sqrt($n)", "clamp($n, 0, 1)"]
CLEAN_SOURCES = ["$k", "mean(c)", "c[0,1]", "($k * 2)", "max($k, -1)", "sqrt($k)", "clamp($k, 0, 1)"]
NOT_A_NUMBER = "operand is not a number"


def run(body):
    ex = Executor(registry=registry, max_loop_iterations=10)
    try:
        ex.run(parse(SETUP + body))
    except PixAssertionError as exc:
        return ex, exc
    return ex, None


def cases(sources):
    return [(shape, source) for shape in SHAPES for source in sources]


def ids(sources):
    return [f"{shape}|{source}" for shape, source in cases(sources)]


@pytest.mark.parametrize("shape,source", cases(NAN_SOURCES), ids=ids(NAN_SOURCES))
def test_check_with_a_nan_operand_fails(shape, source):
    ex, _ = run(f"CHECK {shape.format(x=source)}\n")
    assert ex.verdict is Verdict.FAIL
    assert NOT_A_NUMBER in ex.report().failed_checks[0].message


@pytest.mark.parametrize("shape,source", cases(CLEAN_SOURCES), ids=ids(CLEAN_SOURCES))
def test_check_without_nan_passes(shape, source):
    ex, _ = run(f"CHECK {shape.format(x=source)}\n")
    assert ex.verdict is Verdict.PASS


@pytest.mark.parametrize("shape", SHAPES)
def test_assert_with_a_nan_operand_fails(shape):
    ex, exc = run(f"ASSERT {shape.format(x='mean(b)')}\n")
    assert isinstance(exc, PixAssertionError)
    assert NOT_A_NUMBER in str(exc)
    assert ex.verdict is Verdict.FAIL


@pytest.mark.parametrize("shape", SHAPES)
def test_assert_without_nan_passes(shape):
    ex, exc = run(f"ASSERT {shape.format(x='mean(c)')}\n")
    assert exc is None
    assert ex.verdict is Verdict.PASS


def test_the_failure_names_the_computed_operand():
    ex, _ = run("CHECK not (mean(b) > 5)\n")
    assert ex.report().failed_checks[0].message == "operand is not a number: mean(b)"


def test_a_short_circuited_operand_is_not_evaluated_and_is_ignored():
    ex, _ = run("CHECK true or mean(b) > 1\nCHECK false == (false and mean(b) > 1)\n")
    assert ex.verdict is Verdict.PASS


def test_nan_inside_a_called_function_does_not_decide_the_caller():
    source = "FUNC one()\n SET inner $n\n RETURN 1\nENDFUNC\nCHECK one() == 1\n"
    ex, _ = run(source)
    assert ex.verdict is Verdict.PASS


def taken(shape, source):
    ex, _ = run(f"SET hit 0\nIF {shape.format(x=source)}\n SET hit 1\nENDIF\nMEASURE hit $hit\n")
    return ex.context["vars"]["hit"]


@pytest.mark.parametrize("shape,source", cases(NAN_SOURCES), ids=ids(NAN_SOURCES))
def test_if_with_a_nan_operand_is_false(shape, source):
    assert taken(shape, source) == 0


@pytest.mark.parametrize("shape,source", cases(CLEAN_SOURCES), ids=ids(CLEAN_SOURCES))
def test_if_without_nan_is_taken(shape, source):
    assert taken(shape, source) == 1


@pytest.mark.parametrize("shape", SHAPES)
def test_elif_with_a_nan_operand_is_false(shape):
    ex, _ = run(f"SET hit 0\nIF false\n SET hit 2\nELIF {shape.format(x='$n')}\n SET hit 1\n"
                "ELSE\n SET hit 3\nENDIF\n")
    assert ex.context["vars"]["hit"] == 3


@pytest.mark.parametrize("shape", SHAPES)
def test_while_with_a_nan_operand_does_not_loop(shape):
    ex, _ = run(f"SET i 0\nWHILE {shape.format(x='$n')}\n SET i ($i + 1)\n BREAK\nEND\n")
    assert ex.context["vars"]["i"] == 0


@pytest.mark.parametrize("op", ["!=", "==", "<", ">", "<=", ">="])
def test_if_with_a_nan_is_false_for_every_operator(op):
    ex, _ = run(f"SET hit 0\nIF $n {op} 1\n SET hit 1\nENDIF\n")
    assert ex.context["vars"]["hit"] == 0


def test_the_other_branch_of_a_comparison_still_runs_on_a_number():
    ex, _ = run("SET hit 0\nIF $k != 1\n SET hit 1\nENDIF\n")
    assert ex.context["vars"]["hit"] == 1
