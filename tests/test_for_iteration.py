"""FOR counts its iterations up front, so a fractional STEP does not drift."""
import pytest

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse


def values(header, **kw):
    ex = Executor(registry, **kw)
    ex.run(parse(f"SET s_ \"\"\n{header}\nSET s_ (s_ + str(i) + \",\")\nEND\n"))
    return [x for x in ex.context["vars"]["s_"].split(",") if x]


def test_fractional_step_includes_the_stop_value():
    assert values("FOR i = 0 TO 0.3 STEP 0.1") == ["0", "0.1", "0.2", "0.3"]


def test_each_value_is_start_plus_k_times_step():
    got = values("FOR i = 0 TO 1 STEP 0.1")
    assert len(got) == 11 and got[-1] == "1.0"
    assert got[3] == str(0 + 3 * 0.1) and got[10] == "1.0"


def test_negative_fractional_step():
    assert values("FOR i = 0.3 TO 0 STEP -0.1")[-1] == "0"
    assert len(values("FOR i = 0.3 TO 0 STEP -0.1")) == 4


def test_stop_not_reached_exactly():
    assert values("FOR i = 0 TO 0.25 STEP 0.1") == ["0", "0.1", "0.2"]


def test_integer_loop_stays_integer():
    assert values("FOR i = 1 TO 10 STEP 3") == ["1", "4", "7", "10"]
    assert values("FOR i = 3 TO 1 STEP -1") == ["3", "2", "1"]


def test_empty_range_runs_zero_times():
    assert values("FOR i = 5 TO 1") == []
    assert values("FOR i = 1 TO 5 STEP -1") == []


def test_a_step_too_small_to_advance_is_an_error():
    with pytest.raises(PixRuntimeError, match="STEP is too small"):
        values("FOR i = 1e16 TO 10000000000000003")


def test_zero_step_is_an_error():
    with pytest.raises(PixRuntimeError, match="STEP must not be 0"):
        values("FOR i = 1 TO 3 STEP 0")


def test_iteration_cap_applies_before_the_first_pass():
    with pytest.raises(PixRuntimeError, match="exceeded 10 iterations"):
        values("FOR i = 0 TO 1000", max_loop_iterations=10)


def test_infinite_stop_hits_the_cap():
    with pytest.raises(PixRuntimeError, match="exceeded"):
        values("FOR i = 0 TO 1e999", max_loop_iterations=10)
