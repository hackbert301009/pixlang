"""Buffers made by expressions obey the per-array limits, and all live buffers share one budget per run."""
import pytest

from pixlang.commands import registry
from pixlang.commands.limits import ArrayLimits
from pixlang.executor.engine import Executor
from pixlang.parser import parse

KIB = 1024
SMALL = ArrayLimits(max_pixels=10_000, max_bytes=20 * KIB, max_total_bytes=64 * KIB)


def run(code, limits=SMALL):
    ex = Executor(registry, array_limits=limits)
    ex.run(parse(code))
    return ex


def fails(code, match, limits=SMALL):
    with pytest.raises(RuntimeError, match=match):
        run(code, limits)


def test_cast_to_a_wider_type_counts_the_result():
    fails("ALLOC big 100 100 1 u8 1\nSET w CAST(big, f64)", r"\[CAST\].*more than the limit")


def test_a_cast_that_fits_is_allowed():
    ex = run("ALLOC big 50 50 1 u8 1\nSET w CAST(big, f64)\nSET s sum(w)")
    assert ex.context["vars"]["s"] == 2500.0


def test_copy_and_arithmetic_check_the_result_size():
    fails("ALLOC a 100 100 1 f64 1\nSET b copy(a)", r"limit")
    fails("ALLOC a 100 100 1 u8 1\nSET b a / 2", r"limit")


def test_arithmetic_of_two_small_buffers_is_fine():
    ex = run("ALLOC a 20 20 1 u8 3\nALLOC b 20 20 1 u8 4\nSET s sum(a * b)")
    assert ex.context["vars"]["s"] == 4800


def test_a_broadcast_result_is_sized_before_it_is_made():
    fails("ALLOC col 1 5000 1 u8 1\nALLOC row 5000 1 1 u8 1\nSET z col * row", r"limit")


def test_live_buffers_share_one_budget():
    # each 8x8 f64 array is 512 B and fits alone; together they pass the 3 KiB total
    tight = ArrayLimits(max_pixels=10_000, max_bytes=20 * KIB, max_total_bytes=3 * KIB)
    code = "ALLOC a 8 8 1 f64 1\n" + "".join(f"BUF b{i} a\n" for i in range(6))
    fails(code, r"live buffers.*3 KiB per run|per run", tight)


def test_freeing_a_buffer_gives_its_bytes_back():
    tight = ArrayLimits(max_pixels=10_000, max_bytes=20 * KIB, max_total_bytes=3 * KIB)
    code = "ALLOC a 8 8 1 f64 1\n" + "".join(f"BUF b{i} a\nFREE b{i}\n" for i in range(20))
    run(code, tight)


def test_arrays_held_by_variables_count():
    tight = ArrayLimits(max_pixels=10_000, max_bytes=20 * KIB, max_total_bytes=2 * KIB)
    code = "ALLOC a 8 8 1 u8 1\n" + "".join(f"SET v{i} CAST(a, f64)\n" for i in range(8))
    fails(code, "per run", tight)


def test_temporaries_of_one_expression_count_together():
    tight = ArrayLimits(max_pixels=10_000, max_bytes=20 * KIB, max_total_bytes=2 * KIB)
    fails("ALLOC a 16 16 1 u8 1\nSET s sum(CAST(a, f64) * CAST(a, f64))", "per run", tight)


def test_the_message_names_the_limit():
    tight = ArrayLimits(max_pixels=10_000, max_bytes=20 * KIB, max_total_bytes=2 * KIB)
    with pytest.raises(RuntimeError) as err:
        run("ALLOC a 16 16 1 u8 1\nBUF b a\nBUF c a\nBUF d a\nBUF e a\nBUF f a\nBUF g a\nBUF h a\nBUF i a", tight)
    text = str(err.value)
    assert "live buffers" in text and "2 KiB per run" in text and "FREE" in text


def test_the_editor_budget_is_below_a_gigabyte():
    from pixlang.editor.payload import EDITOR_LIMITS
    assert EDITOR_LIMITS.max_total_bytes <= 512 * 1024 * KIB


def test_a_checkpoint_counts_against_the_budget():
    tight = ArrayLimits(max_pixels=10_000, max_bytes=20 * KIB, max_total_bytes=2 * KIB)
    code = "ALLOC a 16 16 1 u8 1\nUSE a\n" + "".join(f"CHECKPOINT c{i}\n" for i in range(10))
    fails(code, "per run", tight)
