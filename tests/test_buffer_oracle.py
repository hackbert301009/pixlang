"""Buffer arithmetic, comparison, indexing and reinterpretation against Python ints and NumPy."""
import operator

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from strategies import property_settings

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse

BITS = {"u8": (8, False), "i8": (8, True), "u16": (16, False), "i16": (16, True),
        "i32": (32, True), "u32": (32, False)}
NUMPY = {"u8": np.uint8, "i8": np.int8, "u16": np.uint16, "i16": np.int16,
         "i32": np.int32, "u32": np.uint32}


def wrap(value, dtype):
    """*value* as the integer type stores it: two's complement wraparound."""
    bits, signed = BITS[dtype]
    value &= (1 << bits) - 1
    return value - (1 << bits) if signed and value >> (bits - 1) else value


def evaluate(buffers, expression):
    ex = Executor(registry)
    for name, array in buffers.items():
        ex.context["checkpoints"][name] = (array, {})
    ex.run(parse(f"SET r {expression}\n"))
    return ex.context["vars"]["r"]


def expected(op, x, scalar, dtype):
    s = wrap(scalar, dtype)
    bits, signed = BITS[dtype]
    return {
        "+": lambda: wrap(x + s, dtype), "-": lambda: wrap(x - s, dtype),
        "*": lambda: wrap(x * s, dtype), "&": lambda: wrap(x & s, dtype),
        "|": lambda: wrap(x | s, dtype), "^": lambda: wrap(x ^ s, dtype),
        "<<": lambda: wrap(x << s, dtype), ">>": lambda: x >> s,
        "//": lambda: wrap(x // s, dtype), "%": lambda: wrap(x % s, dtype),
    }[op]()


def element_range(dtype):
    bits, signed = BITS[dtype]
    return (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)


DTYPES = st.sampled_from(list(BITS))
SCALARS = st.one_of(
    st.integers(-300, 300), st.integers(-2**64 - 5, 2**64 + 5),
    st.sampled_from([0, 1, -1, 255, 256, 127, 128, -128, 65535, 2**31, 2**32, 2**63, 2**64]))
OPERATORS = st.sampled_from(["+", "-", "*", "&", "|", "^", "<<", ">>", "//", "%"])


@st.composite
def scalar_cases(draw):
    dtype = draw(DTYPES)
    low, high = element_range(dtype)
    data = draw(st.lists(st.one_of(st.integers(low, high), st.sampled_from([low, high, 0, 1])),
                         min_size=1, max_size=6))
    op, scalar = draw(OPERATORS), draw(SCALARS)
    bits = BITS[dtype][0]
    if op in ("<<", ">>"):
        scalar = scalar % bits               # an out-of-range count is not specified
    if op in ("//", "%") and wrap(scalar, dtype) == 0:
        scalar += 1
    return dtype, data, op, scalar, draw(st.booleans())


@property_settings(200)
@given(scalar_cases())
def test_integer_buffer_with_a_scalar_wraps_like_a_register(case):
    dtype, data, op, scalar, flipped = case
    array = np.array(data, dtype=NUMPY[dtype])
    if flipped and op in ("+", "*", "&", "|", "^"):
        result = evaluate({"a": array}, f"({scalar} {op} a)")
    else:
        result = evaluate({"a": array}, f"(a {op} {scalar})")
    assert result.dtype == array.dtype
    assert [int(v) for v in result] == [expected(op, x, scalar, dtype) for x in data]


@st.composite
def buffer_pairs(draw):
    dtype = draw(DTYPES)
    low, high = element_range(dtype)
    n = draw(st.integers(1, 5))
    xs = draw(st.lists(st.integers(low, high), min_size=n, max_size=n))
    ys = draw(st.lists(st.integers(low, high), min_size=n, max_size=n))
    return dtype, xs, ys, draw(st.sampled_from(["+", "-", "*", "&", "|", "^"]))


@property_settings(150)
@given(buffer_pairs())
def test_two_integer_buffers_combine_elementwise(case):
    dtype, xs, ys, op = case
    result = evaluate({"a": np.array(xs, NUMPY[dtype]), "b": np.array(ys, NUMPY[dtype])},
                      f"(a {op} b)")
    assert result.dtype == np.dtype(NUMPY[dtype])
    assert [int(v) for v in result] == [expected(op, x, y, dtype) for x, y in zip(xs, ys)]


@st.composite
def comparison_cases(draw):
    dtype = draw(DTYPES)
    low, high = element_range(dtype)
    return (dtype, draw(st.lists(st.integers(low, high), min_size=1, max_size=5)),
            draw(st.sampled_from(["==", "!=", "<", ">", "<=", ">="])), draw(SCALARS))


COMPARE = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, ">": operator.gt,
           "<=": operator.le, ">=": operator.ge}


@property_settings(150)
@given(comparison_cases())
def test_comparison_masks_are_mathematical(case):
    dtype, data, op, scalar = case
    result = evaluate({"a": np.array(data, NUMPY[dtype])}, f"(a {op} {scalar})")
    assert [bool(v) for v in result] == [COMPARE[op](x, scalar) for x in data]


@st.composite
def index_cases(draw):
    h, w = draw(st.integers(1, 5)), draw(st.integers(1, 5))
    channels = draw(st.sampled_from([1, 3]))
    return (h, w, channels, draw(st.integers(-8, 8)), draw(st.integers(-8, 8)),
            draw(st.integers(-4, 4)), draw(st.integers(0, 255)))


@property_settings(150)
@given(index_cases())
def test_peek_and_poke_follow_numpy_indexing(case):
    h, w, channels, y, x, ch, value = case
    shape = (h, w) if channels == 1 else (h, w, channels)
    array = np.arange(int(np.prod(shape)), dtype=np.uint8).reshape(shape)
    reference = array.copy()
    text = f"{y}, {x}" + (f", {ch}" if channels > 1 else "")
    key = (y, x) + ((ch,) if channels > 1 else ())
    try:
        wanted = int(reference[key])
        inside = True
    except IndexError:
        inside = False
    try:
        got = evaluate({"a": array}, f"a[{text}]")
    except PixRuntimeError:
        assert not inside
        return
    assert inside and got == wanted
    ex = Executor(registry)
    ex.context["checkpoints"]["a"] = (array, {})
    ex.run(parse(f"SET a[{text}] {value + 769}\n"))
    reference[key] = (value + 769) & 255
    assert np.array_equal(array, reference)


@st.composite
def view_cases(draw):
    return (draw(DTYPES), draw(st.integers(1, 4)), draw(st.integers(1, 12)),
            draw(st.sampled_from(list(BITS))))


@property_settings(100)
@given(view_cases())
def test_reinterpreting_aliases_the_buffer_when_the_size_fits(case):
    dtype, h, w, target = case
    rng = np.random.default_rng(h * 100 + w)
    array = rng.integers(0, 2**31, (h, w), dtype=np.int64).astype(NUMPY[dtype])
    ex = Executor(registry)
    ex.context["checkpoints"]["a"] = (array, {})
    size = np.dtype(NUMPY[target]).itemsize
    fits = (w * array.itemsize) % size == 0 or array.nbytes % size == 0
    try:
        ex.run(parse(f"SET raw a AS {target}\nSET raw[0] 1\n"))
        error = None
    except PixRuntimeError as exc:
        error = exc
    assert (error is None) == fits
    if fits:
        assert np.shares_memory(ex.context["vars"]["raw"], array)


@pytest.mark.parametrize("dtype,text,value", [
    ("u8", "(a + 10)", 4), ("i16", "(a + 1)", -32768), ("u8", "(a << 1)", 2),
])
def test_documented_wraparound(dtype, text, value):
    start = {"u8": 250 if "+" in text else 0x81, "i16": 32767}[dtype]
    result = evaluate({"a": np.array([start], NUMPY[dtype])}, text)
    assert int(result[0]) == value
