# pixlang/commands/functions.py
"""
Builtin expression functions

Scalars:   min max abs int float str len sqrt clamp round floor ceil hex bin
Buffers:   sum mean any all copy        (min / max / abs / clamp work too)
Memory:    CAST(buf, dtype)  SIZEOF(dtype)  ZEROS(w, h, [c], [dtype])

Every function receives already-evaluated argument values. Buffers are numpy
arrays; dtype arguments are names such as u8 or f32.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict

import numpy as np

from pixlang.display import short_repr
from pixlang.memory import dtype_of, to_python

from .limits import check_array, check_result


def _num(v: Any, fn: str) -> Any:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise TypeError(f"{fn}() needs a number, got {type(v).__name__} {v!r}")
    return v


def _guard(fn: str, arrays, itemsize: int = 0, wider: bool = False) -> None:
    """Check the buffer an element-wise function is about to make before it is made.

    The result has the broadcast shape of *arrays* and their widest item, or
    *itemsize* when the function says so; ``wider`` is for functions that turn
    integers into float64 (sqrt, floor, ...).
    """
    buffers = [a for a in arrays if isinstance(a, np.ndarray)]
    if not buffers:
        return
    try:
        count = math.prod(np.broadcast_shapes(*[a.shape for a in buffers]))
    except ValueError:
        return          # the function itself reports the shape mismatch
    widest = itemsize or max(a.itemsize for a in buffers)
    if wider and any(a.dtype.kind in "biu" for a in buffers):
        widest = max(widest, np.dtype(np.float64).itemsize)
    check_result(fn, count, widest, buffers)


def _has_nan(*values) -> bool:
    # Python's min/max/comparisons are false against NaN, so the result would depend on argument order
    return any(isinstance(v, (float, np.floating)) and v != v for v in values)


def _min(*args):
    _guard("min", args)
    if len(args) == 1:
        a = args[0]
        if isinstance(a, np.ndarray):
            return to_python(a.min())
        return min(a)
    if any(isinstance(a, np.ndarray) for a in args):
        out = args[0]
        for a in args[1:]:
            out = np.minimum(out, a)
        return out
    return math.nan if _has_nan(*args) else min(args)


def _max(*args):
    _guard("max", args)
    if len(args) == 1:
        a = args[0]
        if isinstance(a, np.ndarray):
            return to_python(a.max())
        return max(a)
    if any(isinstance(a, np.ndarray) for a in args):
        out = args[0]
        for a in args[1:]:
            out = np.maximum(out, a)
        return out
    return math.nan if _has_nan(*args) else max(args)


def _clamp(v, lo, hi):
    if isinstance(v, np.ndarray):
        _guard("clamp", (v, lo, hi))
        if v.dtype.kind in "biu" and _has_nan(lo, hi):
            raise ValueError("clamp(): a NaN bound cannot be applied to an integer buffer")
        return np.clip(v, lo, hi).astype(v.dtype)
    return math.nan if _has_nan(v, lo, hi) else max(lo, min(v, hi))


def _int(v):
    if isinstance(v, str):
        return int(v, 0)
    return int(_num(v, "int"))


def _float(v):
    if isinstance(v, str):
        return float(v)
    return float(_num(v, "float"))


def _str(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def _len(v):
    if isinstance(v, np.ndarray):
        return int(v.shape[0]) if v.ndim else 1
    return len(v)


# round(int, -n) builds 10**n, so an unbounded n hangs; no double has more
# than 308 integer or 324 fractional digits, so 400 loses nothing real.
ROUND_MAX_DIGITS = 400


def _round(v, ndigits=0):
    _guard("round", (v,), wider=True)
    n = int(ndigits)
    if abs(n) > ROUND_MAX_DIGITS:
        raise ValueError(f"round(): ndigits must be between -{ROUND_MAX_DIGITS} and "
                         f"{ROUND_MAX_DIGITS}, got {short_repr(n)}")
    if isinstance(v, np.ndarray):
        return np.round(v, n)
    return round(_num(v, "round"), n) if ndigits else int(round(_num(v, "round")))


def _floor(v):
    _guard("floor", (v,), wider=True)
    return np.floor(v) if isinstance(v, np.ndarray) else math.floor(_num(v, "floor"))


def _ceil(v):
    _guard("ceil", (v,), wider=True)
    return np.ceil(v) if isinstance(v, np.ndarray) else math.ceil(_num(v, "ceil"))


def _sqrt(v):
    if isinstance(v, np.ndarray):
        _guard("sqrt", (v,), wider=True)
        return np.sqrt(v)
    v = _num(v, "sqrt")
    if v < 0:
        raise ValueError(f"sqrt() of negative number {v}")
    return math.sqrt(v)


def _abs(v):
    _guard("abs", (v,))
    return np.abs(v) if isinstance(v, np.ndarray) else abs(_num(v, "abs"))


def _need_buffer(v, fn):
    if not isinstance(v, np.ndarray):
        raise TypeError(f"{fn}() needs a buffer, got {type(v).__name__}")
    return v


def _sum(v):
    return to_python(_need_buffer(v, "sum").sum(dtype=np.float64
                     if np.issubdtype(v.dtype, np.floating) else np.int64))


def _mean(v):
    buf = _need_buffer(v, "mean")
    # NumPy warns on stderr for an empty buffer; a mean of nothing is NaN by design
    return float(buf.mean()) if buf.size else math.nan


def _any(v):
    return bool(np.any(v))


def _all(v):
    return bool(np.all(v))


def _copy(v):
    if not isinstance(v, np.ndarray):
        return v
    check_result("copy", v.size, v.itemsize, (v,))
    return v.copy()


def _cast(v, dt):
    # Wrapping C-style conversion (what the CAST builtin promises to DSL users),
    # unlike commands.image.cast which rounds and saturates pixel values.
    target = dtype_of(dt)
    if isinstance(v, np.ndarray):
        check_result("CAST", v.size, target.itemsize, (v,))
        with np.errstate(all="ignore"):
            return v.astype(target, casting="unsafe")
    with np.errstate(all="ignore"):
        return to_python(np.array(v).astype(target, casting="unsafe"))


def _sizeof(dt):
    if isinstance(dt, np.ndarray):
        return int(dt.nbytes)
    return int(dtype_of(dt).itemsize)


def _zeros(w, h, c=1, dt="u8"):
    dtype = dtype_of(dt)
    if min(int(w), int(h), int(c)) <= 0:
        raise ValueError(f"ZEROS(): dimensions must be > 0, got {int(w)}x{int(h)}x{int(c)}")
    check_array("ZEROS", h, w, c, dtype.itemsize)
    shape = (int(h), int(w)) if int(c) == 1 else (int(h), int(w), int(c))
    return np.zeros(shape, dtype=dtype)


def _hex(v):
    return hex(int(_num(v, "hex")))


def _bin(v):
    return bin(int(_num(v, "bin")))


BUILTIN_FUNCTIONS: Dict[str, Callable[..., Any]] = {
    "min": _min, "max": _max, "abs": _abs, "int": _int, "float": _float,
    "str": _str, "len": _len, "sqrt": _sqrt, "clamp": _clamp, "round": _round,
    "floor": _floor, "ceil": _ceil, "sum": _sum, "mean": _mean, "any": _any,
    "all": _all, "copy": _copy, "hex": _hex, "bin": _bin,
    "CAST": _cast, "SIZEOF": _sizeof, "ZEROS": _zeros,
}
