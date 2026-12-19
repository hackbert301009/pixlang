"""Compact text forms of values for diagnostics, traces and the editor."""
from __future__ import annotations

import re
from typing import Any

import numpy as np

from .memory import dtype_name

# Significant digits shown for floats in diagnostics; hides binary noise
# such as 338.99999999999994
DISPLAY_DIGITS = 6


_CONTROLS = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def escape_controls(text: str) -> str:
    """*text* with control characters written out (``\\x1b``) so a terminal cannot be steered by it.

    Tab and newline stay. Everything else in the C0 and C1 ranges (ESC, BEL,
    carriage return, NUL, the one-byte CSI ...) becomes visible text instead
    of being dropped.
    """
    return _CONTROLS.sub(lambda m: f"\\x{ord(m.group()):02x}", text)


def short_repr(v: Any, escape: bool = True) -> str:
    """Compact display of a value (buffers shown by shape/dtype); text is made terminal-safe."""
    if isinstance(v, np.ndarray):
        return f"<buffer {'×'.join(map(str, v.shape))} {dtype_name(v.dtype)}>"
    if isinstance(v, dict) and "_image" in v:
        return short_repr(v["_image"])
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (float, np.floating)):
        return f"{v:.{DISPLAY_DIGITS}g}"
    if isinstance(v, int):
        return int_text(v)
    return escape_controls(str(v)) if escape else str(v)


def int_text(v: int) -> str:
    """``str(v)``, or ``<int, N bits>`` for an integer too long for Python to print."""
    try:
        return str(v)
    except ValueError:                      # Python's limit on integer to string conversion
        return f"<int, {v.bit_length()} bits>"


def clip(text: str, limit: int = 120) -> str:
    """*text* cut to *limit* characters, ending in an ellipsis when it was cut."""
    return text if len(text) <= limit else text[: limit - 1] + "…"
