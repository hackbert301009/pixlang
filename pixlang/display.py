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
_LINE_CONTROLS = re.compile("[\x00-\x08\x0a-\x1f\x7f-\x9f]")
# Characters that draw nothing or reorder text: a name can use them to look like another name
# or to end a line (U+2028/2029). Soft hyphen, Arabic letter mark, zero-width and directional
# marks, line and paragraph separators, bidi embeddings and overrides, word joiners, isolates,
# and the byte order mark.
_INVISIBLE = re.compile("[\u00ad\u061c\u200b-\u200f\u2028-\u202e\u2060-\u206f\ufeff]")


def _written_out(pattern: re.Pattern[str], text: str) -> str:
    text = pattern.sub(lambda m: f"\\x{ord(m.group()):02x}", text)
    return _INVISIBLE.sub(lambda m: f"\\u{ord(m.group()):04x}", text)


def escape_controls(text: str) -> str:
    """*text* with control characters written out (``\\x1b``) so a terminal cannot be steered by it.

    Tab and newline stay. Everything else in the C0 and C1 ranges (ESC, BEL,
    carriage return, NUL, the one-byte CSI ...) becomes visible text instead
    of being dropped, and so do invisible and direction-changing characters
    (``\\u202e``).
    """
    return _written_out(_CONTROLS, text)


def escape_name(text: str) -> str:
    """``escape_controls`` for a file name or label: a newline is written out too.

    A name is printed inside one line of a report; a newline in it would start
    a line the report did not write.
    """
    return _written_out(_LINE_CONTROLS, text)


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
