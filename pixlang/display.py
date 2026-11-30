"""Compact text forms of values for diagnostics, traces and the editor."""
from __future__ import annotations

from typing import Any

import numpy as np

from .memory import dtype_name

# Significant digits shown for floats in diagnostics; hides binary noise
# such as 338.99999999999994
DISPLAY_DIGITS = 6


def short_repr(v: Any) -> str:
    """Compact display of a value (buffers shown by shape/dtype)."""
    if isinstance(v, np.ndarray):
        return f"<buffer {'×'.join(map(str, v.shape))} {dtype_name(v.dtype)}>"
    if isinstance(v, dict) and "_image" in v:
        return short_repr(v["_image"])
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (float, np.floating)):
        return f"{v:.{DISPLAY_DIGITS}g}"
    return str(v)


def clip(text: str, limit: int = 120) -> str:
    """*text* cut to *limit* characters, ending in an ellipsis when it was cut."""
    return text if len(text) <= limit else text[: limit - 1] + "…"
