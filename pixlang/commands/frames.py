"""Which command parameters are image positions, for FRAME to move.

Commands declare them with ``points=`` on ``CommandRegistry.register``: pairs
of parameter names, x first. A pair may leave one axis out (``("x", None)``)
for a position that has only one. ``points=()`` says the command has
parameters with position-like names that are not positions.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import numpy as np

Point = Tuple[Optional[str], Optional[str]]

# Parameters with these names must be declared, so a new command cannot slip
# past FRAME with an x and y that stay unshifted.
POSITION_PARAM_NAMES = frozenset(
    {"x", "y", "cx", "cy", "search_x", "search_y"}
    | {f"{axis}{n}" for axis in "xy" for n in range(1, 5)}
)


def whole_pixels(offset: float) -> int:
    """*offset* rounded to the nearest whole pixel, halves up."""
    # floor(x + 0.5) rounds 0.49999999999999994 up: the sum is not exact
    whole = math.floor(offset)
    return whole + (offset - whole >= 0.5)


def as_number(value: Any) -> Optional[float]:
    """*value* as a number if it is one or numeric text, else ``None``."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, np.generic):
        return as_number(value.item())
    if isinstance(value, str):
        for kind in (int, float):
            try:
                return kind(value.strip())
            except ValueError:
                pass
    return None
