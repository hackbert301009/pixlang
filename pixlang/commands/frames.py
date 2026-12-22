"""Which command parameters are image positions, for FRAME to move.

Commands declare them with ``points=`` on ``CommandRegistry.register``: pairs
of parameter names, x first. A pair may leave one axis out (``("x", None)``)
for a position that has only one. ``points=()`` says the command has
parameters with position-like names that are not positions.

A FRAME can also be rotated. A command says how it follows one with
``rotation=``: ``"points"`` lets the executor turn each declared pair, and
``"frame"`` hands the whole :class:`Frame` to the command in its context under
:data:`FRAME_KEY`, for commands that sample along the rotated axes themselves.
A command that declares neither is refused inside a rotated frame.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

Point = Tuple[Optional[str], Optional[str]]

FRAME_KEY = "frame"
FOLLOWS_AS_POINTS = "points"
FOLLOWS_AS_FRAME = "frame"
ROTATION_MODES = (FOLLOWS_AS_POINTS, FOLLOWS_AS_FRAME)
QUARTER_TURN = 90.0
FULL_TURN = 360.0
NEGLIGIBLE_ANGLE = 1e-9          # degrees: float noise from adding angles, not a rotation


def sin_cos(angle: float) -> Tuple[float, float]:
    """Sine and cosine of an angle in degrees, exact for the multiples of 90."""
    # Reduce before converting: radians() of 1e19 degrees has no digits left for the turn.
    angle = math.remainder(angle, FULL_TURN)
    quarters, rest = divmod(angle, QUARTER_TURN)
    if rest == 0.0:
        return ((0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0))[int(quarters) % 4]
    radians = math.radians(angle)
    return math.sin(radians), math.cos(radians)


@dataclass(frozen=True)
class Frame:
    """A coordinate system inside the image: where its origin is and how far it is turned.

    ``angle`` is in degrees, clockwise on the screen because the image y axis
    points down; it is the angle ``FIT_RECT`` reports for the long side of a part.
    """
    x: float = 0.0
    y: float = 0.0
    angle: float = 0.0

    @property
    def rotated(self) -> bool:
        return abs(math.remainder(self.angle, FULL_TURN)) > NEGLIGIBLE_ANGLE

    def to_image(self, u: float, v: float) -> Tuple[float, float]:
        """The image position of the point (u, v) of this frame."""
        if not self.rotated:
            return self.x + u, self.y + v
        sin, cos = sin_cos(self.angle)
        return self.x + (u * cos - v * sin), self.y + (u * sin + v * cos)

    def axes(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """The image directions of the frame's x axis and y axis, as unit vectors."""
        sin, cos = sin_cos(self.angle) if self.rotated else (0.0, 1.0)
        return (cos, sin), (-sin, cos)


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
