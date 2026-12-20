"""The coordinate frames a running pipeline is inside."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

from pixlang.commands.frames import Frame

FRAME_KIND = "frame"
REGION_KIND = "region"


@dataclass(frozen=True)
class Origin:
    """Where positions are measured from, in the coordinates of the image being processed.

    ``frame`` is a FRAME block; ``x``, ``y`` and ``angle`` (degrees) already include
    the frames around it. ``region`` is the body of a ROI or WITH, whose crop has
    coordinates of its own.
    """
    kind: str
    x: float
    y: float
    line: int
    file: Optional[str] = None
    angle: float = 0.0


class OriginStack:
    def __init__(self) -> None:
        self._entries: List[Origin] = []

    @property
    def entries(self) -> Tuple[Origin, ...]:
        return tuple(self._entries)

    @property
    def offset(self) -> Tuple[float, float]:
        return (self._entries[-1].x, self._entries[-1].y) if self._entries else (0.0, 0.0)

    @property
    def current(self) -> Frame:
        """The innermost frame as a coordinate system; a region or no frame at all is the image's own."""
        if not self._entries:
            return Frame()
        top = self._entries[-1]
        return Frame(top.x, top.y, top.angle)

    @property
    def in_frame(self) -> bool:
        return bool(self._entries) and self._entries[-1].kind == FRAME_KIND

    @contextmanager
    def frame(self, x: float, y: float, line: int, file: Optional[str],
              angle: float = 0.0) -> Iterator[None]:
        """Enter a frame whose origin (x, y) and angle are given in the coordinates of the one around it."""
        outer = self.current
        ox, oy = outer.to_image(x, y)
        with self._entered(Origin(FRAME_KIND, ox, oy, line, file, outer.angle + angle)):
            yield

    @contextmanager
    def region(self, line: int, file: Optional[str]) -> Iterator[None]:
        with self._entered(Origin(REGION_KIND, 0.0, 0.0, line, file)):
            yield

    @contextmanager
    def _entered(self, origin: Origin) -> Iterator[None]:
        self._entries.append(origin)
        try:
            yield
        finally:
            self._entries.pop()
