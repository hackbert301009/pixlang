"""Progress of a dataset run, written to a stream that is never the one holding the report."""
from __future__ import annotations

import time
from typing import Callable, TextIO

from pixlang.display import escape_controls
from pixlang.testing.results import ImageResult

PLAIN_EVERY = 10
CLEAR_LINE = "\x1b[K"
SECONDS_PER_MINUTE = 60
MIN_LABEL_WIDTH = 8


class Progress:
    """One updating line on a terminal, or a few plain lines where a log is kept.

    The plain form has no clock in it (no ETA) so the same run writes the same
    lines every time and CI logs can be compared.
    """

    def __init__(self, stream: TextIO, *, live: bool, every: int = PLAIN_EVERY,
                 clock: Callable[[], float] = time.monotonic, columns: int = 80) -> None:
        self._stream = stream
        self._live = live
        self._every = max(1, every)
        self._clock = clock
        self._columns = columns
        self._started = clock()
        self._matched = 0
        self._mismatched = 0
        self._drawn = False

    def update(self, done: int, total: int, image: ImageResult) -> None:
        if image.matched:
            self._matched += 1
        else:
            self._mismatched += 1
        prefix = f"[{done:>{len(str(total))}}/{total}] "
        counts = f"  ✓ {self._matched} ✗ {self._mismatched}"
        label = escape_controls(image.sample.label)
        if self._live:
            self._draw(prefix, label, counts + self._eta(done, total))
        elif done % self._every == 0 or done == total or not image.matched:
            flag = "" if image.matched else "  MISMATCH"
            self._stream.write(f"{prefix}{label}{counts}{flag}\n")
            self._stream.flush()

    def close(self) -> None:
        """Remove the live line so the report that follows starts on a clean row."""
        if self._drawn:
            self._stream.write("\r" + CLEAR_LINE)
            self._stream.flush()
            self._drawn = False

    def _eta(self, done: int, total: int) -> str:
        if done >= total:
            return ""
        remaining = (self._clock() - self._started) / done * (total - done)
        minutes, seconds = divmod(int(round(remaining)), SECONDS_PER_MINUTE)
        return f"  ETA {minutes}:{seconds:02d}"

    def _draw(self, prefix: str, label: str, suffix: str) -> None:
        # One column stays free: a line that fills the terminal wraps on some of them.
        room = max(MIN_LABEL_WIDTH, self._columns - 1 - len(prefix) - len(suffix))
        if len(label) > room:
            label = "…" + label[-(room - 1):]
        line = (prefix + label + suffix)[:max(1, self._columns - 1)]
        self._stream.write("\r" + line + CLEAR_LINE)
        self._stream.flush()
        self._drawn = True
