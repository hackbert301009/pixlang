"""Timing and memory of a run per command, collected only when asked for (``pixlang run --profile``)."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from pixlang.commands.image import unwrap

try:
    import resource
except ImportError:        # Windows has no getrusage
    resource = None        # type: ignore[assignment]

MIB = 1024 * 1024
KIB = 1024
MS_DIGITS = 1
SLOWEST_LINES = 3
IMAGE_COLUMN_EMPTY = "-"


def peak_rss_bytes() -> Optional[int]:
    """The highest resident memory the process has reached so far, or ``None`` where the OS gives none.

    The kernel keeps this high-water mark, so it costs one call and sees every
    allocation, native ones included. tracemalloc misses what OpenCV allocates
    inside a call and slowed a loop of small commands by 4.5x when measured, so it
    is not used. The price is that the mark never falls: a command is charged only
    for the part of its peak that lies above everything before it.
    """
    if resource is None:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * KIB      # macOS counts bytes, Linux KiB


@dataclass(frozen=True)
class LineProfile:
    """What one source line cost over all its executions."""
    first_step: int
    file: Optional[str]
    line: int
    command: str
    calls: int
    total_ms: float
    shape: Optional[Tuple[int, ...]]        # of the image after the last call
    dtype: Optional[str]
    image_bytes: int
    growth_bytes: Optional[int]             # how far the calls pushed the process peak up


@dataclass(frozen=True)
class Profile:
    lines: Tuple[LineProfile, ...]          # sorted by file, then line
    peak_bytes: Optional[int]               # process peak when the run ended

    @property
    def total_ms(self) -> float:
        return sum(row.total_ms for row in self.lines)

    @property
    def commands(self) -> int:
        return sum(row.calls for row in self.lines)

    def slowest(self, count: int = SLOWEST_LINES) -> Tuple[LineProfile, ...]:
        ranked = sorted(self.lines, key=lambda row: (-row.total_ms, row.line))
        return tuple(ranked[:count])


class Profiler:
    """Collects one record per executed registry command, folded by source line.

    Folding keeps the memory of the profile fixed however long a loop runs.
    ``peak_rss`` is injectable so tests do not depend on the machine.
    """

    def __init__(self, peak_rss: Callable[[], Optional[int]] = peak_rss_bytes):
        self._peak_rss = peak_rss
        self._before: Optional[int] = None
        self._steps = 0
        self._rows: Dict[Tuple[Optional[str], int], Dict[str, Any]] = {}

    def begin(self) -> None:
        self._before = self._peak_rss()

    def record(self, file: Optional[str], line: int, command: str, elapsed_ms: float,
               image: Any) -> None:
        self._steps += 1
        after = self._peak_rss()
        grew = None if after is None or self._before is None else max(0, after - self._before)
        row = self._rows.get((file, line))
        if row is None:
            row = self._rows[(file, line)] = {
                "first_step": self._steps, "command": command, "calls": 0, "ms": 0.0, "growth": None}
        row["calls"] += 1
        row["ms"] += elapsed_ms
        if grew is not None:
            row["growth"] = (row["growth"] or 0) + grew
        array = unwrap(image)[0] if image is not None else None
        row["shape"] = tuple(array.shape) if array is not None else None
        row["dtype"] = str(array.dtype) if array is not None else None
        row["image_bytes"] = int(array.nbytes) if array is not None else 0

    def snapshot(self) -> Profile:
        rows = [LineProfile(first_step=r["first_step"], file=file, line=line, command=r["command"],
                            calls=r["calls"], total_ms=r["ms"], shape=r["shape"], dtype=r["dtype"],
                            image_bytes=r["image_bytes"], growth_bytes=r["growth"])
                for (file, line), r in self._rows.items()]
        rows.sort(key=lambda row: (row.file is not None, row.file or "", row.line))
        return Profile(tuple(rows), self._peak_rss())


def size_text(nbytes: int) -> str:
    if nbytes < KIB:
        return f"{nbytes} B"
    return f"{nbytes / KIB:.1f} KB" if nbytes < MIB else f"{nbytes / MIB:.1f} MB"


def _where(row: LineProfile) -> str:
    return str(row.line) if row.file is None else f"{Path(row.file).name}:{row.line}"


def _megabytes(nbytes: int) -> str:
    return f"{nbytes / MIB:.1f}"


def format_table(profile: Profile) -> str:
    """The profile as the table `pixlang run --profile` prints: a row per line, a total, the slowest lines."""
    header = ["step", "line", "command", "calls", "ms", "image", "MB", "peak +MB"]
    body: List[List[str]] = []
    for row in profile.lines:
        has_image = row.shape is not None
        body.append([
            str(row.first_step), _where(row), row.command, str(row.calls),
            f"{row.total_ms:.{MS_DIGITS}f}",
            "x".join(map(str, row.shape)) + f" {row.dtype}" if has_image else IMAGE_COLUMN_EMPTY,
            _megabytes(row.image_bytes) if has_image else IMAGE_COLUMN_EMPTY,
            IMAGE_COLUMN_EMPTY if row.growth_bytes is None else _megabytes(row.growth_bytes)])
    widths = [max(len(cell) for cell in column) for column in zip(header, *body)]
    left = {2, 5}          # command and image are text, the rest are numbers

    def render(cells: List[str]) -> str:
        return "  " + "  ".join(
            cell.ljust(w) if i in left else cell.rjust(w)
            for i, (cell, w) in enumerate(zip(cells, widths))).rstrip()

    lines = [render(header), *map(render, body)]
    plural = "" if profile.commands == 1 else "s"
    total = f"total {profile.total_ms:.{MS_DIGITS}f} ms in {profile.commands} command{plural}"
    if profile.peak_bytes is not None:
        total += f", peak RSS {profile.peak_bytes / MIB:.0f} MB"
    lines.append("  " + total)
    slow = ", ".join(f"line {_where(r)} {r.command} {r.total_ms:.{MS_DIGITS}f} ms"
                     for r in profile.slowest())
    if slow:
        lines.append(f"  slowest: {slow}")
    return "\n".join(lines) + "\n"


def profile_dict(profile: Profile) -> Dict[str, Any]:
    """The JSON form of a profile; documented in docs/RESULTS.md."""
    def ms(value: float) -> float:
        return round(value, MS_DIGITS)

    return {
        "total_ms": ms(profile.total_ms),
        "commands": profile.commands,
        "peak_rss_bytes": profile.peak_bytes,
        "lines": [{"step": r.first_step, "line": r.line, "file": r.file, "command": r.command,
                   "calls": r.calls, "ms": ms(r.total_ms),
                   "shape": None if r.shape is None else list(r.shape), "dtype": r.dtype,
                   "image_bytes": r.image_bytes, "peak_growth_bytes": r.growth_bytes}
                  for r in profile.lines],
        "slowest": [{"line": r.line, "file": r.file, "command": r.command, "ms": ms(r.total_ms)}
                    for r in profile.slowest()],
    }
