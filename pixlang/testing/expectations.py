"""Pinned measurements: a CSV of ``input,measure,expected,tol`` rows checked after each run."""
from __future__ import annotations

import csv
import fnmatch
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from pixlang.executor.reports import format_value
from pixlang.executor.results import Scalar
from pixlang.testing.dataset import DatasetError, Sample

COLUMNS = ("input", "measure", "expected", "tol")
PERCENT = "%"


class ExpectationError(DatasetError):
    """The expectation file cannot be read or does not fit the dataset."""


@dataclass(frozen=True)
class Expectation:
    pattern: str
    measure: str
    expected: float
    tolerance: float
    relative: bool
    line: int

    def applies_to(self, sample: Sample) -> bool:
        return (fnmatch.fnmatchcase(sample.name, self.pattern)
                or fnmatch.fnmatchcase(sample.label, self.pattern))

    @property
    def allowed(self) -> float:
        return abs(self.expected) * self.tolerance / 100 if self.relative else self.tolerance

    def describe_tolerance(self) -> str:
        return f"{format_value(self.tolerance)}{PERCENT}" if self.relative else format_value(self.tolerance)

    def deviation(self, actual: Scalar) -> Optional[str]:
        """Why *actual* is outside the limits, or None when it is within them."""
        limits = (f"{format_value(self.expected - self.allowed)} .. "
                  f"{format_value(self.expected + self.allowed)}")
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return f"{self.measure} is {format_value(actual)}, not a number (expected {limits})"
        if math.isfinite(actual) and abs(actual - self.expected) <= self.allowed:
            return None
        return (f"{self.measure} is {format_value(actual)}, expected "
                f"{format_value(self.expected)} ± {self.describe_tolerance()} (limits {limits})")


def load_expectations(path: Path) -> List[Expectation]:
    try:
        # Path.read_text only accepts newline= from Python 3.13 on
        with open(path, encoding="utf-8-sig", newline="") as handle:
            text = handle.read()
    except OSError as exc:
        raise ExpectationError(f"Cannot read expectations {str(path)!r}: {exc}") from None
    except UnicodeDecodeError as exc:
        raise ExpectationError(f"{path}: not UTF-8 text ({exc.reason} at byte {exc.start}); "
                               f"save the expectations as UTF-8 CSV") from None
    try:
        return _parse_csv(path, text)
    except csv.Error as exc:
        raise ExpectationError(f"{path}: not a valid CSV file ({exc})") from None


def _parse_csv(path: Path, text: str) -> List[Expectation]:
    # the csv module knows the row ends; splitlines would also cut at U+2028 and inside quoted cells
    reader = csv.DictReader(io.StringIO(text, newline=""))
    header = [name.strip() for name in reader.fieldnames or []]
    missing = [c for c in COLUMNS if c not in header]
    if missing:
        raise ExpectationError(f"{path}: header must be {','.join(COLUMNS)}; "
                               f"missing column(s): {', '.join(missing)}")
    rows = []
    for row in reader:
        cells = {k.strip(): (v or "").strip() for k, v in row.items() if k}
        if not any(cells.values()):
            continue
        rows.append(_parse_row(cells, f"{path}:{reader.line_num}", reader.line_num))
    if not rows:
        raise ExpectationError(f"{path}: no expectations (only the header found)")
    return rows


def _parse_row(cells: Dict[str, str], where: str, line: int) -> Expectation:
    for column in ("input", "measure"):
        if not cells[column]:
            raise ExpectationError(f"{where}: empty {column!r}")
    try:
        expected = float(cells["expected"])
    except ValueError:
        raise ExpectationError(f"{where}: expected must be a number, "
                               f"got {cells['expected']!r}") from None
    raw = cells["tol"] or "0"
    relative = raw.endswith(PERCENT)
    try:
        tolerance = float(raw[:-1] if relative else raw)
    except ValueError:
        raise ExpectationError(f"{where}: tol must be a number or a percentage like 5%, "
                               f"got {raw!r}") from None
    if not (math.isfinite(expected) and math.isfinite(tolerance)) or tolerance < 0:
        raise ExpectationError(f"{where}: expected must be finite and tol not negative")
    return Expectation(cells["input"], cells["measure"], expected, tolerance, relative, line)


def require_coverage(expectations: Sequence[Expectation], samples: Sequence[Sample],
                     source: Path) -> None:
    """A pattern that matches no image is a typo, not a pass."""
    for row in expectations:
        if not any(row.applies_to(s) for s in samples):
            raise ExpectationError(f"{source}:{row.line}: input {row.pattern!r} "
                                   f"matches no image in the dataset")
