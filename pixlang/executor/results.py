"""What a run measured and checked, and the verdict drawn from it."""
from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple, Union

Scalar = Union[int, float, bool, str]


class Verdict(enum.Enum):
    PASS = "PASS"
    FAIL = "FAIL"      # the inspection ran and rejected the part
    ERROR = "ERROR"    # the pipeline could not run to the end


@dataclass(frozen=True)
class Measurement:
    name: str
    value: Scalar
    unit: str
    line: int
    file: Optional[str] = None


@dataclass(frozen=True)
class Check:
    text: str
    passed: bool
    message: Optional[str]
    operands: Tuple[Scalar, ...]
    line: int
    file: Optional[str] = None


Result = Union[Measurement, Check]


def verdict_of(results: Iterable[Result], error: Optional[BaseException]) -> Verdict:
    """ERROR beats FAIL: a run that did not finish proves nothing about the part."""
    if error is not None:
        return Verdict.ERROR
    if any(isinstance(r, Check) and not r.passed for r in results):
        return Verdict.FAIL
    return Verdict.PASS


@dataclass(frozen=True)
class RunReport:
    """Everything one run has to say, ready to print or write."""
    pipeline: str
    input: Optional[str]
    verdict: Verdict
    duration_ms: float
    results: Tuple[Result, ...]
    error: Optional[str] = None

    @property
    def measurements(self) -> Tuple[Measurement, ...]:
        return tuple(r for r in self.results if isinstance(r, Measurement))

    @property
    def checks(self) -> Tuple[Check, ...]:
        return tuple(r for r in self.results if isinstance(r, Check))

    @property
    def failed_checks(self) -> Tuple[Check, ...]:
        return tuple(c for c in self.checks if not c.passed)
