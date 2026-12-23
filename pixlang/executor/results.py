"""What a run measured and checked, and the verdict drawn from it."""
from __future__ import annotations

import enum
from dataclasses import dataclass, replace
from typing import Iterable, Optional, Tuple, Union

from .profile import Profile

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

# Process exit codes of `pixlang run` / `batch`; scripts tell a rejected part
# from a pipeline that could not run.
EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_ERROR = 2


def verdict_of(results: Iterable[Result], error: Optional[BaseException]) -> Verdict:
    """ERROR beats FAIL: a run that did not finish proves nothing about the part."""
    if error is not None:
        return Verdict.ERROR
    if any(isinstance(r, Check) and not r.passed for r in results):
        return Verdict.FAIL
    return Verdict.PASS


def exit_code(verdicts: Iterable[Verdict]) -> int:
    """The worst verdict decides: ERROR over FAIL over PASS."""
    seen = set(verdicts)
    if Verdict.ERROR in seen:
        return EXIT_ERROR
    return EXIT_FAIL if Verdict.FAIL in seen else EXIT_PASS


@dataclass(frozen=True)
class RunReport:
    """Everything one run has to say, ready to print or write."""
    pipeline: str
    input: Optional[str]
    verdict: Verdict
    duration_ms: float
    results: Tuple[Result, ...]
    error: Optional[str] = None
    checks_evaluated: int = 0       # CHECKs and ASSERTs that were reached: a PASS with none proves nothing
    profile: Optional[Profile] = None   # only when the run was profiled

    @property
    def measurements(self) -> Tuple[Measurement, ...]:
        return tuple(r for r in self.results if isinstance(r, Measurement))

    @property
    def checks(self) -> Tuple[Check, ...]:
        return tuple(r for r in self.results if isinstance(r, Check))

    @property
    def failed_checks(self) -> Tuple[Check, ...]:
        return tuple(c for c in self.checks if not c.passed)


def enforce_required_checks(report: RunReport, minimum: int) -> RunReport:
    """*report*, or an ERROR one when a PASS rests on fewer than *minimum* evaluated checks.

    A rejected part stays rejected: only a PASS can be downgraded.
    """
    if report.verdict is not Verdict.PASS or report.checks_evaluated >= minimum:
        return report
    plural = "" if report.checks_evaluated == 1 else "s"
    return replace(report, verdict=Verdict.ERROR,
                   error=f"only {report.checks_evaluated} CHECK/ASSERT{plural} evaluated, "
                         f"but --require-checks {minimum} was given")
