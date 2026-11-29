"""What a dataset run found: one result per image and the totals."""
from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from pixlang.executor.results import EXIT_ERROR, EXIT_FAIL, EXIT_PASS, RunReport, Scalar, Verdict
from pixlang.testing.dataset import Sample

KIND_VERDICT = "verdict"
KIND_ERROR = "error"
KIND_MEASURE = "measure"
KIND_UNKNOWN_MEASURE = "unknown_measure"
KIND_GOLDEN = "golden"
KIND_REPEAT = "repeat"
PASS_RATE_DIGITS = 4


class Outcome(enum.Enum):
    TRUE_ACCEPT = "true_accept"
    TRUE_REJECT = "true_reject"
    FALSE_ACCEPT = "false_accept"      # a bad part got through: the dangerous one
    FALSE_REJECT = "false_reject"
    ERROR = "error"


def outcome_of(expected: Verdict, actual: Verdict) -> Outcome:
    if actual is Verdict.ERROR:
        return Outcome.ERROR
    if expected is Verdict.PASS:
        return Outcome.TRUE_ACCEPT if actual is Verdict.PASS else Outcome.FALSE_REJECT
    return Outcome.FALSE_ACCEPT if actual is Verdict.PASS else Outcome.TRUE_REJECT


@dataclass(frozen=True)
class Mismatch:
    kind: str
    message: str


@dataclass(frozen=True)
class Instability:
    """A measurement that took different values in repeated runs of one image."""
    name: str
    values: Tuple[Optional[Scalar], ...]
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    stdev: Optional[float] = None


@dataclass(frozen=True)
class Repeatability:
    runs: int
    verdicts: Tuple[Verdict, ...]
    unstable: Tuple[Instability, ...]
    image_stable: bool

    @property
    def deterministic(self) -> bool:
        return len(set(self.verdicts)) == 1 and not self.unstable and self.image_stable


@dataclass(frozen=True)
class ImageResult:
    sample: Sample
    report: RunReport
    mismatches: Tuple[Mismatch, ...] = ()
    repeat: Optional[Repeatability] = None
    golden: Optional[str] = None

    @property
    def verdict(self) -> Verdict:
        return self.report.verdict

    @property
    def outcome(self) -> Outcome:
        return outcome_of(self.sample.expected, self.verdict)

    @property
    def errored(self) -> bool:
        return (self.outcome is Outcome.ERROR
                or any(m.kind == KIND_UNKNOWN_MEASURE for m in self.mismatches))

    @property
    def matched(self) -> bool:
        return not self.mismatches and self.outcome in (Outcome.TRUE_ACCEPT, Outcome.TRUE_REJECT)

    @property
    def measures(self) -> Dict[str, Scalar]:
        """The recorded values; a name measured twice keeps its last value."""
        return {m.name: m.value for m in self.report.measurements}


@dataclass(frozen=True)
class DatasetResult:
    pipeline: str
    dataset: str
    images: Tuple[ImageResult, ...]
    golden_written: Tuple[str, ...] = ()

    def count(self, outcome: Outcome) -> int:
        return sum(i.outcome is outcome for i in self.images)

    @property
    def ok(self) -> bool:
        return self.exit_code == EXIT_PASS

    @property
    def exit_code(self) -> int:
        if any(i.errored for i in self.images):
            return EXIT_ERROR
        return EXIT_PASS if all(i.matched for i in self.images) else EXIT_FAIL

    @property
    def mismatched(self) -> List[ImageResult]:
        return [i for i in self.images if not i.matched]

    @property
    def summary(self) -> Dict[str, object]:
        total = len(self.images)
        passed = sum(i.matched for i in self.images)
        return {
            "images": total,
            "passed": passed,
            "failed": sum(not i.matched and not i.errored for i in self.images),
            "errors": sum(i.errored for i in self.images),
            "true_accepts": self.count(Outcome.TRUE_ACCEPT),
            "true_rejects": self.count(Outcome.TRUE_REJECT),
            "false_accepts": self.count(Outcome.FALSE_ACCEPT),
            "false_rejects": self.count(Outcome.FALSE_REJECT),
            "pass_rate": round(passed / total, PASS_RATE_DIGITS) if total else 0.0,
        }
