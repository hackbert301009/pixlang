"""Run a pipeline over a labelled dataset and compare what comes out with what was expected."""
from __future__ import annotations

import hashlib
import math
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pixlang.commands import registry as default_registry
from pixlang.commands.ml import SESSIONS_KEY
from pixlang.commands.registry import CommandRegistry
from pixlang.executor import Executor
from pixlang.executor.reports import format_operands, format_value, report_for
from pixlang.executor.results import RunReport, Scalar, Verdict
from pixlang.parser import PixAssertionError, PixRuntimeError, parse
from pixlang.parser.errors import read_source
from pixlang.plugins import PluginLoader
from pixlang.testing.dataset import DatasetError, Sample, collect_samples
from pixlang.testing.expectations import Expectation, load_expectations, require_coverage
from pixlang.testing.golden import UNCHANGED, GoldenStore, final_array
from pixlang.testing.results import (
    KIND_ERROR,
    KIND_GOLDEN,
    KIND_MEASURE,
    KIND_NO_CHECKS,
    KIND_REPEAT,
    KIND_UNKNOWN_MEASURE,
    KIND_VERDICT,
    DatasetResult,
    ImageResult,
    Instability,
    Mismatch,
    Outcome,
    Repeatability,
    outcome_of,
)

DEFAULT_INPUT_VAR = "input"


@dataclass(frozen=True)
class _Run:
    report: RunReport
    image: Any              # kept for the first run only; later repeats keep just the digest
    digest: str
    completed: bool


def run_dataset(pipeline: Path, dataset: Path, *,
                variables: Optional[Mapping[str, Any]] = None,
                input_var: str = DEFAULT_INPUT_VAR,
                plugin_loader: Optional[PluginLoader] = None,
                registry: CommandRegistry = default_registry,
                expect: Optional[Path] = None,
                golden: Optional[Path] = None,
                update_golden: bool = False,
                max_diff: int = 0,
                max_changed_pct: float = 0.0,
                artifacts: Optional[Path] = None,
                repeat: int = 1,
                follow_symlinks: bool = False,
                allow_no_checks: bool = False,
                max_failures: Optional[int] = None,
                clock: Callable[[], float] = time.perf_counter,
                on_image: Optional[Callable[[int, int, ImageResult], None]] = None) -> DatasetResult:
    """Run *pipeline* once per image of *dataset* and judge each verdict against its folder.

    Every run gets a new executor, so nothing leaks from one image to the next.
    *max_failures* ends the run once that many images have not matched; the rest are
    counted in ``not_run``. *on_image* is called with (images done, total, result) after each image.
    Raises DatasetError when the test itself cannot be set up.
    """
    if repeat < 1:
        raise DatasetError(f"--repeat must be at least 1, got {repeat}")
    if max_failures is not None and max_failures < 1:
        raise DatasetError(f"--max-failures must be at least 1, got {max_failures}")
    pipeline = Path(pipeline)
    samples = collect_samples(dataset, follow_symlinks=follow_symlinks)
    expectations: List[Expectation] = []
    if expect is not None:
        expectations = load_expectations(expect)
        require_coverage(expectations, samples, expect)
    store = None
    if golden is not None:
        store = GoldenStore(golden, max_diff=max_diff, max_changed_pct=max_changed_pct,
                            update=update_golden, artifacts=artifacts)
        _require_distinct_stems(samples)
    program = parse(read_source(pipeline), filename=str(pipeline))
    base = dict(variables or {})
    model_sessions: dict = {}

    def execute(sample: Sample, keep_image: bool) -> _Run:
        ex = Executor(registry=registry, plugin_loader=plugin_loader, pipeline_path=pipeline)
        # Only the loaded model is shared; results and variables stay per run.
        ex.context[SESSIONS_KEY] = model_sessions
        ex.context["vars"].update(base)
        ex.context["vars"][input_var] = str(sample.path)
        failure = None
        try:
            ex.run(program)
        except (PixAssertionError, PixRuntimeError, SyntaxError, RecursionError, OSError) as exc:
            failure = exc
        completed = failure is None
        digest = _digest(final_array(ex.image)) if repeat > 1 else ""
        return _Run(report_for(ex, failure, input_path=sample.label),
                    ex.image if keep_image else None, digest, completed)

    images = []
    written: List[str] = []
    failures = 0
    run_started = clock()
    for sample in samples:
        if max_failures is not None and failures >= max_failures:
            break
        started = clock()
        runs = [execute(sample, keep_image=n == 0) for n in range(repeat)]
        first = runs[0]
        mismatches = _verdict_mismatches(sample, first.report)
        if (not allow_no_checks and first.report.verdict is Verdict.PASS
                and first.report.checks_evaluated == 0):
            mismatches.append(Mismatch(KIND_NO_CHECKS, NO_CHECKS_MESSAGE))
        for row in expectations:
            if row.applies_to(sample) and first.report.verdict is not Verdict.ERROR:
                mismatches += _check_expectation(row, first.report)
        golden_status = None
        if store is not None and first.completed:
            outcome = store.check(sample, first.image)
            golden_status = outcome.status
            if outcome.problem:
                mismatches.append(Mismatch(KIND_GOLDEN, outcome.problem))
            elif update_golden and outcome.status != UNCHANGED:
                written.append(str(store.path_for(sample)))
        stability = None
        if repeat > 1:
            stability = _repeatability(runs)
            if not stability.deterministic:
                mismatches.append(Mismatch(KIND_REPEAT, _describe_instability(stability)))
        image = ImageResult(sample, first.report, tuple(mismatches), stability, golden_status,
                            clock() - started)
        images.append(image)
        failures += not image.matched
        if on_image is not None:
            on_image(len(images), len(samples), image)
    return DatasetResult(str(pipeline), str(dataset), tuple(images), tuple(written),
                         len(samples) - len(images), max_failures, clock() - run_started)


NO_CHECKS_MESSAGE = ("no CHECK or ASSERT was evaluated, so this PASS proves nothing "
                     "(--allow-no-checks accepts it)")


def _require_distinct_stems(samples: Sequence[Sample]) -> None:
    seen: Dict[Tuple[str, str], Sample] = {}
    for sample in samples:
        key = (sample.folder, sample.path.stem)
        if key in seen:
            raise DatasetError(f"{seen[key].label} and {sample.label} share the name "
                               f"{sample.path.stem!r}, so they would share one golden image; "
                               f"rename one of them")
        seen[key] = sample


def _verdict_mismatches(sample: Sample, report: RunReport) -> List[Mismatch]:
    outcome = outcome_of(sample.expected, report.verdict)
    if outcome is Outcome.ERROR:
        first = (report.error or "the pipeline did not finish").splitlines()[0]
        return [Mismatch(KIND_ERROR, first)]
    if outcome is Outcome.FALSE_ACCEPT:
        return [Mismatch(KIND_VERDICT, "expected FAIL but the part passed: "
                                       "the inspection is too lenient for this image")]
    if outcome is Outcome.FALSE_REJECT:
        reasons = "; ".join(_failure_reason(check) for check in report.failed_checks)
        return [Mismatch(KIND_VERDICT, f"expected PASS but the part was rejected: {reasons}")]
    return []


def _failure_reason(check) -> str:
    text = check.message or check.text
    return f"{text} [{format_operands(check)}]" if check.operands and not check.message else text


def _check_expectation(row: Expectation, report: RunReport) -> List[Mismatch]:
    measured = {m.name: m.value for m in report.measurements}
    if row.measure not in measured:
        known = ", ".join(sorted(measured)) or "none"
        return [Mismatch(KIND_UNKNOWN_MEASURE,
                         f"no measurement named {row.measure!r} was recorded (recorded: {known})")]
    problem = row.deviation(measured[row.measure])
    return [Mismatch(KIND_MEASURE, problem)] if problem else []


def _numeric(value: Optional[Scalar]) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _same(a: Optional[Scalar], b: Optional[Scalar]) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return type(a) is type(b) and a == b


def _series(report: RunReport) -> Dict[str, Scalar]:
    seen: Counter = Counter()
    out: Dict[str, Scalar] = {}
    for m in report.measurements:
        seen[m.name] += 1
        out[m.name if seen[m.name] == 1 else f"{m.name}#{seen[m.name]}"] = m.value
    return out


def _repeatability(runs: Sequence[_Run]) -> Repeatability:
    series = [_series(r.report) for r in runs]
    names = list(dict.fromkeys(name for s in series for name in s))
    unstable = []
    for name in names:
        values = tuple(s.get(name) for s in series)
        if all(_same(values[0], v) for v in values):
            continue
        if all(_numeric(v) and math.isfinite(v) for v in values):
            unstable.append(Instability(name, values, min(values), max(values),
                                        statistics.pstdev(values)))
        else:
            unstable.append(Instability(name, values))
    image_stable = all(r.digest == runs[0].digest for r in runs[1:])
    return Repeatability(len(runs), tuple(r.report.verdict for r in runs),
                         tuple(unstable), image_stable)


def _digest(image: Optional[np.ndarray]) -> str:
    """Identity of a final image that costs a few bytes instead of the whole array."""
    if image is None:
        return ""
    digest = hashlib.sha256(f"{image.shape}{image.dtype}".encode())
    digest.update(np.ascontiguousarray(image).data)
    return digest.hexdigest()


def _describe_instability(stability: Repeatability) -> str:
    parts = []
    if len(set(stability.verdicts)) > 1:
        counts = Counter(v.value for v in stability.verdicts)
        parts.append("verdict varied (" + ", ".join(f"{n}x {v}" for v, n in counts.items()) + ")")
    for item in stability.unstable:
        if item.minimum is None:
            parts.append(f"{item.name} varied ({', '.join(format_value(v) for v in item.values)})")
        else:
            parts.append(f"{item.name} varied: range {format_value(item.minimum)} .. "
                         f"{format_value(item.maximum)}, stdev {format_value(item.stdev)}")
    if not stability.image_stable:
        parts.append("the final image varied")
    return f"not repeatable over {stability.runs} runs: " + "; ".join(parts)
