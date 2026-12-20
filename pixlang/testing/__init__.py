"""Inspection-as-code: run a pipeline over a labelled dataset like a test suite."""
from pathlib import Path

from .dataset import DatasetError, Sample, collect_samples
from .expectations import Expectation, ExpectationError, load_expectations
from .render import format_console, format_timing, result_dict, write_dataset_reports
from .results import DatasetResult, ImageResult, Instability, Mismatch, Outcome, Repeatability
from .runner import DEFAULT_INPUT_VAR, run_dataset


def assert_inspection(pipeline: Path, dataset: Path, **options) -> DatasetResult:
    """``run_dataset`` for pytest: raises AssertionError with the full console report."""
    result = run_dataset(pipeline, dataset, **options)
    assert result.ok, "\n" + format_console(result)
    return result


__all__ = [
    "run_dataset", "assert_inspection", "DatasetResult", "ImageResult", "Mismatch", "Outcome",
    "Instability", "Repeatability", "Sample", "Expectation", "DatasetError", "ExpectationError",
    "DEFAULT_INPUT_VAR", "collect_samples", "load_expectations", "format_console", "format_timing",
    "result_dict", "write_dataset_reports",
]
