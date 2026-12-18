"""Labelled image folders: ``pass/`` holds parts that must pass, ``fail/`` parts that must be rejected."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

from pixlang.commands.confine import is_utf8_path
from pixlang.executor.results import Verdict

PASS_FOLDER = "pass"
FAIL_FOLDER = "fail"
IMAGE_SUFFIXES = frozenset({
    ".png", ".jpg", ".jpeg", ".jpe", ".bmp", ".dib", ".tif", ".tiff", ".webp",
    ".pbm", ".pgm", ".ppm", ".pnm", ".jp2", ".sr", ".ras", ".hdr", ".pic",
})


class DatasetError(ValueError):
    """The dataset or an input file of the test cannot be used; fix it and run again."""


@dataclass(frozen=True)
class Sample:
    path: Path
    folder: str
    expected: Verdict

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def label(self) -> str:
        """The path inside the dataset, the same on every machine."""
        return f"{self.folder}/{self.path.name}"


def collect_samples(dataset: Path) -> List[Sample]:
    dataset = Path(dataset)
    if not dataset.is_dir():
        raise DatasetError(f"Dataset folder not found: {str(dataset)!r}")
    folders = ((PASS_FOLDER, Verdict.PASS), (FAIL_FOLDER, Verdict.FAIL))
    missing = [name for name, _ in folders if not (dataset / name).is_dir()]
    if missing:
        raise DatasetError(
            f"Dataset {str(dataset)!r} has no {' or '.join(repr(m + '/') for m in missing)} "
            f"folder; create {PASS_FOLDER}/ for parts that must pass and "
            f"{FAIL_FOLDER}/ for parts that must be rejected.")
    samples = [Sample(path.resolve(), name, expected)
               for name, expected in folders
               for path in sorted((dataset / name).iterdir())
               if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
    for sample in samples:
        if not is_utf8_path(sample.path):
            raise DatasetError(f"File name {str(sample.path)!r} is not valid UTF-8; rename the file "
                               f"(reports and expectations cannot carry it).")
    if not samples:
        raise DatasetError(f"Dataset {str(dataset)!r} contains no images "
                           f"(looked for {PASS_FOLDER}/* and {FAIL_FOLDER}/*).")
    return samples
