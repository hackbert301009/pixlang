"""Labelled image folders: ``pass/`` holds parts that must pass, ``fail/`` parts that must be rejected."""
from __future__ import annotations

import os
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


def collect_samples(dataset: Path, *, follow_symlinks: bool = False) -> List[Sample]:
    """The labelled images of *dataset*, named as they are named inside it.

    A symbolic link keeps its own name (labels, ``--expect`` patterns and golden
    names must not depend on where it points). One whose target lies outside
    the dataset is an error unless *follow_symlinks* is set.
    """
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
    samples = [Sample(Path(os.path.abspath(path)), name, expected)
               for name, expected in folders
               for path in sorted((dataset / name).iterdir())
               if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
    inside = dataset.resolve()
    for sample in samples:
        if not follow_symlinks and not sample.path.resolve().is_relative_to(inside):
            raise DatasetError(f"{sample.label} points outside the dataset to "
                               f"{str(sample.path.resolve())!r}; copy the file in, or pass "
                               f"--follow-symlinks to accept links that leave the dataset.")
        if not is_utf8_path(sample.path):
            raise DatasetError(f"File name {str(sample.path)!r} is not valid UTF-8; rename the file "
                               f"(reports and expectations cannot carry it).")
    if not samples:
        raise DatasetError(f"Dataset {str(dataset)!r} contains no images "
                           f"(looked for {PASS_FOLDER}/* and {FAIL_FOLDER}/*).")
    return samples
