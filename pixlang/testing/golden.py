"""Golden images: the pipeline's final image compared with a stored PNG."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from pixlang.commands.errors import CommandError
from pixlang.commands.image import encode_image, read_image, write_bytes_atomic
from pixlang.commands.limits import check_image_file
from pixlang.testing.dataset import Sample

GOLDEN_SUFFIX = ".png"
STORABLE_DEPTHS = (np.uint8, np.uint16)
STORABLE_CHANNELS = (1, 3, 4)
MAX_LEVEL = 255
PERCENT = 100.0

CREATED = "created"
UPDATED = "updated"
UNCHANGED = "unchanged"
MATCHED = "matched"


def final_array(image: Any) -> Optional[np.ndarray]:
    """The pixels of a pipeline result, which may carry metadata in a dict."""
    if isinstance(image, dict):
        image = image.get("_image")
    return image if isinstance(image, np.ndarray) else None


def as_stored(image: np.ndarray) -> np.ndarray:
    """The array as PNG keeps it: a single channel is a plain 2-D image."""
    return image[:, :, 0] if image.ndim == 3 and image.shape[2] == 1 else image


def storable_problem(image: np.ndarray) -> Optional[str]:
    if image.dtype not in STORABLE_DEPTHS:
        return (f"a {image.dtype} image cannot be stored losslessly as PNG; "
                f"end the pipeline with CONVERT_DEPTH u8")
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in STORABLE_CHANNELS):
        return f"an image of shape {tuple(image.shape)} cannot be stored as PNG"
    return None


class UnsafeTarget(ValueError):
    """A golden or artifact file would be written somewhere other than under its root."""


def safe_target(root: Path, *parts: str) -> Path:
    """``root/parts`` for writing, refusing symlinks below *root* and escapes from it.

    A planted link (``gold/pass/a.png -> victim.txt``, ``gold/pass -> elsewhere``)
    would otherwise let ``--update-golden`` overwrite any file the user can write.
    The root itself may be a link: the person named it.
    """
    base = Path(root).resolve()
    current = base
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise UnsafeTarget(f"{str(current)!r} is a symbolic link; golden files are never written through links")
    if not current.resolve().is_relative_to(base):
        raise UnsafeTarget(f"{str(current)!r} is outside {str(base)!r}")
    return current


def write_png(path: Path, image: np.ndarray) -> bool:
    data = encode_image(GOLDEN_SUFFIX, image)
    if data is None:
        return False
    write_bytes_atomic(path, data)
    return True


@dataclass(frozen=True)
class GoldenOutcome:
    status: str                 # created, updated, unchanged or matched
    problem: Optional[str] = None


class GoldenStore:
    def __init__(self, root: Path, *, max_diff: int = 0, max_changed_pct: float = 0.0,
                 update: bool = False, artifacts: Optional[Path] = None):
        self.root = Path(root)
        self.max_diff = max_diff
        self.max_changed_pct = max_changed_pct
        self.update = update
        self.artifacts = Path(artifacts) if artifacts is not None else None

    def path_for(self, sample: Sample) -> Path:
        # Both folders may hold a file of the same name, so the golden mirrors the folder.
        return self.root / sample.folder / f"{sample.path.stem}{GOLDEN_SUFFIX}"

    def check(self, sample: Sample, image: Any) -> GoldenOutcome:
        actual = final_array(image)
        if actual is None:
            return GoldenOutcome("failed", "the pipeline left no image to compare with the golden")
        actual = as_stored(actual)
        path = self.path_for(sample)
        if self.update:
            try:
                safe_target(self.root, sample.folder, path.name)
            except UnsafeTarget as exc:
                return GoldenOutcome("failed", f"cannot write golden: {exc}")
        try:
            if path.is_file():
                check_image_file("golden", str(path))   # a tiny file can declare a huge image
        except CommandError as exc:
            return GoldenOutcome("failed", f"golden {str(path)!r} is not read: {exc.message}")
        expected = read_image(path) if path.is_file() else None
        if self.update:
            return self._update(path, actual, expected)
        if expected is None:
            reason = "is not a readable image" if path.is_file() else "does not exist"
            return GoldenOutcome("failed", f"golden {str(path)!r} {reason}; "
                                           f"create it with --update-golden")
        problem = self._difference(actual, expected, path)
        if problem is not None:
            skipped = self._write_artifacts(sample, actual, expected)
            return GoldenOutcome("failed", problem if skipped is None else f"{problem} ({skipped})")
        return GoldenOutcome(MATCHED)

    def _update(self, path: Path, actual: np.ndarray, expected: Optional[np.ndarray]) -> GoldenOutcome:
        problem = storable_problem(actual)
        if problem is not None:
            return GoldenOutcome("failed", f"cannot write golden {str(path)!r}: {problem}")
        if expected is not None and expected.shape == actual.shape \
                and expected.dtype == actual.dtype and np.array_equal(expected, actual):
            return GoldenOutcome(UNCHANGED)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not write_png(path, actual):
            return GoldenOutcome("failed", f"cannot write golden {str(path)!r}")
        return GoldenOutcome(CREATED if expected is None else UPDATED)

    def _difference(self, actual: np.ndarray, expected: np.ndarray, path: Path) -> Optional[str]:
        if actual.shape != expected.shape:
            return (f"final image has shape {tuple(actual.shape)} but golden {str(path)!r} "
                    f"has {tuple(expected.shape)}")
        if actual.dtype != expected.dtype:
            return (f"final image is {actual.dtype} but golden {str(path)!r} is {expected.dtype}")
        spread = pixel_difference(actual, expected)
        changed_pct = float(np.count_nonzero(spread > self.max_diff)) / spread.size * PERCENT
        if changed_pct <= self.max_changed_pct:
            return None
        return (f"final image differs from golden {str(path)!r}: largest difference "
                f"{int(spread.max())}, {changed_pct:.3f}% of pixels differ by more than "
                f"{self.max_diff} (allowed {self.max_changed_pct:g}%)")

    def _write_artifacts(self, sample: Sample, actual: np.ndarray,
                         expected: np.ndarray) -> Optional[str]:
        """Write the comparison pictures; the reason they were not written, or ``None``."""
        if self.artifacts is None:
            return None
        stem = sample.path.stem
        pictures = {f"{stem}.actual.png": viewable(actual), f"{stem}.expected.png": expected}
        if actual.shape == expected.shape and actual.dtype == expected.dtype:
            pictures[f"{stem}.diff.png"] = amplify(pixel_difference(actual, expected))
        try:
            targets = {safe_target(self.artifacts, sample.folder, name): picture
                       for name, picture in pictures.items()}
            (self.artifacts / sample.folder).mkdir(parents=True, exist_ok=True)
        except UnsafeTarget as exc:
            return f"artifacts not written: {exc}"
        for target, picture in targets.items():
            write_png(target, picture)
        return None


def pixel_difference(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Largest absolute channel difference per pixel."""
    spread = np.abs(actual.astype(np.int32) - expected.astype(np.int32))
    return spread.max(axis=2) if spread.ndim == 3 else spread


def viewable(image: np.ndarray) -> np.ndarray:
    """*image* as something PNG can hold, for pictures that are only looked at."""
    if image.dtype in STORABLE_DEPTHS:
        return image
    return cv2.normalize(image.astype(np.float64), None, 0, MAX_LEVEL,
                         cv2.NORM_MINMAX).astype(np.uint8)


def amplify(spread: np.ndarray) -> np.ndarray:
    """Scale so the largest difference is fully white and any difference is visible."""
    peak = int(spread.max())
    if peak == 0:
        return np.zeros(spread.shape, np.uint8)
    return (spread.astype(np.float64) * MAX_LEVEL / peak).round().astype(np.uint8)
