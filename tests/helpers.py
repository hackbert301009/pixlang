"""Builders and invokers shared by the command tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from pixlang.commands import registry
from pixlang.commands.builtin import _unwrap

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = (REPO_ROOT / "examples" / "sample.jpg").as_posix()


def bgr(h: int, w: int, seed: int = 0) -> np.ndarray:
    """Seeded random 3-channel uint8 image; the size is always explicit."""
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def gray(h: int, w: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (h, w), dtype=np.uint8)


def bgra(h: int, w: int, seed: int = 0, alpha: int = 77) -> np.ndarray:
    return np.dstack([bgr(h, w, seed), np.full((h, w), alpha, np.uint8)])


def run_command(name, image, *args, ctx=None):
    """Invoke one registered command the way the executor does."""
    return registry.invoke(name, image, list(args),
                           ctx if ctx is not None else {"checkpoints": {}, "vars": {}})


def arr(result) -> np.ndarray:
    """The pixel array of a command result, whether or not it carries metadata."""
    return _unwrap(result)[0]
