#!/usr/bin/env python3
"""Generate a labelled dataset of synthetic bars for `pixlang test`.

    python scripts/make_test_dataset.py parts            # parts/pass, parts/fail
    pixlang test examples/v05/dataset/check_bar.pxl --dataset parts

Good bars are about 60 px wide, bad ones too narrow or too wide. The noise is
seeded, so the same call always writes the same files.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

HEIGHT, WIDTH = 120, 160
BACKGROUND = 40
BAR_LEVEL = 200
NOISE_SIGMA = 3.0
BAR_TOP, BAR_BOTTOM = 20, 100
GOOD_WIDTHS = (59, 60, 60, 61, 60)
BAD_WIDTHS = (48, 52, 68, 72)


def bar_image(bar_width: int, rng: np.random.Generator) -> np.ndarray:
    image = np.full((HEIGHT, WIDTH), BACKGROUND, np.float64)
    left = (WIDTH - bar_width) // 2
    image[BAR_TOP:BAR_BOTTOM, left:left + bar_width] = BAR_LEVEL
    image += rng.normal(0, NOISE_SIGMA, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def generate_dataset(dest: Path, seed: int = 0, good: Sequence[int] = GOOD_WIDTHS,
                     bad: Sequence[int] = BAD_WIDTHS) -> Path:
    rng = np.random.default_rng(seed)
    for group, widths in (("pass", good), ("fail", bad)):
        folder = Path(dest) / group
        folder.mkdir(parents=True, exist_ok=True)
        for index, width in enumerate(widths):
            cv2.imwrite(str(folder / f"bar_{index:02d}_w{width}.png"), bar_image(width, rng))
    return Path(dest)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dest", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    print(f"wrote {generate_dataset(args.dest, args.seed)}")


if __name__ == "__main__":
    main()
