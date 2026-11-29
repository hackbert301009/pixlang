"""Shared set-up for the inspection test-runner tests: the generated bar dataset and its pipeline."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BAR_PIPELINE = ROOT / "examples" / "v05" / "dataset" / "check_bar.pxl"

LENIENT_PIPELINE = """LOAD $input
BLUR 3
THRESHOLD_OTSU
BLOBS 200
ASSERT $blobs_n == 1 "expected one part, found $blobs_n"
MEASURE width_px (blobs[0, 2]) px
CHECK 40 <= $width_px <= 90 "width $width_px px is out of tolerance"
"""


def _generator():
    spec = importlib.util.spec_from_file_location(
        "make_test_dataset", ROOT / "scripts" / "make_test_dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_bars(dest: Path, **options) -> Path:
    return _generator().generate_dataset(dest, **options)


def write_pipeline(folder: Path, source: str, name: str = "inspect.pxl") -> Path:
    path = folder / name
    path.write_text(source)
    return path
