"""The example pipelines keep parsing to the same syntax tree after language additions."""
import dataclasses
import hashlib
from pathlib import Path

import pytest

from pixlang.parser import parse

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = sorted(p for p in ROOT.joinpath("examples").rglob("*.pxl")
                  if p.name != "fixture.pxl")

# Node fields added after these digests were recorded; empty for the old syntax
ADDED_FIELDS = frozenset({"named", "name_locs", "defaults", "angle"})

DIGESTS = {
    "examples/batch_process.pxl": "ebaaef166746f72e",
    "examples/blend_modes.pxl": "71f24d8b1f9c7b7d",
    "examples/composite_overlay.pxl": "2c8f95096967ff24",
    "examples/control_flow.pxl": "c5037367f44c417f",
    "examples/document_preprocess.pxl": "3c56b378b5cece72",
    "examples/edge_detection.pxl": "64e9fb74ac881bf4",
    "examples/heatmap_annotation.pxl": "090f7b3f33782e68",
    "examples/include_demo.pxl": "3893ce1dcda6d649",
    "examples/inspection.pxl": "94f0e826858c1f9f",
    "examples/pipeline.pxl": "8848e6906aa1af43",
    "examples/preprocess.pxl": "77f62971ddb939c4",
    "examples/pyramid.pxl": "0396050abe696ed7",
    "examples/roi_assert.pxl": "354dbae63c0623f1",
    "examples/v05/bitplanes_pointers.pxl": "8e2952a4202d5dc4",
    "examples/v05/count_parts.pxl": "b0d7c88800268d5d",
    "examples/v05/dataset/check_bar.pxl": "4855a18f2afb5b1b",
    "examples/v05/detect.pxl": "35bda585039a769c",
    "examples/v05/functions_modules.pxl": "6c2e6e8a79d08d4c",
    "examples/v05/lib/filters.pxl": "0fed03db1fbe85fc",
    "examples/v05/measure_width.pxl": "23e8fad8898b5245",
}


def dump(node) -> str:
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        parts = [f"{f.name}={dump(getattr(node, f.name))}"
                 for f in dataclasses.fields(node) if f.name not in ADDED_FIELDS]
        return f"{type(node).__name__}({', '.join(parts)})"
    if isinstance(node, (list, tuple)):
        return "[" + ", ".join(dump(n) for n in node) + "]"
    return repr(node)


def digest(path: Path) -> str:
    tree = parse(path.read_text(encoding="utf-8"))
    return hashlib.sha256(dump(tree).encode()).hexdigest()[:16]


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_example_parses_to_recorded_tree(path):
    assert digest(path) == DIGESTS[path.relative_to(ROOT).as_posix()]
