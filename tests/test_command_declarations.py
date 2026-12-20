"""Commands declare the variables and buffers they write, and the declarations stay true."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from pixlang.commands import registry
from pixlang.commands.registry import CommandRegistry

LANGUAGE_DOC = Path(__file__).resolve().parent.parent / "docs" / "LANGUAGE.md"
DOCUMENTED_IN_LANGUAGE = {"BLOBS", "SORT_BLOBS", "DETECTIONS_TO_VARS", "CLASSIFY_TO_VARS"}


class Recorder(dict):
    """A dict that remembers which keys were written or removed after seeding."""

    def __init__(self, seed=None):
        super().__init__(seed or {})
        self.written = set()

    def __setitem__(self, key, value):
        self.written.add(key)
        super().__setitem__(key, value)

    def update(self, *args, **kwargs):
        for key in dict(*args, **kwargs):
            self.written.add(key)
        super().update(*args, **kwargs)

    def pop(self, key, *default):
        self.written.add(key)
        return super().pop(key, *default)

    def setdefault(self, key, default=None):
        if key not in self:
            self.written.add(key)
        return super().setdefault(key, default)


def mask():
    img = np.zeros((60, 80), np.uint8)
    img[10:30, 10:30] = 255
    img[35:55, 40:70] = 255
    return img


def bar():
    img = np.full((40, 120), 30, np.uint8)
    img[:, 40:90] = 220
    return img


def template_case(tmp_path):
    rng = np.random.default_rng(0)
    scene = rng.integers(0, 255, (60, 80), dtype=np.uint8)
    path = tmp_path / "tpl.png"
    cv2.imwrite(str(path), scene[20:40, 30:50])
    return scene, [str(path)], {}, {}


def detected():
    found = {"class_id": 0, "label": "person", "confidence": 0.9, "bbox": [3, 4, 5, 6]}
    return {"_image": bar(), "detections": [found]}


def classified():
    top = [{"class_id": 2, "label": "blue", "confidence": 0.7},
           {"class_id": 0, "label": "red", "confidence": 0.2}]
    return {"_image": bar(), "classification": top}


SCALE = {"mm_per_px": 0.05}

# command -> (image, args, seeded variables, seeded buffers)
CASES = {
    "STATS": lambda tmp: (bar(), ["img"], {}, {}),
    "CHECKPOINT": lambda tmp: (bar(), ["snap"], {}, {}),
    "COMPARE": lambda tmp: (bar(), ["ref"], {}, {"ref": (bar(), {})}),
    "BLOBS": lambda tmp: (mask(), [], SCALE, {}),
    "CALIBRATE": lambda tmp: (bar(), [0.05], {}, {}),
    "CALIBRATE_FROM": lambda tmp: (bar(), [0, 0, 100, 0, 5], {}, {}),
    "CALIPER": lambda tmp: (bar(), [10, 5, 100, 20], SCALE, {}),
    "LINE_PROFILE": lambda tmp: (bar(), [0, 5, 100, 5], {}, {}),
    "FIT_RECT": lambda tmp: (mask(), [], {}, {}),
    "FIT_CIRCLE": lambda tmp: (mask(), [], {}, {}),
    "FIND_TEMPLATE": template_case,
    "DETECTIONS_TO_VARS": lambda tmp: (detected(), [], {}, {}),
    "CLASSIFY_TO_VARS": lambda tmp: (classified(), [], {}, {}),
}


def run(name, tmp_path):
    image, args, seed_vars, seed_buffers = CASES[name](tmp_path)
    ctx = {"vars": Recorder(seed_vars), "checkpoints": Recorder(seed_buffers)}
    registry.invoke(name, image, args, ctx)
    return args, ctx


def declaring():
    return [i for i in registry.list_info() if i.defines or i.buffers]


def test_declaring_commands_are_the_ones_with_a_case():
    assert sorted(i.name for i in declaring()) == sorted(set(CASES) | {"SORT_BLOBS"})


@pytest.mark.parametrize("name", sorted(CASES))
def test_declaration_matches_what_the_command_writes(name, tmp_path):
    args, ctx = run(name, tmp_path)
    variables, buffers = registry.get_info(name).written_names(args)
    assert ctx["vars"].written == set(variables)
    assert ctx["checkpoints"].written == set(buffers)


def test_sort_blobs_declaration_matches_what_it_writes():
    ctx = {"vars": Recorder(), "checkpoints": Recorder()}
    image = registry.invoke("BLOBS", mask(), [], ctx)
    ctx["vars"].written.clear()
    ctx["checkpoints"].written.clear()
    registry.invoke("SORT_BLOBS", image, ["x"], ctx)
    variables, buffers = registry.get_info("SORT_BLOBS").written_names(["x"])
    assert ctx["vars"].written == set(variables)
    assert ctx["checkpoints"].written == set(buffers)


def test_unwritten_commands_declare_nothing():
    assert registry.get_info("BLUR").written_names(["3"]) == ([], [])


def test_prefix_placeholder_takes_the_argument_or_its_default():
    stats = registry.get_info("STATS")
    assert "cam_mean" in stats.written_names(["cam"])[0]
    assert "stats_mean" in stats.written_names([])[0]


def test_unresolvable_placeholder_stays_a_template():
    variables, _ = registry.get_info("STATS").written_names([None])
    assert "{prefix}_mean" in variables


def test_a_value_that_is_not_a_name_stays_a_template():
    variables, _ = registry.get_info("STATS").written_names(["a b"])
    assert "{prefix}_mean" in variables


@pytest.mark.parametrize("info", declaring(), ids=lambda i: i.name)
def test_declared_names_appear_in_the_command_docstring(info):
    doc = info.fn.__doc__
    for name in (*info.defines, *info.buffers):
        literal = name.replace("{prefix}", "").replace("{name}", "")
        assert literal in doc, f"{info.name} declares {name!r} but its docstring never says so"


def test_declared_names_appear_in_the_language_reference():
    text = LANGUAGE_DOC.read_text(encoding="utf-8")
    for info in declaring():
        if info.category != "Metrology" and info.name not in DOCUMENTED_IN_LANGUAGE:
            continue
        for name in (*info.defines, *info.buffers):
            assert f"`{name}`" in text, f"docs/LANGUAGE.md never mentions {name!r} ({info.name})"


class TestValidation:
    def test_unknown_placeholder_is_refused(self):
        r = CommandRegistry()
        with pytest.raises(ValueError, match="no parameter 'prefx'"):
            @r.register("X", defines=("{prefx}_n",))
            def x(image, prefix: str = "a"):
                return image

    def test_name_that_is_not_an_identifier_is_refused(self):
        r = CommandRegistry()
        with pytest.raises(ValueError, match="not a valid name"):
            @r.register("X", buffers=("my buffer",))
            def x(image):
                return image

    def test_a_bare_string_is_refused(self):
        r = CommandRegistry()
        with pytest.raises(ValueError, match="sequence of names"):
            @r.register("X", defines="found")
            def x(image):
                return image

    def test_declarations_are_exposed_on_the_info(self):
        r = CommandRegistry()

        @r.register("X", defines=("{tag}_n", "total"), buffers=("{tag}",))
        def x(image, tag: str):
            return image

        info = r.get_info("X")
        assert info.defines == ("{tag}_n", "total")
        assert info.buffers == ("{tag}",)
        assert info.written_names(["a"]) == (["a_n", "total"], ["a"])
