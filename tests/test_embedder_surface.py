"""The hooks and helpers that editors and other embedders build on."""
from __future__ import annotations

import numpy as np

from pixlang.commands import registry as default_registry
from pixlang.commands.registry import CommandRegistry
from pixlang.display import clip, short_repr
from pixlang.executor import Executor
from pixlang.parser import parse


def test_registry_copy_is_independent_and_keeps_bookkeeping():
    reg = CommandRegistry()
    with reg.origin("loader-a"):
        reg.register("ONE", source="plugin_a")(lambda image: image)
    reg.register("ONE", source="plugin_b", allow_override=True)(lambda image: image)

    clone = reg.copy()
    assert clone.list_commands() == reg.list_commands()
    assert clone.get_info("ONE").source == "plugin_b"
    assert clone.get_info("ONE").shadowed.origin == "loader-a"

    clone.register("TWO", source="plugin_c")(lambda image: image)
    clone.get_info("ONE").category = "Changed"
    clone.unregister_source("plugin_b")
    assert "TWO" not in reg
    assert reg.get_info("ONE").source == "plugin_b"
    assert reg.get_info("ONE").category != "Changed"
    assert clone.get_info("ONE").source == "plugin_a"


def test_default_registry_copy_has_every_command():
    assert default_registry.copy().list_commands() == default_registry.list_commands()


class _Probe(Executor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.depths = []
        self.names = []

    def on_statement(self, stmt):
        self.depths.append(self.call_depth)
        self.names.append([f.name for f in self.frames])


def test_call_depth_and_frames_follow_function_calls():
    src = "FUNC f()\n  SET a 1\nENDFUNC\nSET b f()\n"
    ex = _Probe(registry=default_registry)
    ex.run(parse(src))
    assert max(ex.depths) == 2
    assert ex.names[0] == ["<main>"]
    assert any(len(n) == 2 for n in ex.names)


def test_frames_is_a_snapshot():
    ex = Executor(registry=default_registry)
    ex.run(parse("SET a 1\n"))
    assert isinstance(ex.frames, tuple)


def test_short_repr_and_clip():
    assert short_repr(np.zeros((2, 3), np.uint8)) == "<buffer 2×3 u8>"
    assert short_repr({"_image": np.zeros((1, 1), np.float32)}).startswith("<buffer 1×1")
    assert short_repr(True) == "true"
    assert short_repr(338.99999999999994) == "339"
    assert clip("abcdef", 4) == "abc…"
    assert clip("abc", 4) == "abc"
