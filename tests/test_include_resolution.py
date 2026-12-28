"""INCLUDE cycles and include-relative resolution."""
import numpy as np
import pytest
from helpers import pxl_path

from pixlang.commands import registry as default_registry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse


def run(src, reg=None, path=None, **kw):
    ex = Executor(registry=reg or default_registry, pipeline_path=path, **kw)
    ex.run(parse(src, filename=str(path) if path else None))
    return ex


@pytest.fixture
def img_file(tmp_path):
    import cv2
    p = tmp_path / "img.png"
    cv2.imwrite(str(p), np.full((40, 60, 3), 100, dtype=np.uint8))
    return p


class TestIncludeResolution:

    def test_include_cycle_detected(self, tmp_path, img_file):
        (tmp_path / "a.pxl").write_text('INCLUDE "b.pxl"\n')
        (tmp_path / "b.pxl").write_text('INCLUDE "a.pxl"\n')
        main = tmp_path / "a.pxl"
        with pytest.raises(PixRuntimeError, match=r"a\.pxl → b\.pxl → a\.pxl"):
            run(main.read_text(encoding="utf-8"), path=main)

    def test_include_self_cycle(self, tmp_path):
        main = tmp_path / "self.pxl"
        main.write_text('INCLUDE "self.pxl"\n')
        with pytest.raises(PixRuntimeError, match="cycle"):
            run(main.read_text(encoding="utf-8"), path=main)

    def test_nested_include_relative_to_including_file(self, tmp_path, img_file):
        calls = []
        from pixlang.commands.builtin import register_all
        from pixlang.commands.registry import CommandRegistry
        reg = CommandRegistry()
        register_all(reg)

        @reg.register("LEAF_V5", source="test")
        def _leaf(image):
            calls.append(1)
            return image

        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "middle.pxl").write_text('INCLUDE "leaf.pxl"\n')
        (sub / "leaf.pxl").write_text("LEAF_V5\n")
        # a decoy leaf.pxl next to the root must NOT be picked up
        (tmp_path / "leaf.pxl").write_text("GRAYSCALE\n")
        main = tmp_path / "main.pxl"
        main.write_text(f'LOAD "{pxl_path(img_file)}"\nINCLUDE "sub/middle.pxl"\n')
        run(main.read_text(encoding="utf-8"), reg=reg, path=main)
        assert calls == [1]

    def test_include_without_cycle_twice_ok(self, tmp_path, img_file):
        (tmp_path / "step.pxl").write_text("SET n $n + 1\n")
        main = tmp_path / "main.pxl"
        main.write_text('SET n 0\nINCLUDE "step.pxl"\nINCLUDE "step.pxl"\n')
        ex = run(main.read_text(encoding="utf-8"), path=main)
        assert ex.context["vars"]["n"] == 2
