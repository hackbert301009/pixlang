"""INCLUDE: inline sub-pipeline, shared context, missing file."""
import cv2
import numpy as np
import pytest
from helpers import pxl_path

from pixlang.batch import register_batch_commands
from pixlang.commands.builtin import register_all
from pixlang.commands.registry import CommandRegistry
from pixlang.executor import Executor
from pixlang.parser import parse


@pytest.fixture
def reg():
    r = CommandRegistry()
    register_all(r)
    register_batch_commands(r)
    return r


class TestExecutorInclude:

    def _write_sub(self, tmp_path, content):
        sub = tmp_path / "sub.pxl"
        sub.write_text(content)
        return sub

    def test_include_runs_sub_pipeline(self, tmp_path, reg):
        """Commands in included file execute against current image."""
        executed = []

        @reg.register("PROBE_INC", source="test")
        def _probe(image):
            executed.append(True)
            return image

        sub = tmp_path / "sub.pxl"
        sub.write_text("PROBE_INC\n")

        main = tmp_path / "main.pxl"
        cv2.imwrite(str(tmp_path / "img.jpg"),
                    np.zeros((50, 50, 3), dtype=np.uint8))
        main.write_text(f'LOAD "{pxl_path(tmp_path)}/img.jpg"\nINCLUDE "sub.pxl"\n')

        ex = Executor(registry=reg, pipeline_path=main)
        ex.run(parse(main.read_text(encoding="utf-8")))
        assert executed

    def test_include_shares_context(self, tmp_path, reg):
        """Variables SET in parent pipeline are visible inside included file."""
        seen_vars = []

        @reg.register("READ_VAR", source="test")
        def _read(image, _ctx=None):
            if _ctx:
                seen_vars.append(_ctx["vars"].get("shared_val"))
            return image

        sub = tmp_path / "sub.pxl"
        sub.write_text("READ_VAR\n")

        main = tmp_path / "main.pxl"
        cv2.imwrite(str(tmp_path / "img.jpg"),
                    np.zeros((50, 50, 3), dtype=np.uint8))
        main.write_text(
            f'SET shared_val 42\nLOAD "{pxl_path(tmp_path)}/img.jpg"\nINCLUDE "sub.pxl"\n'
        )

        ex = Executor(registry=reg, pipeline_path=main)
        ex.run(parse(main.read_text(encoding="utf-8")))
        assert seen_vars == [42]

    def test_include_missing_file_raises(self, tmp_path, reg):
        main = tmp_path / "main.pxl"
        cv2.imwrite(str(tmp_path / "img.jpg"),
                    np.zeros((50, 50, 3), dtype=np.uint8))
        main.write_text(f'LOAD "{pxl_path(tmp_path)}/img.jpg"\nINCLUDE "ghost.pxl"\n')

        ex = Executor(registry=reg, pipeline_path=main)
        with pytest.raises(RuntimeError, match="File not found"):
            ex.run(parse(main.read_text(encoding="utf-8")))

    def test_include_nested_two_levels(self, tmp_path, reg):
        """INCLUDE inside an INCLUDEd file works (two levels deep)."""
        calls = []

        @reg.register("LEAF_CMD", source="test")
        def _leaf(image):
            calls.append(1)
            return image

        leaf = tmp_path / "leaf.pxl"
        leaf.write_text("LEAF_CMD\n")

        middle = tmp_path / "middle.pxl"
        middle.write_text('INCLUDE "leaf.pxl"\n')

        main = tmp_path / "main.pxl"
        cv2.imwrite(str(tmp_path / "img.jpg"),
                    np.zeros((30, 30, 3), dtype=np.uint8))
        main.write_text(f'LOAD "{pxl_path(tmp_path)}/img.jpg"\nINCLUDE "middle.pxl"\n')

        ex = Executor(registry=reg, pipeline_path=main)
        ex.run(parse(main.read_text(encoding="utf-8")))
        assert len(calls) == 1
