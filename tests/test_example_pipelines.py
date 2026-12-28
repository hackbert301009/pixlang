"""Example pipelines run end to end on a scratch copy of examples/."""
from pathlib import Path

import pytest

from pixlang.executor import Executor
from pixlang.parser import parse


class TestControlFlowExamples:

    @pytest.fixture(autouse=True)
    def _isolated_examples(self, tmp_path, monkeypatch):
        """Run example pipelines on a copy so nothing is written into the repo."""
        import shutil
        repo = Path(__file__).resolve().parent.parent
        shutil.copytree(repo / "examples", tmp_path / "examples",
                        ignore=shutil.ignore_patterns("*.png", "batch_out", "out"))
        monkeypatch.chdir(tmp_path)

    def test_control_flow_pipeline(self):
        """Full control_flow.pxl pipeline runs without error."""
        from pixlang.commands import registry
        src = Path("examples/control_flow.pxl").read_text(encoding="utf-8")
        pipeline = parse(src)
        ex = Executor(registry=registry)
        ex.run(pipeline)
        assert Path("examples/control_flow_out.png").exists()
        Path("examples/control_flow_out.png").unlink()

    def test_pyramid_pipeline(self):
        """pyramid.pxl runs and creates all three level outputs."""
        from pixlang.commands import registry
        src = Path("examples/pyramid.pxl").read_text(encoding="utf-8")
        pipeline = parse(src)
        ex = Executor(registry=registry)
        ex.run(pipeline)
        for lvl in ["L0", "L1", "L2"]:
            p = Path(f"examples/pyramid_{lvl}.png")
            assert p.exists(), f"Missing {p}"
            p.unlink()
        for f in Path("examples").glob("histogram_*.png"):
            f.unlink()


class TestRoiAssertIncludeExamples:

    @pytest.fixture(autouse=True)
    def _isolated_examples(self, tmp_path, monkeypatch):
        """Run example pipelines on a copy so nothing is written into the repo."""
        import shutil
        repo = Path(__file__).resolve().parent.parent
        shutil.copytree(repo / "examples", tmp_path / "examples",
                        ignore=shutil.ignore_patterns("*.png", "batch_out", "out"))
        monkeypatch.chdir(tmp_path)

    def test_roi_assert_pipeline(self):
        from pixlang.commands import registry
        src = Path("examples/roi_assert.pxl").read_text(encoding="utf-8")
        ex = Executor(registry=registry,
                      pipeline_path=Path("examples/roi_assert.pxl"))
        ex.run(parse(src))
        out = Path("examples/roi_assert_out.png")
        assert out.exists()
        out.unlink()

    def test_include_demo_pipeline(self):
        from pixlang.commands import registry
        src = Path("examples/include_demo.pxl").read_text(encoding="utf-8")
        ex = Executor(registry=registry,
                      pipeline_path=Path("examples/include_demo.pxl"))
        ex.run(parse(src))
        out = Path("examples/include_demo_out.png")
        assert out.exists()
        out.unlink()

    def test_blend_modes_pipeline(self):
        from pixlang.commands import registry
        src = Path("examples/blend_modes.pxl").read_text(encoding="utf-8")
        ex = Executor(registry=registry,
                      pipeline_path=Path("examples/blend_modes.pxl"))
        ex.run(parse(src))
        for f in ["blend_difference.png", "blend_screen.png", "blend_multiply.png"]:
            p = Path("examples") / f
            assert p.exists(), f"Missing {f}"
            p.unlink()
