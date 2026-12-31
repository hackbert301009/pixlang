"""LOAD_GLOB, SAVE_EACH and the batch runner."""
import cv2
import numpy as np
import pytest
from helpers import bgr, pxl_path

from pixlang.batch import register_batch_commands
from pixlang.commands.builtin import register_all
from pixlang.commands.registry import CommandRegistry
from pixlang.parser import parse


@pytest.fixture
def reg():
    r = CommandRegistry()
    register_all(r)
    register_batch_commands(r)
    return r


class TestBatch:

    def _make_images(self, tmp_path, n=3):
        paths = []
        for i in range(n):
            p = tmp_path / f"img_{i:02d}.jpg"
            cv2.imwrite(str(p), bgr(40, 60, seed=i))
            paths.append(p)
        return paths

    def test_load_glob_populates_context(self, tmp_path, reg):
        self._make_images(tmp_path, 3)
        fn  = reg.get("LOAD_GLOB")
        ctx = {"batch_files": [], "batch_index": 0, "batch_current": None,
               "vars": {}, "pipeline_dir": tmp_path}
        result = fn(None, "*.jpg", _ctx=ctx)
        assert len(ctx["batch_files"]) == 3
        assert result is not None  # first image loaded

    def test_load_glob_no_match_raises(self, tmp_path, reg):
        fn  = reg.get("LOAD_GLOB")
        ctx = {"vars": {}, "pipeline_dir": tmp_path}
        with pytest.raises(FileNotFoundError, match="No files matched"):
            fn(None, "*.tiff", _ctx=ctx)

    def test_load_glob_no_ctx_raises(self, reg):
        with pytest.raises(RuntimeError):
            reg.get("LOAD_GLOB")(None, "*.jpg", _ctx=None)

    def test_save_each_creates_file(self, tmp_path, reg):
        img = bgr(40, 60)
        ctx = {
            "batch_current": tmp_path / "source.jpg",
            "batch_index":   0,
            "vars": {"name": "source", "stem": "source", "ext": ".jpg",
                     "index": 0, "index1": 1, "dir": str(tmp_path)},
            "verbose": False,
        }
        out_dir = tmp_path / "out"
        fn = reg.get("SAVE_EACH")
        fn(img, str(out_dir / "{stem}_done.png"), _ctx=ctx)
        assert (out_dir / "source_done.png").exists()

    def test_save_each_auto_mkdir(self, tmp_path, reg):
        """SAVE_EACH must create the output directory if it doesn't exist."""
        img = bgr(80, 100)
        ctx = {
            "batch_current": tmp_path / "x.jpg",
            "batch_index":   0,
            "vars": {"name": "x", "stem": "x", "ext": ".jpg",
                     "index": 0, "index1": 1, "dir": str(tmp_path)},
            "verbose": False,
        }
        deep = tmp_path / "a" / "b" / "c"
        fn = reg.get("SAVE_EACH")
        fn(img, str(deep / "result.png"), _ctx=ctx)
        assert (deep / "result.png").exists()

    def test_save_each_index_template(self, tmp_path, reg):
        img = bgr(80, 100)
        ctx = {
            "batch_current": tmp_path / "img.jpg",
            "batch_index":   4,
            "vars": {"name": "img", "stem": "img", "ext": ".jpg",
                     "index": 4, "index1": 5, "dir": str(tmp_path)},
            "verbose": False,
        }
        fn = reg.get("SAVE_EACH")
        fn(img, str(tmp_path / "out_{index1}.png"), _ctx=ctx)
        assert (tmp_path / "out_5.png").exists()

    def test_batch_runner_single_file(self, tmp_path, reg, monkeypatch):
        from pixlang.batch.engine import BatchRunner
        monkeypatch.chdir(tmp_path)   # SAVE_EACH paths are relative to the CWD
        img_path = tmp_path / "img.jpg"
        cv2.imwrite(str(img_path), np.zeros((40, 60, 3), dtype=np.uint8))
        out_dir = tmp_path / "out"

        pxl = tmp_path / "pipe.pxl"
        pxl.write_text(
            'LOAD_GLOB "*.jpg"\n'
            'GRAYSCALE\n'
            'SAVE_EACH "out/{stem}.png"\n'
        )
        pipeline = parse(pxl.read_text(encoding="utf-8"))
        runner   = BatchRunner(pipeline, reg, pipeline_path=pxl)
        results  = runner.run()
        assert results["ok"]    == 1
        assert results["total"] == 1
        assert results["failed"] == 0

    def test_batch_runner_multiple_files(self, tmp_path, reg, monkeypatch):
        from pixlang.batch.engine import BatchRunner
        monkeypatch.chdir(tmp_path)   # SAVE_EACH paths are relative to the CWD
        self._make_images(tmp_path, 3)
        out_dir = tmp_path / "out"

        pxl = tmp_path / "pipe.pxl"
        pxl.write_text('LOAD_GLOB "*.jpg"\nGRAYSCALE\nSAVE_EACH "out/{stem}.png"\n')
        pipeline = parse(pxl.read_text(encoding="utf-8"))
        runner   = BatchRunner(pipeline, reg, pipeline_path=pxl)
        results  = runner.run()
        assert results["total"] == 3
        assert results["ok"]    == 3
        assert results["failed"] == 0
        # Each file must be processed (not the first file three times)
        outs = []
        for i in range(3):
            out = out_dir / f"img_{i:02d}.png"
            assert out.exists(), out
            src = cv2.cvtColor(cv2.imread(str(tmp_path / f"img_{i:02d}.jpg")),
                               cv2.COLOR_BGR2GRAY)
            got = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(got, src)
            outs.append(got)
        assert not np.array_equal(outs[0], outs[1])

    def test_plain_pipeline_batch_runner_single_run(self, tmp_path, reg):
        """BatchRunner on a pipeline without LOAD_GLOB falls back to single run."""
        from pixlang.batch.engine import BatchRunner
        img = tmp_path / "i.jpg"
        cv2.imwrite(str(img), np.zeros((30, 30, 3), dtype=np.uint8))
        pxl = tmp_path / "p.pxl"
        pxl.write_text(f'LOAD "{pxl_path(img)}"\nGRAYSCALE\nSAVE "{pxl_path(tmp_path)}/o.png"\n')
        pipeline = parse(pxl.read_text(encoding="utf-8"))
        runner   = BatchRunner(pipeline, reg, pipeline_path=pxl)
        results  = runner.run()
        assert results["total"] == 1
        assert results["ok"]    == 1


def test_save_each_without_a_batch_file_is_an_error(tmp_path, reg, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ctx = {"vars": {}, "verbose": False}
    with pytest.raises(RuntimeError, match=r"SAVE_EACH.*LOAD_GLOB.*SAVE"):
        reg.get("SAVE_EACH")(bgr(10, 10), "out/{stem}.png", _ctx=ctx)
    assert not (tmp_path / "out").exists()
