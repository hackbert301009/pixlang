"""Watcher: run_once and change detection."""
import os

import pytest
from helpers import pxl_path

from pixlang.commands.builtin import register_all
from pixlang.commands.registry import CommandRegistry


@pytest.fixture
def reg():
    r = CommandRegistry()
    register_all(r)
    return r


class TestWatcher:

    def test_run_once_success(self, tmp_path, reg):
        from pixlang.watcher import Watcher

        img_path = tmp_path / "img.jpg"
        import cv2
        import numpy as np
        cv2.imwrite(str(img_path), np.zeros((50, 50, 3), dtype=np.uint8))

        pxl = tmp_path / "pipe.pxl"
        pxl.write_text(
            f'LOAD "{pxl_path(img_path)}"\n'
            f'GRAYSCALE\n'
            f'SAVE "{pxl_path(tmp_path / "out.png")}"\n'
        )
        w = Watcher(pxl, reg, verbose=False, lint=True)
        assert w.run_once() is True

    def test_run_once_lint_error_prevents_run(self, tmp_path, reg):
        from pixlang.watcher import Watcher

        pxl = tmp_path / "bad.pxl"
        pxl.write_text("GRAYSCALE\n")  # PX001: no LOAD → lint ERROR

        executed = []
        @reg.register("GRAYSCALE", source="test", allow_override=True)
        def _gs(image):
            executed.append(True)
            return image

        w = Watcher(pxl, reg, verbose=False, lint=True)
        result = w.run_once()
        assert result is False
        assert not executed, "Command should not run when linter returns errors"

    def test_run_once_syntax_error(self, tmp_path, reg):
        from pixlang.watcher import Watcher

        pxl = tmp_path / "syntax.pxl"
        pxl.write_text("@@@invalid@@@\n")

        w = Watcher(pxl, reg, lint=False)
        assert w.run_once() is False

    def test_run_once_missing_file(self, tmp_path, reg):
        from pixlang.watcher import Watcher

        w = Watcher(tmp_path / "ghost.pxl", reg, lint=False)
        assert w.run_once() is False

    def test_change_detection(self, tmp_path, reg):
        import cv2
        import numpy as np

        from pixlang.watcher import Watcher

        img_path = tmp_path / "img.jpg"
        cv2.imwrite(str(img_path), np.zeros((20, 20, 3), dtype=np.uint8))

        pxl = tmp_path / "watch.pxl"
        pxl.write_text(f'LOAD "{pxl_path(img_path)}"\nSAVE "{pxl_path(tmp_path)}/o.png"\n')

        w = Watcher(pxl, reg, lint=False)
        w.run_once()                        # first run, snapshots mtime

        assert not w._changed()             # no change yet

        pxl.write_text(f'LOAD "{pxl_path(img_path)}"\nGRAYSCALE\nSAVE "{pxl_path(tmp_path)}/o.png"\n')
        os.utime(pxl, None)                 # force mtime bump

        assert w._changed()                 # now changed

    def test_increments_run_count(self, tmp_path, reg):
        import cv2
        import numpy as np

        from pixlang.watcher import Watcher

        img = tmp_path / "i.jpg"
        cv2.imwrite(str(img), np.zeros((20,20,3), dtype=np.uint8))
        pxl = tmp_path / "p.pxl"
        pxl.write_text(f'LOAD "{pxl_path(img)}"\nSAVE "{pxl_path(tmp_path)}/o.png"\n')

        w = Watcher(pxl, reg, lint=False)
        w.run_once()
        w.run_once()
        assert w._run_count == 2
