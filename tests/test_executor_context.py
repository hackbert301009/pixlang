"""Context injection into commands that take _ctx."""
from pathlib import Path

from pixlang.executor import Executor
from pixlang.parser import parse


class TestExecutorContext:

    def test_executor_injects_ctx_to_checkpoint(self):
        """CHECKPOINT in a pipeline should have access to executor context."""
        from pixlang.commands import registry
        pipeline = parse('\n'.join([
            'LOAD "examples/sample.jpg"',
            'GRAYSCALE',
            'CHECKPOINT "before_thresh"',
            'THRESHOLD_OTSU',
            'OVERLAY "before_thresh" 0.4',
            'SAVE "examples/overlay_test.png"',
        ]))
        executor = Executor(registry=registry, verbose=False)
        executor.run(pipeline)

        out = Path("examples/overlay_test.png")
        assert out.exists()
        out.unlink()

    def test_heatmap_end_to_end(self):
        """HEATMAP pipeline runs fully and produces a file."""
        from pixlang.commands import registry
        pipeline = parse('\n'.join([
            'LOAD "examples/sample.jpg"',
            'GRAYSCALE',
            'HEATMAP "inferno"',
            'DRAW_TEXT "HEAT MAP" 10 30 1.0 255 255 255',
            'SAVE "examples/heatmap_test.png"',
        ]))
        executor = Executor(registry=registry, verbose=False)
        executor.run(pipeline)

        out = Path("examples/heatmap_test.png")
        assert out.exists()
        out.unlink()
