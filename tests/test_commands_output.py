"""RESIZE_PERCENT, HISTOGRAM_SAVE and PIPELINE_STATS."""
import pytest
from helpers import bgr, gray

from pixlang.commands.builtin import register_all, register_v03
from pixlang.commands.image import unwrap, wrap
from pixlang.commands.registry import CommandRegistry


@pytest.fixture
def reg():
    r = CommandRegistry()
    register_all(r)
    register_v03(r)
    return r


class TestOutputCommands:

    def test_resize_percent_half(self, reg):
        fn  = reg.get("RESIZE_PERCENT")
        img = bgr(200, 300)
        result = fn(img, 50.0)
        out, _ = unwrap(result)
        assert out.shape[:2] == (100, 150)

    def test_resize_percent_double(self, reg):
        fn  = reg.get("RESIZE_PERCENT")
        img = bgr(100, 100)
        result = fn(img, 200.0)
        out, _ = unwrap(result)
        assert out.shape[:2] == (200, 200)

    def test_resize_percent_preserves_meta(self, reg):
        fn = reg.get("RESIZE_PERCENT")
        w  = wrap(bgr(80, 100))
        w["contours"] = ["c1"]
        result = fn(w, 50)
        _, meta = unwrap(result)
        assert "contours" in meta

    def test_resize_percent_zero_raises(self, reg):
        fn = reg.get("RESIZE_PERCENT")
        with pytest.raises(ValueError, match="must be > 0"):
            fn(bgr(80, 100), 0)

    def test_resize_percent_negative_raises(self, reg):
        fn = reg.get("RESIZE_PERCENT")
        with pytest.raises(ValueError):
            fn(bgr(80, 100), -10)

    def test_histogram_save_creates_file(self, reg, tmp_path):
        fn   = reg.get("HISTOGRAM_SAVE")
        out  = tmp_path / "hist.png"
        fn(bgr(80, 100), str(out))
        assert out.exists()
        assert out.stat().st_size > 0

    def test_histogram_save_grayscale(self, reg, tmp_path):
        fn  = reg.get("HISTOGRAM_SAVE")
        out = tmp_path / "hist_gray.png"
        fn(gray(80, 100), str(out))
        assert out.exists()

    def test_histogram_save_passthrough(self, reg, tmp_path):
        """HISTOGRAM_SAVE should return the image unchanged."""
        fn   = reg.get("HISTOGRAM_SAVE")
        img  = bgr(50, 50)
        result = fn(img, str(tmp_path / "h.png"))
        out, _ = unwrap(result)
        assert out.shape == img.shape

    def test_pipeline_stats_no_ctx(self, reg, capsys):
        """PIPELINE_STATS without context should print a warning, not crash."""
        fn = reg.get("PIPELINE_STATS")
        fn(bgr(80, 100), _ctx=None)
        captured = capsys.readouterr()
        assert "No stats available" in captured.out

    def test_pipeline_stats_with_ctx(self, reg, capsys):
        fn  = reg.get("PIPELINE_STATS")
        ctx = {
            "stats": {
                "commands_executed": 3,
                "total_ms": 42.5,
                "command_times": {"BLUR": [5.0, 6.0], "GRAYSCALE": [30.0]},
            }
        }
        fn(bgr(80, 100), _ctx=ctx)
        out = capsys.readouterr().out
        assert "BLUR"      in out
        assert "GRAYSCALE" in out
        assert "42.5"      in out
