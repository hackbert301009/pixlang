"""HEATMAP, DRAW_TEXT, CHECKPOINT and OVERLAY."""
import numpy as np
import pytest
from helpers import bgr, gray

from pixlang.commands.builtin import register_all
from pixlang.commands.image import unwrap, wrap
from pixlang.commands.registry import CommandRegistry


@pytest.fixture
def fresh_registry():
    """A fresh registry with all builtins loaded."""
    r = CommandRegistry()
    register_all(r)
    return r


class TestHeatmap:

    def test_heatmap_returns_bgr(self, fresh_registry):
        fn = fresh_registry.get("HEATMAP")
        result = fn(gray(120, 160), "inferno")
        img, _ = unwrap(result)
        assert len(img.shape) == 3  # BGR output
        assert img.shape[2] == 3

    def test_heatmap_on_bgr_input(self, fresh_registry):
        """HEATMAP should accept a colour image (converts to gray internally)."""
        fn = fresh_registry.get("HEATMAP")
        result = fn(bgr(120, 160))
        img, _ = unwrap(result)
        assert len(img.shape) == 3

    def test_heatmap_all_colormaps(self, fresh_registry):
        fn = fresh_registry.get("HEATMAP")
        for cmap in ["jet", "inferno", "plasma", "hot", "cool", "rainbow", "viridis", "bone"]:
            result = fn(gray(120, 160), cmap)
            img, _ = unwrap(result)
            assert img.shape[2] == 3, f"Failed for colormap: {cmap}"

    def test_heatmap_invalid_colormap(self, fresh_registry):
        fn = fresh_registry.get("HEATMAP")
        with pytest.raises(ValueError, match="Unknown colormap"):
            fn(gray(120, 160), "neon_rainbow_unicorn")

    def test_heatmap_preserves_metadata(self, fresh_registry):
        """Upstream metadata (e.g. contours) must survive HEATMAP."""
        wrapped = wrap(gray(120, 160))
        wrapped["contours"] = ["fake_contour"]
        fn = fresh_registry.get("HEATMAP")
        result = fn(wrapped)
        _, meta = unwrap(result)
        assert "contours" in meta

    def test_heatmap_no_image_raises(self, fresh_registry):
        with pytest.raises(RuntimeError, match="HEATMAP"):
            fresh_registry.get("HEATMAP")(None)


class TestDrawText:

    def test_draw_text_returns_bgr(self, fresh_registry):
        fn = fresh_registry.get("DRAW_TEXT")
        result = fn(bgr(120, 160), "Hello", 10, 30)
        img, _ = unwrap(result)
        assert img.shape[2] == 3

    def test_draw_text_on_gray_converts(self, fresh_registry):
        """DRAW_TEXT on a grayscale image should auto-convert to BGR."""
        fn = fresh_registry.get("DRAW_TEXT")
        result = fn(gray(120, 160), "test")
        img, _ = unwrap(result)
        assert len(img.shape) == 3

    def test_draw_text_custom_color(self, fresh_registry):
        fn = fresh_registry.get("DRAW_TEXT")
        # Red text (R=255 G=0 B=0) at large scale — pixel values should change
        canvas = np.zeros((100, 200, 3), dtype=np.uint8)
        result = fn(canvas, "X", 10, 50, 2.0, 255, 0, 0)
        img, _ = unwrap(result)
        # At least one pixel should be non-zero (text was drawn)
        assert img.max() > 0

    def test_draw_text_all_fonts(self, fresh_registry):
        fn = fresh_registry.get("DRAW_TEXT")
        for font in ["simplex", "plain", "duplex", "complex", "triplex", "small", "script"]:
            result = fn(bgr(120, 160), "A", 10, 30, 1.0, 255, 255, 255, 2, font)
            img, _ = unwrap(result)
            assert img is not None

    def test_draw_text_invalid_font(self, fresh_registry):
        fn = fresh_registry.get("DRAW_TEXT")
        with pytest.raises(ValueError, match="Unknown font"):
            fn(bgr(120, 160), "oops", 10, 30, 1.0, 255, 255, 255, 2, "comic_sans")

    def test_draw_text_preserves_shape(self, fresh_registry):
        fn = fresh_registry.get("DRAW_TEXT")
        img_in = bgr(200, 300)
        result = fn(img_in, "label", 10, 30)
        img_out, _ = unwrap(result)
        assert img_out.shape[:2] == (200, 300)

    def test_draw_text_no_image_raises(self, fresh_registry):
        with pytest.raises(RuntimeError):
            fresh_registry.get("DRAW_TEXT")(None, "hi")


class TestCheckpointOverlay:

    def _make_ctx(self):
        return {"checkpoints": {}}

    def test_checkpoint_stores_image(self, fresh_registry):
        ctx = self._make_ctx()
        fn = fresh_registry.get("CHECKPOINT")
        img = bgr(120, 160)
        fn(img, "snap", _ctx=ctx)
        assert "snap" in ctx["checkpoints"]
        saved, _ = ctx["checkpoints"]["snap"]
        assert saved.shape == img.shape

    def test_checkpoint_default_name(self, fresh_registry):
        ctx = self._make_ctx()
        fn = fresh_registry.get("CHECKPOINT")
        fn(bgr(120, 160), _ctx=ctx)  # uses "default"
        assert "default" in ctx["checkpoints"]

    def test_checkpoint_does_not_mutate_image(self, fresh_registry):
        """CHECKPOINT is a passthrough — it returns the image unchanged."""
        ctx = self._make_ctx()
        fn = fresh_registry.get("CHECKPOINT")
        original = bgr(120, 160)
        result = fn(original, "s", _ctx=ctx)
        assert result is original  # same object returned

    def test_checkpoint_stores_copy(self, fresh_registry):
        """Stored image must be a copy, not a reference."""
        ctx = self._make_ctx()
        fn = fresh_registry.get("CHECKPOINT")
        img = bgr(120, 160)
        fn(img, "s", _ctx=ctx)
        saved_before = ctx["checkpoints"]["s"][0].copy()
        img[:] = 0  # mutate original
        np.testing.assert_array_equal(ctx["checkpoints"]["s"][0], saved_before)

    def test_overlay_blends(self, fresh_registry):
        ctx = self._make_ctx()
        cp_fn = fresh_registry.get("CHECKPOINT")
        ov_fn = fresh_registry.get("OVERLAY")

        white = np.full((50, 50, 3), 255, dtype=np.uint8)
        black = np.zeros((50, 50, 3), dtype=np.uint8)

        cp_fn(white, "snap", _ctx=ctx)
        result = ov_fn(black, "snap", 0.5, _ctx=ctx)
        img, _ = unwrap(result)
        # 50% blend of 255 and 0 → ~127 (allow rounding)
        assert 100 < img.mean() < 160

    def test_overlay_alpha_extremes(self, fresh_registry):
        ctx = self._make_ctx()
        cp_fn = fresh_registry.get("CHECKPOINT")
        ov_fn = fresh_registry.get("OVERLAY")

        red   = np.zeros((40, 40, 3), dtype=np.uint8); red[:, :, 2] = 255
        blue  = np.zeros((40, 40, 3), dtype=np.uint8); blue[:, :, 0] = 255

        cp_fn(red, "r", _ctx=ctx)
        # alpha=1.0 → result should be all red
        result = ov_fn(blue, "r", 1.0, _ctx=ctx)
        img, _ = unwrap(result)
        assert img[:, :, 2].mean() > 200  # red channel dominant

    def test_overlay_missing_checkpoint(self, fresh_registry):
        ctx = self._make_ctx()
        fn = fresh_registry.get("OVERLAY")
        with pytest.raises(RuntimeError, match="No checkpoint named"):
            fn(bgr(120, 160), "ghost", 0.5, _ctx=ctx)

    def test_overlay_resizes_mismatched_checkpoint(self, fresh_registry):
        """OVERLAY should resize the checkpoint to match the current image."""
        ctx = self._make_ctx()
        cp_fn = fresh_registry.get("CHECKPOINT")
        ov_fn = fresh_registry.get("OVERLAY")

        cp_fn(bgr(100, 100), "big", _ctx=ctx)
        result = ov_fn(bgr(50, 60), "big", 0.5, _ctx=ctx)
        img, _ = unwrap(result)
        assert img.shape[:2] == (50, 60)

    def test_checkpoint_no_ctx_raises(self, fresh_registry):
        with pytest.raises(RuntimeError, match="context"):
            fresh_registry.get("CHECKPOINT")(bgr(120, 160), "s", _ctx=None)

    def test_overlay_no_ctx_raises(self, fresh_registry):
        with pytest.raises(RuntimeError, match="context"):
            fresh_registry.get("OVERLAY")(bgr(120, 160), "s", 0.5, _ctx=None)
