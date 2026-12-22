"""AUTO_CROP, COMPARE and BLEND."""
import numpy as np
import pytest
from helpers import bgr

from pixlang.batch import register_batch_commands
from pixlang.commands.builtin import register_all
from pixlang.commands.image import unwrap, wrap
from pixlang.commands.registry import CommandRegistry


@pytest.fixture
def reg():
    r = CommandRegistry()
    register_all(r)
    register_batch_commands(r)
    return r


class TestAutoCrop:

    def test_auto_crop_removes_border(self, reg):
        """Content centred in a padded black canvas should be tightly cropped."""
        canvas = np.zeros((100, 100, 3), dtype=np.uint8)
        canvas[20:80, 20:80] = 200   # white-ish square in centre
        fn = reg.get("AUTO_CROP")
        result = fn(canvas, 0)
        out, _ = unwrap(result)
        # Result should be smaller than original
        assert out.shape[0] < 100
        assert out.shape[1] < 100

    def test_auto_crop_padding(self, reg):
        """Padding adds back border pixels."""
        canvas = np.zeros((100, 100, 3), dtype=np.uint8)
        canvas[30:70, 30:70] = 200
        fn  = reg.get("AUTO_CROP")
        r0  = fn(canvas, 0)
        r10 = fn(canvas, 10)
        out0, _  = unwrap(r0)
        out10, _ = unwrap(r10)
        assert out10.shape[0] > out0.shape[0]
        assert out10.shape[1] > out0.shape[1]

    def test_auto_crop_all_black_passthrough(self, reg):
        """All-black image — no content to crop — should return unchanged."""
        img = np.zeros((50, 50, 3), dtype=np.uint8)
        fn  = reg.get("AUTO_CROP")
        result = fn(img, 0)
        out, _ = unwrap(result)
        assert out.shape == img.shape

    def test_auto_crop_preserves_meta(self, reg):
        fn = reg.get("AUTO_CROP")
        w  = wrap(bgr(80, 100))
        w["contours"] = ["c"]
        result = fn(w, 5)
        _, meta = unwrap(result)
        assert "contours" in meta

    def test_auto_crop_grayscale(self, reg):
        img = np.zeros((80, 80), dtype=np.uint8)
        img[10:70, 10:70] = 200
        fn = reg.get("AUTO_CROP")
        result = fn(img, 0)
        out, _ = unwrap(result)
        assert out.shape[0] <= 60
        assert out.shape[1] <= 60


class TestCompare:

    def _make_ctx(self, checkpoint_img=None):
        ctx = {"checkpoints": {}, "vars": {}, "stats": {
            "commands_executed": 0, "total_ms": 0.0, "command_times": {}}}
        if checkpoint_img is not None:
            ctx["checkpoints"]["ref"] = (checkpoint_img, {})
        return ctx

    def test_compare_identical_high_psnr(self, reg, capsys):
        img = bgr(50, 50)
        ctx = self._make_ctx(img.copy())
        fn  = reg.get("COMPARE")
        fn(img, "ref", _ctx=ctx)
        out = capsys.readouterr().out
        # Identical images → very high PSNR
        assert "100.00" in out or "inf" in out.lower() or float(
            [l for l in out.split("\n") if "PSNR" in l][0].split(":")[1].split("dB")[0].strip()
        ) > 80

    def test_compare_stores_diff_checkpoint(self, reg, capsys):
        a = np.zeros((50, 50, 3), dtype=np.uint8)
        b = np.full((50, 50, 3), 128, dtype=np.uint8)
        ctx = self._make_ctx(b)
        fn  = reg.get("COMPARE")
        fn(a, "ref", _ctx=ctx)
        assert "diff" in ctx["checkpoints"]

    def test_compare_passthrough(self, reg, capsys):
        img = bgr(40, 40)
        ctx = self._make_ctx(img.copy())
        fn  = reg.get("COMPARE")
        result = fn(img, "ref", _ctx=ctx)
        out_img, _ = unwrap(result)
        assert out_img.shape == img.shape

    @pytest.mark.parametrize("name", ["ref", "a_much_longer_checkpoint_name_than_the_box_was_sized_for"])
    def test_compare_box_has_one_width_on_every_line(self, reg, capsys, name):
        img = bgr(40, 40)
        ctx = self._make_ctx(img.copy())
        ctx["checkpoints"][name] = (img.copy(), {})
        reg.get("COMPARE")(img, name, _ctx=ctx)
        box = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
        assert len(box) == 5
        assert len({len(line) for line in box}) == 1, box

    def test_compare_missing_checkpoint_raises(self, reg):
        ctx = {"checkpoints": {}, "vars": {}}
        fn  = reg.get("COMPARE")
        with pytest.raises(RuntimeError, match="No checkpoint"):
            fn(bgr(80, 100), "ghost", _ctx=ctx)

    def test_compare_no_ctx_raises(self, reg):
        with pytest.raises(RuntimeError):
            reg.get("COMPARE")(bgr(80, 100), "ref", _ctx=None)


class TestBlend:

    def _ctx_with(self, name, img):
        return {"checkpoints": {name: (img, {})}, "vars": {}}

    def test_blend_normal_shape(self, reg):
        a   = bgr(50, 60)
        ctx = self._ctx_with("snap", bgr(50, 60))
        fn  = reg.get("BLEND")
        result = fn(a, "snap", 0.5, "normal", _ctx=ctx)
        out, _ = unwrap(result)
        assert out.shape == a.shape

    def test_blend_all_modes_succeed(self, reg):
        a   = bgr(40, 40)
        for mode in ["normal", "difference", "multiply", "screen",
                     "add", "lighten", "darken"]:
            ctx = self._ctx_with("s", bgr(40, 40))
            fn  = reg.get("BLEND")
            result = fn(a, "s", 0.5, mode, _ctx=ctx)
            out, _ = unwrap(result)
            assert out.shape == a.shape, f"Mode {mode} changed shape"

    def test_blend_difference_detects_change(self, reg):
        """Difference of two distinct images should not be all-zero."""
        a = np.zeros((50, 50, 3), dtype=np.uint8)
        b = np.full((50, 50, 3), 200, dtype=np.uint8)
        ctx = self._ctx_with("b", b)
        fn  = reg.get("BLEND")
        result = fn(a, "b", 1.0, "difference", _ctx=ctx)
        out, _ = unwrap(result)
        assert out.max() > 0

    def test_blend_add_clamps_at_255(self, reg):
        a   = np.full((50, 50, 3), 200, dtype=np.uint8)
        ctx = self._ctx_with("s", np.full((50, 50, 3), 200, dtype=np.uint8))
        fn  = reg.get("BLEND")
        result = fn(a, "s", 1.0, "add", _ctx=ctx)
        out, _ = unwrap(result)
        assert out.max() <= 255

    def test_blend_invalid_mode_raises(self, reg):
        ctx = self._ctx_with("s", bgr(80, 100))
        fn  = reg.get("BLEND")
        with pytest.raises(ValueError, match="Unknown mode"):
            fn(bgr(80, 100), "s", 0.5, "vortex_blend", _ctx=ctx)

    def test_blend_missing_checkpoint_raises(self, reg):
        ctx = {"checkpoints": {}, "vars": {}}
        with pytest.raises(RuntimeError, match="No checkpoint"):
            reg.get("BLEND")(bgr(80, 100), "ghost", 0.5, "normal", _ctx=ctx)

    def test_blend_resizes_mismatched_checkpoint(self, reg):
        a   = bgr(50, 60)
        ctx = self._ctx_with("big", bgr(200, 300))
        fn  = reg.get("BLEND")
        result = fn(a, "big", 0.5, "normal", _ctx=ctx)
        out, _ = unwrap(result)
        assert out.shape == a.shape
