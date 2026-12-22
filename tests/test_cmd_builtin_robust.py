"""Built-in robustness: histogram, metadata, dtype/alpha handling, validation."""
import cv2
import numpy as np
import pytest
from helpers import arr, bgr, bgra, run_command

from pixlang.commands import registry
from pixlang.commands.image import wrap


@pytest.mark.parametrize("img", [
    bgr(40, 50), bgr(40, 50)[:, :, 0], bgra(40, 50),
    (bgr(40, 50).astype(np.uint16) * 257),
    bgr(40, 50).astype(np.float32) / 255.0,
])
def test_histogram_save_depths(tmp_path, img):
    out = tmp_path / "deep" / "dir" / "h.png"
    res = run_command("HISTOGRAM_SAVE", img, str(out))
    assert out.exists()
    assert arr(res).shape == img.shape


def test_histogram_save_bad_ext_raises(tmp_path):
    with pytest.raises(ValueError, match="extension"):
        run_command("HISTOGRAM_SAVE", bgr(40, 50), str(tmp_path / "noext"))


META_CMDS = [
    ("RESIZE", 20, 10), ("CROP", 0, 0, 10, 10), ("ROTATE", 30), ("FLIP", 1),
    ("GRAYSCALE",), ("INVERT",), ("NORMALIZE",), ("THRESHOLD", 100),
    ("THRESHOLD_OTSU",), ("ADAPTIVE_THRESHOLD", 11, 2), ("BLUR", 3),
    ("MEDIAN_BLUR", 3), ("SHARPEN",), ("CANNY",), ("DILATE",), ("ERODE",),
    ("EQUALIZE_HIST",),
]


@pytest.mark.parametrize("spec", META_CMDS, ids=[s[0] for s in META_CMDS])
def test_commands_preserve_meta(spec):
    name, *args = spec
    wrapped = wrap(bgr(40, 50), {"contours": ["c"], "tag": 1})
    out = registry.get(name)(wrapped, *args)    # direct call, no invoke
    assert isinstance(out, dict), name
    assert out["contours"] == ["c"] and out["tag"] == 1


def test_wrap_does_not_mutate_input():
    src = {"_image": bgr(40, 50), "a": 1}
    out = wrap(src)
    out["b"] = 2
    assert "b" not in src
    out2 = registry.get("FIND_CONTOURS")(src)
    assert "contours" in out2 and "contours" not in src


def test_load_drops_meta(tmp_path):
    p = tmp_path / "a.png"
    cv2.imwrite(str(p), bgr(40, 50))
    out = run_command("LOAD", {"_image": bgr(40, 50), "contours": [1]}, str(p))
    assert isinstance(out, np.ndarray)


U16 = (bgr(40, 50).astype(np.uint16) * 257)
F32 = bgr(40, 50).astype(np.float32) / 255.0


@pytest.mark.parametrize("img", [U16, F32], ids=["u16", "f32"])
@pytest.mark.parametrize("spec", [
    ("ADAPTIVE_THRESHOLD",), ("MEDIAN_BLUR", 3), ("CANNY",), ("EQUALIZE_HIST",),
    ("FIND_CONTOURS",), ("DRAW_TEXT", "hi"), ("THRESHOLD_OTSU",), ("NORMALIZE",),
    ("INVERT",), ("THRESHOLD", 0.5), ("BLUR", 3), ("DRAW_BOUNDING_BOXES",),
], ids=lambda s: s[0] if isinstance(s, tuple) else None)
def test_deep_images_supported(img, spec):
    name, *args = spec
    out = arr(run_command(name, img, *args))
    assert out.size > 0


def test_invert_respects_dtype_and_alpha():
    assert arr(run_command("INVERT", np.array([[0, 65535]], np.uint16))).tolist() == [[65535, 0]]
    f = arr(run_command("INVERT", np.array([[0.25]], np.float32)))
    assert f.dtype == np.float32 and abs(f[0, 0] - 0.75) < 1e-6
    out = arr(run_command("INVERT", bgra(40, 50)))
    assert (out[:, :, 3] == 77).all()
    assert (out[:, :, :3] == 255 - bgra(40, 50)[:, :, :3]).all()


def test_threshold_u16_and_modes():
    img = np.array([[100, 40000]], np.uint16)
    assert arr(run_command("THRESHOLD", img, 1000)).tolist() == [[0, 65535]]
    assert arr(run_command("THRESHOLD", img, 1000, "inv")).tolist() == [[65535, 0]]
    g = np.array([[10, 200]], np.uint8)
    assert arr(run_command("THRESHOLD", g, 100, "tozero")).tolist() == [[0, 200]]
    with pytest.raises(ValueError, match="mode"):
        run_command("THRESHOLD", g, 100, "weird")


def test_normalize_u16_full_range():
    out = arr(run_command("NORMALIZE", np.array([[10, 20]], np.uint16)))
    assert out.tolist() == [[0, 65535]]


def test_median_large_kernel_u16_errors_naming_dtype():
    with pytest.raises(ValueError, match="uint16"):
        run_command("MEDIAN_BLUR", U16, 7)


def test_save_float_and_u16(tmp_path):
    run_command("SAVE", F32, str(tmp_path / "f.png"))
    back = cv2.imread(str(tmp_path / "f.png"), cv2.IMREAD_UNCHANGED)
    assert back.dtype == np.uint8 and back.max() > 200
    run_command("SAVE", U16, str(tmp_path / "u.png"))
    assert cv2.imread(str(tmp_path / "u.png"), cv2.IMREAD_UNCHANGED).dtype == np.uint16
    run_command("SAVE", U16, str(tmp_path / "u.jpg"))
    assert (tmp_path / "u.jpg").exists()


def test_draw_on_bgra_uses_opaque_alpha():
    img = np.zeros((60, 200, 4), np.uint8)
    out = arr(run_command("DRAW_TEXT", img, "XX", 5, 40))
    assert out.shape[2] == 4 and out[:, :, 3].max() == 255


def test_overlay_blend_compare_mixed_alpha_and_depth():
    ctx = {"checkpoints": {}, "vars": {}}
    run_command("CHECKPOINT", bgr(40, 50), "c", ctx=ctx)
    out = arr(run_command("OVERLAY", bgra(40, 50), "c", 0.5, ctx=ctx))
    assert out.shape[2] == 4 and (out[:, :, 3] == 77).all()
    out = arr(run_command("BLEND", U16, "c", 0.5, "screen", ctx=ctx))
    assert out.dtype == np.uint16
    run_command("COMPARE", bgra(40, 50), "c", ctx=ctx)
    assert "diff" in ctx["checkpoints"]


def test_buffer_accepts_raw_and_wrapped():
    ctx = {"checkpoints": {"raw": bgr(40, 50), "wrapped": wrap(bgr(40, 50))}, "vars": {}}
    overlay_raw = arr(run_command("OVERLAY", bgr(40, 50, seed=1), "raw", 0.5, ctx=ctx))
    overlay_wrapped = arr(run_command("OVERLAY", bgr(40, 50, seed=1), "wrapped", 0.5, ctx=ctx))
    assert np.array_equal(overlay_raw, overlay_wrapped)
    blend_raw = arr(run_command("BLEND", bgr(40, 50, seed=1), "raw", 0.5, ctx=ctx))
    blend_wrapped = arr(run_command("BLEND", bgr(40, 50, seed=1), "wrapped", 0.5, ctx=ctx))
    assert np.array_equal(blend_raw, blend_wrapped)


def test_crop_clamps_and_errors():
    img = bgr(40, 50)
    assert arr(run_command("CROP", img, -5, -5, 20, 20)).shape[:2] == (15, 15)
    assert arr(run_command("CROP", img, 40, 30, 100, 100)).shape[:2] == (10, 10)
    with pytest.raises(ValueError, match="overlap"):
        run_command("CROP", img, 100, 100, 10, 10)
    with pytest.raises(ValueError, match="> 0"):
        run_command("CROP", img, 0, 0, -1, 10)


@pytest.mark.parametrize("spec", [
    ("RESIZE", 0, 10), ("BLUR", 0), ("MEDIAN_BLUR", -1), ("ADAPTIVE_THRESHOLD", 1),
    ("DILATE", 0), ("ERODE", 3, 0), ("FLIP", 2), ("AUTO_CROP", -1),
], ids=lambda s: f"{s[0]}{s[1:]}")
def test_invalid_args_raise(spec):
    name, *args = spec
    with pytest.raises(ValueError):
        run_command(name, bgr(40, 50), *args)


def test_even_kernels_round_up():
    img = bgr(40, 50)
    for name in ("BLUR", "ADAPTIVE_THRESHOLD"):
        assert np.array_equal(arr(run_command(name, img, 4)), arr(run_command(name, img, 5)))


def test_save_needs_extension_and_creates_dirs(tmp_path):
    with pytest.raises(ValueError, match="extension"):
        run_command("SAVE", bgr(40, 50), str(tmp_path / "out"))
    run_command("SAVE", bgr(40, 50), str(tmp_path / "a" / "b" / "out.png"))
    assert (tmp_path / "a" / "b" / "out.png").exists()


def test_rotate_lossless_and_expand():
    img = bgr(40, 50)
    r90 = arr(run_command("ROTATE", img, 90))
    assert r90.shape[:2] == (50, 40)
    np.testing.assert_array_equal(r90, np.rot90(img))
    assert arr(run_command("ROTATE", img, 30)).shape[:2] == (40, 50)
    ex = arr(run_command("ROTATE", img, 30, "expand"))
    assert ex.shape[0] > 40 and ex.shape[1] > 50
    np.testing.assert_array_equal(arr(run_command("ROTATE", img, 360)), img)


def test_coercion_through_invoke():
    assert arr(run_command("BLUR", bgr(40, 50), "5")).shape == (40, 50, 3)
    with pytest.raises(TypeError, match="ksize"):
        run_command("BLUR", bgr(40, 50), 2.5)


def test_a_larger_adaptive_threshold_constant_turns_more_pixels_on():
    noise = np.random.default_rng(0).integers(0, 256, (60, 60), dtype=np.uint8)
    on = {c: int(np.count_nonzero(arr(run_command("ADAPTIVE_THRESHOLD", noise, 11, c)))) for c in (-10, 2, 20)}
    assert on[-10] < on[2] < on[20]
    assert "turns more pixels on" in registry.get_info("ADAPTIVE_THRESHOLD").param_docs["C"].text


@pytest.mark.parametrize("args, shape", [
    ((-5, -5, 20, 20), (15, 15)),         # the part left of and above the image is cut off
    ((50, 50, 20, 20), (10, 10)),         # so is the part right of and below it
    ((-5, 55, 20, 20), (5, 15)),
    ((10, 10, 20, 20), (20, 20)),
])
def test_crop_returns_the_overlap_of_the_region_with_the_image(args, shape):
    res = run_command("CROP", bgr(60, 60), *args)
    assert arr(res).shape[:2] == shape


def test_crop_help_describes_the_shrinking_region():
    doc = registry.get("CROP").__doc__
    assert "smaller than width x height" in doc and "does not overlap" in doc
    for name in ("x", "y", "w", "h"):
        assert "clamped" not in registry.get_info("CROP").param_docs[name].text


def test_canny_with_the_low_threshold_above_the_high_one_is_refused():
    with pytest.raises(ValueError, match=r"\[CANNY\] low \(150\) must not be above high \(50\)"):
        run_command("CANNY", bgr(40, 40), 150, 50)
    assert arr(run_command("CANNY", bgr(40, 40), 50, 50)).shape == (40, 40)
