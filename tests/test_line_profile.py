"""LINE_PROFILE samples intensity along a line with bilinear interpolation."""
import math

import numpy as np
import pytest

from pixlang.commands import registry


def profile_of(img, *args):
    ctx = {"vars": {}, "checkpoints": {}}
    out = registry.invoke("LINE_PROFILE", img, list(args), ctx)
    buf, _meta = ctx["checkpoints"]["profile"]
    return buf, ctx["vars"], out


def ramp(width=50, height=20):
    return np.tile(np.arange(width, dtype=np.float64) * 4, (height, 1)).astype(np.uint8)


def test_horizontal_profile_reads_pixel_values():
    img = ramp()
    buf, v, _ = profile_of(img, 5, 10, 25, 10)
    assert buf.shape == (1, 21)
    assert buf[0].tolist() == pytest.approx(img[10, 5:26].tolist())
    assert v["profile_len"] == 21
    assert (v["profile_min"], v["profile_max"]) == (20.0, 100.0)
    assert v["profile_mean"] == pytest.approx(60.0)


def test_length_is_ceil_of_line_length_plus_one():
    img = ramp()
    buf, v, _ = profile_of(img, 0, 0, 3, 4)          # 3-4-5 line
    assert buf.shape[1] == 6 == v["profile_len"]
    buf, _, _ = profile_of(img, 0, 0, 2.5, 0)
    assert buf.shape[1] == 4


def test_samples_between_pixels_are_interpolated():
    img = ramp()
    buf, _, _ = profile_of(img, 10.5, 3, 20.5, 3)
    assert buf[0, 0] == pytest.approx(42.0)             # halfway between 40 and 44
    assert buf[0, 5] == pytest.approx(62.0)


def test_width_averages_perpendicular_to_the_line():
    img = np.zeros((30, 30), np.uint8)
    img[10:13, :] = 90                                # three bright rows, 10..12
    thin, _, _ = profile_of(img, 2, 11, 20, 11, 1)
    wide, _, _ = profile_of(img, 2, 11, 20, 11, 5)    # rows 9..13: three of five are bright
    assert thin[0].tolist() == pytest.approx([90.0] * 19)
    assert wide[0].tolist() == pytest.approx([54.0] * 19)


def test_diagonal_line_over_a_diagonal_gradient():
    yy, xx = np.mgrid[0:40, 0:40]
    img = (xx + yy).astype(np.uint8)
    buf, v, _ = profile_of(img, 0, 0, 20, 20)
    expected = 2 * np.linspace(0, 20, buf.shape[1])
    # OpenCV 4.x interpolates in 1/32 pixel steps (up to 2/32 here, the gradient being 2 per pixel); 5.x is exact
    assert buf[0] == pytest.approx(expected, abs=2 / 32)
    assert v["profile_len"] == math.ceil(20 * math.sqrt(2)) + 1


def test_colour_is_converted_to_gray_on_a_0_255_scale():
    gray = ramp()
    bgr = np.dstack([gray] * 3)
    buf_gray, _, _ = profile_of(gray, 5, 10, 25, 10)
    buf_bgr, _, _ = profile_of(bgr, 5, 10, 25, 10)
    assert buf_bgr == pytest.approx(buf_gray, abs=1.0)
    buf_u16, _, _ = profile_of(gray.astype(np.uint16) * 257, 5, 10, 25, 10)
    assert buf_u16 == pytest.approx(buf_gray, abs=0.5)


def test_image_is_unchanged():
    img = ramp()
    before = img.copy()
    _, _, out = profile_of(img, 0, 0, 10, 0)
    assert out is img and (img == before).all()


@pytest.mark.parametrize("line", [(-1, 5, 10, 5), (5, 5, 5, 25), (0, 0, 50, 0)], ids=["left", "bottom", "right"])
def test_line_leaving_the_image_is_an_error(line):
    with pytest.raises(ValueError, match=r"\[LINE_PROFILE\].*leaves the 50x20 image"):
        profile_of(ramp(), *line)


def test_width_must_fit_inside_the_image():
    with pytest.raises(ValueError, match="leaves the"):
        profile_of(ramp(), 5, 1, 25, 1, 5)


def test_degenerate_arguments():
    with pytest.raises(ValueError, match="zero length"):
        profile_of(ramp(), 5, 5, 5, 5)
    with pytest.raises(ValueError, match="width must be >= 1"):
        profile_of(ramp(), 5, 5, 10, 5, 0)
