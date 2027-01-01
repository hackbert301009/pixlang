"""FIT_RECT and FIT_CIRCLE on rasterised shapes with known geometry."""
import math

import cv2
import numpy as np
import pytest

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import parse

CANVAS = 300
CENTRE = (150.3, 140.7)
SUBPIXEL_SHIFT = 4                       # fillPoly takes fixed-point coordinates
RASTER_PADDING_PX = 1.0                  # filled edge pixels widen the shape by about this much
ANGLE_TOLERANCE_DEG = 0.5
SQUARE_SIDE_TOLERANCE_PX = 1.0


def rotated_rect(angle, length=100, thickness=30, centre=CENTRE):
    """Filled rectangle whose long side points along *angle* (x right, y down)."""
    a = math.radians(angle)
    along = np.array([math.cos(a), math.sin(a)]) * length / 2
    across = np.array([-math.sin(a), math.cos(a)]) * thickness / 2
    c = np.array(centre)
    corners = np.array([c - along - across, c + along - across, c + along + across, c - along + across])
    img = np.zeros((CANVAS, CANVAS), np.uint8)
    cv2.fillPoly(img, [np.round(corners * 2 ** SUBPIXEL_SHIFT).astype(np.int32)], 255,
                 shift=SUBPIXEL_SHIFT)
    return img


def fit(name, img):
    ctx = {"vars": {}, "checkpoints": {}}
    out = registry.invoke(name, img, [], ctx)
    return ctx["vars"], out


@pytest.mark.parametrize("angle", [-89, -75, -60, -45, -30, -10, 0, 10, 30, 44, 46, 60, 75, 89, 90])
def test_rect_angle_over_the_full_range(angle):
    v, _ = fit("FIT_RECT", rotated_rect(angle))
    assert v["rect_angle"] == pytest.approx(angle, abs=ANGLE_TOLERANCE_DEG)
    assert -90 < v["rect_angle"] <= 90
    assert v["rect_w"] > v["rect_h"]
    assert v["rect_w"] == pytest.approx(100 + RASTER_PADDING_PX, abs=2.0)
    assert v["rect_h"] == pytest.approx(30 + RASTER_PADDING_PX, abs=2.0)
    assert (v["rect_cx"], v["rect_cy"]) == pytest.approx(CENTRE, abs=1.0)


def test_vertical_bar_is_plus_90_never_minus_90():
    v, _ = fit("FIT_RECT", rotated_rect(-90))
    assert v["rect_angle"] == 90.0


def test_exact_45_degrees_keeps_the_sign():
    assert fit("FIT_RECT", rotated_rect(45))[0]["rect_angle"] == pytest.approx(45, abs=ANGLE_TOLERANCE_DEG)
    assert fit("FIT_RECT", rotated_rect(-45))[0]["rect_angle"] == pytest.approx(-45, abs=ANGLE_TOLERANCE_DEG)


@pytest.mark.parametrize("angle,folded", [(0, 0), (20, 20), (45, 45), (60, -30), (-60, 30), (90, 0)])
def test_a_square_reports_the_smallest_levelling_angle(angle, folded):
    v, _ = fit("FIT_RECT", rotated_rect(angle, 40, 40))
    assert -45 < v["rect_angle"] <= 45
    assert v["rect_angle"] == pytest.approx(folded, abs=2.0)
    assert v["rect_w"] == pytest.approx(v["rect_h"], abs=SQUARE_SIDE_TOLERANCE_PX)


def test_axis_aligned_rect_covers_the_pixel_edges_exactly():
    img = np.zeros((60, 80), np.uint8)
    img[10:30, 20:70] = 255                      # 50 x 20 pixels
    v, _ = fit("FIT_RECT", img)
    assert (v["rect_w"], v["rect_h"], v["rect_angle"]) == (50.0, 20.0, 0.0)
    assert (v["rect_cx"], v["rect_cy"]) == (44.5, 19.5)


def test_only_the_largest_blob_counts():
    img = rotated_rect(20)
    cv2.rectangle(img, (5, 5), (15, 15), 255, -1)
    v, _ = fit("FIT_RECT", img)
    assert v["rect_w"] > 90


def test_colour_mask_and_metadata_pass_through():
    gray = rotated_rect(30)
    wrapped = {"_image": np.dstack([gray] * 3), "contours": ["kept"]}
    v, out = fit("FIT_RECT", wrapped)
    assert v["rect_angle"] == pytest.approx(30, abs=ANGLE_TOLERANCE_DEG)
    assert out is wrapped


@pytest.mark.parametrize("name", ["FIT_RECT", "FIT_CIRCLE"])
def test_empty_mask_is_an_error(name):
    with pytest.raises(ValueError, match=rf"\[{name}\] No foreground"):
        fit(name, np.zeros((20, 20), np.uint8))


@pytest.mark.parametrize("angle", [-70, -20, 33, 75])
def test_rotating_by_rect_angle_levels_the_part(angle, tmp_path):
    path = tmp_path / "bar.png"
    cv2.imwrite(str(path), rotated_rect(angle))
    source = f"""
LOAD "{path.as_posix()}"
FIT_RECT
SET measured $rect_angle
ROTATE $rect_angle expand
THRESHOLD 127
FIT_RECT
"""
    ex = Executor(registry=registry)
    ex.run(parse(source))
    v = ex.context["vars"]
    assert v["measured"] == pytest.approx(angle, abs=ANGLE_TOLERANCE_DEG)
    assert v["rect_angle"] == pytest.approx(0, abs=ANGLE_TOLERANCE_DEG)
    assert v["rect_w"] == pytest.approx(100 + RASTER_PADDING_PX, abs=3.0)


@pytest.mark.parametrize("radius", [5, 20, 60])
def test_circle_centre_and_radius(radius):
    img = np.zeros((200, 200), np.uint8)
    cv2.circle(img, (100, 90), radius, 255, -1)
    v, _ = fit("FIT_CIRCLE", img)
    assert (v["circle_cx"], v["circle_cy"]) == pytest.approx((100.0, 90.0), abs=0.1)
    assert v["circle_r"] == pytest.approx(radius, abs=0.25)
    assert v["circle_err"] < 0.5


@pytest.mark.parametrize("command", ["FIT_CIRCLE", "FIT_RECT"])
def test_a_gray_image_is_not_a_mask(command):
    gradient = np.tile(np.arange(1, 201, dtype=np.uint8), (150, 1))
    with pytest.raises(ValueError, match=rf"\[{command}\] the image is not a binary mask.*THRESHOLD_OTSU"):
        fit(command, gradient)


@pytest.mark.parametrize("command", ["FIT_CIRCLE", "FIT_RECT"])
def test_a_mask_with_any_one_level_is_accepted(command):
    img = np.zeros((100, 100), np.uint8)
    cv2.circle(img, (50, 50), 20, 7, -1)
    v, _ = fit(command, img)
    assert v


def thin_line(kind):
    img = np.zeros((100, 100), np.uint8)
    if kind == "horizontal":
        img[50, 10:60] = 255
    elif kind == "vertical":
        img[10:60, 50] = 255
    else:
        for i in range(40):
            img[10 + i, 10 + i] = 255
    return img


@pytest.mark.parametrize("kind", ["horizontal", "vertical", "diagonal"])
def test_a_one_pixel_wide_blob_is_not_circular(kind):
    with pytest.raises(ValueError, match=r"\[FIT_CIRCLE\] the outline is not circular"):
        fit("FIT_CIRCLE", thin_line(kind))


def test_an_elongated_but_real_outline_still_fits():
    img = np.zeros((200, 200), np.uint8)
    cv2.ellipse(img, (100, 100), (60, 20), 0, 0, 360, 255, -1)
    v, _ = fit("FIT_CIRCLE", img)
    assert v["circle_err"] > 1.0
