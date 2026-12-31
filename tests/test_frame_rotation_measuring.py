"""Measuring inside a rotated FRAME: a synthetic part with known size, position and angle."""
import math

import cv2
import numpy as np
import pytest
from helpers import pxl_path

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse

SIZE = 220
BACKGROUND, PART = 40.0, 200.0
SUPERSAMPLE = 8


def rotated_bar(cx, cy, length, width, angle, noise=0.0, seed=0, hole=None):
    """A bright bar on a dark ground as a sensor with 100 % fill factor records it.

    Each pixel holds the fraction of its area covered by the bar, found by
    averaging SUPERSAMPLE x SUPERSAMPLE sample points, so the true edge
    positions are exactly cx, cy +- length / 2 and width / 2 along the bar's own
    axes. `hole` is a (length, width) rectangle at the centre with the ground's brightness.
    """
    offsets = (np.arange(SUPERSAMPLE) + 0.5) / SUPERSAMPLE - 0.5
    coverage = np.zeros((SIZE, SIZE))
    ys, xs = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)
    sin, cos = math.sin(math.radians(angle)), math.cos(math.radians(angle))
    for dy in offsets:
        for dx in offsets:
            px, py = xs + dx - cx, ys + dy - cy
            along, across = px * cos + py * sin, -px * sin + py * cos
            inside = (np.abs(along) <= length / 2) & (np.abs(across) <= width / 2)
            if hole is not None:
                inside &= ~((np.abs(along) <= hole[0] / 2) & (np.abs(across) <= hole[1] / 2))
            coverage += inside
    img = BACKGROUND + (PART - BACKGROUND) * coverage / SUPERSAMPLE ** 2
    if noise:
        img = img + np.random.default_rng(seed).normal(0.0, noise, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def measure(image, body, tmp_path=None):
    """Run *body* on the image saved as a file; LOADPART in the body loads it again."""
    path = tmp_path / "part.png"
    cv2.imwrite(str(path), image)
    load = f'LOAD "{path.as_posix()}"\nGRAYSCALE\n'
    ex = Executor(registry=registry)
    ex.run(parse(load + body.replace("LOADPART\n", load)))
    return ex.context["vars"]


ACROSS = ("CALIPER -20 -40 41 80 direction=v threshold=5\n")      # the width, scanned along the frame's y
ALONG = ("CALIPER -80 -10 161 21 direction=h threshold=5\n")      # the length, scanned along its x
ANGLES = [12.5, 30.0, 45.0, 90.0, 137.2, -40.0, 179.0]
CENTRES = [(110.0, 110.0), (100.37, 99.81)]


@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize("centre", CENTRES)
def test_the_width_of_a_turned_bar_is_measured_within_a_tenth_of_a_pixel(tmp_path, angle, centre):
    image = rotated_bar(*centre, length=120.0, width=40.0, angle=angle)
    v = measure(image, f"FRAME {centre[0]} {centre[1]} angle={angle}\n  {ACROSS}END\n", tmp_path=tmp_path)
    assert v["cal_dist"] == pytest.approx(40.0, abs=0.1)


@pytest.mark.parametrize("angle", ANGLES)
def test_the_length_along_the_turned_axis_too(tmp_path, angle):
    image = rotated_bar(105.3, 112.6, length=120.0, width=40.0, angle=angle)
    v = measure(image, f"FRAME 105.3 112.6 angle={angle}\n  {ALONG}END\n", tmp_path=tmp_path)
    assert v["cal_dist"] == pytest.approx(120.0, abs=0.1)


@pytest.mark.parametrize("noise,tolerance", [(2.0, 0.1), (5.0, 0.15)])
def test_noise_does_not_move_the_width(tmp_path, noise, tolerance):
    errors = []
    for seed, angle in enumerate([20.0, 33.3, 71.0, 118.0]):
        image = rotated_bar(110.0, 110.0, 120.0, 40.0, angle, noise=noise, seed=seed)
        v = measure(image, f"FRAME 110 110 angle={angle}\n  {ACROSS}END\n", tmp_path=tmp_path)
        errors.append(abs(v["cal_dist"] - 40.0))
    assert max(errors) < tolerance


def test_inner_structure_is_ignored_by_the_outer_edges(tmp_path):
    image = rotated_bar(110.0, 110.0, 120.0, 40.0, 30.0, hole=(30.0, 16.0))
    v = measure(image, "FRAME 110 110 angle=30\n  CALIPER -20 -40 41 80 direction=v threshold=5 "
                       "edges=outer\nEND\n", tmp_path=tmp_path)
    assert v["cal_n"] == 4 and v["cal_dist"] == pytest.approx(40.0, abs=0.1)


def test_calibrated_width_in_millimetres(tmp_path):
    image = rotated_bar(110.0, 110.0, 120.0, 40.0, 25.0)
    v = measure(image, f"CALIBRATE 0.05\nFRAME 110 110 angle=25\n  {ACROSS}END\n", tmp_path=tmp_path)
    assert v["cal_dist_mm"] == pytest.approx(2.0, abs=0.005)


def test_edge_points_are_reported_in_image_coordinates(tmp_path):
    centre, angle = (100.37, 99.81), 30.0
    image = rotated_bar(*centre, 120.0, 40.0, angle)
    v = measure(image, f"FRAME {centre[0]} {centre[1]} angle={angle}\n  {ACROSS}END\n", tmp_path=tmp_path)
    sin, cos = math.sin(math.radians(angle)), math.cos(math.radians(angle))
    for index, across in ((1, -20.0), (2, 20.0)):
        expected = (centre[0] - across * sin, centre[1] + across * cos)     # on the bar's own y axis
        assert (v[f"cal_x{index}"], v[f"cal_y{index}"]) == pytest.approx(expected, abs=0.1)


def test_positions_along_the_scan_axis_keep_their_image_meaning_without_rotation(tmp_path):
    image = rotated_bar(110.0, 110.0, 120.0, 40.0, 0.0)
    v = measure(image, "CALIPER 40 90 141 41 direction=h threshold=5\n", tmp_path=tmp_path)
    assert (v["cal_pos1"], v["cal_pos2"]) == pytest.approx((50.0, 170.0), abs=0.1)
    assert v["cal_x1"] == pytest.approx(v["cal_pos1"]) and v["cal_y1"] == pytest.approx(110.0)


def test_a_missing_edge_leaves_the_coordinates_nan(tmp_path):
    image = np.full((SIZE, SIZE), 90, np.uint8)
    v = measure(image, "FRAME 110 110 angle=30\n  CALIPER -20 -40 41 80 direction=v min_edges=0\nEND\n",
                tmp_path=tmp_path)
    assert v["cal_n"] == 0
    assert all(math.isnan(v[k]) for k in ("cal_x1", "cal_y1", "cal_x2", "cal_y2", "cal_dist"))


def test_a_region_that_leaves_the_image_is_an_error_that_names_the_frame(tmp_path):
    image = rotated_bar(110.0, 110.0, 120.0, 40.0, 30.0)
    with pytest.raises(PixRuntimeError) as err:
        measure(image, "FRAME 20 20 angle=30\n  CALIPER -20 -40 41 80 direction=v\nEND\n", tmp_path=tmp_path)
    text = str(err.value)
    assert "[CALIPER]" in text and "not inside the 220x220 image" in text and "angle 30" in text


def test_the_unrotated_caliper_is_untouched_by_an_angle_of_zero(tmp_path):
    image = rotated_bar(110.0, 110.0, 120.0, 40.0, 0.0, noise=2.0)
    plain = measure(image, "FRAME 110 110\n  CALIPER -20 -40 41 80 direction=v threshold=5\nEND\n", tmp_path=tmp_path)
    zero = measure(image, "FRAME 110 110 angle=0\n  CALIPER -20 -40 41 80 direction=v threshold=5\nEND\n", tmp_path=tmp_path)
    assert plain == zero


def test_line_profile_runs_along_the_turned_axis(tmp_path):
    image = rotated_bar(110.0, 110.0, 120.0, 40.0, 30.0)
    v = measure(image, "FRAME 110 110 angle=30\n  LINE_PROFILE -40 0 40 0\nEND\n", tmp_path=tmp_path)
    assert v["profile_min"] == pytest.approx(PART, abs=1.0) and v["profile_max"] == pytest.approx(PART, abs=1.0)
    crossing = measure(image, "FRAME 110 110 angle=30\n  LINE_PROFILE 0 -50 0 50\nEND\n", tmp_path=tmp_path)
    assert crossing["profile_min"] == pytest.approx(BACKGROUND, abs=1.0)
    assert crossing["profile_max"] == pytest.approx(PART, abs=1.0)


def test_calibration_from_two_turned_points(tmp_path):
    image = rotated_bar(110.0, 110.0, 120.0, 40.0, 30.0)
    v = measure(image, "FRAME 110 110 angle=30\n  CALIBRATE_FROM -60 0 60 0 12\nEND\n", tmp_path=tmp_path)
    assert v["mm_per_px"] == pytest.approx(0.1)


def test_crop_and_roi_are_refused_with_advice(tmp_path):
    image = rotated_bar(110.0, 110.0, 120.0, 40.0, 30.0)
    with pytest.raises(PixRuntimeError, match=r"\[CROP\] takes an axis-aligned region.*ROTATE"):
        measure(image, "FRAME 110 110 angle=30\n  CROP -10 -10 20 20\nEND\n", tmp_path=tmp_path)


def test_the_template_search_window_is_refused_but_the_search_itself_is_not(tmp_path):
    template = rotated_bar(110.0, 110.0, 30.0, 30.0, 0.0)[90:130, 90:130]
    cv2.imwrite(str(tmp_path / "t.png"), template)
    image = rotated_bar(110.0, 110.0, 30.0, 30.0, 0.0)
    path = f'"{(tmp_path / "t.png").as_posix()}"'
    v = measure(image, f"FRAME 10 10 angle=30\n  FIND_TEMPLATE {pxl_path(path)} 0.9\nEND\n", tmp_path=tmp_path)
    assert v["tpl_found"] == 1
    with pytest.raises(PixRuntimeError, match=r"\[FIND_TEMPLATE\] takes an axis-aligned region"):
        measure(image, f"FRAME 10 10 angle=30\n  FIND_TEMPLATE {pxl_path(path)} 0.9 search_x=0 search_y=0 "
                       "search_w=50 search_h=50\nEND\n", tmp_path=tmp_path)


def fiducial_scene(centre, angle, noise=0.0, seed=0):
    """A bar with a round fiducial dot at its centre; the dot looks the same at any angle."""
    image = rotated_bar(*centre, length=120.0, width=40.0, angle=angle, noise=noise, seed=seed).astype(np.float64)
    ys, xs = np.mgrid[0:SIZE, 0:SIZE]
    dot = (xs - centre[0]) ** 2 + (ys - centre[1]) ** 2 <= 6 ** 2
    image[dot] = BACKGROUND
    return image.astype(np.uint8)


@pytest.mark.parametrize("angle", [0.0, 23.0, 61.5, 120.0])
def test_a_found_fiducial_gives_the_origin_and_the_frame_measures_the_width(tmp_path, angle):
    reference = fiducial_scene((110.0, 110.0), 0.0)
    cv2.imwrite(str(tmp_path / "dot.png"), reference[96:125, 96:125])
    scene = fiducial_scene((103.0, 96.0), angle)
    body = (f'FIND_TEMPLATE "{(tmp_path / "dot.png").as_posix()}" 0.8\nASSERT $tpl_found == 1\n'
            f"FRAME $tpl_cx $tpl_cy angle={angle}\n  {ACROSS}END\n")
    v = measure(scene, body, tmp_path=tmp_path)
    assert (v["tpl_cx"], v["tpl_cy"]) == pytest.approx((103.0, 96.0), abs=0.5)
    assert v["cal_dist"] == pytest.approx(40.0, abs=0.12)


@pytest.mark.parametrize("angle", [-60.0, 17.0, 38.0, 75.0])
def test_the_pose_can_come_from_fit_rect_of_the_part_itself(tmp_path, angle):
    scene = rotated_bar(104.0, 118.0, 120.0, 40.0, angle)
    body = ("THRESHOLD 120\nFIT_RECT\nLOADPART\n"
            f"FRAME $rect_cx $rect_cy angle=$rect_angle\n  {ACROSS}END\n")
    v = measure(scene, body, tmp_path=tmp_path)
    assert v["rect_angle"] == pytest.approx(angle, abs=0.5)
    assert v["cal_dist"] == pytest.approx(40.0, abs=0.15)
