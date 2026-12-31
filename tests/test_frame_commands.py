"""Every command that declares positions gives, inside a FRAME, what it gives outside with the
coordinates written out by hand; its results stay in image coordinates."""
import cv2
import numpy as np
import pytest
from helpers import pxl_path

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.memory import slot_array
from pixlang.parser import PixRuntimeError, parse

ORIGINS = [(0, 0), (7, 3), (60, 35), (101, 64)]

PART = """
ALLOC scene 240 160 1 u8 30
SET scene[($oy + 10):($oy + 50), ($ox + 40):($ox + 90)] 220
USE scene
"""

# the bar spans columns 40..89 and rows 10..49 of the frame; pixel i is centred on i
BAR_LEFT, BAR_RIGHT, BAR_TOP, BAR_BOTTOM = 39.5, 89.5, 9.5, 49.5


def run(source, ox=0, oy=0, registry_=registry):
    ex = Executor(registry=registry_)
    ex.run(parse(f"SET ox {ox}\nSET oy {oy}\n" + source))
    return ex


def pixels(ex):
    return ex.image["_image"] if isinstance(ex.image, dict) else ex.image


def buffer(ex, name):
    return slot_array(ex.context["buffers"][name])


def framed(body, ox, oy):
    return run(PART + f"FRAME $ox $oy\n{body}\nEND\n", ox, oy)


@pytest.mark.parametrize("ox,oy", ORIGINS)
def test_caliper_inside_a_frame_equals_caliper_with_the_offset_written_out(ox, oy):
    inside = framed("CALIPER 30 5 80 40 h dark_to_bright", ox, oy)
    outside = run(PART + f"CALIPER ({ox} + 30) ({oy} + 5) 80 40 h dark_to_bright", ox, oy)
    for name in ("cal_n", "cal_pos1", "cal_pos2", "cal_dist", "cal_score1"):
        np.testing.assert_equal(inside.context["vars"][name], outside.context["vars"][name], name)
    np.testing.assert_array_equal(buffer(inside, "cal_edges"), buffer(outside, "cal_edges"))


@pytest.mark.parametrize("ox,oy", ORIGINS)
def test_caliper_results_are_in_image_coordinates(ox, oy):
    v = framed("CALIPER 30 5 80 40 h any 20 1.0 2", ox, oy).context["vars"]
    assert v["cal_pos1"] == pytest.approx(ox + BAR_LEFT, abs=0.05)
    assert v["cal_pos2"] == pytest.approx(ox + BAR_RIGHT, abs=0.05)
    v = framed("CALIPER 55 0 20 60 v any 20 1.0 2", ox, oy).context["vars"]
    assert v["cal_pos1"] == pytest.approx(oy + BAR_TOP, abs=0.05)
    assert v["cal_pos2"] == pytest.approx(oy + BAR_BOTTOM, abs=0.05)


def test_caliper_by_name_inside_a_frame():
    v = framed("CALIPER x=30 y=5 w=80 h=40 min_edges=2", 7, 3).context["vars"]
    assert v["cal_pos1"] == pytest.approx(7 + BAR_LEFT, abs=0.05)


def test_nested_frames_measure_where_the_sum_says():
    v = run(PART + "FRAME 3 1\n  FRAME $ox 2\n    CALIPER 30 2 80 40 h any 20 1.0 2\n  END\nEND",
            57, 0).context["vars"]
    outside = run(PART + "CALIPER (3 + $ox + 30) (1 + 2 + 5) 80 40 h any 20 1.0 2", 57, 0)
    assert v["cal_pos1"] == outside.context["vars"]["cal_pos1"]


@pytest.mark.parametrize("ox,oy", ORIGINS)
def test_line_profile_inside_a_frame_samples_the_same_pixels(ox, oy):
    inside = framed("LINE_PROFILE 20 25 110 25 3", ox, oy)
    outside = run(PART + f"LINE_PROFILE ({ox} + 20) ({oy} + 25) ({ox} + 110) ({oy} + 25) 3", ox, oy)
    np.testing.assert_array_equal(buffer(inside, "profile"), buffer(outside, "profile"))
    assert inside.context["vars"]["profile_max"] == 220


@pytest.mark.parametrize("ox,oy", ORIGINS)
def test_crop_inside_a_frame_equals_the_shifted_crop(ox, oy):
    inside = framed("CROP 30 5 70 50", ox, oy)
    outside = run(PART + f"CROP ({ox} + 30) ({oy} + 5) 70 50", ox, oy)
    assert pixels(inside).shape == (50, 70)
    np.testing.assert_array_equal(pixels(inside), pixels(outside))
    assert pixels(inside)[5:45, 10:60].min() == 220


@pytest.mark.parametrize("ox,oy", ORIGINS)
def test_draw_text_inside_a_frame_lands_at_the_shifted_position(ox, oy):
    inside = framed('DRAW_TEXT "A" 20 40 1.0 255 255 255 1', ox, oy)
    outside = run(PART + f'DRAW_TEXT "A" ({ox} + 20) ({oy} + 40) 1.0 255 255 255 1', ox, oy)
    np.testing.assert_array_equal(pixels(inside), pixels(outside))
    assert not np.array_equal(pixels(inside), pixels(run(PART, ox, oy)))


@pytest.mark.parametrize("ox,oy", ORIGINS)
def test_draw_text_default_position_moves_with_the_frame(ox, oy):
    inside = framed('DRAW_TEXT "A"', ox, oy)
    outside = run(PART + f'DRAW_TEXT "A" ({ox} + 10) ({oy} + 30)', ox, oy)
    np.testing.assert_array_equal(pixels(inside), pixels(outside))


@pytest.mark.parametrize("ox,oy", ORIGINS)
def test_warp_perspective_corners_move_and_the_output_size_does_not(ox, oy):
    inside = framed("WARP_PERSPECTIVE 30 5 100 5 100 55 30 55 70 50", ox, oy)
    outside = run(PART + f"WARP_PERSPECTIVE ({ox} + 30) ({oy} + 5) ({ox} + 100) ({oy} + 5) "
                  f"({ox} + 100) ({oy} + 55) ({ox} + 30) ({oy} + 55) 70 50", ox, oy)
    assert pixels(inside).shape == (50, 70)
    np.testing.assert_array_equal(pixels(inside), pixels(outside))


@pytest.mark.parametrize("ox,oy", ORIGINS)
def test_calibrate_from_measures_a_distance_that_a_shift_does_not_change(ox, oy):
    inside = framed("CALIBRATE_FROM 10 20 110 20 5", ox, oy).context["vars"]["mm_per_px"]
    outside = run(PART + "CALIBRATE_FROM 10 20 110 20 5", ox, oy).context["vars"]["mm_per_px"]
    assert inside == outside == pytest.approx(0.05)


def textured_scene(tmp_path):
    rng = np.random.default_rng(3)
    scene = rng.integers(0, 255, (120, 160), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "scene.png"), scene)
    cv2.imwrite(str(tmp_path / "tpl.png"), scene[40:60, 50:80])
    return str(tmp_path / "scene.png"), str(tmp_path / "tpl.png")


def test_template_search_window_is_relative_to_the_frame(tmp_path):
    scene, tpl = textured_scene(tmp_path)
    load = f'LOAD "{pxl_path(scene)}"\n'
    inside = run(load + f'FRAME 40 30\n  FIND_TEMPLATE "{pxl_path(tpl)}" 0.9 0 0 60 40\nEND').context["vars"]
    outside = run(load + f'FIND_TEMPLATE "{pxl_path(tpl)}" 0.9 40 30 60 40').context["vars"]
    assert inside["tpl_found"] == 1
    assert (inside["tpl_x"], inside["tpl_y"]) == (outside["tpl_x"], outside["tpl_y"])
    assert (inside["tpl_x"], inside["tpl_y"]) == pytest.approx((50, 40), abs=0.1)


def test_a_search_window_left_out_still_covers_the_whole_image(tmp_path):
    scene, tpl = textured_scene(tmp_path)
    v = run(f'LOAD "{pxl_path(scene)}"\nFRAME 40 30\n  FIND_TEMPLATE "{pxl_path(tpl)}" 0.9\nEND').context["vars"]
    assert v["tpl_found"] == 1 and v["tpl_x"] == pytest.approx(50, abs=0.1)


def test_frame_from_a_located_template_places_the_measurement(tmp_path):
    scene, tpl = textured_scene(tmp_path)
    source = (f'LOAD "{pxl_path(scene)}"\nFIND_TEMPLATE "{pxl_path(tpl)}" 0.9\nASSERT $tpl_found == 1\n'
              "FRAME $tpl_x $tpl_y\n  CROP 5 5 10 8\nEND")
    inside = pixels(run(source))
    expected = cv2.imread(scene, cv2.IMREAD_GRAYSCALE)[45:53, 55:65]
    np.testing.assert_array_equal(inside[:, :, 0] if inside.ndim == 3 else inside, expected)


def test_a_region_that_leaves_the_image_fails_like_the_command_does_outside():
    with pytest.raises(PixRuntimeError, match=r"CALIPER\] region x=210 y=5 w=80 h=40 is not inside"):
        framed("CALIPER 30 5 80 40", 180, 0)
    with pytest.raises(PixRuntimeError, match=r"CALIPER\] region x=210 y=5 w=80 h=40 is not inside"):
        run(PART + "CALIPER 210 5 80 40", 180, 0)


def test_a_line_profile_that_leaves_the_image_fails_like_outside():
    with pytest.raises(PixRuntimeError, match=r"LINE_PROFILE\] the line .* leaves the 240x160 image"):
        framed("LINE_PROFILE 20 25 150 25", 150, 0)


def test_a_roi_that_leaves_the_image_fails_like_the_roi_does_outside():
    with pytest.raises(PixRuntimeError, match=r"\[ROI\] Region 250,10,20,20 is outside image bounds"):
        framed("ROI 100 10 20 20\n  INVERT\nROI_RESET", 150, 0)


def test_a_roi_half_outside_is_clamped_as_it_is_outside():
    inside = framed("ROI 80 10 40 20\n  INVERT\nROI_RESET", 150, 0)
    outside = run(PART + "ROI ($ox + 80) 10 40 20\n  INVERT\nROI_RESET", 150, 0)
    np.testing.assert_array_equal(pixels(inside), pixels(outside))


def test_the_fixture_part_is_found_wherever_it_sits_with_one_frame():
    for ox, oy in ORIGINS:
        v = framed("CALIPER 30 5 80 40 h any 20 1.0 2\nSET width_px $cal_dist", ox, oy).context["vars"]
        assert v["width_px"] == pytest.approx(BAR_RIGHT - BAR_LEFT, abs=0.05)
