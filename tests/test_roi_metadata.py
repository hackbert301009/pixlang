"""Contours and components found inside ROI, WITH or a FUNC line up with the image afterwards."""
import cv2
import numpy as np
import pytest
from helpers import pxl_path

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import parse

RECT = (30, 20, 20, 12)     # x, y, w, h in full-image coordinates
ROI_BOX = "ROI 20 10 60 50"


@pytest.fixture
def image_path(tmp_path):
    canvas = np.zeros((80, 120), np.uint8)
    x, y, w, h = RECT
    canvas[y:y + h, x:x + w] = 255
    path = tmp_path / "part.png"
    cv2.imwrite(str(path), canvas)
    return path


def run(image_path, body, *, tail=""):
    ex = Executor(registry=registry)
    ex.run(parse(f'LOAD "{pxl_path(image_path)}"\n{body}\n{tail}'))
    return ex


def boxes(ex):
    return [cv2.boundingRect(c) for c in ex.image["contours"]]


def test_contours_found_in_a_roi_line_up_with_the_full_image(image_path):
    ex = run(image_path, f"{ROI_BOX}\nFIND_CONTOURS\nROI_RESET")
    assert boxes(ex) == [RECT]


def test_drawing_after_roi_reset_matches_drawing_without_a_roi(image_path):
    inside = run(image_path, f"{ROI_BOX}\nFIND_CONTOURS\nROI_RESET\nDRAW_BOUNDING_BOXES")
    outside = run(image_path, "FIND_CONTOURS\nDRAW_BOUNDING_BOXES")
    assert np.array_equal(inside.image["_image"], outside.image["_image"])


def test_contour_count_after_roi_reset_counts_what_the_roi_found(image_path):
    ex = run(image_path, f"{ROI_BOX}\nFIND_CONTOURS\nROI_RESET", tail="SET n _.contour_count")
    assert ex.context["vars"]["n"] == 1


def test_a_region_starting_at_the_origin_adds_no_offset(image_path):
    ex = run(image_path, "ROI 0 0 60 50\nFIND_CONTOURS\nROI_RESET")
    assert boxes(ex) == [RECT]


def test_a_region_clamped_to_the_image_uses_the_clamped_origin(image_path):
    ex = run(image_path, "ROI -10 -5 60 50\nFIND_CONTOURS\nROI_RESET")
    assert boxes(ex) == [RECT]


def test_contours_from_before_the_roi_are_not_visible_inside_it(image_path):
    ex = run(image_path, f"FIND_CONTOURS\n{ROI_BOX}\nSET inside _.contour_count\nROI_RESET")
    assert ex.context["vars"]["inside"] == 0


def test_contours_from_before_the_roi_survive_a_body_that_finds_none(image_path):
    ex = run(image_path, f"FIND_CONTOURS\n{ROI_BOX}\nBLUR 3\nROI_RESET")
    assert boxes(ex) == [RECT]


def test_contours_found_in_the_roi_replace_the_earlier_ones(image_path):
    ex = run(image_path, f"FIND_CONTOURS\n{ROI_BOX}\nTHRESHOLD 100\nFIND_CONTOURS\nROI_RESET")
    assert boxes(ex) == [RECT]


def test_components_are_translated_and_labels_dropped(image_path):
    ex = run(image_path, f"{ROI_BOX}\nCONNECTED_COMPONENTS\nROI_RESET")
    (part,) = ex.image["components"]
    assert (part["x"], part["y"], part["w"], part["h"]) == RECT
    x, y, w, h = RECT
    assert (part["cx"], part["cy"]) == (x + (w - 1) / 2, y + (h - 1) / 2)
    assert ex.image["component_count"] == 1
    assert "labels" not in ex.image


def test_a_body_that_resizes_the_region_leaves_no_coordinates_behind(image_path):
    ex = run(image_path, f"{ROI_BOX}\nFIND_CONTOURS\nRESIZE 30 25\nROI_RESET")
    assert "contours" not in ex.image


def test_roi_inside_a_command_func(image_path):
    source = f"FUNC FIND_PART\n  {ROI_BOX}\n  FIND_CONTOURS\n  ROI_RESET\nENDFUNC\nFIND_PART\n"
    ex = run(image_path, source)
    assert boxes(ex) == [RECT]


def test_with_block_does_not_leak_region_coordinates_into_the_image(image_path):
    source = ("ALLOC tray 120 80 1 u8 0\nSET tray[20:32, 30:50] 255\nUSE tray\nFIND_CONTOURS\n"
              "SET p &tray[10:60, 20:80]\nWITH *p\n  FIND_CONTOURS\nEND")
    ex = run(image_path, source)
    assert boxes(ex) == [RECT]


def test_contours_found_before_a_break_line_up_with_the_full_image(image_path):
    ex = run(image_path, f"REPEAT 1\n{ROI_BOX}\nFIND_CONTOURS\nBREAK\nROI_RESET\nEND")
    assert boxes(ex) == [RECT]
