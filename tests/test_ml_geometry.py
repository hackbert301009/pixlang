"""Detections are pixel coordinates: commands that move pixels drop them and ROI moves them."""
import cv2
import numpy as np
import onnx_builders as models
import pytest
from helpers import pxl_path

from pixlang.commands import registry
from pixlang.commands.registry import GEOMETRIC_META_KEYS, translate_geometry
from pixlang.executor import Executor
from pixlang.parser import parse

PERSON_BOX = (320, 320, 320, 160)
ROI_BOX = "ROI 20 10 120 60"
ROI_ORIGIN = (20, 10)
BACKGROUND = [90, 90, 90]


@pytest.fixture
def paths(tmp_path):
    cv2.imwrite(str(tmp_path / "scene.png"), np.full((100, 200, 3), 90, np.uint8))
    models.constant(tmp_path / "m.onnx", models.yolo8([(0, PERSON_BOX, 0.9)]))
    return tmp_path / "scene.png", tmp_path / "m.onnx"


def run(paths, body, tail=""):
    scene, model = paths
    ex = Executor(registry=registry)
    ex.run(parse(f'LOAD "{pxl_path(scene)}"\n{body.replace("MODEL", pxl_path(model))}\n{tail}'))
    return ex


def boxes(ex):
    return [d["bbox"] for d in ex.image["detections"]]


@pytest.mark.parametrize("step", ["BLUR 3", "GRAYSCALE", "DRAW_DETECTIONS", "THRESHOLD 100"])
def test_commands_that_keep_pixels_in_place_keep_the_detections(paths, step):
    ex = run(paths, f'INFER "MODEL"\n{step}', "SET n _.detection_count")
    assert ex.context["vars"]["n"] == 1


@pytest.mark.parametrize("step", ["RESIZE 100 50", "CROP 0 0 50 50", "ROTATE 90", "FLIP 1",
                                  "PAD 4 4 4 4"])
def test_commands_that_move_pixels_drop_the_detections(paths, step):
    ex = run(paths, f'INFER "MODEL"\n{step}', "SET n _.detection_count")
    assert ex.context["vars"]["n"] == 0
    assert "detections" not in ex.image


def test_a_second_infer_replaces_the_first_result(paths):
    ex = run(paths, 'INFER "MODEL" 0.25\nINFER "MODEL" 0.95')
    assert boxes(ex) == []


def test_detections_found_in_a_roi_line_up_with_the_full_image(paths):
    scene, model = paths
    crop = cv2.imread(str(scene))[10:70, 20:140]
    x, y, w, h = registry.invoke("INFER", crop, [str(model)], {})["detections"][0]["bbox"]
    ex = run(paths, f'{ROI_BOX}\nINFER "MODEL"\nROI_RESET')
    assert boxes(ex) == [[x + ROI_ORIGIN[0], y + ROI_ORIGIN[1], w, h]]


def test_a_box_drawn_after_roi_reset_lands_where_the_roi_found_it(paths):
    ex = run(paths, f'{ROI_BOX}\nINFER "MODEL"\nROI_RESET\nDRAW_DETECTIONS 1')
    x, y, w, h = boxes(ex)[0]
    drawn = ex.image["_image"]
    assert drawn[y, x + w // 2].tolist() != BACKGROUND
    assert drawn[y + h // 2, x + w // 2].tolist() == BACKGROUND


def test_detections_from_before_the_roi_are_not_visible_inside_it(paths):
    ex = run(paths, f'INFER "MODEL"\n{ROI_BOX}\nSET inside _.detection_count\nROI_RESET')
    assert ex.context["vars"]["inside"] == 0


def test_detections_from_before_the_roi_survive_a_body_that_finds_none(paths):
    before = run(paths, 'INFER "MODEL"')
    after = run(paths, f'INFER "MODEL"\n{ROI_BOX}\nBLUR 3\nROI_RESET')
    assert boxes(after) == boxes(before)


def test_a_roi_body_that_resizes_the_region_leaves_no_coordinates_behind(paths):
    ex = run(paths, f'{ROI_BOX}\nINFER "MODEL"\nRESIZE 30 30\nROI_RESET')
    assert "detections" not in ex.image


def test_translate_geometry_moves_boxes_and_leaves_the_original_alone():
    original = [{"class_id": 0, "label": "person", "confidence": 0.9, "bbox": [5, 6, 7, 8]}]
    moved = translate_geometry({"detections": original, "inference": {"ms": 1}}, 10, 20)
    assert moved["detections"] == [{**original[0], "bbox": [15, 26, 7, 8]}]
    assert original[0]["bbox"] == [5, 6, 7, 8]
    assert moved["inference"] == {"ms": 1}


def test_detections_are_among_the_geometric_keys():
    assert "detections" in GEOMETRIC_META_KEYS
