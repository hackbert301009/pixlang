"""FILTER_DETECTIONS, DRAW_DETECTIONS, CROP_DETECTION and DETECTIONS_TO_VARS on a given list."""
import math

import numpy as np
import pytest

from pixlang.commands import registry
from pixlang.commands.ml import box_color

PERSON = {"class_id": 0, "label": "person", "confidence": 0.9, "bbox": [20, 30, 40, 50]}
DOG = {"class_id": 16, "label": "dog", "confidence": 0.7, "bbox": [100, 40, 30, 30]}
CAT = {"class_id": 15, "label": "Cat", "confidence": 0.4, "bbox": [150, 60, 20, 20]}
HEIGHT, WIDTH = 120, 200
FLAT_BACKGROUND = 128
TEXT_CONTRAST = 40              # luminance the text must differ from the chip by


def scene(detections=(PERSON, DOG, CAT), dtype=np.uint8, channels=3):
    shape = (HEIGHT, WIDTH) if channels == 1 else (HEIGHT, WIDTH, channels)
    pixels = np.random.default_rng(0).integers(0, 200, shape).astype(dtype)
    return {"_image": pixels, "detections": [dict(d) for d in detections]}


def flat_scene(detections):
    return {"_image": np.full((HEIGHT, WIDTH, 3), 128, np.uint8), "detections": detections}


def labels(result):
    return [d["label"] for d in result["detections"]]


@pytest.mark.parametrize("wanted, expected", [
    ("person", ["person"]), ("PERSON", ["person"]), ("cat", ["Cat"]), ("16", ["dog"]),
    ("*", ["person", "dog", "Cat"]), ("bird", [])])
def test_filter_keeps_a_label_or_class_id_ignoring_case(wanted, expected):
    assert labels(registry.invoke("FILTER_DETECTIONS", scene(), [wanted], {})) == expected


def test_filter_applies_a_minimum_confidence():
    result = registry.invoke("FILTER_DETECTIONS", scene(), ["*", 0.5], {})
    assert labels(result) == ["person", "dog"]


def test_filter_does_not_touch_the_pixels_or_the_input_list():
    image = scene()
    result = registry.invoke("FILTER_DETECTIONS", image, ["dog"], {})
    assert np.array_equal(result["_image"], image["_image"])
    assert len(image["detections"]) == 3


def test_commands_that_need_detections_say_how_to_get_them():
    bare = np.zeros((10, 10, 3), np.uint8)
    for name, args in [("FILTER_DETECTIONS", ["*"]), ("DRAW_DETECTIONS", []),
                       ("CROP_DETECTION", []), ("DETECTIONS_TO_VARS", [])]:
        with pytest.raises(ValueError, match=rf"\[{name}\] the image has no detections: run INFER"):
            registry.invoke(name, bare, args, {"vars": {}})


def test_draw_outlines_every_box_in_its_class_colour():
    image = scene()
    out = registry.invoke("DRAW_DETECTIONS", image, [2], {})["_image"]
    x, y, w, h = PERSON["bbox"]
    assert tuple(out[y + h // 2, x]) == box_color(0)
    assert tuple(out[y + h, x + w // 2]) == box_color(0)
    x, y, w, h = DOG["bbox"]
    assert tuple(out[y + h - 3, x + w]) == box_color(16)       # below the cat's chip, whose width depends on OpenCV's font metrics
    assert box_color(0) != box_color(16) != box_color(15)
    assert np.array_equal(out[60:, :10], image["_image"][60:, :10])


def chip_colours(out):
    x, y, _, _ = PERSON["bbox"]
    # tall and wide enough for the chip in every OpenCV release; text metrics differ between 4.x and 5.x
    window = out[max(0, y - 40):y - 1, x + 1:x + 90].reshape(-1, 3)
    return {tuple(int(v) for v in p) for p in window if not (p == FLAT_BACKGROUND).all()}


def luminance(bgr):
    blue, green, red = bgr
    return 0.114 * blue + 0.587 * green + 0.299 * red


def test_draw_puts_a_filled_label_chip_above_the_box():
    out = registry.invoke("DRAW_DETECTIONS", flat_scene([PERSON]), [2], {})["_image"]
    x, y, _, _ = PERSON["bbox"]
    chip = out[y - 14:y - 2, x + 1:x + 60].reshape(-1, 3)
    assert (chip == box_color(0)).all(axis=1).mean() > 0.4
    assert not (chip == 128).all(axis=1).any(), "the chip should cover what is behind it"


@pytest.mark.parametrize("class_id, text_is_white", [
    (0, True),                  # red: dark enough for white text
    (2, False)])                # light green: black text
def test_chip_text_is_white_on_dark_colours_and_black_on_light_ones(class_id, text_is_white):
    detection = {**PERSON, "class_id": class_id}
    colours = chip_colours(registry.invoke("DRAW_DETECTIONS", flat_scene([detection]), [2], {})["_image"])
    fill = luminance(box_color(class_id))
    lightest, darkest = max(map(luminance, colours)), min(map(luminance, colours))
    # anti-aliased strokes are only close to the text colour; how close depends on OpenCV's rasteriser
    if text_is_white:
        assert lightest > fill + TEXT_CONTRAST and darkest > fill - 1
    else:
        assert darkest < fill - TEXT_CONTRAST and lightest < fill + 1


def test_a_box_at_the_top_edge_puts_the_chip_inside():
    detection = {**PERSON, "bbox": [20, 0, 40, 50]}
    out = registry.invoke("DRAW_DETECTIONS", scene([detection]), [2], {})["_image"]
    assert tuple(out[3, 25]) == box_color(0)


def test_draw_skips_detections_below_min_conf():
    out = registry.invoke("DRAW_DETECTIONS", scene(), [2, 0.8], {})["_image"]
    x, y, w, h = DOG["bbox"]
    assert tuple(out[y + h // 2, x + w]) != box_color(16)
    assert tuple(out[PERSON["bbox"][1] + 10, PERSON["bbox"][0]]) == box_color(0)


def test_draw_converts_gray_to_colour_and_keeps_the_detections():
    result = registry.invoke("DRAW_DETECTIONS", scene(channels=1), [], {})
    assert result["_image"].shape == (HEIGHT, WIDTH, 3)
    assert len(result["detections"]) == 3


def test_draw_keeps_the_alpha_channel_opaque_under_the_boxes():
    image = scene(channels=4)
    image["_image"][..., 3] = 77
    out = registry.invoke("DRAW_DETECTIONS", image, [2], {})["_image"]
    x, y, w, h = PERSON["bbox"]
    assert out.shape[2] == 4
    assert tuple(out[y + h // 2, x][:3]) == box_color(0) and out[y + h // 2, x][3] == 255
    assert out[0, 0, 3] == 77


def test_draw_scales_colours_to_sixteen_bit_images():
    out = registry.invoke("DRAW_DETECTIONS", scene(dtype=np.uint16), [2], {})["_image"]
    x, y, w, h = PERSON["bbox"]
    assert out.dtype == np.uint16
    assert tuple(out[y + h // 2, x]) == tuple(c * 257 for c in box_color(0))


def test_draw_scales_colours_to_float_images():
    image = scene(dtype=np.float32)
    image["_image"] /= 255
    out = registry.invoke("DRAW_DETECTIONS", image, [2], {})["_image"]
    x, y, w, h = PERSON["bbox"]
    assert np.allclose(out[y + h // 2, x], np.array(box_color(0)) / 255)


def test_draw_rejects_a_thickness_below_one():
    with pytest.raises(ValueError, match=r"\[DRAW_DETECTIONS\] thickness must be >= 1"):
        registry.invoke("DRAW_DETECTIONS", scene(), [0], {})


def test_crop_takes_the_most_confident_detection_by_default():
    image = scene()
    out = registry.invoke("CROP_DETECTION", image, [], {})
    x, y, w, h = PERSON["bbox"]
    assert np.array_equal(out["_image"], image["_image"][y:y + h, x:x + w])


def test_crop_by_rank_and_padding_is_clamped_to_the_image():
    image = scene([PERSON, {**DOG, "bbox": [190, 110, 10, 10]}])
    out = registry.invoke("CROP_DETECTION", image, [1, 25], {})["_image"]
    assert out.shape == (35, 35, 3)
    assert np.array_equal(out, image["_image"][85:, 165:])


def test_crop_drops_the_detections_because_the_pixels_moved():
    assert "detections" not in registry.invoke("CROP_DETECTION", scene(), [], {})


@pytest.mark.parametrize("detections, message", [
    ([], "the image has no detections"), ([PERSON], "index 1 asked for, but the image has only 1")])
def test_crop_explains_a_missing_detection(detections, message):
    with pytest.raises(ValueError, match=message):
        registry.invoke("CROP_DETECTION", scene(detections), [1] if detections else [], {})


def test_crop_refuses_a_negative_padding():
    with pytest.raises(ValueError, match="must be >= 0"):
        registry.invoke("CROP_DETECTION", scene(), [0, -1], {})


def test_variables_describe_the_best_detection():
    ctx = {"vars": {}}
    registry.invoke("DETECTIONS_TO_VARS", scene([DOG, PERSON, CAT]), [], ctx)
    assert ctx["vars"] == {
        "det_count": 3, "det_best_conf": 0.9, "det_best_label": "person",
        "det_best_x": 20, "det_best_y": 30, "det_best_w": 40, "det_best_h": 50}


def test_variables_take_a_prefix():
    ctx = {"vars": {}}
    registry.invoke("DETECTIONS_TO_VARS", scene([DOG]), ["pet"], ctx)
    assert ctx["vars"]["pet_count"] == 1 and ctx["vars"]["pet_best_label"] == "dog"
    assert not [k for k in ctx["vars"] if k.startswith("det_")]


def test_with_nothing_detected_the_numbers_are_nan_and_the_label_empty():
    ctx = {"vars": {}}
    registry.invoke("DETECTIONS_TO_VARS", scene([]), [], ctx)
    v = ctx["vars"]
    assert v["det_count"] == 0 and v["det_best_label"] == ""
    best = ("conf", "x", "y", "w", "h")
    assert all(math.isnan(v[f"det_best_{name}"]) for name in best)
    assert set(v) == {"det_count", "det_best_label"} | {f"det_best_{name}" for name in best}


def test_the_names_that_are_nan_say_why():
    ctx = {"vars": {}}
    registry.invoke("DETECTIONS_TO_VARS", scene([]), ["pet"], ctx)
    assert ctx["missing_reasons"]["pet_best_w"] == "nothing was detected"


def test_a_prefix_that_is_not_a_name_is_refused():
    with pytest.raises(ValueError, match="invalid variable prefix"):
        registry.invoke("DETECTIONS_TO_VARS", scene(), ["a b"], {"vars": {}})


def test_the_image_passes_through_unchanged():
    image = scene()
    assert registry.invoke("DETECTIONS_TO_VARS", image, [], {"vars": {}}) is image
