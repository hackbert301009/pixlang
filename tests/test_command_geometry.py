"""Every command declares whether it keeps pixel geometry; geometric metadata follows that."""
import numpy as np
import pytest

from pixlang.commands import CommandRegistry, registry

PRESERVES = "preserves"
CHANGES = "changes"

DECLARED = {
    "CALIBRATE": PRESERVES, "CALIBRATE_FROM": PRESERVES, "CALIPER": PRESERVES,
    "FIND_TEMPLATE": PRESERVES, "FIT_CIRCLE": PRESERVES, "FIT_RECT": PRESERVES,
    "LINE_PROFILE": PRESERVES,
    "INFER": PRESERVES, "DRAW_DETECTIONS": PRESERVES, "FILTER_DETECTIONS": PRESERVES,
    "CROP_DETECTION": CHANGES, "DETECTIONS_TO_VARS": PRESERVES, "CLASSIFY_TO_VARS": PRESERVES,
    "ABSDIFF": PRESERVES, "ADAPTIVE_THRESHOLD": PRESERVES, "ADD_ALPHA": PRESERVES,
    "AUTO_CROP": CHANGES, "BITWISE_AND": PRESERVES, "BITWISE_NOT": PRESERVES,
    "BITWISE_OR": PRESERVES, "BITWISE_XOR": PRESERVES, "BIT_PLANE": PRESERVES,
    "BLEND": PRESERVES, "BLOBS": PRESERVES, "BLUR": PRESERVES, "BYTESWAP": PRESERVES, "CANNY": PRESERVES,
    "CHECKPOINT": PRESERVES, "CLAHE": PRESERVES, "COMPARE": PRESERVES,
    "CONNECTED_COMPONENTS": PRESERVES, "CONVERT_DEPTH": PRESERVES,
    "CONVERT_SCALE": PRESERVES, "CROP": CHANGES, "CVT_COLOR": PRESERVES,
    "DILATE": PRESERVES, "DITHER": PRESERVES, "DRAW_BOUNDING_BOXES": PRESERVES,
    "DRAW_BLOBS": PRESERVES, "DRAW_CONTOURS": PRESERVES, "DRAW_TEXT": PRESERVES, "DROP_ALPHA": PRESERVES,
    "EQUALIZE_HIST": PRESERVES, "ERODE": PRESERVES, "EXPORT_C_ARRAY": PRESERVES,
    "EXTRACT_CHANNEL": PRESERVES, "FILTER2D": PRESERVES, "FIND_CONTOURS": PRESERVES,
    "FLIP": CHANGES, "GAMMA": PRESERVES, "GRAYSCALE": PRESERVES, "HEATMAP": PRESERVES,
    "HISTOGRAM_SAVE": PRESERVES, "INVERT": PRESERVES, "IN_RANGE": PRESERVES,
    "LAPLACIAN": PRESERVES, "LOAD": CHANGES, "LOAD_GLOB": CHANGES, "LOAD_RAW": CHANGES,
    "LUT": PRESERVES, "MASK": PRESERVES, "MEDIAN_BLUR": PRESERVES,
    "MERGE_CHANNELS": PRESERVES, "MORPH": PRESERVES, "NORMALIZE": PRESERVES,
    "OVERLAY": PRESERVES, "PAD": CHANGES, "PIPELINE_STATS": PRESERVES,
    "POSTERIZE": PRESERVES, "PRINT_INFO": PRESERVES, "RESIZE": CHANGES,
    "RESIZE_PERCENT": CHANGES, "ROTATE": CHANGES, "ROTATE90": CHANGES, "SAVE": PRESERVES,
    "SAVE_EACH": PRESERVES, "SAVE_RAW": PRESERVES, "SHARPEN": PRESERVES, "SORT_BLOBS": PRESERVES,
    "SHIFT_LEFT": PRESERVES, "SHIFT_RIGHT": PRESERVES, "SOBEL": PRESERVES,
    "STATS": PRESERVES, "SWAP_RB": PRESERVES, "THRESHOLD": PRESERVES,
    "THRESHOLD_OTSU": PRESERVES, "WARP_PERSPECTIVE": CHANGES,
}

CONTOUR = np.array([[[1, 1]], [[5, 1]], [[5, 5]]], np.int32)


def tracked(**fields):
    return {"_image": np.zeros((10, 10), np.uint8), "contours": [CONTOUR], **fields}


def test_every_command_declares_its_geometry():
    assert {i.name: i.geometry for i in registry.list_info()} == DECLARED


def test_a_command_that_declares_nothing_is_treated_as_changing_geometry():
    reg = CommandRegistry()
    reg.register("NOOP")(lambda image: image["_image"].copy())
    assert reg.get_info("NOOP").geometry == CHANGES
    assert "contours" not in reg.invoke("NOOP", tracked(), [])


def test_unknown_geometry_declaration_is_rejected():
    with pytest.raises(ValueError, match="geometry"):
        CommandRegistry().register("BAD", geometry="moves")


@pytest.mark.parametrize("key", ["contours", "components", "component_count", "labels"])
def test_changing_commands_drop_every_geometric_key(key):
    reg = CommandRegistry()
    reg.register("SHIFT", geometry=CHANGES)(lambda image: image["_image"][1:].copy())
    out = reg.invoke("SHIFT", tracked(**{key: [1]}), [])
    assert key not in out


def test_preserving_commands_keep_geometric_metadata_and_other_keys():
    reg = CommandRegistry()
    reg.register("SAME", geometry=PRESERVES)(lambda image: image["_image"] + 1)
    out = reg.invoke("SAME", tracked(colorspace="hsv"), [])
    assert out["contours"][0] is CONTOUR and out["colorspace"] == "hsv"


def test_a_preserving_command_that_changes_the_shape_still_drops_geometry():
    reg = CommandRegistry()
    reg.register("SMALLER", geometry=PRESERVES)(lambda image: image["_image"][:5].copy())
    assert "contours" not in reg.invoke("SMALLER", tracked(), [])


def test_a_changing_command_may_attach_geometry_for_its_own_output():
    fresh = [CONTOUR[:2]]
    reg = CommandRegistry()
    reg.register("REDETECT", geometry=CHANGES)(
        lambda image: {"_image": image["_image"][1:].copy(), "contours": fresh})
    assert reg.invoke("REDETECT", tracked(), [])["contours"] is fresh
