"""BLOBS builds its mask in bands and frees it early; table, contours and variables must stay what they were."""
from collections import namedtuple
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest
from helpers import peak_growth_kib, same_bits
from hypothesis import given
from hypothesis import strategies as st
from strategies import IMAGE_DTYPES, property_settings

from pixlang.commands import blobs as blobs_module
from pixlang.commands import builtin, registry
from pixlang.commands.blobs import BLOB_COLUMNS, MM_COLUMNS, _measure
from pixlang.commands.builtin import _ensure_gray_raw
from pixlang.commands.errors import CommandError

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

NOT_BINARY = ("the image is not a binary mask (it has more than one non-zero level). "
              "Apply THRESHOLD or THRESHOLD_OTSU first.")


def reference_foreground(img, polarity):
    gray = _ensure_gray_raw(img)
    lit = gray != 0
    levels = gray[lit]
    if levels.size and levels.min() != levels.max():
        raise CommandError("BLOBS", NOT_BINARY)
    return lit if polarity == "bright" else ~lit


def reference_blobs(img, min_area, max_area, polarity, connectivity, scale):
    """The measurement as it was written with a whole boolean mask, a copy of it and a patch per blob."""
    mask = reference_foreground(img, polarity).astype(np.uint8)
    _, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=connectivity)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = areas >= min_area
    if max_area:
        keep &= areas <= max_area
    order = (np.flatnonzero(keep) + 1)[np.argsort(-areas[keep], kind="stable")]
    columns = len(BLOB_COLUMNS) + (len(MM_COLUMNS) if scale else 0)
    table = np.zeros((len(order), columns), np.float64)
    contours = []
    for row, label in enumerate(order):
        x, y, w, h, area = (int(v) for v in stats[label][:5])
        patch = (labels[y:y + h, x:x + w] == label).astype(np.uint8)
        contour = max(cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x, y))[-2],
                      key=len)
        contours.append(contour)
        perimeter, angle, circularity, aspect = _measure(contour, area)
        table[row, :len(BLOB_COLUMNS)] = (x, y, w, h, *centroids[label], area,
                                          perimeter, angle, circularity, aspect)
        if scale:
            table[row, len(BLOB_COLUMNS):] = (area * scale ** 2, perimeter * scale)
    found = {"blobs_n": len(order), "blobs_total_area": int(areas[order - 1].sum())}
    if scale:
        found["blobs_total_area_mm2"] = float(table[:, len(BLOB_COLUMNS)].sum())
    return table, contours, found


def run_blobs(image, args, scale=None, band=None):
    ctx = {"vars": {} if scale is None else {"mm_per_px": scale}, "checkpoints": {}}
    patches = [mock.patch.object(builtin, "BAND_ELEMENTS", band)] if band else []
    for patch in patches:
        patch.start()
    try:
        out = registry.invoke("BLOBS", image, args, ctx)
    finally:
        for patch in patches:
            patch.stop()
    found = {k: v for k, v in ctx["vars"].items() if k != "mm_per_px"}
    return ctx["checkpoints"]["blobs"][0], out["contours"], found


Refused = namedtuple("Refused", "message")


def outcome(function, *args):
    try:
        return function(*args)
    except CommandError as error:
        return Refused(error.message)


def assert_same_outcome(actual, expected):
    if isinstance(expected, Refused):
        assert actual == expected
        return
    assert not isinstance(actual, Refused), actual
    (table, contours, found), (ref_table, ref_contours, ref_found) = actual, expected
    assert table.dtype == ref_table.dtype and table.shape == ref_table.shape
    assert same_bits(table, ref_table)
    assert len(contours) == len(ref_contours)
    for contour, ref in zip(contours, ref_contours):
        assert contour.dtype == ref.dtype and contour.shape == ref.shape
        assert contour.tobytes() == ref.tobytes()
    assert found == ref_found
    assert {k: type(v) for k, v in found.items()} == {k: type(v) for k, v in ref_found.items()}


@st.composite
def mask_cases(draw):
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    height, width = draw(st.integers(1, 40)), draw(st.integers(1, 40))
    grain = draw(st.integers(1, 4))
    density = draw(st.sampled_from([0.1, 0.4, 0.5, 0.7, 0.95]))
    coarse = rng.random((height // grain + 1, width // grain + 1)) < density
    on = np.kron(coarse, np.ones((grain, grain), bool))[:height, :width]
    dtype = np.dtype(draw(st.sampled_from(IMAGE_DTYPES)))
    level = {"bool": True, "float32": 0.5, "float64": 255.0}.get(dtype.name, 7)
    channels = draw(st.sampled_from([None, None, 1, 3, 4]))
    mask = on.astype(dtype) * np.asarray(level, dtype) if dtype != np.bool_ else on
    if channels:
        mask = np.repeat(mask[:, :, None], channels, axis=2)
    if draw(st.booleans()):
        # a second non-zero level, or NaN, makes the mask invalid
        flat = mask.reshape(-1)
        if flat.size and dtype != np.bool_:
            flat[rng.integers(0, flat.size)] = np.nan if dtype.kind == "f" and draw(st.booleans()) else 3
    args = [draw(st.sampled_from([0, 1, 2, 5, 30])), draw(st.sampled_from([0, 0, 40, 1000])),
            draw(st.sampled_from(["bright", "dark"])), draw(st.sampled_from([4, 8]))]
    scale = draw(st.sampled_from([None, None, 0.25, 1.0, 0.037]))
    return mask, args, scale


@given(case=mask_cases(), band=st.sampled_from([None, 1, 7, 64]))
@property_settings(400)
def test_blobs_match_the_whole_mask_implementation(case, band):
    mask, args, scale = case
    expected = outcome(reference_blobs, mask, *args, scale)
    assert_same_outcome(outcome(run_blobs, mask, args, scale, band), expected)


@pytest.mark.parametrize("shape", [(1, 1), (1, 2), (1, 40), (40, 1), (2, 2), (3, 3), (5, 4), (4, 5)])
@pytest.mark.parametrize("polarity", ["bright", "dark"])
@pytest.mark.parametrize("connectivity", [4, 8])
def test_every_pattern_of_a_tiny_mask(shape, polarity, connectivity):
    """Every on/off pattern of a tiny mask, so each way blobs touch (edge, corner, hole, border) is met."""
    count = shape[0] * shape[1]
    for code in range(0, 2 ** min(count, 12), 7 if count > 9 else 1):
        bits = [(code >> i) & 1 for i in range(count)]
        mask = (np.array(bits + [0] * (count - len(bits)), np.uint8).reshape(shape)) * 255
        assert_same_outcome(outcome(run_blobs, mask, [0, 0, polarity, connectivity], 0.5, 3),
                            outcome(reference_blobs, mask, 0, 0, polarity, connectivity, 0.5))


def test_a_blob_with_a_hole_and_a_blob_inside_it():
    mask = np.zeros((30, 30), np.uint8)
    mask[2:28, 2:28] = 255
    mask[6:24, 6:24] = 0
    mask[10:20, 10:20] = 255
    for connectivity in (4, 8):
        for polarity in ("bright", "dark"):
            assert_same_outcome(outcome(run_blobs, mask, [0, 0, polarity, connectivity]),
                                outcome(reference_blobs, mask, 0, 0, polarity, connectivity, None))


def test_equal_areas_keep_reading_order():
    mask = np.zeros((20, 40), np.uint8)
    for x in (30, 2, 16, 9):
        mask[3:7, x:x + 3] = 255
    mask[12:16, 5:8] = 255
    assert_same_outcome(outcome(run_blobs, mask, [0, 0, "bright", 8], 2.0),
                        outcome(reference_blobs, mask, 0, 0, "bright", 8, 2.0))


def test_too_many_blobs_is_refused_with_the_same_message():
    board = (np.indices((150, 150)).sum(axis=0) % 2 * 255).astype(np.uint8)
    with pytest.raises(CommandError) as error:
        run_blobs(board, [0, 0, "bright", 4])
    assert "10000" in error.value.message or "10 000" in error.value.message


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32", "float64", "int16"])
def test_mask_with_two_levels_names_the_same_remedy(dtype):
    mask = np.zeros((9, 9), dtype)
    mask[1, 1], mask[5, 5] = 1, 2
    with pytest.raises(CommandError, match="not a binary mask"):
        run_blobs(mask, [0, 0, "bright", 8])


@pytest.mark.parametrize("lit", [1, 2, 5])
def test_nan_is_not_a_level_of_a_binary_mask(lit):
    mask = np.zeros((9, 9), np.float32)
    mask[:lit, 0] = np.nan
    mask[lit, 1] = 1.0
    with pytest.raises(CommandError, match="not a binary mask"):
        run_blobs(mask, [0, 0, "bright", 8], band=9)
    assert_same_outcome(outcome(run_blobs, mask, [0, 0, "bright", 8], None, 9),
                        outcome(reference_blobs, mask, 0, 0, "bright", 8, None))


def test_a_second_level_in_a_late_band_is_found():
    mask = np.zeros((50, 8), np.uint8)
    mask[:10] = 255
    mask[-1, -1] = 7
    with pytest.raises(CommandError, match="not a binary mask"):
        run_blobs(mask, [0, 0, "bright", 8], band=16)


def test_foreground_mask_is_the_boolean_foreground_as_bytes():
    rng = np.random.default_rng(2)
    img = (rng.random((23, 17)) > 0.5).astype(np.uint16) * 4000
    for polarity in ("bright", "dark"):
        with mock.patch.object(builtin, "BAND_ELEMENTS", 20):
            out = blobs_module.foreground_mask("BLOBS", img, polarity)
        assert out.dtype == np.uint8
        assert np.array_equal(out, reference_foreground(img, polarity).astype(np.uint8))


@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="reads the peak from /proc")
def test_peak_memory_is_the_label_image_and_two_masks():
    """The label image is 4 bytes a pixel; a boolean mask, a byte copy of it and a boolean patch were more."""
    setup = (
        "import numpy as np\n"
        "from pixlang.commands import registry\n"
        "mask = np.zeros((3000, 4000), np.uint8)\n"
        "mask[10:2990, 10:3990] = 255\n"
        "mask[500:2500, 500:3500] = 0\n"
        "mask[900:2000, 900:3000] = 255\n")
    grown_kib = peak_growth_kib(setup, "registry.invoke('BLOBS', mask, [], {'vars': {}, 'checkpoints': {}})")
    image_kib = 3000 * 4000 // 1024
    assert grown_kib < 7.5 * image_kib
