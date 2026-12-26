"""BLEND and OVERLAY work in row bands; the result must stay bit for bit what whole-image arithmetic gave."""
import subprocess
import sys
import threading
from unittest import mock

import cv2
import numpy as np
import pytest
from hypothesis import given
from strategies import blend_cases, edge_image, property_settings

from pixlang.commands import builtin, registry
from pixlang.commands.cancel import CANCEL_KEY, RunCancelled
from pixlang.commands.errors import CommandError
from pixlang.commands.image import cast, merge_alpha, split_alpha, to_float01, unwrap, value_max
from pixlang.commands.limits import ArrayLimits, enforce

MODES = builtin.BLEND_MODES

# NaN and infinity in the images are the point; the warnings they raise are the same for both sides.
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def reference_match(img, n):
    if img.ndim == 3 and img.shape[2] == n or n == 1 and img.ndim == 2:
        return img
    color, alpha = split_alpha(img)
    if color.ndim == 2:
        color = np.stack([color] * 3, axis=-1)
    return color


def reference_operands(current, layer):
    base_color, base_alpha = split_alpha(current)
    layer_color, _ = split_alpha(layer)
    n = 3 if (base_color.ndim == 3 or layer_color.ndim == 3) else 1
    base_color = reference_match(base_color, n)
    layer_color = reference_match(layer_color, n)
    if layer_color.shape[:2] != base_color.shape[:2]:
        b = cv2.resize(to_float01(layer_color), (base_color.shape[1], base_color.shape[0]),
                       interpolation=cv2.INTER_LINEAR)
    else:
        b = to_float01(layer_color)
    return to_float01(base_color), b, base_alpha, base_color


def reference_from_float(values, like):
    values = np.clip(values, 0.0, 1.0)
    return cast(values * value_max(like), like.dtype)


def reference_blend(current, layer, alpha, mode):
    """The whole-image computation the commands used before they were banded."""
    a, b, base_alpha, like = reference_operands(current, layer)
    al = float(alpha)
    if mode == "normal":
        result = al * b + (1.0 - al) * a
    elif mode == "difference":
        result = np.abs(a - b)
    elif mode == "multiply":
        result = al * (a * b) + (1.0 - al) * a
    elif mode == "screen":
        result = 1.0 - (1.0 - a) * (1.0 - b)
        result = al * result + (1.0 - al) * a
    elif mode == "add":
        result = np.clip(a + al * b, 0, 1)
    elif mode == "lighten":
        result = al * np.maximum(a, b) + (1.0 - al) * a
    else:
        result = al * np.minimum(a, b) + (1.0 - al) * a
    return merge_alpha(reference_from_float(result, like), base_alpha)


def run(name, current, layer, args, band=None):
    ctx = {"checkpoints": {"layer": (layer, {})}, "vars": {}}
    patches = [mock.patch.object(builtin, "BAND_ELEMENTS", band)] if band else []
    for patch in patches:
        patch.start()
    try:
        out, _ = unwrap(registry.invoke(name, current, ["layer", *args], ctx))
    finally:
        for patch in patches:
            patch.stop()
    return out


def assert_same_bits(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("band", [1, 7, 64, 100_000])
@given(case=blend_cases())
@property_settings(60)
def test_blend_matches_whole_image_arithmetic(band, case):
    current, saved, alpha = case
    for mode in MODES:
        expected = reference_blend(current, saved, alpha, mode)
        assert_same_bits(run("BLEND", current, saved, [alpha, mode], band), expected)


@pytest.mark.parametrize("band", [1, 5, 100_000])
@given(case=blend_cases())
@property_settings(60)
def test_overlay_matches_whole_image_arithmetic(band, case):
    current, saved, alpha = case
    expected = reference_blend(current, saved, alpha, "normal")
    assert_same_bits(run("OVERLAY", current, saved, [alpha], band), expected)


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32", "float64"])
@pytest.mark.parametrize("channels", [None, 3, 4])
@pytest.mark.parametrize("mode", MODES)
def test_sizes_around_the_band_height(dtype, channels, mode):
    """One row, one column and a height one off a multiple of the band all end on a short or a full band."""
    rng = np.random.default_rng(3)
    for height, width in [(1, 17), (17, 1), (7, 5), (8, 5), (9, 5), (6, 5), (1, 1)]:
        shape = (height, width) if channels is None else (height, width, channels)
        current = edge_image(rng, dtype, shape)
        saved = edge_image(rng, dtype, shape)
        row_elements = width * (channels or 1)
        band = 4 * row_elements
        expected = reference_blend(current, saved, 0.37, mode)
        assert_same_bits(run("BLEND", current, saved, [0.37, mode], band), expected)


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32", "float64"])
def test_blend_of_a_gray_layer_onto_colour_and_back(dtype):
    rng = np.random.default_rng(4)
    colour = edge_image(rng, dtype, (11, 6, 3))
    gray = edge_image(rng, dtype, (11, 6))
    for current, saved in ((colour, gray), (gray, colour)):
        for mode in MODES:
            assert_same_bits(run("BLEND", current, saved, [0.6, mode], 13),
                             reference_blend(current, saved, 0.6, mode))


def test_float_scale_comes_from_the_whole_image_not_the_band():
    """A float image counts as 0 to 255 when anything in it exceeds 1; a band that holds no such pixel must agree."""
    current = np.zeros((20, 4, 3), dtype=np.float32)
    current[-1, -1, -1] = 200.0
    saved = np.full((20, 4, 3), 0.25, dtype=np.float32)
    assert_same_bits(run("BLEND", current, saved, [0.5, "normal"], 12),
                     reference_blend(current, saved, 0.5, "normal"))


def test_alpha_channel_is_kept_untouched():
    rng = np.random.default_rng(5)
    current = edge_image(rng, "uint8", (9, 5, 4))
    saved = edge_image(rng, "uint8", (9, 5, 3))
    out = run("BLEND", current, saved, [0.5, "screen"], 10)
    assert np.array_equal(out[:, :, 3], current[:, :, 3])


def test_unknown_mode_is_refused_before_any_work():
    current = np.zeros((4, 4, 3), np.uint8)
    with pytest.raises(CommandError, match="Valid: normal"):
        registry.invoke("BLEND", current, ["layer", 0.5, "bogus"],
                        {"checkpoints": {"layer": (current, {})}})


def test_cancel_is_polled_between_bands():
    current = np.zeros((40, 8, 3), np.uint8)
    cancel = threading.Event()
    calls = []

    def poll(ctx):
        calls.append(1)
        if len(calls) == 3:
            cancel.set()
        if cancel.is_set():
            raise RunCancelled("stop")

    ctx = {"checkpoints": {"layer": (current, {})}, CANCEL_KEY: cancel}
    with mock.patch.object(builtin, "BAND_ELEMENTS", 24), mock.patch.object(builtin, "check_cancel", poll):
        with pytest.raises(RunCancelled):
            registry.invoke("BLEND", current, ["layer", 0.5, "normal"], ctx)
    assert len(calls) == 3


def test_live_buffer_limit_is_checked_before_the_result_is_allocated():
    current = np.zeros((64, 64, 3), np.uint8)
    limits = ArrayLimits(max_total_bytes=current.nbytes * 2)
    ctx = {"checkpoints": {"layer": (current.copy(), {})}}
    with enforce(limits), mock.patch.object(np, "empty", side_effect=AssertionError("allocated")):
        with pytest.raises(CommandError, match="live buffers would hold"):
            registry.invoke("OVERLAY", current, ["layer", 0.5], ctx)


def test_peak_memory_is_a_few_times_the_image():
    """Whole-image float copies cost 28 times a colour image; banding keeps the extra near one."""
    script = (
        "import numpy as np, resource, sys\n"
        "from pixlang.commands import registry\n"
        "rng = np.random.default_rng(0)\n"
        "cur = rng.integers(0, 256, (2000, 2500, 3), dtype=np.uint8)\n"
        "sav = rng.integers(0, 256, (2000, 2500, 3), dtype=np.uint8)\n"
        "before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "registry.invoke(sys.argv[1], cur, ['a', 0.5], {'checkpoints': {'a': (sav, {})}})\n"
        "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before)\n")
    for name in ("BLEND", "OVERLAY"):
        grown_kib = int(subprocess.run([sys.executable, "-c", script, name], capture_output=True, text=True,
                                       check=True).stdout)
        image_kib = 2000 * 2500 * 3 // 1024
        assert grown_kib < 3 * image_kib
