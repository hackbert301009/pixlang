"""COMPARE builds its float arrays band by band; metrics and diff image must stay bit for bit what whole-image arithmetic gave."""
import io
import subprocess
import sys
import threading
from contextlib import redirect_stdout
from unittest import mock

import cv2
import numpy as np
import pytest
from helpers import reference_match, same_bits
from hypothesis import given
from strategies import blend_cases, edge_image, property_settings

from pixlang.commands import builtin, registry
from pixlang.commands.cancel import CANCEL_KEY, RunCancelled
from pixlang.commands.errors import CommandError
from pixlang.commands.image import cast, split_alpha, to_float01
from pixlang.commands.limits import ArrayLimits, enforce

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def reference_compare(current, saved):
    """The whole-image computation COMPARE used before it was banded: (psnr, mad, diff image)."""
    a = to_float01(reference_match(split_alpha(current)[0], 3))
    b = to_float01(reference_match(split_alpha(saved)[0], 3))
    if b.shape[:2] != a.shape[:2]:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    diff_f = np.abs(a - b)
    mse = float(np.mean(diff_f ** 2))
    psnr = 100.0 if mse < 1e-12 else 10 * np.log10(1.0 / mse)
    mad = float(np.mean(diff_f)) * 255.0
    diff = cast(np.clip(diff_f * 4 * 255, 0, 255), np.uint8)
    return psnr, mad, cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)


def compare(current, saved, band=None):
    ctx = {"checkpoints": {"layer": (saved, {})}}
    out = io.StringIO()
    with mock.patch.object(builtin, "BAND_ELEMENTS", band or builtin.BAND_ELEMENTS), redirect_stdout(out):
        result = builtin._compare_images(current, saved, ctx)
        registry.invoke("COMPARE", current, ["layer"], ctx)
    return result, ctx["checkpoints"]["diff"][0], out.getvalue()


def assert_same_result(actual, expected):
    for got, want in zip(actual[:2], expected[:2]):
        assert same_bits(np.float64(got), np.float64(want))
    diff = actual[2]
    assert diff.dtype == expected[2].dtype and diff.shape == expected[2].shape
    assert same_bits(diff, expected[2])


@pytest.mark.parametrize("band", [1, 7, 64, 100_000])
@given(case=blend_cases())
@property_settings(80)
def test_compare_matches_whole_image_arithmetic(band, case):
    current, saved, _ = case
    expected = reference_compare(current, saved)
    result, stored_diff, printed = compare(current, saved, band)
    assert_same_result(result, expected)
    assert same_bits(stored_diff, expected[2])
    assert f"PSNR : {expected[0]:7.2f} dB" in printed
    assert f"MAD  : {expected[1]:7.2f}" in printed


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32", "float64"])
@pytest.mark.parametrize("channels", [None, 3, 4])
def test_sizes_around_the_band_height(dtype, channels):
    rng = np.random.default_rng(6)
    for height, width in [(1, 17), (17, 1), (7, 5), (8, 5), (9, 5), (6, 5), (1, 1)]:
        shape = (height, width) if channels is None else (height, width, channels)
        current = edge_image(rng, dtype, shape)
        saved = edge_image(rng, dtype, shape)
        band = 4 * width * (channels or 3)
        assert_same_result(compare(current, saved, band)[0], reference_compare(current, saved))


def test_identical_images_give_the_perfect_score():
    image = edge_image(np.random.default_rng(7), "uint8", (9, 5, 3))
    psnr, mad, diff = compare(image, image.copy(), 20)[0]
    assert (psnr, mad) == (100.0, 0.0) and not diff.any()


def test_float_scale_comes_from_the_whole_image_not_the_band():
    current = np.zeros((20, 4, 3), dtype=np.float32)
    current[-1, -1, -1] = 200.0
    saved = np.full((20, 4, 3), 0.25, dtype=np.float32)
    assert_same_result(compare(current, saved, 12)[0], reference_compare(current, saved))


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
            registry.invoke("COMPARE", current, ["layer"], ctx)
    assert len(calls) == 3
    assert "diff" not in ctx["checkpoints"]


def test_live_buffer_limit_is_checked_before_the_arrays_are_allocated():
    current = np.zeros((64, 64, 3), np.uint8)
    limits = ArrayLimits(max_total_bytes=current.nbytes * 2)
    ctx = {"checkpoints": {"layer": (current.copy(), {})}}
    with enforce(limits), mock.patch.object(np, "empty", side_effect=AssertionError("allocated")):
        with pytest.raises(CommandError, match="live buffers would hold"):
            registry.invoke("COMPARE", current, ["layer"], ctx)


def test_peak_memory_is_a_few_times_the_image():
    """Float copies of both images and their difference cost 24 times a colour image; one float32 difference is 4 times.

    The bound is 6 times and not the 4.5 times measured on current NumPy: Python 3.9 with the oldest
    supported NumPy peaks near 5.1 times, and anything under 6 is still four times better than before.
    """
    script = (
        "import numpy as np, resource\n"
        "from pixlang.commands import registry\n"
        "rng = np.random.default_rng(0)\n"
        "cur = rng.integers(0, 256, (2000, 2500, 3), dtype=np.uint8)\n"
        "sav = rng.integers(0, 256, (2000, 2500, 3), dtype=np.uint8)\n"
        "before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "registry.invoke('COMPARE', cur, ['a'], {'checkpoints': {'a': (sav, {})}})\n"
        "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before)\n")
    stdout = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True).stdout
    grown_kib = int(stdout.split()[-1])
    assert grown_kib < 6 * (2000 * 2500 * 3 // 1024)
