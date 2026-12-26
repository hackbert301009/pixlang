"""DITHER keeps only the running error of the rows in flight; the result must stay what a whole-image buffer gave."""
import subprocess
import sys
from unittest import mock

import numpy as np
import pytest
from helpers import same_bits
from hypothesis import given
from hypothesis import strategies as st
from strategies import IMAGE_DTYPES, edge_image, property_settings

from pixlang.commands import registry
from pixlang.commands.image import cast, merge_alpha, split_alpha, value_max
from pixlang.commands.lowlevel import floyd_steinberg

# NaN and infinity in the images are the point; the warnings they raise are the same for both sides.
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

LEVELS = (2, 3, 4, 16, 255, 256, 1000, 65536)
SIZES = [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 19), (2, 1), (3, 1), (4, 1), (19, 1),
         (2, 2), (3, 3), (4, 4), (5, 4), (4, 5), (6, 9), (9, 6), (17, 13)]


def reference_floyd_steinberg(img, levels=2):
    """The version that held the image and its result as whole float64 arrays."""
    squeeze = img.ndim == 2
    src = img[:, :, None] if squeeze else img
    h, w, c = src.shape
    top = float(value_max(src))
    step = top / (levels - 1)
    buf = np.zeros((h + 1, w + 2, c), np.float64)
    buf[:h, 1:w + 1] = src
    out = np.empty((h, w, c), np.float64)
    ys_all = np.arange(h)
    for t in range(w + 2 * (h - 1)):
        y0 = max(0, (t - w + 2) // 2)
        y1 = min(h - 1, t // 2)
        if y0 > y1:
            continue
        ys = ys_all[y0:y1 + 1]
        xs = t - 2 * ys
        old = buf[ys, xs + 1]
        new = np.clip(np.rint(old / step) * step, 0, top)
        out[ys, xs] = new
        err = old - new
        buf[ys, xs + 2] += err * (7 / 16)
        buf[ys + 1, xs] += err * (3 / 16)
        buf[ys + 1, xs + 1] += err * (5 / 16)
        buf[ys + 1, xs + 2] += err * (1 / 16)
    out = cast(out, src.dtype)
    return out[:, :, 0] if squeeze else out


def outcome(function, *args):
    try:
        return function(*args)
    except (ValueError, TypeError) as error:
        return type(error), str(error)


def assert_same_outcome(actual, expected):
    if isinstance(expected, tuple):
        assert actual == expected
        return
    assert isinstance(actual, np.ndarray)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert same_bits(actual, expected)


@st.composite
def dither_cases(draw):
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    height, width = draw(st.integers(1, 12)), draw(st.integers(1, 12))
    channels = draw(st.sampled_from([None, 1, 3]))
    shape = (height, width) if channels is None else (height, width, channels)
    image = edge_image(rng, draw(st.sampled_from(IMAGE_DTYPES)), shape, edges=draw(st.booleans()))
    return image, draw(st.sampled_from(LEVELS))


@given(case=dither_cases())
@property_settings(300)
def test_error_diffusion_matches_the_whole_image_buffer(case):
    image, levels = case
    assert_same_outcome(outcome(floyd_steinberg, image, levels),
                        outcome(reference_floyd_steinberg, image, levels))


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32", "float64"])
@pytest.mark.parametrize("channels", [None, 3])
@pytest.mark.parametrize("levels", LEVELS)
def test_every_level_count_on_awkward_sizes(dtype, channels, levels):
    rng = np.random.default_rng(11)
    for height, width in SIZES:
        shape = (height, width) if channels is None else (height, width, channels)
        image = edge_image(rng, dtype, shape)
        assert_same_outcome(outcome(floyd_steinberg, image, levels),
                            outcome(reference_floyd_steinberg, image, levels))


def reference_command(image, levels):
    color, alpha = split_alpha(image)
    return merge_alpha(reference_floyd_steinberg(color, levels), alpha)


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32", "float64"])
@pytest.mark.parametrize("channels", [None, 1, 3, 4])
def test_command_matches_on_gray_colour_and_alpha(dtype, channels):
    rng = np.random.default_rng(12)
    for levels in (2, 5, 256):
        for height, width in [(1, 9), (9, 1), (8, 7), (13, 20)]:
            shape = (height, width) if channels is None else (height, width, channels)
            image = edge_image(rng, dtype, shape)
            expected = outcome(reference_command, image, levels)
            actual = outcome(registry.invoke, "DITHER", image, [levels], {})
            assert_same_outcome(actual if isinstance(actual, tuple) else np.asarray(actual), expected)


def rounding_inputs(function, image, levels):
    """Every value the algorithm hands to ``np.rint`` for a float64 image, in call order.

    A sum that differs in its last bit rarely flips a rounding, so equal output hides a different
    order of additions. The value that is rounded shows it.
    """
    seen = []
    rint = np.rint

    def spy(values, *args, **kwargs):
        seen.append(np.array(values).ravel())
        return rint(values, *args, **kwargs)

    with mock.patch.object(np, "rint", spy):
        function(image, levels)
    return np.concatenate(seen) if seen else np.empty(0)


@given(seed=st.integers(0, 2**32 - 1), height=st.integers(1, 24), width=st.integers(1, 24),
       levels=st.sampled_from([2, 3, 7, 256, 1000]), colour=st.booleans())
@property_settings(150)
def test_every_sum_before_rounding_has_the_same_bits(seed, height, width, levels, colour):
    rng = np.random.default_rng(seed)
    image = rng.random((height, width, 3) if colour else (height, width)) * 255
    assert same_bits(rounding_inputs(floyd_steinberg, image, levels),
                     rounding_inputs(reference_floyd_steinberg, image, levels))


def test_smooth_gradient_and_flat_fields_match():
    ramp = np.tile(np.linspace(0, 255, 97).astype(np.uint8), (31, 1))
    flat = np.full((29, 31, 3), 127, np.uint8)
    for image in (ramp, flat, np.zeros((5, 5), np.uint8), np.full((5, 5), 255, np.uint8)):
        for levels in (2, 4, 256):
            assert np.array_equal(floyd_steinberg(image, levels), reference_floyd_steinberg(image, levels))


def test_peak_memory_stays_near_the_image():
    """The error buffer and the float result were 32 times a colour image; the output alone is one."""
    script = (
        "import numpy as np, resource\n"
        "from pixlang.commands import registry\n"
        "rng = np.random.default_rng(0)\n"
        "img = rng.integers(0, 256, (1500, 2000, 3), dtype=np.uint8)\n"
        "before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "registry.invoke('DITHER', img, [4], {})\n"
        "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before)\n")
    grown_kib = int(subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                                   check=True).stdout)
    image_kib = 1500 * 2000 * 3 // 1024
    assert grown_kib < 4 * image_kib
