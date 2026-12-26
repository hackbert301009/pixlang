"""STATS keeps one float64 copy of the image and works on it in place; the numbers must stay what np.mean and np.std gave."""
import subprocess
import sys

import numpy as np
import pytest
from helpers import same_bits
from hypothesis import given
from hypothesis import strategies as st
from strategies import IMAGE_DTYPES, edge_image, property_settings

from pixlang.commands import registry
from pixlang.commands.image import split_alpha

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def reference_stats(img):
    """What STATS computed before it reused its float64 copy: whole-image np.mean / np.std."""
    color, _ = split_alpha(img)
    vals = color.astype(np.float64)
    mn, mx = vals.min(), vals.max()
    is_int = np.issubdtype(img.dtype, np.integer)
    channels = 1 if img.ndim == 2 else img.shape[2]
    return {"s_mean": float(vals.mean()), "s_std": float(vals.std()),
            "s_min": int(mn) if is_int else float(mn), "s_max": int(mx) if is_int else float(mx),
            "s_width": int(img.shape[1]), "s_height": int(img.shape[0]), "s_channels": channels}


def stats(img):
    ctx = {"vars": {}}
    registry.invoke("STATS", img, ["s"], ctx)
    return ctx["vars"]


def assert_same_numbers(actual, expected):
    assert actual.keys() == expected.keys()
    for name, want in expected.items():
        got = actual[name]
        assert type(got) is type(want), name
        if isinstance(want, float):
            assert same_bits(np.float64(got), np.float64(want)), name
        else:
            assert got == want, name


@given(seed=st.integers(0, 2**32 - 1), dtype=st.sampled_from(IMAGE_DTYPES),
       shape=st.sampled_from([(1, 1), (1, 300), (300, 1), (37, 41), (9, 9, 3), (40, 17, 3), (33, 31, 4), (5, 5, 1)]))
@property_settings(150)
def test_stats_match_whole_image_numpy(seed, dtype, shape):
    image = edge_image(np.random.default_rng(seed), dtype, shape)
    assert_same_numbers(stats(image), reference_stats(image))


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32", "float64"])
@pytest.mark.parametrize("shape", [(2000, 301), (123, 457, 3), (211, 307, 4)])
def test_large_images_that_need_a_deep_summation_tree(dtype, shape):
    image = edge_image(np.random.default_rng(8), dtype, shape, edges=False)
    assert_same_numbers(stats(image), reference_stats(image))


def test_the_image_is_not_modified():
    image = edge_image(np.random.default_rng(9), "uint8", (30, 30, 3))
    before = image.copy()
    stats(image)
    assert np.array_equal(image, before)


def test_peak_memory_is_one_float_copy():
    """A float64 copy and a deviation array cost 16 times an 8-bit image's samples; one copy is 8."""
    script = (
        "import numpy as np, resource\n"
        "from pixlang.commands import registry\n"
        "img = np.random.default_rng(0).integers(0, 256, (2000, 2500, 3), dtype=np.uint8)\n"
        "before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "registry.invoke('STATS', img, ['s'], {'vars': {}})\n"
        "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before)\n")
    grown_kib = int(subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                                   check=True).stdout.split()[-1])
    assert grown_kib < 10 * (2000 * 2500 * 3 // 1024)
