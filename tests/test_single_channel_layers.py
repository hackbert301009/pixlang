"""A gray image shaped (h, w, 1) behaves like the same image shaped (h, w)."""
import numpy as np
import pytest

from pixlang.commands import registry
from pixlang.commands.image import unwrap

MODES = ["normal", "difference", "multiply", "screen", "add", "lighten", "darken"]
SIZE = (6, 6)


def plane(seed):
    return np.random.default_rng(seed).integers(0, 256, SIZE, dtype=np.uint8)


def run(name, base, layer, args, extra=()):
    ctx = {"checkpoints": {"L": layer}, "vars": {}}
    out = unwrap(registry.invoke(name, base.copy(), list(args) + list(extra), ctx))[0]
    return out, ctx


SHAPES = {"2d": lambda a: a, "3d": lambda a: a[:, :, None]}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("base_shape", SHAPES)
@pytest.mark.parametrize("layer_shape", SHAPES)
def test_blend_of_single_channel_shapes_equals_the_two_dimensional_result(mode, base_shape, layer_shape):
    expected, _ = run("BLEND", plane(0), plane(1), ["L", 0.5, mode])
    got, _ = run("BLEND", SHAPES[base_shape](plane(0)), SHAPES[layer_shape](plane(1)), ["L", 0.5, mode])
    assert got.shape == expected.shape == SIZE
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("base_shape", SHAPES)
@pytest.mark.parametrize("layer_shape", SHAPES)
def test_overlay_of_single_channel_shapes_equals_the_two_dimensional_result(base_shape, layer_shape):
    expected, _ = run("OVERLAY", plane(0), plane(1), ["L", 0.3])
    got, _ = run("OVERLAY", SHAPES[base_shape](plane(0)), SHAPES[layer_shape](plane(1)), ["L", 0.3])
    assert got.shape == SIZE
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("base_shape", SHAPES)
@pytest.mark.parametrize("layer_shape", SHAPES)
def test_compare_of_single_channel_shapes_equals_the_two_dimensional_result(base_shape, layer_shape):
    _, expected = run("COMPARE", plane(0), plane(1), ["L"])
    _, got = run("COMPARE", SHAPES[base_shape](plane(0)), SHAPES[layer_shape](plane(1)), ["L"])
    assert got["vars"] == expected["vars"]


def test_a_single_channel_layer_on_a_colour_base_equals_the_two_dimensional_layer():
    base = np.random.default_rng(3).integers(0, 256, (*SIZE, 3), dtype=np.uint8)
    expected, _ = run("BLEND", base, plane(1), ["L", 0.5, "normal"])
    got, _ = run("BLEND", base, plane(1)[:, :, None], ["L", 0.5, "normal"])
    np.testing.assert_array_equal(got, expected)
