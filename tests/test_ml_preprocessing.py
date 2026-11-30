"""INFER shapes the image to whatever input the model declares."""
import cv2
import numpy as np
import onnx_builders as models
import pytest

from pixlang.commands import registry
from pixlang.commands.limits import ArrayLimits, enforce

PAD = 114 / 255
BGR = (10, 20, 30)
RGB_SCALED = np.array([30, 20, 10], np.float32) / 255


def solid(height, width, colour=BGR):
    return np.full((height, width, 3), colour, np.uint8)


def fed(tmp_path, image, shape, dtype=np.float32):
    """The tensor INFER handed to a model that echoes its input."""
    model = models.echo(tmp_path / "echo.onnx", shape, dtype)
    return registry.invoke("INFER", image, [str(model)], {})["outputs"][0]


def test_a_wide_image_is_letterboxed_with_gray_bars_above_and_below(tmp_path):
    tensor = fed(tmp_path, solid(20, 40), (1, 3, 64, 64))      # scale 1.6: 64x32 centred
    assert tensor.shape == (1, 3, 64, 64) and tensor.dtype == np.float32
    assert np.allclose(tensor[0, :, :16], PAD) and np.allclose(tensor[0, :, 48:], PAD)
    assert np.allclose(tensor[0, :, 16:48].transpose(1, 2, 0), RGB_SCALED, atol=1e-6)


def test_a_tall_image_gets_bars_left_and_right(tmp_path):
    tensor = fed(tmp_path, solid(40, 20), (1, 3, 64, 64))
    assert np.allclose(tensor[0, :, :, :16], PAD) and np.allclose(tensor[0, :, :, 48:], PAD)
    assert np.allclose(tensor[0, :, :, 16:48].transpose(1, 2, 0), RGB_SCALED, atol=1e-6)


def test_channels_last_models_get_the_same_values_in_their_own_order(tmp_path):
    image = np.random.default_rng(0).integers(0, 255, (30, 30, 3), dtype=np.uint8)
    first = fed(tmp_path, image, (1, 3, 32, 32))
    last = fed(tmp_path, image, (1, 32, 32, 3))
    assert last.shape == (1, 32, 32, 3)
    assert np.array_equal(last, first.transpose(0, 2, 3, 1))


@pytest.mark.parametrize("shape, expected", [((3, 32, 32), (3, 32, 32)), ((32, 32, 3), (32, 32, 3))])
def test_models_without_a_batch_axis_get_a_tensor_without_one(tmp_path, shape, expected):
    assert fed(tmp_path, solid(32, 32), shape).shape == expected


def test_uint8_models_take_raw_values(tmp_path):
    tensor = fed(tmp_path, solid(32, 32), (1, 3, 32, 32), np.uint8)
    assert tensor.dtype == np.uint8
    assert tensor[0, :, 5, 5].tolist() == [30, 20, 10]


@pytest.mark.parametrize("dtype", [np.float16, np.float64])
def test_other_float_precisions_are_scaled_like_float32(tmp_path, dtype):
    tensor = fed(tmp_path, solid(32, 32), (1, 3, 32, 32), dtype)
    assert tensor.dtype == dtype
    assert np.allclose(tensor[0, :, 5, 5], RGB_SCALED, atol=1e-3)


def test_single_channel_models_get_the_gray_image(tmp_path):
    image = solid(32, 32)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[0, 0] / 255
    tensor = fed(tmp_path, image, (1, 1, 32, 32))
    assert tensor.shape == (1, 1, 32, 32)
    assert np.allclose(tensor, gray)


def test_a_gray_image_feeds_a_three_channel_model_on_every_channel(tmp_path):
    tensor = fed(tmp_path, np.full((32, 32), 51, np.uint8), (1, 3, 32, 32))
    assert np.allclose(tensor, 51 / 255)


def test_alpha_is_dropped(tmp_path):
    bgra = np.dstack([solid(32, 32), np.zeros((32, 32), np.uint8)])
    assert np.array_equal(fed(tmp_path, bgra, (1, 3, 32, 32)),
                          fed(tmp_path, solid(32, 32), (1, 3, 32, 32)))


def test_sixteen_bit_images_are_scaled_down(tmp_path):
    tensor = fed(tmp_path, solid(32, 32).astype(np.uint16) * 257, (1, 3, 32, 32), np.uint8)
    assert tensor[0, :, 5, 5].tolist() == [30, 20, 10]


def test_float_images_in_the_unit_range_are_scaled_up(tmp_path):
    tensor = fed(tmp_path, np.full((32, 32, 3), 0.2, np.float32), (1, 3, 32, 32), np.uint8)
    assert np.all(tensor == 51)


def test_a_model_that_takes_any_size_is_padded_to_a_multiple_of_32(tmp_path):
    tensor = fed(tmp_path, solid(100, 200), (1, 3, "h", "w"))
    assert tensor.shape == (1, 3, 128, 224)                    # 14 rows and 12 columns each side
    assert np.allclose(tensor[0, :, :14], PAD) and np.allclose(tensor[0, :, :, :12], PAD)
    assert np.allclose(tensor[0, :, 14:114, 12:212].transpose(1, 2, 0), RGB_SCALED, atol=1e-6)


def test_a_model_that_takes_any_size_is_scaled_only_beyond_1280_pixels(tmp_path):
    assert fed(tmp_path, solid(1000, 1280), (1, 3, "h", "w")).shape == (1, 3, 1024, 1280)
    assert fed(tmp_path, solid(1300, 2600), (1, 3, "h", "w")).shape == (1, 3, 640, 1280)


def test_the_input_shape_is_reported(tmp_path):
    model = models.echo(tmp_path / "echo.onnx", (1, 3, "h", "w"))
    result = registry.invoke("INFER", solid(100, 200), [str(model)], {})
    assert result["inference"]["input_shape"] == [1, 3, 128, 224]


def test_a_model_input_that_is_not_an_image_is_explained(tmp_path):
    model = models.echo(tmp_path / "echo.onnx", (1, 5, 32, 32))
    with pytest.raises(ValueError, match=r"\[INFER\].*1 or 3 channels"):
        registry.invoke("INFER", solid(32, 32), [str(model)], {})


def test_the_tensor_is_held_to_the_array_limits(tmp_path):
    model = models.echo(tmp_path / "echo.onnx", (1, 3, 64, 64))
    with enforce(ArrayLimits(max_pixels=1000)), pytest.raises(ValueError, match="exceeds the limit"):
        registry.invoke("INFER", solid(32, 32), [str(model)], {})
