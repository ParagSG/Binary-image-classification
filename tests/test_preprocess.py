"""Unit tests for the data pre-processing function (M3.1)."""
import numpy as np
import pytest
from PIL import Image

from src.data.preprocess import IMG_SIZE, preprocess_image, resize_image


def test_resize_image_produces_correct_size_and_mode():
    original = Image.new("RGB", (500, 300), color=(10, 20, 30))
    resized = resize_image(original, size=IMG_SIZE)
    assert resized.size == (IMG_SIZE, IMG_SIZE)
    assert resized.mode == "RGB"


def test_resize_image_converts_grayscale_to_rgb():
    original = Image.new("L", (100, 100), color=128)  # grayscale
    resized = resize_image(original, size=IMG_SIZE)
    assert resized.mode == "RGB"
    assert resized.size == (IMG_SIZE, IMG_SIZE)


def test_resize_image_converts_rgba_to_rgb():
    original = Image.new("RGBA", (64, 64), color=(1, 2, 3, 128))
    resized = resize_image(original, size=IMG_SIZE)
    assert resized.mode == "RGB"


def test_preprocess_image_output_shape_and_range():
    original = Image.new("RGB", (300, 300), color=(255, 0, 0))
    arr = preprocess_image(original, size=IMG_SIZE)
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (IMG_SIZE, IMG_SIZE, 3)
    assert arr.dtype == np.float32
    assert arr.min() >= 0.0 and arr.max() <= 1.0


def test_preprocess_image_is_deterministic():
    original = Image.new("RGB", (128, 128), color=(50, 60, 70))
    arr1 = preprocess_image(original, size=IMG_SIZE)
    arr2 = preprocess_image(original, size=IMG_SIZE)
    np.testing.assert_array_equal(arr1, arr2)


@pytest.mark.parametrize("size", [64, 128, 224])
def test_preprocess_image_respects_custom_size(size):
    original = Image.new("RGB", (200, 200), color=(0, 255, 0))
    arr = preprocess_image(original, size=size)
    assert arr.shape == (size, size, 3)
