"""Unit tests for the data pre-processing function (M3.1)."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data.preprocess import IMG_SIZE, preprocess_image, resize_image, split_and_save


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


def _make_synthetic_raw_dir(raw_dir: Path, n_per_class: int = 20) -> None:
    """Build a Cat/Dog raw-data folder with n_per_class valid JPEGs each, plus
    one corrupt file per class that split_and_save must skip rather than fail on."""
    for cls in ("Cat", "Dog"):
        cls_dir = raw_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            img = Image.new("RGB", (100, 100), color=(i, i, i))
            img.save(cls_dir / f"{i}.jpg", format="JPEG")
        (cls_dir / "corrupt.jpg").write_bytes(b"not a real image")


def test_split_and_save_skips_corrupt_files_and_splits_80_10_10(tmp_path):
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    _make_synthetic_raw_dir(raw_dir, n_per_class=20)

    counts = split_and_save(raw_dir, processed_dir, val_frac=0.1, test_frac=0.1, seed=42)

    # 20 valid images per class (corrupt file excluded) * 2 classes = 40 total,
    # split 80/10/10 -> 32 train, 4 val, 4 test.
    assert counts == {"train": 32, "val": 4, "test": 4}
    assert sum(counts.values()) == 40

    for split, expected_total in (("train", 32), ("val", 4), ("test", 4)):
        cat_files = list((processed_dir / split / "cat").glob("*.jpg"))
        dog_files = list((processed_dir / split / "dog").glob("*.jpg"))
        assert len(cat_files) + len(dog_files) == expected_total

    # The corrupt file must not have produced any output image.
    all_out_files = list(processed_dir.rglob("*.jpg"))
    assert all("corrupt" not in f.name for f in all_out_files)
