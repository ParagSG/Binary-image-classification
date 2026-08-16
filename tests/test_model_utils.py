"""Unit tests for the model utility / inference functions (M3.1)."""
import io

import pytest
import torch
from PIL import Image

from src.models.model import CLASS_NAMES, IMG_SIZE, SimpleCNN
from src.models.predict import load_model, predict, preprocess_image_bytes


def _sample_image_bytes(size=(300, 300), color=(120, 40, 200), fmt="JPEG") -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_preprocess_image_bytes_returns_correct_tensor_shape():
    tensor = preprocess_image_bytes(_sample_image_bytes())
    assert tensor.shape == (1, 3, IMG_SIZE, IMG_SIZE)
    assert tensor.dtype == torch.float32


def test_preprocess_image_bytes_rejects_invalid_bytes():
    with pytest.raises(ValueError):
        preprocess_image_bytes(b"this is not an image")


def test_preprocess_image_bytes_rejects_empty_bytes():
    with pytest.raises(ValueError):
        preprocess_image_bytes(b"")


def test_preprocess_image_bytes_rejects_oversized_image():
    # Fabricate an over-cap payload without needing a real huge image.
    from src.models import predict as predict_module

    oversized = b"0" * (predict_module.MAX_IMAGE_BYTES + 1)
    with pytest.raises(ValueError):
        preprocess_image_bytes(oversized)


def test_predict_returns_valid_label_and_probabilities():
    model = SimpleCNN()
    model.eval()
    tensor = preprocess_image_bytes(_sample_image_bytes())

    label, probs = predict(model, tensor)

    assert label in CLASS_NAMES
    assert set(probs.keys()) == set(CLASS_NAMES)
    assert abs(sum(probs.values()) - 1.0) < 1e-3
    assert all(0.0 <= p <= 1.0 for p in probs.values())


def test_load_model_raises_for_missing_file(tmp_path):
    missing_path = tmp_path / "does_not_exist.pt"
    with pytest.raises(FileNotFoundError):
        load_model(str(missing_path))


def test_load_model_round_trip(tmp_path):
    model = SimpleCNN()
    weights_path = tmp_path / "model.pt"
    torch.save(model.state_dict(), weights_path)

    loaded = load_model(str(weights_path))
    assert isinstance(loaded, SimpleCNN)
    assert loaded.training is False  # eval() was called
