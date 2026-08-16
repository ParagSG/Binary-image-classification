"""Model loading and inference utilities shared by training, tests, and the
FastAPI service. `preprocess_image_bytes` and `predict` are the model
utility/inference functions covered by tests/test_model_utils.py (M3).
"""
import io
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from src.models.model import CLASS_NAMES, IMG_SIZE, SimpleCNN

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB upload cap - input validation guard


def load_model(weights_path: str, device: str = "cpu") -> SimpleCNN:
    """Load a SimpleCNN with weights from disk.

    Fails securely: raises rather than silently serving an untrained /
    randomly-initialized model if the weights file is missing or corrupt.
    """
    path = Path(weights_path)
    if not path.exists():
        raise FileNotFoundError(f"Model weights not found at {path}")

    model = SimpleCNN()
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def preprocess_image_bytes(image_bytes: bytes, size: int = IMG_SIZE) -> torch.Tensor:
    """Validate and convert raw uploaded image bytes into a normalized model
    input tensor of shape (1, 3, size, size).

    Raises ValueError for anything that isn't a valid, decodable image within
    the size cap - untrusted input from an API caller must never reach the
    model unchecked.
    """
    if not image_bytes:
        raise ValueError("Empty file")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image exceeds maximum allowed size")

    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.verify()
        # Image.verify() leaves the file object unusable for further reads, so re-open.
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Uploaded file is not a valid image") from exc

    image = image.resize((size, size), Image.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = arr.transpose(2, 0, 1)  # HWC -> CHW
    tensor = torch.from_numpy(arr).float().unsqueeze(0)
    return tensor


@torch.no_grad()
def predict(model: SimpleCNN, tensor: torch.Tensor) -> Tuple[str, Dict[str, float]]:
    """Run inference and return (predicted_label, {class_name: probability})."""
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0)
    probs_dict = {name: round(float(p), 4) for name, p in zip(CLASS_NAMES, probs)}
    label = CLASS_NAMES[int(torch.argmax(probs))]
    return label, probs_dict
