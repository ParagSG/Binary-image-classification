"""Pre-processing utilities: resize raw images to 224x224 RGB, split into
train/val/test, and apply data augmentation for training.

The two pure functions `resize_image` and `preprocess_image` are the units
covered by tests/test_preprocess.py (M3 requirement: unit test for at least
one data pre-processing function).
"""
import argparse
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

try:
    from torchvision import transforms
except ImportError:  # torchvision is a runtime dep too, but keep this module
    transforms = None  # importable even in minimal environments (e.g. lightweight test runners)

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def resize_image(image: Image.Image, size: int = IMG_SIZE) -> Image.Image:
    """Convert to RGB and resize to size x size. Pure, side-effect-free."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image.resize((size, size), Image.BILINEAR)


def preprocess_image(image: Image.Image, size: int = IMG_SIZE) -> np.ndarray:
    """Resize + convert to a normalized float32 HWC array in [0, 1].

    Returns an array of shape (size, size, 3), dtype float32.
    """
    resized = resize_image(image, size)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return arr


def get_train_transforms():
    """Training-time transforms with augmentation for better generalization."""
    if transforms is None:
        raise ImportError("torchvision is required for get_train_transforms()")
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transforms():
    """Deterministic transforms for validation/test/inference (no augmentation)."""
    if transforms is None:
        raise ImportError("torchvision is required for get_eval_transforms()")
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def find_class_dirs(raw_dir: Path) -> Dict[str, Path]:
    """Locate cat/dog image folders under raw_dir, case-insensitively, at any
    reasonable depth (the Kaggle archive layout varies by mirror)."""
    classes = {}
    for name in ("cat", "dog"):
        matches = [p for p in raw_dir.rglob("*") if p.is_dir() and p.name.lower() in (name, f"{name}s")]
        if matches:
            classes[name] = matches[0]
    missing = {"cat", "dog"} - classes.keys()
    if missing:
        raise FileNotFoundError(
            f"Could not locate folder(s) for class(es) {missing} under {raw_dir}. "
            "Run src/data/download_data.py first."
        )
    return classes


def _list_valid_images(folder: Path) -> List[Path]:
    files = []
    for p in sorted(folder.iterdir()):
        if not p.is_file():
            continue
        try:
            with Image.open(p) as im:
                im.verify()
            files.append(p)
        except (UnidentifiedImageError, OSError):
            continue  # skip corrupt files rather than failing the whole run
    return files


def split_and_save(
    raw_dir: Path,
    processed_dir: Path,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    size: int = IMG_SIZE,
    seed: int = 42,
) -> Dict[str, int]:
    """Resize every valid image to size x size RGB and write it into
    processed_dir/{train,val,test}/{cat,dog}/, split 80/10/10 by default.
    Returns a dict of split -> image count for logging.
    """
    random.seed(seed)
    class_dirs = find_class_dirs(raw_dir)
    counts = {"train": 0, "val": 0, "test": 0}

    for split in counts:
        for cls in class_dirs:
            (processed_dir / split / cls).mkdir(parents=True, exist_ok=True)

    for cls, folder in class_dirs.items():
        images = _list_valid_images(folder)
        random.shuffle(images)
        n = len(images)
        n_val = int(n * val_frac)
        n_test = int(n * test_frac)
        split_map: List[Tuple[str, Path]] = (
            [("val", p) for p in images[:n_val]]
            + [("test", p) for p in images[n_val : n_val + n_test]]
            + [("train", p) for p in images[n_val + n_test :]]
        )
        for split, src_path in split_map:
            try:
                with Image.open(src_path) as im:
                    resized = resize_image(im, size)
                    out_path = processed_dir / split / cls / f"{src_path.stem}.jpg"
                    resized.save(out_path, format="JPEG", quality=90)
                counts[split] += 1
            except (UnidentifiedImageError, OSError):
                continue

    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--test-frac", type=float, default=0.1)
    args = parser.parse_args()

    result = split_and_save(
        Path(args.raw_dir), Path(args.processed_dir), args.val_frac, args.test_frac
    )
    print(f"Processed image counts: {result}")
