"""Post-deployment model performance tracking (M5.2).

Sends a small batch of requests with known true labels to the running
inference service, compares predictions to ground truth, and appends results
to monitoring/performance_log.csv for trend tracking over time.

By default this generates a small synthetic batch (deterministic colored
images, NOT real cats/dogs) purely to exercise the pipeline end-to-end. For a
meaningful accuracy number, point --data-dir at real held-out images with
known labels, e.g. the data/processed/test split produced by
src/data/preprocess.py. The assignment asks for "a small batch" - by default
this samples 50 real images rather than the entire test set, both to match
that intent and to keep the run quick:

    python -m scripts.track_performance --data-dir data/processed/test --host http://localhost:8000
"""
import argparse
import csv
import io
import random
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import requests
from PIL import Image


def make_synthetic_batch(n: int = 20, seed: int = 0) -> List[Tuple[str, bytes, str]]:
    rng = np.random.default_rng(seed)
    batch = []
    for i in range(n):
        label = "cat" if i % 2 == 0 else "dog"
        # Deterministic color per class purely so the pipeline is reproducible -
        # this is NOT a real visual signal for cats vs dogs.
        color = (200, 150, 150) if label == "cat" else (150, 150, 200)
        pixels = rng.normal(loc=color, scale=10, size=(224, 224, 3)).clip(0, 255).astype("uint8")
        img = Image.fromarray(pixels)
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        batch.append((f"synthetic_{i}.jpg", buf.getvalue(), label))
    return batch


def load_real_batch(data_dir: Path, sample_size: int = 50, seed: int = 0) -> List[Tuple[str, bytes, str]]:
    """Load a random sample of (filename, bytes, true_label) tuples from a
    data_dir/{cat,dog}/*.jpg layout - a "small batch" per the assignment,
    not the whole test set."""
    all_paths = []
    for label in ("cat", "dog"):
        for path in sorted((data_dir / label).glob("*.jpg")):
            all_paths.append((path, label))

    rng = random.Random(seed)
    rng.shuffle(all_paths)
    sampled = all_paths[:sample_size] if sample_size else all_paths

    return [(path.name, path.read_bytes(), label) for path, label in sampled]


def run(host: str, batch: List[Tuple[str, bytes, str]], out_csv: str, timeout: int = 30) -> float:
    rows = []
    correct = 0
    failures = 0

    for i, (name, content, true_label) in enumerate(batch, start=1):
        t0 = time.time()
        try:
            resp = requests.post(
                f"{host}/predict", files={"file": (name, content, "image/jpeg")}, timeout=timeout
            )
            resp.raise_for_status()
            predicted = resp.json()["label"]
        except requests.exceptions.RequestException as exc:
            # Don't let one slow/failed request throw away every result
            # collected so far - log it and keep going.
            print(f"  [{i}/{len(batch)}] {name}: request failed ({exc}), skipping")
            failures += 1
            continue

        latency_ms = (time.time() - t0) * 1000
        correct += int(predicted == true_label)
        rows.append(
            {
                "file": name,
                "true_label": true_label,
                "predicted_label": predicted,
                "latency_ms": round(latency_ms, 1),
            }
        )
        print(f"  [{i}/{len(batch)}] {name}: true={true_label} pred={predicted} ({latency_ms:.0f}ms)")

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_path.exists()
    with out_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "true_label", "predicted_label", "latency_ms"])
        if write_header:
            writer.writeheader()
        writer.writerows(rows)

    accuracy = correct / len(rows) if rows else 0.0
    print(f"\nProcessed {len(rows)} successful requests ({failures} failed/skipped). Accuracy: {accuracy:.2%}")
    print(f"Results appended to {out_path}")
    return accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=20, help="Size of the synthetic batch (ignored if --data-dir is set)")
    parser.add_argument("--data-dir", default=None, help="Optional real labeled folder: data_dir/{cat,dog}/*.jpg")
    parser.add_argument("--sample-size", type=int, default=50, help="How many real images to sample from --data-dir (0 = use all)")
    parser.add_argument("--timeout", type=int, default=30, help="Per-request timeout in seconds")
    parser.add_argument("--out", default="monitoring/performance_log.csv")
    args = parser.parse_args()

    if args.data_dir:
        batch = load_real_batch(Path(args.data_dir), sample_size=args.sample_size)
    else:
        batch = make_synthetic_batch(args.n)

    run(args.host, batch, args.out, timeout=args.timeout)
