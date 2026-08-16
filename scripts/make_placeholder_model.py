"""Create an UNTRAINED model.pt so the inference service, Docker image, and
Kubernetes deployment can be smoke-tested end-to-end before a real training
run (M1, src/models/train.py) has produced a real model.

Predictions from this placeholder are meaningless (random-ish, untrained
weights) - it exists purely to unblock testing the deployment pipeline.
Replace models/model.pt with a real trained one before recording the demo /
computing any real accuracy numbers.

Usage: python scripts/make_placeholder_model.py [--out models/model.pt]
"""
import argparse
from pathlib import Path

import torch

from src.models.model import SimpleCNN

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="models/model.pt")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(SimpleCNN().state_dict(), out_path)
    print(f"Wrote UNTRAINED placeholder weights to {out_path} (pipeline testing only)")
