"""Generate a tiny placeholder JPEG used by the smoke test (scripts/smoke_test.sh)
so no binary image needs to be committed to the repo.

Usage: python scripts/gen_sample_image.py --out sample.jpg
"""
import argparse

from PIL import Image

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="sample.jpg")
    args = parser.parse_args()
    Image.new("RGB", (224, 224), color=(120, 80, 40)).save(args.out, format="JPEG")
    print(f"Wrote {args.out}")
