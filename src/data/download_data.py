"""Download the Cats vs Dogs image dataset.

Default source: the original Microsoft Research "Asirra" Cats and Dogs
dataset - the same underlying dataset the Kaggle "Dog and Cat Classification"
dataset (https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset)
is built from. Microsoft hosts it as a plain HTTPS zip: no account, no API
key, no credential file required. This keeps the pipeline reproducible on
any machine (including behind a network policy that blocks kaggle.com)
without needing Kaggle access configured.

Usage:
    python -m src.data.download_data --dest data/raw

Optional: download via the Kaggle API instead (needs ~/.kaggle/kaggle.json,
see .env.example for the credential setup):

    python -m src.data.download_data --dest data/raw --source kaggle
"""
import argparse
import zipfile
from pathlib import Path

import requests

MICROSOFT_URL = (
    "https://download.microsoft.com/download/3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/"
    "kagglecatsanddogs_5340.zip"
)
KAGGLE_DATASET = "bhavikjikadara/dog-and-cat-classification-dataset"


def download_from_microsoft(dest: Path) -> None:
    """No credentials needed - a direct, unauthenticated HTTPS download."""
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / "kagglecatsanddogs.zip"

    print(f"Downloading {MICROSOFT_URL} ...")
    with requests.get(MICROSOFT_URL, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        downloaded = 0
        with open(zip_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"\r  {downloaded / 1e6:.0f} MB / {total / 1e6:.0f} MB ({pct:.0f}%)", end="")

    print("\nExtracting...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    zip_path.unlink()  # clean up the archive once extracted, keep only the images
    print(f"Done. Images extracted under {dest} (see {dest}/PetImages/Cat and {dest}/PetImages/Dog).")


def download_from_kaggle(dest: Path) -> None:
    # Imported lazily so this module (and the rest of src.data) can still be
    # imported in environments/tests where the optional `kaggle` package
    # (and its credential requirement) isn't installed.
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()  # raises a clear error if no credentials are configured
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {KAGGLE_DATASET} to {dest} ...")
    api.dataset_download_files(KAGGLE_DATASET, path=str(dest), unzip=True, quiet=False)
    print("Download complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default="data/raw", help="Destination folder for raw images")
    parser.add_argument(
        "--source",
        choices=["microsoft", "kaggle"],
        default="microsoft",
        help="Where to download from (default: microsoft, needs no credentials)",
    )
    args = parser.parse_args()

    if args.source == "kaggle":
        download_from_kaggle(Path(args.dest))
    else:
        download_from_microsoft(Path(args.dest))
