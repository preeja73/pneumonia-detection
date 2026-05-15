"""Download Chest X-Ray Pneumonia images into backend/dataset/{train,val,test}/.

Uses the Hugging Face mirror `hf-vision/chest-xray-pneumonia` (same images as the
Kaggle dataset). HF cache is kept under `backend/.hf_cache` so no ~/.kaggle setup is required.

Train is stratified 80/20 into train/ and val/; test/ comes from the dataset test split.
Class folders: NORMAL (label 0), PNEUMONIA (label 1).
"""

from __future__ import annotations

import os
from pathlib import Path

from datasets import load_dataset
from sklearn.model_selection import train_test_split

BACKEND = Path(__file__).resolve().parents[1]
DATASET_ROOT = BACKEND / "dataset"
os.environ.setdefault("HF_HOME", str(BACKEND / ".hf_cache"))
os.environ.setdefault("HF_DATASETS_CACHE", str(BACKEND / ".hf_cache" / "datasets"))

LABEL_DIRS = {0: "NORMAL", 1: "PNEUMONIA"}


def _ensure_dirs() -> None:
    for split in ("train", "val", "test"):
        for cls in LABEL_DIRS.values():
            (DATASET_ROOT / split / cls).mkdir(parents=True, exist_ok=True)


def _save_row(image, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    rgb.save(dest, format="JPEG", quality=95)


def main() -> None:
    _ensure_dirs()
    ds = load_dataset("hf-vision/chest-xray-pneumonia")
    train = ds["train"]
    n = len(train)
    indices = list(range(n))
    labels = train["label"]
    tr_idx, val_idx = train_test_split(
        indices,
        test_size=0.2,
        stratify=labels,
        random_state=42,
    )

    for i, idx in enumerate(tr_idx):
        row = train[idx]
        cls = LABEL_DIRS[row["label"]]
        _save_row(
            row["image"],
            DATASET_ROOT / "train" / cls / f"train_{idx:05d}.jpg",
        )
    for i, idx in enumerate(val_idx):
        row = train[idx]
        cls = LABEL_DIRS[row["label"]]
        _save_row(
            row["image"],
            DATASET_ROOT / "val" / cls / f"val_{idx:05d}.jpg",
        )

    test = ds["test"]
    for idx in range(len(test)):
        row = test[idx]
        cls = LABEL_DIRS[row["label"]]
        _save_row(
            row["image"],
            DATASET_ROOT / "test" / cls / f"test_{idx:05d}.jpg",
        )

    print("Wrote images under", DATASET_ROOT)
    for split in ("train", "val", "test"):
        for cls in LABEL_DIRS.values():
            p = DATASET_ROOT / split / cls
            nfiles = len(list(p.glob("*.jpg")))
            print(f"  {split}/{cls}: {nfiles}")


if __name__ == "__main__":
    main()
