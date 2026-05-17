"""
dataset_setup.py
----------------
Step 0: Download the Kaggle dataset and set up folder structure.

INSTRUCTIONS BEFORE RUNNING:
1. Install Kaggle CLI:      pip install kaggle
2. Get your API key:        https://www.kaggle.com/settings → API → Create New Token
3. Place kaggle.json at:    ~/.kaggle/kaggle.json   (Linux/Mac)
                            C:\\Users\\<you>\\.kaggle\\kaggle.json  (Windows)
4. Run this file:           python dataset_setup.py
"""

import os
import subprocess
import zipfile
import shutil

# ── Config ────────────────────────────────────────────────────────────────────
DATASET_SLUG  = "landlord/handwriting-recognition"
DATA_ROOT     = "data"                      # all data lives here
RAW_DIR       = os.path.join(DATA_ROOT, "raw")
IMAGES_TRAIN  = os.path.join(DATA_ROOT, "train_images")
IMAGES_VAL    = os.path.join(DATA_ROOT, "val_images")
IMAGES_TEST   = os.path.join(DATA_ROOT, "test_images")
# ──────────────────────────────────────────────────────────────────────────────


def download_dataset():
    os.makedirs(RAW_DIR, exist_ok=True)
    print("[1/3] Downloading dataset from Kaggle …")
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", DATASET_SLUG, "-p", RAW_DIR],
        check=True,
    )
    print("[2/3] Extracting …")
    zip_path = os.path.join(RAW_DIR, "handwriting-recognition.zip")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DIR)
    print("[3/3] Done. Raw files in:", RAW_DIR)


def verify_structure():
    """Print what got extracted so the user knows the layout."""
    for root, dirs, files in os.walk(RAW_DIR):
        depth = root.replace(RAW_DIR, "").count(os.sep)
        indent = "  " * depth
        print(f"{indent}{os.path.basename(root)}/")
        if depth < 2:
            for f in files[:5]:          # show first 5 files per folder
                print(f"{indent}  {f}")
            if len(files) > 5:
                print(f"{indent}  … ({len(files)} files total)")


if __name__ == "__main__":
    download_dataset()
    verify_structure()
    print("\n✅  Setup complete. Next: run  python train.py")
