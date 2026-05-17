"""
data_loader.py
--------------
STAGE 1 — Unified Data Loading & Preprocessing

Handles 2 datasets with different formats and merges them:

  Dataset 1 — OCR/Landlord  (words & names)
    Format : CSV with [FILENAME, IDENTITY] + images in train_v2/train/
    Label  : full word/name string e.g. "KEVIN", "CLOTAIRE"

  Dataset 2 — Handwritten Characters & Digits
    Format : images organized in folders by class (a, A_caps, b, B_caps, 0-9)
    Label  : single character derived from folder name

All samples are normalized to the same format:
    image  : (1, IMG_HEIGHT, IMG_WIDTH) float32 tensor
    label  : list of ints (1-indexed, 0=CTC blank)
    label_str : string

Laptop-friendly limits:
    MAX_OCR_SAMPLES   = 20,000
    MAX_CHAR_SAMPLES  = 5,000
"""

import os
import random

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset

import config

# ── Paths ─────────────────────────────────────────────────────────────────────
OCR_TRAIN_CSV   = "data/raw/ocr/CSV/written_name_train.csv"
OCR_VAL_CSV     = "data/raw/ocr/CSV/written_name_validation.csv"
OCR_TEST_CSV    = "data/raw/ocr/CSV/written_name_test.csv"
OCR_TRAIN_IMGS  = "data/raw/ocr/train_v2/train"
OCR_VAL_IMGS    = "data/raw/ocr/validation_v2/validation"
OCR_TEST_IMGS   = "data/raw/ocr/test_v2/test"

CHAR_TRAIN_DIR  = "data/raw/characters/handwritten-english-characters-and-digits/combined_folder/train"
CHAR_TEST_DIR   = "data/raw/characters/handwritten-english-characters-and-digits/combined_folder/test"

# Laptop-friendly sample limits
MAX_OCR_SAMPLES  = 20000
MAX_CHAR_SAMPLES = 5000

# ── Alphabet ──────────────────────────────────────────────────────────────────
ALPHABET = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

def encode_label(text):
    text = text.upper().strip()
    return [ALPHABET.index(c) + 1 for c in text if c in ALPHABET]

def decode_label(indices):
    return "".join(ALPHABET[i - 1] for i in indices if 0 < i <= len(ALPHABET))

# ── Folder name → character label ─────────────────────────────────────────────
def folder_to_label(folder_name):
    if folder_name.endswith("_caps"):
        return folder_name.replace("_caps", "").upper()
    elif len(folder_name) == 1:
        if folder_name.isalpha():
            return folder_name.upper()
        elif folder_name.isdigit():
            return folder_name
    return None

# ── Augmentation ──────────────────────────────────────────────────────────────
def random_rotation(img, max_deg):
    h, w = img.shape[:2]
    angle = random.uniform(-max_deg, max_deg)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderValue=255)

def elastic_distortion(img, alpha=20, sigma=4):
    h, w = img.shape[:2]
    dx = cv2.GaussianBlur((np.random.rand(h, w) * 2 - 1).astype(np.float32), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur((np.random.rand(h, w) * 2 - 1).astype(np.float32), (0, 0), sigma) * alpha
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = np.clip(x + dx, 0, w - 1).astype(np.float32)
    map_y = np.clip(y + dy, 0, h - 1).astype(np.float32)
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderValue=255)

def stroke_morphology(img):
    kernel = np.ones((2, 2), np.uint8)
    if random.random() < 0.5:
        return cv2.dilate(img, kernel, iterations=1)
    return cv2.erode(img, kernel, iterations=1)

# ── Core preprocessing ────────────────────────────────────────────────────────
def preprocess_image(img_path, augment=False):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        img = np.full((config.IMG_HEIGHT, config.IMG_WIDTH), 255, dtype=np.uint8)

    if augment:
        if random.random() < 0.5:
            img = random_rotation(img, config.AUG_ROTATION_DEG)
        if config.AUG_ELASTIC and random.random() < 0.4:
            img = elastic_distortion(img)
        if config.AUG_STROKE_MORPH and random.random() < 0.4:
            img = stroke_morphology(img)

    h, w = img.shape
    new_w = max(1, int(w * config.IMG_HEIGHT / h))
    img = cv2.resize(img, (new_w, config.IMG_HEIGHT), interpolation=cv2.INTER_AREA)

    h, w = img.shape
    if w < config.IMG_WIDTH:
        img = np.pad(img, ((0, 0), (0, config.IMG_WIDTH - w)), constant_values=255)
    else:
        img = img[:, :config.IMG_WIDTH]

    img = (255 - img).astype(np.float32) / 255.0
    return img[np.newaxis, :]


# ── Dataset 1: OCR / Landlord ─────────────────────────────────────────────────
class OCRDataset(Dataset):
    def __init__(self, csv_path, img_dir, augment=False, max_samples=None):
        df = pd.read_csv(csv_path)
        df = df.dropna(subset=["FILENAME", "IDENTITY"])
        df["IDENTITY"] = df["IDENTITY"].astype(str).str.upper().str.strip()
        valid = df["IDENTITY"].apply(
            lambda t: len(t) > 0 and all(c in ALPHABET for c in t)
        )
        df = df[valid].reset_index(drop=True)
        if max_samples:
            df = df.sample(min(max_samples, len(df)), random_state=42).reset_index(drop=True)
        self.records = df
        self.img_dir = img_dir
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        row      = self.records.iloc[idx]
        img_path = os.path.join(self.img_dir, row["FILENAME"])
        label    = row["IDENTITY"]
        image    = preprocess_image(img_path, augment=self.augment)
        encoded  = encode_label(label)
        return {
            "image"    : torch.tensor(image, dtype=torch.float32),
            "label"    : torch.tensor(encoded, dtype=torch.long),
            "label_len": torch.tensor(len(encoded), dtype=torch.long),
            "label_str": label,
        }


# ── Dataset 2: Handwritten Characters & Digits ────────────────────────────────
class CharacterDataset(Dataset):
    def __init__(self, root_dir, augment=False, max_samples=None):
        self.samples = []
        self.augment = augment

        for folder in sorted(os.listdir(root_dir)):
            label = folder_to_label(folder)
            if label is None:
                continue
            folder_path = os.path.join(root_dir, folder)
            if not os.path.isdir(folder_path):
                continue
            for fname in os.listdir(folder_path):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append((os.path.join(folder_path, fname), label))

        random.shuffle(self.samples)
        if max_samples:
            self.samples = self.samples[:max_samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image   = preprocess_image(img_path, augment=self.augment)
        encoded = encode_label(label)
        return {
            "image"    : torch.tensor(image, dtype=torch.float32),
            "label"    : torch.tensor(encoded, dtype=torch.long),
            "label_len": torch.tensor(len(encoded), dtype=torch.long),
            "label_str": label,
        }


# ── Collate function ───────────────────────────────────────────────────────────
def collate_fn(batch):
    images      = torch.stack([b["image"]      for b in batch])
    label_lens  = torch.stack([b["label_len"]  for b in batch])
    labels_flat = torch.cat ([b["label"]       for b in batch])
    label_strs  = [b["label_str"] for b in batch]
    return {
        "images"      : images,
        "labels_flat" : labels_flat,
        "label_lens"  : label_lens,
        "label_strs"  : label_strs,
    }


# ── Unified DataLoader factory ─────────────────────────────────────────────────
def get_dataloaders(quick=False):
    max_ocr  = 200 if quick else MAX_OCR_SAMPLES
    max_char = 100 if quick else MAX_CHAR_SAMPLES

    print("\n  Loading datasets ...")

    ocr_train  = OCRDataset(OCR_TRAIN_CSV, OCR_TRAIN_IMGS, augment=True,  max_samples=max_ocr)
    char_train = CharacterDataset(CHAR_TRAIN_DIR,           augment=True,  max_samples=max_char)
    train_ds   = ConcatDataset([ocr_train, char_train])

    ocr_val    = OCRDataset(OCR_VAL_CSV,   OCR_VAL_IMGS,   augment=False, max_samples=max_ocr // 5)
    val_ds     = ocr_val

    ocr_test   = OCRDataset(OCR_TEST_CSV,  OCR_TEST_IMGS,  augment=False, max_samples=max_ocr // 5)
    char_test  = CharacterDataset(CHAR_TEST_DIR,            augment=False, max_samples=max_char // 5)
    test_ds    = ConcatDataset([ocr_test, char_test])

    print(f"  Train  : {len(train_ds):,} samples  (OCR={len(ocr_train):,} + Chars={len(char_train):,})")
    print(f"  Val    : {len(val_ds):,} samples")
    print(f"  Test   : {len(test_ds):,} samples")

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=config.BATCH_SIZE * 2, shuffle=False,
                              collate_fn=collate_fn, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=config.BATCH_SIZE * 2, shuffle=False,
                              collate_fn=collate_fn, num_workers=0)

    return train_loader, val_loader, test_loader


# ── Smoke test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders(quick=True)
    batch = next(iter(train_loader))
    print("\nBatch keys    :", list(batch.keys()))
    print("images shape  :", batch["images"].shape)
    print("label_lens    :", batch["label_lens"])
    print("label_strs    :", batch["label_strs"])
    print("\n✅  data_loader.py OK")