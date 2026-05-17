# Handwriting Recognition Pipeline
### Dual-Stream CNN + Geometric Feature Fusion with CTC Decoding

---

## Project Structure

```
handwriting_pipeline/
│
├── requirements.txt          # pip dependencies
├── config.py                 # ALL hyperparameters in one place ← edit this first
│
├── dataset_setup.py          # STEP 0 — download the Kaggle dataset
├── data_loader.py            # STEP 1 — loading, preprocessing, augmentation
├── geometric_features.py     # STEP 2 — stroke width, slant, contours, topology
├── model.py                  # STEP 3 — dual-stream CNN + BiLSTM + CTC
├── metrics.py                # STEP 4 — CER, WER, exact match
└── train.py                  # STEP 5 — full training loop (ties everything together)
```

---

## Quickstart (5 steps)

### Step 0 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 1 — Get the dataset
```bash
# Place your kaggle.json API key at ~/.kaggle/kaggle.json first
python dataset_setup.py
```
Or download manually from:
https://www.kaggle.com/datasets/landlord/handwriting-recognition

Expected folder layout after extraction:
```
data/
├── train_v2/train/          ← training images
├── validation_v2/validation/
├── test_v2/test/
├── written_name_train_v2.csv
├── written_name_validation_v2.csv
└── written_name_test_v2.csv
```

### Step 2 — Smoke test (runs on 200 samples, 2 epochs, ~2 min on CPU)
```bash
python train.py --quick
```
If this prints ✅ at the end, everything is wired up correctly.

### Step 3 — Full training
```bash
python train.py
```
Training on full 41k images × 30 epochs on CPU will take several hours.
The best checkpoint is saved to `checkpoints/best_model.pt`.

### Step 4 — Check individual modules
```bash
python data_loader.py         # test data loading
python geometric_features.py  # test feature extraction
python model.py               # test forward pass + shape checks
python metrics.py             # test CER/WER calculations
```

---

## Architecture Overview

```
Image (1×64×256)                    Geometric Vector (26-dim)
        │                                      │
   ┌────▼──────┐                       ┌───────▼──────┐
   │ CNN       │  4 conv blocks        │  MLP Encoder │  2 FC layers
   │ Backbone  │  BatchNorm+ReLU       │              │  LayerNorm
   └────┬──────┘  MaxPool              └───────┬──────┘
        │  (B, T, 256)                         │  (B, 64)
        │                                      │  broadcast → (B, T, 64)
        └─────────────┬────────────────────────┘
                      │  Concatenate → (B, T, 320)
                 ┌────▼─────┐
                 │  BiLSTM  │  2 layers, hidden=256, bidirectional
                 └────┬─────┘
                      │  (B, T, 512)
                 ┌────▼─────┐
                 │  Linear  │  → (T, B, NUM_CLASSES=28)
                 └────┬─────┘
                      │  log-softmax
                 ┌────▼─────┐
                 │ CTC Loss │  during training
                 │ CTC Greedy│ during inference
                 └──────────┘
```

---

## Geometric Features Explained

| Feature Family    | Dim | What it captures                        |
|-------------------|-----|-----------------------------------------|
| Stroke Width      |  6  | Pen pressure, writing instrument        |
| Slant Angle       |  4  | Writer-specific tilt (via Hough lines)  |
| Contour Shape     |  7  | Hu moments — curvature, loops           |
| Connected Comps   |  9  | Topology: holes, endpoints, junctions   |
| **Total**         | **26** | → projected to 64-dim by MLP        |

---

## Key Config Options (`config.py`)

| Parameter        | Default | Notes                              |
|------------------|---------|------------------------------------|
| `BATCH_SIZE`     | 8       | Lower to 4 if RAM is tight         |
| `IMG_HEIGHT`     | 64      | Fixed; width is padded to 256      |
| `NUM_EPOCHS`     | 30      | Reduce for quick experiments       |
| `LEARNING_RATE`  | 3e-4    | Adam; scheduler halves on plateau  |
| `DEVICE`         | "cpu"   | Change to "cuda" if you have a GPU |
| `RNN_HIDDEN_SIZE`| 256     | Reduce to 128 to save memory       |

---

## Metrics

- **CER** (Character Error Rate): edit distance / label length. Lower = better.
- **WER** (Word Error Rate): word-level edit distance. Stricter than CER.
- **Exact Match %**: % of samples predicted perfectly.

Expected rough targets on this dataset:
- Baseline CNN only: ~12% CER
- Hybrid model (this pipeline): ~7–9% CER after 30 epochs on CPU

---

## Upgrading to Attention Decoder

Replace `BiLSTMDecoder` in `model.py` with a Transformer-based seq2seq decoder:
1. Use the CNN output as encoder memory
2. Add a causal Transformer decoder with cross-attention
3. Switch loss from CTC to cross-entropy with teacher forcing
4. Add beam search at inference time

This is more accurate but requires ~3× more compute — better suited for GPU.
