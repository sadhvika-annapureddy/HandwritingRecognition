"""
config.py
---------
Central configuration for the entire pipeline.
Edit values here — no need to dig through other files.
"""

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_ROOT        = "data"
TRAIN_CSV        = f"{DATA_ROOT}/written_name_train_v2.csv"
VAL_CSV          = f"{DATA_ROOT}/written_name_validation_v2.csv"
TEST_CSV         = f"{DATA_ROOT}/written_name_test_v2.csv"
TRAIN_IMG_DIR    = f"{DATA_ROOT}/train_v2/train"
VAL_IMG_DIR      = f"{DATA_ROOT}/validation_v2/validation"
TEST_IMG_DIR     = f"{DATA_ROOT}/test_v2/test"
CHECKPOINT_DIR   = "checkpoints"
LOG_DIR          = "logs"

# ── Image preprocessing ───────────────────────────────────────────────────────
IMG_HEIGHT       = 64           # fixed height (pixels)
IMG_WIDTH        = 256          # fixed width  (pixels) — pad/crop to this
IMG_CHANNELS     = 1            # 1 = grayscale

# ── Geometric features ────────────────────────────────────────────────────────
GEOM_FEATURE_DIM = 32           # output size of geometric feature vector

# ── Model architecture ────────────────────────────────────────────────────────
CNN_OUT_CHANNELS = 256          # feature maps from CNN backbone
RNN_HIDDEN_SIZE  = 256          # BiLSTM hidden units (each direction)
RNN_LAYERS       = 2
GEOM_EMBED_DIM   = 64           # geometric encoder output dim

# ── Vocabulary / characters ───────────────────────────────────────────────────
# The dataset contains handwritten names — all uppercase + space + blank (CTC)
ALPHABET         = " ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BLANK_IDX        = 0            # CTC blank token index
NUM_CLASSES      = len(ALPHABET) + 1   # +1 for blank

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE       = 8            # small — safe for a basic laptop (4 GB RAM)
NUM_EPOCHS       = 30
LEARNING_RATE    = 3e-4
WEIGHT_DECAY     = 1e-4
GRAD_CLIP        = 5.0          # gradient clipping max norm
VAL_EVERY        = 1            # validate every N epochs

# ── Augmentation ──────────────────────────────────────────────────────────────
AUG_ROTATION_DEG = 5            # ±degrees
AUG_ELASTIC      = True
AUG_STROKE_MORPH = True         # random dilation / erosion

# ── Hardware ──────────────────────────────────────────────────────────────────
DEVICE           = "cpu"        # change to "cuda" if you have a GPU
NUM_WORKERS      = 0            # 0 = load on main process (safer on Windows/Mac)
PIN_MEMORY       = False
