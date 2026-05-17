"""
model.py
--------
STAGE 3 — Dual-Stream Model Architecture

┌─────────────────────────────────────────────────────────────────────────┐
│                         DUAL-STREAM ENCODER                             │
│                                                                         │
│  Image (1×H×W)          Geometric feats (RAW_GEOM_DIM)                 │
│       │                          │                                      │
│  ┌────▼────┐               ┌─────▼─────┐                               │
│  │  CNN    │               │  Geometric│                               │
│  │Backbone │               │  Encoder  │                               │
│  └────┬────┘               └─────┬─────┘                               │
│       │  (B, T, CNN_OUT)         │  (B, GEOM_EMBED_DIM)               │
│       │                          │  ← broadcast across T               │
│       └──────────┬───────────────┘                                     │
│                  │  Concatenate → (B, T, CNN_OUT + GEOM_EMBED_DIM)    │
│             ┌────▼────┐                                                 │
│             │ BiLSTM  │  sequence modelling                            │
│             └────┬────┘                                                 │
│                  │  (B, T, RNN_HIDDEN×2)                               │
│             ┌────▼────┐                                                 │
│             │ Linear  │  project to NUM_CLASSES                        │
│             └────┬────┘                                                 │
│                  │  (B, T, NUM_CLASSES) ← CTC loss applied here        │
└─────────────────────────────────────────────────────────────────────────┘

CTC Decoder:  greedy decode (inference) or beam search (optional).
Attention:    a lightweight additive attention layer over the BiLSTM output
              can be activated for sequence-to-sequence decoding (future work).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from geometric_features import RAW_GEOM_DIM


# ──────────────────────────────────────────────────────────────────────────────
# Sub-module 1: Lightweight CNN Backbone
# ──────────────────────────────────────────────────────────────────────────────

class CNNBackbone(nn.Module):
    """
    Convolutional feature extractor.
    Input  : (B, 1, H, W)   — grayscale image
    Output : (B, CNN_OUT_CHANNELS, H', W')  where H' is small (~2) and W'≈W/8

    Architecture: 4 conv blocks with BatchNorm + MaxPool (only on height axis for
    last 2 blocks, so we preserve the time dimension W).
    Kept small intentionally — must run on CPU.
    """

    def __init__(self, out_channels: int = config.CNN_OUT_CHANNELS):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 1→32  — pool both dims
            self._block(1,   32,  pool=(2, 2)),
            # Block 2: 32→64 — pool both dims
            self._block(32,  64,  pool=(2, 2)),
            # Block 3: 64→128 — pool height only (keep time resolution)
            self._block(64,  128, pool=(2, 1)),
            # Block 4: 128→out — pool height only
            self._block(128, out_channels, pool=(2, 1)),
        )

    @staticmethod
    def _block(in_c: int, out_c: int, pool: tuple) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=pool, stride=pool),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)           # (B, C, H', W')
        # Collapse height by averaging → (B, C, W')
        x = x.mean(dim=2)
        # Reorder to (B, W', C) = (Batch, Time, Features) for RNN
        x = x.permute(0, 2, 1)
        return x


# ──────────────────────────────────────────────────────────────────────────────
# Sub-module 2: Geometric Feature Encoder (MLP)
# ──────────────────────────────────────────────────────────────────────────────

class GeometricEncoder(nn.Module):
    """
    Small MLP that projects the 26-dim hand-crafted geometric vector
    into a GEOM_EMBED_DIM embedding.
    Input  : (B, RAW_GEOM_DIM)
    Output : (B, GEOM_EMBED_DIM)
    """

    def __init__(
        self,
        in_dim:  int = RAW_GEOM_DIM,
        out_dim: int = config.GEOM_EMBED_DIM,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)               # (B, GEOM_EMBED_DIM)


# ──────────────────────────────────────────────────────────────────────────────
# Sub-module 3: Sequence Decoder (BiLSTM + CTC projection)
# ──────────────────────────────────────────────────────────────────────────────

class BiLSTMDecoder(nn.Module):
    """
    Bidirectional LSTM over the fused (CNN + geometric) feature sequence.
    Input  : (B, T, CNN_OUT + GEOM_EMBED_DIM)
    Output : (T, B, NUM_CLASSES) — log-softmax, ready for CTCLoss
    """

    def __init__(
        self,
        in_dim:      int = config.CNN_OUT_CHANNELS + config.GEOM_EMBED_DIM,
        hidden_size: int = config.RNN_HIDDEN_SIZE,
        num_layers:  int = config.RNN_LAYERS,
        num_classes: int = config.NUM_CLASSES,
    ):
        super().__init__()
        self.rnn = nn.LSTM(
            input_size   = in_dim,
            hidden_size  = hidden_size,
            num_layers   = num_layers,
            batch_first  = True,
            bidirectional= True,
            dropout      = 0.3 if num_layers > 1 else 0.0,
        )
        self.proj = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)             # (B, T, H*2)
        out     = self.proj(out)         # (B, T, C)
        out     = out.permute(1, 0, 2)   # (T, B, C) ← required by CTCLoss
        return F.log_softmax(out, dim=2)


# ──────────────────────────────────────────────────────────────────────────────
# Full Model: Dual-Stream Fusion
# ──────────────────────────────────────────────────────────────────────────────

class HandwritingModel(nn.Module):
    """
    Dual-stream handwriting recognition model.

    Forward args:
        images  : (B, 1, H, W) float tensor
        geom    : (B, RAW_GEOM_DIM) float tensor — geometric features

    Returns:
        log_probs : (T, B, NUM_CLASSES) — for CTCLoss
        T         : sequence length (needed by CTCLoss)
    """

    def __init__(self):
        super().__init__()
        self.cnn_backbone    = CNNBackbone()
        self.geom_encoder    = GeometricEncoder()
        self.bilstm_decoder  = BiLSTMDecoder()

    def forward(
        self,
        images: torch.Tensor,
        geom:   torch.Tensor,
    ) -> tuple[torch.Tensor, int]:

        # ── Stream 1: pixel features ──────────────────────────────────────────
        cnn_feats = self.cnn_backbone(images)         # (B, T, CNN_OUT)
        T = cnn_feats.shape[1]

        # ── Stream 2: geometric features ──────────────────────────────────────
        geom_embed = self.geom_encoder(geom)          # (B, GEOM_EMBED_DIM)
        # Broadcast geometric embedding across all time steps
        geom_embed = geom_embed.unsqueeze(1).expand(-1, T, -1)  # (B, T, GEOM_EMBED_DIM)

        # ── Fusion ────────────────────────────────────────────────────────────
        fused = torch.cat([cnn_feats, geom_embed], dim=2)  # (B, T, CNN+GEOM)

        # ── CTC decode ────────────────────────────────────────────────────────
        log_probs = self.bilstm_decoder(fused)        # (T, B, NUM_CLASSES)

        return log_probs, T


# ──────────────────────────────────────────────────────────────────────────────
# CTC Greedy Decoder (inference)
# ──────────────────────────────────────────────────────────────────────────────

def ctc_greedy_decode(log_probs: torch.Tensor) -> list[list[int]]:
    """
    Greedy best-path decoding for CTC.
    log_probs : (T, B, C)
    Returns   : list of B decoded sequences (as int lists, blank removed)
    """
    # Argmax at each time step
    pred = log_probs.argmax(dim=2)   # (T, B)
    pred = pred.permute(1, 0)        # (B, T)

    results = []
    for seq in pred:
        seq = seq.tolist()
        # Remove consecutive duplicates then remove blank (index 0)
        decoded = []
        prev = None
        for tok in seq:
            if tok != prev:
                if tok != config.BLANK_IDX:
                    decoded.append(tok)
            prev = tok
        results.append(decoded)
    return results


# ──────────────────────────────────────────────────────────────────────────────
# Model summary helper
# ──────────────────────────────────────────────────────────────────────────────

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = HandwritingModel()
    print(f"Total trainable parameters: {count_parameters(model):,}")

    B = 2
    dummy_images = torch.rand(B, 1, config.IMG_HEIGHT, config.IMG_WIDTH)
    dummy_geom   = torch.rand(B, RAW_GEOM_DIM)

    log_probs, T = model(dummy_images, dummy_geom)
    print(f"log_probs shape : {log_probs.shape}")    # (T, B, NUM_CLASSES)
    print(f"Sequence length : {T}")

    decoded = ctc_greedy_decode(log_probs)
    print(f"Decoded (random, untrained): {decoded}")
    print("\n✅  model.py OK")
