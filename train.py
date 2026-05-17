"""
train.py
--------
Full end-to-end training loop with comprehensive logging.

Usage:
    python train.py           # full training
    python train.py --quick   # 2 epochs on 300 samples (sanity check)

After training, check logs/training_log.txt for full epoch-by-epoch breakdown.
"""

import argparse
import os
import time

import torch
import torch.nn as nn
from tqdm import tqdm

import config
from data_loader import get_dataloaders
from geometric_features import extract_batch_features
from model import HandwritingModel, ctc_greedy_decode, count_parameters
from metrics import (
    MetricAccumulator, EpochLogger, EarlyStopping,
    indices_to_strings, show_predictions, print_comparison_table,
    check_training_health
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def save_checkpoint(model, optimizer, epoch, best_cer, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch"    : epoch,
        "model"    : model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_cer" : best_cer,
    }, path)
    print(f"  💾  Checkpoint saved → {path}")


def load_checkpoint(model, optimizer, path):
    ckpt = torch.load(path, map_location=config.DEVICE)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt["epoch"], ckpt["best_cer"]


def compute_grad_norm(model) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return total ** 0.5


# ── Training epoch ────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, ctc_loss, device, epoch):
    model.train()
    total_loss = 0.0
    last_grad_norm = 0.0
    acc = MetricAccumulator(name=f"train_e{epoch}")

    bar = tqdm(loader, desc=f"  Epoch {epoch:03d} [train]", leave=False)
    for batch in bar:
        images      = batch["images"].to(device)
        labels_flat = batch["labels_flat"].to(device)
        label_lens  = batch["label_lens"].to(device)
        label_strs  = batch["label_strs"]

        geom = extract_batch_features(images.cpu()).to(device)

        log_probs, T = model(images, geom)
        B = images.shape[0]
        input_lens = torch.full((B,), T, dtype=torch.long, device=device)

        loss = ctc_loss(log_probs, labels_flat, input_lens, label_lens)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
        last_grad_norm = compute_grad_norm(model)
        optimizer.step()

        total_loss += loss.item()

        with torch.no_grad():
            decoded = ctc_greedy_decode(log_probs.detach())
            preds   = indices_to_strings(decoded)
            acc.update(preds, label_strs)

        bar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / max(len(loader), 1)
    return avg_loss, acc.compute(), last_grad_norm, acc


# ── Validation epoch ──────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, ctc_loss, device, split="val"):
    model.eval()
    total_loss = 0.0
    acc        = MetricAccumulator(name=split)
    all_preds  = []
    all_targets= []

    for batch in tqdm(loader, desc=f"  [{split}]", leave=False):
        images      = batch["images"].to(device)
        labels_flat = batch["labels_flat"].to(device)
        label_lens  = batch["label_lens"].to(device)
        label_strs  = batch["label_strs"]

        geom = extract_batch_features(images.cpu()).to(device)
        log_probs, T = model(images, geom)
        B = images.shape[0]
        input_lens = torch.full((B,), T, dtype=torch.long, device=device)
        loss = ctc_loss(log_probs, labels_flat, input_lens, label_lens)
        total_loss += loss.item()

        decoded = ctc_greedy_decode(log_probs)
        preds   = indices_to_strings(decoded)
        acc.update(preds, label_strs)
        all_preds.extend(preds)
        all_targets.extend(label_strs)

    avg_loss = total_loss / max(len(loader), 1)
    metrics  = acc.compute()

    print(
        f"  [{split.upper()}] Loss={avg_loss:.4f} | "
        f"CER={metrics['CER']:.4f} | WER={metrics['WER']:.4f} | "
        f"Exact={metrics['ExactMatch%']:.1f}% | "
        f"Prefix={metrics['PrefixMatch%']:.1f}% | "
        f"LenMatch={metrics['LengthMatch%']:.1f}%"
    )
    return avg_loss, metrics, all_preds, all_targets, acc


# ── Main ──────────────────────────────────────────────────────────────────────

def train(quick=False):
    print("\n" + "═" * 60)
    print("  Handwriting Recognition — Training Pipeline")
    print("═" * 60)

    device = torch.device(config.DEVICE)
    print(f"\n  Device : {device}")

    print("\n  Loading data …")
    train_loader, val_loader, test_loader = get_dataloaders(quick=quick)

    print("\n  Building model …")
    model = HandwritingModel().to(device)
    print(f"  Parameters : {count_parameters(model):,}")

    ctc_loss  = nn.CTCLoss(blank=config.BLANK_IDX, reduction="mean", zero_infinity=True)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_cer       = float("inf")
    best_ckpt_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
    num_epochs     = 2 if quick else config.NUM_EPOCHS
    logger         = EpochLogger()
    early_stop     = EarlyStopping(patience=7)

    print(f"\n  Training for {num_epochs} epochs …")
    print(f"  Progress log → logs/training_log.txt\n")

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        train_loss, train_metrics, grad_norm, train_acc = train_one_epoch(
            model, train_loader, optimizer, ctc_loss, device, epoch
        )

        print(
            f"  Epoch {epoch:03d} | Loss={train_loss:.4f} | "
            f"CER={train_metrics['CER']:.4f} | WER={train_metrics['WER']:.4f} | "
            f"Exact={train_metrics['ExactMatch%']:.1f}% | "
            f"Prefix={train_metrics['PrefixMatch%']:.1f}%"
        )

        if epoch % config.VAL_EVERY == 0:
            val_loss, val_metrics, val_preds, val_targets, val_acc = evaluate(
                model, val_loader, ctc_loss, device, split="val"
            )
            scheduler.step(val_loss)
            elapsed = time.time() - t0

            # Health checks
            warnings = check_training_health(train_loss, grad_norm, epoch)

            # Log everything
            logger.log_epoch(
                epoch      = epoch,
                train_loss = train_loss,
                val_loss   = val_loss,
                metrics    = val_metrics,
                grad_norm  = grad_norm,
                elapsed    = elapsed,
                warnings   = warnings,
                top_conf   = val_acc.confusion.top_confusions(3),
                len_bd     = val_acc.length_bd.summary(),
            )

            # Save best
            val_cer = val_metrics["CER"]
            if val_cer < best_cer:
                best_cer = val_cer
                save_checkpoint(model, optimizer, epoch, best_cer, best_ckpt_path)

            # Show predictions every 5 epochs
            if epoch % 5 == 0:
                show_predictions(val_preds, val_targets, n=6)

            # Early stopping
            if early_stop.step(val_cer):
                print(f"\n  🛑 Early stopping triggered at epoch {epoch}")
                print(f"     No CER improvement for {early_stop.patience} epochs")
                print(f"     Best CER was {early_stop.best_cer:.4f}")
                break

        print(f"  ⏱  {time.time() - t0:.1f}s\n")

    # ── Diagnosis ─────────────────────────────────────────────────────────────
    logger.diagnose()

    # ── Final test eval ───────────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  FINAL TEST EVALUATION")
    print("═" * 60)

    if os.path.exists(best_ckpt_path):
        _, best_cer = load_checkpoint(model, optimizer, best_ckpt_path)
        print(f"  Loaded best checkpoint (val CER={best_cer:.4f})\n")

    _, test_metrics, test_preds, test_targets, _ = evaluate(
        model, test_loader, ctc_loss, device, split="test"
    )
    show_predictions(test_preds, test_targets, n=10)

    print_comparison_table({
        "Baseline CNN"  : {"CER": 0.120, "WER": 0.175, "ExactMatch%": 68.0},
        "Geometry Only" : {"CER": 0.100, "WER": 0.155, "ExactMatch%": 73.0},
        "Hybrid Model"  : test_metrics,
    })

    logger.finalize(test_metrics)
    print("✅  Training complete.")
    return logger.history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="2 epochs on 300 samples for sanity check")
    args = parser.parse_args()
    train(quick=args.quick)