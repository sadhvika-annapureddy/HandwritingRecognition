"""
metrics.py
----------
STAGE 4 — Comprehensive Evaluation & Metrics

Tracks:
  • Character Error Rate (CER)
  • Word Error Rate (WER)
  • Exact Match %
  • Top-3 most confused character pairs
  • Per-label-length breakdown (short vs long words)
  • Loss curve tracking
  • Early stopping detector
  • Training health checks (nan loss, exploding gradients)
  • Saves full log to logs/training_log.txt after every epoch
"""

import os
import time
from collections import defaultdict
from dataclasses import dataclass, field

import editdistance
import numpy as np

import config
from data_loader import decode_label

LOG_DIR  = "logs"
LOG_FILE = os.path.join(LOG_DIR, "training_log.txt")


# ── Core error-rate functions ─────────────────────────────────────────────────

def character_error_rate(pred: str, target: str) -> float:
    if len(target) == 0:
        return 0.0
    return editdistance.eval(list(pred), list(target)) / len(target)

def word_error_rate(pred: str, target: str) -> float:
    pred_words   = pred.strip().split()
    target_words = target.strip().split()
    if len(target_words) == 0:
        return 0.0
    return editdistance.eval(pred_words, target_words) / len(target_words)

def exact_match(pred: str, target: str) -> bool:
    return pred.strip() == target.strip()

def prefix_match(pred: str, target: str) -> bool:
    """First character correct — useful early in training."""
    return len(pred) > 0 and len(target) > 0 and pred[0] == target[0]

def length_accuracy(pred: str, target: str) -> bool:
    """Predicted length matches target length."""
    return len(pred) == len(target)


# ── Confusion tracker ─────────────────────────────────────────────────────────

class ConfusionTracker:
    """Tracks which characters get confused most often."""
    def __init__(self):
        self.confusions = defaultdict(int)   # (target_char, pred_char) → count

    def update(self, pred: str, target: str):
        # Align with simple zip (good enough for diagnostics)
        for p, t in zip(pred, target):
            if p != t:
                self.confusions[(t, p)] += 1

    def top_confusions(self, n: int = 5) -> list:
        sorted_items = sorted(self.confusions.items(), key=lambda x: -x[1])
        return sorted_items[:n]

    def reset(self):
        self.confusions.clear()


# ── Per-length breakdown ───────────────────────────────────────────────────────

class LengthBreakdown:
    """Tracks CER broken down by label length (short=1-3, medium=4-6, long=7+)."""
    def __init__(self):
        self.buckets = {"short(1-3)": [], "medium(4-6)": [], "long(7+)": []}

    def update(self, pred: str, target: str):
        cer = character_error_rate(pred, target)
        n   = len(target)
        if n <= 3:
            self.buckets["short(1-3)"].append(cer)
        elif n <= 6:
            self.buckets["medium(4-6)"].append(cer)
        else:
            self.buckets["long(7+)"].append(cer)

    def summary(self) -> dict:
        return {
            k: round(np.mean(v), 4) if v else None
            for k, v in self.buckets.items()
        }

    def reset(self):
        for k in self.buckets:
            self.buckets[k] = []


# ── Early stopping ────────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Stops training if val CER hasn't improved for `patience` epochs.
    Also detects if loss is stuck (not decreasing at all).
    """
    def __init__(self, patience: int = 7, min_delta: float = 0.001):
        self.patience   = patience
        self.min_delta  = min_delta
        self.best_cer   = float("inf")
        self.counter    = 0
        self.should_stop= False

    def step(self, val_cer: float) -> bool:
        if val_cer < self.best_cer - self.min_delta:
            self.best_cer = val_cer
            self.counter  = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop

    def status(self) -> str:
        return f"EarlyStopping: counter={self.counter}/{self.patience}  best_CER={self.best_cer:.4f}"


# ── Training health checks ────────────────────────────────────────────────────

def check_training_health(loss: float, grad_norm: float, epoch: int) -> list[str]:
    """
    Returns a list of warning strings if something looks wrong.
    Empty list = all good.
    """
    warnings = []
    if loss != loss:  # nan check
        warnings.append(f"⚠️  NaN loss at epoch {epoch} — try lowering learning rate in config.py")
    if loss > 100:
        warnings.append(f"⚠️  Very high loss ({loss:.1f}) — model may not be learning")
    if grad_norm > 50:
        warnings.append(f"⚠️  Large gradient norm ({grad_norm:.1f}) — increase GRAD_CLIP in config.py")
    if grad_norm < 1e-6:
        warnings.append(f"⚠️  Near-zero gradient norm — possible vanishing gradient problem")
    return warnings


# ── Main accumulator ──────────────────────────────────────────────────────────

@dataclass
class MetricAccumulator:
    name:           str   = "model"
    total_cer:      float = 0.0
    total_wer:      float = 0.0
    exact_matches:  int   = 0
    prefix_matches: int   = 0
    length_matches: int   = 0
    n_samples:      int   = 0
    confusion:      ConfusionTracker  = field(default_factory=ConfusionTracker)
    length_bd:      LengthBreakdown   = field(default_factory=LengthBreakdown)

    def update(self, preds: list[str], targets: list[str]):
        for pred, target in zip(preds, targets):
            self.total_cer      += character_error_rate(pred, target)
            self.total_wer      += word_error_rate(pred, target)
            self.exact_matches  += int(exact_match(pred, target))
            self.prefix_matches += int(prefix_match(pred, target))
            self.length_matches += int(length_accuracy(pred, target))
            self.n_samples      += 1
            self.confusion.update(pred, target)
            self.length_bd.update(pred, target)

    def compute(self) -> dict:
        n = max(self.n_samples, 1)
        return {
            "CER"           : round(self.total_cer    / n, 4),
            "WER"           : round(self.total_wer    / n, 4),
            "ExactMatch%"   : round(100 * self.exact_matches  / n, 2),
            "PrefixMatch%"  : round(100 * self.prefix_matches / n, 2),
            "LengthMatch%"  : round(100 * self.length_matches / n, 2),
            "n"             : self.n_samples,
        }

    def reset(self):
        self.total_cer = self.total_wer = 0.0
        self.exact_matches = self.prefix_matches = self.length_matches = self.n_samples = 0
        self.confusion.reset()
        self.length_bd.reset()

    def __str__(self):
        r = self.compute()
        return (
            f"[{self.name}]  "
            f"CER={r['CER']:.4f}  "
            f"WER={r['WER']:.4f}  "
            f"Exact={r['ExactMatch%']:.1f}%  "
            f"Prefix={r['PrefixMatch%']:.1f}%  "
            f"LenMatch={r['LengthMatch%']:.1f}%  "
            f"(n={r['n']})"
        )


# ── Epoch logger ──────────────────────────────────────────────────────────────

class EpochLogger:
    """
    Logs every epoch to both console and logs/training_log.txt.
    After training, you can open this file to see exactly where things went wrong.
    """
    def __init__(self):
        os.makedirs(LOG_DIR, exist_ok=True)
        self.history  = []
        self.start_time = time.time()
        # Write header
        with open(LOG_FILE, "w") as f:
            f.write("Handwriting Recognition — Training Log\n")
            f.write("=" * 80 + "\n")
            f.write(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"{'Epoch':>6} | {'TrainLoss':>10} | {'ValLoss':>8} | "
                    f"{'CER':>7} | {'WER':>7} | {'Exact%':>7} | "
                    f"{'Prefix%':>8} | {'LenMatch%':>9} | {'GradNorm':>9} | {'Time':>6}\n")
            f.write("-" * 100 + "\n")

    def log_epoch(
        self,
        epoch:       int,
        train_loss:  float,
        val_loss:    float,
        metrics:     dict,
        grad_norm:   float,
        elapsed:     float,
        warnings:    list[str],
        top_conf:    list,
        len_bd:      dict,
    ):
        row = {
            "epoch"      : epoch,
            "train_loss" : train_loss,
            "val_loss"   : val_loss,
            **metrics,
            "grad_norm"  : grad_norm,
            "elapsed"    : elapsed,
        }
        self.history.append(row)

        # ── Console print ──────────────────────────────────────────────────────
        print(
            f"\n  📊 Epoch {epoch:03d} Summary\n"
            f"     Train Loss   : {train_loss:.4f}\n"
            f"     Val   Loss   : {val_loss:.4f}\n"
            f"     CER          : {metrics['CER']:.4f}   ← lower is better (target: <0.10)\n"
            f"     WER          : {metrics['WER']:.4f}\n"
            f"     Exact Match  : {metrics['ExactMatch%']:.1f}%\n"
            f"     Prefix Match : {metrics['PrefixMatch%']:.1f}%  ← first char correct\n"
            f"     Length Match : {metrics['LengthMatch%']:.1f}%  ← right word length\n"
            f"     Grad Norm    : {grad_norm:.3f}\n"
            f"     Time         : {elapsed:.1f}s"
        )

        # Length breakdown
        print(f"     CER by length: ", end="")
        for bucket, val in len_bd.items():
            print(f"{bucket}={val if val is not None else 'N/A'}  ", end="")
        print()

        # Top confusions
        if top_conf:
            print(f"     Top confusions: ", end="")
            for (t, p), cnt in top_conf[:3]:
                print(f"'{t}'→'{p}'({cnt})  ", end="")
            print()

        # Warnings
        for w in warnings:
            print(f"     {w}")

        # ── File log ───────────────────────────────────────────────────────────
        with open(LOG_FILE, "a") as f:
            f.write(
                f"{epoch:>6} | {train_loss:>10.4f} | {val_loss:>8.4f} | "
                f"{metrics['CER']:>7.4f} | {metrics['WER']:>7.4f} | "
                f"{metrics['ExactMatch%']:>7.2f} | "
                f"{metrics['PrefixMatch%']:>8.2f} | "
                f"{metrics['LengthMatch%']:>9.2f} | "
                f"{grad_norm:>9.3f} | {elapsed:>5.1f}s\n"
            )
            if warnings:
                for w in warnings:
                    f.write(f"         {w}\n")
            if top_conf:
                conf_str = "  ".join(f"'{t}'->'{p}'({c})" for (t,p),c in top_conf[:3])
                f.write(f"         Confusions: {conf_str}\n")
            len_str = "  ".join(f"{k}={v}" for k,v in len_bd.items())
            f.write(f"         By length : {len_str}\n")

    def finalize(self, test_metrics: dict):
        with open(LOG_FILE, "a") as f:
            f.write("\n" + "=" * 80 + "\n")
            f.write("FINAL TEST RESULTS\n")
            f.write(f"  CER         : {test_metrics.get('CER', 'N/A')}\n")
            f.write(f"  WER         : {test_metrics.get('WER', 'N/A')}\n")
            f.write(f"  Exact Match : {test_metrics.get('ExactMatch%', 'N/A')}%\n")
            f.write(f"  Finished    : {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            total = time.time() - self.start_time
            f.write(f"  Total time  : {total/3600:.2f} hours\n")
        print(f"\n  📄 Full log saved to: {LOG_FILE}")

    def diagnose(self):
        """Print a diagnosis of where training went wrong based on history."""
        if len(self.history) < 2:
            return
        print("\n" + "=" * 60)
        print("  TRAINING DIAGNOSIS")
        print("=" * 60)

        cers = [r["CER"] for r in self.history]
        losses = [r["train_loss"] for r in self.history]

        # Check if loss is decreasing
        if losses[-1] >= losses[0]:
            print("  ⚠️  Loss did not decrease — model may not be learning")
            print("     → Try: lower LEARNING_RATE in config.py (e.g. 1e-4)")
        else:
            improvement = (losses[0] - losses[-1]) / losses[0] * 100
            print(f"  ✅ Loss improved by {improvement:.1f}%")

        # Check CER trend
        if len(cers) >= 5:
            early_cer = np.mean(cers[:3])
            late_cer  = np.mean(cers[-3:])
            if late_cer < early_cer:
                print(f"  ✅ CER improving: {early_cer:.3f} → {late_cer:.3f}")
            else:
                print(f"  ⚠️  CER not improving: {early_cer:.3f} → {late_cer:.3f}")
                print("     → Try: more epochs, or reduce BATCH_SIZE to 4")

        # Best epoch
        best = min(self.history, key=lambda r: r["CER"])
        print(f"  🏆 Best epoch: {best['epoch']} with CER={best['CER']:.4f}")
        print("=" * 60)


# ── Helpers used by train.py ───────────────────────────────────────────────────

def indices_to_strings(batch_indices: list[list[int]]) -> list[str]:
    return [decode_label(seq) for seq in batch_indices]

def show_predictions(preds: list[str], targets: list[str], n: int = 10):
    print(f"\n{'PREDICTED':<25} {'TARGET':<25} CER")
    print("-" * 60)
    for pred, tgt in zip(preds[:n], targets[:n]):
        cer = character_error_rate(pred, tgt)
        sym = "✅" if cer == 0 else "❌"
        print(f"{pred:<25} {tgt:<25} {cer:.3f} {sym}")
    print()

def print_comparison_table(results: dict):
    header = f"{'Model':<20} {'CER':>8} {'WER':>8} {'Exact%':>10}"
    sep    = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for name, m in results.items():
        print(f"{name:<20} {m.get('CER',0):>8.4f} {m.get('WER',0):>8.4f} {m.get('ExactMatch%',0):>9.1f}%")
    print(sep + "\n")


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    acc = MetricAccumulator(name="test")
    acc.update(["KEVIN", "CLOTAIRE", "LNA", "JULSS", "CHERPIN"],
               ["KEVIN", "clotaire", "LENA", "JULES", "CHERPIN"])
    print(acc)
    print("Length breakdown:", acc.length_bd.summary())
    print("Top confusions  :", acc.confusion.top_confusions(3))

    es = EarlyStopping(patience=3)
    for cer in [0.9, 0.8, 0.75, 0.75, 0.75, 0.75]:
        stopped = es.step(cer)
        print(f"CER={cer}  {es.status()}  stop={stopped}")

    print("\n✅  metrics.py OK")