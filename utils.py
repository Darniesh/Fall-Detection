"""
utils.py
========
Shared utilities used across all modules:
  - set_seed          : reproducibility
  - AverageMeter      : running average tracker
  - EarlyStopping     : stops training when val loss stagnates
  - plot_training_curves : loss/accuracy over epochs
  - compute_fall_metrics : sensitivity, specificity, F1 for fall class
  - Logger            : file + console logging
"""

import os
import random
import logging
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (f1_score, recall_score, precision_score,
                              confusion_matrix)
from typing import Optional


# ─────────────────────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────
def set_seed(seed: int = 42):
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ─────────────────────────────────────────────────────────────
# AVERAGE METER
# ─────────────────────────────────────────────────────────────
class AverageMeter:
    """Computes and stores the running average of a value (e.g. loss)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val   = 0.0
        self.avg   = 0.0
        self.sum   = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val    = val
        self.sum   += val * n
        self.count += n
        self.avg    = self.sum / self.count


# ─────────────────────────────────────────────────────────────
# EARLY STOPPING
# ─────────────────────────────────────────────────────────────
class EarlyStopping:
    """
    Stop training when validation loss doesn't improve for `patience` epochs.
    """

    def __init__(self, patience: int = 10, min_delta: float = 1e-4,
                 verbose: bool = True):
        self.patience    = patience
        self.min_delta   = min_delta
        self.verbose     = verbose
        self.best_loss   = float("inf")
        self.counter     = 0
        self.should_stop = False

    def __call__(self, val_loss: float):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
        else:
            self.counter += 1
            if self.verbose:
                print(f"  [EarlyStopping] No improvement for {self.counter}/{self.patience} epochs")
            if self.counter >= self.patience:
                self.should_stop = True

    def reset(self):
        self.best_loss   = float("inf")
        self.counter     = 0
        self.should_stop = False


# ─────────────────────────────────────────────────────────────
# TRAINING CURVE PLOT
# ─────────────────────────────────────────────────────────────
def plot_training_curves(history: dict, save_path: str):
    """
    Plot loss and accuracy over epochs.

    Args:
        history  : dict with keys 'train_loss', 'val_loss', 'train_acc', 'val_acc'
        save_path: where to save the PNG
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    ax1.plot(epochs, history["train_loss"], label="Train Loss", color="#2196F3")
    ax1.plot(epochs, history["val_loss"],   label="Val Loss",   color="#F44336")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.legend(); ax1.grid(alpha=0.3)

    # Accuracy
    ax2.plot(epochs, history["train_acc"], label="Train Acc", color="#4CAF50")
    ax2.plot(epochs, history["val_acc"],   label="Val Acc",   color="#FF9800")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Training & Validation Accuracy")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"[Plot] Training curves → {save_path}")


# ─────────────────────────────────────────────────────────────
# FALL-SPECIFIC METRICS
# ─────────────────────────────────────────────────────────────
def compute_fall_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                          fall_class: int = 3) -> dict:
    """
    Compute fall-specific evaluation metrics.

    - Sensitivity (Recall for FALL)   = TP / (TP + FN)
    - Specificity                      = TN / (TN + FP)
    - Precision for FALL               = TP / (TP + FP)
    - F1 for FALL
    - Overall accuracy

    Args:
        y_true     : ground truth labels
        y_pred     : predicted labels
        fall_class : integer index of the FALL class (default 3)

    Returns:
        dict of metric names → float values
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Binary: 1 = fall, 0 = not fall
    bin_true = (y_true == fall_class).astype(int)
    bin_pred = (y_pred == fall_class).astype(int)

    TP = int(((bin_true == 1) & (bin_pred == 1)).sum())
    TN = int(((bin_true == 0) & (bin_pred == 0)).sum())
    FP = int(((bin_true == 0) & (bin_pred == 1)).sum())
    FN = int(((bin_true == 1) & (bin_pred == 0)).sum())

    sensitivity  = TP / max(TP + FN, 1)    # recall for fall
    specificity  = TN / max(TN + FP, 1)
    precision    = TP / max(TP + FP, 1)
    f1_fall      = (2 * precision * sensitivity / max(precision + sensitivity, 1e-6))
    accuracy     = (y_true == y_pred).mean()

    # Multi-class metrics (macro)
    macro_f1     = f1_score(y_true, y_pred, average="macro", zero_division=0)
    macro_prec   = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)

    return {
        "TP"           : TP,
        "TN"           : TN,
        "FP"           : FP,
        "FN"           : FN,
        "sensitivity"  : sensitivity,
        "specificity"  : specificity,
        "precision_fall": precision,
        "f1_fall"      : f1_fall,
        "accuracy"     : accuracy,
        "macro_f1"     : macro_f1,
        "macro_prec"   : macro_prec,
        "macro_recall" : macro_recall,
    }


def print_fall_metrics(metrics: dict):
    """Pretty-print fall metrics to console."""
    print("\n  Fall Detection Metrics:")
    print(f"    Sensitivity (Recall-Fall) : {metrics['sensitivity']:.4f}")
    print(f"    Specificity               : {metrics['specificity']:.4f}")
    print(f"    Precision (Fall)          : {metrics['precision_fall']:.4f}")
    print(f"    F1 (Fall)                 : {metrics['f1_fall']:.4f}")
    print(f"    Overall Accuracy          : {metrics['accuracy']:.4f}")
    print(f"    Macro F1                  : {metrics['macro_f1']:.4f}")
    print(f"    TP={metrics['TP']}  TN={metrics['TN']}  "
          f"FP={metrics['FP']}  FN={metrics['FN']}")


# ─────────────────────────────────────────────────────────────
# SIMPLE FILE LOGGER
# ─────────────────────────────────────────────────────────────
class Logger:
    """Dual console + file logger."""

    def __init__(self, log_path: str):
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        logging.basicConfig(
            level   = logging.INFO,
            format  = "%(asctime)s  %(message)s",
            handlers= [
                logging.FileHandler(log_path),
                logging.StreamHandler(),
            ]
        )
        self._logger = logging.getLogger("FallDetection")

    def info(self, msg: str):
        self._logger.info(msg)

    def warning(self, msg: str):
        self._logger.warning(msg)

    def error(self, msg: str):
        self._logger.error(msg)


# ─────────────────────────────────────────────────────────────
# DEVICE HELPER
# ─────────────────────────────────────────────────────────────
def get_device(prefer_gpu: bool = True) -> torch.device:
    """Return best available device."""
    if prefer_gpu and torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"[Device] Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        dev = torch.device("cpu")
        print("[Device] Using CPU")
    return dev


# ─────────────────────────────────────────────────────────────
# PROGRESS BAR (no external dependencies)
# ─────────────────────────────────────────────────────────────
def progress_bar(current: int, total: int, prefix: str = "", bar_len: int = 30):
    filled = int(bar_len * current / max(total, 1))
    bar    = "█" * filled + "░" * (bar_len - filled)
    pct    = current / max(total, 1) * 100
    print(f"\r{prefix} [{bar}] {pct:5.1f}%  {current}/{total}", end="", flush=True)
    if current >= total:
        print()
