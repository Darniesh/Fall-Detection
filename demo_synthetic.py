"""
demo_synthetic.py
=================
Full end-to-end DEMO that runs WITHOUT real datasets.

Generates synthetic skeleton sequences → trains DSTE for a few epochs →
runs inference → produces all output files (plots, video, report).

This is ideal for verifying the entire pipeline works before connecting
your real NTU / UR Fall data.

Usage:
    python demo_synthetic.py
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model         import build_model, save_checkpoint, mpct_consistency_loss
from utils         import set_seed, AverageMeter, plot_training_curves, \
                          compute_fall_metrics, print_fall_metrics
from visualization import (ActivityTimelinePlot, ConfidencePlot,
                            print_activity_log, generate_summary_report,
                            plot_confusion_matrix_full)
from data_loader   import CLASS_NAMES


# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
SEED        = 42
NUM_SAMPLES = 400       # total synthetic sequences
SEQ_LEN     = 60        # frames per sequence
NUM_JOINTS  = 33        # MediaPipe joints
NUM_CLASSES = 4
EPOCHS      = 15
BATCH_SIZE  = 32
LR          = 1e-3
OUTPUT_DIR  = "outputs/demo"
MODEL_DIR   = "models"

set_seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR,  exist_ok=True)
device = torch.device("cpu")   # demo runs on CPU


# ─────────────────────────────────────────────────────────────
# SYNTHETIC DATA GENERATOR
# ─────────────────────────────────────────────────────────────
def generate_synthetic_skeleton(class_idx: int,
                                  seq_len: int = SEQ_LEN,
                                  num_joints: int = NUM_JOINTS) -> np.ndarray:
    """
    Create a synthetic (seq_len, num_joints, 3) skeleton with class-specific patterns.

    Class patterns (simplified geometry):
      0 Walking : joints oscillate horizontally over time
      1 Sitting : upper body still, legs bent (low Y variance)
      2 Lying   : all joints near same Y level
      3 Falling : rapid transition from upright to horizontal
    """
    t = np.linspace(0, 1, seq_len)
    skeleton = np.random.randn(seq_len, num_joints, 3).astype(np.float32) * 0.05

    if class_idx == 0:   # Walking: horizontal oscillation
        skeleton[:, :, 0] += np.sin(t * 4 * np.pi)[:, None] * 0.3
        skeleton[:, :, 1] += np.linspace(0, -1, seq_len)[:, None] * 0.1

    elif class_idx == 1:  # Sitting: compact, low movement
        skeleton[:, :, 1] += 0.5   # higher Y (lower in frame)
        skeleton[:, :11, 1] -= 0.3  # upper body higher

    elif class_idx == 2:  # Lying: all joints at similar Y
        skeleton[:, :, 1]  = 0.8 + np.random.randn(seq_len, num_joints) * 0.05
        skeleton[:, :, 0] += np.random.randn(seq_len, num_joints) * 0.4

    elif class_idx == 3:  # Falling: rapid tilt from upright to horizontal
        upright     = np.zeros((num_joints, 3))
        upright[:, 1] = np.linspace(0, 1, num_joints)  # vertical spread
        horizontal  = np.zeros((num_joints, 3))
        horizontal[:, 0] = np.linspace(0, 1, num_joints)  # horizontal spread
        horizontal[:, 1] = 0.9
        for i, ti in enumerate(t):
            alpha = ti ** 0.5   # fast transition
            skeleton[i] += (1 - alpha) * upright + alpha * horizontal

    # Normalize to [-1, 1]
    skeleton = (skeleton - skeleton.mean()) / (skeleton.std() + 1e-6)
    return skeleton


def build_synthetic_dataset(num_samples=NUM_SAMPLES):
    """Build a balanced synthetic dataset."""
    per_class = num_samples // NUM_CLASSES
    X, y = [], []
    for cls_idx in range(NUM_CLASSES):
        for _ in range(per_class):
            skel = generate_synthetic_skeleton(cls_idx)
            X.append(skel)
            y.append(cls_idx)
    X = np.stack(X)   # (N, T, J, 3)
    y = np.array(y)
    # Shuffle
    perm = np.random.permutation(len(X))
    return X[perm], y[perm]


# ─────────────────────────────────────────────────────────────
# TRAINING HELPERS
# ─────────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    meter = AverageMeter(); correct = 0; total = 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits, decorr = model(X_batch)
        loss = criterion(logits, y_batch) + 0.01 * decorr
        optimizer.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        meter.update(loss.item(), X_batch.size(0))
        correct += (logits.argmax(1) == y_batch).sum().item()
        total   += y_batch.size(0)
    return meter.avg, correct / total * 100


@torch.no_grad()
def eval_epoch(model, loader, criterion):
    model.eval()
    meter = AverageMeter(); all_p = []; all_l = []
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits, _ = model(X_batch)
        loss = criterion(logits, y_batch)
        meter.update(loss.item(), X_batch.size(0))
        all_p.extend(logits.argmax(1).cpu().numpy())
        all_l.extend(y_batch.cpu().numpy())
    acc = (np.array(all_p) == np.array(all_l)).mean() * 100
    return meter.avg, acc, np.array(all_p), np.array(all_l)


# ─────────────────────────────────────────────────────────────
# FAKE VIDEO + INFERENCE DEMO
# ─────────────────────────────────────────────────────────────
def generate_fake_video(output_path: str, num_frames: int = 150,
                         w: int = 640, h: int = 480, fps: float = 25.0):
    """Create a blank colour video to simulate input."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    colours = [(0, 180, 0), (0, 150, 200), (180, 0, 200), (0, 0, 220)]
    labels  = ["Walking", "Sitting", "Lying", "FALLING!"]
    for i in range(num_frames):
        seg    = (i * 4) // num_frames
        colour = colours[seg]
        frame  = np.full((h, w, 3), colour, dtype=np.uint8)
        cv2.putText(frame, labels[seg], (w//2 - 80, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 3)
        cv2.putText(frame, f"Frame {i:04d}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
        writer.write(frame)
    writer.release()


def simulate_inference(model, num_windows: int = 20, fps: float = 25.0):
    """Generate fake window_results as if we ran the video pipeline."""
    results = []
    import torch.nn.functional as F
    model.eval()
    for w in range(num_windows):
        # Synthetic input for each window
        cls_true = min(w // (num_windows // 4), 3)
        skel = generate_synthetic_skeleton(cls_true)
        x    = torch.FloatTensor(skel).unsqueeze(0).to(device)
        with torch.no_grad():
            logits, _ = model(x)
            probs      = F.softmax(logits, dim=-1).squeeze(0).numpy()
        pred_cls  = int(probs.argmax())
        confidence= float(probs[pred_cls])
        is_fall   = (pred_cls == 3 and confidence > 0.5)

        start_f = w * 30
        results.append({
            "window"     : w,
            "start_frame": start_f,
            "end_frame"  : start_f + 59,
            "class_idx"  : pred_cls,
            "class_name" : CLASS_NAMES[pred_cls],
            "confidence" : confidence,
            "probs"      : probs,
            "is_fall"    : is_fall,
        })
    return results


# ─────────────────────────────────────────────────────────────
# MAIN DEMO
# ─────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  FALL DETECTION SYSTEM – SYNTHETIC DEMO")
    print("=" * 60)

    # ── 1. Generate synthetic data ───────────────────────────
    print("\n[1/6] Generating synthetic skeleton data …")
    X, y = build_synthetic_dataset(NUM_SAMPLES)
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    train_ds = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    val_ds   = TensorDataset(torch.FloatTensor(X_val),   torch.LongTensor(y_val))
    train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_ld   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)
    print(f"  Train: {len(train_ds)}  |  Val: {len(val_ds)}")

    # ── 2. Build model ───────────────────────────────────────
    print("\n[2/6] Building DSTE model …")
    model     = build_model(num_joints=NUM_JOINTS, num_classes=NUM_CLASSES, device="cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ── 3. Train ─────────────────────────────────────────────
    print("\n[3/6] Training …")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    for ep in range(1, EPOCHS + 1):
        tl, ta = train_epoch(model, train_ld, optimizer, criterion)
        vl, va, _, _ = eval_epoch(model, val_ld, criterion)
        history["train_loss"].append(tl); history["val_loss"].append(vl)
        history["train_acc"].append(ta);  history["val_acc"].append(va)
        print(f"  Epoch [{ep:2d}/{EPOCHS}]  "
              f"Train Loss: {tl:.4f}  Acc: {ta:.1f}%  |  "
              f"Val Loss: {vl:.4f}  Acc: {va:.1f}%")

    # ── 4. Evaluate ──────────────────────────────────────────
    print("\n[4/6] Final evaluation …")
    _, _, val_preds, val_labels = eval_epoch(model, val_ld, criterion)
    metrics = compute_fall_metrics(val_labels, val_preds, fall_class=3)
    print_fall_metrics(metrics)

    # ── 5. Save artefacts ────────────────────────────────────
    print("\n[5/6] Saving model + plots …")
    save_checkpoint(model, optimizer, EPOCHS, vl,
                    os.path.join(MODEL_DIR, "dste_demo.pth"))

    plot_training_curves(history,
                         save_path=os.path.join(OUTPUT_DIR, "training_curves.png"))
    plot_confusion_matrix_full(val_labels, val_preds,
                               save_path=os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
                               title="Demo Confusion Matrix")

    # ── 6. Simulate video inference ──────────────────────────
    print("\n[6/6] Simulating video inference …")
    fake_video_path = os.path.join(OUTPUT_DIR, "fake_input.mp4")
    generate_fake_video(fake_video_path)
    print(f"  Fake video → {fake_video_path}")

    window_results = simulate_inference(model, num_windows=24, fps=25.0)
    print_activity_log(window_results, fps=25.0, window_size=60, stride=15)

    meta = {"fps": 25.0, "duration_sec": 24 * 60 / 25.0,
            "total_frames": 24 * 60, "width": 640, "height": 480}
    generate_summary_report(window_results, meta,
                            save_path=os.path.join(OUTPUT_DIR, "report.txt"))
    ActivityTimelinePlot(window_results, fps=25.0, window_size=60,
                         save_path=os.path.join(OUTPUT_DIR, "activity_timeline.png"))
    ConfidencePlot(window_results, fps=25.0, window_size=60,
                   save_path=os.path.join(OUTPUT_DIR, "confidence_plot.png"))

    print("\n" + "=" * 60)
    print("  DEMO COMPLETE")
    print(f"  All outputs saved to: {OUTPUT_DIR}/")
    print("  Files generated:")
    for f in os.listdir(OUTPUT_DIR):
        print(f"    {f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
