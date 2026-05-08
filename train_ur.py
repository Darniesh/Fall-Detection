"""
train_ur.py
===========
Stage 2: Fine-tune the DSTE model (pre-trained on NTU) on the
         UR Fall Detection Dataset.

Key differences from Stage 1:
  - Images (PNG sequences) → skeleton extraction via MediaPipe
  - Heavy class weighting to prioritize FALL class
  - Lower learning rate (fine-tuning)
  - Fall-specific metrics: sensitivity, specificity

Usage:
    python train_ur.py --data_dir /path/to/ur_fall_dataset \
                       --pretrained models/dste_ntu_best.pth \
                       --save_dir   models/ \
                       --epochs     30
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, WeightedRandomSampler
from sklearn.metrics import (classification_report, confusion_matrix,
                              f1_score, recall_score, precision_score)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from data_loader    import URFallDataset, CLASS_NAMES
from model          import DSTEModel, build_model, save_checkpoint, \
                           load_checkpoint, mpct_consistency_loss
from pose_extraction import PoseExtractor
from preprocessing  import SkeletonAugmentor
from utils          import set_seed, AverageMeter, EarlyStopping, \
                           plot_training_curves, compute_fall_metrics


# ─────────────────────────────────────────────────────────────
# ARGUMENT PARSER
# ─────────────────────────────────────────────────────────────
def get_args():
    parser = argparse.ArgumentParser(description="Stage 2: Fine-tune on UR Fall")
    parser.add_argument("--data_dir",    type=str, default="data/ur_fall",
                        help="Root of UR Fall dataset")
    parser.add_argument("--pretrained",  type=str, default="models/dste_ntu_best.pth",
                        help="Path to Stage-1 checkpoint")
    parser.add_argument("--save_dir",    type=str, default="models")
    parser.add_argument("--epochs",      type=int, default=30)
    parser.add_argument("--batch_size",  type=int, default=16)
    parser.add_argument("--lr",          type=float, default=1e-4,
                        help="Lower LR for fine-tuning")
    parser.add_argument("--weight_decay",type=float, default=1e-4)
    parser.add_argument("--val_split",   type=float, default=0.2)
    parser.add_argument("--seq_len",     type=int, default=60)
    parser.add_argument("--fall_weight", type=float, default=5.0,
                        help="Extra loss weight for FALL class")
    parser.add_argument("--seed",        type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--patience",    type=int, default=8)
    parser.add_argument("--freeze_backbone", action="store_true",
                        help="Freeze spatial/temporal encoders, train head only")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────
# WEIGHTED SAMPLER  – over-sample FALL sequences
# ─────────────────────────────────────────────────────────────
def make_weighted_sampler(dataset, fall_oversample: float = 3.0) -> WeightedRandomSampler:
    """
    Create a sampler that over-samples the FALL class by fall_oversample×.
    """
    labels = [int(dataset[i][1]) for i in range(len(dataset))]
    class_counts = np.bincount(labels, minlength=4).astype(float)
    class_counts = np.where(class_counts == 0, 1, class_counts)

    # Base weight = inverse frequency
    class_weights = 1.0 / class_counts

    # Boost FALL class (index 3)
    class_weights[3] *= fall_oversample

    sample_weights = [class_weights[l] for l in labels]
    sampler = WeightedRandomSampler(
        weights     = sample_weights,
        num_samples = len(sample_weights),
        replacement = True,
    )
    return sampler


# ─────────────────────────────────────────────────────────────
# FINE-TUNE TRAINING LOOP
# ─────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion,
                    device, augmentor, mpct_weight=0.1):
    model.train()
    loss_meter = AverageMeter()
    correct = 0; total = 0

    for skeletons, labels in loader:
        skeletons = skeletons.to(device)
        labels    = labels.to(device)

        logits_a, decorr_loss = model(skeletons)
        ce_loss  = criterion(logits_a, labels)

        # MPCT consistency
        mpct_loss = torch.tensor(0.0, device=device)
        if mpct_weight > 0:
            skel_np = skeletons.cpu().numpy()
            skel_b  = torch.FloatTensor(
                np.stack([augmentor(s) for s in skel_np])
            ).to(device)
            logits_b, _ = model(skel_b)
            mpct_loss   = mpct_consistency_loss(logits_a, logits_b)

        loss = ce_loss + mpct_weight * mpct_loss + 0.01 * decorr_loss

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        loss_meter.update(loss.item(), skeletons.size(0))
        preds    = logits_a.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    return loss_meter.avg, correct / total * 100


# ─────────────────────────────────────────────────────────────
# VALIDATION WITH FALL METRICS
# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    loss_meter = AverageMeter()
    all_preds  = []; all_labels = []

    for skeletons, labels in loader:
        skeletons = skeletons.to(device)
        labels    = labels.to(device)
        logits, _ = model(skeletons)
        loss      = criterion(logits, labels)
        loss_meter.update(loss.item(), skeletons.size(0))
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    accuracy   = (all_preds == all_labels).mean() * 100
    metrics    = compute_fall_metrics(all_labels, all_preds, fall_class=3)

    return loss_meter.avg, accuracy, all_preds, all_labels, metrics


# ─────────────────────────────────────────────────────────────
# CONFUSION MATRIX PLOT
# ─────────────────────────────────────────────────────────────
def plot_confusion_matrix(labels, preds, save_path: str):
    cm = confusion_matrix(labels, preds, labels=[0, 1, 2, 3])
    present = sorted(set(labels) | set(preds))
    names   = [CLASS_NAMES[i] for i in present]
    cm_sub  = cm[np.ix_(present, present)]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm_sub, annot=True, fmt="d", cmap="Blues",
                xticklabels=names, yticklabels=names, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix – UR Fall Fine-tune")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"[Plot] Confusion matrix → {save_path}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    args = get_args()
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 2] Device: {device}")

    # ── Pose extractor for image → skeleton ──────────────────
    print("[Stage 2] Initialising MediaPipe Pose extractor …")
    pose_extractor = PoseExtractor(static_image_mode=True, model_complexity=1)

    # ── Load UR Fall dataset ─────────────────────────────────
    print(f"[Stage 2] Loading UR Fall dataset from: {args.data_dir}")
    full_dataset = URFallDataset(
        root_dir       = args.data_dir,
        pose_extractor = pose_extractor,
        seq_len        = args.seq_len,
    )

    if len(full_dataset) == 0:
        print("[ERROR] No sequences found! Check your data_dir path.")
        print("  Expected subfolders named 'fall-XX-...' and 'adl-XX-...'")
        return

    n_val   = max(1, int(len(full_dataset) * args.val_split))
    n_train = len(full_dataset) - n_val
    train_set, val_set = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed)
    )
    print(f"  Train: {len(train_set)} | Val: {len(val_set)}")

    # ── Weighted sampler (over-sample FALL) ──────────────────
    sampler = make_weighted_sampler(train_set, fall_oversample=3.0)
    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              sampler=sampler, num_workers=args.num_workers,
                              pin_memory=True)
    val_loader   = DataLoader(val_set, batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers,
                              pin_memory=True)

    # ── Model (33 joints for MediaPipe) ──────────────────────
    model = build_model(num_joints=33, num_classes=4, device=str(device))

    # Load Stage-1 pretrained weights if available
    if os.path.exists(args.pretrained):
        try:
            load_checkpoint(model, args.pretrained, device=str(device))
            print(f"  Loaded pretrained weights from: {args.pretrained}")
        except Exception as e:
            print(f"  [WARNING] Could not load pretrained: {e} – training from scratch")
    else:
        print(f"  [WARNING] Pretrained checkpoint not found: {args.pretrained}")
        print("  Training from scratch.")

    # Optionally freeze backbone – only train head
    if args.freeze_backbone:
        for name, param in model.named_parameters():
            if "classifier" not in name and "mgfd" not in name:
                param.requires_grad = False
        print("  [Freeze] Backbone frozen – training classifier + MG-FD only")

    # ── Class-weighted loss with extra FALL emphasis ──────────
    weights = torch.ones(4)
    weights[3] = args.fall_weight   # FALL class
    weights = weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    # ── Optimizer ────────────────────────────────────────────
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr,
                                   weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4, verbose=True)

    augmentor  = SkeletonAugmentor(flip_prob=0.5, noise_std=0.03,
                                    scale_range=(0.85, 1.15), rotate_range=20)
    early_stop = EarlyStopping(patience=args.patience, verbose=True)

    # ── Training loop ─────────────────────────────────────────
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_sensitivity = 0.0
    best_f1_fall     = 0.0

    print("\n" + "="*60)
    print("  STAGE 2 FINE-TUNING  –  UR Fall Detection")
    print("="*60)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, augmentor)
        val_loss, val_acc, val_preds, val_labels, fall_metrics = validate(
            model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        sens = fall_metrics.get("sensitivity", 0)
        spec = fall_metrics.get("specificity", 0)
        f1f  = fall_metrics.get("f1_fall", 0)

        print(f"  Epoch [{epoch:3d}/{args.epochs}]  "
              f"Loss: {val_loss:.4f}  Acc: {val_acc:.1f}%  |  "
              f"Fall-Sensitivity: {sens:.3f}  Spec: {spec:.3f}  F1: {f1f:.3f}")

        # Save best model by fall F1 score
        if f1f >= best_f1_fall:
            best_f1_fall     = f1f
            best_sensitivity = sens
            save_checkpoint(model, optimizer, epoch, val_loss,
                            os.path.join(args.save_dir, "dste_ur_best.pth"))

        early_stop(val_loss)
        if early_stop.should_stop:
            print(f"  Early stopping at epoch {epoch}")
            break

    # ── Final report ─────────────────────────────────────────
    print("\n" + "="*60)
    print("  FINAL EVALUATION")
    print("="*60)
    _, _, final_preds, final_labels, final_metrics = validate(
        model, val_loader, criterion, device)

    present = sorted(set(final_labels))
    names   = [CLASS_NAMES[i] for i in present]
    print(classification_report(final_labels, final_preds,
                                 labels=present, target_names=names,
                                 zero_division=0))
    print(f"  Fall Sensitivity : {final_metrics.get('sensitivity', 0):.4f}")
    print(f"  Fall Specificity : {final_metrics.get('specificity', 0):.4f}")
    print(f"  Fall F1          : {final_metrics.get('f1_fall', 0):.4f}")
    print(f"\n  Best sensitivity during training: {best_sensitivity:.4f}")

    # ── Save final + plots ───────────────────────────────────
    save_checkpoint(model, optimizer, args.epochs, val_loss,
                    os.path.join(args.save_dir, "dste_ur.pth"))

    plot_training_curves(history,
                         save_path=os.path.join(args.save_dir, "ur_training_curves.png"))
    plot_confusion_matrix(final_labels, final_preds,
                          save_path=os.path.join(args.save_dir, "ur_confusion_matrix.png"))

    pose_extractor.close()
    print("\n[Stage 2] Done.")


if __name__ == "__main__":
    main()
