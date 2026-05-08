"""
train_ntu.py
============
Stage 1: Train the DSTE model on the NTU RGB+D skeleton dataset.

Usage:
    python train_ntu.py --data_dir /path/to/ntu_skeletons \
                        --epochs 50 \
                        --batch_size 32 \
                        --lr 1e-3 \
                        --save_dir models/

The trained checkpoint is saved as:  models/dste_ntu.pth
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_loader  import NTUSkeletonDataset, CLASS_NAMES
from model        import DSTEModel, build_model, save_checkpoint, mpct_consistency_loss
from preprocessing import SkeletonAugmentor
from utils        import set_seed, AverageMeter, EarlyStopping, plot_training_curves


# ─────────────────────────────────────────────────────────────
# ARGUMENT PARSER
# ─────────────────────────────────────────────────────────────
def get_args():
    parser = argparse.ArgumentParser(description="Stage 1: Train on NTU RGB+D")
    parser.add_argument("--data_dir",   type=str, default="data/ntu_skeletons",
                        help="Root directory containing .skeleton files")
    parser.add_argument("--save_dir",   type=str, default="models",
                        help="Directory to save checkpoints")
    parser.add_argument("--epochs",     type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--val_split",  type=float, default=0.15,
                        help="Fraction of data used for validation")
    parser.add_argument("--seq_len",    type=int, default=60,
                        help="Fixed sequence length (frames)")
    parser.add_argument("--num_joints", type=int, default=25,
                        help="Number of skeleton joints in NTU (25)")
    parser.add_argument("--seed",       type=int, default=42)
    parser.add_argument("--num_workers",type=int, default=2)
    parser.add_argument("--patience",   type=int, default=10,
                        help="Early stopping patience (epochs)")
    parser.add_argument("--mpct_weight",type=float, default=0.1,
                        help="Weight for MPCT consistency loss")
    parser.add_argument("--decorr_weight",type=float, default=0.01,
                        help="Weight for MG-FD decorrelation loss")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────
# DATASET WITH AUGMENTATION WRAPPER
# ─────────────────────────────────────────────────────────────
class AugmentedNTUDataset(torch.utils.data.Dataset):
    """Wraps NTUSkeletonDataset and applies skeleton augmentation."""

    def __init__(self, base_dataset, augment: bool = True):
        self.base    = base_dataset
        self.augment = augment
        self.augmentor = SkeletonAugmentor(
            flip_prob    = 0.5,
            noise_std    = 0.02,
            scale_range  = (0.9, 1.1),
            rotate_range = 15.0,
        )

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        skeleton, label = self.base[idx]
        skeleton_np = skeleton.numpy()   # (T, J, 3)

        if self.augment:
            skeleton_np = self.augmentor(skeleton_np)

        return torch.FloatTensor(skeleton_np), label


# ─────────────────────────────────────────────────────────────
# TRAINING LOOP  (one epoch)
# ─────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion,
                    device, mpct_weight, decorr_weight, augmentor=None):
    model.train()
    loss_meter  = AverageMeter()
    correct = 0
    total   = 0

    for skeletons, labels in loader:
        skeletons = skeletons.to(device)   # (B, T, J, 3)
        labels    = labels.to(device)

        # ── Forward pass (view A) ──────────────────────────
        logits_a, decorr_loss = model(skeletons)
        ce_loss = criterion(logits_a, labels)

        # ── MPCT: second augmented view (view B) ──────────
        mpct_loss = torch.tensor(0.0, device=device)
        if mpct_weight > 0 and augmentor is not None:
            # augment on CPU, move back to device
            skel_np = skeletons.cpu().numpy()          # (B, T, J, 3)
            skel_b  = np.stack([augmentor(s) for s in skel_np])
            skel_b  = torch.FloatTensor(skel_b).to(device)
            logits_b, _ = model(skel_b)
            mpct_loss   = mpct_consistency_loss(logits_a, logits_b)

        # ── Total loss ────────────────────────────────────
        loss = ce_loss + mpct_weight * mpct_loss + decorr_weight * decorr_loss

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        loss_meter.update(loss.item(), skeletons.size(0))
        preds    = logits_a.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    accuracy = correct / total * 100
    return loss_meter.avg, accuracy


# ─────────────────────────────────────────────────────────────
# VALIDATION LOOP
# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    loss_meter = AverageMeter()
    all_preds  = []
    all_labels = []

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

    return loss_meter.avg, accuracy, all_preds, all_labels


# ─────────────────────────────────────────────────────────────
# COMPUTE CLASS WEIGHTS  (handle imbalanced datasets)
# ─────────────────────────────────────────────────────────────
def compute_class_weights(dataset, num_classes: int = 4) -> torch.Tensor:
    counts = np.zeros(num_classes)
    for _, label in dataset:
        counts[int(label)] += 1
    counts = np.where(counts == 0, 1, counts)  # avoid div-by-zero
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes   # normalize
    print(f"[Class Weights] {dict(zip(CLASS_NAMES, weights.round(3)))}")
    return torch.FloatTensor(weights)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    args = get_args()
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 1] Device: {device}")

    # ── Load dataset ─────────────────────────────────────────
    print(f"[Stage 1] Loading NTU skeletons from: {args.data_dir}")
    base_dataset = NTUSkeletonDataset(
        root_dir  = args.data_dir,
        seq_len   = args.seq_len,
    )

    # Train / val split
    n_val   = int(len(base_dataset) * args.val_split)
    n_train = len(base_dataset) - n_val
    train_base, val_base = random_split(
        base_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed)
    )

    augmentor = SkeletonAugmentor()
    train_set = AugmentedNTUDataset(train_base, augment=True)
    val_set   = AugmentedNTUDataset(val_base,   augment=False)

    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=True,  num_workers=args.num_workers,
                              pin_memory=True)
    val_loader   = DataLoader(val_set,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers,
                              pin_memory=True)

    print(f"  Train samples: {len(train_set)} | Val samples: {len(val_set)}")

    # ── Model ────────────────────────────────────────────────
    model = build_model(num_joints=args.num_joints, num_classes=4, device=str(device))
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ── Loss with class weighting ─────────────────────────────
    class_weights = compute_class_weights(base_dataset).to(device)
    criterion     = nn.CrossEntropyLoss(weight=class_weights)

    # ── Optimizer & Scheduler ────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(),
                                   lr=args.lr,
                                   weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6)

    early_stop = EarlyStopping(patience=args.patience, verbose=True)

    # ── Training ──────────────────────────────────────────────
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0

    print("\n" + "="*60)
    print("  STAGE 1 TRAINING  –  NTU RGB+D")
    print("="*60)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            args.mpct_weight, args.decorr_weight, augmentor
        )
        val_loss, val_acc, val_preds, val_labels = validate(
            model, val_loader, criterion, device
        )
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"  Epoch [{epoch:3d}/{args.epochs}]  "
              f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.1f}%  |  "
              f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.1f}%")

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, optimizer, epoch, val_loss,
                            os.path.join(args.save_dir, "dste_ntu_best.pth"))

        early_stop(val_loss)
        if early_stop.should_stop:
            print(f"  Early stopping at epoch {epoch}")
            break

    # ── Final evaluation ────────────────────────────────────
    print("\n" + "="*60)
    print("  FINAL EVALUATION ON VALIDATION SET")
    print("="*60)
    _, _, final_preds, final_labels = validate(model, val_loader, criterion, device)
    present_classes = sorted(set(final_labels))
    present_names   = [CLASS_NAMES[i] for i in present_classes]
    print(classification_report(final_labels, final_preds,
                                 labels=present_classes,
                                 target_names=present_names,
                                 zero_division=0))

    # ── Save final checkpoint ────────────────────────────────
    save_checkpoint(model, optimizer, args.epochs, val_loss,
                    os.path.join(args.save_dir, "dste_ntu.pth"))

    # ── Plot training curves ─────────────────────────────────
    plot_path = os.path.join(args.save_dir, "ntu_training_curves.png")
    plot_training_curves(history, save_path=plot_path)

    print(f"\n[Stage 1] Done. Best val accuracy: {best_val_acc:.1f}%")
    print(f"  Checkpoint: {os.path.join(args.save_dir, 'dste_ntu.pth')}")


if __name__ == "__main__":
    main()
