"""
visualization.py
================
All output and visualization utilities:
  - VideoAnnotator       : overlays skeleton, label, alert banner on frames
  - ActivityTimelinePlot : class vs time bar chart
  - ConfidencePlot       : confidence over time for each class
  - print_activity_log   : console log with timestamps
  - generate_summary_report : text report saved to file
  - plot_confusion_matrix_full : full evaluation confusion matrix
"""

import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from typing import List, Optional, Dict
from sklearn.metrics import confusion_matrix, classification_report

from data_loader import CLASS_NAMES
from pose_extraction import SKELETON_CONNECTIONS


# ─────────────────────────────────────────────────────────────
# COLOUR PALETTE
# ─────────────────────────────────────────────────────────────
CLASS_COLORS_BGR = {
    "Walking" : (  0, 200,   0),   # green
    "Sitting" : (200, 150,   0),   # orange-ish
    "Lying"   : (200,   0, 200),   # purple
    "Falling" : (  0,   0, 255),   # red
    None      : (180, 180, 180),   # grey
}

CLASS_COLORS_RGB = {k: (v[2], v[1], v[0]) for k, v in CLASS_COLORS_BGR.items()}
CLASS_COLORS_HEX = {
    "Walking" : "#00C800",
    "Sitting" : "#C89600",
    "Lying"   : "#C800C8",
    "Falling" : "#FF0000",
}


# ─────────────────────────────────────────────────────────────
# VIDEO ANNOTATOR
# ─────────────────────────────────────────────────────────────
class VideoAnnotator:
    """
    Writes annotated frames to an output video file.
    Overlays:
      - Skeleton (colour depends on activity)
      - Activity label + confidence bar
      - Red alert banner for FALL events
      - Frame counter / timestamp
    """

    def __init__(self, width: int, height: int, fps: float, output_path: str):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        self.width  = width
        self.height = height
        self.fps    = fps
        self.frame_count = 0
        if not self.writer.isOpened():
            raise IOError(f"Cannot create video writer: {output_path}")

    def write_frame(self, frame: np.ndarray,
                    joints: Optional[np.ndarray],
                    class_name: Optional[str],
                    confidence: float,
                    is_fall: bool = False):
        """
        Annotate one frame and write it.

        Args:
            frame      : BGR image
            joints     : (33, 3) normalized joints or None
            class_name : predicted class name or None
            confidence : softmax confidence [0,1]
            is_fall    : if True, add red alert banner
        """
        out = frame.copy()

        # ── Skeleton overlay ─────────────────────────────────
        if joints is not None:
            color = CLASS_COLORS_BGR.get(class_name, (0, 255, 0))
            h, w  = frame.shape[:2]
            for (a, b) in SKELETON_CONNECTIONS:
                x1 = int(joints[a, 0] * w); y1 = int(joints[a, 1] * h)
                x2 = int(joints[b, 0] * w); y2 = int(joints[b, 1] * h)
                cv2.line(out, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            for j in range(min(joints.shape[0], 33)):
                x = int(joints[j, 0] * w)
                y = int(joints[j, 1] * h)
                cv2.circle(out, (x, y), 4, (255, 255, 255), -1)
                cv2.circle(out, (x, y), 3, color, -1)

        # ── Label box (top-left) ─────────────────────────────
        if class_name:
            bg_color = CLASS_COLORS_BGR.get(class_name, (100, 100, 100))
            label    = f"{class_name}  {confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(out, (10, 10), (20 + tw, 20 + th + 10), bg_color, -1)
            cv2.putText(out, label, (15, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

            # Confidence bar
            bar_w = int(confidence * 200)
            cv2.rectangle(out, (10, 40), (210, 55), (60, 60, 60), -1)
            cv2.rectangle(out, (10, 40), (10 + bar_w, 55), bg_color, -1)

        # ── FALL alert banner ─────────────────────────────────
        if is_fall:
            overlay = out.copy()
            cv2.rectangle(overlay, (0, self.height - 60),
                          (self.width, self.height), (0, 0, 200), -1)
            alpha = 0.6
            cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0, out)
            cv2.putText(out, "🚨  FALL DETECTED  🚨",
                        (self.width // 2 - 180, self.height - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (255, 255, 255), 3, cv2.LINE_AA)

        # ── Timestamp ─────────────────────────────────────────
        ts_sec = self.frame_count / max(self.fps, 1)
        ts_str = f"{int(ts_sec//60):02d}:{ts_sec%60:05.2f}"
        cv2.putText(out, ts_str, (self.width - 120, self.height - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

        self.writer.write(out)
        self.frame_count += 1

    def release(self):
        self.writer.release()


# ─────────────────────────────────────────────────────────────
# ACTIVITY TIMELINE PLOT
# ─────────────────────────────────────────────────────────────
def ActivityTimelinePlot(window_results: List[dict], fps: float,
                         window_size: int, save_path: str):
    """
    Horizontal bar chart: activity class over time with FALL markers.
    """
    if not window_results:
        return

    fig, ax = plt.subplots(figsize=(14, 3))

    for res in window_results:
        t_start = res["start_frame"] / fps
        t_end   = res["end_frame"]   / fps
        dt      = max(t_end - t_start, 0.1)
        class_n = res["class_name"]
        color   = CLASS_COLORS_HEX.get(class_n, "#888888")
        ax.barh(0, dt, left=t_start, height=0.6, color=color,
                edgecolor="white", linewidth=0.4, alpha=0.9)
        if res["is_fall"]:
            ax.axvline(x=t_start, color="red", linewidth=2, linestyle="--", alpha=0.8)
            ax.text(t_start, 0.35, "FALL", color="red",
                    fontsize=7, rotation=90, va="top")

    # Legend
    patches = [mpatches.Patch(color=CLASS_COLORS_HEX[c], label=c)
               for c in CLASS_NAMES]
    ax.legend(handles=patches, loc="upper right", fontsize=9)

    total_sec = window_results[-1]["end_frame"] / fps
    ax.set_xlim(0, total_sec)
    ax.set_yticks([])
    ax.set_xlabel("Time (seconds)")
    ax.set_title("Activity Timeline")
    plt.tight_layout()
    plt.savefig(save_path, dpi=130)
    plt.close()
    print(f"[Plot] Activity timeline → {save_path}")


# ─────────────────────────────────────────────────────────────
# CONFIDENCE OVER TIME PLOT
# ─────────────────────────────────────────────────────────────
def ConfidencePlot(window_results: List[dict], fps: float,
                   window_size: int, save_path: str):
    """
    Line plot: softmax confidence for each class over time.
    """
    if not window_results:
        return

    times  = [r["start_frame"] / fps for r in window_results]
    n_cls  = len(CLASS_NAMES)
    confs  = {c: [] for c in CLASS_NAMES}

    for res in window_results:
        probs = res["probs"]
        for i, c in enumerate(CLASS_NAMES):
            confs[c].append(probs[i] if i < len(probs) else 0.0)

    fig, ax = plt.subplots(figsize=(14, 4))
    for c in CLASS_NAMES:
        ax.plot(times, confs[c], label=c, color=CLASS_COLORS_HEX[c],
                linewidth=2, alpha=0.85)

    # Mark fall events
    for res in window_results:
        if res["is_fall"]:
            ax.axvspan(res["start_frame"] / fps,
                       res["end_frame"]   / fps,
                       alpha=0.15, color="red")

    ax.set_xlabel("Time (seconds)"); ax.set_ylabel("Confidence")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=9); ax.set_title("Prediction Confidence Over Time")
    plt.tight_layout()
    plt.savefig(save_path, dpi=130)
    plt.close()
    print(f"[Plot] Confidence plot → {save_path}")


# ─────────────────────────────────────────────────────────────
# CONSOLE LOG
# ─────────────────────────────────────────────────────────────
def print_activity_log(window_results: List[dict], fps: float,
                       window_size: int, stride: int):
    """Print timestamped activity log to console."""
    print("\n" + "─" * 55)
    print(f"  {'TIME':>8}   {'ACTIVITY':<12}  {'CONF':>6}  ALERT")
    print("─" * 55)
    prev_class = None
    for res in window_results:
        ts       = res["start_frame"] / fps
        ts_str   = f"{int(ts//60):02d}:{ts%60:05.2f}"
        cls_name = res["class_name"]
        conf     = res["confidence"]
        alert    = "🚨  FALL DETECTED" if res["is_fall"] else ""
        # Only print when activity changes or on fall
        if cls_name != prev_class or res["is_fall"]:
            print(f"  [{ts_str}]   {cls_name:<12}  {conf:>5.1%}  {alert}")
            prev_class = cls_name
    print("─" * 55)


# ─────────────────────────────────────────────────────────────
# TEXT SUMMARY REPORT
# ─────────────────────────────────────────────────────────────
def generate_summary_report(window_results: List[dict], video_meta: dict,
                             save_path: str):
    """Write a plain-text summary report."""
    fall_events = [r for r in window_results if r["is_fall"]]
    fps         = video_meta.get("fps", 25)

    lines = [
        "=" * 60,
        "  FALL DETECTION SYSTEM – ANALYSIS REPORT",
        "=" * 60,
        f"  Video duration : {video_meta.get('duration_sec', 0):.1f} s",
        f"  FPS            : {fps:.1f}",
        f"  Total windows  : {len(window_results)}",
        f"  Fall events    : {len(fall_events)}",
        "",
        "  ACTIVITY BREAKDOWN",
        "  " + "-"*30,
    ]

    # Fraction of time per class
    from collections import Counter
    class_counts = Counter(r["class_name"] for r in window_results)
    total = sum(class_counts.values())
    for cls in CLASS_NAMES:
        cnt = class_counts.get(cls, 0)
        pct = cnt / max(total, 1) * 100
        lines.append(f"    {cls:<12}: {pct:5.1f}%  ({cnt} windows)")

    lines += ["", "  FALL EVENTS", "  " + "-"*30]
    if fall_events:
        for i, fe in enumerate(fall_events, 1):
            ts = fe["start_frame"] / fps
            lines.append(f"    {i}. @ {ts:.1f}s  "
                         f"[frame {fe['start_frame']}–{fe['end_frame']}]  "
                         f"conf={fe['confidence']:.2%}")
    else:
        lines.append("    None detected.")

    lines += ["", "=" * 60]

    report = "\n".join(lines)
    print("\n" + report)
    with open(save_path, "w") as f:
        f.write(report + "\n")
    print(f"[Report] Saved → {save_path}")


# ─────────────────────────────────────────────────────────────
# FULL EVALUATION CONFUSION MATRIX
# ─────────────────────────────────────────────────────────────
def plot_confusion_matrix_full(y_true: np.ndarray, y_pred: np.ndarray,
                                save_path: str, title: str = "Confusion Matrix"):
    """
    Full confusion matrix with per-class metrics annotations.
    """
    present = sorted(set(y_true) | set(y_pred))
    names   = [CLASS_NAMES[i] for i in present]
    cm      = confusion_matrix(y_true, y_pred, labels=present)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Raw counts
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=names, yticklabels=names, ax=axes[0])
    axes[0].set_title(f"{title} (counts)")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Actual")

    # Normalised (recall per class)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-6)
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Oranges",
                xticklabels=names, yticklabels=names, ax=axes[1])
    axes[1].set_title(f"{title} (normalised)")
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(save_path, dpi=130)
    plt.close()
    print(f"[Plot] Confusion matrix → {save_path}")

    # Print report to console
    print(classification_report(y_true, y_pred,
                                  labels=present, target_names=names,
                                  zero_division=0))
