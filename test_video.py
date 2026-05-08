"""
test_video.py
=============
Run the trained DSTE model on an uploaded video file.

Pipeline per video:
  1. Open video → read frames
  2. Motion filter → skip static frames
  3. MediaPipe Pose → extract skeleton per motion frame
  4. Sliding window → build (T, J, 3) input tensors
  5. DSTE model → predict activity class + confidence
  6. Fall alert if predicted=FALL and confidence > threshold
  7. Render annotated output video + logs + graphs

Usage:
    python test_video.py --video path/to/video.mp4 \
                         --model models/dste_ur_best.pth \
                         --output outputs/ \
                         --fall_threshold 0.6
"""

import os
import argparse
import time
import numpy as np
import torch
import torch.nn.functional as F
import cv2

from preprocessing   import MotionFilter, sliding_window, open_video
from pose_extraction import PoseExtractor
from data_loader     import normalize_skeleton, pad_or_truncate, CLASS_NAMES
from model           import build_model, load_checkpoint
from visualization   import (VideoAnnotator, ActivityTimelinePlot,
                              ConfidencePlot, print_activity_log,
                              generate_summary_report)


# ─────────────────────────────────────────────────────────────
# ARGS
# ─────────────────────────────────────────────────────────────
def get_args():
    parser = argparse.ArgumentParser(description="Test model on video file")
    parser.add_argument("--video",          type=str, required=True,
                        help="Path to input video file")
    parser.add_argument("--model",          type=str, default="models/dste_ur_best.pth",
                        help="Path to trained model checkpoint")
                        
    parser.add_argument("--output",         type=str, default="outputs",
                        help="Directory to write outputs")
    parser.add_argument("--fall_threshold", type=float, default=0.60,
                        help="Min confidence to trigger fall alert")
    parser.add_argument("--window_size",    type=int, default=60,
                        help="Frames per inference window")
    parser.add_argument("--stride",         type=int, default=15,
                        help="Stride between windows")
    parser.add_argument("--num_joints",     type=int, default=33,
                        help="Number of skeleton joints (33 for MediaPipe)")
    parser.add_argument("--motion_thresh",  type=float, default=4.0,
                        help="Motion filter threshold (lower = more sensitive)")
    parser.add_argument("--no_video_out",   action="store_true",
                        help="Skip rendering annotated output video")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────
# FALL HEURISTIC  (rule-based backup, runs per frame)
# ─────────────────────────────────────────────────────────────
def heuristic_fall_check(joints: np.ndarray) -> bool:
    """
    Fast rule-based fall check as a secondary signal.
    Triggers if: torso is nearly horizontal (|angle| > 60°)
                 AND hip centre is below 70% of frame height.
    """
    if joints is None:
        return False
    try:
        l_hip  = joints[23]; r_hip = joints[24]
        l_sh   = joints[11]; r_sh  = joints[12]
        hip_c  = (l_hip + r_hip) / 2
        sh_c   = (l_sh  + r_sh)  / 2
        torso  = sh_c[:2] - hip_c[:2]
        angle  = abs(np.degrees(np.arctan2(torso[0], -torso[1])))
        # Horizontal when angle ≈ 90°
        return angle > 60 and hip_c[1] > 0.55
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────
# PREDICTION ENGINE
# ─────────────────────────────────────────────────────────────
class FallDetector:
    """
    Wraps model inference with temporal smoothing and fall alerting.
    """

    def __init__(self, model, device, fall_threshold: float = 0.60,
                 smoothing_window: int = 5):
        self.model           = model
        self.device          = device
        self.fall_threshold  = fall_threshold
        self.smoothing_window = smoothing_window
        self._prob_buffer    = []   # recent softmax vectors for smoothing

    def predict_window(self, skeleton_window: np.ndarray):
        """
        Run model on a single (T, J, 3) window.

        Returns:
            (class_idx, class_name, confidence, smoothed_probs)
        """
        tensor = torch.FloatTensor(skeleton_window).unsqueeze(0).to(self.device)
        self.model.eval()
        with torch.no_grad():
            logits, _ = self.model(tensor)
            probs     = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        # Temporal smoothing over recent windows
        self._prob_buffer.append(probs)
        if len(self._prob_buffer) > self.smoothing_window:
            self._prob_buffer.pop(0)
        smoothed = np.mean(self._prob_buffer, axis=0)

        class_idx  = int(smoothed.argmax())
        confidence = float(smoothed[class_idx])
        class_name = CLASS_NAMES[class_idx]

        return class_idx, class_name, confidence, smoothed

    def is_fall(self, class_idx: int, confidence: float,
                joints: np.ndarray = None) -> bool:
        """
        Combined model + heuristic fall decision.
        """
        model_fall = (class_idx == 3 and confidence >= self.fall_threshold)
        heur_fall  = heuristic_fall_check(joints)
        return model_fall or heur_fall


# ─────────────────────────────────────────────────────────────
# MAIN VIDEO PROCESSING
# ─────────────────────────────────────────────────────────────
def process_video(args):
    os.makedirs(args.output, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[test_video] Device: {device}")

    # ── Load model ───────────────────────────────────────────
    model = build_model(num_joints=args.num_joints, num_classes=4,
                        device=str(device))
    if os.path.exists(args.model):
        load_checkpoint(model, args.model, device=str(device))
    else:
        print(f"[WARNING] Model checkpoint not found: {args.model}")
        print("  Running with random weights (for demo).")
    model.eval()

    detector = FallDetector(model, device, fall_threshold=args.fall_threshold)

    # ── Open video ───────────────────────────────────────────
    cap, meta = open_video(args.video)
    fps    = meta["fps"] or 25.0
    width  = meta["width"]
    height = meta["height"]
    print(f"[test_video] Video: {args.video}")
    print(f"  {width}×{height} @ {fps:.1f} fps  |  "
          f"{meta['total_frames']} frames  |  {meta['duration_sec']:.1f}s")

    # ── Motion filter – read all frames ──────────────────────
    motion_filter = MotionFilter(motion_threshold=args.motion_thresh)
    motion_frames, motion_indices = motion_filter.filter_video_frames(cap)
    cap.release()

    if len(motion_frames) == 0:
        print("[ERROR] No motion detected in video. Check video or lower --motion_thresh.")
        return

    # ── Pose extraction ──────────────────────────────────────
    print(f"[test_video] Extracting poses from {len(motion_frames)} motion frames …")
    pose_extractor = PoseExtractor(static_image_mode=False, model_complexity=1)

    per_frame_joints = {}   # original_frame_idx -> joints(33,3) or None
    for i, (frame, orig_idx) in enumerate(zip(motion_frames, motion_indices)):
        joints = pose_extractor.extract(frame)
        per_frame_joints[orig_idx] = joints
        if (i + 1) % 100 == 0:
            print(f"  Pose: {i+1}/{len(motion_frames)}")

    # ── Build skeleton sequence (motion frames only) ─────────
    skeleton_seq = []   # list of (33, 3) arrays
    valid_indices = []
    for idx in sorted(per_frame_joints.keys()):
        j = per_frame_joints[idx]
        if j is not None:
            skeleton_seq.append(j)
            valid_indices.append(idx)

    print(f"  Detected person in {len(skeleton_seq)}/{len(motion_frames)} frames.")

    # Normalise
    if len(skeleton_seq) > 0:
        seq_arr = np.stack(skeleton_seq, axis=0)      # (T, 33, 3)
        seq_arr = normalize_skeleton(seq_arr)
        skeleton_seq = [seq_arr[i] for i in range(len(seq_arr))]

    # ── Sliding window inference ─────────────────────────────
    windows = sliding_window(skeleton_seq,
                              window_size = args.window_size,
                              stride      = args.stride)
    print(f"[test_video] Inference: {len(windows)} windows …")

    # Map each window to a range of original frame indices
    stride_orig = args.stride
    window_results = []   # list of (start_orig_idx, end_orig_idx, class, conf, probs)

    for w_idx, window in enumerate(windows):
        class_idx, class_name, confidence, probs = detector.predict_window(window)
        # Map window to approximate original-video frame range
        seg_start = w_idx * stride_orig
        seg_end   = seg_start + args.window_size
        # Convert to valid_indices range
        start_orig = valid_indices[min(seg_start, len(valid_indices)-1)]
        end_orig   = valid_indices[min(seg_end-1, len(valid_indices)-1)]

        # Heuristic fall check on middle frame of window
        mid_joint_idx = min(seg_start + args.window_size // 2, len(skeleton_seq)-1)
        mid_joints    = skeleton_seq[mid_joint_idx] if skeleton_seq else None
        is_fall = detector.is_fall(class_idx, confidence, mid_joints)

        window_results.append({
            "window"     : w_idx,
            "start_frame": start_orig,
            "end_frame"  : end_orig,
            "class_idx"  : class_idx,
            "class_name" : class_name,
            "confidence" : confidence,
            "probs"      : probs,
            "is_fall"    : is_fall,
        })

    # ── Build per-frame annotation dict ──────────────────────
    # Each original frame gets the result of the window it belongs to
    frame_annotations = {}
    for res in window_results:
        for f_idx in range(res["start_frame"], res["end_frame"] + 1):
            frame_annotations[f_idx] = res

    # ── Print activity log ───────────────────────────────────
    print_activity_log(window_results, fps=fps,
                       window_size=args.window_size, stride=stride_orig)

    # ── Render annotated output video ────────────────────────
    if not args.no_video_out:
        out_video_path = os.path.join(
            args.output,
            os.path.splitext(os.path.basename(args.video))[0] + "_annotated.mp4"
        )
        annotator = VideoAnnotator(width, height, fps, out_video_path)

        # Re-open original video to render
        cap2 = cv2.VideoCapture(args.video)
        f_idx = 0
        while True:
            ret, frame = cap2.read()
            if not ret:
                break
            ann = frame_annotations.get(f_idx)
            joints = per_frame_joints.get(f_idx)
            if ann:
                is_fall    = ann["is_fall"]
                class_name = ann["class_name"]
                confidence = ann["confidence"]
                annotator.write_frame(frame, joints, class_name, confidence,
                                      is_fall=is_fall)
            else:
                annotator.write_frame(frame, joints, None, 0.0, is_fall=False)
            f_idx += 1
        cap2.release()
        annotator.release()
        print(f"[Output] Annotated video → {out_video_path}")

    # ── Generate graphs ──────────────────────────────────────
    ActivityTimelinePlot(window_results, fps, args.window_size,
                         save_path=os.path.join(args.output, "activity_timeline.png"))
    ConfidencePlot(window_results, fps, args.window_size,
                   save_path=os.path.join(args.output, "confidence_plot.png"))

    # ── Summary ──────────────────────────────────────────────
    generate_summary_report(window_results, meta,
                             save_path=os.path.join(args.output, "report.txt"))

    fall_events = [r for r in window_results if r["is_fall"]]
    print(f"\n{'='*60}")
    print(f"  FALL EVENTS DETECTED: {len(fall_events)}")
    for fe in fall_events:
        ts = fe["start_frame"] / fps
        print(f"    🚨  [{ts:6.1f}s] Frame {fe['start_frame']}–{fe['end_frame']}  "
              f"Confidence: {fe['confidence']:.2%}")
    print(f"{'='*60}")

    pose_extractor.close()
    print("[test_video] Done.")
    return window_results


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = get_args()
    process_video(args)
