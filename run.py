import os, sys, cv2
import numpy as np
import torch
import torch.nn.functional as F
import mediapipe as mp

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = BASE_DIR
MODEL_PATH  = os.path.join(BASE_DIR, 'models', 'dste_ur_best.pth')
VIDEO_PATH  = os.path.join(BASE_DIR, 'test-video.mp4')

sys.path.insert(0, PROJECT_DIR)

from model         import build_model
from preprocessing import MotionFilter, sliding_window
import data_loader

def pad_or_truncate(seq, length):
    seq = np.array(seq)
    T   = len(seq)
    if T >= length:
        return seq[:length]
    pad = np.zeros((length - T, *seq.shape[1:]), dtype=seq.dtype)
    return np.concatenate([seq, pad], axis=0)
data_loader.pad_or_truncate = pad_or_truncate

# ── Settings ───────────────────────────────────────────────────────────────────
CLASS_NAMES    = ["Walking", "Sitting", "Lying", "Falling"]
FALL_THRESHOLD = 0.80
WINDOW_SIZE    = 60
STRIDE         = 15
device         = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ── Load model ─────────────────────────────────────────────────────────────────
model = build_model(num_joints=33, num_classes=4, device=str(device))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print("✅ Model loaded")

# ── Read video ─────────────────────────────────────────────────────────────────
if not os.path.exists(VIDEO_PATH):
    print(f"❌ Video not found: {VIDEO_PATH}")
    sys.exit(1)

cap      = cv2.VideoCapture(VIDEO_PATH)
fps_vid  = cap.get(cv2.CAP_PROP_FPS) or 25.0
W        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_fr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Video: {W}×{H} @ {fps_vid:.1f}fps | {total_fr} frames")

# ── Motion filter ──────────────────────────────────────────────────────────────
motion_filter = MotionFilter(motion_threshold=4.0)
all_frames = []; motion_idx = []; fi = 0
while True:
    ret, frame = cap.read()
    if not ret: break
    has_motion, _ = motion_filter.has_motion(frame)
    if has_motion:
        all_frames.append(frame.copy())
        motion_idx.append(fi)
    fi += 1
cap.release()
print(f"Motion frames: {len(all_frames)} / {fi}")

# ── Pose extraction ────────────────────────────────────────────────────────────
mp_pose  = mp.solutions.pose
pose_vid = mp_pose.Pose(static_image_mode=False, model_complexity=1,
                         min_detection_confidence=0.5,
                         min_tracking_confidence=0.5)
skeleton_seq = []; valid_fi = []
for frame, orig_i in zip(all_frames, motion_idx):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = pose_vid.process(rgb)
    if res.pose_landmarks:
        j = np.array([[lm.x, lm.y, lm.z]
                       for lm in res.pose_landmarks.landmark], dtype=np.float32)
        skeleton_seq.append(j)
        valid_fi.append(orig_i)
pose_vid.close()
print(f"Skeletons extracted: {len(skeleton_seq)}")

# ── Normalize ──────────────────────────────────────────────────────────────────
if skeleton_seq:
    seq_arr      = np.stack(skeleton_seq)
    center       = seq_arr[:, 0:1, :]
    seq_arr      = seq_arr - center
    skeleton_seq = [seq_arr[i] for i in range(len(seq_arr))]

# ── Inference ──────────────────────────────────────────────────────────────────
windows     = sliding_window(skeleton_seq, WINDOW_SIZE, STRIDE)
prob_buffer = []; results = []
print(f"Windows to infer: {len(windows)}")

for wi, win in enumerate(windows):
    x = torch.FloatTensor(win).unsqueeze(0).to(device)
    with torch.no_grad():
        logits, _ = model(x)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
    prob_buffer.append(probs)
    if len(prob_buffer) > 5: prob_buffer.pop(0)
    smoothed   = np.mean(prob_buffer, axis=0)
    cls_idx    = int(smoothed.argmax())
    confidence = float(smoothed[cls_idx])
    is_fall    = cls_idx == 3 and confidence >= FALL_THRESHOLD
    start_f    = valid_fi[min(wi * STRIDE, len(valid_fi) - 1)]
    end_f      = valid_fi[min(wi * STRIDE + WINDOW_SIZE - 1, len(valid_fi) - 1)]
    results.append({"window": wi, "start_frame": start_f, "end_frame": end_f,
                    "class_idx": cls_idx, "class_name": CLASS_NAMES[cls_idx],
                    "confidence": confidence, "probs": smoothed, "is_fall": is_fall})

# ── Print results ──────────────────────────────────────────────────────────────
print("\n" + "─"*55)
print(f"  {'TIME':>8}   {'ACTIVITY':<12}  {'CONF':>6}  ALERT")
print("─"*55)
prev = None
for r in results:
    ts   = r["start_frame"] / fps_vid
    ts_s = f"{int(ts//60):02d}:{ts%60:05.2f}"
    if r["class_name"] != prev or r["is_fall"]:
        alert = "🚨 FALL DETECTED" if r["is_fall"] else ""
        print(f"  [{ts_s}]   {r['class_name']:<12}  {r['confidence']:>5.1%}  {alert}")
        prev = r["class_name"]
print("─"*55)
print(f"\n  Total FALL events: {sum(1 for r in results if r['is_fall'])}")