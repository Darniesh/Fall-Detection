import os, sys, cv2, uuid
import numpy as np
import torch
import torch.nn.functional as F
import mediapipe as mp
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename

# ── Setup ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = BASE_DIR
MODEL_PATH  = os.path.join(BASE_DIR, 'models', 'dste_ur_best.pth')
UPLOAD_DIR  = os.path.join(BASE_DIR, 'static', 'uploads')
os.makedirs(UPLOAD_DIR, exist_ok=True)

sys.path.insert(0, PROJECT_DIR)
from model         import build_model
from preprocessing import MotionFilter, sliding_window
import data_loader

# ════════════════════════════════════════════════════════════════════════════════
#  FIX #1 — Replace zero-padding with repeat-last-frame padding
#
#  ROOT CAUSE: The original pad_or_truncate filled missing frames with zeros
#  (numpy default). A 16-skeleton sequence padded to 60 frames means the model
#  receives 44 "ghost" zero-pose frames, something it never saw during training.
#  The model interprets this as no-person → noise → low fall confidence.
#
#  FIX: Repeat the last known skeleton pose to fill the window. If a person
#  fell and stopped moving, their final lying-down pose repeated is realistic.
# ════════════════════════════════════════════════════════════════════════════════
def pad_or_truncate(seq, length):
    seq = np.array(seq)
    T   = len(seq)
    if T >= length:
        return seq[:length]
    if T == 0:
        # Absolute fallback: only if no skeleton was ever detected
        return np.zeros((length, *seq.shape[1:]), dtype=np.float32)
    # Repeat last frame (most realistic for fall/lying scenarios)
    last_frame = seq[-1:]
    repeats    = length - T
    pad        = np.repeat(last_frame, repeats, axis=0)
    return np.concatenate([seq, pad], axis=0)

data_loader.pad_or_truncate = pad_or_truncate

CLASS_NAMES = ["Walking", "Sitting", "Lying", "Falling"]

# ════════════════════════════════════════════════════════════════════════════════
#  FIX #2 — Lower FALL_THRESHOLD from 0.80 to 0.65
#
#  ROOT CAUSE: 80% is too strict. Short videos with 1 window produce a single
#  probability estimate without temporal averaging to build confidence.
#  A genuine fall in a 2-second clip will rarely hit 80% on the first window.
# ════════════════════════════════════════════════════════════════════════════════
FALL_THRESHOLD = 0.65

WINDOW_SIZE = 60
STRIDE      = 15
device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ════════════════════════════════════════════════════════════════════════════════
#  FIX #3 — Lower motion_threshold from 4.0 to 1.5
#
#  ROOT CAUSE: The tested video has a maximum per-frame pixel-diff score of 2.42.
#  With threshold=4.0, ZERO frames would pass a raw pixel-diff filter.
#  The MotionFilter class (optical-flow/background-subtraction) passed 17 frames,
#  but still missed most fall frames (which score 1.8–2.4) because 4.0 is
#  calibrated for high-motion scenes, not subtle indoor falls.
#
#  FIX: Lower to 1.5 so slow/subtle falls are included in pose extraction.
# ════════════════════════════════════════════════════════════════════════════════
MOTION_THRESHOLD = 1.5

# ── Load model ─────────────────────────────────────────────────────────────────
model = build_model(num_joints=33, num_classes=4, device=str(device))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print(f"✅ Model loaded | device: {device}")

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  # 200 MB


# ════════════════════════════════════════════════════════════════════════════════
#  FIX #4 — Smart windowing for short sequences
#
#  ROOT CAUSE: When a video yields fewer skeletons than WINDOW_SIZE (e.g., 16
#  out of 60), sliding_window produces 1 zero-padded window. The entire temporal
#  context of the fall is compressed and drowned in padding noise.
#
#  FIX: If the skeleton count is below WINDOW_SIZE, generate additional windows
#  by centering the available data in the window and also using the raw full
#  sequence. This gives the model multiple "views" of the same short clip.
# ════════════════════════════════════════════════════════════════════════════════
def smart_sliding_window(skeleton_seq, window_size, stride):
    """
    Standard sliding window, but handles short sequences properly:
    - Standard windows (if seq is long enough)
    - For short sequences: center-padded window + start-padded window
    """
    windows = sliding_window(skeleton_seq, window_size, stride)

    n = len(skeleton_seq)
    if n < window_size:
        # Already have the standard (end-padded) window from sliding_window.
        # Add: center-padded (pad equally on both sides)
        pad_total = window_size - n
        pad_front = pad_total // 2
        pad_back  = pad_total - pad_front
        seq_arr   = np.array(skeleton_seq)
        if pad_front > 0:
            front_pad = np.repeat(seq_arr[:1], pad_front, axis=0)
            center_seq = np.concatenate([front_pad, seq_arr], axis=0)
        else:
            center_seq = seq_arr
        if pad_back > 0:
            back_pad = np.repeat(seq_arr[-1:], pad_back, axis=0)
            center_seq = np.concatenate([center_seq, back_pad], axis=0)
        windows.append(center_seq)

        # Add: start-padded (all real frames at end of window)
        front_pad_full = np.repeat(seq_arr[:1], pad_total, axis=0)
        start_padded   = np.concatenate([front_pad_full, seq_arr], axis=0)
        windows.append(start_padded)

    return windows


def process_video(video_path):
    cap       = cv2.VideoCapture(video_path)
    fps_vid   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W         = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H         = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_fr  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration  = round(total_fr / fps_vid, 2)

    # ── Frame selection with motion filter ────────────────────────────────────
    # Use the (fixed) lower threshold via MOTION_THRESHOLD
    motion_filter = MotionFilter(motion_threshold=MOTION_THRESHOLD)
    all_frames    = []
    motion_idx    = []
    static_count  = 0
    fi            = 0

    while True:
        ret, frame = cap.read()
        if not ret: break
        has_motion, _ = motion_filter.has_motion(frame)
        if has_motion:
            all_frames.append(frame.copy())
            motion_idx.append(fi)
        else:
            static_count += 1
        fi += 1
    cap.release()

    non_static_count = len(all_frames)
    static_pct       = round(static_count / total_fr * 100, 1) if total_fr > 0 else 0
    motion_pct       = round(non_static_count / total_fr * 100, 1) if total_fr > 0 else 0

    # ════════════════════════════════════════════════════════════════════════
    #  FIX #5 — For short / low-motion videos, fall back to ALL frames
    #
    #  ROOT CAUSE: Very short clips (< 3 seconds) or slow-motion falls may
    #  have ALL pixel-diff scores below even the corrected 1.5 threshold,
    #  meaning the motion filter discards everything and pose extraction
    #  produces zero skeletons → immediate "No person detected" error.
    #
    #  FIX: If fewer than WINDOW_SIZE frames pass the motion filter, re-run
    #  pose extraction on ALL frames of the video to ensure we never miss a
    #  fall due to the filter being too aggressive for that specific clip.
    # ════════════════════════════════════════════════════════════════════════
    if non_static_count < WINDOW_SIZE:
        print(f"⚠️  Only {non_static_count} motion frames found (< {WINDOW_SIZE}). "
              f"Falling back to ALL {total_fr} frames for pose extraction.")
        cap2 = cv2.VideoCapture(video_path)
        all_frames_fallback = []
        motion_idx_fallback = []
        fi2 = 0
        while True:
            ret, frame = cap2.read()
            if not ret: break
            all_frames_fallback.append(frame.copy())
            motion_idx_fallback.append(fi2)
            fi2 += 1
        cap2.release()
        all_frames = all_frames_fallback
        motion_idx = motion_idx_fallback
        non_static_count = len(all_frames)
        static_count = 0
        static_pct = 0.0
        motion_pct = 100.0

    # ── Pose extraction ────────────────────────────────────────────────────────
    mp_pose  = mp.solutions.pose
    pose_vid = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,               # Upgraded from 1 → 2 for better accuracy
        min_detection_confidence=0.3,     # Lowered from 0.5 → 0.3 to catch more poses
        min_tracking_confidence=0.3,
    )
    skeleton_seq = []
    valid_fi     = []
    pose_failed  = 0

    for frame, orig_i in zip(all_frames, motion_idx):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_vid.process(rgb)
        if res.pose_landmarks:
            j = np.array([[lm.x, lm.y, lm.z]
                           for lm in res.pose_landmarks.landmark], dtype=np.float32)
            skeleton_seq.append(j)
            valid_fi.append(orig_i)
        else:
            pose_failed += 1
    pose_vid.close()

    if not skeleton_seq:
        return None, "No person detected in video — try a clearer video with the person fully visible"

    # Root-relative normalisation
    seq_arr      = np.stack(skeleton_seq)
    center       = seq_arr[:, 0:1, :]
    seq_arr      = seq_arr - center
    skeleton_seq = [seq_arr[i] for i in range(len(seq_arr))]

    # ── Inference ──────────────────────────────────────────────────────────────
    # Use smart windowing (FIX #4)
    windows     = smart_sliding_window(skeleton_seq, WINDOW_SIZE, STRIDE)
    prob_buffer = []
    results     = []

    for wi, win in enumerate(windows):
        x = torch.FloatTensor(win).unsqueeze(0).to(device)
        with torch.no_grad():
            logits, _ = model(x)
            probs     = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        prob_buffer.append(probs)
        # Smaller smoothing window for short videos so early fall signal isn't diluted
        max_buf = 3 if len(windows) <= 4 else 5
        if len(prob_buffer) > max_buf:
            prob_buffer.pop(0)
        smoothed   = np.mean(prob_buffer, axis=0)
        cls_idx    = int(smoothed.argmax())
        confidence = float(smoothed[cls_idx])

        # Use FALL_THRESHOLD (FIX #2)
        is_fall    = cls_idx == 3 and confidence >= FALL_THRESHOLD

        # Map window index back to timestamp in original video
        skeleton_idx = min(wi * STRIDE, len(valid_fi) - 1)
        start_f      = valid_fi[skeleton_idx]
        ts           = start_f / fps_vid
        results.append({
            "window"    : wi,
            "time"      : round(ts, 2),
            "time_str"  : f"{int(ts//60):02d}:{ts%60:05.2f}",
            "class_idx" : cls_idx,
            "class_name": CLASS_NAMES[cls_idx],
            "confidence": round(confidence * 100, 1),
            "is_fall"   : bool(is_fall),
            "probs"     : {
                "Walking": round(float(smoothed[0]) * 100, 1),
                "Sitting": round(float(smoothed[1]) * 100, 1),
                "Lying"  : round(float(smoothed[2]) * 100, 1),
                "Falling": round(float(smoothed[3]) * 100, 1),
            }
        })

    # Activity distribution
    activity_counts = {name: 0 for name in CLASS_NAMES}
    for r in results:
        activity_counts[r["class_name"]] += 1

    summary = {
        # Video stats
        "total_frames"      : total_fr,
        "non_static_frames" : non_static_count,
        "static_frames"     : static_count,
        "motion_pct"        : motion_pct,
        "static_pct"        : static_pct,
        "fps"               : round(fps_vid, 1),
        "resolution"        : f"{W}×{H}",
        "duration"          : duration,
        "duration_str"      : f"{int(duration//60)}m {int(duration%60)}s",
        # Skeleton stats
        "skeletons"         : len(skeleton_seq),
        "pose_failed"       : pose_failed,
        # Model stats
        "total_windows"     : len(results),
        "total_falls"       : sum(1 for r in results if r["is_fall"]),
        "activity_counts"   : activity_counts,
        "device"            : str(device),
        "results"           : results,
    }
    return summary, None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'video' not in request.files:
        return jsonify({'error': 'No video uploaded'}), 400
    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    filename = f"{uuid.uuid4()}.mp4"
    filepath = os.path.join(UPLOAD_DIR, filename)
    file.save(filepath)

    summary, error = process_video(filepath)
    os.remove(filepath)

    if error:
        return jsonify({'error': error}), 400
    return jsonify(summary)
if __name__ == '__main__':
    app.run(debug=True, port=5000)