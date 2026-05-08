"""
preprocessing.py
================
All data preprocessing utilities:
  - Motion-based frame filtering (frame differencing)
  - Skeleton normalization & augmentation
  - Sequence windowing for inference
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional


# ─────────────────────────────────────────────────────────────
# MOTION-BASED FRAME FILTERING  (REQUIRED by spec)
# ─────────────────────────────────────────────────────────────
class MotionFilter:
    """
    Filters out static (no-movement) frames using frame differencing.

    Algorithm:
      1. Convert consecutive frames to grayscale
      2. Compute absolute pixel-level difference
      3. Apply Gaussian blur to reduce noise
      4. Threshold: if mean difference > motion_threshold → frame has motion
      5. Only pass frames with motion to the pose estimator
    """

    def __init__(self, motion_threshold: float = 5.0,
                 blur_kernel: int = 5,
                 min_motion_pixels_pct: float = 0.01):
        """
        Args:
            motion_threshold      : mean pixel difference to consider as motion
            blur_kernel           : Gaussian blur kernel size (odd integer)
            min_motion_pixels_pct : fraction of pixels that must be "moving"
                                    (alternative stricter criterion)
        """
        self.motion_threshold       = motion_threshold
        self.blur_kernel            = blur_kernel
        self.min_motion_pixels_pct  = min_motion_pixels_pct
        self._prev_gray: Optional[np.ndarray] = None
        self.total_frames   = 0
        self.motion_frames  = 0

    def reset(self):
        """Call before processing a new video."""
        self._prev_gray = None
        self.total_frames  = 0
        self.motion_frames = 0

    def has_motion(self, frame: np.ndarray) -> Tuple[bool, float]:
        """
        Check whether this frame contains significant motion compared to previous.

        Returns:
            (motion_detected, motion_score)
            First frame always returns (True, 0.0) to bootstrap the pipeline.
        """
        self.total_frames += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (self.blur_kernel, self.blur_kernel), 0)

        if self._prev_gray is None:
            self._prev_gray = gray
            self.motion_frames += 1
            return True, 0.0

        # Absolute frame difference
        diff = cv2.absdiff(self._prev_gray, gray)
        self._prev_gray = gray

        mean_diff = float(np.mean(diff))

        # Secondary criterion: fraction of pixels above a hard threshold
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        motion_pixel_pct = np.sum(thresh > 0) / (frame.shape[0] * frame.shape[1])

        motion = (mean_diff > self.motion_threshold or
                  motion_pixel_pct > self.min_motion_pixels_pct)

        if motion:
            self.motion_frames += 1

        return motion, mean_diff

    def filter_video_frames(self, cap: cv2.VideoCapture) \
            -> Tuple[List[np.ndarray], List[int]]:
        """
        Read the entire video, apply motion filtering, and return only
        frames with significant motion.

        Args:
            cap: OpenCV VideoCapture object (already opened)

        Returns:
            (motion_frames, original_indices)
            where original_indices[i] is the frame number in the original video
        """
        self.reset()
        frames_out  = []
        indices_out = []
        frame_idx   = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            motion, score = self.has_motion(frame)
            if motion:
                frames_out.append(frame.copy())
                indices_out.append(frame_idx)
            frame_idx += 1

        efficiency = self.motion_frames / max(self.total_frames, 1) * 100
        print(f"[MotionFilter] {self.total_frames} total frames → "
              f"{len(frames_out)} motion frames ({efficiency:.1f}%)")
        return frames_out, indices_out

    def get_motion_map(self, frame: np.ndarray) -> np.ndarray:
        """Return a visual heat-map of motion for a given frame (for viz)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (self.blur_kernel, self.blur_kernel), 0)
        if self._prev_gray is None:
            return np.zeros_like(frame)
        diff = cv2.absdiff(self._prev_gray, gray)
        heatmap = cv2.applyColorMap(diff, cv2.COLORMAP_JET)
        return heatmap
# ─────────────────────────────────────────────────────────────
# SKELETON AUGMENTATION  (used during training)
# ─────────────────────────────────────────────────────────────
class SkeletonAugmentor:
    """
    Lightweight augmentation for skeleton sequences to improve generalization.
    All operations are applied in-place on (T, J, 3) numpy arrays.
    """

    def __init__(self,
                 flip_prob: float = 0.5,
                 noise_std: float = 0.02,
                 scale_range: Tuple[float, float] = (0.9, 1.1),
                 rotate_range: float = 15.0):
        self.flip_prob    = flip_prob
        self.noise_std    = noise_std
        self.scale_range  = scale_range
        self.rotate_range = rotate_range  # degrees

    def __call__(self, skeleton: np.ndarray) -> np.ndarray:
        """Apply random augmentations."""
        skeleton = skeleton.copy()

        # 1. Random horizontal flip (mirror left-right)
        if np.random.rand() < self.flip_prob:
            skeleton[:, :, 0] *= -1   # flip X axis

        # 2. Gaussian noise
        skeleton += np.random.normal(0, self.noise_std,
                                     skeleton.shape).astype(np.float32)

        # 3. Random scale
        scale = np.random.uniform(*self.scale_range)
        skeleton *= scale

        # 4. Random rotation around Z-axis (yaw in 2-D plane)
        angle_rad = np.radians(np.random.uniform(-self.rotate_range,
                                                  self.rotate_range))
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
        R = np.array([[cos_a, -sin_a],
                      [sin_a,  cos_a]], dtype=np.float32)
        skeleton[:, :, :2] = skeleton[:, :, :2] @ R.T

        return skeleton


# ─────────────────────────────────────────────────────────────
# SLIDING WINDOW  (inference on long video)
# ─────────────────────────────────────────────────────────────
def sliding_window(skeletons: List[np.ndarray],
                   window_size: int = 60,
                   stride: int = 15) -> List[np.ndarray]:
    """
    Given a list of (J, 3) per-frame skeletons, produce overlapping
    windows of shape (window_size, J, 3) for batch inference.

    Args:
        skeletons   : list of per-frame joint arrays
        window_size : frames per window (= FIXED_SEQ_LEN)
        stride      : step between windows

    Returns:
        list of (window_size, J, 3) arrays
    """
    if len(skeletons) == 0:
        return []

    # Stack into (T, J, 3)
    seq = np.stack(skeletons, axis=0)
    T   = seq.shape[0]
    windows = []

    if T <= window_size:
        # Pad the single short window
        from data_loader import pad_or_truncate
        windows.append(pad_or_truncate(seq, window_size))
    else:
        start = 0
        while start + window_size <= T:
            windows.append(seq[start: start + window_size])
            start += stride
        # catch tail
        if start < T:
            from data_loader import pad_or_truncate
            tail = seq[T - window_size:]
            windows.append(pad_or_truncate(tail, window_size))

    return windows


# ─────────────────────────────────────────────────────────────
# INTERPOLATION FOR MISSING JOINTS
# ─────────────────────────────────────────────────────────────
def interpolate_missing_joints(skeleton: np.ndarray,
                                 missing_val: float = 0.0) -> np.ndarray:
    """
    Linear interpolation for frames where certain joints are missing (== 0).
    Operates on (T, J, 3).
    """
    skeleton = skeleton.copy()
    T, J, C = skeleton.shape

    for j in range(J):
        for c in range(C):
            col = skeleton[:, j, c]
            valid_mask = col != missing_val

            if valid_mask.sum() == 0:
                continue  # all missing – leave as zero

            valid_idx  = np.where(valid_mask)[0]
            invalid_idx = np.where(~valid_mask)[0]

            if len(invalid_idx) == 0:
                continue

            # Linear interpolation
            col[invalid_idx] = np.interp(invalid_idx, valid_idx, col[valid_idx])
            skeleton[:, j, c] = col

    return skeleton


# ─────────────────────────────────────────────────────────────
# QUICK VIDEO READER UTILITY
# ─────────────────────────────────────────────────────────────
def open_video(video_path: str) -> Tuple[cv2.VideoCapture, dict]:
    """
    Open a video file and return (cap, meta) where meta contains fps, width,
    height, total_frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    meta = {
        "fps"          : cap.get(cv2.CAP_PROP_FPS),
        "width"        : int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height"       : int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "total_frames" : int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    meta["duration_sec"] = meta["total_frames"] / max(meta["fps"], 1)
    return cap, meta
