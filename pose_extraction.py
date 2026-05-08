"""
pose_extraction.py
==================
Uses MediaPipe Pose to extract 33 3-D body landmarks from video frames.
Also handles:
  - Drawing skeleton overlays on frames
  - Converting MediaPipe landmarks to our (J, 3) numpy format
  - Batch extraction from a list of frames
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Optional, List, Tuple

# ─────────────────────────────────────────────────────────────
# MEDIAPIPE JOINT INDEX → READABLE NAME
# (33 landmarks from MediaPipe Pose)
# ─────────────────────────────────────────────────────────────
MEDIAPIPE_JOINT_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear",
    "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_pinky", "right_pinky",
    "left_index", "right_index",
    "left_thumb", "right_thumb",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

# Key joints used for fall heuristics (subset of 33)
JOINT_IDX = {name: i for i, name in enumerate(MEDIAPIPE_JOINT_NAMES)}

# Skeleton connections for drawing
SKELETON_CONNECTIONS = [
    # Face
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    # Torso
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Left arm
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    # Right arm
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    # Left leg
    (23, 25), (25, 27), (27, 29), (27, 31),
    # Right leg
    (24, 26), (26, 28), (28, 30), (28, 32),
]


# ─────────────────────────────────────────────────────────────
# MAIN POSE EXTRACTOR CLASS
# ─────────────────────────────────────────────────────────────
class PoseExtractor:
    """
    Wraps MediaPipe Pose for convenient single-frame and batch extraction.
    """

    def __init__(self,
                 static_image_mode: bool = False,
                 model_complexity: int = 1,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        """
        Args:
            static_image_mode           : True for image sequences, False for video
            model_complexity            : 0 (fast) / 1 (balanced) / 2 (accurate)
            min_detection_confidence    : threshold for body detection
            min_tracking_confidence     : threshold for landmark tracking
        """
        self.mp_pose    = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_styles  = mp.solutions.drawing_styles

        self.pose = self.mp_pose.Pose(
            static_image_mode           = static_image_mode,
            model_complexity            = model_complexity,
            min_detection_confidence    = min_detection_confidence,
            min_tracking_confidence     = min_tracking_confidence,
            enable_segmentation         = False,
        )

    # ── Core extraction ──────────────────────────────────────
    def extract(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract 33 body landmarks from a BGR frame.

        Returns:
            joints: (33, 3) float32 array [x, y, z] normalized [0,1]
                    or None if no person detected.
        """
        # MediaPipe expects RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.pose.process(rgb)
        rgb.flags.writeable = True

        if not results.pose_landmarks:
            return None

        landmarks = results.pose_landmarks.landmark
        joints = np.array([[lm.x, lm.y, lm.z] for lm in landmarks],
                          dtype=np.float32)  # (33, 3)
        return joints

    def extract_with_world(self, frame: np.ndarray) \
            -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Extract both image-space and world-space (metric) landmarks.

        Returns:
            (image_joints, world_joints) each (33, 3) or (None, None)
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.pose.process(rgb)
        rgb.flags.writeable = True

        if not results.pose_landmarks:
            return None, None

        img_joints = np.array(
            [[lm.x, lm.y, lm.z] for lm in results.pose_landmarks.landmark],
            dtype=np.float32)

        world_joints = np.array(
            [[lm.x, lm.y, lm.z] for lm in results.pose_world_landmarks.landmark],
            dtype=np.float32)

        return img_joints, world_joints

    # ── Batch extraction ─────────────────────────────────────
    def extract_sequence(self, frames: List[np.ndarray]) \
            -> List[Optional[np.ndarray]]:
        """
        Extract joints from a list of BGR frames.
        Returns a list of (33,3) arrays or None for frames with no detection.
        """
        return [self.extract(f) for f in frames]

    # ── Drawing utilities ────────────────────────────────────
    def draw_skeleton(self, frame: np.ndarray,
                      joints: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Draw skeleton overlay on a copy of frame.

        Args:
            frame  : BGR frame
            joints : (33, 3) array (x, y normalized). If None, runs detection.

        Returns:
            annotated frame (BGR)
        """
        annotated = frame.copy()

        if joints is None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = self.pose.process(rgb)
            if not results.pose_landmarks:
                return annotated
            self.mp_drawing.draw_landmarks(
                annotated,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec = self.mp_styles.get_default_pose_landmarks_style(),
            )
        else:
            h, w = frame.shape[:2]
            # Draw connections
            for (a, b) in SKELETON_CONNECTIONS:
                x1 = int(joints[a, 0] * w)
                y1 = int(joints[a, 1] * h)
                x2 = int(joints[b, 0] * w)
                y2 = int(joints[b, 1] * h)
                cv2.line(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw joint dots
            for j in range(33):
                x = int(joints[j, 0] * w)
                y = int(joints[j, 1] * h)
                cv2.circle(annotated, (x, y), 4, (0, 0, 255), -1)

        return annotated

    def draw_skeleton_fall(self, frame: np.ndarray,
                           joints: Optional[np.ndarray]) -> np.ndarray:
        """Draw skeleton with RED colour to indicate a fall event."""
        annotated = frame.copy()
        if joints is None:
            return annotated

        h, w = frame.shape[:2]
        for (a, b) in SKELETON_CONNECTIONS:
            x1 = int(joints[a, 0] * w); y1 = int(joints[a, 1] * h)
            x2 = int(joints[b, 0] * w); y2 = int(joints[b, 1] * h)
            cv2.line(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
        for j in range(33):
            x = int(joints[j, 0] * w)
            y = int(joints[j, 1] * h)
            cv2.circle(annotated, (x, y), 4, (0, 255, 255), -1)

        return annotated

    # ── Heuristic features ───────────────────────────────────
    def compute_fall_features(self, joints: np.ndarray) -> dict:
        """
        Compute geometric features useful for fall detection.

        Returns dict with:
          - body_aspect_ratio : height / width of bounding box
          - hip_height        : normalized Y of hip centre
          - head_height       : normalized Y of nose
          - torso_angle       : angle of shoulder–hip axis (degrees from vertical)
          - speed_proxy       : 0 (requires previous frame joints)
        """
        if joints is None:
            return {}

        # Hip centre
        l_hip = joints[JOINT_IDX["left_hip"]]
        r_hip = joints[JOINT_IDX["right_hip"]]
        hip_centre = (l_hip + r_hip) / 2

        # Shoulder centre
        l_sh = joints[JOINT_IDX["left_shoulder"]]
        r_sh = joints[JOINT_IDX["right_shoulder"]]
        sh_centre = (l_sh + r_sh) / 2

        # Bounding box
        xs = joints[:, 0]; ys = joints[:, 1]
        bbox_w = xs.max() - xs.min()
        bbox_h = ys.max() - ys.min()
        body_aspect_ratio = bbox_h / (bbox_w + 1e-6)

        # Torso angle: angle of (shoulder – hip) vector from vertical
        torso_vec = sh_centre[:2] - hip_centre[:2]   # (dx, dy)
        angle_rad = np.arctan2(torso_vec[0], -torso_vec[1])  # 0 = upright
        torso_angle_deg = np.degrees(angle_rad)

        return {
            "body_aspect_ratio" : float(body_aspect_ratio),
            "hip_height"        : float(hip_centre[1]),   # 0=top, 1=bottom
            "head_height"       : float(joints[0, 1]),    # nose Y
            "torso_angle_deg"   : float(torso_angle_deg),
        }

    def close(self):
        """Release MediaPipe resources."""
        self.pose.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
