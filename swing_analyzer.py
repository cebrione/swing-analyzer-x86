"""
Golf Swing Analyzer - Core Module
Uses MediaPipe Pose to track body landmarks, draws dots/lines/angle-triangles,
computes key golf swing metrics, and detects swing phases.
"""

import cv2
import numpy as np
import mediapipe as mp
from dataclasses import dataclass, field

mp_pose = mp.solutions.pose

# ---- Landmark indices we care about (MediaPipe Pose has 33 total) ----
L = mp_pose.PoseLandmark

# Colors (BGR for OpenCV)
COLOR_GOOD = (80, 200, 80)      # green
COLOR_WARN = (60, 170, 240)     # orange
COLOR_BAD = (60, 60, 230)       # red
COLOR_LINE = (255, 255, 255)    # white
COLOR_DOT = (255, 220, 0)       # cyan-ish
COLOR_TRAIL = (200, 140, 255)   # light purple
COLOR_TEXT = (255, 255, 255)

SKELETON_CONNECTIONS = [
    (L.LEFT_SHOULDER, L.RIGHT_SHOULDER),
    (L.LEFT_SHOULDER, L.LEFT_ELBOW),
    (L.LEFT_ELBOW, L.LEFT_WRIST),
    (L.RIGHT_SHOULDER, L.RIGHT_ELBOW),
    (L.RIGHT_ELBOW, L.RIGHT_WRIST),
    (L.LEFT_SHOULDER, L.LEFT_HIP),
    (L.RIGHT_SHOULDER, L.RIGHT_HIP),
    (L.LEFT_HIP, L.RIGHT_HIP),
    (L.LEFT_HIP, L.LEFT_KNEE),
    (L.LEFT_KNEE, L.LEFT_ANKLE),
    (L.RIGHT_HIP, L.RIGHT_KNEE),
    (L.RIGHT_KNEE, L.RIGHT_ANKLE),
]


@dataclass
class FrameMetrics:
    frame_idx: int
    spine_angle: float = None      # degrees from vertical
    shoulder_turn: float = None    # degrees rotation from address (face-on proxy)
    hip_turn: float = None
    head_x: float = None           # normalized head x position (for sway tracking)
    head_y: float = None
    wrist_y: float = None          # for phase detection (highest point = top of backswing)
    landmarks: dict = field(default_factory=dict)


def get_pixel(landmark, w, h):
    return int(landmark.x * w), int(landmark.y * h)


def angle_from_vertical(p_top, p_bottom):
    """Angle of the line p_bottom->p_top relative to vertical (0 = perfectly upright)."""
    dx = p_top[0] - p_bottom[0]
    dy = p_top[1] - p_bottom[1]
    angle = np.degrees(np.arctan2(dx, -dy))  # -dy so "up" is 0 reference
    return angle


def line_angle(p1, p2):
    """Angle of a line relative to horizontal, in degrees."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return np.degrees(np.arctan2(dy, dx))


def draw_dot(img, pt, color=COLOR_DOT, r=6):
    cv2.circle(img, pt, r, color, -1, cv2.LINE_AA)
    cv2.circle(img, pt, r, (20, 20, 20), 1, cv2.LINE_AA)


def draw_line(img, p1, p2, color=COLOR_LINE, thickness=3):
    cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


def text_strokes(scale=1.0):
    """(core, outline) putText thicknesses for outlined label text at `scale`.

    The core needs a 2px floor: labels are drawn on the annotated clip, which the
    side-by-side later shrinks to a common height. A 1px core lands sub-pixel
    after that downscale and gets eaten by the resample and the encoder, leaving
    just the fat black outline -- which reads as garbled shadows rather than text.
    """
    core = max(2, int(round(1.5 * scale)))
    return core, core + max(2, int(round(2.0 * scale)))


def draw_angle_triangle(img, apex, p1, p2, color, alpha=0.35, label=None, scale=1.0):
    """Draw a filled semi-transparent triangle at a joint to visualize an angle,
    plus the numeric angle value.

    scale: multiplies the outline/label geometry. Use it when drawing onto an
    upscaled canvas so the overlay keeps its apparent size while the text is
    rasterized at the final output resolution (a small font magnified after the
    fact erodes its thin white core and reads as smeared/doubled).
    """
    overlay = img.copy()
    pts = np.array([apex, p1, p2], dtype=np.int32)
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.polylines(img, [pts], isClosed=True, color=color,
                  thickness=max(1, int(round(2 * scale))), lineType=cv2.LINE_AA)

    if label:
        off = int(round(12 * scale))
        label_pos = (apex[0] + off, apex[1] - off)
        font_scale = 0.55 * scale
        core, outline = text_strokes(scale)
        cv2.putText(img, label, label_pos, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (0, 0, 0), outline, cv2.LINE_AA)
        cv2.putText(img, label, label_pos, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    COLOR_TEXT, core, cv2.LINE_AA)


def draw_swing_plane_line(img, p1, p2, color=(0, 255, 255), thickness=2):
    """Extrapolate a line through two points (e.g., hands positions) across the
    whole frame to visualize swing plane."""
    h, w = img.shape[:2]
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    if dx == 0 and dy == 0:
        return
    # extend far in both directions
    length = 2000
    norm = np.hypot(dx, dy)
    ux, uy = dx / norm, dy / norm
    pt_a = (int(p1[0] - ux * length), int(p1[1] - uy * length))
    pt_b = (int(p1[0] + ux * length), int(p1[1] + uy * length))
    cv2.line(img, pt_a, pt_b, color, thickness, cv2.LINE_AA, shift=0)


def color_for_deviation(value, target, tolerance):
    """Return green/orange/red depending on how far value is from target."""
    diff = abs(value - target)
    if diff <= tolerance:
        return COLOR_GOOD
    elif diff <= tolerance * 2:
        return COLOR_WARN
    else:
        return COLOR_BAD


class PoseTracker:
    def __init__(self, model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.pose = mp_pose.Pose(
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)
        return results

    def close(self):
        self.pose.close()
