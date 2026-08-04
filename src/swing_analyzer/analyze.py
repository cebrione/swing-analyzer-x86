"""
Golf Swing Analyzer - Main Entry Point

Usage:
    swing analyze --face-on path/to/face_on.mp4
    swing analyze --dtl path/to/down_the_line.mp4
    swing analyze --face-on face.mp4 --dtl dtl.mp4   # side-by-side, synced

Outputs (in ./output/):
    annotated_<name>.mp4   - video with skeleton dots/lines/angle triangles overlaid
    side_by_side.mp4       - if both angles given
    report.md              - metrics + phase breakdown + flags
"""

import argparse
import os
import cv2
import numpy as np
from collections import deque
from scipy.signal import find_peaks

from .core import (
    PoseTracker, mp_pose, L, SKELETON_CONNECTIONS,
    get_pixel, draw_dot, draw_line, draw_angle_triangle, text_strokes,
    draw_swing_plane_line, color_for_deviation,
    angle_from_vertical, line_angle,
    COLOR_GOOD, COLOR_WARN, COLOR_BAD, COLOR_LINE, COLOR_DOT, COLOR_TRAIL, COLOR_TEXT
)

OUTPUT_DIR = os.path.join(os.getcwd(), "output")

# Output codec. H.264 (avc1) plays correctly in QuickTime/Preview/Safari/browsers;
# the older mp4v (MPEG-4 Part 2) often renders as a solid green screen on macOS.
VIDEO_FOURCC = "avc1"

# ---- Target ranges used for color-coding (rough instructional benchmarks) ----
TARGETS = {
    "spine_angle_address": (35, 8),      # (target degrees, tolerance) - forward tilt at address
    "spine_angle_impact_delta": (0, 6),  # change in spine tilt address->impact, ideally small
    "shoulder_turn_top": (90, 15),       # shoulder turn at top of backswing
    "hip_turn_top": (45, 12),
    "head_sway": (0.03, 0.02),           # normalized horizontal head movement, address->top
    "head_vertical": (0, 0.045),         # normalized vertical head movement, address->impact
}

# Rotation metrics (shoulder/hip turn) are reported only when the landmark pair is
# open enough to the camera for its projected angle to mean anything -- expressed
# as a fraction of that pair's widest separation in the same clip. Below this the
# line is edge-on and the angle is dominated by landmark noise, so the metric is
# reported as unavailable rather than as a confident wrong number.
MIN_LINE_SEPARATION_FRAC = 0.35

# Views in which shoulder/hip turn cannot be measured at all: the rotation happens
# toward and away from the camera, so a 2D projected line angle barely changes.
# The TARGETS above are face-on benchmarks.
NO_TURN_METRIC_VIEWS = {"dtl"}

# ---- Slow-motion handling ----
# Tempo is measured from the DOWNSWING (top-of-backswing -> impact), the only two
# genuinely detected motion events (address/finish are just the first/last frame),
# and the most tempo-consistent part of a swing regardless of how the clip is
# trimmed. A real-time downswing is ~0.2-0.35s.
#
# If a clip's downswing already plays back at least this long it's treated as
# already slow-mo and left alone; anything faster gets slowed down.
SLOWMO_DETECT_SECONDS = 0.8
# When slowing a clip down (or syncing two clips) stretch the downswing to about
# this many seconds of playback so it's easy to study frame by frame.
SLOWMO_TARGET_SECONDS = 1.5
# Never slow a clip by more than this factor (guards against a mis-detected,
# near-zero-length downswing producing an absurd slowdown).
SLOWMO_MAX_FACTOR = 8.0
# Never make a retimed clip play longer than this (guards against slowing a long,
# untrimmed clip — e.g. a 20s highlight reel — into minutes of footage).
SLOWMO_MAX_OUTPUT_SECONDS = 20.0
# Playable fps range for the synced side-by-side. The upper bound keeps playback
# sane (a slow-mo clip should play slow, not be crammed into a few frames); the
# lower bound keeps a short real-time swing from crawling.
SLOWMO_SBS_MIN_FPS = 8.0
SLOWMO_SBS_MAX_FPS = 30.0

# ---- Auto-framing (zoom) ----
# Standard zoom box: zoom each clip so the golfer's body (nose->ankles) fills
# about this fraction of the frame height. This is the default target in both
# compare and standalone modes -- there is deliberately no command-line flag for
# it; override it by editing this value or by passing target_fraction to
# match_framing(). In compare mode the tighter of the two clips raises the target
# above this floor so the two clips stay matched to each other.
STANDARD_BODY_FRACTION = 0.5
# Standard vertical anchor: after zooming, place the golfer's feet (and the ball,
# which sits at the feet) this far down the frame, so every clip is panned down to
# the same ground line and the ball/feet are always in view. Also overridable in
# code only. 0.85 keeps the feet near the bottom with room above for the club.
STANDARD_FEET_Y = 0.85

# Overlay geometry (line width, dot radius, font size) is sized for a frame this
# tall and scales with the output height. Absolute pixel weights would make a
# 854px-tall phone clip and a 1920px-tall reference clip disagree by ~4x once the
# side-by-side rescales both to a common height.
OVERLAY_REF_HEIGHT = 600

# Height every prezoomed clip renders at, so two clips from different cameras end
# up with byte-identical overlay geometry. Sizing overlays per-clip and hoping
# they match after the side-by-side rescales each by a different factor does not
# work: integer line widths round differently (2.85->3 vs 6.40->6) and the error
# lands in opposite directions. One shared canvas size removes the problem.
ANNOTATED_OUTPUT_HEIGHT = 1280

# Default shaft angle (degrees from horizontal) for the down-the-line swing-plane
# line when none is supplied. The club sticks out from the body, so its angle
# can't be read from body joints — this is a typical mid-iron value; override per
# clip with --shaft-angle for accuracy.
SHAFT_ANGLE_DEFAULT = 54.0

# Face landmarks (MediaPipe pose) used to locate the head for optional blurring.
_FACE_LANDMARKS = [L.NOSE, L.LEFT_EYE, L.RIGHT_EYE, L.LEFT_EAR, L.RIGHT_EAR,
                   L.MOUTH_LEFT, L.MOUTH_RIGHT]
# Temporal smoothing for the blur box: EMA weight on the newest detection (lower
# = smoother/laggier) and how many frames to keep blurring the last known box
# when tracking drops out (~0.4s at 30fps), so the mosaic doesn't flicker off.
FACE_BLUR_SMOOTHING = 0.5
FACE_BLUR_HOLD_FRAMES = 12

# ---- Wrist tracer smoothing ----
# EMA weight on the newest wrist position (lower = smoother but laggier) to damp
# per-frame pose jitter, plus a moving-average window applied to the drawn trail
# so the tracer reads as a smooth curve instead of jaggy segments.
TRACER_EMA = 0.6
TRACER_SMOOTH_WINDOW = 5

# EMA weight for the drawn skeleton joints (dots/lines/angle overlays). Damps the
# per-frame pose jitter so the whole overlay doesn't shake -- especially visible
# on slow-mo clips, which play every wobble out slowly. Lower = smoother/laggier.
POSE_EMA = 0.5


def _smooth_points(points, window=TRACER_SMOOTH_WINDOW):
    """Moving-average a list of (x, y) points to smooth a polyline."""
    pts = list(points)
    if len(pts) < 3:
        return pts
    half = window // 2
    out = []
    for i in range(len(pts)):
        lo, hi = max(0, i - half), min(len(pts), i + half + 1)
        seg = pts[lo:hi]
        out.append((int(sum(p[0] for p in seg) / len(seg)),
                    int(sum(p[1] for p in seg) / len(seg))))
    return out


def face_box(lm, w, h):
    """Pixel box (x0, y0, x1, y1) covering the head from pose face landmarks, or
    None if the face isn't usable. Expands the eyes/ears/nose/mouth extent, with
    extra room upward for forehead/hair."""
    xs = [lm[i].x * w for i in _FACE_LANDMARKS]
    ys = [lm[i].y * h for i in _FACE_LANDMARKS]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    bw = max(max(xs) - min(xs), 1.0)
    bh = max(max(ys) - min(ys), 1.0)
    half_w = bw * 1.1
    x0, y0 = int(cx - half_w), int(cy - bh * 1.7)
    x1, y1 = int(cx + half_w), int(cy + bh * 1.1)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return x0, y0, x1, y1


def apply_mosaic(frame, box):
    """Pixelate (mosaic) the given box region of frame in-place."""
    x0, y0, x1, y1 = box
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return
    # downscale then nearest-neighbour upscale -> chunky mosaic
    sw, sh = max(1, (x1 - x0) // 12), max(1, (y1 - y0) // 12)
    small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_LINEAR)
    frame[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)


def analyze_video(video_path, view_type="face-on", trail_len=15, blur_face=False,
                  shaft_angle=None, prezoom=None):
    """
    view_type: "face-on" or "dtl" (down-the-line) -- affects which overlay
    elements make most sense (spine/shoulder turn vs swing-plane line).
    blur_face: pixelate the golfer's face in every frame (anonymize).
    prezoom: (x0, y0, crop_w, crop_h) in SOURCE pixel coords -- bake the framing
        zoom in here instead of reframing the annotated file afterwards. Pose is
        still detected on the untouched source frame (upscaling before detection
        costs landmark accuracy), but overlays are drawn on the upscaled canvas,
        so text/lines are rasterized at the final output resolution instead of
        being magnified after the fact. Output keeps the source dimensions.
        Crop math matches reframe_video(); pass None for the old behaviour.
    shaft_angle: (dtl only) shaft angle at address in degrees from horizontal.
        Draws a FIXED swing-plane line at that angle through the address hands --
        parallel to the club shaft -- held for the whole swing. If None, the shaft
        direction is APPROXIMATED from the forearms (elbows->fists run roughly down
        the shaft at address); pass a value to override with the exact angle.
    Returns: output_path, metrics_summary (dict), frames_data (list)
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Baked-in framing zoom: draw on an upscaled canvas, then crop to the window.
    # Keeps `w`/`h` (and therefore every get_pixel() coordinate) in the canvas
    # space the overlays are drawn in, so the drawing code below is unchanged.
    out_w, out_h = w, h
    crop_x0 = crop_y0 = 0
    if prezoom:
        zx0, zy0, zcw, zch = prezoom
        if zcw > 0 and zch > 0 and (zcw < w or zch < h):
            # Render every prezoomed clip at the same height, sized from the crop
            # window's aspect, so clips from different cameras land on an identical
            # canvas and share identical overlay geometry.
            out_h = ANNOTATED_OUTPUT_HEIGHT
            out_w = int(round(zcw * out_h / float(zch)))
            out_w -= out_w % 2          # keep dimensions even for h264
            zoom = out_w / float(zcw)
            canvas_w, canvas_h = int(round(w * zoom)), int(round(h * zoom))
            crop_x0 = max(0, min(int(round(zx0 * zoom)), max(0, canvas_w - out_w)))
            crop_y0 = max(0, min(int(round(zy0 * zoom)), max(0, canvas_h - out_h)))
            w, h = canvas_w, canvas_h
        else:
            prezoom = None
    # Overlay geometry is sized from the OUTPUT height, deliberately NOT from the
    # zoom factor: a crop is a translation once drawn, so weight relative to the
    # output frame is what survives into the side-by-side's common-height rescale.
    ov = out_h / float(OVERLAY_REF_HEIGHT)

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    out_path = os.path.join(OUTPUT_DIR, f"annotated_{base_name}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*VIDEO_FOURCC)
    writer = cv2.VideoWriter(out_path, fourcc, fps, (out_w, out_h))

    tracker = PoseTracker()
    wrist_trail = deque(maxlen=trail_len)

    frames_data = []
    frame_idx = 0
    face_ema = None   # temporally smoothed face box (x0,y0,x1,y1)
    face_miss = 0     # consecutive frames the face wasn't detected
    wrist_ema = None  # EMA-smoothed wrist-mid position for the tracer
    pts_ema = {}      # EMA-smoothed pixel positions of the drawn skeleton joints
    plane_ref = None  # swing-plane reference (shoulder-mid, hands-mid) fixed at address

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect on the untouched source frame, then swap in the upscaled canvas
        # so every overlay below is rasterized at the final output resolution.
        results = tracker.process(frame)
        if prezoom:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LANCZOS4)
        metrics = {"frame": frame_idx}

        # ---- anonymize: pixelate the face (temporally smoothed) before overlays ----
        if blur_face:
            raw = face_box(results.pose_landmarks.landmark, w, h) if results.pose_landmarks else None
            if raw is not None:
                if face_ema is None:
                    face_ema = raw
                else:  # EMA-smooth the box toward the new detection
                    a = FACE_BLUR_SMOOTHING
                    face_ema = tuple(int(a * r + (1 - a) * e) for r, e in zip(raw, face_ema))
                face_miss = 0
                apply_mosaic(frame, face_ema)
            elif face_ema is not None and face_miss < FACE_BLUR_HOLD_FRAMES:
                # hold the last known box through a short tracking gap
                face_miss += 1
                apply_mosaic(frame, face_ema)

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark

            # Raw pixel joints, then EMA-smooth each so the drawn skeleton doesn't
            # shake frame to frame (metrics/phase detection still use raw lm below).
            pts = {}
            for idx in [L.LEFT_SHOULDER, L.RIGHT_SHOULDER, L.LEFT_HIP, L.RIGHT_HIP,
                        L.LEFT_ELBOW, L.RIGHT_ELBOW, L.LEFT_WRIST, L.RIGHT_WRIST,
                        L.LEFT_KNEE, L.RIGHT_KNEE, L.LEFT_ANKLE, L.RIGHT_ANKLE,
                        L.NOSE]:
                raw = get_pixel(lm[idx], w, h)
                prev = pts_ema.get(idx)
                if prev is None:
                    sm = (float(raw[0]), float(raw[1]))
                else:
                    sm = (POSE_EMA * raw[0] + (1 - POSE_EMA) * prev[0],
                          POSE_EMA * raw[1] + (1 - POSE_EMA) * prev[1])
                pts_ema[idx] = sm
                pts[idx] = (int(sm[0]), int(sm[1]))

            # Overlay geometry scales with the canvas so a prezoomed render keeps
            # the same apparent line/dot/text weight as an unzoomed one.
            lw = max(1, int(round(2 * ov)))

            # ---- draw skeleton lines ----
            for a, b in SKELETON_CONNECTIONS:
                draw_line(frame, pts[a], pts[b], COLOR_LINE, lw)

            # ---- draw dots ----
            for idx, pt in pts.items():
                draw_dot(frame, pt, COLOR_DOT, r=max(1, int(round(5 * ov))))

            # ---- spine angle triangle (hip-mid to shoulder-mid vs vertical) ----
            mid_shoulder = ((pts[L.LEFT_SHOULDER][0] + pts[L.RIGHT_SHOULDER][0]) // 2,
                            (pts[L.LEFT_SHOULDER][1] + pts[L.RIGHT_SHOULDER][1]) // 2)
            mid_hip = ((pts[L.LEFT_HIP][0] + pts[L.RIGHT_HIP][0]) // 2,
                       (pts[L.LEFT_HIP][1] + pts[L.RIGHT_HIP][1]) // 2)
            spine_angle = angle_from_vertical(mid_shoulder, mid_hip)
            vertical_ref = (mid_hip[0], mid_hip[1] - int(round(150 * ov)))
            color = color_for_deviation(abs(spine_angle), *TARGETS["spine_angle_address"])
            draw_angle_triangle(frame, mid_hip, mid_shoulder, vertical_ref, color,
                                 label=f"spine {spine_angle:.0f}deg", scale=ov)

            # ---- shoulder turn proxy (line angle of shoulder line vs horizontal) ----
            shoulder_line_angle = line_angle(pts[L.LEFT_SHOULDER], pts[L.RIGHT_SHOULDER])
            hip_line_angle = line_angle(pts[L.LEFT_HIP], pts[L.RIGHT_HIP])

            # ---- wrist trail (shows swing path/arc) ----
            wrist_mid = ((pts[L.LEFT_WRIST][0] + pts[L.RIGHT_WRIST][0]) / 2,
                         (pts[L.LEFT_WRIST][1] + pts[L.RIGHT_WRIST][1]) / 2)
            # EMA-smooth the tracked point to damp per-frame jitter/shake.
            if wrist_ema is None:
                wrist_ema = wrist_mid
            else:
                wrist_ema = (TRACER_EMA * wrist_mid[0] + (1 - TRACER_EMA) * wrist_ema[0],
                             TRACER_EMA * wrist_mid[1] + (1 - TRACER_EMA) * wrist_ema[1])
            wrist_trail.append((int(wrist_ema[0]), int(wrist_ema[1])))
            # Draw the trail as a moving-average-smoothed, fading polyline.
            smooth_trail = _smooth_points(wrist_trail)
            for i in range(1, len(smooth_trail)):
                alpha = i / len(smooth_trail)
                col = tuple(int(c * alpha) for c in COLOR_TRAIL)
                draw_line(frame, smooth_trail[i - 1], smooth_trail[i], col, lw)

            # ---- swing plane line (dtl view) ----
            # The real down-the-line swing plane runs PARALLEL TO THE SHAFT at
            # address, up through the fists. The club sticks out from the body, so
            # its angle isn't in the body joints; we anchor at the fists (wrist-mid)
            # and draw at shaft_angle (or SHAFT_ANGLE_DEFAULT), tilting toward the
            # ball side -- inferred as the side the fists sit on relative to the
            # stance. Fixed once at address and held UNCHANGED through the swing.
            if view_type == "dtl":
                if plane_ref is None:
                    p1 = wrist_mid  # the fists
                    ang = SHAFT_ANGLE_DEFAULT if shaft_angle is None else abs(shaft_angle)
                    rad = np.radians(ang)
                    ankle_mid_x = (pts[L.LEFT_ANKLE][0] + pts[L.RIGHT_ANKLE][0]) / 2
                    side = 1.0 if p1[0] >= ankle_mid_x else -1.0
                    if shaft_angle is not None and shaft_angle < 0:
                        side = -side  # let a negative angle flip the tilt if needed
                    # toward the clubhead: sideways to the ball side, and downward
                    reach = 100 * ov
                    p2 = (p1[0] + side * reach * np.cos(rad), p1[1] + reach * np.sin(rad))
                    plane_ref = (p1, p2)
                draw_swing_plane_line(frame, plane_ref[0], plane_ref[1], (0, 220, 220), lw)

            # ---- body bounding box (normalized) for auto-framing/zoom ----
            body_idxs = [L.NOSE, L.LEFT_SHOULDER, L.RIGHT_SHOULDER, L.LEFT_HIP,
                         L.RIGHT_HIP, L.LEFT_KNEE, L.RIGHT_KNEE, L.LEFT_ANKLE, L.RIGHT_ANKLE]
            body_xs = [lm[i].x for i in body_idxs]
            body_ys = [lm[i].y for i in body_idxs]

            metrics.update({
                "spine_angle": spine_angle,
                "shoulder_line_angle": shoulder_line_angle,
                "hip_line_angle": hip_line_angle,
                "shoulder_turn": shoulder_line_angle,  # relative turn computed later vs address frame
                "hip_turn": hip_line_angle,
                "head_x": lm[L.NOSE].x,
                "head_y": lm[L.NOSE].y,
                "wrist_y": (lm[L.LEFT_WRIST].y + lm[L.RIGHT_WRIST].y) / 2,
                "wrist_x": (lm[L.LEFT_WRIST].x + lm[L.RIGHT_WRIST].x) / 2,
                # body box: nose->ankles, stable through the swing (excludes the
                # club/raised arms) so it measures how much of the frame the golfer fills.
                "body_top": min(body_ys),
                "body_bottom": max(body_ys),
                "body_cx": (min(body_xs) + max(body_xs)) / 2,
                "body_cy": (min(body_ys) + max(body_ys)) / 2,
                # arm joints (normalized) for face-on arm-structure checks
                "L_sh": (lm[L.LEFT_SHOULDER].x, lm[L.LEFT_SHOULDER].y),
                "R_sh": (lm[L.RIGHT_SHOULDER].x, lm[L.RIGHT_SHOULDER].y),
                # hips too, so the turn metrics can check how foreshortened the
                # hip line is before trusting its projected angle
                "L_hip": (lm[L.LEFT_HIP].x, lm[L.LEFT_HIP].y),
                "R_hip": (lm[L.RIGHT_HIP].x, lm[L.RIGHT_HIP].y),
                "L_el": (lm[L.LEFT_ELBOW].x, lm[L.LEFT_ELBOW].y),
                "R_el": (lm[L.RIGHT_ELBOW].x, lm[L.RIGHT_ELBOW].y),
                "L_wr": (lm[L.LEFT_WRIST].x, lm[L.LEFT_WRIST].y),
                "R_wr": (lm[L.RIGHT_WRIST].x, lm[L.RIGHT_WRIST].y),
                "ankle_y": (lm[L.LEFT_ANKLE].y + lm[L.RIGHT_ANKLE].y) / 2,
            })

            # frame counter label -- anchored to the visible crop, not the canvas
            fc_pos = (crop_x0 + int(round(12 * ov)),
                      crop_y0 + out_h - int(round(16 * ov)))
            fc_font = 0.5 * ov
            fc_core, fc_outline = text_strokes(ov)
            cv2.putText(frame, f"frame {frame_idx}", fc_pos,
                        cv2.FONT_HERSHEY_SIMPLEX, fc_font, (0, 0, 0),
                        fc_outline, cv2.LINE_AA)
            cv2.putText(frame, f"frame {frame_idx}", fc_pos,
                        cv2.FONT_HERSHEY_SIMPLEX, fc_font, COLOR_TEXT,
                        fc_core, cv2.LINE_AA)

        frames_data.append(metrics)
        if prezoom:
            frame = frame[crop_y0:crop_y0 + out_h, crop_x0:crop_x0 + out_w]
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    tracker.close()
    _normalize_display_matrix(out_path)

    return out_path, frames_data, fps


def detect_phases(frames_data, fps=30.0):
    """
    Lightweight heuristic phase detection from wrist height (y, normalized
    0=top of frame .. 1=bottom) over time.

    Key idea: the hands are LOW (large y) at address and again at impact, and
    HIGH (small y) at the top of the backswing and again at the finish. So the
    wrist-height trace runs:
        address(low) -> TOP(high) -> impact(low) -> finish(high)
    A plain global minimum would land on the finish (often the highest point),
    so we take the FIRST prominent hands-high peak as the top of the backswing,
    and the FIRST hands-low peak after it as impact.

    This is a heuristic, not a substitute for a launch monitor / marker-based
    system.
    """
    valid = [f for f in frames_data if "wrist_y" in f]
    if len(valid) < 5:
        return {}

    wrist_y = np.array([f["wrist_y"] for f in valid])
    frame_idx = np.array([f["frame"] for f in valid])
    n = len(wrist_y)

    sm = np.convolve(wrist_y, np.ones(3) / 3, mode="same")
    span = float(sm.max() - sm.min()) or 1.0
    prom = 0.15 * span  # a real swing hump is a large fraction of the y range

    highs, _ = find_peaks(-sm, prominence=prom)  # hands-high (y minima): top, finish
    lows, _ = find_peaks(sm, prominence=prom)     # hands-low (y maxima): address, impact

    # top of backswing = first prominent hands-high peak. If none is prominent
    # (e.g. the hands rise and then plateau because tracking loses them through a
    # fast downswing) fall back to the FIRST time the hands reach the high region
    # (top of the plateau), skipping the opening frames so a start-of-clip tracking
    # artifact can't masquerade as the top.
    if len(highs):
        top_local = int(highs[0])
    else:
        guard = max(2, int(n * 0.1))
        high_thresh = float(sm.min()) + 0.25 * span
        below = np.where(sm[guard:] <= high_thresh)[0]
        top_local = (int(below[0]) + guard) if len(below) else int(np.argmin(sm[guard:])) + guard

    # impact = first hands-low peak after the top (wrists back near address level)
    after_lows = [int(l) for l in lows if l > top_local]
    if after_lows:
        impact_local = after_lows[0]
    else:
        # fallback: max downward velocity after top, else closest return to address
        post = sm[top_local:]
        if len(post) > 2:
            vel = np.diff(post)
            off = int(np.argmax(vel))
            if off < 1 or float(vel.max()) < 0.01:
                off = int(np.argmax(post))
            impact_local = off + top_local
        else:
            impact_local = min(top_local + 1, n - 1)

    # backswing start (takeaway) = last hands-low peak before the top; if none was
    # prominent enough (e.g. the clip opens already at address), walk back from the
    # top to where the hands were lowest just before lifting.
    before_lows = [int(l) for l in lows if l < top_local]
    if before_lows:
        bs_local = before_lows[-1]
    else:
        bs_local = top_local
        while bs_local > 0 and sm[bs_local - 1] >= sm[bs_local] - 0.005:
            bs_local -= 1

    impact_fr = int(frame_idx[min(impact_local, n - 1)])
    finish_fr = int(frame_idx[-1])
    # "release" = just past impact (hands ~hip-high on the target side, arms
    # extending) where chicken wing / wrist release shows. Use a fixed ~0.12s
    # offset past impact rather than a fraction of impact->finish: these clips
    # often run a full second past the real finish, so a fraction lands deep in
    # the wrap-around finish instead of just after the ball.
    try:
        fps_val = float(fps) if fps and float(fps) > 1 else 30.0
    except (TypeError, ValueError):
        fps_val = 30.0
    release_fr = impact_fr + max(2, int(round(0.12 * fps_val)))
    release_fr = max(impact_fr, min(release_fr, finish_fr))
    return {
        "address_frame": int(frame_idx[0]),
        "backswing_start_frame": int(frame_idx[bs_local]),
        "top_of_backswing_frame": int(frame_idx[top_local]),
        "impact_frame": impact_fr,
        "release_frame": release_fr,
        "finish_frame": finish_fr,
    }


def _angle_change(a, b):
    """Acute change between two line angles, in [0, 180] (handles 0/360 wrap)."""
    if a is None or b is None:
        return None
    d = abs(a - b) % 360
    return 360 - d if d > 180 else d


def _undirected_change(a, b):
    """Change between two *undirected* line angles, in [0, 90].

    A shoulder or hip line has no head and tail: left->right and right->left
    describe the same line. line_angle() returns a directed angle, so when the
    golfer turns far enough that the pair crosses over in the camera's projection
    (and the left/right landmark assignment effectively swaps), the directed angle
    jumps by ~180 degrees. Comparing with _angle_change() then reports
    `180 - true_turn` -- which is how a shoulder turn ends up reading 160 degrees.
    Reducing mod 180 removes the ambiguity.
    """
    if a is None or b is None:
        return None
    d = abs(a - b) % 180
    return min(d, 180 - d)


def _pair_separation(frames_data, frame_num, key_a, key_b):
    """Projected distance between two normalized landmarks at `frame_num`."""
    for f in frames_data:
        if f.get("frame") == frame_num and key_a in f and key_b in f:
            (ax, ay), (bx, by) = f[key_a], f[key_b]
            return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
    return None


def _separation_frac(frames_data, frame_num, key_a, key_b):
    """`frame_num`'s landmark-pair separation as a fraction of its swing maximum.

    A rotation metric read off a foreshortened pair is noise: when the line points
    near the camera axis the projected separation collapses (observed at 7.6px at
    address in a down-the-line clip) and a 1px landmark wobble swings the angle
    wildly. Normalizing against the clip's own maximum makes the check independent
    of resolution and body size.
    """
    here = _pair_separation(frames_data, frame_num, key_a, key_b)
    if here is None:
        return None
    widest = 0.0
    for f in frames_data:
        if key_a in f and key_b in f:
            (ax, ay), (bx, by) = f[key_a], f[key_b]
            widest = max(widest, ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5)
    return (here / widest) if widest > 0 else None


def _joint_angle(a, b, c):
    """Interior angle at joint b (deg) formed by points a-b-c. 180 = straight."""
    if not (a and b and c):
        return None
    bax, bay = a[0] - b[0], a[1] - b[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    na = (bax * bax + bay * bay) ** 0.5
    nc = (bcx * bcx + bcy * bcy) ** 0.5
    if na == 0 or nc == 0:
        return None
    cos = max(-1.0, min(1.0, (bax * bcx + bay * bcy) / (na * nc)))
    return float(np.degrees(np.arccos(cos)))


def _turn_metric(frames_data, addr, top, key_a, key_b, angle_addr, angle_top):
    """Rotation of a landmark pair between address and top, or None if unmeasurable.

    Compared as an undirected line (see _undirected_change) and suppressed when
    either endpoint frame has the pair too edge-on to the camera to trust
    (see _separation_frac / MIN_LINE_SEPARATION_FRAC).
    """
    if angle_addr is None or angle_top is None:
        return None
    for frame_num in (addr, top):
        frac = _separation_frac(frames_data, frame_num, key_a, key_b)
        if frac is None or frac < MIN_LINE_SEPARATION_FRAC:
            return None
    return _undirected_change(angle_top, angle_addr)


def summarize_metrics(frames_data, phases):
    def get_at(frame_num, key):
        for f in frames_data:
            if f.get("frame") == frame_num and key in f:
                return f[key]
        return None

    addr = phases.get("address_frame")
    top = phases.get("top_of_backswing_frame")
    impact = phases.get("impact_frame")

    spine_addr = get_at(addr, "spine_angle")
    spine_impact = get_at(impact, "spine_angle")
    shoulder_addr = get_at(addr, "shoulder_line_angle")
    shoulder_top = get_at(top, "shoulder_line_angle")
    hip_addr = get_at(addr, "hip_line_angle")
    hip_top = get_at(top, "hip_line_angle")
    head_x_addr = get_at(addr, "head_x")
    head_x_top = get_at(top, "head_x")
    head_y_addr = get_at(addr, "head_y")
    head_y_impact = get_at(impact, "head_y")

    summary = {
        "spine_angle_address": spine_addr,
        "spine_angle_impact": spine_impact,
        "spine_angle_delta": (spine_impact - spine_addr) if (spine_addr is not None and spine_impact is not None) else None,
        "shoulder_turn": _turn_metric(frames_data, addr, top, "L_sh", "R_sh",
                                      shoulder_addr, shoulder_top),
        "hip_turn": _turn_metric(frames_data, addr, top, "L_hip", "R_hip",
                                 hip_addr, hip_top),
        # lateral head slide address->top (face-on view)
        "head_sway": abs(head_x_top - head_x_addr) if (head_x_top is not None and head_x_addr is not None) else None,
        # vertical head movement address->impact (face-on view): + = drops/dips, - = rises/stands up
        "head_vertical": (head_y_impact - head_y_addr) if (head_y_impact is not None and head_y_addr is not None) else None,
    }

    # ---- Arm-structure checks (face-on): needs joint coords at phase frames ----
    finish = phases.get("finish_frame")

    def arm_angle(frame, side):
        return _joint_angle(get_at(frame, f"{side}_sh"),
                            get_at(frame, f"{side}_el"),
                            get_at(frame, f"{side}_wr"))

    # At the top, the lead arm stays straight while the trail arm folds — so the
    # straighter of the two arms is the lead arm (handedness-agnostic).
    aL, aR = arm_angle(top, "L"), arm_angle(top, "R")
    lead_is_left = (aL or 0) >= (aR or 0)
    arms = [a for a in (aL, aR) if a is not None]
    summary["arm_collapse_top"] = max(arms) if arms else None  # lead-arm angle at top

    # Reverse spine: at the top the trail shoulder should sit HIGHER than the lead
    # shoulder (spine tilts away from target). value = lead_y - trail_y; + is good.
    ls, rs = get_at(top, "L_sh"), get_at(top, "R_sh")
    if ls and rs:
        lead_sh, trail_sh = (ls, rs) if lead_is_left else (rs, ls)
        summary["reverse_spine"] = lead_sh[1] - trail_sh[1]
    else:
        summary["reverse_spine"] = None

    # Chicken wing: lead-arm angle just past impact (should be extending).
    summary["chicken_wing"] = None
    release = phases.get("release_frame")
    if release is not None:
        summary["chicken_wing"] = arm_angle(release, "L" if lead_is_left else "R")

    # Overswing proxy: at the top the hands should stay on the trail side of the
    # head; if they've wrapped across to the lead side, flag it. + = crossed over.
    wx_top, hx_top = get_at(top, "wrist_x"), head_x_addr and get_at(top, "head_x")
    wx_fin = get_at(finish, "wrist_x") if finish is not None else None
    summary["overswing"] = None
    if None not in (wx_top, get_at(top, "head_x"), wx_fin):
        lead_sign = 1.0 if (wx_fin - wx_top) >= 0 else -1.0
        summary["overswing"] = (wx_top - get_at(top, "head_x")) * lead_sign

    # Feet jumping at impact: ankles rising off the ground (early extension / a
    # push off the ground that often comes with flipping). + = feet rose.
    ankle_addr, ankle_impact = get_at(addr, "ankle_y"), get_at(impact, "ankle_y")
    summary["feet_jump"] = (ankle_addr - ankle_impact) if (ankle_addr is not None and ankle_impact is not None) else None

    return summary


def flag_issues(summary, view_type=None):
    """Assessment lines for a summary.

    view_type suppresses metrics the camera angle cannot measure; pass it so a
    down-the-line clip doesn't get judged on shoulder/hip turn against face-on
    targets. Omit it to check everything (previous behaviour).
    """
    flags = []
    skip_turns = view_type in NO_TURN_METRIC_VIEWS

    def check(key, target_key, label):
        val = summary.get(key)
        if val is None:
            return
        target, tol = TARGETS[target_key]
        diff = abs(val - target)
        if diff > tol * 2:
            flags.append(f"⚠️ **{label}**: {val:.1f} vs target ~{target} (off by {diff:.1f}) — significant deviation")
        elif diff > tol:
            flags.append(f"◐ **{label}**: {val:.1f} vs target ~{target} (off by {diff:.1f}) — worth watching")
        else:
            flags.append(f"✅ **{label}**: {val:.1f} — within normal range")

    check("spine_angle_address", "spine_angle_address", "Spine angle at address")
    if skip_turns:
        flags.append("— **Shoulder / hip turn at top**: not measurable from this "
                     "camera angle (rotation is toward/away from the lens, so the "
                     "projected angle carries little of it) — filmed face-on to read")
    else:
        check("shoulder_turn", "shoulder_turn_top", "Shoulder turn at top")
        check("hip_turn", "hip_turn_top", "Hip turn at top")
    check("head_sway", "head_sway", "Head sway (address -> top)")

    if summary.get("spine_angle_delta") is not None:
        d = summary["spine_angle_delta"]
        target, tol = TARGETS["spine_angle_impact_delta"]
        if abs(d) > tol * 2:
            flags.append(f"⚠️ **Spine angle change (address→impact)**: {d:.1f}° — possible early extension or excessive dip")
        else:
            flags.append(f"✅ **Spine angle change (address→impact)**: {d:.1f}° — well maintained")

    return flags


def downswing_seconds(phases, fps):
    """Playback seconds of the downswing (top-of-backswing -> impact).

    This is the tempo signal used for slow-mo decisions: it's bounded by two
    detected motion events, so unlike address->finish it doesn't just measure how
    long the clip is. Returns None if the needed phases aren't available.
    """
    if not phases or not fps or fps <= 0:
        return None
    t = phases.get("top_of_backswing_frame")
    i = phases.get("impact_frame")
    if t is None or i is None or i <= t:
        return None
    return (i - t) / fps


def is_slow_motion(phases, fps, threshold=SLOWMO_DETECT_SECONDS):
    """True if the downswing already plays slowly enough to count as slow-motion."""
    d = downswing_seconds(phases, fps)
    return d is not None and d >= threshold


def slowed_fps_for_target(phases, fps, target_seconds, max_factor=SLOWMO_MAX_FACTOR):
    """Playback fps that stretches the downswing to `target_seconds`.

    Only ever slows down (returns <= fps) and never by more than max_factor;
    returns fps unchanged when the downswing is already at/over the target
    (already slow-mo) or the phases needed aren't available.
    """
    if not phases or not fps or fps <= 0 or target_seconds <= 0:
        return fps
    t = phases.get("top_of_backswing_frame")
    i = phases.get("impact_frame")
    if t is None or i is None or i <= t:
        return fps
    down_frames = i - t
    fps_for_target = down_frames / target_seconds
    fps_for_target = max(fps_for_target, fps / max_factor)  # cap the slowdown
    return min(fps, fps_for_target)


def retime_video(in_path, new_fps, out_path=None):
    """Rewrite a video at a new playback fps (same frames = slow/fast motion).

    Overwrites in_path when out_path is None. Returns the written path.
    """
    new_fps = max(1.0, float(new_fps))
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {in_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    target = out_path or (in_path + ".retime.mp4")
    fourcc = cv2.VideoWriter_fourcc(*VIDEO_FOURCC)
    writer = cv2.VideoWriter(target, fourcc, new_fps, (w, h))
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)
    cap.release()
    writer.release()
    if out_path is None:
        os.replace(target, in_path)
        _normalize_display_matrix(in_path)
        return in_path
    _normalize_display_matrix(target)
    return target


def body_framing(frames_data, phases=None):
    """How much of the frame the golfer's body fills, and where it sits.

    Returns (height_fraction, center_x, feet_y) as normalized values (0..1),
    measured as the median over the swing so a single bad frame can't skew it,
    or None if body-box data isn't available. feet_y is the ankle line (bottom of
    the body box), used as the vertical anchor for framing.
    """
    rows = [f for f in frames_data if "body_top" in f]
    if phases and phases.get("backswing_start_frame") is not None and phases.get("finish_frame") is not None:
        a, f = phases["backswing_start_frame"], phases["finish_frame"]
        swing = [r for r in rows if a <= r["frame"] <= f]
        rows = swing or rows
    if not rows:
        return None
    bh = float(np.median([r["body_bottom"] - r["body_top"] for r in rows]))
    cx = float(np.median([r["body_cx"] for r in rows]))
    feet_y = float(np.median([r["body_bottom"] for r in rows]))
    return bh, cx, feet_y


def framing_crop(framing, target_fraction, w, h, feet_y_target=STANDARD_FEET_Y):
    """Crop window (x0, y0, crop_w, crop_h) that zooms the golfer to
    target_fraction of the frame height, at the original aspect ratio.

    Horizontally centred on the golfer; vertically anchored so the feet (and the
    ball, which sits at the feet) land at feet_y_target of the crop. Returns None
    when the body already fills at least target_fraction -- i.e. nothing to zoom.
    Shared by reframe_video() (zoom after annotating) and analyze_video(prezoom=)
    (bake the zoom in at render time, keeping overlay text crisp).
    """
    if not framing or target_fraction <= 0:
        return None
    bh, cx, feet_y = framing
    if bh <= 0:
        return None
    # Fraction of frame height to crop so body -> target_fraction of the result.
    crop_frac = bh / target_fraction
    if crop_frac >= 0.999:
        return None
    crop_h = max(2, int(round(crop_frac * h)))
    crop_w = max(2, int(round(crop_h * w / h)))  # keep aspect ratio
    crop_w, crop_h = min(crop_w, w), min(crop_h, h)
    x0 = max(0, min(int(round(cx * w - crop_w / 2)), w - crop_w))
    y0 = max(0, min(int(round(feet_y * h - feet_y_target * crop_h)), h - crop_h))
    return x0, y0, crop_w, crop_h


def reframe_video(in_path, framing, target_fraction, out_path=None, feet_y_target=STANDARD_FEET_Y):
    """Zoom a clip in so the golfer's body fills `target_fraction` of the frame,
    panned down so the feet/ball land at feet_y_target of the frame height.

    framing: (body_height_fraction, center_x, feet_y) from body_framing().
    Crops a window (keeping the original aspect ratio), centered on the golfer
    horizontally and anchored on the feet vertically, then scales it back to full
    size. Only ever zooms in; if the body already fills at least target_fraction,
    the clip is left untouched. Returns the written path (in place when out_path
    is None).
    """
    if not framing or target_fraction <= 0:
        return in_path

    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {in_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    window = framing_crop(framing, target_fraction, w, h, feet_y_target)
    if window is None:
        cap.release()
        return in_path  # already at/tighter than target -> nothing to zoom
    x0, y0, crop_w, crop_h = window

    target = out_path or (in_path + ".zoom.mp4")
    fourcc = cv2.VideoWriter_fourcc(*VIDEO_FOURCC)
    writer = cv2.VideoWriter(target, fourcc, fps, (w, h))
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        crop = frame[y0:y0 + crop_h, x0:x0 + crop_w]
        writer.write(cv2.resize(crop, (w, h)))
    cap.release()
    writer.release()
    if out_path is None:
        os.replace(target, in_path)
        _normalize_display_matrix(in_path)
        return in_path
    _normalize_display_matrix(target)
    return target


def match_framing(clips, target_fraction=None):
    """Zoom the wider-framed clips in so every golfer fills the frame consistently.

    clips: list of {path, frames_data, phases, label}.
    target_fraction: body-height fraction to zoom to. Defaults to the standard
    zoom box (STANDARD_BODY_FRACTION) used as a floor, raised to the tightest
    clip's framing so multiple clips stay matched to each other. Pass a value to
    override the standard. Only zooms in; rewrites annotated files in place, so
    it's safe to call before slow-mo/side-by-side.
    """
    fr = [body_framing(c["frames_data"], c["phases"]) for c in clips]
    fracs = [f[0] for f in fr if f]
    if not fracs:
        return
    if target_fraction is None:
        target = max([STANDARD_BODY_FRACTION] + fracs)  # standard floor, matched to tightest
    else:
        target = target_fraction
    for c, f in zip(clips, fr):
        label = c.get("label") or os.path.basename(c["path"])
        if not f:
            print(f"  {label}: body not detected — framing unchanged")
            continue
        if f[0] >= target - 1e-6:
            print(f"  {label}: already fills {f[0]*100:.0f}% of frame — no zoom")
        else:
            reframe_video(c["path"], f, target)
            print(f"  {label}: zoomed {target / f[0]:.2f}x (body {f[0]*100:.0f}% -> ~{target*100:.0f}% of frame)")


def apply_slow_motion(clips, target_seconds=SLOWMO_TARGET_SECONDS):
    """Detect slow-mo per clip, slow the fast ones down, and sync every swing to
    a common downswing tempo by retiming each annotated file in place.

    clips: list of dicts with keys {path, phases, fps, label}.
    Returns (target_seconds, side_by_side_fps) where side_by_side_fps plays the
    aligned downswing over target_seconds (or None if tempo can't be measured).
    """
    for c in clips:
        label = c.get("label") or os.path.basename(c["path"])
        d = downswing_seconds(c["phases"], c["fps"])
        if d is None:
            print(f"  {label}: downswing not detected — left unchanged")
            continue
        state = ("already slow-mo" if d >= SLOWMO_DETECT_SECONDS else "real-time")
        new_fps = slowed_fps_for_target(c["phases"], c["fps"], target_seconds)
        # Don't let a long, untrimmed clip slow into minutes of footage.
        total_frames = (c["phases"].get("finish_frame") or 0) + 1
        new_fps = min(c["fps"], max(new_fps, total_frames / SLOWMO_MAX_OUTPUT_SECONDS))
        if new_fps < c["fps"] - 1e-6:
            retime_video(c["path"], new_fps)
            print(f"  {label}: {state} (downswing ~{d:.2f}s) -> slowed "
                  f"{c['fps'] / new_fps:.1f}x ({c['fps']:.0f} -> {new_fps:.1f}fps)")
        else:
            print(f"  {label}: {state} (downswing ~{d:.2f}s) -> kept as-is")

    # Side-by-side plays the aligned downswing (longest of the two) over roughly
    # the target so both clips run at a matched, watchable tempo. Clamp to a
    # playable fps range: a slow-mo clip has many downswing frames and should
    # therefore play slower (lower fps), not be crammed back to target seconds.
    down_frames = []
    for c in clips:
        p = c["phases"]
        t, i = (p or {}).get("top_of_backswing_frame"), (p or {}).get("impact_frame")
        if t is not None and i is not None and i > t:
            down_frames.append(i - t)
    if down_frames and target_seconds > 0:
        sbs_fps = max(down_frames) / target_seconds
        sbs_fps = min(SLOWMO_SBS_MAX_FPS, max(SLOWMO_SBS_MIN_FPS, sbs_fps))
    else:
        sbs_fps = None
    return target_seconds, sbs_fps


def _read_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        frames.append(fr)
    cap.release()
    return frames


def _resample(frames, n):
    """Return n frames sampled evenly (nearest index) from frames."""
    if not frames:
        return []
    if n <= 1:
        return [frames[0]]
    last = len(frames) - 1
    return [frames[round(i * last / (n - 1))] for i in range(n)]


def _swing_segments(frames, phases):
    """Split frames into (backswing, downswing, follow-through) by phase.

    The backswing starts at the takeaway (backswing_start_frame, i.e. motion
    onset) rather than frame 0, so that when segments are resampled to a common
    length the two clips start their backswing together. Returns None if the
    needed phases aren't usable.
    """
    if not phases:
        return None
    n = len(frames)
    # Prefer the detected takeaway; fall back to address if it's missing.
    a = phases.get("backswing_start_frame")
    if a is None:
        a = phases.get("address_frame")
    t = phases.get("top_of_backswing_frame")
    i = phases.get("impact_frame")
    f = phases.get("finish_frame")
    if None in (a, t, i, f):
        return None
    a, t, i, f = (max(0, min(int(x), n - 1)) for x in (a, t, i, f))
    if not (a <= t <= i <= f):
        return None
    # Inclusive slices share boundary frames (one duplicate at top/impact) so the
    # three segments line up across clips; the duplication is visually harmless.
    return frames[a:t + 1], frames[t:i + 1], frames[i:f + 1]


def _patch_chunk_offsets(buf, delta):
    """Walk an MP4 atom tree (bytes) and add `delta` to every stco/co64 chunk
    offset, recursing into the container atoms that can hold a sample table."""
    containers = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"udta"}
    out = bytearray(buf)
    n = len(buf)
    i = 0
    while i + 8 <= n:
        size = int.from_bytes(buf[i:i + 4], "big")
        atype = buf[i + 4:i + 8]
        header = 8
        if size == 1:
            size = int.from_bytes(buf[i + 8:i + 16], "big")
            header = 16
        elif size == 0:
            size = n - i
        if size < header or i + size > n:
            break
        payload = i + header
        if atype in (b"stco", b"co64"):
            p = payload + 4  # skip version + flags
            count = int.from_bytes(buf[p:p + 4], "big")
            p += 4
            step = 4 if atype == b"stco" else 8
            for _ in range(count):
                val = int.from_bytes(out[p:p + step], "big") + delta
                out[p:p + step] = val.to_bytes(step, "big")
                p += step
        elif atype in containers:
            out[payload:i + size] = _patch_chunk_offsets(bytes(buf[payload:i + size]), delta)
        i += size
    return bytes(out)


_TKHD_IDENTITY = (0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000)


def _normalize_display_matrix(path):
    """Force every track's tkhd transformation matrix to identity.

    OpenCV's macOS (AVFoundation) writer has been observed emitting a 90-degree
    rotation matrix on the side-by-side output -- the pixels are upright but the
    matrix tells players to rotate, so the video plays on its side and the two
    panels appear stacked. The overlays rotate with it, which is the giveaway that
    it is display metadata rather than a drawing bug. Frames are already composed
    in their final orientation, so identity is always correct here.

    Rewrites in place; a no-op if the file can't be parsed safely.
    """
    try:
        data = bytearray(open(path, "rb").read())
        changed = False
        start = 0
        while True:
            k = data.find(b"tkhd", start)
            if k < 0:
                break
            start = k + 4
            version = data[k + 4]
            # tkhd payload: version+flags(4), then 8/16 bytes of times (v0/v1),
            # track_id(4), reserved(4), duration(4/8), reserved(8), layer(2),
            # alt_group(2), volume(2), reserved(2), then the 9-word matrix.
            base = k + 4 + 4 + (32 if version == 1 else 20) + 8 + 8
            if base + 36 > len(data):
                break
            current = tuple(int.from_bytes(data[base + i * 4:base + i * 4 + 4], "big")
                            for i in range(9))
            if current != _TKHD_IDENTITY:
                for i, val in enumerate(_TKHD_IDENTITY):
                    data[base + i * 4:base + i * 4 + 4] = val.to_bytes(4, "big")
                changed = True
        if changed:
            open(path, "wb").write(bytes(data))
    except Exception:
        return  # leave the original file untouched on any parsing surprise


def _faststart_mp4(path):
    """Relocate the moov atom to the front so the file streams / decodes from a
    data: URI (OpenCV writes moov at the end). Rewrites in place; a no-op if the
    layout is already faststart or can't be parsed safely."""
    try:
        data = open(path, "rb").read()
        atoms, i, n = [], 0, len(data)
        while i + 8 <= n:
            size = int.from_bytes(data[i:i + 4], "big")
            atype = data[i + 4:i + 8]
            if size == 1:
                size = int.from_bytes(data[i + 8:i + 16], "big")
            elif size == 0:
                size = n - i
            if size <= 0 or i + size > n:
                return
            atoms.append((atype, i, size))
            i += size
        types = {a[0] for a in atoms}
        if not {b"moov", b"mdat"} <= types:
            return
        moov = next(a for a in atoms if a[0] == b"moov")
        mdat = next(a for a in atoms if a[0] == b"mdat")
        if moov[1] < mdat[1]:
            return  # already faststart
        moov_bytes = _patch_chunk_offsets(data[moov[1]:moov[1] + moov[2]], moov[2])
        new = bytearray()
        for atype, off, size in atoms:
            if atype == b"moov":
                continue
            if atype == b"mdat":
                new += moov_bytes
            new += data[off:off + size]
        open(path, "wb").write(new)
    except Exception:
        return  # leave the original file untouched on any parsing surprise


def make_side_by_side(path_a, path_b, out_name="side_by_side.mp4",
                      phases_a=None, phases_b=None, out_fps=None):
    """Stack two annotated clips side by side.

    When phases for both clips are given, each swing is split into backswing /
    downswing / follow-through and each segment is resampled to a common length,
    so top-of-backswing and impact line up across the two clips (a piecewise
    time-warp). Otherwise the clips are just zipped frame-for-frame.
    """
    frames_a = _read_frames(path_a)
    frames_b = _read_frames(path_b)
    if not frames_a or not frames_b:
        return None

    # Output-frame index of each swing phase on the synced timeline. Filled in
    # when both clips warp by phase; used by the scrollytelling HTML to seek the
    # comparison video to a phase as the reader scrolls to it.
    markers = None
    segs_a = _swing_segments(frames_a, phases_a)
    segs_b = _swing_segments(frames_b, phases_b)
    if segs_a and segs_b:
        # Match each phase segment to the longer of the two, so both clips share
        # a timeline with top and impact at the same output frames.
        lens = [max(len(sa), len(sb)) for sa, sb in zip(segs_a, segs_b)]
        # Keep the focus on the swing: cap the backswing/follow-through context so
        # an untrimmed clip's long tail can't dominate the synced comparison. Floor
        # the downswing length so a mis-detected tiny downswing doesn't collapse it.
        down = max(lens[1], 10)
        lens[0] = min(lens[0], 3 * down)
        lens[2] = min(lens[2], 3 * down)
        frames_a = [fr for s, L in zip(segs_a, lens) for fr in _resample(s, L)]
        frames_b = [fr for s, L in zip(segs_b, lens) for fr in _resample(s, L)]
        # Segment boundaries are exact on the output timeline: seg0=backswing
        # (address..top), seg1=downswing (top..impact), seg2=follow-through
        # (impact..finish). Release sits at its follow-through fraction (from the
        # face-on clip) inside seg2.
        L0, L1, L2 = lens
        total = L0 + L1 + L2
        ia, fa_, ra = (phases_a or {}).get("impact_frame"), \
            (phases_a or {}).get("finish_frame"), (phases_a or {}).get("release_frame")
        frac = 0.0
        if None not in (ia, fa_, ra) and fa_ > ia:
            frac = max(0.0, min(1.0, (ra - ia) / float(fa_ - ia)))
        markers = {
            "address": 0,
            "top": min(L0, total - 1),
            "impact": min(L0 + L1, total - 1),
            "release": min(L0 + L1 + int(round(frac * max(0, L2 - 1))), total - 1),
            "follow": total - 1,
        }
    else:
        n = min(len(frames_a), len(frames_b))
        frames_a, frames_b = frames_a[:n], frames_b[:n]

    if out_fps is None:
        cap = cv2.VideoCapture(path_a)
        out_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        cap.release()
    # Keep fps in a sane, encodable range (very high fps can fail to open the
    # writer and makes no sense for a slow-mo comparison).
    out_fps = min(SLOWMO_SBS_MAX_FPS, max(1.0, float(out_fps)))

    target_h = min(frames_a[0].shape[0], frames_b[0].shape[0], 720)

    def resize_keep(frame):
        h, w = frame.shape[:2]
        scale = target_h / h
        # INTER_AREA is the right filter for shrinking; cv2's default bilinear
        # aliases thin overlay strokes and label text into a smear.
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
        return cv2.resize(frame, (int(w * scale), target_h), interpolation=interp)

    fa0, fb0 = resize_keep(frames_a[0]), resize_keep(frames_b[0])
    out_w = fa0.shape[1] + fb0.shape[1]

    out_path = os.path.join(OUTPUT_DIR, out_name)
    fourcc = cv2.VideoWriter_fourcc(*VIDEO_FOURCC)
    writer = cv2.VideoWriter(out_path, fourcc, max(1.0, float(out_fps)), (out_w, target_h))
    for fa, fb in zip(frames_a, frames_b):
        writer.write(np.hstack([resize_keep(fa), resize_keep(fb)]))
    writer.release()
    _normalize_display_matrix(out_path)  # drop any bogus rotation the writer added
    _faststart_mp4(out_path)  # moov to front so it plays from a data: URI in the report
    # Phase seek times (seconds) on the encoded timeline, for the scroll-synced HTML.
    marker_times = None
    if markers is not None:
        marker_times = {k: round(v / float(out_fps), 3) for k, v in markers.items()}
        marker_times["_duration"] = round(len(frames_a) / float(out_fps), 3)
        marker_times["_fps"] = round(float(out_fps), 3)
    return out_path, marker_times


def write_report(results, out_path):
    lines = ["# Golf Swing Analysis Report\n"]
    for view_type, data in results.items():
        lines.append(f"## {view_type.replace('-', ' ').title()} View\n")
        phases = data["phases"]
        summary = data["summary"]
        flags = data["flags"]

        lines.append("**Swing phases detected (frame numbers):**\n")
        for k, v in phases.items():
            lines.append(f"- {k.replace('_', ' ').title()}: frame {v}")
        lines.append("")

        lines.append("**Key metrics:**\n")
        for k, v in summary.items():
            if v is not None:
                lines.append(f"- {k.replace('_', ' ').title()}: {v:.1f}")
        lines.append("")

        lines.append("**Assessment:**\n")
        for f in flags:
            lines.append(f"- {f}")
        lines.append("")

    lines.append("---")
    lines.append("*Note: phase detection and metrics use a lightweight heuristic based on "
                  "single-camera 2D pose landmarks (MediaPipe). This gives directionally useful "
                  "feedback but is not a substitute for a marker-based 3D system or launch monitor "
                  "for precise clubhead/ball data.*")

    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def build_parser(parser):
    parser.add_argument("--face-on", type=str, help="Path to face-on view video")
    parser.add_argument("--dtl", type=str, help="Path to down-the-line view video")
    parser.add_argument("--blur-face", action="store_true",
                        help="Pixelate the golfer's face in the output (anonymize)")
    parser.add_argument("--shaft-angle", type=float, default=None,
                        help="(down-the-line only) shaft angle at address in degrees from "
                             "horizontal; draws a fixed swing-plane line parallel to the shaft")
    return parser


def run_from_args(args, parser=None):
    if not args.face_on and not args.dtl:
        msg = "Provide at least one of --face-on or --dtl"
        if parser is not None:
            parser.error(msg)
        raise SystemExit(msg)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results = {}
    clips = {}  # view -> {path, frames_data, phases, fps, label}

    if args.face_on:
        print("Processing face-on video...")
        out_path, frames_data, fps = analyze_video(args.face_on, view_type="face-on", blur_face=args.blur_face)
        phases = detect_phases(frames_data, fps)
        summary = summarize_metrics(frames_data, phases)
        flags = flag_issues(summary, "face-on")
        results["face-on"] = {"phases": phases, "summary": summary, "flags": flags}
        clips["face-on"] = {"path": out_path, "frames_data": frames_data, "phases": phases, "fps": fps, "label": "Face-on"}
        print(f"  -> {out_path}")

    if args.dtl:
        print("Processing down-the-line video...")
        out_path, frames_data, fps = analyze_video(args.dtl, view_type="dtl",
                                                   blur_face=args.blur_face, shaft_angle=args.shaft_angle)
        phases = detect_phases(frames_data, fps)
        summary = summarize_metrics(frames_data, phases)
        flags = flag_issues(summary, "dtl")
        results["down-the-line"] = {"phases": phases, "summary": summary, "flags": flags}
        clips["down-the-line"] = {"path": out_path, "frames_data": frames_data, "phases": phases, "fps": fps, "label": "Down-the-line"}
        print(f"  -> {out_path}")

    # Auto-zoom each clip to the standard framing (pans down to the feet/ball).
    print("Matching framing (auto-zoom)...")
    match_framing(list(clips.values()))

    # Slow real-time swings down (and sync tempo if both views are present).
    print("Applying slow-motion...")
    _, sbs_fps = apply_slow_motion(list(clips.values()))

    if args.face_on and args.dtl:
        print("Creating synced side-by-side video...")
        sbs_path, _ = make_side_by_side(
            clips["face-on"]["path"], clips["down-the-line"]["path"],
            phases_a=clips["face-on"]["phases"], phases_b=clips["down-the-line"]["phases"],
            out_fps=sbs_fps,
        )
        print(f"  -> {sbs_path}")

    report_path = os.path.join(OUTPUT_DIR, "report.md")
    write_report(results, report_path)
    print(f"Report -> {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Golf Swing Analyzer")
    build_parser(parser)
    args = parser.parse_args()
    run_from_args(args, parser)


if __name__ == "__main__":
    main()
