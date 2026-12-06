"""
Shared constants, anatomical landmark mappings, high-contrast UI badge rendering,
dwell-progress indicators, two-hand cover buttons, and JSON-based IPC communication
so external Python files/scripts in the same folder can read live telemetry or
send commands to the running engine.
"""

import json
from pathlib import Path
import cv2
import numpy as np

# =============================================================================
# 1. HAND & FACE LANDMARK TOPOLOGY CONSTANTS
# =============================================================================
# MediaPipe Hands provides 21 landmarks per hand:
# 0 = wrist, 1..4 = thumb, 5..8 = index, 9..12 = middle, 13..16 = ring, 17..20 = pinky
FINGERS = {
    "thumb":  [1, 2, 3, 4],
    "index":  [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring":   [13, 14, 15, 16],
    "pinky":  [17, 18, 19, 20],
}
TIPS = {name: idxs[-1] for name, idxs in FINGERS.items()}
PALM = [0, 1, 5, 9, 13, 17]

# Skeleton edges connecting the 21 hand landmarks
HAND_LINKS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

# Distinct BGR color palette for fingers and palm
FINGER_COLORS = {
    "thumb":  (90, 90, 255),    # Coral red
    "index":  (70, 210, 255),   # Amber gold
    "middle": (90, 255, 130),   # Mint green
    "ring":   (255, 200, 70),   # Sky blue
    "pinky":  (255, 95, 215),   # Magenta
    "palm":   (235, 235, 235),  # Off-white
}

# MediaPipe 468-point Face Mesh region subsets
# Note: On a horizontally mirrored webcam frame, EYE_A appears on screen-left
EYE_A = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
EYE_B = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
BROW_A = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
BROW_B = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
    377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
]
NOSE = [1, 2, 4, 5, 6, 168, 197, 195]

MODE_NAMES = [
    "0/6  Clean HUD",
    "1/6  Borders & Emotions",
    "2/6  Hand Strings (Physics)",
    "3/6  Hand Shards (Delaunay)",
    "4/6  Neon Fingertip Trails",
    "5/6  Object & Scene Radar",
    "6/6  Cyber Edge Matrix",
]


# =============================================================================
# 2. HIGH-CONTRAST READABLE TYPOGRAPHY & HUD PRIMITIVES
# =============================================================================
def draw_badge(
    img,
    text,
    pos,
    scale=0.52,
    fg_color=(255, 255, 255),
    bg_color=(18, 18, 24),
    border_color=None,
    thickness=1,
    pad_x=7,
    pad_y=5,
    alpha=0.78,
    align="left",
):
    """
    Draws crisp anti-aliased text using FONT_HERSHEY_DUPLEX inside a dark,
    semi-transparent pill/rectangle so text remains 100% legible over bright
    backgrounds, window blinds, or complex wireframes.
    """
    if not text:
        return
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = int(pos[0]), int(pos[1])

    if align == "center":
        x -= tw // 2
    elif align == "right":
        x -= tw

    h_img, w_img = img.shape[:2]
    # Clamp box inside frame bounds so edge labels never clip off-screen
    x = max(pad_x, min(w_img - tw - pad_x - 1, x))
    y = max(th + pad_y, min(h_img - baseline - pad_y - 1, y))

    x0, y0 = x - pad_x, y - th - pad_y
    x1, y1 = x + tw + pad_x, y + baseline + pad_y

    # Alpha-blend only the small sub-region ROI for speed
    roi = img[y0:y1, x0:x1]
    if roi.size > 0:
        overlay = np.full_like(roi, bg_color, dtype=np.uint8)
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)

    if border_color is not None:
        cv2.rectangle(img, (x0, y0), (x1, y1), border_color, 1, cv2.LINE_AA)

    # Subtle black drop shadow + bright foreground text
    # Shadow uses the same thickness as the text: in OpenCV the glyph advance grows with
    # thickness, so a thicker shadow drifts sideways and leaves ghost letters.
    cv2.putText(img, text, (x + 1, y + 1), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, fg_color, thickness, cv2.LINE_AA)


def box_from(pts, idx, pad=6):
    """Computes an integer bounding box (x0, y0, x1, y1) around selected landmark indices."""
    p = pts[idx]
    x0, y0 = p.min(axis=0) - pad
    x1, y1 = p.max(axis=0) + pad
    return int(x0), int(y0), int(x1), int(y1)


def draw_styled_box(img, box, color, label=None, label_pos="top", scale=0.46):
    """
    Draws a corner-accented bounding box with configurable label placement
    ('top', 'bottom', 'left', 'right') so adjacent facial features do not overlap.
    """
    x0, y0, x1, y1 = box
    cv2.rectangle(img, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
    corner_len = max(6, min(x1 - x0, y1 - y0) // 4)
    for cx, cy, dx, dy in (
        (x0, y0, 1, 1),
        (x1, y0, -1, 1),
        (x0, y1, 1, -1),
        (x1, y1, -1, -1),
    ):
        cv2.line(img, (cx, cy), (cx + dx * corner_len, cy), color, 2, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * corner_len), color, 2, cv2.LINE_AA)

    if label:
        ymid = (y0 + y1) // 2
        if label_pos == "top":
            draw_badge(img, label, (x0, y0 - 8), scale=scale, fg_color=color, border_color=color)
        elif label_pos == "bottom":
            draw_badge(img, label, (x0, y1 + 18), scale=scale, fg_color=color, border_color=color)
        elif label_pos == "left":
            draw_badge(img, label, (x0 - 8, ymid + 5), scale=scale, fg_color=color, border_color=color, align="right")
        elif label_pos == "right":
            draw_badge(img, label, (x1 + 8, ymid + 5), scale=scale, fg_color=color, border_color=color, align="left")


def draw_progress_ring(img, center, radius, progress, color=(0, 255, 180), label=None):
    """Draws a circular progress arc (0.0 -> 1.0) when holding a gesture to trigger an action."""
    progress = float(np.clip(progress, 0.0, 1.0))
    if progress <= 0.02:
        return
    cx, cy = int(center[0]), int(center[1])
    cv2.circle(img, (cx, cy), radius, (40, 40, 40), 4, cv2.LINE_AA)
    end_angle = int(360 * progress)
    cv2.ellipse(img, (cx, cy), (radius, radius), -90, 0, end_angle, color, 5, cv2.LINE_AA)
    if label:
        draw_badge(img, label, (cx, cy - radius - 12), scale=0.48, fg_color=color, border_color=color, align="center")


# =============================================================================
# 3. DWELL TIMERS & TWO-HAND COVER INTERACTIVE ZONE
# =============================================================================
class GestureHoldTimer:
    """
    Tracks how long a specific gesture condition remains true.
    Prevents accidental instant triggers by requiring a continuous hold duration.
    """
    def __init__(self, hold_duration=0.95, decay_rate=2.2, cooldown=1.5):
        self.hold_duration = hold_duration
        self.decay_rate = decay_rate
        self.cooldown = cooldown
        self.elapsed = 0.0
        self.last_fire = -10.0

    def update(self, active, dt, now):
        if now - self.last_fire < self.cooldown:
            self.elapsed = 0.0
            return False, 0.0
        if active:
            self.elapsed += dt
            if self.elapsed >= self.hold_duration:
                self.elapsed = 0.0
                self.last_fire = now
                return True, 1.0
        else:
            self.elapsed = max(0.0, self.elapsed - dt * self.decay_rate)
        return False, min(1.0, self.elapsed / self.hold_duration)


class DualHandButton:
    """
    An interactive screen button that activates ONLY when covered by BOTH hands
    simultaneously for `hold_time` seconds. Used for the 'BACK' button inside
    games/menus and the hands-free 'EXIT' button on the main HUD.
    """
    def __init__(self, rel_box=(0.32, 0.02, 0.68, 0.12), label="COVER WITH BOTH HANDS: BACK", color=(80, 220, 255), hold_time=0.85):
        self.rel_box = rel_box  # (rx0, ry0, rx1, ry1) in normalized screen coordinates
        self.label = label
        self.color = color
        self.timer = GestureHoldTimer(hold_duration=hold_time, decay_rate=2.5, cooldown=1.2)

    def get_pixel_box(self, w, h):
        rx0, ry0, rx1, ry1 = self.rel_box
        return int(rx0 * w), int(ry0 * h), int(rx1 * w), int(ry1 * h)

    def check_both_hands_inside(self, hands, w, h):
        """Returns True if at least 2 hands have landmarks overlapping the button rectangle."""
        if len(hands) < 2:
            return False, 0
        x0, y0, x1, y1 = self.get_pixel_box(w, h)
        hands_in = 0
        for hd in hands[:2]:
            pts = hd["pts"]
            # Check if palm center or any fingertip is inside the padded button zone
            sample_pts = np.vstack([pts[PALM].mean(axis=0), pts[list(TIPS.values())]])
            inside = (
                (sample_pts[:, 0] >= x0 - 18)
                & (sample_pts[:, 0] <= x1 + 18)
                & (sample_pts[:, 1] >= y0 - 18)
                & (sample_pts[:, 1] <= y1 + 18)
            )
            if np.any(inside):
                hands_in += 1
        return hands_in >= 2, hands_in

    def update_and_draw(self, img, hands, dt, now):
        h, w = img.shape[:2]
        x0, y0, x1, y1 = self.get_pixel_box(w, h)
        both_in, count_in = self.check_both_hands_inside(hands, w, h)
        fired, progress = self.timer.update(both_in, dt, now)

        # Render translucent button backdrop
        roi = img[y0:y1, x0:x1]
        if roi.size > 0:
            bg_col = (35, 70, 45) if both_in else (25, 25, 35)
            overlay = np.full_like(roi, bg_col, dtype=np.uint8)
            cv2.addWeighted(overlay, 0.72, roi, 0.28, 0, roi)

        # Fill progress bar inside the button as the user holds both hands over it
        if progress > 0:
            fill_w = int((x1 - x0) * progress)
            cv2.rectangle(img, (x0, y0), (x0 + fill_w, y1), self.color, -1)

        border_col = (0, 255, 150) if both_in else self.color
        cv2.rectangle(img, (x0, y0), (x1, y1), border_col, 2, cv2.LINE_AA)

        sub = f"{self.label}  [{count_in}/2 hands]"
        draw_badge(
            img,
            sub,
            ((x0 + x1) // 2, (y0 + y1) // 2 + 6),
            scale=0.50,
            fg_color=(255, 255, 255),
            bg_color=(15, 15, 20),
            alpha=0.6,
            align="center",
        )
        return fired


# =============================================================================
# 4. INTER-FILE COMMUNICATION BRIDGE (JSON IPC)
# =============================================================================
class IPCStateBridge:
    """
    Allows the engine to communicate with any other script or notebook in the
    same folder:
      - Periodically writes live telemetry (emotion, hands, objects, scene, scores)
        to `engine_state.json`.
      - Polls `engine_command.json` so another script can remotely switch modes,
        launch games, display a custom banner message, or request a clean shutdown.
    """
    def __init__(self, state_file="engine_state.json", cmd_file="engine_command.json", interval=0.25):
        self.state_path = Path(state_file)
        self.cmd_path = Path(cmd_file)
        self.interval = interval
        self.last_sync = 0.0

    def sync(self, now, payload):
        """Writes current telemetry and returns any external command dict if present."""
        if now - self.last_sync < self.interval:
            return None
        self.last_sync = now

        # 1. Export state atomically
        try:
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self.state_path)
        except Exception:
            pass

        # 2. Check for incoming external command
        if self.cmd_path.exists():
            try:
                cmd_data = json.loads(self.cmd_path.read_text(encoding="utf-8"))
                self.cmd_path.unlink(missing_ok=True)
                return cmd_data
            except Exception:
                self.cmd_path.unlink(missing_ok=True)
        return None
