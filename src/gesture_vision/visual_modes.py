"""
Implements the 6 visual modes cycled by clapping (or pressing SPACE):
  Mode 1: Borders & Full Telemetry (Hands, non-overlapping Face boxes, 12 Emotions, Objects)
  Mode 2: HAND-ONLY Verlet Physics Strings (No face strings!)
  Mode 3: HAND-ONLY Delaunay Crystal Shards (Face stays clean!)
  Mode 4: Neon Fingertip Trails & Gravity Particle Sparks
  Mode 5: Surroundings Object Tracker & Scene Classification Radar
  Mode 6: Cyber Edge Matrix (Sobel neon contour shader + hand fields)
"""

import math
import zlib
from collections import deque
import cv2
import numpy as np
from scipy.spatial import Delaunay

from .head_pose import describe_pose, draw_head_axes

from .ui import (
    FINGERS,
    TIPS,
    PALM,
    HAND_LINKS,
    FINGER_COLORS,
    EYE_A,
    EYE_B,
    BROW_A,
    BROW_B,
    LIPS,
    FACE_OVAL,
    NOSE,
    draw_badge,
    box_from,
    draw_styled_box,
)


# =============================================================================
# MODE 1: BORDERS, 12 EMOTIONS, POSE & DE-CLUTTERED LABELS
# =============================================================================
def draw_mode1_borders(img, hands, face, expr_info, tracks):
    """
    Draws anatomical bounding boxes around every finger, palm, and facial feature.
    Labels are placed so they never overlap: Brow labels on top, Eye labels on
    the outer left/right sides, Nose on the right, and Mouth on the bottom.
    """
    # 1. Draw subtle background object boxes if objects are detected
    for tr in tracks:
        if tr["label"].lower() == "person":
            continue  # Avoid huge person box cluttering Mode 1
        b = tr["box"].astype(int)
        draw_styled_box(img, b, (160, 220, 160), f"{tr['label']} #{tr['id']}", label_pos="top", scale=0.44)

    # 2. Draw Hand skeletons, finger boxes, and classified hand sign badge
    for hand in hands:
        p = hand["pts"]
        for a, b in HAND_LINKS:
            cv2.line(img, tuple(p[a].astype(int)), tuple(p[b].astype(int)), (210, 210, 210), 2, cv2.LINE_AA)
        for name, idx in FINGERS.items():
            c = FINGER_COLORS[name]
            draw_styled_box(img, box_from(p, idx, 7), c, name.upper(), label_pos="top", scale=0.40)
            for j in idx:
                cv2.circle(img, tuple(p[j].astype(int)), 4, c, -1, cv2.LINE_AA)

        palm_box = box_from(p, PALM, 10)
        hand_title = f"{hand['label'].upper()} | {hand['gesture']} ({hand['fingers']}f)"
        draw_styled_box(img, palm_box, FINGER_COLORS["palm"], hand_title, label_pos="bottom", scale=0.46)
        cv2.circle(img, tuple(p[0].astype(int)), 5, (255, 255, 255), -1, cv2.LINE_AA)

    # 3. Draw Face landmarks & 12-Emotion Telemetry
    if face is None:
        return
    p, bs = face["pts"], face["bs"]
    label, conf, top3 = expr_info

    face_box = box_from(p, FACE_OVAL, 8)
    draw_styled_box(
        img,
        face_box,
        (255, 255, 0),
        f"EMOTION: {label.upper()} ({conf * 100:.0f}%)",
        label_pos="top",
        scale=0.54,
    )

    # Non-overlapping label positions for Brows, Eyes, Nose, and Mouth
    blinkA, blinkB = bs.get("eyeBlinkRight", 0.0), bs.get("eyeBlinkLeft", 0.0)
    draw_styled_box(img, box_from(p, BROW_A, 4), (0, 185, 255), "BROW L", label_pos="top", scale=0.38)
    draw_styled_box(img, box_from(p, BROW_B, 4), (0, 185, 255), "BROW R", label_pos="top", scale=0.38)

    eyeA_txt = "EYE: CLOSED" if blinkA > 0.5 else "EYE: OPEN"
    eyeB_txt = "EYE: CLOSED" if blinkB > 0.5 else "EYE: OPEN"
    draw_styled_box(img, box_from(p, EYE_A, 5), (0, 255, 255), eyeA_txt, label_pos="left", scale=0.38)
    draw_styled_box(img, box_from(p, EYE_B, 5), (0, 255, 255), eyeB_txt, label_pos="right", scale=0.38)

    draw_styled_box(img, box_from(p, NOSE, 5), (160, 255, 160), "NOSE", label_pos="right", scale=0.38)

    jaw = bs.get("jawOpen", 0.0)
    pucker = bs.get("mouthPucker", 0.0)
    mouth_state = "OPEN" if jaw > 0.25 else ("PUCKER" if pucker > 0.4 else ("SMILE" if label == "happy" else "CLOSED"))
    draw_styled_box(img, box_from(p, LIPS, 6), (255, 90, 255), f"MOUTH: {mouth_state}", label_pos="bottom", scale=0.40)

    # Head pose readout below the chin. With the facial transformation matrix we get
    # true 3D yaw / pitch / roll and draw an XYZ gizmo on the nose; otherwise fall back
    # to a 2D estimate from the eye line and nose position.
    top3_str = " | ".join(f"{k}:{int(v*100)}%" for k, v in top3.items())
    pose = face.get("pose")
    if pose is not None:
        draw_head_axes(img, p[1], pose["rotation"], length=max(40, (face_box[2] - face_box[0]) // 3))
        pose_txt = (f"Head yaw {pose['yaw']:+.0f} | pitch {pose['pitch']:+.0f} | roll {pose['roll']:+.0f} deg"
                    f" ({describe_pose(pose)})")
    else:
        eA, eB = p[33], p[263]
        roll = math.degrees(math.atan2(eB[1] - eA[1], eB[0] - eA[0]))
        yaw_r = (p[1][0] - 0.5 * (eA[0] + eB[0])) / (abs(eB[0] - eA[0]) + 1e-6)
        turn = "LEFT" if yaw_r < -0.12 else ("RIGHT" if yaw_r > 0.12 else "CENTER")
        pose_txt = f"Tilt {roll:+.0f} deg | Turn: {turn}"
    draw_badge(img, pose_txt, (face_box[0], face_box[3] + 44), scale=0.43, fg_color=(220, 255, 255))
    draw_badge(img, f"Mix: {top3_str}", (face_box[0], face_box[3] + 72), scale=0.43, fg_color=(220, 255, 255))


# =============================================================================
# MODE 2: HAND-ONLY VERLET PHYSICS STRINGS (NO FACE STRINGS!)
# =============================================================================
class VerletRope:
    """
    Simulates a physical elastic string with `n` nodes between endpoints `a` and `b`
    using Verlet integration and iterative Gauss-Seidel distance constraint relaxation.
    """
    def __init__(self, a, b, n=18, slack=1.28):
        self.n = n
        t = np.linspace(0.0, 1.0, n)[:, None]
        self.p = (a + (b - a) * t).astype(np.float32)
        self.prev = self.p.copy()
        self.length = max(float(np.linalg.norm(b - a)) * slack, 35.0)

    def step(self, a, b, dt, gravity=2500.0, damping=0.984, iters=9):
        d = float(np.linalg.norm(b - a))
        if d * 1.05 > self.length:
            self.length = d * 1.05
        elif self.length > d * 1.38:
            self.length -= (self.length - d * 1.38) * 0.09

        seg = self.length / (self.n - 1)
        p = self.p
        vel = (p - self.prev) * damping
        self.prev = p.copy()
        p = p + vel
        p[:, 1] += gravity * dt * dt
        p[0], p[-1] = a, b

        # Red-black constraint relaxation sweeps
        for _ in range(iters):
            for parity in (0, 1):
                idx = np.arange(parity, self.n - 1, 2)
                delta = p[idx + 1] - p[idx]
                dist = np.linalg.norm(delta, axis=1, keepdims=True) + 1e-6
                corr = (dist - seg) / dist * delta * 0.5
                p[idx] += corr
                p[idx + 1] -= corr
            p[0], p[-1] = a, b

        if not np.isfinite(p).all():
            p = (a + (b - a) * np.linspace(0.0, 1.0, self.n)[:, None]).astype(np.float32)
            self.prev = p.copy()
        self.p = p


def _pair_color(key):
    hue = zlib.crc32(key.encode()) % 180
    bgr = cv2.cvtColor(np.uint8([[[hue, 225, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def build_hand_only_pairs(hands):
    """
    Builds string anchor pairs STRICTLY from hand landmarks (never the face):
      - If 2 hands are visible: connects matching fingertips (thumb-to-thumb,
        index-to-index, etc.) plus cross-links between adjacent fingertips.
      - If 1 hand is visible: connects adjacent fingertips (thumb->index->middle->ring->pinky)
        and drapes strings from each fingertip to the wrist anchor.
    """
    pairs = {}
    tip_names = list(TIPS.keys())

    if len(hands) >= 2:
        p0, p1 = hands[0]["pts"], hands[1]["pts"]
        for i, name in enumerate(tip_names):
            t_idx = TIPS[name]
            pairs[f"h0_{name}|h1_{name}"] = (p0[t_idx], p1[t_idx])
            # Cross-bridge to next finger for a cat's-cradle weave between hands
            if i + 1 < len(tip_names):
                next_name = tip_names[i + 1]
                pairs[f"h0_{name}|h1_{next_name}"] = (p0[t_idx], p1[TIPS[next_name]])
        pairs["h0_wrist|h1_wrist"] = (p0[0], p1[0])
    elif len(hands) == 1:
        p0 = hands[0]["pts"]
        for i in range(len(tip_names) - 1):
            nA, nB = tip_names[i], tip_names[i + 1]
            pairs[f"single_{nA}|{nB}"] = (p0[TIPS[nA]], p0[TIPS[nB]])
        for name in tip_names:
            pairs[f"single_{name}|wrist"] = (p0[TIPS[name]], p0[0])
    return pairs


class HandRopeWorld:
    """Manages active Verlet ropes strictly across hand landmarks."""
    def __init__(self):
        self.ropes = {}
        self.colors = {}

    def update_and_draw(self, img, hands, dt):
        pairs = build_hand_only_pairs(hands)
        for k in list(self.ropes):
            if k not in pairs:
                del self.ropes[k]

        for k, (a, b) in pairs.items():
            a, b = a.astype(np.float32), b.astype(np.float32)
            if k not in self.ropes:
                self.ropes[k] = VerletRope(a, b)
                self.colors[k] = _pair_color(k)
            rope = self.ropes[k]
            rope.step(a, b, dt)
            pts = rope.p.astype(np.int32).reshape(-1, 1, 2)
            c = self.colors[k]
            # Outer glow + bright inner core + bead nodes
            cv2.polylines(img, [pts], False, tuple(int(v * 0.38) for v in c), 7, cv2.LINE_AA)
            cv2.polylines(img, [pts], False, c, 2, cv2.LINE_AA)
            for q in pts[1:-1:3]:
                cv2.circle(img, (int(q[0][0]), int(q[0][1])), 2, (255, 255, 255), -1, cv2.LINE_AA)
            for q in (pts[0], pts[-1]):
                cv2.circle(img, (int(q[0][0]), int(q[0][1])), 6, c, -1, cv2.LINE_AA)


# =============================================================================
# MODE 3: HAND-ONLY DELAUNAY CRYSTAL SHARDS (FACE STAYS CLEAN!)
# =============================================================================
def draw_mode3_hand_shards(img, hands):
    """
    Triangulates ONLY hand landmarks + a Halo ring around each hand (plus screen
    corners) using Delaunay triangulation. Never includes face landmarks so your
    face remains clean and unobstructed.
    """
    if not hands:
        return img

    h, w = img.shape[:2]
    # Screen boundary anchors
    pts = [
        [0, 0], [w // 2, 0], [w - 1, 0],
        [w - 1, h // 2], [w - 1, h - 1],
        [w // 2, h - 1], [0, h - 1], [0, h // 2],
    ]
    ids = list(range(8))
    hand_Mask = np.zeros((h, w), dtype=np.uint8)

    for hi, hand in enumerate(hands[:2]):
        hp = hand["pts"]
        # Add all 21 hand landmarks
        for j, q in enumerate(hp):
            pts.append(q)
            ids.append(100 * (hi + 1) + j)

        # Create a dilated convex-hull mask around the hand so the inverted/hue-shifted
        # shard fill stays localized to the hand aura rather than inverting your face
        hull = cv2.convexHull(hp.astype(np.int32))
        cv2.fillConvexPoly(hand_Mask, hull, 255)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (95, 95))
    hand_Mask = cv2.dilate(hand_Mask, kernel, iterations=1)

    P = np.array(pts, dtype=np.float32)
    P[:, 0] = np.clip(P[:, 0], 0, w - 1)
    P[:, 1] = np.clip(P[:, 1], 0, h - 1)
    ids = np.array(ids)

    try:
        tri = Delaunay(P).simplices
    except Exception:
        return img

    keys = ids[tri].sum(axis=1) % 3
    polys = P[tri].astype(np.int32)

    out = img.copy()
    inv = 255 - img
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + 85) % 180).astype(np.uint8)
    shifted = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    for k, src in ((0, inv), (1, shifted)):
        sel = polys[keys == k]
        if len(sel):
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, list(sel), 255)
            # Restrict filled shard distortion to the hand aura mask
            m = cv2.bitwise_and(m, hand_Mask)
            cv2.copyTo(src, m, out)

    edge_colors = {0: (255, 255, 255), 1: (255, 255, 0), 2: (255, 0, 255)}
    for k, c in edge_colors.items():
        sel = polys[keys == k]
        if len(sel):
            cv2.polylines(out, list(sel), True, c, 1, cv2.LINE_AA)

    for q in P[8:].astype(int):
        cv2.circle(out, (int(q[0]), int(q[1])), 3, (255, 255, 255), -1, cv2.LINE_AA)
    return out


# =============================================================================
# MODE 4: NEON FINGERTIP TRAILS & PARTICLE RIBBONS
# =============================================================================
class NeonTrailSystem:
    """
    Tracks historical positions of all 10 fingertips to draw glowing variable-width
    neon ribbons and spawns gravity-driven spark particles when fingers move rapidly.
    """
    def __init__(self, max_len=24):
        self.trails = {}     # key -> deque of (x, y)
        self.max_len = max_len
        self.particles = []  # list of [x, y, vx, vy, life, color]

    def update_and_draw(self, img, hands, dt):
        active_keys = set()
        for hi, hand in enumerate(hands[:2]):
            p = hand["pts"]
            for name, tip_idx in TIPS.items():
                key = f"h{hi}_{name}"
                active_keys.add(key)
                pt = p[tip_idx].copy()
                if key not in self.trails:
                    self.trails[key] = deque(maxlen=self.max_len)
                dq = self.trails[key]
                if len(dq) > 0:
                    vel = pt - dq[-1]
                    speed = float(np.linalg.norm(vel))
                    if speed > 16.0 and len(self.particles) < 220:
                        col = FINGER_COLORS[name]
                        for _ in range(2):
                            ang = np.random.uniform(0, 2 * math.pi)
                            spd = np.random.uniform(40, 180)
                            self.particles.append([
                                float(pt[0]), float(pt[1]),
                                math.cos(ang) * spd + vel[0] * 2.0,
                                math.sin(ang) * spd + vel[1] * 2.0,
                                1.0,
                                col,
                            ])
                dq.append(pt)

        # Decay inactive trails gradually
        for k in list(self.trails.keys()):
            if k not in active_keys:
                if len(self.trails[k]) > 0:
                    self.trails[k].popleft()
                else:
                    del self.trails[k]

        # Draw glowing fingertip ribbons
        for k, dq in self.trails.items():
            if len(dq) < 2:
                continue
            fname = k.split("_")[1]
            col = FINGER_COLORS.get(fname, (255, 255, 255))
            pts = list(dq)
            for i in range(1, len(pts)):
                ratio = i / len(pts)
                thick = max(1, int(ratio * 10))
                p1 = (int(pts[i - 1][0]), int(pts[i - 1][1]))
                p2 = (int(pts[i][0]), int(pts[i][1]))
                cv2.line(img, p1, p2, col, thick, cv2.LINE_AA)
            tip = (int(pts[-1][0]), int(pts[-1][1]))
            cv2.circle(img, tip, 7, (255, 255, 255), -1, cv2.LINE_AA)

        # Update & draw spark particles
        alive = []
        for sp in self.particles:
            sp[0] += sp[2] * dt
            sp[1] += sp[3] * dt
            sp[3] += 420.0 * dt  # gravity
            sp[4] -= dt * 1.8
            if sp[4] > 0:
                alive.append(sp)
                r = max(1, int(sp[4] * 4))
                cv2.circle(img, (int(sp[0]), int(sp[1])), r, sp[5], -1, cv2.LINE_AA)
        self.particles = alive


# =============================================================================
# MODE 5: OBJECT DETECTION, SURROUNDINGS TRACKER & SCENE RADAR
# =============================================================================
def draw_mode5_surroundings(img, hands, tracks, scene_labels):
    """
    Visualizes all detected real-world objects (cups, bottles, cans, phones,
    chairs, keyboards, etc.) with persistent tracker IDs, motion vectors,
    hand-to-object proximity tethers, and top-3 scene classification badges.
    """
    h, w = img.shape[:2]

    # 1. Draw Scene Classification header banner
    if scene_labels:
        scene_str = "SCENE CLASSIFIER:  " + "   |   ".join(f"{name.upper()} ({int(sc*100)}%)" for name, sc in scene_labels)
    else:
        scene_str = "SCENE CLASSIFIER:  Scanning environment..."
    draw_badge(img, scene_str, (w // 2, 85), scale=0.52, fg_color=(120, 255, 220), border_color=(80, 200, 160), align="center")

    # 2. Draw tracked objects + velocity vectors + hand interaction lines
    for tr in tracks:
        box = tr["box"].astype(int)
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        bgr = cv2.cvtColor(np.uint8([[[tr["hue"], 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
        col = (int(bgr[0]), int(bgr[1]), int(bgr[2]))

        area_pct = ((x1 - x0) * (y1 - y0)) / float(w * h) * 100.0
        lbl = f"ID#{tr['id']} {tr['label'].upper()} {int(tr['score']*100)}% ({area_pct:.1f}% area)"
        draw_styled_box(img, (x0, y0, x1, y1), col, lbl, label_pos="top", scale=0.48)

        # Center crosshair & motion vector
        cv2.circle(img, (cx, cy), 4, col, -1, cv2.LINE_AA)
        vx, vy = tr["vel"]
        if np.hypot(vx, vy) > 2.0:
            cv2.arrowedLine(img, (cx, cy), (int(cx + vx * 4), int(cy + vy * 4)), col, 2, cv2.LINE_AA)

        # If a hand is near or touching the object, draw an interactive tether
        for hd in hands:
            palm_c = hd["pts"][PALM].mean(axis=0)
            dist = float(np.linalg.norm(palm_c - np.array([cx, cy])))
            if dist < 280:
                cv2.line(img, (int(palm_c[0]), int(palm_c[1])), (cx, cy), (0, 255, 180), 2, cv2.LINE_AA)
                mid = ((int(palm_c[0]) + cx) // 2, (int(palm_c[1]) + cy) // 2)
                draw_badge(img, f"GRAB / PROXIMITY: {int(dist)}px", mid, scale=0.42, fg_color=(0, 255, 180), align="center")


# =============================================================================
# MODE 6: CYBER EDGE MATRIX (NEON SOBEL CONTOURS + HAND FIELDS)
# =============================================================================
def draw_mode6_cyber_edges(img, hands):
    """
    Transforms the environment into a high-contrast neon gradient edge matrix
    so you can see structural contours of your room alongside glowing hand skeletons.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(blur, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_16S, 0, 1, ksize=3)
    mag = cv2.convertScaleAbs(cv2.addWeighted(cv2.convertScaleAbs(gx), 0.5, cv2.convertScaleAbs(gy), 0.5, 0))

    # Colorize edges in cyan/emerald tint over darkened camera feed
    out = (img * 0.25).astype(np.uint8)
    out[:, :, 1] = np.clip(out[:, :, 1].astype(np.int16) + mag, 0, 255).astype(np.uint8)
    out[:, :, 0] = np.clip(out[:, :, 0].astype(np.int16) + (mag // 2), 0, 255).astype(np.uint8)

    for hand in hands:
        p = hand["pts"]
        for a, b in HAND_LINKS:
            cv2.line(out, tuple(p[a].astype(int)), tuple(p[b].astype(int)), (0, 255, 255), 3, cv2.LINE_AA)
        for name, tip_idx in TIPS.items():
            cv2.circle(out, tuple(p[tip_idx].astype(int)), 8, FINGER_COLORS[name], -1, cv2.LINE_AA)
    return out
