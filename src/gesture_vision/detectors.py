"""
Contains all perception and classification pipelines:
  1. Hand & Face landmark extraction + exponential smoothing.
  2. Expanded 12-Emotion Facial Expression Classifier from MediaPipe blendshapes.
  3. Geometric 9-Pose Hand Gesture Classifier (Thumbs Up, Thumbs Down, Fist,
     Open Palm, Peace, Rock On, OK Sign, Pointing, Call Me).
  4. Scale-invariant Clap Detector.
  5. Surroundings Object Detector + IoU Multi-Object Tracker + Scene Classifier.
"""

import numpy as np

from .head_pose import head_pose_from_result
from .ui import PALM


# =============================================================================
# 1. LANDMARK EXTRACTION & SMOOTHING
# =============================================================================
def extract_hands(res, w, h):
    """
    Converts MediaPipe HandLandmarkerResult into a list of dicts sorted left-to-right
    on screen, augmented with the classified hand gesture for each hand.
    """
    hands = []
    if not res or not res.hand_landmarks:
        return hands
    for lm, hd in zip(res.hand_landmarks, res.handedness):
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
        pose, ext_count, details = classify_hand_gesture(pts)
        hands.append({
            "pts": pts,
            "label": hd[0].category_name,
            "gesture": pose,
            "fingers": ext_count,
            "details": details,
        })
    # Sort by wrist X coordinate so hands[0] is consistently screen-left
    hands.sort(key=lambda d: d["pts"][0][0])
    return hands


def extract_face(res, w, h):
    """
    Converts a MediaPipe FaceLandmarkerResult into pixel coordinates, a blendshape
    dict and (if available) the 3D head pose: {'pts', 'bs', 'pose'}.
    """
    if not res or not res.face_landmarks:
        return None
    pts = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], dtype=np.float32)
    bs = {c.category_name: c.score for c in res.face_blendshapes[0]} if res.face_blendshapes else {}
    return {"pts": pts, "bs": bs, "pose": head_pose_from_result(res)}


def smooth_dict(prev, new, alpha=0.55):
    """Exponential moving average filter for blendshape scores to eliminate frame jitter."""
    if not prev:
        return dict(new)
    return {k: prev.get(k, v) * (1.0 - alpha) + v * alpha for k, v in new.items()}


# =============================================================================
# 2. EXPANDED 12-EMOTION FACIAL EXPRESSION CLASSIFIER
# =============================================================================
def classify_expression(bs):
    """
    Evaluates 52 MediaPipe facial blendshape coefficients to classify 12 distinct
    facial expressions/emotions:
      - happy, sad, surprised, angry, disgusted, fearful
      - skeptical (one brow raised), wink_left, wink_right
      - kissy (mouth pucker), cheek_puff, sleepy (both eyes closed), neutral
    Returns (label_str, confidence_0_to_1, top3_dict).
    """
    g = lambda k: float(bs.get(k, 0.0))

    smile = 0.5 * (g("mouthSmileLeft") + g("mouthSmileRight"))
    frown = 0.5 * (g("mouthFrownLeft") + g("mouthFrownRight"))
    brow_in_up = g("browInnerUp")
    brow_out_l, brow_out_r = g("browOuterUpLeft"), g("browOuterUpRight")
    brow_dn_l, brow_dn_r = g("browDownLeft"), g("browDownRight")
    brow_down = 0.5 * (brow_dn_l + brow_dn_r)
    jaw_open = g("jawOpen")
    eye_wide = 0.5 * (g("eyeWideLeft") + g("eyeWideRight"))
    eye_squint = 0.5 * (g("eyeSquintLeft") + g("eyeSquintRight"))
    sneer = 0.5 * (g("noseSneerLeft") + g("noseSneerRight"))
    pucker = g("mouthPucker")
    funnel = g("mouthFunnel")
    cheek_puff = g("cheekPuff")
    shrug_low = g("mouthShrugLower")
    upper_up = 0.5 * (g("mouthUpperUpLeft") + g("mouthUpperUpRight"))

    # Note: MediaPipe 'Right' eye is screen-left on a mirrored webcam
    blink_scr_left = g("eyeBlinkRight")
    blink_scr_right = g("eyeBlinkLeft")

    scores = {
        "happy": smile * 1.65 + eye_squint * 0.25,
        "sad": 0.0 if smile > 0.22 else (frown * 1.9 + brow_in_up * 0.75 + shrug_low * 0.5),
        "surprised": (jaw_open * 0.95 + max(brow_in_up, eye_wide) * 0.95) if jaw_open > 0.22 else 0.0,
        "angry": (brow_down * 1.35 + sneer * 0.55 + eye_squint * 0.3) if brow_down > 0.25 else 0.0,
        "disgusted": (sneer * 1.45 + upper_up * 0.9 + shrug_low * 0.4) if (sneer > 0.2 or upper_up > 0.2) else 0.0,
        "fearful": (brow_in_up * 0.9 + eye_wide * 1.1 + g("mouthStretchLeft") * 0.5) if brow_in_up > 0.28 else 0.0,
        "skeptical": abs(brow_out_l - brow_out_r) * 1.8 + abs(brow_dn_l - brow_dn_r) * 0.9,
        "kissy": (pucker * 1.45 + funnel * 0.4) if jaw_open < 0.25 else 0.0,
        "cheek_puff": cheek_puff * 1.85,
        "wink_left": (blink_scr_left - blink_scr_right) * 1.8 if (blink_scr_left > 0.52 and blink_scr_right < 0.28) else 0.0,
        "wink_right": (blink_scr_right - blink_scr_left) * 1.8 if (blink_scr_right > 0.52 and blink_scr_left < 0.28) else 0.0,
        "sleepy": ((blink_scr_left + blink_scr_right) * 0.85) if (blink_scr_left > 0.55 and blink_scr_right > 0.55) else 0.0,
    }

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_label, best_val = ranked[0]
    top3 = {k: round(min(v, 1.0), 2) for k, v in ranked[:3]}

    if best_val < 0.34:
        return "neutral", round(1.0 - best_val, 2), top3
    return best_label, round(min(best_val, 1.0), 2), top3


# =============================================================================
# 3. GEOMETRIC 9-POSE HAND GESTURE CLASSIFIER
# =============================================================================
def classify_hand_gesture(p):
    """
    Classifies a 21-point hand landmark array `p` (shape 21x2) into one of:
      - 'THUMBS_UP'   : 4 fingers curled, thumb extended upward
      - 'THUMBS_DOWN' : 4 fingers curled, thumb extended downward
      - 'FIST'        : All fingers curled tightly toward palm/camera
      - 'OPEN_PALM'   : All 5 fingers extended
      - 'PEACE'       : Index + Middle extended, Ring + Pinky curled
      - 'ROCK_ON'     : Index + Pinky extended, Middle + Ring curled
      - 'POINTING'    : Only Index extended
      - 'CALL_ME'     : Thumb + Pinky extended, middle 3 fingers curled
      - 'OK_SIGN'     : Thumb tip touching Index tip, Middle/Ring/Pinky extended
      - '<n>_FINGERS' : any other finger combination (n = extended fingers)
    Uses foreshortening-resistant scale normalization.
    """
    wrist = p[0]
    palm_center = p[PALM].mean(axis=0)

    # Use max of wrist->middle_mcp and index_mcp->pinky_mcp so pointing a fist
    # straight at the camera doesn't collapse the scale denominator.
    scale = max(
        float(np.linalg.norm(p[0] - p[9])),
        float(np.linalg.norm(p[5] - p[17])) * 1.15,
        20.0,
    )

    # Check extension of the 4 non-thumb fingers:
    # A finger is extended if its tip is significantly farther from both the wrist
    # and palm center than its PIP/MCP joints.
    ext = {}
    finger_specs = (
        ("index", 8, 6, 5),
        ("middle", 12, 10, 9),
        ("ring", 16, 14, 13),
        ("pinky", 20, 18, 17),
    )
    for name, tip_i, pip_i, mcp_i in finger_specs:
        d_tip_w = np.linalg.norm(p[tip_i] - wrist)
        d_pip_w = np.linalg.norm(p[pip_i] - wrist)
        d_tip_p = np.linalg.norm(p[tip_i] - palm_center)
        d_mcp_p = np.linalg.norm(p[mcp_i] - palm_center)
        ext[name] = bool((d_tip_w > d_pip_w * 1.08) and (d_tip_p > d_mcp_p * 1.12))

    # Thumb extension & orientation check:
    # Compare thumb tip (4) distance from index MCP (5), middle MCP (9), and pinky MCP (17)
    thumb_out = (
        np.linalg.norm(p[4] - p[9]) > scale * 0.58
        and np.linalg.norm(p[4] - p[13]) > scale * 0.62
        and np.linalg.norm(p[4] - p[3]) * 1.05 > np.linalg.norm(p[3] - p[2]) * 0.7
    )
    ext["thumb"] = bool(thumb_out)

    four_curled = not (ext["index"] or ext["middle"] or ext["ring"] or ext["pinky"])
    ext_count = sum(1 for v in ext.values() if v)

    # Vector from thumb MCP (2) to thumb tip (4)
    # In OpenCV image coordinates: -Y is UP, +Y is DOWN
    dy_thumb = (p[4][1] - p[2][1]) / scale
    dx_thumb = abs(p[4][0] - p[2][0]) / scale
    # Also verify thumb tip is above/below the curled index/middle knuckles
    knuckle_y = 0.5 * (p[5][1] + p[9][1])
    dy_from_knuckle = (p[4][1] - knuckle_y) / scale

    # 1. THUMBS UP / THUMBS DOWN (when 4 fingers are curled)
    if four_curled:
        if dy_thumb < -0.38 and dy_from_knuckle < -0.25 and abs(dy_thumb) > dx_thumb * 0.70:
            return "THUMBS_UP", 1, ext
        if dy_thumb > 0.38 and dy_from_knuckle > 0.25 and abs(dy_thumb) > dx_thumb * 0.70:
            return "THUMBS_DOWN", 1, ext
        # Otherwise all fingers and thumb are compact -> FIST (including fist towards camera)
        return "FIST", 0, ext

    # 2. OK SIGN (thumb tip 4 pinched close to index tip 8, while middle/ring/pinky extended)
    pinch_dist = np.linalg.norm(p[4] - p[8]) / scale
    if pinch_dist < 0.36 and ext["middle"] and ext["ring"]:
        return "OK_SIGN", ext_count, ext

    # 3. OPEN PALM
    if ext["index"] and ext["middle"] and ext["ring"] and ext["pinky"]:
        return "OPEN_PALM", ext_count, ext

    # 4. PEACE (V-SIGN)
    if ext["index"] and ext["middle"] and not ext["ring"] and not ext["pinky"]:
        return "PEACE", ext_count, ext

    # 5. ROCK ON
    if ext["index"] and ext["pinky"] and not ext["middle"] and not ext["ring"]:
        return "ROCK_ON", ext_count, ext

    # 6. CALL ME (Thumb + Pinky)
    if ext["thumb"] and ext["pinky"] and not ext["index"] and not ext["middle"] and not ext["ring"]:
        return "CALL_ME", ext_count, ext

    # 7. POINTING (Index only)
    if ext["index"] and not ext["middle"] and not ext["ring"] and not ext["pinky"]:
        return "POINTING", ext_count, ext

    return f"{ext_count}_FINGERS", ext_count, ext


# =============================================================================
# 4. CLAP / HANDS-TOUCH DETECTOR
# =============================================================================
class ClapDetector:
    """
    Fires when two hands that were clearly separated come together and touch.
    Normalized by hand size so it works at any distance from the camera.
    """
    def __init__(self, touch=0.55, palm_touch=1.0, apart=0.95, lost=1.35, cooldown=0.95):
        self.touch = touch
        self.palm_touch = palm_touch
        self.apart = apart
        self.lost = lost
        self.cooldown = cooldown
        self.armed = False
        self.last_fire = -10.0
        self.last_gap = None
        self.last_two_t = -10.0
        self.status = "hands: 0"

    @staticmethod
    def _size(p):
        return max(float(np.linalg.norm(p[0] - p[9])), float(np.linalg.norm(p[5] - p[17])), 20.0)

    def update(self, t, hands):
        fire = False
        if len(hands) >= 2:
            a, b = hands[0]["pts"], hands[1]["pts"]
            size = 0.5 * (self._size(a) + self._size(b))
            gap = float(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2).min() / size)
            palm_dist = float(np.linalg.norm(a[PALM].mean(axis=0) - b[PALM].mean(axis=0)) / size)
            touching = (gap < self.touch) or (palm_dist < self.palm_touch)

            if gap > self.apart and not touching:
                self.armed = True
            if touching and self.armed and (t - self.last_fire > self.cooldown):
                fire = True
            self.last_gap, self.last_two_t = gap, t
            state_txt = "ARMED (touch hands to cycle)" if self.armed else "move hands apart to arm"
            self.status = f"hands: 2 | gap: {gap:.2f} | {state_txt}"
        else:
            # Handle fast clap where hands overlap and MediaPipe briefly merges them into 1 hand
            if (
                self.armed
                and self.last_gap is not None
                and self.last_gap < self.lost
                and (t - self.last_two_t < 0.30)
                and (t - self.last_fire > self.cooldown)
                and len(hands) == 1
            ):
                fire = True
            self.status = f"hands: {len(hands)} (show 2 hands to clap)"
        if fire:
            self.trigger(t)
        return fire

    def trigger(self, t):
        self.last_fire = t
        self.armed = False
        self.last_gap = None


# =============================================================================
# 5. SURROUNDINGS OBJECT DETECTOR + IOU TRACKER + SCENE CLASSIFIER
# =============================================================================
def compute_iou(boxA, boxB):
    """Computes Intersection-over-Union between two (x0, y0, x1, y1) bounding boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    areaA = max(1.0, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    areaB = max(1.0, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
    return inter / (areaA + areaB - inter + 1e-6)


class SurroundingsTracker:
    """
    Runs MediaPipe ObjectDetector and ImageClassifier on a frame-strided cadence
    (every `stride` frames) so framerate stays high, while maintaining smooth,
    persistent object IDs and velocity vectors across every frame via IoU matching.
    """
    def __init__(self, obj_detector=None, img_classifier=None, stride=3):
        self.obj_detector = obj_detector
        self.img_classifier = img_classifier
        self.stride = stride
        self.frame_idx = 0
        self.next_id = 1
        self.tracks = {}   # track_id -> dict(box, label, score, vx, vy, missed, color)
        self.scene_labels = []  # List of (category_name, score)

    def update(self, mp_img, ts, w, h, force_run=False):
        self.frame_idx += 1
        should_run = force_run or (self.frame_idx % self.stride == 0)

        if should_run and self.obj_detector is not None:
            try:
                det_res = self.obj_detector.detect_for_video(mp_img, ts)
                self._ingest_detections(det_res, w, h)
            except Exception:
                pass

        if should_run and self.img_classifier is not None and (self.frame_idx % (self.stride * 2) == 0):
            try:
                cls_res = self.img_classifier.classify_for_video(mp_img, ts)
                if cls_res and cls_res.classifications:
                    cats = cls_res.classifications[0].categories[:3]
                    self.scene_labels = [(c.category_name, round(float(c.score), 2)) for c in cats if c.score > 0.08]
            except Exception:
                pass

        return list(self.tracks.values()), self.scene_labels

    def _ingest_detections(self, det_res, w, h):
        raw = []
        for d in det_res.detections:
            if not d.categories:
                continue
            cat = d.categories[0]
            name = cat.category_name or "object"
            bb = d.bounding_box
            box = np.array([
                max(0, bb.origin_x),
                max(0, bb.origin_y),
                min(w - 1, bb.origin_x + bb.width),
                min(h - 1, bb.origin_y + bb.height),
            ], dtype=np.float32)
            raw.append({"box": box, "label": name, "score": float(cat.score)})

        # Match raw detections to existing tracks using IoU
        used_raw = set()
        for tid, tr in list(self.tracks.items()):
            best_iou, best_j = 0.0, -1
            for j, r in enumerate(raw):
                if j in used_raw or r["label"] != tr["label"]:
                    continue
                iou = compute_iou(tr["box"], r["box"])
                if iou > best_iou:
                    best_iou, best_j = iou, j

            if best_iou > 0.25 and best_j >= 0:
                used_raw.add(best_j)
                new_box = raw[best_j]["box"]
                old_center = 0.5 * (tr["box"][:2] + tr["box"][2:])
                new_center = 0.5 * (new_box[:2] + new_box[2:])
                vel = new_center - old_center
                # Smooth bounding box coordinates
                tr["box"] = tr["box"] * 0.45 + new_box * 0.55
                tr["vel"] = tr["vel"] * 0.6 + vel * 0.4
                tr["score"] = raw[best_j]["score"]
                tr["missed"] = 0
            else:
                tr["missed"] += 1
                if tr["missed"] > 6:
                    del self.tracks[tid]

        # Spawn new tracks for unmatched detections
        for j, r in enumerate(raw):
            if j not in used_raw:
                tid = self.next_id
                self.next_id += 1
                hue = (tid * 47) % 180
                self.tracks[tid] = {
                    "id": tid,
                    "box": r["box"],
                    "label": r["label"],
                    "score": r["score"],
                    "vel": np.zeros(2, dtype=np.float32),
                    "missed": 0,
                    "hue": hue,
                }
