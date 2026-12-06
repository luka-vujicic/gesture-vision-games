"""Synthetic 21-point hand landmarks (image coordinates, +y is down) for tests."""

import numpy as np

# MCP knuckle x-positions for index, middle, ring, pinky (palm facing camera, fingers up)
_MCP_X = {"index": -30.0, "middle": -10.0, "ring": 10.0, "pinky": 30.0}
_FIRST = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}


def make_hand(extended=(), thumb="tucked", ok_pinch=False):
    """
    Builds an upright hand with the wrist at (0, 0).
    extended: names of non-thumb fingers that are straight.
    thumb: 'tucked', 'out' (sideways), 'up'.
    ok_pinch: put the index tip on the thumb tip (OK sign).
    """
    p = np.zeros((21, 2), dtype=np.float32)
    for name, x in _MCP_X.items():
        i = _FIRST[name]
        p[i] = (x, -80)
        if name in extended:
            p[i + 1], p[i + 2], p[i + 3] = (x, -120), (x, -145), (x, -170)
        else:  # curled back towards the palm
            p[i + 1], p[i + 2], p[i + 3] = (x, -105), (x * 0.9, -88), (x * 0.8, -72)
    p[1] = (-25, -20)
    if thumb == "out":
        p[2], p[3], p[4] = (-50, -40), (-75, -55), (-100, -70)
    elif thumb == "up":
        p[2], p[3], p[4] = (-38, -60), (-40, -105), (-42, -150)
    else:
        p[2], p[3], p[4] = (-35, -40), (-25, -58), (-12, -64)
    if ok_pinch:
        p[2], p[3], p[4] = (-50, -50), (-60, -80), (-55, -110)
        p[6], p[7], p[8] = (-42, -112), (-50, -118), (-54, -112)
    return p


def to_hand_dict(pts):
    from gesture_vision.detectors import classify_hand_gesture

    g, n, ext = classify_hand_gesture(pts)
    return {"pts": pts, "label": "Right", "gesture": g, "fingers": n, "details": ext}
