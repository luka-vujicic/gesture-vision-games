"""
3D head pose from MediaPipe's facial transformation matrix.

The FaceLandmarker can return a 4x4 matrix that maps the canonical 3D face model
onto the detected face. Its upper-left 3x3 block is the head rotation, which we
turn into yaw / pitch / roll angles and draw as a small XYZ axis gizmo.
"""

import math

import cv2
import numpy as np


def rotation_from_matrix(matrix):
    """Returns the 3x3 rotation part of a 4x4 (or 3x3) transformation matrix."""
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape not in ((4, 4), (3, 3)):
        raise ValueError(f"expected a 4x4 or 3x3 matrix, got shape {m.shape}")
    return m[:3, :3]


def euler_from_rotation(rot):
    """
    Decomposes a rotation matrix R = Rz(roll) @ Ry(yaw) @ Rx(pitch) into
    (yaw, pitch, roll) in degrees.

    yaw   -> turning the head left/right (around the vertical Y axis), + = screen right
    pitch -> nodding up/down (around the horizontal X axis), + = looking down
    roll  -> tilting the head towards a shoulder (around the Z axis)
    """
    r = np.asarray(rot, dtype=np.float64)
    sy = -r[2, 0]
    yaw = math.asin(max(-1.0, min(1.0, sy)))
    if abs(sy) < 0.99999:
        pitch = math.atan2(r[2, 1], r[2, 2])
        roll = math.atan2(r[1, 0], r[0, 0])
    else:  # gimbal lock: yaw = +-90 deg, roll and pitch are coupled
        pitch = math.atan2(-r[1, 2], r[1, 1])
        roll = 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def rotation_from_euler(yaw, pitch, roll):
    """Inverse of euler_from_rotation (degrees in, 3x3 matrix out). Handy for tests."""
    y, p, r = (math.radians(a) for a in (yaw, pitch, roll))
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return rz @ ry @ rx


def head_pose_from_result(res):
    """
    Reads the first face's transformation matrix from a FaceLandmarkerResult.
    Returns a dict with 'rotation', 'yaw', 'pitch', 'roll', or None if the
    landmarker was not created with output_facial_transformation_matrixes=True.
    """
    mats = getattr(res, "facial_transformation_matrixes", None)
    if not mats:
        return None
    rot = rotation_from_matrix(mats[0])
    yaw, pitch, roll = euler_from_rotation(rot)
    return {"rotation": rot, "yaw": yaw, "pitch": pitch, "roll": roll}


def describe_pose(pose, threshold=12.0):
    """
    Turns angles into a short direction as seen on the (mirrored) screen, e.g. 'RIGHT + DOWN'.

    MediaPipe's face space has +X to the right, +Y up and +Z pointing out of the face
    towards the camera. A positive yaw swings the face's +Z towards +X (screen right);
    a positive pitch tips the top of the head towards the camera (looking down).
    """
    parts = []
    if pose["yaw"] > threshold:
        parts.append("RIGHT")
    elif pose["yaw"] < -threshold:
        parts.append("LEFT")
    if pose["pitch"] > threshold:
        parts.append("DOWN")
    elif pose["pitch"] < -threshold:
        parts.append("UP")
    return " + ".join(parts) if parts else "FORWARD"


def draw_head_axes(img, origin, rot, length=70):
    """
    Draws the head's X (red), Y (green) and Z (blue) axes from `origin` (pixels).
    Uses an orthographic projection; the face model's +Y points up, image +Y points
    down, so the Y component is flipped.
    """
    ox, oy = int(origin[0]), int(origin[1])
    axes = ((0, (60, 60, 255)), (1, (90, 255, 90)), (2, (255, 140, 60)))  # BGR
    for col, color in axes:
        v = rot[:, col]
        end = (int(ox + v[0] * length), int(oy - v[1] * length))
        cv2.arrowedLine(img, (ox, oy), end, color, 3, cv2.LINE_AA, tipLength=0.18)
    cv2.circle(img, (ox, oy), 4, (255, 255, 255), -1, cv2.LINE_AA)
