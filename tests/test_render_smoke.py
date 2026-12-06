"""Renders every visual mode, the menu and both games on synthetic input (no camera needed)."""

import numpy as np
import pytest

from gesture_vision import visual_modes as vm
from gesture_vision.games import BubblePopGame, GestureMenuOverlay, StarCatcherGame
from gesture_vision.head_pose import rotation_from_euler
from hands import make_hand, to_hand_dict

W, H = 640, 480


@pytest.fixture
def scene():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    hands = [
        to_hand_dict(make_hand(extended=("index", "middle", "ring", "pinky"), thumb="out") + (200, 380)),
        to_hand_dict(make_hand(extended=("index",)) + (450, 380)),
    ]
    face_pts = (rng.random((478, 2)) * (160, 200) + (240, 60)).astype(np.float32)
    pose = {"rotation": rotation_from_euler(15, -5, 3), "yaw": 15, "pitch": -5, "roll": 3}
    face = {"pts": face_pts, "bs": {"mouthSmileLeft": 0.7, "mouthSmileRight": 0.7}, "pose": pose}
    tracks = [{"id": 1, "box": np.array([20, 20, 120, 140], np.float32), "label": "cup", "score": 0.8,
               "vel": np.array([2.0, 0.0], np.float32), "missed": 0, "hue": 40}]
    return frame, hands, face, tracks


def test_all_visual_modes_render(scene):
    frame, hands, face, tracks = scene
    expr = ("happy", 0.9, {"happy": 0.9, "neutral": 0.1, "sad": 0.0})
    for f in (face, {**face, "pose": None}):
        vm.draw_mode1_borders(frame.copy(), hands, f, expr, tracks)
    ropes, trails = vm.HandRopeWorld(), vm.NeonTrailSystem()
    for _ in range(5):
        ropes.update_and_draw(frame.copy(), hands, 1 / 30)
        trails.update_and_draw(frame.copy(), hands, 1 / 30)
    assert vm.draw_mode3_hand_shards(frame.copy(), hands).shape == frame.shape
    vm.draw_mode5_surroundings(frame.copy(), hands, tracks, [("desk", 0.4)])
    assert vm.draw_mode6_cyber_edges(frame.copy(), hands).shape == frame.shape


def test_menu_and_games_render(scene):
    frame, hands, _, _ = scene
    screens = [GestureMenuOverlay(), BubblePopGame(), StarCatcherGame()]
    for s in screens:
        if hasattr(s, "reset"):
            s.reset()
        for i in range(60):
            s.update_and_draw(frame.copy(), hands, 1 / 30, i / 30)
