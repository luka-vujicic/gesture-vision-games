import json

import numpy as np
import pytest

from gesture_vision.head_pose import (
    describe_pose,
    draw_head_axes,
    euler_from_rotation,
    head_pose_from_result,
    rotation_from_euler,
)
from gesture_vision.ui import DualHandButton, GestureHoldTimer, IPCStateBridge, draw_badge
from hands import make_hand, to_hand_dict


def test_hold_timer_fires_after_duration_then_cools_down():
    t = GestureHoldTimer(hold_duration=0.5, cooldown=1.0)
    now, fired_at = 0.0, None
    for _ in range(20):
        now += 0.05
        fired, progress = t.update(True, 0.05, now)
        if fired:
            fired_at = now
            break
        assert 0.0 <= progress < 1.0
    assert fired_at == pytest.approx(0.5, abs=0.06)
    assert t.update(True, 0.05, now + 0.1) == (False, 0.0)  # cooldown


def test_hold_timer_decays_when_released():
    t = GestureHoldTimer(hold_duration=1.0, decay_rate=2.0)
    t.update(True, 0.4, 5.0)
    _, p = t.update(False, 0.1, 5.1)
    assert p == pytest.approx(0.2)


def test_dual_hand_button_needs_both_hands():
    btn = DualHandButton(rel_box=(0.0, 0.0, 1.0, 1.0))
    one = [to_hand_dict(make_hand() + 300)]
    two = one + [to_hand_dict(make_hand() + 500)]
    assert btn.check_both_hands_inside(one, 1000, 1000)[0] is False
    assert btn.check_both_hands_inside(two, 1000, 1000) == (True, 2)


def test_draw_badge_stays_inside_frame():
    img = np.zeros((100, 200, 3), np.uint8)
    draw_badge(img, "a long label that would overflow", (190, 5))
    assert img.any()


def test_ipc_roundtrip(tmp_path):
    bridge = IPCStateBridge(tmp_path / "state.json", tmp_path / "cmd.json", interval=0.0)
    (tmp_path / "cmd.json").write_text(json.dumps({"action": "set_mode", "mode": 3}))
    cmd = bridge.sync(1.0, {"app_state": "CAMERA"})
    assert cmd == {"action": "set_mode", "mode": 3}
    assert json.loads((tmp_path / "state.json").read_text())["app_state"] == "CAMERA"
    assert not (tmp_path / "cmd.json").exists()


@pytest.mark.parametrize("yaw, pitch, roll", [(0, 0, 0), (30, -10, 5), (-45, 20, -15), (10, 60, 80)])
def test_euler_roundtrip(yaw, pitch, roll):
    rot = rotation_from_euler(yaw, pitch, roll)
    assert np.allclose(rot @ rot.T, np.eye(3))
    assert euler_from_rotation(rot) == pytest.approx((yaw, pitch, roll), abs=1e-6)


def test_head_pose_from_result():
    m = np.eye(4)
    m[:3, :3] = rotation_from_euler(25, 0, 0)

    class Res:
        facial_transformation_matrixes = [m]

    pose = head_pose_from_result(Res())
    assert pose["yaw"] == pytest.approx(25)
    assert describe_pose(pose) == "RIGHT"
    assert describe_pose({"yaw": 0, "pitch": 20, "roll": 0}) == "DOWN"
    assert describe_pose({"yaw": -20, "pitch": -20, "roll": 0}) == "LEFT + UP"
    assert describe_pose({"yaw": 5, "pitch": -5, "roll": 30}) == "FORWARD"
    assert head_pose_from_result(object()) is None


def test_draw_head_axes_draws_something():
    img = np.zeros((200, 200, 3), np.uint8)
    draw_head_axes(img, (100, 100), rotation_from_euler(20, 10, 0))
    assert img.any()
