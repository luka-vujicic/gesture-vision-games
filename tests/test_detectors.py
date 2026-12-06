from types import SimpleNamespace

import pytest

from gesture_vision.detectors import (
    ClapDetector,
    SurroundingsTracker,
    classify_expression,
    compute_iou,
    smooth_dict,
)
from hands import make_hand, to_hand_dict


def two_hands(gap_px):
    left = make_hand(extended=("index", "middle", "ring", "pinky"), thumb="out") + (400, 400)
    right = left.copy()
    right[:, 0] = 2 * 400 - right[:, 0] + gap_px  # mirrored, shifted right
    return [to_hand_dict(left), to_hand_dict(right)]


def test_clap_fires_once_after_hands_were_apart():
    clap = ClapDetector()
    assert not clap.update(0.0, two_hands(400))   # far apart -> arms
    assert clap.armed
    assert clap.update(0.2, two_hands(-60))       # overlapping -> clap
    assert not clap.armed
    assert not clap.update(0.3, two_hands(-60))   # still touching, not re-armed


def test_clap_respects_cooldown():
    clap = ClapDetector(cooldown=1.0)
    clap.update(0.0, two_hands(400))
    assert clap.update(0.1, two_hands(-60))
    clap.update(0.2, two_hands(400))              # re-armed ...
    assert not clap.update(0.3, two_hands(-60))   # ... but still in cooldown
    clap.update(1.5, two_hands(400))
    assert clap.update(1.6, two_hands(-60))


def test_iou():
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert compute_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150, rel=1e-4)


def test_smooth_dict_is_exponential_average():
    out = smooth_dict({"a": 0.0}, {"a": 1.0}, alpha=0.25)
    assert out["a"] == pytest.approx(0.25)
    assert smooth_dict({}, {"a": 1.0}) == {"a": 1.0}


def test_expressions():
    assert classify_expression({})[0] == "neutral"
    happy = {"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8, "eyeSquintLeft": 0.3, "eyeSquintRight": 0.3}
    assert classify_expression(happy)[0] == "happy"
    surprised = {"jawOpen": 0.7, "browInnerUp": 0.6, "eyeWideLeft": 0.5, "eyeWideRight": 0.5}
    assert classify_expression(surprised)[0] == "surprised"
    label, conf, top3 = classify_expression(happy)
    assert 0 < conf <= 1 and len(top3) == 3


def _det(x, y, w, h, label="cup", score=0.9):
    return SimpleNamespace(
        categories=[SimpleNamespace(category_name=label, score=score)],
        bounding_box=SimpleNamespace(origin_x=x, origin_y=y, width=w, height=h),
    )


def test_tracker_keeps_ids_and_drops_lost_tracks():
    tr = SurroundingsTracker()
    tr._ingest_detections(SimpleNamespace(detections=[_det(100, 100, 50, 50)]), 640, 480)
    assert list(tr.tracks) == [1]
    # slightly moved -> same id, velocity points right
    tr._ingest_detections(SimpleNamespace(detections=[_det(110, 100, 50, 50)]), 640, 480)
    assert list(tr.tracks) == [1]
    assert tr.tracks[1]["vel"][0] > 0
    # a different object appears far away -> new id
    tr._ingest_detections(SimpleNamespace(detections=[_det(110, 100, 50, 50), _det(400, 300, 60, 60, "book")]), 640, 480)
    assert sorted(tr.tracks) == [1, 2]
    for _ in range(7):  # nothing detected for a while -> tracks expire
        tr._ingest_detections(SimpleNamespace(detections=[]), 640, 480)
    assert tr.tracks == {}
