import pytest

from gesture_vision.detectors import classify_hand_gesture
from hands import make_hand

ALL4 = ("index", "middle", "ring", "pinky")


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (dict(extended=(), thumb="up"), "THUMBS_UP"),
        (dict(extended=(), thumb="tucked"), "FIST"),
        (dict(extended=ALL4, thumb="out"), "OPEN_PALM"),
        (dict(extended=("index", "middle"), thumb="tucked"), "PEACE"),
        (dict(extended=("index", "pinky"), thumb="tucked"), "ROCK_ON"),
        (dict(extended=("index",), thumb="tucked"), "POINTING"),
        (dict(extended=("pinky",), thumb="out"), "CALL_ME"),
        (dict(extended=("middle", "ring", "pinky"), ok_pinch=True), "OK_SIGN"),
    ],
)
def test_gesture_classes(kwargs, expected):
    gesture, _, _ = classify_hand_gesture(make_hand(**kwargs))
    assert gesture == expected


def test_thumbs_down_is_vertical_mirror_of_thumbs_up():
    hand = make_hand(extended=(), thumb="up")
    hand[:, 1] *= -1  # hand upside down
    assert classify_hand_gesture(hand)[0] == "THUMBS_DOWN"


@pytest.mark.parametrize("scale", [0.4, 1.0, 3.0])
def test_classifier_is_scale_invariant(scale):
    for ext, expected in ((ALL4, "OPEN_PALM"), (("index", "middle"), "PEACE"), ((), "FIST")):
        hand = make_hand(extended=ext, thumb="out" if ext == ALL4 else "tucked") * scale
        assert classify_hand_gesture(hand + 300)[0] == expected


def test_finger_count_and_details():
    gesture, count, details = classify_hand_gesture(make_hand(extended=ALL4, thumb="out"))
    assert count == 5
    assert all(details.values())


def test_other_combination_reports_finger_count():
    gesture, count, _ = classify_hand_gesture(make_hand(extended=("index", "middle", "ring"), thumb="tucked"))
    assert gesture == "3_FINGERS" and count == 3
