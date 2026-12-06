# Gesture Vision Games

![tests](https://github.com/luka-vujicic/gesture-vision-games/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.9%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A real-time webcam app that tracks your **hands, face and 3D head pose**, recognises **hand signs and
facial expressions**, and uses them to drive visual effects and two small games. No mouse or keyboard
needed: you start games with a thumbs-up, switch effects by clapping and quit by holding two peace signs.

Built with [MediaPipe Tasks](https://ai.google.dev/edge/mediapipe/solutions/guide) (hand, face, object
and scene models) and OpenCV. All gesture logic is my own geometry on top of the landmarks.

## Features

- **Hand-sign classifier** for 9 poses (thumbs up/down, fist, open palm, peace, rock on, OK, pointing,
  call me) using scale-normalised landmark distances, so it works close to or far from the camera.
- **3D head pose** (yaw / pitch / roll) from the face model's transformation matrix, drawn as an XYZ
  gizmo on the nose.
- **12 facial expressions** (happy, sad, surprised, angry, wink, sleepy, ...) from MediaPipe's 52 blendshapes,
  smoothed with an exponential moving average.
- **Clap detector** that arms when hands are apart and fires when they touch, including fast claps where
  the tracker briefly merges both hands into one.
- **Object tracking**: EfficientDet detections linked across frames with IoU matching (stable IDs + velocity),
  plus a scene classifier.
- **7 visual modes**: clean HUD, labelled face/hand boxes, Verlet-physics strings between fingertips,
  Delaunay "crystal" shards, neon fingertip trails, object radar, Sobel edge shader.
- **2 games**: *Bubble Pop* (pop bubbles with your fingertips, combo multiplier) and *Star Catcher*
  (steer a paddle with your hand, catch stars, dodge hazards).
- **Remote control**: the running app publishes its state as JSON and accepts commands from other scripts.

## Controls

| Gesture | Action |
|---|---|
| Clap (touch hands) | Next visual mode (keyboard: `SPACE`) |
| Two thumbs down, hold | Gesture reference menu (keyboard: `m`) |
| One thumb up, hold | Start **Bubble Pop** |
| One fist, hold | Start **Star Catcher** |
| Both hands over the top button | Back (menu/game) or exit (camera view) |
| Two peace signs, hold | Quit from anywhere (keyboard: `q` / `ESC`) |

Every gesture has to be held for about a second (with a progress ring), so nothing fires by accident.

## Quick start

```bash
git clone https://github.com/luka-vujicic/gesture-vision-games.git
cd gesture-vision-games
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
gesture-vision            # or: python -m gesture_vision
```

The four MediaPipe models (~37 MB) are downloaded into `models/` on the first run.

| Option | Default | |
|---|---|---|
| `--camera N` | `0` | webcam index (try `1` if the wrong camera opens) |
| `--width / --height` | `1280 / 720` | capture resolution |
| `--no-objects` | off | skip the object detector + scene classifier (faster on laptops) |
| `--mode N` | `1` | visual mode to start in (0–6) |
| `--models-dir PATH` | `models` | where models are stored |

## How it works

```mermaid
flowchart LR
    cam[Webcam frame] --> hand[HandLandmarker<br/>21 pts x 2 hands]
    cam --> face[FaceLandmarker<br/>478 pts + blendshapes + 4x4 pose]
    cam --> obj[ObjectDetector + ImageClassifier<br/>every 3rd frame]
    hand --> gest[Gesture classifier] --> fsm
    hand --> clap[Clap detector] --> fsm
    face --> expr[Expression classifier] --> fsm
    face --> pose[Head pose: yaw/pitch/roll] --> fsm
    obj --> trk[IoU tracker] --> fsm
    fsm[State machine<br/>camera / menu / games] --> render[Visual modes & HUD]
    fsm <--> ipc[(engine_state.json<br/>engine_command.json)]
```

**Gesture classification.** A finger counts as extended when its tip is clearly farther from both the
wrist and the palm centre than its middle joint. All distances are divided by a hand-size scale
(max of wrist→middle-knuckle and index→pinky-knuckle), which keeps the rules stable when a fist points
straight at the camera. Thumbs up vs. down uses the thumb direction relative to the knuckle line.

**Head pose.** The FaceLandmarker returns a matrix that maps a canonical 3D face onto yours. Its rotation
block is decomposed into yaw/pitch/roll (`head_pose.py`); if the matrix isn't available the app falls
back to a 2D estimate from the eye line and nose.

**Performance.** The heavy object/scene models run only every 3rd frame and only in the modes that show
them; tracks persist (with smoothed boxes and velocities) in between.

## Remote control

While the app runs, any script in the same folder can read its state or send commands:

```bash
python examples/remote_control.py state          # current mode, emotion, hands, objects, scores
python examples/remote_control.py mode 4         # switch to neon trails
python examples/remote_control.py game bubble    # jump into a game
python examples/remote_control.py banner "hi"    # show a message on screen
```

## Project layout

```
src/gesture_vision/
  app.py           main loop, state machine, CLI
  detectors.py     landmark extraction, gesture + expression classifiers, clap detector, object tracker
  head_pose.py     yaw/pitch/roll from the face transformation matrix, axis gizmo
  visual_modes.py  the 7 visual modes (Verlet ropes, Delaunay shards, trails, edge shader, ...)
  games.py         gesture menu, Bubble Pop, Star Catcher
  ui.py            HUD drawing, hold timers, two-hand buttons, JSON bridge
  models.py        model download
tests/             33 tests on synthetic hands/faces - no camera or models needed
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests build synthetic 21-point hands to check every gesture class (including scale invariance),
the clap state machine, IoU tracking, hold timers, the JSON bridge, the head-pose maths, and render every
visual mode and game frame once.

## Limitations

- Gesture rules are hand-tuned thresholds, not a trained classifier; unusual hand angles can be misread.
- Expressions come from blendshape heuristics, so they show what the face is doing, not how the person feels.
- Lighting matters: in a dark room hand tracking drops out first.

## License

MIT, see [LICENSE](LICENSE). The MediaPipe models are © Google and downloaded from their official storage.
