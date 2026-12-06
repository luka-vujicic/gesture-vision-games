"""
Main engine: opens the webcam, runs hand / face / object perception every frame and
drives a small state machine (camera view with 7 visual modes, gesture menu, 2 games).

Controls
--------
  CLAP (touch hands)          cycle visual modes          (keyboard: SPACE)
  2x THUMBS DOWN (hold)       open the gesture reference menu  (keyboard: m)
  1x THUMBS UP (hold)         start Bubble Pop
  1x FIST (hold)              start Star Catcher
  both hands over top button  BACK (in menu/game) or EXIT (camera view)
  2x PEACE SIGN (hold)        quit from anywhere          (keyboard: q / ESC)
"""

import argparse
import time

import cv2
import numpy as np

from .detectors import (
    ClapDetector,
    SurroundingsTracker,
    classify_expression,
    extract_face,
    extract_hands,
    smooth_dict,
)
from .games import BubblePopGame, GestureMenuOverlay, StarCatcherGame
from .models import ensure_models
from .ui import (
    MODE_NAMES,
    PALM,
    DualHandButton,
    GestureHoldTimer,
    IPCStateBridge,
    draw_badge,
    draw_progress_ring,
)
from .visual_modes import (
    HandRopeWorld,
    NeonTrailSystem,
    draw_mode1_borders,
    draw_mode3_hand_shards,
    draw_mode5_surroundings,
    draw_mode6_cyber_edges,
)

WIN_NAME = "Gesture Vision Games"


def run(camera=0, width=1280, height=720, model_dir="models", objects=True, start_mode=1):
    """Opens the webcam and runs the engine until the user quits."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision

    names = None if objects else ["hand_landmarker.task", "face_landmarker.task"]
    model_dir = ensure_models(model_dir, names)
    base = lambda name: mp_tasks.BaseOptions(model_asset_path=str(model_dir / name))

    hand_lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=base("hand_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    ))
    face_lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=base("face_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,  # enables 3D head pose
    ))
    obj_det = img_cls = None
    if objects:
        obj_det = vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
            base_options=base("efficientdet_lite0.tflite"),
            running_mode=vision.RunningMode.VIDEO,
            max_results=6,
            score_threshold=0.38,
        ))
        img_cls = vision.ImageClassifier.create_from_options(vision.ImageClassifierOptions(
            base_options=base("efficientnet_lite0.tflite"),
            running_mode=vision.RunningMode.VIDEO,
            max_results=3,
            score_threshold=0.12,
        ))

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera} (try --camera 1)")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)

    # Subsystems
    clap = ClapDetector()
    rope_world = HandRopeWorld()
    trails = NeonTrailSystem()
    surroundings = SurroundingsTracker(obj_det, img_cls, stride=3)
    menu_screen = GestureMenuOverlay()
    bubble_game = BubblePopGame()
    star_game = StarCatcherGame()
    ipc = IPCStateBridge()

    # Hands-free Exit button on the main camera view (top-right)
    exit_btn = DualHandButton(
        rel_box=(0.66, 0.02, 0.98, 0.11),
        label="2 HANDS HERE: EXIT APP",
        color=(80, 80, 255),
        hold_time=0.90,
    )

    # Gesture hold timers so poses must be held intentionally
    timer_menu = GestureHoldTimer(hold_duration=0.85)       # 2 Thumbs Down -> Menu
    timer_bubble = GestureHoldTimer(hold_duration=1.00)     # 1 Thumbs Up   -> Bubble Game
    timer_star = GestureHoldTimer(hold_duration=1.00)       # 1 Fist        -> Star Catcher
    timer_peace_exit = GestureHoldTimer(hold_duration=1.20) # 2 Peace Signs -> Quit anywhere

    app_state = "CAMERA"  # 'CAMERA' | 'MENU' | 'GAME_BUBBLE' | 'GAME_STAR'
    mode = start_mode % len(MODE_NAMES)
    flash = 0.0
    bs_smooth = {}
    external_banner = ""
    external_banner_until = 0.0

    t0 = last = time.perf_counter()
    last_ts = -1

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            now = time.perf_counter()
            el = now - t0
            dt = min(max(now - last, 1.0 / 120.0), 1.0 / 15.0)
            last = now

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = max(int(el * 1000), last_ts + 1)
            last_ts = ts

            # 1. Run Hand & Face perception
            hands = extract_hands(hand_lm.detect_for_video(mp_img, ts), w, h)
            face = extract_face(face_lm.detect_for_video(mp_img, ts), w, h)

            expr_info = ("neutral", 1.0, {"neutral": 1.0})
            if face is not None:
                bs_smooth = smooth_dict(bs_smooth, face["bs"], alpha=0.5)
                face["bs"] = bs_smooth
                expr_info = classify_expression(bs_smooth)

            # 2. Run Object Detection & Scene Classification when in CAMERA mode (Modes 1 & 5)
            tracks, scene_labels = [], []
            if app_state == "CAMERA" and mode in (1, 5):
                tracks, scene_labels = surroundings.update(mp_img, ts, w, h)

            # 3. Check global hands-free Exit: Holding 2 PEACE signs for 1.2s quits cleanly
            both_peace = len(hands) == 2 and all(hd["gesture"] == "PEACE" for hd in hands)
            quit_peace, peace_prog = timer_peace_exit.update(both_peace, dt, el)
            if quit_peace:
                break

            # 4. Keyboard shortcuts
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("m"):
                app_state = "MENU" if app_state != "MENU" else "CAMERA"

            out = frame.copy()

            # =================================================================
            # STATE A: MAIN CAMERA VIEW (WITH 6 CLAP VISUAL MODES)
            # =================================================================
            if app_state == "CAMERA":
                # Check clap or SPACE to cycle modes 0..6
                clapped = clap.update(el, hands)
                if key == ord(" "):
                    clap.trigger(el)
                    clapped = True
                if clapped:
                    mode = (mode + 1) % len(MODE_NAMES)
                    flash = 1.0
                    if mode != 2:
                        rope_world = HandRopeWorld()
                    if mode != 4:
                        trails = NeonTrailSystem()

                # Render active visual mode
                if mode == 1:
                    draw_mode1_borders(out, hands, face, expr_info, tracks)
                elif mode == 2:
                    rope_world.update_and_draw(out, hands, dt)
                elif mode == 3:
                    out = draw_mode3_hand_shards(out, hands)
                elif mode == 4:
                    trails.update_and_draw(out, hands, dt)
                elif mode == 5:
                    draw_mode5_surroundings(out, hands, tracks, scene_labels)
                elif mode == 6:
                    out = draw_mode6_cyber_edges(out, hands)

                # Always show compact gesture label on each palm if not in Mode 1
                if mode != 1:
                    for hd in hands:
                        pc = hd["pts"][PALM].mean(axis=0).astype(int)
                        draw_badge(out, hd["gesture"], (pc[0], pc[1] - 25), scale=0.46, fg_color=(100, 255, 220), align="center")

                # Evaluate Gesture Triggers:
                # (a) 2 Thumbs Down -> Open Gesture Reference Menu
                is_two_thumbs_down = len(hands) == 2 and all(hd["gesture"] == "THUMBS_DOWN" for hd in hands)
                go_menu, prog_menu = timer_menu.update(is_two_thumbs_down, dt, el)
                if prog_menu > 0 and len(hands) == 2:
                    mid_pt = 0.5 * (hands[0]["pts"][0] + hands[1]["pts"][0])
                    draw_progress_ring(out, mid_pt, 42, prog_menu, (0, 220, 255), "OPENING MENU...")
                if go_menu:
                    app_state = "MENU"

                # (b) 1 Thumbs Up (single hand visible) -> Launch Bubble Pop Game
                is_one_thumb_up = len(hands) == 1 and hands[0]["gesture"] == "THUMBS_UP"
                go_bub, prog_bub = timer_bubble.update(is_one_thumb_up, dt, el)
                if prog_bub > 0 and len(hands) == 1:
                    c = hands[0]["pts"][PALM].mean(axis=0)
                    draw_progress_ring(out, c, 44, prog_bub, (80, 255, 140), "LAUNCH BUBBLE POP...")
                if go_bub:
                    bubble_game.reset()
                    app_state = "GAME_BUBBLE"

                # (c) 1 Fist towards camera (single hand visible) -> Launch Star Catcher Game
                is_one_fist = len(hands) == 1 and hands[0]["gesture"] == "FIST"
                go_star, prog_star = timer_star.update(is_one_fist, dt, el)
                if prog_star > 0 and len(hands) == 1:
                    c = hands[0]["pts"][PALM].mean(axis=0)
                    draw_progress_ring(out, c, 44, prog_star, (255, 180, 60), "LAUNCH STAR CATCHER...")
                if go_star:
                    star_game.reset()
                    app_state = "GAME_STAR"

                # Top-right Two-Hand Cover Exit Button
                if exit_btn.update_and_draw(out, hands, dt, el):
                    break

                # Top-left readable HUD badges
                draw_badge(
                    out,
                    f"MODE: {MODE_NAMES[mode]}  |  Emotion: {expr_info[0].upper()} ({int(expr_info[1]*100)}%)",
                    (14, 30),
                    scale=0.52,
                    fg_color=(255, 255, 255),
                    border_color=(100, 180, 255),
                )
                draw_badge(
                    out,
                    f"{clap.status}  |  2 Thumbs-Down=Menu | 1 Thumb-Up=Bubble Game | 1 Fist=Star Game",
                    (14, 62),
                    scale=0.43,
                    fg_color=(180, 255, 180) if clap.armed else (200, 210, 255),
                )

            # =================================================================
            # STATE B: GESTURE REFERENCE MENU
            # =================================================================
            elif app_state == "MENU":
                if menu_screen.update_and_draw(out, hands, dt, el):
                    app_state = "CAMERA"

            # =================================================================
            # STATE C: GAME 1 - BUBBLE POP ARCADE
            # =================================================================
            elif app_state == "GAME_BUBBLE":
                if bubble_game.update_and_draw(out, hands, dt, el):
                    app_state = "CAMERA"

            # =================================================================
            # STATE D: GAME 2 - COSMIC STAR CATCHER
            # =================================================================
            elif app_state == "GAME_STAR":
                if star_game.update_and_draw(out, hands, dt, el):
                    app_state = "CAMERA"

            # Show global Peace-Sign Exit ring if active
            if peace_prog > 0 and len(hands) == 2:
                mid_pt = 0.5 * (hands[0]["pts"][0] + hands[1]["pts"][0])
                draw_progress_ring(out, mid_pt, 52, peace_prog, (80, 80, 255), "EXITING APP...")

            # White clap flash transition
            if flash > 0:
                alpha = flash * 0.42
                out = cv2.addWeighted(out, 1.0 - alpha, np.full_like(out, 255), alpha, 0)
                flash = max(0.0, flash - dt * 4.2)

            # Sync telemetry with external files via IPCStateBridge
            ipc_payload = {
                "timestamp": round(time.time(), 2),
                "app_state": app_state,
                "visual_mode": MODE_NAMES[mode],
                "emotion": expr_info[0],
                "emotion_confidence": expr_info[1],
                "hands": [{"label": hd["label"], "gesture": hd["gesture"], "fingers": hd["fingers"]} for hd in hands],
                "objects_detected": [{"id": tr["id"], "label": tr["label"], "score": round(tr["score"], 2)} for tr in tracks],
                "scene_labels": scene_labels,
                "scores": {"bubble_pop": bubble_game.score, "star_catcher": star_game.score},
            }
            ext_cmd = ipc.sync(el, ipc_payload)
            if ext_cmd:
                if ext_cmd.get("action") == "set_mode":
                    mode = int(ext_cmd.get("mode", 1)) % len(MODE_NAMES)
                elif ext_cmd.get("action") == "set_state":
                    app_state = ext_cmd.get("state", "CAMERA")
                elif ext_cmd.get("action") == "banner":
                    external_banner = str(ext_cmd.get("text", ""))
                    external_banner_until = el + float(ext_cmd.get("duration", 4.0))
                elif ext_cmd.get("action") == "quit":
                    break

            if external_banner and el < external_banner_until:
                draw_badge(out, f"EXTERNAL MSG: {external_banner}", (w // 2, int(h * 0.88)), scale=0.60, fg_color=(0, 255, 180), align="center")

            cv2.imshow(WIN_NAME, out)
            if cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        hand_lm.close()
        face_lm.close()
        for model in (obj_det, img_cls):
            if model is not None:
                model.close()
        cv2.destroyAllWindows()
        for _ in range(5):
            cv2.waitKey(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Webcam hand/face tracking with gesture-controlled effects and games.")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--models-dir", default="models", help="where MediaPipe models are stored/downloaded")
    parser.add_argument("--no-objects", action="store_true",
                        help="skip the object detector and scene classifier (faster on weak machines)")
    parser.add_argument("--mode", type=int, default=1, help=f"start visual mode 0-{len(MODE_NAMES) - 1}")
    args = parser.parse_args(argv)
    run(camera=args.camera, width=args.width, height=args.height, model_dir=args.models_dir,
        objects=not args.no_objects, start_mode=args.mode)


if __name__ == "__main__":
    main()
