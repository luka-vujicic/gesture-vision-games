"""
Interactive overlays and hand-controlled mini-games:
  1. Gesture Reference Menu (Triggered by holding 2 THUMBS DOWN)
  2. Game 1: Bubble Pop Arcade (Triggered by holding 1 THUMBS UP)
  3. Game 2: Cosmic Star Catcher (Triggered by holding 1 FIST towards camera)
All three screens include a DualHandButton at the top center that returns to
the camera view when covered with BOTH hands.
"""

import math
import random
import cv2
import numpy as np
from .ui import TIPS, PALM, draw_badge, DualHandButton


# =============================================================================
# 1. FULL GESTURE REFERENCE MENU (OPENED VIA 2 THUMBS DOWN)
# =============================================================================
class GestureMenuOverlay:
    """
    Displays a structured translucent control panel explaining every hand gesture,
    clap visual mode, and exit control. Includes the two-hand cover BACK button.
    """
    def __init__(self):
        self.back_btn = DualHandButton(
            rel_box=(0.28, 0.03, 0.72, 0.13),
            label="COVER WITH BOTH HANDS: CLOSE MENU",
            color=(0, 220, 255),
            hold_time=0.80,
        )

    def update_and_draw(self, img, hands, dt, now):
        h, w = img.shape[:2]

        # Dim background frame
        overlay = np.full_like(img, (14, 16, 24), dtype=np.uint8)
        cv2.addWeighted(overlay, 0.82, img, 0.18, 0, img)

        # Draw hand cursors so the user can see their hands moving to the Back button
        for hd in hands:
            c = hd["pts"][PALM].mean(axis=0).astype(int)
            cv2.circle(img, (c[0], c[1]), 18, (0, 255, 200), 2, cv2.LINE_AA)

        go_back = self.back_btn.update_and_draw(img, hands, dt, now)

        # Draw Menu Cards
        draw_badge(img, "GESTURE & MODE REFERENCE GUIDE", (w // 2, int(h * 0.20)), scale=0.72, fg_color=(0, 255, 220), align="center")

        left_items = [
            ("CLAP / TOUCH HANDS", "Cycles through 6 Visual Modes (Borders, Strings, Shards, Trails, Objects, Edges)"),
            ("2 THUMBS DOWN (Hold 0.9s)", "Opens this Gesture Reference Menu from anywhere"),
            ("1 THUMBS UP (Hold 1.0s)", "Launches Game 1: BUBBLE POP ARCADE (pop bubbles with fingertips)"),
            ("1 FIST AT CAMERA (Hold 1.0s)", "Launches Game 2: COSMIC STAR CATCHER (steer plasma shield)"),
            ("BOTH HANDS ON [BACK / EXIT]", "Covers top button with 2 hands to exit games/menus or quit app"),
            ("2 PEACE SIGNS 'V' (Hold 1.2s)", "Hands-free anywhere quick EXIT (or press 'Q' / 'ESC')"),
        ]

        y_cursor = int(h * 0.28)
        for cmd, desc in left_items:
            draw_badge(img, cmd, (int(w * 0.08), y_cursor), scale=0.52, fg_color=(80, 230, 255), border_color=(60, 140, 180))
            draw_badge(img, desc, (int(w * 0.36), y_cursor), scale=0.48, fg_color=(235, 235, 235))
            y_cursor += int(h * 0.095)

        draw_badge(
            img,
            "RECOGNIZED POSES: OPEN_PALM | FIST | THUMBS_UP | THUMBS_DOWN | PEACE | ROCK_ON | OK_SIGN | POINTING | CALL_ME",
            (w // 2, int(h * 0.91)),
            scale=0.46,
            fg_color=(180, 255, 180),
            align="center",
        )
        return go_back


# =============================================================================
# 2. GAME 1: BUBBLE POP ARCADE (LAUNCHED VIA 1 THUMBS UP)
# =============================================================================
class BubblePopGame:
    """
    Hand-controlled arcade game: colorful bubbles float upward with sinusoidal
    drift. Touch bubbles with any fingertip to pop them and build combo multipliers.
    Cover the top button with both hands to return to the camera mode.
    """
    def __init__(self):
        self.back_btn = DualHandButton(
            rel_box=(0.30, 0.02, 0.70, 0.12),
            label="COVER WITH BOTH HANDS: BACK TO CAMERA",
            color=(255, 180, 60),
            hold_time=0.85,
        )
        self.reset()

    def reset(self):
        self.bubbles = []
        self.pop_fx = []  # [x, y, radius, alpha, color]
        self.score = 0
        self.combo = 1
        self.last_pop_t = -10.0
        self.spawn_timer = 0.0

    def update_and_draw(self, img, hands, dt, now):
        h, w = img.shape[:2]

        # Spawn new bubbles periodically
        self.spawn_timer -= dt
        if self.spawn_timer <= 0.0 and len(self.bubbles) < 16:
            self.spawn_timer = random.uniform(0.32, 0.65)
            r = random.randint(24, 46)
            x = random.uniform(r + 30, w - r - 30)
            hue = random.randint(0, 179)
            bgr = cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
            col = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
            self.bubbles.append({
                "x": x,
                "y": float(h + r),
                "r": r,
                "vy": random.uniform(110.0, 210.0),
                "phase": random.uniform(0, 6.28),
                "color": col,
            })

        # Collect all active fingertip positions
        tip_pts = []
        for hd in hands:
            for t_idx in TIPS.values():
                pt = hd["pts"][t_idx]
                tip_pts.append(pt)
                cv2.circle(img, (int(pt[0]), int(pt[1])), 10, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, (int(pt[0]), int(pt[1])), 14, (255, 255, 255), 2, cv2.LINE_AA)

        # Update bubbles and check fingertip collisions
        remaining = []
        for b in self.bubbles:
            b["y"] -= b["vy"] * dt
            b["x"] += math.sin(now * 2.5 + b["phase"]) * 45.0 * dt
            if b["y"] < -b["r"]:
                self.combo = 1
                continue

            popped = False
            for tp in tip_pts:
                if math.hypot(tp[0] - b["x"], tp[1] - b["y"]) <= b["r"] + 12:
                    popped = True
                    break

            if popped:
                if now - self.last_pop_t < 1.2:
                    self.combo = min(8, self.combo + 1)
                else:
                    self.combo = 1
                self.last_pop_t = now
                self.score += 10 * self.combo
                self.pop_fx.append([b["x"], b["y"], float(b["r"]), 1.0, b["color"]])
            else:
                remaining.append(b)
                bx, by, br = int(b["x"]), int(b["y"]), int(b["r"])
                cv2.circle(img, (bx, by), br, b["color"], 3, cv2.LINE_AA)
                cv2.circle(img, (bx - br // 3, by - br // 3), max(3, br // 5), (255, 255, 255), -1, cv2.LINE_AA)
        self.bubbles = remaining

        # Render expanding ring burst effects
        fx_alive = []
        for fx in self.pop_fx:
            fx[2] += 140.0 * dt
            fx[3] -= 2.8 * dt
            if fx[3] > 0:
                fx_alive.append(fx)
                cv2.circle(img, (int(fx[0]), int(fx[1])), int(fx[2]), fx[4], 2, cv2.LINE_AA)
        self.pop_fx = fx_alive

        # Score HUD
        draw_badge(
            img,
            f"BUBBLE POP ARCADE   |   SCORE: {self.score}   |   COMBO: x{self.combo}",
            (20, int(h * 0.94)),
            scale=0.60,
            fg_color=(100, 255, 255),
            border_color=(100, 200, 255),
        )
        return self.back_btn.update_and_draw(img, hands, dt, now)


# =============================================================================
# 3. GAME 2: COSMIC STAR CATCHER (LAUNCHED VIA 1 FIST TOWARDS CAMERA)
# =============================================================================
class StarCatcherGame:
    """
    Move your hand (or both hands) horizontally to steer a glowing energy paddle
    at the bottom of the screen. Catch gold stars (+15) and cyan gems (+30),
    and dodge red hazards (-20). Cover the top button with both hands to go back.
    """
    def __init__(self):
        self.back_btn = DualHandButton(
            rel_box=(0.30, 0.02, 0.70, 0.12),
            label="COVER WITH BOTH HANDS: BACK TO CAMERA",
            color=(120, 255, 140),
            hold_time=0.85,
        )
        self.reset()

    def reset(self):
        self.items = []   # dict(x, y, vy, kind, r)
        self.score = 0
        self.paddle_x = 640.0
        self.spawn_timer = 0.0

    def update_and_draw(self, img, hands, dt, now):
        h, w = img.shape[:2]
        paddle_y = int(h * 0.84)
        paddle_w = 170

        # Steer paddle toward average X of detected hands
        if hands:
            target_x = float(np.mean([hd["pts"][PALM].mean(axis=0)[0] for hd in hands]))
            self.paddle_x = self.paddle_x * 0.35 + target_x * 0.65
        px = int(np.clip(self.paddle_x, paddle_w // 2 + 10, w - paddle_w // 2 - 10))

        # Draw glowing plasma paddle
        cv2.rectangle(img, (px - paddle_w // 2, paddle_y - 10), (px + paddle_w // 2, paddle_y + 10), (0, 255, 180), -1, cv2.LINE_AA)
        cv2.rectangle(img, (px - paddle_w // 2, paddle_y - 10), (px + paddle_w // 2, paddle_y + 10), (255, 255, 255), 2, cv2.LINE_AA)

        # Spawn falling stars and hazards
        self.spawn_timer -= dt
        if self.spawn_timer <= 0.0 and len(self.items) < 14:
            self.spawn_timer = random.uniform(0.30, 0.58)
            roll = random.random()
            kind = "hazard" if roll < 0.26 else ("gem" if roll > 0.82 else "star")
            self.items.append({
                "x": random.uniform(50, w - 50),
                "y": float(int(h * 0.15)),
                "vy": random.uniform(190.0, 320.0),
                "kind": kind,
                "r": 20 if kind != "gem" else 16,
            })

        alive = []
        for it in self.items:
            it["y"] += it["vy"] * dt
            ix, iy, ir = int(it["x"]), int(it["y"]), it["r"]

            # Check collision with paddle
            hit_paddle = (abs(ix - px) <= (paddle_w // 2 + ir)) and (abs(iy - paddle_y) <= (ir + 14))
            if hit_paddle:
                if it["kind"] == "star":
                    self.score += 15
                elif it["kind"] == "gem":
                    self.score += 30
                else:
                    self.score = max(0, self.score - 20)
                continue

            if iy > h + ir:
                continue

            alive.append(it)
            if it["kind"] == "star":
                cv2.circle(img, (ix, iy), ir, (0, 215, 255), -1, cv2.LINE_AA)
                cv2.circle(img, (ix, iy), ir + 3, (255, 255, 255), 2, cv2.LINE_AA)
            elif it["kind"] == "gem":
                pts = np.array([[ix, iy - ir], [ix + ir, iy], [ix, iy + ir], [ix - ir, iy]], np.int32)
                cv2.fillPoly(img, [pts], (255, 255, 0), cv2.LINE_AA)
            else:
                cv2.circle(img, (ix, iy), ir, (60, 60, 255), -1, cv2.LINE_AA)
                cv2.line(img, (ix - 9, iy - 9), (ix + 9, iy + 9), (255, 255, 255), 2, cv2.LINE_AA)
                cv2.line(img, (ix + 9, iy - 9), (ix - 9, iy + 9), (255, 255, 255), 2, cv2.LINE_AA)

        self.items = alive
        draw_badge(
            img,
            f"COSMIC STAR CATCHER   |   SCORE: {self.score}   |   Gold=+15  Cyan=+30  Red=-20",
            (20, int(h * 0.94)),
            scale=0.56,
            fg_color=(120, 255, 160),
            border_color=(80, 200, 120),
        )
        return self.back_btn.update_and_draw(img, hands, dt, now)
