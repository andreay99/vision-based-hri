"""Arm motion control: your right wrist moves the Panda's tool.

Keys (click the camera window first):
  C  calibrate neutral position      E (hold)  control is active
  N  next reach target               SPACE     stop (works from any window)
  R  reset after a stop              Q         quit
  G  play mode on/off: move up/down and sideways, fist grabs a block
"""
import argparse
import ctypes
import os
import sys
import threading
import time
from ctypes import wintypes

import cv2
import numpy as np

import arm as robot

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "pose_landmarker_full.task")
HAND_MODEL_PATH = os.path.join(HERE, "hand_landmarker.task")
LOG_PATH = os.path.join(HERE, "results", "reach_log.csv")

# Tuning: metres of tool travel per shoulder-width of wrist travel.
GAIN_FORWARD = 0.35          # hand up/down   -> tool forward/back
GAIN_SIDE = 0.40             # hand left/right -> tool left/right
MIN_VISIBILITY = 0.5
EDGE = 0.02                  # hand this close to the image edge counts as gone
GRACE = 0.25                 # s; shorter tracking blinks freeze but do not pause
GAIN_HEIGHT = 0.55           # play mode: hand up/down -> tool height
HAND_FRAMES = 3              # frames a fist / open hand must last to count
LOOP = 1.0 / 60              # control loop period, s

COUNTDOWN = 3.0              # s between pressing C and sampling
SAMPLES = 30                 # good frames averaged for the neutral position
MAX_JITTER = 0.08            # shoulder widths; more than this = not still

# MediaPipe Pose landmark numbers.
LEFT_SHOULDER, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX = 11, 12, 14, 16, 20


# --- camera data to robot target ------------------------------------------
def read_wrist(landmarks, width, height):
    """Right wrist relative to right shoulder, in shoulder widths.

    Returns None when it cannot be trusted (not visible or out of the frame).
    """
    if landmarks is None:
        return None
    for index in (LEFT_SHOULDER, RIGHT_SHOULDER, RIGHT_WRIST, RIGHT_INDEX):
        point = landmarks[index]
        # A fist hides the index finger, so only its position is checked.
        if index != RIGHT_INDEX and point.visibility < MIN_VISIBILITY:
            return None
        if not (EDGE <= point.x <= 1 - EDGE and EDGE <= point.y <= 1 - EDGE):
            return None

    def pixels(i):
        return np.array([landmarks[i].x * width, landmarks[i].y * height])

    shoulder_width = np.linalg.norm(pixels(LEFT_SHOULDER) - pixels(RIGHT_SHOULDER))
    if shoulder_width < 0.08 * width:    # too far away or turned sideways
        return None
    return (pixels(RIGHT_WRIST) - pixels(RIGHT_SHOULDER)) / shoulder_width


def wrist_to_target(wrist, neutral):
    """Unmirrored image: x grows toward your left, y grows downward."""
    left, down = wrist - neutral
    return robot.clamp_to_workspace(robot.HOME[0] - GAIN_FORWARD * down,
                                    robot.HOME[1] + GAIN_SIDE * left)


def wrist_to_height(wrist, neutral):
    """Play mode: sideways stays the same, hand up/down changes the height."""
    left, down = wrist - neutral
    return (robot.HOME[1] + GAIN_SIDE * left, robot.TOOL_Z - GAIN_HEIGHT * down)


def read_hand(points):
    """"closed", "open" or None (unsure) from the 21 hand landmarks."""
    def reach(i):
        return np.hypot(points[i].x - points[0].x, points[i].y - points[0].y)

    # A finger is curled when its tip is nearer the wrist than its middle joint.
    curled = sum(reach(tip) < reach(tip - 2) for tip in (8, 12, 16, 20))
    if curled >= 3:
        return "closed"
    return "open" if curled <= 1 else None


# --- hold-to-enable --------------------------------------------------------
class HoldToEnable:
    """Active only while the key is held, and only after a fresh press."""

    def __init__(self):
        self.active = False
        self.was_down = False

    def update(self, key_down, allowed):
        pressed = key_down and not self.was_down
        self.was_down = key_down
        if not (key_down and allowed):
            self.active = False      # released, tracking lost or stopped
        elif pressed:
            self.active = True
        return self.active

    def cancel(self):
        """Drop control; the key has to be released and pressed again."""
        self.active = False


class Keyboard:
    """Real key state from Windows (OpenCV cannot tell when a key is released)."""

    CODES = {"enable": 0x45, "stop": 0x20, "calibrate": 0x43,
             "next": 0x4E, "reset": 0x52, "quit": 0x51,
             "play": 0x47}                          # E SPACE C N R Q G

    def __init__(self):
        self.user32 = ctypes.WinDLL("user32")
        self.user32.GetAsyncKeyState.restype = ctypes.c_short
        self.user32.GetForegroundWindow.restype = wintypes.HWND
        self.user32.GetWindowThreadProcessId.argtypes = [
            wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self.previous = {}
        # Forget any SPACE pressed before the program started.
        self.user32.GetAsyncKeyState(self.CODES["stop"])

    def focused(self):
        """True when the camera or simulator window is in front."""
        owner = wintypes.DWORD()
        window = self.user32.GetForegroundWindow()
        self.user32.GetWindowThreadProcessId(window, ctypes.byref(owner))
        return owner.value == os.getpid()

    def poll(self):
        """"enable" is True while held; the others are True once per press."""
        focused = self.focused()
        keys = {}
        for name, code in self.CODES.items():
            state = self.user32.GetAsyncKeyState(code)
            down = bool(state & 0x8000)
            if name == "stop":                      # never ignore a stop
                keys[name] = down or bool(state & 1)
                continue
            down = down and focused
            if name == "enable":
                keys[name] = down
            else:
                keys[name] = down and not self.previous.get(name, False)
                self.previous[name] = down
        keys["focused"] = focused
        return keys


# --- session logic (no camera needed, so it can be tested) -----------------
class Session:
    def __init__(self, arm, log_path=LOG_PATH, participant="test", run=1,
                 mode="arm_motion"):
        self.arm = arm
        self.log_path, self.participant = log_path, participant
        self.run, self.mode = run, mode
        self.gate = HoldToEnable()
        self.neutral = None
        self.calibration = None      # (start time, samples) while calibrating
        self.stopped = False
        self.homing = False
        self.trial = None
        self.number = 0              # targets finished or started in this run
        self.had_tracking = False
        self.last_seen = None        # when the wrist was last tracked
        self.play = False            # block-grabbing mode
        self.hand = (None, 0)        # latest hand shape and frames it lasted
        self.message = "Press C to calibrate"

    def step(self, now, dt, wrist, keys, hand=None, fresh=True):
        """fresh: wrist and hand come from a new camera frame."""
        if keys.get("stop") and not self.stopped:
            self.stopped = True
            self.homing = False
            self.calibration = None
            self._finish("stopped")
            self.message = "STOPPED - press R to reset"
        if keys.get("reset") and self.stopped:
            self.stopped = False
            self.message = "Ready - hold E" if self.neutral is not None else "Press C to calibrate"
        if not self.stopped:
            if keys.get("calibrate") and self.trial is None:
                self.calibration = (now, [])
                self.homing = False
                self.gate.cancel()
            if keys.get("next"):
                self._next_target()
            if keys.get("play"):
                self._toggle_play()

        self._calibrate(now, wrist if fresh else None)
        if wrist is not None:
            self.last_seen = now
        # A very short blink freezes the arm but keeps control enabled.
        blink = (wrist is None and self.last_seen is not None
                 and now - self.last_seen < GRACE)
        tracking = wrist is not None or blink
        allowed = (tracking and self.neutral is not None and not self.stopped
                   and self.calibration is None and not self.homing)
        was_active = self.gate.active
        active = self.gate.update(bool(keys.get("enable")), allowed)

        if was_active and not tracking:
            self.message = "TRACKING LOST - release E and press again"

        if self.homing:
            self.arm.set_target(*robot.HOME)
            home = (*robot.HOME, robot.TOOL_Z)
            if np.linalg.norm(np.subtract(self.arm.tool_position(), home)) < 0.01:
                self.homing = False
                self.arm.hold()
                self.gate.cancel()
                if self.trial is not None:
                    self._show_trial()
                else:
                    self.message = "Ready - hold E to move"
        elif active and not blink:
            if not was_active:
                self.message = "ACTIVE"
            if self.play:
                side, height = wrist_to_height(wrist, self.neutral)
                self.arm.set_target(self.arm.block_position()[0], side, height)
                self._grab(hand if fresh else None)
            else:
                self.arm.set_target(*wrist_to_target(wrist, self.neutral))
        else:
            self.arm.hold()
            if was_active and tracking and not self.stopped:
                self.message = "Paused - hold E to move"
        self.arm.update(dt)

        if self.trial is not None and not self.homing:
            if active:
                self.trial.start(now)
                if not was_active:
                    self.trial.enable_presses += 1
            if self.trial.started is not None and not tracking:
                if self.had_tracking:
                    self.trial.tracking_losses += 1
                self.trial.lost_time += dt
            result = self.trial.update(self.arm.tool_position(), now)
            if result:
                self._finish(result)
        self.had_tracking = tracking

    def close(self):
        self._finish("aborted")

    # --- helpers -----------------------------------------------------
    def _calibrate(self, now, wrist):
        if self.calibration is None:
            return
        start, samples = self.calibration
        waited = now - start
        if waited < COUNTDOWN:
            self.message = f"Hold your hand at neutral... {COUNTDOWN - waited:.0f}"
            return
        if wrist is not None:
            samples.append(wrist)
        self.message = f"Calibrating {len(samples)}/{SAMPLES}"
        if len(samples) >= SAMPLES:
            self.calibration = None
            if np.std(samples, axis=0).max() > MAX_JITTER:
                self.message = "You moved - press C and hold still"
            else:
                self.neutral = np.median(samples, axis=0)
                self.message = "Calibrated - hold E to move"
        elif waited > COUNTDOWN + 10:
            self.calibration = None
            self.message = "Cannot see your arm - adjust and press C"

    def _grab(self, hand):
        if hand is None:
            return
        shape, count = self.hand
        self.hand = (hand, count + 1 if hand == shape else 1)
        if self.hand[1] < HAND_FRAMES:
            return
        if hand == "closed":
            self.arm.close_gripper()
            self.message = "HOLDING BLOCK" if self.arm.grip is not None else "Fist - not on the block"
        else:
            self.arm.open_gripper()
            self.message = "ACTIVE"

    def _toggle_play(self):
        if self.trial is not None or self.calibration or self.neutral is None:
            return
        self.play = not self.play
        self.gate.cancel()
        self.hand = (None, 0)
        if self.play:
            self.arm.add_block()
            self.message = "PLAY: hold E, lower to the block, make a fist"
        else:
            self.arm.remove_block()
            self.homing = True
            self.message = "Returning home..."

    def _next_target(self):
        if self.play:
            self.message = "Press G to leave play mode first"
            return
        if self.neutral is None or self.trial is not None or self.calibration:
            return
        if self.number >= len(robot.TARGETS):
            self.number = 0
            self.run += 1
        self.number += 1
        self.trial = robot.ReachTrial(robot.TARGETS[self.number - 1])
        self.homing = True
        self.gate.cancel()
        self.arm.show_target(None)
        self.message = "Returning home..."

    def _show_trial(self):
        self.arm.show_target(self.trial.target)
        self.message = f"Target {self.number}/{len(robot.TARGETS)} - hold E (clock starts then)"

    def _finish(self, result):
        if self.trial is None:
            return
        trial, self.trial = self.trial, None
        # A target that never started has nothing to measure.
        if trial.started is not None:
            robot.log_trial(self.log_path, trial, result, self.mode,
                            self.participant, self.run, self.number)
            text = {"success": f"REACHED in {trial.elapsed:.1f} s",
                    "timeout": "TIME OUT (logged as failure)"}.get(result, result.upper())
            self.message = f"{text} - press N for next"
        else:
            self.number -= 1
        self.homing = False
        self.gate.cancel()
        self.arm.hold()
        self.arm.show_target(None)


# --- drawing ---------------------------------------------------------------
def draw(frame, landmarks, session, tracking, focused):
    height, width = frame.shape[:2]
    view = cv2.flip(frame, 1)    # mirror, so it behaves like a mirror to you

    if landmarks is not None:
        points = [(int((1 - landmarks[i].x) * width), int(landmarks[i].y * height))
                  for i in (LEFT_SHOULDER, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)]
        for a, b in zip(points, points[1:]):
            cv2.line(view, a, b, (255, 200, 0), 2)
        cv2.circle(view, points[-1], 9, (0, 255, 0) if tracking else (0, 0, 255), -1)

    def text(line, row, color=(255, 255, 255), scale=0.6):
        # A black box behind the words keeps them readable on any background.
        (wide, tall), below = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.rectangle(view, (6, row - tall - 5), (14 + wide, row + below + 2),
                      (0, 0, 0), -1)
        cv2.putText(view, line, (10, row), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, 1, cv2.LINE_AA)

    state = (0, 255, 0) if session.gate.active else (0, 220, 255)
    text(session.message, 30, state, 0.7)
    text("Tracking OK" if tracking else "Hand / shoulders NOT visible", 58,
         (0, 255, 0) if tracking else (0, 0, 255))
    if not focused:
        text("Click this window so the keys work", 86, (0, 0, 255))
    trial = session.trial
    if trial is not None and not session.homing:
        left = robot.TIME_LIMIT - (trial.elapsed if trial.started is not None else 0)
        text(f"Time left {left:4.1f} s   distance {trial.error * 100:4.1f} cm", 114)
    text("C calibrate | hold E | N target | G play | SPACE stop | R reset | Q quit",
         height - 12, scale=0.45)
    if session.play:
        text(f"PLAY MODE   hand seen as: {session.hand[0] or '?'}", 114)

    if session.play:                              # front view: up = higher
        draw_front_map(view, session.arm)
        return view

    # Top-down map: up = forward, left = robot's left.
    scale = 500                                   # pixels per metre
    map_w = int((robot.Y_LIMITS[1] - robot.Y_LIMITS[0]) * scale)
    map_h = int((robot.X_LIMITS[1] - robot.X_LIMITS[0]) * scale)
    x0, y0 = width - map_w - 10, 130              # below the status text

    def on_map(x, y):
        return (int(x0 + (robot.Y_LIMITS[1] - y) * scale),
                int(y0 + (robot.X_LIMITS[1] - x) * scale))

    cv2.rectangle(view, (x0, y0), (x0 + map_w, y0 + map_h), (40, 40, 40), -1)
    cv2.rectangle(view, (x0, y0), (x0 + map_w, y0 + map_h), (255, 255, 255), 1)
    if trial is not None and not session.homing:
        cv2.circle(view, on_map(*trial.target), int(robot.REACH_RADIUS * scale),
                   (0, 200, 0), -1 if trial.inside_since else 2)
    cv2.circle(view, on_map(*session.arm.tool_position()[:2]), 5, (0, 220, 255), -1)
    return view


def draw_front_map(view, arm):
    scale = 400
    map_w = int((robot.Y_LIMITS[1] - robot.Y_LIMITS[0]) * scale)
    map_h = int(robot.Z_LIMITS[1] * scale)
    x0, y0 = view.shape[1] - map_w - 10, 130

    def on_map(position):
        return (int(x0 + (robot.Y_LIMITS[1] - position[1]) * scale),
                int(y0 + map_h - position[2] * scale))

    cv2.rectangle(view, (x0, y0), (x0 + map_w, y0 + map_h), (40, 40, 40), -1)
    cv2.rectangle(view, (x0, y0), (x0 + map_w, y0 + map_h), (255, 255, 255), 1)
    x, y = on_map(arm.block_position())
    half = int(robot.BLOCK_HALF * scale)
    cv2.rectangle(view, (x - half, y - half), (x + half, y + half), (0, 200, 0), -1)
    cv2.circle(view, on_map(arm.tool_position()), 6, (0, 220, 255), -1)


class Tracker(threading.Thread):
    """Reads the camera and finds the arm in the background, so the robot
    keeps moving smoothly between camera frames."""

    def __init__(self, camera):
        super().__init__(daemon=True)
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp, self.camera = mp, camera

        # model_asset_buffer avoids MediaPipe path problems on Windows.
        def base(path):
            with open(path, "rb") as f:
                return BaseOptions(model_asset_buffer=f.read())

        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=base(MODEL_PATH), running_mode=vision.RunningMode.VIDEO,
            num_poses=1))
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=base(HAND_MODEL_PATH), running_mode=vision.RunningMode.VIDEO,
            num_hands=2))
        self.want_hand = False       # only needed in play mode
        self.running = True
        self.failed = False
        self.lock = threading.Lock()
        # frame number, image, pose landmarks, wrist, hand shape, time
        self.result = (0, None, None, None, None, 0.0)

    def latest(self):
        with self.lock:
            return self.result

    def run(self):
        start = time.monotonic()
        timestamp, number, missed = -1, 0, 0
        while self.running:
            ok, frame = self.camera.read()
            if not ok:
                missed += 1
                if missed > 60:
                    self.failed = True
                    return
                time.sleep(0.02)
                continue
            missed = 0
            image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                  data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            timestamp = max(timestamp + 1, int((time.monotonic() - start) * 1000))
            found = self.pose.detect_for_video(image, timestamp)
            landmarks = wrist = hand = None
            if found.pose_landmarks:
                landmarks = found.pose_landmarks[0]
                wrist = read_wrist(landmarks, frame.shape[1], frame.shape[0])
            if wrist is not None and self.want_hand:
                hand = self._right_hand(image, timestamp, landmarks[RIGHT_WRIST])
            number += 1
            with self.lock:
                self.result = (number, frame, landmarks, wrist, hand, time.monotonic())

    def _right_hand(self, image, timestamp, wrist):
        """Shape of the hand attached to the right wrist (ignores the left)."""
        found = self.hands.detect_for_video(image, timestamp).hand_landmarks
        if not found:
            return None
        def gap(points):
            return np.hypot(points[0].x - wrist.x, points[0].y - wrist.y)
        nearest = min(found, key=gap)
        return read_hand(nearest) if gap(nearest) < 0.15 else None

    def close(self):
        self.running = False
        if self.is_alive():
            self.join(timeout=2)
        self.pose.close()
        self.hands.close()


def main():
    parser = argparse.ArgumentParser(description="Wrist control of a Panda arm")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--participant", default="test")
    parser.add_argument("--run", type=int, default=1)
    args = parser.parse_args()

    if sys.platform != "win32":
        sys.exit("The hold-to-enable key is written for Windows.")
    for path in (MODEL_PATH, HAND_MODEL_PATH):
        if not os.path.exists(path):
            sys.exit(f"Missing model file: {path} (see README.md)")

    camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not camera.isOpened():
        sys.exit(f"Cannot open camera {args.camera}. Close other apps or try --camera 1.")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    tracker = Tracker(camera)
    panda = robot.PandaArm(gui=True)
    session = Session(panda, participant=args.participant, run=args.run)
    keyboard = Keyboard()
    window = "Arm motion control"
    cv2.namedWindow(window)
    cv2.moveWindow(window, 0, 0)
    blank = np.zeros((480, 640, 3), np.uint8)

    tracker.start()
    last = time.monotonic()
    shown = -1
    try:
        while not tracker.failed:
            now = time.monotonic()
            dt, last = now - last, now
            number, frame, landmarks, wrist, hand, stamp = tracker.latest()
            if now - stamp > 0.5:            # camera stalled: treat as lost
                wrist = hand = None
            keys = keyboard.poll()
            if keys["quit"]:
                break
            fresh = number != shown
            session.step(now, dt, wrist, keys, hand, fresh)
            tracker.want_hand = session.play
            if fresh:
                shown = number
                cv2.imshow(window, draw(blank if frame is None else frame, landmarks,
                                        session, wrist is not None, keys["focused"]))
            cv2.waitKey(1)
            if shown > 0 and cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            time.sleep(max(0.0, LOOP - (time.monotonic() - now)))
        if tracker.failed:
            print("Camera stopped sending frames.")
    finally:
        session.close()
        tracker.close()
        camera.release()
        cv2.destroyAllWindows()
        panda.close()


if __name__ == "__main__":
    main()
