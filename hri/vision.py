"""Real MediaPipe Tasks on RGB pixels. Both live and file inputs use this adapter."""

from dataclasses import dataclass
import cv2, numpy as np, mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from .core import classify, Stable, PoseMap, Input
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HAND_LINES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]
POSE_LINES = [
    (11, 12),
    (12, 14),
    (14, 16),
    (11, 13),
    (13, 15),
    (11, 23),
    (12, 24),
    (23, 24),
]


@dataclass
class Obs:
    sample: Input
    raw: str
    points: list
    calibrated: bool
    shape: tuple


from gesture_detection import classify_gesture, CommandFilter, GESTURE_TO_COMMAND

TEAM_LABELS = dict(open_hand="PALM", fist="FIST", v_sign="V", point_left="LEFT",
                   point_right="RIGHT", point_up="UP", point_down="DOWN", unknown="UNKNOWN")

class Tracker:
    def __init__(self, mode, image_mode=False):
        self.mode = mode
        self.team_filter = CommandFilter()
        self.pose = PoseMap()
        self.ms = -1
        self.image_mode = image_mode
        path = (
            ROOT
            / "models"
            / (
                "hand_landmarker.task"
                if mode == "gesture"
                else "pose_landmarker_lite.task"
            )
        )
        if not path.is_file():
            raise FileNotFoundError("Model is missing. Run: python run.py setup")
        base = python.BaseOptions(
            model_asset_path=str(path), delegate=python.BaseOptions.Delegate.CPU
        )
        running = vision.RunningMode.IMAGE if image_mode else vision.RunningMode.VIDEO
        if mode == "gesture":
            op = vision.HandLandmarkerOptions(
                base_options=base,
                running_mode=running,
                num_hands=1,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.model = vision.HandLandmarker.create_from_options(op)
        else:
            op = vision.PoseLandmarkerOptions(
                base_options=base,
                running_mode=running,
                num_poses=1,
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.model = vision.PoseLandmarker.create_from_options(op)

    def frame(self, bgr, t, mirror=False):
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)
        )
        self.ms = max(self.ms + 1, round(t * 1000))
        res = (
            self.model.detect(image)
            if self.image_mode
            else self.model.detect_for_video(image, self.ms)
        )
        groups = res.hand_landmarks if self.mode == "gesture" else res.pose_landmarks
        raw = "UNKNOWN"
        pts = []
        xy = None
        if groups:
            for p in groups[0]:
                pts.append(
                    (
                        1 - p.x if mirror else p.x,
                        p.y,
                        p.z,
                        min(
                            getattr(p, "visibility", 1)
                            if p.visibility is not None
                            else 1,
                            getattr(p, "presence", 1) if p.presence is not None else 1,
                        ),
                    )
                )
        if self.mode == "gesture":
            valid = bool(pts and res.hand_world_landmarks)
            label = "UNKNOWN"
            if valid:
                world = np.array([(j.x, j.y, j.z) for j in res.hand_world_landmarks[0]])
                pixels = np.array([(j[0]*w, j[1]*h) for j in pts])
                # Coordinates are already transformed into the displayed view.
                gesture = classify_gesture(world, pixels, mirrored=True)
                raw = TEAM_LABELS[gesture]
                command = self.team_filter.update(gesture)
                if command is not None and command == GESTURE_TO_COMMAND[gesture]:
                    label = raw
            else:
                self.team_filter.reset()
        else:
            xy = self.pose.put(pts, h / w)
            valid = xy is not None
            label = "MOTION" if valid else "UNKNOWN"
            raw = label
        return Obs(
            Input(self.mode, t, valid, label, xy),
            raw,
            pts,
            self.mode == "gesture" or self.pose.neutral is not None,
            (w, h),
        )

    def close(self):
        self.model.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def illustrative_frame(im, rotation=0):
    """Rotate in the image plane and enlarge low-resolution benchmark photos consistently."""
    if rotation in (90, -90, 180):
        im = cv2.rotate(
            im,
            {
                90: cv2.ROTATE_90_COUNTERCLOCKWISE,
                -90: cv2.ROTATE_90_CLOCKWISE,
                180: cv2.ROTATE_180,
            }[rotation],
        )
    im = cv2.resize(im, (320, 320), interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(im, 40, 40, 45, 45, cv2.BORDER_REPLICATE)
