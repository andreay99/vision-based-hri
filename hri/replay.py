"""Record the actual RGB -> MediaPipe -> control -> Bullet path. No labels injected in RGB runs."""

import time, json, shutil, subprocess, statistics
from pathlib import Path
from collections import Counter, deque
import cv2, numpy as np
from .core import *
from .io import ROOT, writecsv, dump
from .vision import Tracker, illustrative_frame
from .robot import Panda
from .display import dashboard


class Movie:
    """OpenCV writes frames; use broad-compatible H.264 if FFmpeg is available."""

    def __init__(self, path, fps, size=(960, 600)):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.tmp = self.path.with_name(self.path.stem + ".tmp.mp4")
        self.v = cv2.VideoWriter(
            str(self.tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, size
        )
        if not self.v.isOpened():
            raise RuntimeError("Cannot initialize MP4 writer")

    def write(self, arr):
        self.v.write(arr)

    def close(self):
        self.v.release()
        if shutil.which("ffmpeg"):
            c = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(self.tmp),
                    "-an",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(self.path),
                ]
            )
            if c.returncode == 0:
                self.tmp.unlink()
                return
        self.tmp.replace(self.path)


def source_frames(which):
    if which == "gesture":
        # The target is NOT supplied to the classifier or controller. Fixed exposures, predeclared in time.
        files = {
            "PALM": ("example_5.jpg", 0),
            "FIST": ("demo_fist.png", 0),
            "V": ("example_2.jpg", 0),
        }
        for k, rot in [("UP", 0), ("RIGHT", -90), ("LEFT", 90), ("DOWN", 180)]:
            files[k] = ("example_1.jpg", rot)
        sequence = [
            ("PALM", 18),
            ("RIGHT", 18),
            ("UP", 22),
            ("PALM", 22),
            ("LEFT", 16),
            ("DOWN", 18),
            ("FIST", 24),
            ("V", 24),
            ("PALM", 12),
        ]
        for gesture, n in sequence:
            path, rot = files[gesture]
            im = illustrative_frame(
                cv2.imread(str(ROOT / "media" / "digits" / path)), rot
            )
            for _ in range(n):
                yield im
    else:
        cap = cv2.VideoCapture(
            str(
                ROOT
                / "media"
                / ("hand_input.mp4" if which == "handclip" else "arm_input.mp4")
            )
        )
        if not cap.isOpened():
            raise RuntimeError("Cannot open the bundled replay clip")
        try:
            while True:
                ok, im = cap.read()
                if not ok:
                    break
                yield im
        finally:
            cap.release()


def record(which, out, video=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    trail = deque(maxlen=400)
    fps = 20
    dt = 1 / fps
    ctl = Controller()
    goal = TARGETS[5] if which == "gesture" else None
    reach = Reach(goal) if goal else None
    opening = []
    auto_on = False
    valid_last = False
    losses = 0
    times = []
    movie = Movie(out / (which + "_demo.mp4"), fps) if video else None
    try:
        with (
            Tracker("gesture" if which == "handclip" else which) as vision,
            Panda() as bot,
        ):
            bot.target(goal)
            for i, frame in enumerate(source_frames(which)):
                t = i * dt
                wall = time.monotonic()
                ob = vision.frame(frame, t)
                # A file-only operator script releases on invalid data and for one good frame after a loss.
                enabled = bool(auto_on and ob.sample.valid and i >= 6)
                ctl.update(ob.sample, t, dt, enabled)
                pos = bot.move(ctl.ref, ctl.opening, dt)
                measured = (bot.command_time - wall) * 1000
                valid = ob.sample.valid
                if valid_last and not valid:
                    losses += 1
                valid_last = valid
                auto_on = valid
                if reach:
                    reach.step(pos, dt, enabled and not ctl.lock and not ctl.stopped)
                aperture = bot.aperture() * 1000
                opening.append(aperture)
                trail.append(pos)
                rows.append(
                    dict(
                        frame=i,
                        video_t=round(t, 4),
                        valid=int(valid),
                        raw=ob.raw,
                        stable=ob.sample.label,
                        enabled=int(enabled),
                        interlock=int(ctl.lock),
                        status=ctl.status,
                        ref_x=ctl.ref[0],
                        ref_y=ctl.ref[1],
                        x=pos[0],
                        y=pos[1],
                        z=pos[2],
                        aperture_mm=aperture,
                        grip_events=ctl.events,
                        processing_ms=measured,
                        reach=reach.done or "" if reach else "",
                    )
                )
                times.append(measured)
                if movie:
                    tag = (
                        "GESTURES  /  prerecorded photo sequence  /  scripted enable"
                        if which == "gesture"
                        else "ARM MOTION  /  prerecorded exercise footage  /  scripted enable"
                    )
                    if which == "handclip":
                        tag = "GESTURES  /  prerecorded human hand video  /  scripted enable"
                    msg = (
                        (
                            "T6: "
                            + (
                                "reached and held for 0.5 s"
                                if reach.done == "success"
                                else "within 3 cm for 0.5 s"
                            )
                            + "  |  photos: Ankara dataset + J. de la Bruere-Terreault"
                        )
                        if reach
                        else "Right wrist relative to shoulder  |  Footage: CPT Matthew Holfinger / DVIDS"
                    )
                    if which == "handclip":
                        msg = "Recorded hand signal drives the arm  |  Google AI Edge sample footage"
                    movie.write(dashboard(frame, ob, bot, ctl, goal, trail, tag, msg))
            rejections = bot.rejections
    finally:
        if movie:
            movie.close()
    if not rows:
        raise RuntimeError("Input produced no frames")
    writecsv(out / (which + "_frames.csv"), rows)
    spans = [
        1000 * (max(r[k] for r in rows) - min(r[k] for r in rows))
        for k in ("x", "y", "z")
    ]
    res = dict(
        input="sequenced public photographs; directional photos rotated"
        if which == "gesture"
        else (
            "public recorded hand video; resized, no audio"
            if which == "handclip"
            else "public exercise recording; cropped 13-second excerpt"
        ),
        frames=len(rows),
        valid_frames=sum(r["valid"] for r in rows),
        stable_counts=dict(Counter(r["stable"] for r in rows)),
        tracking_loss_episodes=losses,
        median_ms=percentile(times, 0.5),
        p95_ms=percentile(times, 0.95),
        timing="wall-clock RGB conversion, inference, interpretation, IK and motor-command submission; excludes decoding, physics stepping, rendering, encoding, exposure and display",
        xyz_span_mm=spans,
        aperture_range_mm=[min(opening), max(opening)],
        grip_events=ctl.events,
        ik_rejections=rejections,
        reach=reach.done if reach else "free motion, no target",
        reach_time_s=reach.elapsed if reach and reach.done else None,
    )
    dump(out / (which + "_demo.json"), res)
    print(json.dumps(res, indent=2))
    return res
