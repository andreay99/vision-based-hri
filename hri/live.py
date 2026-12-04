"""Local webcam app and study collector. No images are saved unless --record is specified."""

import os, time, threading, csv
from pathlib import Path
from collections import deque, Counter
import cv2, numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame as pg
from .core import *
from .vision import Tracker
from .display import dashboard, txt
from .robot import Panda
from .replay import Movie
from .study import participant, order, schedule, prompts, append
from .io import readcsv


class Capture:
    def __init__(self, source):
        self.file = isinstance(source, str) and not source.isdigit()
        self.cap = cv2.VideoCapture(str(source) if self.file else int(source))
        if not self.cap.isOpened():
            raise RuntimeError(
                "Cannot open camera or clip. Allow Camera access, close other camera apps, or try --camera 1."
            )
        if not self.file:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.done = False
        self.eof = False
        self.item = None
        self.seq = 0
        self.mutex = threading.Lock()
        self.thread = threading.Thread(target=self.worker, daemon=True)
        self.thread.start()

    def worker(self):
        nxt = time.monotonic()
        while not self.done:
            ok, frame = self.cap.read()
            stamp = time.monotonic()
            if not ok:
                if self.file:
                    self.eof = True
                    break
                time.sleep(0.015)
                continue
            with self.mutex:
                self.seq += 1
                self.item = (self.seq, stamp, frame)
            if self.file:
                nxt += 1 / max(1, self.fps)
                time.sleep(max(0, nxt - time.monotonic()))

    def latest(self):
        with self.mutex:
            return self.item

    def close(self):
        self.done = True
        self.thread.join(timeout=1)
        self.cap.release()


def run(args):
    pid = args.participant
    if pid:
        participant(pid)
    if args.protocol != "practice" and not pid:
        raise ValueError(
            "Use --participant P01 or a similar anonymous ID for study modes."
        )
    if args.protocol != "practice" and args.source:
        raise ValueError(
            "Study records require a real webcam. Use --protocol practice for video files."
        )
    mode = "gesture" if args.protocol == "labels" else args.mode
    base = Path(args.out) / (pid or "practice")
    base.mkdir(parents=True, exist_ok=True)
    pending = []
    completed = 0
    if args.protocol == "reach":
        old = readcsv(base / "reaches.csv") if (base / "reaches.csv").exists() else []
        seen = {(int(r["repeat"]), int(r["target"])) for r in old if r["mode"] == mode}
        pending = [z for z in schedule(pid) if z not in seen]
    elif args.protocol == "labels":
        old = readcsv(base / "gestures.csv") if (base / "gestures.csv").exists() else []
        seen = {int(r["attempt"]) for r in old}
        pending = [(i + 1, k) for i, k in enumerate(prompts(pid)) if i + 1 not in seen]
    if args.protocol != "practice" and not pending:
        print("This block is already complete.")
        return
    pg.display.init()
    screen = pg.display.set_mode((960, 650))
    pg.display.set_caption("Team 1 | Gesture and motion control")
    clock = pg.time.Clock()
    cap = None
    track = None
    bot = None
    movie = None
    log = None
    stamp0 = time.monotonic()
    last_t = stamp0
    serial = -1
    obs = None
    frame = np.zeros((360, 640, 3), np.uint8)
    active = None
    reach = None
    goal = None
    start = 0.0
    unintended = 0
    lost = 0
    valid_prev = False
    seen_hand = False
    trial_pred = None
    candidate = "UNKNOWN"
    streak = 0
    last_sample = None
    ctl = Controller()
    trail = deque(maxlen=600)
    tag = "LOCAL WEBCAM" if not args.source else "FILE INPUT / interactive practice"
    message = "N: start the next trial"

    def finish(status, now):
        nonlocal active, reach, goal, message, completed
        if active is None:
            return
        if args.protocol == "reach":
            rep, j = active
            append(
                base / "reaches.csv",
                dict(
                    pid=pid,
                    mode=mode,
                    repeat=rep,
                    target=j,
                    status=status,
                    seconds=round(now - start, 4),
                    error_mm=round(1000 * dist(bot.pos(), goal), 4),
                    unintended=unintended,
                    losses=lost,
                ),
            )
        else:
            i, prompt = active
            obslabel = (
                "ABORTED"
                if status == "aborted"
                else (trial_pred or ("UNKNOWN" if seen_hand else "NO_HAND"))
            )
            append(
                base / "gestures.csv",
                dict(
                    pid=pid,
                    attempt=i,
                    expected=prompt,
                    observed=obslabel,
                    seconds=round(now - start, 4),
                ),
            )
        completed += 1
        message = f"Last trial: {status}."
        active = None
        goal = None
        reach = None
        bot.target(None)

    try:
        bot = Panda()
        track = Tracker(mode)
        cap = Capture(args.source or args.camera)
        suffix = str(time.time_ns())
        log = (base / f"{mode}_{suffix}_frames.csv").open(
            "x", newline="", encoding="utf-8"
        )
        w = csv.writer(log)
        w.writerow(
            [
                "pid",
                "protocol",
                "mode",
                "t",
                "new_frame",
                "valid",
                "raw",
                "stable",
                "enabled",
                "status",
                "x",
                "y",
                "z",
                "aperture_mm",
                "trial_active",
                "trial_id",
                "processing_ms",
            ]
        )
        if args.record:
            movie = Movie(
                args.record, 20
            )  # fixed frame-rate preview; wall-clock timing is in CSV
        running = True
        while running:
            clock.tick(30)
            now = time.monotonic()
            keys = pg.key.get_pressed()
            enabled = bool((keys[pg.K_e] or keys[pg.K_SPACE]) and pg.key.get_focused())
            for e in pg.event.get():
                if e.type == pg.QUIT:
                    running = False
                if e.type != pg.KEYDOWN:
                    continue
                if e.key in (pg.K_q, pg.K_ESCAPE):
                    running = False
                if e.key == pg.K_s:
                    ctl.stop()
                if e.key == pg.K_r:
                    ctl.reset_stop(enabled)
                if e.key == pg.K_c and mode == "motion" and not enabled and not active:
                    track.pose.reset()
                    ctl.lock = True
                    obs = None
                if e.key in (pg.K_g, pg.K_m) and args.protocol == "practice":
                    new = "gesture" if e.key == pg.K_g else "motion"
                    if mode != new:
                        mode = new
                        track.close()
                        track = Tracker(mode)
                        obs = None
                        ctl.lock = True
                if e.key == pg.K_u and active and args.protocol == "reach":
                    unintended += 1
                if (
                    e.key == pg.K_n
                    and active is None
                    and pending
                    and not enabled
                    and not ctl.stopped
                ):
                    active = pending.pop(0)
                    start = time.monotonic()
                    unintended = lost = 0
                    valid_prev = False
                    seen_hand = False
                    trial_pred = None
                    candidate = "UNKNOWN"
                    streak = 0
                    if args.protocol == "reach":
                        bot.reset()
                        ctl = Controller()
                        goal = TARGETS[active[1] - 1]
                        bot.target(goal)
                        reach = Reach(goal)
                        trail.clear()
            if not running:
                break
            latest = cap.latest()
            new_frame = bool(latest and serial != latest[0])
            if new_frame:
                serial, ts, frame = latest
                obs = track.frame(frame, ts, mirror=not args.no_mirror)
                last_sample = ts
            now = time.monotonic()
            dt = max(0.0, now - last_t)
            last_t = now
            smp = obs.sample if obs else Input(mode, now, False)
            ctl.update(smp, now, dt, enabled and args.protocol != "labels")
            pos = bot.move(ctl.ref, ctl.opening, dt)
            submitted = bot.command_time
            delay = round((submitted - last_sample) * 1000, 4) if new_frame else ""
            valid = bool(obs and obs.sample.valid and now - obs.sample.time <= TTL)
            tray = active
            if active:
                if valid_prev and not valid:
                    lost += 1
                valid_prev = valid
                if args.protocol == "reach":
                    eligible = valid and enabled and not ctl.lock and not ctl.stopped
                    # No dwell credit for time before trial start or for long unobserved gaps.
                    step = min(dt, now - start) if reach.elapsed == 0 else dt
                    reach.step(pos, step, eligible and step <= 0.15)
                    if reach.done or now - start >= TIMEOUT:
                        finish(reach.done or "timeout", now)
                elif new_frame and obs:
                    seen_hand = seen_hand or bool(obs.points)
                    raw = obs.raw if valid else "UNKNOWN"
                    streak = streak + 1 if raw == candidate else 1
                    candidate = raw
                    if raw in LABELS and streak >= 3 and trial_pred is None:
                        trial_pred = raw
                if args.protocol == "labels" and active and now - start >= 2.0:
                    finish("scored", now)
            trail.append(pos)
            w.writerow(
                [
                    pid or "",
                    args.protocol,
                    mode,
                    round(now - stamp0, 5),
                    int(new_frame),
                    int(valid),
                    obs.raw if obs else "",
                    smp.label,
                    int(enabled),
                    ctl.status,
                    *pos,
                    bot.aperture() * 1000,
                    int(tray is not None),
                    str(tray or ""),
                    delay,
                ]
            )
            if active:
                detail = (
                    f"Goal T{active[1]} | {now - start:4.1f} s | U: mark unintended action"
                    if args.protocol == "reach"
                    else f"Show {active[1]} | {max(0, 2 - (now - start)):.1f} s"
                )
            elif pending:
                detail = (
                    f"Next: T{pending[0][1]}"
                    if args.protocol == "reach"
                    else f"Next: {pending[0][1]}"
                ) + " | release E or Space; press N when ready"
            elif args.protocol != "practice":
                detail = "Block complete. Press Q to save and exit."
            elif mode == "motion" and (not obs or not obs.calibrated):
                detail = "Calibration: face camera, keep shoulders and right wrist visible, hold still."
            else:
                detail = "E or Space: hold to enable  |  G/M: gesture/motion  |  C: recalibrate  |  Q: exit"
            board = dashboard(
                frame,
                obs,
                bot,
                ctl,
                goal,
                trail,
                tag + "  /  " + mode.upper(),
                detail,
                mirror=not args.no_mirror,
            )
            if movie:
                movie.write(board)
            rgb = cv2.cvtColor(board, cv2.COLOR_BGR2RGB)
            screen.blit(pg.surfarray.make_surface(rgb.swapaxes(0, 1)), (0, 0))
            strip = np.full((50, 960, 3), (42, 34, 26), np.uint8)
            txt(
                strip,
                "E or Space: hold to move   |   S: stop   |   R: reset with E or Space released   |   Q: save and exit",
                17,
                31,
                0.52,
            )
            screen.blit(
                pg.surfarray.make_surface(
                    cv2.cvtColor(strip, cv2.COLOR_BGR2RGB).swapaxes(0, 1)
                ),
                (0, 600),
            )
            pg.display.flip()
            if cap.eof and not new_frame:
                break
            if args.limit and now - stamp0 >= args.limit:
                break
            if (
                active is None
                and completed
                and not pending
                and args.protocol != "practice"
            ):
                log.flush()
        if active:
            finish("aborted", time.monotonic())
    finally:
        if log:
            log.close()
        if movie:
            movie.close()
        if cap:
            cap.close()
        if track:
            track.close()
        if bot:
            bot.close()
        pg.display.quit()
    print("Logs:", base)
