"""Reproducible controlled trials and still-image tests. No user-study data here."""

import json, math, statistics, platform, sys, hashlib, importlib.metadata as md
from pathlib import Path
from collections import Counter
import cv2
from .core import *
from .vision import Tracker, illustrative_frame
from .robot import Panda
from .io import ROOT, writecsv, dump, readcsv


def env():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            k: md.version(k)
            for k in [
                "numpy",
                "mediapipe",
                "opencv-contrib-python",
                "pybullet",
                "pygame",
            ]
        },
    }


def goals_bench(out):
    rows = []
    trace = []
    dt = 1 / 30.0
    with Panda() as bot:
        for mode in ["gesture", "motion"]:
            for rep in (1, 2):
                for j, goal in enumerate(TARGETS, 1):
                    bot.reset()
                    c = Controller()
                    stable = Stable()
                    r = Reach(goal)
                    previous = HOME[:2]
                    peak = 0
                    path = 0.0
                    last = bot.pos()
                    c.update(Input(mode, 0, True, "PALM", HOME[:2]), 0, dt, False)
                    for tick in range(1, round(TIMEOUT / dt) + 1):
                        t = tick * dt
                        if mode == "gesture":
                            dx, dy = tuple(goal[k] - c.ref[k] for k in (0, 1))
                            if abs(dx) > 0.002:
                                raw = "RIGHT" if dx > 0 else "LEFT"
                            elif abs(dy) > 0.002:
                                raw = "UP" if dy > 0 else "DOWN"
                            else:
                                raw = "PALM"
                            s = Input(mode, t, True, stable.put(raw))
                        else:
                            s = Input(mode, t, True, "MOTION", goal[:2])
                        c.update(s, t, dt, True)
                        pos = bot.move(c.ref, c.opening, dt)
                        peak = max(peak, dist(c.ref, previous) / dt)
                        previous = c.ref
                        path += dist(pos, last)
                        last = pos
                        r.step(pos, dt)
                        trace.append(
                            dict(
                                mode=mode,
                                repeat=rep,
                                target=j,
                                t=round(t, 6),
                                x=pos[0],
                                y=pos[1],
                                z=pos[2],
                                ref_x=c.ref[0],
                                ref_y=c.ref[1],
                            )
                        )
                        if r.done:
                            break
                    rows.append(
                        dict(
                            mode=mode,
                            repeat=rep,
                            target=j,
                            goal_x=goal[0],
                            goal_y=goal[1],
                            goal_z=goal[2],
                            outcome=r.done,
                            seconds=round(r.elapsed, 6),
                            error_mm=round(dist(last, goal) * 1000, 5),
                            path_m=round(path, 6),
                            peak_ref_m_s=round(peak, 7),
                        )
                    )
        rejects = bot.rejections
    writecsv(out / "reaches.csv", rows)
    writecsv(out / "trajectory.csv", trace)
    return {
        "kind": "scripted commands / position samples; no human or camera",
        "trials": len(rows),
        "success": sum(x["outcome"] == "success" for x in rows),
        "ik_rejections": rejects,
        "per_mode": {
            m: {
                "n": 12,
                "success": sum(
                    x["outcome"] == "success" for x in rows if x["mode"] == m
                ),
                "median_seconds": statistics.median(
                    x["seconds"] for x in rows if x["mode"] == m
                ),
                "median_final_mm": statistics.median(
                    x["error_mm"] for x in rows if x["mode"] == m
                ),
            }
            for m in ["gesture", "motion"]
        },
    }


def photos(out):
    manifest = json.loads((ROOT / "media/digit_manifest.json").read_text())
    samples = [r for r in manifest if r["index"] > 0]
    rows = []
    with Tracker("gesture", image_mode=True) as model:
        for rec in samples:
            im = cv2.imread(str(ROOT / "media" / rec["relative"]))
            if im is None:
                raise ValueError(rec["relative"])
            frame = illustrative_frame(im, rec["rotation"])
            ob = model.frame(frame, 0)
            pred = ob.raw if ob.points else "NO_HAND"
            rows.append(
                dict(
                    image=rec["relative"],
                    label=rec["label"],
                    predicted=pred,
                    rotation=rec["rotation"],
                    detected=int(bool(ob.points)),
                    correct=int(rec["label"] == pred),
                )
            )
    writecsv(out / "photo_predictions.csv", rows)
    cs = Counter((r["label"], r["predicted"]) for r in rows)
    cols = (*LABELS, "UNKNOWN", "NO_HAND")
    matrix = [{"true": k, **{c: cs[k, c] for c in cols}} for k in (*LABELS, "OTHER")]
    writecsv(out / "photo_confusion.csv", matrix)
    valid = [r for r in rows if r["label"] in LABELS]
    other = [r for r in rows if r["label"] == "OTHER"]
    return {
        "labelled": len(valid),
        "correct": sum(r["correct"] for r in valid),
        "detected": sum(r["detected"] for r in valid),
        "per_class": {
            k: sum(r["correct"] for r in valid if r["label"] == k) for k in LABELS
        },
        "other_images": len(other),
        "other_accepted": sum(r["predicted"] in LABELS for r in other),
        "missing_counts_as_incorrect": True,
    }


def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    result = {"environment": env(), "reaching": goals_bench(out), "images": photos(out)}
    dump(out / "benchmark.json", result)
    print(json.dumps(result, indent=2))
    return result


def validate(out):
    """Independently reconstruct the dwell, rate and denominator from raw records."""
    out = Path(out)
    rec = readcsv(out / "reaches.csv")
    trace = readcsv(out / "trajectory.csv")
    pics = readcsv(out / "photo_predictions.csv")
    expected = {
        (m, r, j) for m in ("gesture", "motion") for r in (1, 2) for j in range(1, 7)
    }
    key = lambda r: (r["mode"], int(r["repeat"]), int(r["target"]))
    if (
        len(rec) != 24
        or set(map(key, rec)) != expected
        or set(map(key, trace)) != expected
    ):
        raise ValueError("Reach denominator is incomplete")
    for r in rec:
        k = key(r)
        g = TARGETS[k[2] - 1]
        subset = [v for v in trace if key(v) == k]
        prev = HOME[:2]
        held = 0.0
        prev_t = 0
        for s in subset:
            pos = tuple(float(s[c]) for c in ["x", "y", "z"])
            ref = tuple(float(s[c]) for c in ["ref_x", "ref_y"])
            t = float(s["t"])
            if not finite([pos, ref]) or not 0 < t - prev_t <= 0.034:
                raise ValueError("Invalid time or position")
            if (
                any(not lo - 1e-9 <= v <= hi + 1e-9 for v, (lo, hi) in zip(ref, BOUNDS))
                or dist(prev, ref) / (t - prev_t) > SPEED + 0.0001
            ):
                raise ValueError("Workspace or reference speed")
            held = held + t - prev_t if dist(pos, g) <= RADIUS else 0
            prev = ref
            prev_t = t
        if (held + 0.00001 >= DWELL) != (r["outcome"] == "success"):
            raise ValueError("Dwell mismatch")
        if r["outcome"] == "timeout" and t < TIMEOUT - 0.001:
            raise ValueError("Premature timeout")
        if (
            abs(float(r["seconds"]) - t) > 0.00001
            or abs(dist(pos, g) * 1000 - float(r["error_mm"])) > 0.001
        ):
            raise ValueError("Final error/time mismatch")
    counts = Counter(r["label"] for r in pics)
    if not all(counts[k] == 5 for k in LABELS):
        raise ValueError("Expected five independent still files per class")
    if len({r["image"] for r in pics}) != len(pics):
        raise ValueError("Image reused across trials")
    manifest = {
        r["relative"]: r
        for r in json.loads((ROOT / "media/digit_manifest.json").read_text())
        if r["index"] > 0
    }
    if set(manifest) != {r["image"] for r in pics}:
        raise ValueError("Photo manifest does not match scored files")
    if len({r["sha256"] for r in manifest.values()}) != len(manifest):
        raise ValueError("Duplicate photo contents")
    for r in pics:
        source = manifest[r["image"]]
        if (
            source["label"] != r["label"]
            or hashlib.sha256((ROOT / "media" / r["image"]).read_bytes()).hexdigest()
            != source["sha256"]
        ):
            raise ValueError("Photo or its label has changed")
        if r["label"] in LABELS and int(r["correct"]) != int(
            r["predicted"] == r["label"]
        ):
            raise ValueError("Incorrect photo score")
    mat = readcsv(out / "photo_confusion.csv")
    for rr in mat:
        for pred in (*LABELS, "UNKNOWN", "NO_HAND"):
            if int(rr[pred]) != sum(
                r["label"] == rr["true"] and r["predicted"] == pred for r in pics
            ):
                raise ValueError("Confusion matrix mismatch")
    summary = json.loads((out / "benchmark.json").read_text())
    if summary["reaching"]["success"] != sum(
        r["outcome"] == "success" for r in rec
    ) or summary["images"]["correct"] != sum(
        int(r["correct"]) for r in pics if r["label"] in LABELS
    ):
        raise ValueError("Summary mismatch")
    print(
        f"PASS: recomputed {len(rec)} dwell/time/error outcomes and reference limits; checked {len(pics)} photo rows and every confusion-matrix cell."
    )
