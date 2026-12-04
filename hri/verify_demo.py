"""Independent checks on video frame counts and on metrics reconstructed from CSVs."""

import json, math
from collections import Counter
from pathlib import Path
import cv2
from .core import LABELS, TARGETS, dist, percentile
from .io import readcsv


def verify(folder):
    base = Path(folder)
    for kind in ("gesture", "handclip", "motion"):
        rec = json.loads((base / (kind + "_demo.json")).read_text())
        rows = readcsv(base / (kind + "_frames.csv"))
        cap = cv2.VideoCapture(str(base / (kind + "_demo.mp4")))
        n = 0
        hz = cap.get(cv2.CAP_PROP_FPS)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[:2] != (600, 960):
                raise ValueError("Dashboard shape mismatch")
            n += 1
        cap.release()
        if not n == len(rows) == rec["frames"] or hz != 20:
            raise ValueError(kind + " frame count/rate mismatch")
        if (
            int(rows[-1]["frame"]) != n - 1
            or abs(float(rows[-1]["video_t"]) - (n - 1) / hz) > 0.0001
        ):
            raise ValueError("Frame index/time mismatch")
        for i, r in enumerate(rows):
            if int(r["frame"]) != i or abs(i / hz - float(r["video_t"])) > 0.0001:
                raise ValueError("Frame sequence broken")
        if (
            Counter(r["stable"] for r in rows) != rec["stable_counts"]
            or sum(int(r["valid"]) for r in rows) != rec["valid_frames"]
        ):
            raise ValueError("Tracking counts mismatch.")
        vals = [float(r["processing_ms"]) for r in rows]
        if (
            not all(math.isfinite(z) and z >= 0 for z in vals)
            or abs(percentile(vals, 0.95) - rec["p95_ms"]) > 0.00001
            or abs(percentile(vals, 0.5) - rec["median_ms"]) > 0.00001
        ):
            raise ValueError("Timing mismatch")
        for k, axis in enumerate("xyz"):
            vals = [float(r[axis]) for r in rows]
            if abs(1000 * (max(vals) - min(vals)) - rec["xyz_span_mm"][k]) > 1e-6:
                raise ValueError("Tool movement mismatch")
        if kind == "gesture":
            dwell = 0.0
            first = None
            for i, r in enumerate(rows):
                xyz = tuple(float(r[a]) for a in "xyz")
                eligible = int(r["enabled"]) and not int(r["interlock"])
                dwell = (
                    dwell + 1 / hz if eligible and dist(xyz, TARGETS[5]) <= 0.03 else 0
                )
                if dwell + 1e-9 >= 0.5 and first is None:
                    first = (i + 1) / hz
            if (
                first is None
                or abs(first - rec["reach_time_s"]) > 0.00001
                or not set(LABELS) <= set(rec["stable_counts"])
            ):
                raise ValueError("Seven-label demonstration or target dwell failed")
            gap = [float(r["aperture_mm"]) for r in rows]
            low = next((i for i, x in enumerate(gap) if x < 3), None)
            if low is None or max(gap[low:]) < 75:
                raise ValueError("Gripper did not close and then open")
        elif kind == "motion" and (
            rec["valid_frames"] < 15 or max(rec["xyz_span_mm"][:2]) < 30
        ):
            raise ValueError("No tracked motion transfer visible")
        elif kind == "handclip" and (
            rec["stable_counts"].get("UP", 0) < 3 or rec["xyz_span_mm"][1] < 30
        ):
            raise ValueError("No tracked upward motion in the sample")
        print(f"PASS {kind}: {n} decoded frames; raw records agree with summary.")
