"""Anonymous, local-only study schedule and analysis. No fabricated human records."""

import random, re, csv, json, statistics
from pathlib import Path
from collections import Counter
from .core import LABELS, percentile
from .io import readcsv, dump, writecsv


def participant(pid):
    if not re.fullmatch(r"P[0-9]{2,3}", pid):
        raise ValueError("Use an anonymous ID like P01")
    return int(pid[1:])


def order(pid):
    return ["gesture", "motion"] if participant(pid) % 2 else ["motion", "gesture"]


def schedule(pid):
    seed = participant(pid)
    reps = []
    for i in (1, 2):
        a = list(range(1, 7))
        random.Random(seed * 101 + i).shuffle(a)
        reps.extend((i, k) for k in a)
    return reps


def prompts(pid):
    a = [s for s in LABELS for _ in range(5)]
    random.Random(485 + participant(pid)).shuffle(a)
    return a


def append(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def analyse(folder):
    base = Path(folder)
    R = []
    G = []
    S = []
    F = []
    for pid in sorted(base.glob("P*")):
        if not pid.is_dir():
            continue
        for file, acc in [("reaches.csv", R), ("gestures.csv", G), ("ratings.csv", S)]:
            if (pid / file).is_file():
                acc.extend(readcsv(pid / file))
        for log in sorted(pid.glob("*_frames.csv")):
            F.extend(
                row
                for row in readcsv(log)
                if row["protocol"] == "reach"
                and row["trial_active"] == "1"
                and row["new_frame"] == "1"
            )
    summary = {
        "human_participants_with_reaches": len(set(r["pid"] for r in R)),
        "gesture_attempts": len(G),
        "ratings_records": len(S),
        "by_person": [],
    }
    if not (R or G or S):
        print("No human observations. Run live study sessions first.")
        return summary
    for pid in sorted(set(r["pid"] for r in R + G + S)):
        for mode in ("gesture", "motion"):
            rows = [r for r in R if r["pid"] == pid and r["mode"] == mode]
            rated = [r for r in S if r["pid"] == pid and r["mode"] == mode]
            ips = [
                float(r["processing_ms"])
                for r in F
                if r["pid"] == pid and r["mode"] == mode and r["processing_ms"]
            ]
            if rows or rated:
                succ = [r for r in rows if r["status"] == "success"]
                summary["by_person"].append(
                    dict(
                        pid=pid,
                        mode=mode,
                        started=len(rows),
                        completions=len(succ),
                        timeouts=sum(r["status"] == "timeout" for r in rows),
                        aborts=sum(r["status"] == "aborted" for r in rows),
                        scheduled=12,
                        success_rate_started=len(succ) / len(rows) if rows else None,
                        median_success_s=percentile(
                            [float(r["seconds"]) for r in succ], 0.5
                        ),
                        median_final_error_mm=percentile(
                            [float(r["error_mm"]) for r in rows], 0.5
                        ),
                        median_processing_ms=percentile(ips, 0.5),
                        p95_processing_ms=percentile(ips, 0.95),
                        unintended_observer=sum(int(r["unintended"]) for r in rows),
                        tracking_loss_episodes=sum(int(r["losses"]) for r in rows),
                        ratings=rated,
                    )
                )
    summary["paired_complete_blocks"] = []
    per_person = {(x["pid"], x["mode"]): x for x in summary["by_person"]}
    for pid in sorted({key[0] for key in per_person}):
        a = per_person.get((pid, "gesture"))
        b = per_person.get((pid, "motion"))
        if a and b and a["started"] == b["started"] == 12:
            times = [a["median_success_s"], b["median_success_s"]]
            paired = {
                "pid": pid,
                "success_rate_motion_minus_gesture": b["success_rate_started"]
                - a["success_rate_started"],
                "successful_median_seconds_motion_minus_gesture": None
                if None in times
                else times[1] - times[0],
            }
            if a["ratings"] and b["ratings"]:
                for name in ("ease", "effort"):
                    paired[name + "_motion_minus_gesture"] = int(
                        b["ratings"][-1][name]
                    ) - int(a["ratings"][-1][name])
            summary["paired_complete_blocks"].append(paired)
    if G:
        summary["human_label_accuracy_all_started"] = sum(
            r["observed"] == r["expected"] for r in G
        ) / len(G)
        cnt = Counter((r["expected"], r["observed"]) for r in G)
        writecsv(
            base / "human_confusion.csv",
            [
                {
                    "true": k,
                    **{
                        p: cnt[k, p] for p in (*LABELS, "UNKNOWN", "NO_HAND", "ABORTED")
                    },
                }
                for k in LABELS
            ],
        )
    dump(base / "human_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary
