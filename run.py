"""One entry point. All paths are relative to this checkout unless --out is specified."""

import argparse, sys, os, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(
        description="Team 1 | webcam gesture and arm-motion control of a simulated Panda"
    )
    cmd = p.add_subparsers(dest="cmd", required=True)
    s = cmd.add_parser(
        "setup", help="fetch the two official trackers if missing; verify hashes"
    )
    s.add_argument("--check", action="store_true")
    cmd.add_parser(
        "doctor",
        help="check installed libraries, models and simulator (no webcam needed)",
    )
    cmd.add_parser("test", help="run unit and integration checks")
    for name in ("bench", "validate"):
        q = cmd.add_parser(name)
        q.add_argument(
            "--out",
            type=Path,
            default=ROOT / ("runs/bench" if name == "bench" else "results"),
        )
    q = cmd.add_parser(
        "verify-demos",
        help="decode the videos and check results against raw frame logs",
    )
    q.add_argument("--out", type=Path, default=ROOT / "results")
    q = cmd.add_parser(
        "demo", help="regenerate a recorded demonstration and its frame logs"
    )
    q.add_argument(
        "--mode", choices=["gesture", "motion", "handclip", "all"], default="all"
    )
    q.add_argument("--out", type=Path, default=ROOT / "runs/demos")
    q = cmd.add_parser("live", help="control the simulated arm with a webcam")
    q.add_argument("--mode", choices=["gesture", "motion"], default="gesture")
    q.add_argument("--camera", default="0")
    q.add_argument("--source", help="optional video instead of webcam, practice only")
    q.add_argument("--record", help="optional MP4 of dashboard; opt in only")
    q.add_argument("--no-mirror", action="store_true")
    q.add_argument("--limit", type=float, help="auto-quit after seconds")
    q.add_argument("--participant", help="anonymous ID, e.g. P01")
    q.add_argument(
        "--protocol", choices=["practice", "labels", "reach"], default="practice"
    )
    q.add_argument("--out", type=Path, default=ROOT / "sessions")
    q = cmd.add_parser("ratings")
    q.add_argument("--participant", required=True)
    q.add_argument("--mode", choices=["gesture", "motion"], required=True)
    for k in ["ease", "effort"]:
        q.add_argument("--" + k, type=int, choices=range(1, 6), required=True)
    q.add_argument("--preference", default="", help="optional anonymous comment")
    q.add_argument("--out", type=Path, default=ROOT / "sessions")
    q = cmd.add_parser("analyse")
    q.add_argument("--out", type=Path, default=ROOT / "sessions")
    args = p.parse_args()
    if args.cmd == "setup":
        from hri.setup import setup

        setup(args.check)
    elif args.cmd == "doctor":
        from hri.bench import env
        from hri.setup import setup
        from hri.vision import Tracker
        from hri.robot import Panda
        import json

        print(json.dumps(env(), indent=2))
        setup(True)
        with Tracker("gesture"), Tracker("motion"), Panda() as bot:
            print("Trackers loaded. Panda home:", bot.pos())
    elif args.cmd == "test":
        return subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=ROOT,
        ).returncode
    elif args.cmd in ("bench", "validate"):
        from hri.bench import run, validate

        if args.cmd == "bench":
            run(args.out)
        validate(args.out)
    elif args.cmd == "verify-demos":
        from hri.verify_demo import verify

        verify(args.out)
    elif args.cmd == "demo":
        from hri.replay import record

        for m in (
            ["gesture", "handclip", "motion"] if args.mode == "all" else [args.mode]
        ):
            record(m, args.out)
    elif args.cmd == "live":
        from hri.live import run

        run(args)
    elif args.cmd == "analyse":
        from hri.study import analyse

        analyse(args.out)
    else:
        from hri.study import participant, append
        from hri.io import readcsv

        participant(args.participant)
        f = args.out / args.participant / "ratings.csv"
        if f.is_file() and any(r["mode"] == args.mode for r in readcsv(f)):
            raise ValueError("A rating already exists for this mode.")
        append(
            f,
            dict(
                pid=args.participant,
                mode=args.mode,
                ease=args.ease,
                effort=args.effort,
                preference=args.preference,
            ),
        )
        print("Saved anonymous rating.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, FileNotFoundError, ImportError, OSError) as e:
        print("Error:", e, file=sys.stderr)
        sys.exit(2)
