"""Concatenate the three measured runs with FFmpeg. No new footage or labels."""

from pathlib import Path
import subprocess, argparse, tempfile

base = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--folder", type=Path, default=base / "results")
p.add_argument(
    "--out", type=Path, default=base / "results/Team1_Video_Demonstrations.mp4"
)
a = p.parse_args()
folder = a.folder.resolve()
out = a.out.resolve()
out.parent.mkdir(exist_ok=True, parents=True)
# List only known relative basenames; safely handle spaces in the project path.
with tempfile.NamedTemporaryFile(
    mode="w", suffix=".txt", dir=folder, delete=False, encoding="utf-8"
) as f:
    for k in ("handclip", "gesture", "motion"):
        f.write("file '" + k + "_demo.mp4'\n")
    listing = Path(f.name)
try:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "1",
            "-i",
            str(listing),
            "-an",
            "-c:v",
            "copy",
            "-movflags",
            "+faststart",
            str(out),
        ],
        check=True,
    )
finally:
    listing.unlink(missing_ok=True)
