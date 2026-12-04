from pathlib import Path
import hashlib, urllib.request, tempfile, os
from .io import ROOT

MODELS = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    ),
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    ),
}


def setup(check=False):
    folder = ROOT / "models"
    folder.mkdir(exist_ok=True)
    for name, (url, sha) in MODELS.items():
        p = folder / name
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == sha:
            print("verified", name)
            continue
        if check:
            raise RuntimeError(
                "Missing or altered model: " + name + "; run python run.py setup"
            )
        print("Downloading official model:", name, flush=True)
        with urllib.request.urlopen(url, timeout=90) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise RuntimeError("Downloaded model failed SHA-256: " + name)
        fd, tmp = tempfile.mkstemp(dir=folder, prefix=name, suffix=".part")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, p)
        print("verified", name)
