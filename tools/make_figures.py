"""Draw both result figures directly from the measured CSVs. Run from the project root."""

from pathlib import Path
import csv
from collections import defaultdict
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
base = root / "results"
out = base / "figures"
out.mkdir(exist_ok=True)


def rows(name):
    with (base / name).open(newline="") as f:
        return list(csv.DictReader(f))


data = rows("photo_confusion.csv")
cols = list(data[0])[1:]
arr = np.asarray([[int(v[c]) for c in cols] for v in data])
fig, ax = plt.subplots(figsize=(8.75, 3.5))
ax.imshow(arr, cmap="Greys", vmin=0, vmax=7, aspect="auto")
ax.set_yticks(range(len(data)), [v["true"] for v in data], fontsize=9)
ax.set_xticks(range(len(cols)), [c.replace("_", " ") for c in cols], fontsize=8)
for (i, j), val in np.ndenumerate(arr):
    ax.text(
        j,
        i,
        str(val) if val else "·",
        ha="center",
        va="center",
        color="white" if val >= 4 else "#353535",
        fontsize=9,
    )
ax.set_xlabel("Predicted label")
ax.set_ylabel("Photograph label")
fig.tight_layout(pad=0.7)
fig.savefig(out / "confusion.png", dpi=175, facecolor="white")
plt.close(fig)
table = rows("trajectory.csv")
last = rows("reaches.csv")
fig, axs = plt.subplots(1, 2, figsize=(8.75, 3.45), sharey=True)
for ax, mode in zip(axs, ["gesture", "motion"]):
    for j in range(1, 7):
        tr = [
            r
            for r in table
            if r["mode"] == mode and int(r["target"]) == j and int(r["repeat"]) == 1
        ]
        end = next(x for x in last if x["mode"] == mode and int(x["target"]) == j)
        ax.plot(
            [float(r["x"]) for r in tr],
            [float(r["y"]) for r in tr],
            color=".18",
            lw=1.25,
        )
        xx, yy = float(end["goal_x"]), float(end["goal_y"])
        ax.add_patch(plt.Circle((xx, yy), 0.03, fc="none", ec=".59", lw=0.7))
        ax.text(
            xx,
            yy + (0.037 if yy > 0 else -0.043),
            "T" + str(j),
            ha="center",
            fontsize=8,
        )
    ax.scatter([0.475], [0], marker="s", s=19, color="k")
    ax.set(
        xlim=(0.33, 0.62),
        ylim=(-0.18, 0.18),
        xlabel="Robot x (m)",
        title=mode.capitalize() + " input",
    )
    ax.set_aspect("equal")
    ax.grid(alpha=0.18)
    ax.tick_params(labelsize=8)
axs[0].set_ylabel("Robot y (m)")
fig.tight_layout(pad=0.7)
fig.savefig(out / "trajectories.png", dpi=175, facecolor="white")
plt.close(fig)
print("Wrote", out)
