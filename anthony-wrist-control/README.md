> **Note for the team:** this folder is Anthony's standalone wrist-control prototype, added on its own branch so it is on record. It is separate from the integrated build in `hri/` and does not change any of it. It has its own Panda setup (tool height 0.25 m, its own six targets, 0.30 m/s speed limit), so its results are **not** directly comparable with the integrated build. The final comparison should use the shared build in `hri/`. Run everything from inside this folder.
# Arm motion control (Vision Based Human Robot Interaction)

Your right wrist, seen by a webcam, moves the tool of a simulated Franka Panda
arm on a flat plane. Windows only (the hold-to-enable key uses the Windows API).

## Setup

Needs **Python 3.12** (64-bit) and, because PyBullet has no ready-made Windows
package on PyPI, the **Microsoft C++ Build Tools** (Visual Studio 2022, "Desktop
development with C++"). The PyBullet install compiles for several minutes.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install setuptools wheel numpy==2.5.5
.\.venv\Scripts\python.exe -m pip install --no-build-isolation -r requirements.txt
```

Download the two models into this folder:

```powershell
Invoke-WebRequest https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task -OutFile pose_landmarker_full.task
```

```powershell
Invoke-WebRequest https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task -OutFile hand_landmarker.task
```

## Run

```powershell
.\.venv\Scripts\python.exe wrist_control.py --participant P01 --run 1
```

Or double-click `run.bat`. Use `--camera 1` if the wrong camera opens.

Click the camera window once so the keys work.

| Key | What it does |
| --- | --- |
| C | Calibrate: 3 s countdown, then hold your right hand still at neutral |
| E (hold) | Arm follows your wrist only while held |
| N | Arm returns home, then the next of six targets appears |
| G | Play mode on/off (see below) |
| SPACE | Stop. Ends the current target. Works from any window |
| R | Reset after a stop |
| Q | Quit |

If your hand or shoulders are lost, the arm holds still. Release E and press it
again to continue. Blinks shorter than 0.25 s freeze the arm but do not need a
new press.

Directions (as in a mirror): hand left/right moves the tool left/right, hand
up/down moves it forward/back. Height and tool angle never change (except in
play mode).

## Play mode (demo only, not part of the comparison)

Calibrate, press G, hold E. Hand left/right moves sideways and hand up/down now
changes the **height**. Lower the tool onto the green block, make a fist to grab
it, lift, and open your hand to drop it. You can catch it again. Press G to go
back. The fist is detected with MediaPipe Hand Landmarker. The grab is a
simulated joint that attaches the block when the tool is within 7 cm, not real
finger friction. Play mode writes nothing to the CSV.

## Limits and tuning

| Setting | Value | File |
| --- | --- | --- |
| Workspace | x 0.35 to 0.65 m, y -0.25 to 0.25 m, height 0.25 m | `arm.py` |
| Tool speed limit | 0.30 m/s | `arm.py` |
| Smoothing time constant | 0.12 s | `arm.py` |
| Forgiven tracking blink | under 0.25 s | `wrist_control.py` |
| Wrist to tool gain | 0.35 forward, 0.40 sideways (m per shoulder width) | `wrist_control.py` |

## How another controller sends targets

All the robot code is in `arm.py` and knows nothing about the camera.

```python
import time
import arm as robot

panda = robot.PandaArm(gui=True)
last = time.monotonic()
while True:
    now = time.monotonic()
    dt, last = now - last, now

    x, y = panda.setpoint
    if moving_left:                      # e.g. your gesture
        panda.set_target(x, y + 0.05)    # metres; clamped, smoothed, speed-limited
    else:
        panda.hold()                     # stop where it is
    panda.update(dt)                     # call every frame
    time.sleep(1 / 60)
```

For a fair comparison also use `robot.TARGETS`, `robot.ReachTrial` and
`robot.log_trial(..., mode="gesture")`. `Session` in `wrist_control.py` shows how.

## Test rules and log

- Reached: tool within 3 cm of the target for 0.5 s without leaving.
- Limit: 20 s. A timeout is logged as a failure.
- The 20 s clock starts the first time control is enabled for that target, and
  keeps running through pauses and tracking loss. **Gesture mode should do the
  same.**
- Every target starts from the home position.

Results are appended to `results/reach_log.csv`:

| Column | Meaning |
| --- | --- |
| mode, participant, run, target_number, target_x, target_y | What was tested |
| result | `success`, `timeout`, `stopped` (SPACE) or `aborted` (quit mid-target) |
| success | 1 or 0 |
| completion_time_s | Clock start until reached, including the 0.5 s; empty if failed |
| final_error_cm | Distance from tool to target when the trial ended |
| tracking_losses, tracking_lost_s | Losses of 0.25 s or more, and their time beyond the first 0.25 s |
| enable_presses | Fresh enables used |

Delete the file (or move it) before the real user study so practice rows are not
mixed in.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest -v
```

These use fake camera data and a headless simulation. They do not test the webcam.
