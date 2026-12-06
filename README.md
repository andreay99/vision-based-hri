# Team 1 | Vision-Based Human–Robot Interaction
**Andrea Yanez Soto · Anthony Chahla · Hari Om Sah · NJIT CS 485 Physical AI**

Use a normal webcam to guide a simulated Franka Panda arm. Point to move the tool, close your fist to close its fingers, or guide the tool with your right wrist. The two modes share one work area, robot, speed limit and set of targets. There is no physical robot connection.

**Team integration:** The seven-gesture classifier now drives the same Franka Panda and six targets as arm motion. See [the exact controller fields and labels](docs/CONTROLLER.md). Hold **E** or Space to move. Run the original recognizer tests with `python -m pip install pytest` and `python -m pytest -q test_gesture_detection.py test_gesture_accuracy.py`.

**Start with the evidence:** open `results/gesture_demo.mp4` for all seven commands and the gripper; `results/handclip_demo.mp4` for a real hand recording; and `results/motion_demo.mp4` for a real person's arm movement. The two recordings come from credited public sources. The third input is a sequence of public photographs. No team webcam recording, volunteer scores or ratings are claimed.

## 1. Install once
Unzip the folder, open Terminal or PowerShell in the directory containing `run.py`, and use **64-bit Python 3.11**. A separate environment keeps these packages away from other coursework. The reference run used Linux x86-64, Python 3.11.18 and the exact packages in `requirements-tested-linux.txt`. The main dependencies are pinned in `requirements.txt`.

**macOS (Apple silicon) or Linux**
```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run.py setup
python run.py doctor
```

**Windows (PowerShell)** — using the full interpreter path avoids a PowerShell activation-policy issue. For the remaining examples, use `.\.venv\Scripts\python.exe` in place of `python`, or activate the environment.
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py setup
.\.venv\Scripts\python.exe run.py doctor
```

**Mac with an Intel processor:** check Apple menu → About This Mac, or run `uname -m`. On an Intel Mac (`x86_64`), replace `requirements.txt` with `requirements-intelmac.txt`. The primary MediaPipe wheel for macOS targets Apple silicon; the alternative pins a Tasks release with an Intel wheel. Both compatibility models loaded and the tests ran with those package versions on Linux. The Intel Mac GUI still requires a local check. Do not mix the two sets of dependencies.

**If PyBullet asks for a compiler on macOS or Windows:** a prebuilt conda-forge version is another route. Install [Miniforge](https://github.com/conda-forge/miniforge), start its shell and run:
```sh
conda create -n team1-hri -c conda-forge python=3.11 pybullet pip
conda activate team1-hri
python -m pip install -r requirements-vision.txt
python run.py setup
python run.py doctor
```
On Intel macOS use `requirements-intelmac-vision.txt` in this block. The conda solver may select a different Bullet build. Validate it locally before recording results; platform-specific calibration and timings can differ. The native Mac and Windows GUIs were not tested here.

**Models:** `setup` downloads two public Google model files (about 13 MB total), verifies both SHA-256 hashes, and reuses them on later runs. This is the only required download after package installation. The source archive includes the test pictures, input clips and recorded results; the third-party model binaries are fetched directly from the publisher. `doctor` opens both models and checks the robot's start position near (0.475, 0, 0.400) m. It does not need a webcam.

**Software links:** [Python downloads](https://www.python.org/downloads/), [uv](https://docs.astral.sh/uv/getting-started/installation/) (optional Python 3.11 installer), [MediaPipe Hands](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python), [MediaPipe Pose](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python), [OpenCV video input](https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html), [PyBullet](https://pypi.org/project/pybullet/3.2.7/), [Pygame](https://www.pygame.org/docs/), [FFmpeg](https://ffmpeg.org/download.html). FFmpeg is optional; when on PATH it creates H.264 recordings. The fallback is MPEG-4 Part 2 in an MP4 container. The supplied movies are H.264.

## 2. Try the controls on your laptop
```sh
python run.py live --mode gesture
python run.py live --mode motion
```
Keep the dashboard focused. Use one person and good light. By default the preview is mirrored: directions are relative to the displayed image. The small plan view shows the tool from above; its yellow dot is the measured tool and the trail is the path. In a target trial, the orange cross is the goal. The 3D camera has a different perspective from the plan view.

| Input | Simulated arm response |
|---|---|
| Point left / right with only the index finger straight | Decrease / increase robot x |
| Point up / down | Increase / decrease robot y; height stays at 0.40 m |
| Open palm | Hold the current reference position |
| Fist / two-finger V | Close / open the gripper once per sustained command |
| Right wrist, motion mode | Move relative to your right shoulder; the two shoulders set scale |

**Space is a hold key.** Start with it released; wait for tracking, hold it to move, and release it to pause. **S** latches stop. Release Space, press **R**, then hold Space again. If the tracker loses you while Space is down, restoring the hand alone will not restart the arm. Release and press Space again. **G/M** switches mode in practice, **C** recalibrates motion with Space released, and **Q** saves logs and exits. For motion, face the camera with both shoulders, right elbow and wrist visible; hold a comfortable neutral pose through the first 12 valid frames. Move slowly across the screen, not toward the lens. The tool follows wrist position in a plane, not all human joint angles.

For a different camera try `--camera 1`. If the view is reversed on your system, compare a rightward point with the plan view and try `--no-mirror`. On macOS enable Camera access for Terminal/your IDE; on Windows allow camera access for desktop apps. If a different app owns the camera, close it. MediaPipe messages about a CPU delegate can be normal; use the actual error and `doctor` to diagnose issues.

**Record your team's own live demonstration** (optional, with permission from everyone visible):
```sh
python run.py live --mode gesture --record my_gesture_demo.mp4
python run.py live --mode motion --record my_motion_demo.mp4
```
Default sessions save numerical logs locally, not camera images. The live recording is a fixed-rate dashboard preview; use the log's monotonic timestamps for elapsed time. You can exercise the same interactive display with `python run.py live --mode motion --source media/arm_input.mp4` before granting camera permission. File playback is disabled for participant data collection.

## 3. Test, reproduce and validate
Run these from the project root after setup:
```sh
python run.py test
python run.py validate
python run.py verify-demos
python run.py bench --out runs/bench
python run.py demo --mode all --out runs/demos
python run.py verify-demos --out runs/demos
```
The first command tests rules, stale input, tracking recovery, stop/reset, range limits, gripper motion and a real photograph passing through MediaPipe into PyBullet. `validate` independently recomputes target dwell, speed, end error, photo counts and the confusion matrix from the supplied CSVs. `bench` runs the two-mode reaching and still-photo experiments afresh, then validates them. `verify-demos` decodes each entire MP4, checks frame counts and timing against its CSV, and confirms expected visible behavior. Expected reference results: **24/24 scripted reaches**, **27/35 correct command photos**, **2/5 unsupported signs classified as fists**. Wall-clock timings are machine-specific; slight changes in tracking or numerical values are possible across builds. Separate run folders protect the supplied evidence.

## 4. Collect the part that requires people
See **[the short study guide](docs/STUDY.md)**. It includes commands for the seven-class task, six targets twice per mode, recording genuine ease and effort ratings, and an analysis command. `sessions/` is kept separate from `results/`; no real participants took part in the supplied runs.

## 5. Find a file
| Location | What is inside |
|---|---|
| `run.py`, `requirements*.txt`, `models/` | Entry point, tested versions and model setup |
| `hri/vision.py`, `core.py` | MediaPipe, gesture rules, neutral calibration, filtering and interlocks |
| `hri/robot.py`, `display.py`, `live.py` | Panda physics, dashboard, webcam loop and local study recording |
| `hri/bench.py`, `replay.py`, `verify_demo.py`, `study.py` | Experiments, video reproduction, verification and participant analysis |
| `tests/`, `results/` | Executable tests, raw data, three video demos, measured summaries and validation logs |
| `tools/make_figures.py`, `tools/make_report.py` | Regenerate the figures and combined report/run guide |
| `media/`, `docs/SOURCES.md` | All replay inputs, per-image origins, credits, changes and licenses |
| `docs/Team1_Report_and_Run_Guide.pdf` | Methods, findings, figures, instructions and next steps |
| `anthony-wrist-control/` | Anthony's standalone wrist-control prototype with its own Panda setup, block-grab demo and 19 tests (see section 6) |

The official Python models and Panda asset do the landmark estimation and robot dynamics. The application supplies the mappings, limits, experiments and dashboard. The earlier progress numbers are not used as final results.

## 6. Anthony's standalone wrist-control prototype
This is Anthony's earlier, separate version of the wrist mode, kept in `anthony-wrist-control/` (run everything from inside that folder). It is **not** part of the shared build above and uses different robot settings, so its numbers are not comparable with the shared build. Its full README follows unchanged apart from heading levels.

> **Note for the team:** this folder is Anthony's standalone wrist-control prototype, added so it is on record. It is separate from the integrated build in `hri/` and does not change any of it. It has its own Panda setup (tool height 0.25 m, its own six targets, 0.30 m/s speed limit), so its results are **not** directly comparable with the integrated build. The final comparison should use the shared build in `hri/`. Run everything from inside this folder.
### Arm motion control (Vision Based Human Robot Interaction)

Your right wrist, seen by a webcam, moves the tool of a simulated Franka Panda
arm on a flat plane. Windows only (the hold-to-enable key uses the Windows API).

#### Setup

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

#### Run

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

#### Play mode (demo only, not part of the comparison)

Calibrate, press G, hold E. Hand left/right moves sideways and hand up/down now
changes the **height**. Lower the tool onto the green block, make a fist to grab
it, lift, and open your hand to drop it. You can catch it again. Press G to go
back. The fist is detected with MediaPipe Hand Landmarker. The grab is a
simulated joint that attaches the block when the tool is within 7 cm, not real
finger friction. Play mode writes nothing to the CSV.

#### Limits and tuning

| Setting | Value | File |
| --- | --- | --- |
| Workspace | x 0.35 to 0.65 m, y -0.25 to 0.25 m, height 0.25 m | `arm.py` |
| Tool speed limit | 0.30 m/s | `arm.py` |
| Smoothing time constant | 0.12 s | `arm.py` |
| Forgiven tracking blink | under 0.25 s | `wrist_control.py` |
| Wrist to tool gain | 0.35 forward, 0.40 sideways (m per shoulder width) | `wrist_control.py` |

#### How another controller sends targets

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

#### Test rules and log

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

#### Tests

```powershell
.\.venv\Scripts\python.exe -m unittest -v
```

These use fake camera data and a headless simulation. They do not test the webcam.
