# Gesture recognizer → shared Panda controller
The live app and recorded demos call the gesture recognizer's classify_gesture and CommandFilter on MediaPipe world coordinates and pixel coordinates. The same Panda class, home, motion limits, and TARGETS list serve both modes. There is no KUKA or virtual proxy in this build.

| Raw gesture | Filtered command | Controller label |
|---|---|---|
| open_hand | stop | PALM |
| fist | close_gripper | FIST |
| v_sign | open_gripper | V |
| point_left / point_right | move_left / move_right | LEFT / RIGHT |
| point_up / point_down | move_up / move_down | UP / DOWN |
| unknown / no hand | no accepted action | UNKNOWN |

Exact application interface (hri/core.py):
```python
s = Input(mode="gesture", time=capture_time, valid=hand_tracked, label="RIGHT", xy=None)
controller.update(s, now=now, dt=elapsed_seconds, enabled=enable_held)
```
time and now are seconds on the same monotonic clock. enable is a separate boolean argument named enabled. In motion mode pass mode="motion", label="MOTION" and xy=(x,y) in robot metres after calibration. Hold E (Space also works) in the focused dashboard. Release both after tracking loss before re-enabling. A missing hand sends valid=False and UNKNOWN, never PALM. An open hand is a position hold; S is the latched stop. Labels wait for five consistent frames (two for palm); when raw evidence disagrees with the active command the arm holds immediately.

Both modes use x=0.380, 0.475, 0.570 m crossed with y=−0.120,+0.120 m at z=0.400 m. The same participant receives the same target order in both modes. To run the original five-attempt protocol use python gesture_accuracy.py --participant P01. For the integrated participant protocol use docs/STUDY.md; do not count the same participant session twice.
