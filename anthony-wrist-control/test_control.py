"""Tests with FAKE camera data and a headless simulation. No webcam is used.

Run:  .venv\\Scripts\\python.exe -m unittest -v
"""
import csv
import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import pybullet as p

import arm as robot
import wrist_control as wc

DT = 1 / 30


def person(wrist=(0.35, 0.6), visibility=1.0):
    """Fake landmarks: shoulders 0.2 of the image apart."""
    points = [SimpleNamespace(x=0.5, y=0.5, visibility=1.0) for _ in range(33)]
    points[11] = SimpleNamespace(x=0.6, y=0.5, visibility=1.0)
    points[12] = SimpleNamespace(x=0.4, y=0.5, visibility=1.0)
    for i in (16, 20):
        points[i] = SimpleNamespace(x=wrist[0], y=wrist[1], visibility=visibility)
    return points


class MappingTests(unittest.TestCase):
    def test_normalized_by_shoulder_width(self):
        wrist = wc.read_wrist(person((0.3, 0.5)), 640, 480)
        np.testing.assert_allclose(wrist, [-0.5, 0.0], atol=1e-9)

    def test_hand_out_of_frame_or_hidden_is_rejected(self):
        self.assertIsNone(wc.read_wrist(person((1.05, 0.5)), 640, 480))
        self.assertIsNone(wc.read_wrist(person((0.3, 0.995)), 640, 480))
        self.assertIsNone(wc.read_wrist(person(visibility=0.1), 640, 480))
        self.assertIsNone(wc.read_wrist(None, 640, 480))

    def test_directions(self):
        zero = np.zeros(2)
        up = wc.wrist_to_target(np.array([0.0, -0.2]), zero)
        users_left = wc.wrist_to_target(np.array([0.2, 0.0]), zero)
        self.assertGreater(up[0], robot.HOME[0])           # forward
        self.assertGreater(users_left[1], robot.HOME[1])   # robot's left
        self.assertEqual(wc.wrist_to_target(np.array([9.0, -9.0]), zero),
                         (robot.X_LIMITS[1], robot.Y_LIMITS[1]))

    def test_speed_limit(self):
        motion = robot.MotionFilter(robot.HOME)
        previous = motion.position.copy()
        for _ in range(90):
            now = motion.step((0.65, 0.25), DT).copy()
            self.assertLessEqual(np.linalg.norm(now - previous),
                                 robot.MAX_SPEED * DT + 1e-9)
            previous = now


class HoldTests(unittest.TestCase):
    def test_only_while_held(self):
        gate = wc.HoldToEnable()
        self.assertFalse(gate.update(False, True))
        self.assertTrue(gate.update(True, True))
        self.assertTrue(gate.update(True, True))
        self.assertFalse(gate.update(False, True))

    def test_loss_needs_a_fresh_press(self):
        gate = wc.HoldToEnable()
        gate.update(True, True)
        self.assertFalse(gate.update(True, False))   # tracking lost
        self.assertFalse(gate.update(True, True))    # back, key still held
        gate.update(False, True)
        self.assertTrue(gate.update(True, True))


class ReachTests(unittest.TestCase):
    def test_dwell(self):
        trial = robot.ReachTrial((0.5, 0.1))
        on = (0.5, 0.11, robot.TOOL_Z)
        trial.start(0.0)
        self.assertIsNone(trial.update(on, 1.0))
        self.assertIsNone(trial.update(on, 1.4))
        self.assertEqual(trial.update(on, 1.5), "success")

    def test_leaving_restarts_dwell(self):
        trial = robot.ReachTrial((0.5, 0.1))
        on, off = (0.5, 0.1, robot.TOOL_Z), (0.5, 0.14, robot.TOOL_Z)
        trial.start(0.0)
        trial.update(on, 1.0)
        trial.update(off, 1.3)
        self.assertIsNone(trial.update(on, 1.6))

    def test_timeout(self):
        trial = robot.ReachTrial((0.6, 0.15))
        trial.start(0.0)
        self.assertEqual(trial.update((0.5, 0.0, robot.TOOL_Z), 20.0), "timeout")


class SimulationTests(unittest.TestCase):
    """The real Panda model, headless."""

    def setUp(self):
        self.arm = robot.PandaArm(gui=False)
        self.folder = tempfile.TemporaryDirectory()
        self.log = os.path.join(self.folder.name, "log.csv")
        self.session = wc.Session(self.arm, log_path=self.log)
        self.now = 0.0

    def tearDown(self):
        self.arm.close()
        self.folder.cleanup()

    def run_for(self, seconds, wrist, **keys):
        for _ in range(int(round(seconds / DT))):
            self.now += DT
            self.session.step(self.now, DT, wrist, keys)

    def press(self, name, wrist):
        self.run_for(DT, wrist, **{name: True})

    def calibrate(self):
        self.press("calibrate", np.zeros(2))
        self.run_for(5, np.zeros(2))
        self.assertIsNotNone(self.session.neutral)

    def rows(self):
        with open(self.log, newline="") as f:
            return list(csv.DictReader(f))

    def wrist_for(self, x, y):
        return np.array([(y - robot.HOME[1]) / wc.GAIN_SIDE,
                         -(x - robot.HOME[0]) / wc.GAIN_FORWARD])

    def test_ik_accuracy_height_and_orientation(self):
        corners = [(x, y) for x in robot.X_LIMITS for y in robot.Y_LIMITS]
        down = np.array([0.0, 0.0, -1.0])
        for target in corners + robot.TARGETS + [robot.HOME]:
            self.arm.set_target(*target)
            for _ in range(120):
                self.arm.update(DT)
            tool = self.arm.tool_position()
            self.assertLess(np.linalg.norm(np.subtract(tool, (*target, robot.TOOL_Z))),
                            0.01, f"{target} -> {tool}")
            quat = p.getLinkState(self.arm.robot, robot.TOOL_LINK,
                                  computeForwardKinematics=True)[5]
            axis = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)[:, 2]
            self.assertGreater(axis @ down, 0.99)

    def test_arm_holds_still_after_loss_until_new_press(self):
        self.calibrate()
        far = self.wrist_for(0.60, 0.20)
        self.run_for(0.7, far, enable=True)
        self.run_for(DT, None, enable=True)          # hand leaves
        self.run_for(1.0, None, enable=True)
        frozen = np.array(self.arm.tool_position())
        self.run_for(2.0, far, enable=True)          # hand back, E still held
        self.assertFalse(self.session.gate.active)
        self.assertLess(np.linalg.norm(frozen - self.arm.tool_position()), 0.003)
        self.run_for(0.1, far)                       # release
        self.run_for(1.0, far, enable=True)          # press again
        self.assertGreater(np.linalg.norm(frozen - self.arm.tool_position()), 0.02)

    def test_does_not_move_without_the_key(self):
        self.calibrate()
        before = np.array(self.arm.tool_position())
        self.run_for(2.0, self.wrist_for(0.62, 0.2))
        self.assertLess(np.linalg.norm(before - self.arm.tool_position()), 0.003)

    def test_all_targets_are_reached_and_logged(self):
        self.calibrate()
        for number, target in enumerate(robot.TARGETS, 1):
            self.press("next", np.zeros(2))
            self.run_for(4, np.zeros(2))             # arm returns home
            self.run_for(5, self.wrist_for(*target), enable=True)
            rows = self.rows()
            self.assertEqual(len(rows), number)
            self.assertEqual(rows[-1]["result"], "success")
            self.run_for(0.1, np.zeros(2))

    def test_timeout_tracking_loss_and_stop_are_logged(self):
        self.calibrate()
        self.press("next", np.zeros(2))
        self.run_for(1, np.zeros(2))
        self.run_for(1, np.zeros(2), enable=True)
        self.run_for(1, None, enable=True)
        self.run_for(19, np.zeros(2))
        row = self.rows()[-1]
        self.assertEqual((row["result"], row["success"], row["tracking_losses"]),
                         ("timeout", "0", "1"))

        self.press("next", np.zeros(2))
        self.run_for(4, np.zeros(2))
        self.run_for(1, self.wrist_for(0.6, -0.15), enable=True)
        self.press("stop", np.zeros(2))
        self.assertEqual(self.rows()[-1]["result"], "stopped")
        frozen = np.array(self.arm.tool_position())
        self.run_for(1, self.wrist_for(0.4, 0.2), enable=True)
        self.assertLess(np.linalg.norm(frozen - self.arm.tool_position()), 0.005)

    def test_short_blink_freezes_but_keeps_control(self):
        self.calibrate()
        far = self.wrist_for(0.62, 0.22)
        self.run_for(0.3, far, enable=True)
        self.run_for(0.2, None, enable=True)
        self.assertTrue(self.session.gate.active)
        frozen = np.array(self.arm.tool_position())
        self.run_for(0.6, far, enable=True)
        self.assertGreater(np.linalg.norm(frozen - self.arm.tool_position()), 0.02)

    def test_play_mode_grab_lift_and_drop(self):
        self.calibrate()
        self.press("play", np.zeros(2))
        side = (self.arm.block_position()[1] - robot.HOME[1]) / wc.GAIN_SIDE
        low = np.array([side, (robot.TOOL_Z - robot.BLOCK_HALF) / wc.GAIN_HEIGHT])
        high = np.array([side, -0.35])

        def move(wrist, hand, seconds=3.0):
            for _ in range(int(seconds / DT)):
                self.now += DT
                self.session.step(self.now, DT, wrist, {"enable": True}, hand)

        move(low, "open")
        self.assertIsNone(self.arm.grip)
        move(low, "closed", 0.5)
        self.assertIsNotNone(self.arm.grip)
        move(high, "closed")
        self.assertGreater(self.arm.block_position()[2], 0.3)
        move(high, "open", 1.5)
        self.assertIsNone(self.arm.grip)
        self.assertLess(self.arm.block_position()[2], 0.05)
        move(low, "open")                      # go back and catch it again
        move(low, "closed", 0.5)
        self.assertIsNotNone(self.arm.grip)
        self.press("play", np.zeros(2))        # leave play mode
        self.run_for(4, np.zeros(2))
        self.assertIsNone(self.arm.block)
        self.assertAlmostEqual(self.arm.tool_position()[2], robot.TOOL_Z, delta=0.01)

    def test_fist_far_from_block_grabs_nothing(self):
        self.arm.add_block()
        self.arm.close_gripper()
        self.assertIsNone(self.arm.grip)

    def test_fist_and_open_hand_shapes(self):
        def hand(curled):
            points = [SimpleNamespace(x=0.5, y=0.8) for _ in range(21)]
            for n, tip in enumerate((8, 12, 16, 20)):
                points[tip - 2] = SimpleNamespace(x=0.5, y=0.6)
                points[tip] = SimpleNamespace(x=0.5, y=0.7 if n < curled else 0.4)
            return points

        self.assertEqual(wc.read_hand(hand(4)), "closed")
        self.assertEqual(wc.read_hand(hand(0)), "open")
        self.assertIsNone(wc.read_hand(hand(2)))

    def test_moving_during_calibration_is_refused(self):
        self.press("calibrate", np.zeros(2))
        for i in range(200):
            self.run_for(DT, np.array([(i % 10) * 0.1, 0.0]))
        self.assertIsNone(self.session.neutral)


if __name__ == "__main__":
    unittest.main()
