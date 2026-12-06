"""Shared robot side: Panda arm, motion limits, reach targets and CSV log.

Nothing here knows about the webcam, so any controller (arm motion, gestures,
keyboard) can use it and be measured in exactly the same way.
"""
import csv
import math
import os
from datetime import datetime

import numpy as np
import pybullet as p
import pybullet_data

# Workspace: a flat rectangle in front of the robot (metres, robot base at 0,0).
X_LIMITS = (0.35, 0.65)      # forward / back
Y_LIMITS = (-0.25, 0.25)     # +y is the robot's left
TOOL_Z = 0.25                # fixed tool height
Z_LIMITS = (0.03, 0.50)      # height range, used only in play mode
BLOCK_HALF = 0.025           # play-mode block: a 5 cm cube
GRAB_DISTANCE = 0.07         # how close the tool must be to catch it
HOME = (0.50, 0.0)

MAX_SPEED = 0.30             # tool speed limit, m/s
SMOOTHING_TIME = 0.12        # low-pass time constant, s
JOINT_MAX_SPEED = 1.5        # rad/s

# Reach test (same for every control mode).
TARGETS = [(0.60, 0.15), (0.60, -0.15), (0.40, 0.15),
           (0.40, -0.15), (0.50, 0.20), (0.50, -0.20)]
REACH_RADIUS = 0.03          # m
DWELL_TIME = 0.5             # s
TIME_LIMIT = 20.0            # s

# Panda model facts.
ARM_JOINTS = range(7)
FINGER_JOINTS = (9, 10)
TOOL_LINK = 11               # point between the fingers
REST_POSE = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04]
SIM_STEP = 1.0 / 240.0


def clamp_to_workspace(x, y):
    return (min(max(x, X_LIMITS[0]), X_LIMITS[1]),
            min(max(y, Y_LIMITS[0]), Y_LIMITS[1]))


def clamp_3d(x, y, z=TOOL_Z):
    return (*clamp_to_workspace(x, y), min(max(z, Z_LIMITS[0]), Z_LIMITS[1]))


class MotionFilter:
    """Turns a jumpy wanted position into a smooth, speed-limited one."""

    def __init__(self, start):
        self.reset(start)

    def reset(self, position):
        self.smooth = np.array(position, dtype=float)
        self.position = self.smooth.copy()

    def step(self, target, dt):
        target = np.array(target, dtype=float)
        alpha = 1.0 - math.exp(-dt / SMOOTHING_TIME)
        self.smooth += alpha * (target - self.smooth)
        move = self.smooth - self.position
        distance = np.linalg.norm(move)
        longest = MAX_SPEED * dt
        if distance > longest:
            move *= longest / distance
        self.position += move
        return self.position


class PandaArm:
    """Franka Panda in PyBullet. Call set_target() or hold(), then update(dt)."""

    def __init__(self, gui=True):
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(SIM_STEP)
        if gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)
            # View from behind and a little to the side, so the gripper shows.
            p.resetDebugVisualizerCamera(0.9, -65, -45, [0.45, 0.0, 0.2])
        p.loadURDF("plane.urdf")
        self.robot = p.loadURDF("franka_panda/panda.urdf", useFixedBase=True)

        self.movable = [j for j in range(p.getNumJoints(self.robot))
                        if p.getJointInfo(self.robot, j)[2] != p.JOINT_FIXED]
        info = [p.getJointInfo(self.robot, j) for j in self.movable]
        self.lower = [i[8] for i in info]
        self.upper = [i[9] for i in info]
        self.orientation = p.getQuaternionFromEuler([math.pi, 0.0, 0.0])  # tool points down

        for joint, angle in zip(self.movable, REST_POSE):
            p.resetJointState(self.robot, joint, angle)
        # Jump to the home position before the simulation starts.
        for _ in range(20):
            for joint, angle in zip(self.movable, self._solve(clamp_3d(*HOME))):
                p.resetJointState(self.robot, joint, angle)

        self.filter = MotionFilter(clamp_3d(*HOME))
        self.wanted = None
        self._leftover = 0.0
        self.finger = 0.04           # each finger's opening, m
        self.block = None
        self.grip = None             # constraint while the block is held
        self._command(clamp_3d(*HOME))

        marker = p.createVisualShape(p.GEOM_SPHERE, radius=REACH_RADIUS,
                                     rgbaColor=[0.1, 0.8, 0.2, 0.5])
        self.marker = p.createMultiBody(baseMass=0, baseVisualShapeIndex=marker,
                                        basePosition=[0, 0, -1])
        # Orange and black links so it clearly reads as a robot arm.
        for link in range(-1, p.getNumJoints(self.robot)):
            colour = [0.15, 0.15, 0.18, 1] if link % 2 else [1.0, 0.5, 0.05, 1]
            p.changeVisualShape(self.robot, link, rgbaColor=colour)
        # Outline of the area the tool can move in.
        corners = [(X_LIMITS[a], Y_LIMITS[b], TOOL_Z)
                   for a, b in ((0, 0), (0, 1), (1, 1), (1, 0))]
        for start, end in zip(corners, corners[1:] + corners[:1]):
            p.addUserDebugLine(start, end, [0.1, 0.1, 0.1], lineWidth=2)
        # Red dot marking the exact tool point.
        dot = p.createVisualShape(p.GEOM_SPHERE, radius=0.012,
                                  rgbaColor=[1.0, 0.1, 0.1, 1.0])
        self.dot = p.createMultiBody(baseMass=0, baseVisualShapeIndex=dot,
                                     basePosition=self.tool_position())

    # --- interface for controllers -----------------------------------
    @property
    def setpoint(self):
        """Where the tool is currently being told to be (x, y)."""
        return tuple(float(v) for v in self.filter.position[:2])

    def set_target(self, x, y, z=TOOL_Z):
        self.wanted = clamp_3d(x, y, z)

    def hold(self):
        """Stop right where the tool is now."""
        if self.wanted is not None:
            self.wanted = None
            here = clamp_3d(*self.tool_position())
            self.filter.reset(here)
            self._command(here)

    def update(self, dt):
        dt = min(dt, 0.1)    # a stalled frame must not cause a big jump
        if self.wanted is not None:
            self._command(self.filter.step(self.wanted, dt))
        self._leftover += dt
        while self._leftover >= SIM_STEP:
            p.stepSimulation()
            self._leftover -= SIM_STEP
        p.resetBasePositionAndOrientation(self.dot, self.tool_position(), [0, 0, 0, 1])

    def tool_position(self):
        return p.getLinkState(self.robot, TOOL_LINK, computeForwardKinematics=True)[4]

    # --- play mode: a block to pick up --------------------------------
    def add_block(self, xy=(0.50, 0.12)):
        self.remove_block()
        half = [BLOCK_HALF] * 3
        self.block = p.createMultiBody(
            baseMass=0.05,
            baseCollisionShapeIndex=p.createCollisionShape(p.GEOM_BOX, halfExtents=half),
            baseVisualShapeIndex=p.createVisualShape(p.GEOM_BOX, halfExtents=half,
                                                     rgbaColor=[0.1, 0.7, 0.2, 1]),
            basePosition=[xy[0], xy[1], BLOCK_HALF])
        # The grab is a simulated joint, so the arm never bumps the block away.
        for link in range(-1, p.getNumJoints(self.robot)):
            p.setCollisionFilterPair(self.robot, self.block, link, -1, 0)

    def remove_block(self):
        self.open_gripper()
        if self.block is not None:
            p.removeBody(self.block)
            self.block = None

    def block_position(self):
        return p.getBasePositionAndOrientation(self.block)[0]

    def close_gripper(self):
        """Close the fingers. Catches the block if the tool is close enough."""
        self.finger = BLOCK_HALF
        self._move_fingers()
        if (self.grip is None and self.block is not None
                and math.dist(self.tool_position(), self.block_position()) < GRAB_DISTANCE):
            self.grip = p.createConstraint(self.robot, TOOL_LINK, self.block, -1,
                                           p.JOINT_FIXED, [0, 0, 0], [0, 0, 0], [0, 0, 0])
            p.changeConstraint(self.grip, maxForce=50)

    def open_gripper(self):
        """Open the fingers; a held block falls."""
        self.finger = 0.04
        self._move_fingers()
        if self.grip is not None:
            p.removeConstraint(self.grip)
            self.grip = None
            p.resetBaseVelocity(self.block, [0, 0, 0], [0, 0, 0])

    def _move_fingers(self):
        for joint in FINGER_JOINTS:
            p.setJointMotorControl2(self.robot, joint, p.POSITION_CONTROL,
                                    targetPosition=self.finger, force=20)

    def show_target(self, xy):
        position = [0, 0, -1] if xy is None else [xy[0], xy[1], TOOL_Z]
        p.resetBasePositionAndOrientation(self.marker, position, [0, 0, 0, 1])

    def close(self):
        if p.isConnected(self.client):
            p.disconnect(self.client)

    # --- inverse kinematics ------------------------------------------
    def _solve(self, position):
        return p.calculateInverseKinematics(
            self.robot, TOOL_LINK, list(position), self.orientation,
            lowerLimits=self.lower, upperLimits=self.upper,
            jointRanges=[u - l for l, u in zip(self.lower, self.upper)],
            restPoses=REST_POSE, maxNumIterations=100, residualThreshold=1e-5)

    def _command(self, position):
        angles = self._solve(position)
        # Reject solutions outside the joint limits: keep the last good one.
        for i in ARM_JOINTS:
            if not self.lower[i] <= angles[i] <= self.upper[i]:
                return
        for i in ARM_JOINTS:
            p.setJointMotorControl2(self.robot, self.movable[i], p.POSITION_CONTROL,
                                    targetPosition=angles[i], force=87,
                                    maxVelocity=JOINT_MAX_SPEED)
        self._move_fingers()


class ReachTrial:
    """One target. The clock starts the first time control is enabled."""

    def __init__(self, target):
        self.target = target
        self.started = None
        self.inside_since = None
        self.error = float("nan")
        self.elapsed = 0.0
        self.tracking_losses = 0
        self.lost_time = 0.0
        self.enable_presses = 0

    def start(self, now):
        if self.started is None:
            self.started = now

    def update(self, tool, now):
        """Returns None while running, then "success" or "timeout"."""
        self.error = math.dist(tool, (self.target[0], self.target[1], TOOL_Z))
        if self.started is None:
            return None
        self.elapsed = now - self.started
        if self.error > REACH_RADIUS:
            self.inside_since = None
        elif self.inside_since is None:
            self.inside_since = now
        if (self.inside_since is not None and now - self.inside_since >= DWELL_TIME
                and self.elapsed <= TIME_LIMIT):
            return "success"
        if self.elapsed >= TIME_LIMIT:
            return "timeout"
        return None


LOG_FIELDS = ["timestamp", "mode", "participant", "run", "target_number",
              "target_x", "target_y", "result", "success", "completion_time_s",
              "final_error_cm", "tracking_losses", "tracking_lost_s",
              "enable_presses"]


def log_trial(path, trial, result, mode, participant, run, number):
    """Append one reach to the CSV file. result: success/timeout/stopped/aborted."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    new_file = not os.path.exists(path)
    success = result == "success"
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "mode": mode, "participant": participant, "run": run,
            "target_number": number,
            "target_x": trial.target[0], "target_y": trial.target[1],
            "result": result, "success": int(success),
            "completion_time_s": f"{trial.elapsed:.2f}" if success else "",
            "final_error_cm": f"{trial.error * 100:.2f}",
            "tracking_losses": trial.tracking_losses,
            "tracking_lost_s": f"{trial.lost_time:.2f}",
            "enable_presses": trial.enable_presses,
        })
