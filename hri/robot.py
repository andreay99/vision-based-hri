"""Two PyBullet DIRECT clients: one dynamic Panda, one invisible IK verification model."""

import math, time
import numpy as np
import pybullet as p, pybullet_data
from .core import HOME, dist


class Panda:
    def __init__(self):
        self.c = p.connect(p.DIRECT)
        self.k = p.connect(p.DIRECT)
        self.rejections = 0
        self.orientation = p.getQuaternionFromEuler([math.pi, 0, 0])
        self.dt = 1 / 240
        self.debt = 0
        self.seed = [0, -0.45, 0, -2.35, 0, 1.95, 0.78]
        self.ids = []
        for client in [self.c, self.k]:
            p.setAdditionalSearchPath(
                pybullet_data.getDataPath(), physicsClientId=client
            )
            asset = p.loadURDF(
                "franka_panda/panda.urdf", useFixedBase=True, physicsClientId=client
            )
            self.ids.append(asset)
            for j, a in enumerate(self.seed):
                p.resetJointState(asset, j, a, physicsClientId=client)
        self.r, self.v = self.ids
        self.limits = [
            p.getJointInfo(self.v, i, physicsClientId=self.k)[8:10] for i in range(7)
        ]
        p.setGravity(0, 0, -9.81, physicsClientId=self.c)
        p.setTimeStep(self.dt, physicsClientId=self.c)
        p.loadURDF("plane.urdf", [0, 0, -0.005], physicsClientId=self.c)
        vs = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.016,
            rgbaColor=[0.98, 0.30, 0.06, 1],
            physicsClientId=self.c,
        )
        self.marker = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=vs,
            basePosition=[0, 0, -2],
            physicsClientId=self.c,
        )
        self.reset()

    def solve(self, xy):
        goal = [*xy, HOME[2]]
        vals = p.calculateInverseKinematics(
            self.v,
            11,
            goal,
            self.orientation,
            maxNumIterations=110,
            residualThreshold=1e-6,
            physicsClientId=self.k,
        )[:7]
        if not all(
            math.isfinite(v) and lo <= v <= hi for v, (lo, hi) in zip(vals, self.limits)
        ):
            return None
        for i, v in enumerate(vals):
            p.resetJointState(self.v, i, v, physicsClientId=self.k)
        fk = p.getLinkState(
            self.v, 11, computeForwardKinematics=1, physicsClientId=self.k
        )
        if (
            dist(fk[4], goal) > 0.01
            or abs(sum(a * b for a, b in zip(fk[5], self.orientation))) < 0.999
        ):
            return None
        return vals

    def reset(self):
        for i, v in enumerate(self.seed):
            p.resetJointState(self.v, i, v, physicsClientId=self.k)
        q = self.solve(HOME[:2])
        if q is None:
            raise ValueError("Home pose not feasible")
        self.last = q
        self.debt = 0.0
        for i, v in enumerate(q):
            p.resetJointState(self.r, i, v, physicsClientId=self.c)
        for j in [9, 10]:
            p.resetJointState(self.r, j, 0.04, physicsClientId=self.c)
        self.move(HOME[:2], 0.04, 1 / 30)

    def target(self, goal):
        p.resetBasePositionAndOrientation(
            self.marker, goal or (0, 0, -2), [0, 0, 0, 1], physicsClientId=self.c
        )

    def move(self, xy, opening, dt):
        q = self.solve(xy)
        if q is not None:
            self.last = q
        else:
            self.rejections += 1
        p.setJointMotorControlArray(
            self.r,
            list(range(7)),
            p.POSITION_CONTROL,
            targetPositions=self.last,
            forces=[87, 87, 87, 87, 12, 12, 12],
            physicsClientId=self.c,
        )
        p.setJointMotorControlArray(
            self.r,
            [9, 10],
            p.POSITION_CONTROL,
            targetPositions=[opening] * 2,
            forces=[20, 20],
            physicsClientId=self.c,
        )
        self.command_time = time.monotonic()  # after both motor-command submissions
        self.debt += min(0.10, max(0, dt))
        while self.debt + 1e-12 >= self.dt:
            p.stepSimulation(physicsClientId=self.c)
            self.debt -= self.dt
        return self.pos()

    def pos(self):
        return tuple(
            p.getLinkState(
                self.r, 11, computeForwardKinematics=1, physicsClientId=self.c
            )[4]
        )

    def aperture(self):
        return sum(
            p.getJointState(self.r, j, physicsClientId=self.c)[0] for j in [9, 10]
        )

    def render(self, w=448, h=320):
        view = p.computeViewMatrix([0.95, -1.25, 1.03], [0.27, 0, 0.37], [0, 0, 1])
        proj = p.computeProjectionMatrixFOV(43, w / h, 0.03, 4)
        im = p.getCameraImage(
            w,
            h,
            viewMatrix=view,
            projectionMatrix=proj,
            renderer=p.ER_TINY_RENDERER,
            shadow=0,
            physicsClientId=self.c,
        )
        return np.asarray(im[2], dtype=np.uint8).reshape(h, w, 4)[:, :, :3].copy()

    def close(self):
        for c in (self.c, self.k):
            if p.isConnected(c):
                p.disconnect(c)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
