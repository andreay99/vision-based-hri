import contextlib,io
import tempfile, unittest, math, json
from pathlib import Path
import cv2, numpy as np
from hri.core import *
from hri.robot import Panda
from hri.vision import Tracker, illustrative_frame, ROOT
from hri.study import order, schedule, prompts, analyse
from hri.setup import setup


class Interlocks(unittest.TestCase):
    def setUp(self):
        self.c = Controller()

    def s(self, label="RIGHT", t=1.0, mode="gesture", valid=True, xy=None):
        return Input(mode, t, valid, label, xy)

    def step(self, s, enable=True, now=1.0):
        return self.c.update(s, now, 1 / 30, enable)

    def arm(self, s=None):
        self.step(s or self.s(), False)

    def test_held_start_needs_release(self):
        self.assertEqual(self.step(self.s()), HOME[:2])
        self.arm()
        self.assertGreater(self.step(self.s())[0], HOME[0])

    def test_four_directions(self):
        for label, d in DIRECTIONS.items():
            c = Controller()
            s = self.s(label)
            c.update(s, 1, 0.04, False)
            out = c.update(s, 1, 0.04, True)
            for i in range(2):
                self.assertAlmostEqual(out[i] - HOME[i], d[i] * 0.12 * 0.04)

    def test_stale_rearm(self):
        self.arm()
        a = self.step(self.s())
        self.assertEqual(self.step(self.s(t=0)), a)
        self.assertEqual(self.step(self.s()), a)
        self.arm()
        self.assertNotEqual(self.step(self.s()), a)

    def test_missing_or_future(self):
        self.arm()
        for s in [self.s(valid=False), self.s(t=2), self.s(t=float("nan"))]:
            self.assertEqual(self.step(s), HOME[:2])

    def test_mode_change_has_interlock(self):
        self.arm()
        a = self.step(self.s())
        s = self.s(mode="motion", xy=(0.60, 0.16))
        self.assertEqual(self.step(s), a)
        self.arm(s)
        self.assertNotEqual(self.step(s), a)

    def test_estop_persists(self):
        self.arm()
        self.c.stop()
        self.c.reset_stop(True)
        self.assertTrue(self.c.stopped)
        self.assertEqual(self.step(self.s()), HOME[:2])
        self.c.reset_stop(False)
        self.assertEqual(self.step(self.s()), HOME[:2])
        self.arm()
        self.assertNotEqual(self.step(self.s()), HOME[:2])

    def test_open_close_and_edge(self):
        self.arm()
        self.step(self.s("FIST"))
        self.step(self.s("FIST"))
        self.assertEqual((self.c.events, self.c.opening), (1, 0))
        self.step(self.s("V"))
        self.assertEqual((self.c.events, self.c.opening), (2, 0.04))

    def test_jitter_does_not_retrigger_gripper(self):
        self.arm()
        self.step(self.s("FIST"))
        self.step(self.s("UNKNOWN"))
        self.step(self.s("FIST"))
        self.assertEqual(self.c.events, 1)
        self.step(self.s("PALM"))
        self.step(self.s("FIST"))
        self.assertEqual(self.c.events, 2)

    def test_hold_on_ambiguous(self):
        self.arm()
        a = self.step(self.s())
        self.assertEqual(self.step(self.s("UNKNOWN")), a)
        self.assertEqual(self.step(self.s("PALM")), a)

    def test_nonfinite_motion(self):
        s = self.s(mode="motion", xy=(0.58, 0.12))
        self.arm(s)
        self.assertEqual(
            self.step(self.s(mode="motion", xy=(float("nan"), 0.1))), HOME[:2]
        )
        self.assertEqual(self.step(s), HOME[:2])

    def test_diagonal_rate_and_workspace(self):
        a = HOME[:2]
        for i in range(300):
            b = advance(a, (5, -5), 0.04)
            self.assertLessEqual(dist(a, b), 0.00480001)
            a = b
        self.assertEqual(a, (0.60, -0.16))

    def test_no_inertia_from_old_gesture(self):
        f = Stable()
        self.assertEqual(
            [f.put(s) for s in ["RIGHT", "RIGHT", "RIGHT", "LEFT", "LEFT", "LEFT"]],
            ["UNKNOWN", "UNKNOWN", "RIGHT", "UNKNOWN", "UNKNOWN", "LEFT"],
        )


class Signals(unittest.TestCase):
    def test_zero_and_nonfinite(self):
        self.assertEqual(classify([(0, 0, 0)] * 21), "UNKNOWN")
        self.assertEqual(classify([(math.nan, 1, 2)] * 21), "UNKNOWN")

    def test_calibration_scale_and_tracking(self):
        def frame(c=0.4, dx=0.0, scale=1.0):
            a = [(0.0, 0.0, 0.0, 1.0)] * 33
            for i, x, y in [
                (11, -0.12, 0),
                (12, 0.12, 0),
                (14, 0.15, 0.1),
                (16, 0.18 + dx, 0.25),
            ]:
                a[i] = (c + x * scale, 0.3 + y * scale, 0, 1)
            return a

        m = PoseMap(3)
        self.assertIsNone(m.put(frame(), 0.75))
        self.assertIsNone(m.put(frame(), 0.75))
        self.assertEqual(m.put(frame(), 0.75), HOME[:2])
        self.assertAlmostEqual(m.put(frame(0.45, 0, 0.8), 0.75)[0], HOME[0])
        self.assertGreater(m.put(frame(dx=0.10), 0.75)[0], HOME[0])
        a = frame()
        a[14] = (*a[14][:3], 0.1)
        self.assertIsNone(m.put(a, 0.75))

    def test_calibration_restarts_on_loss(self):
        m = PoseMap(3)
        m.samples = [(0.4, 0.4)]
        self.assertIsNone(m.put([], 1))
        self.assertEqual(m.samples, [])

    def test_target_requires_continuous_dwell(self):
        g = TARGETS[0]
        r = Reach(g)
        for i in range(4):
            self.assertIsNone(r.step(g, 0.1))
        r.step(HOME, 0.1)
        self.assertEqual(r.held, 0)
        for i in range(4):
            self.assertIsNone(r.step(g, 0.1))
        self.assertEqual(r.step(g, 0.1), "success")

    def test_timeout(self):
        r = Reach(TARGETS[0])
        for i in range(601):
            r.step(HOME, 1 / 30)
        self.assertEqual(r.done, "timeout")

    def test_counterbalancing(self):
        self.assertEqual(order("P01"), order("P02")[::-1])
        self.assertEqual(len(set(schedule("P01"))), 12)
        self.assertEqual(CounterLocal(prompts("P02")), {k: 5 for k in LABELS})

    def test_study_includes_failures_and_missing(self):
        from hri.study import append

        with tempfile.TemporaryDirectory() as dd, contextlib.redirect_stdout(io.StringIO()):
            base = Path(dd)
            folder = base / "P99"
            for j, status in enumerate(("success", "timeout", "aborted"), 1):
                append(
                    folder / "reaches.csv",
                    dict(
                        pid="P99",
                        mode="gesture",
                        repeat=1,
                        target=j,
                        status=status,
                        seconds=1 if j == 1 else 20,
                        error_mm=j,
                        unintended=0,
                        losses=1,
                    ),
                )
            for j, obs in enumerate(("UP", "NO_HAND", "ABORTED")):
                append(
                    folder / "gestures.csv",
                    dict(
                        pid="P99", attempt=j + 1, expected="UP", observed=obs, seconds=2
                    ),
                )
            result = analyse(base)
            self.assertEqual(result["by_person"][0]["started"], 3)
            self.assertAlmostEqual(
                result["by_person"][0]["success_rate_started"], 1 / 3
            )
            self.assertAlmostEqual(result["human_label_accuracy_all_started"], 1 / 3)
            self.assertEqual(result["paired_complete_blocks"], [])

    def test_no_user_data(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(analyse(d)["human_participants_with_reaches"], 0)


class Integration(unittest.TestCase):
    def test_real_photo_through_tracker_to_motion(self):
        img = illustrative_frame(
            cv2.imread(str(ROOT / "media/digits/example_1.jpg")), -90
        )
        ctl = Controller()
        with Tracker("gesture") as m, Panda() as p:
            home = p.pos()
            for i in range(12):
                a = m.frame(img, i * 0.05)
                ctl.update(a.sample, i * 0.05, 0.05, i > 0)
                p.move(ctl.ref, ctl.opening, 0.05)
            self.assertEqual(a.sample.label, "RIGHT")
            self.assertGreater(p.pos()[0] - home[0], 0.035)

    def test_grip_physics(self):
        with Panda() as p:
            for _ in range(20):
                p.move(HOME[:2], 0, 1 / 30)
            self.assertLess(p.aperture(), 0.005)
            for _ in range(20):
                p.move(HOME[:2], 0.04, 1 / 30)
            self.assertGreater(p.aperture(), 0.075)

    def test_simulator_rejects_unreachable(self):
        with Panda() as p:
            ref = p.pos()
            a = p.rejections
            p.move((9, 9), 0.04, 0.03)
            self.assertEqual(p.rejections, a + 1)
            self.assertLess(dist(ref, p.pos()), 0.005)

    def test_model_integrity(self):
        setup(True)


def CounterLocal(xs):
    from collections import Counter

    return dict(Counter(xs))
