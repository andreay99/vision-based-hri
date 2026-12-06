"""Geometry, mapping and interlocks. No camera or robot dependencies here."""

from dataclasses import dataclass
import math, statistics

LABELS = ("LEFT", "RIGHT", "UP", "DOWN", "PALM", "FIST", "V")
DIRECTIONS = {"LEFT": (-1, 0), "RIGHT": (1, 0), "UP": (0, 1), "DOWN": (0, -1)}
HOME = (0.475, 0.0, 0.4)
TARGETS = [(x, y, 0.4) for y in (-0.12, 0.12) for x in (0.38, 0.475, 0.57)]
BOUNDS = ((0.35, 0.60), (-0.16, 0.16))
SPEED, TTL, RADIUS, DWELL, TIMEOUT = 0.12, 0.25, 0.03, 0.5, 20.0


def clamp(x, a, b):
    return min(b, max(a, x))


def norm(v):
    return math.sqrt(sum(t * t for t in v))


def dist(a, b):
    return math.dist(a, b)


def angle(a, b):
    m = norm(a) * norm(b)
    return (
        math.degrees(math.acos(clamp(sum(x * y for x, y in zip(a, b)) / m, -1, 1)))
        if m > 1e-9
        else 0.0
    )


def vec(a, b):
    return tuple(y - x for x, y in zip(a, b))


def finite(points):
    return all(math.isfinite(float(v)) for pt in points for v in pt)


def bounded(xy):
    return tuple(clamp(v, *ran) for v, ran in zip(xy, BOUNDS))


def advance(a, b, dt):
    x, y = bounded(b)
    dx, dy = x - a[0], y - a[1]
    length = math.hypot(dx, dy)
    t = min(1.0, SPEED * min(0.10, max(0.0, dt)) / max(length, 1e-12))
    return (a[0] + t * dx, a[1] + t * dy)


def classify(hand, aspect=1.0):
    """21 normalized landmarks (display x/y, relative z); directions in displayed image."""
    if (
        not hand
        or len(hand) != 21
        or not finite(hand)
        or not math.isfinite(aspect)
        or aspect <= 0
    ):
        return "UNKNOWN"
    pts = [(p[0], p[1] * aspect, p[2] * 0.65) for p in hand]
    scale = dist(pts[0], pts[9])
    if scale < 0.025:
        return "UNKNOWN"
    ext = []
    for a, b, c, d in [
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20),
    ]:
        straight = angle(vec(pts[b], pts[a]), vec(pts[b], pts[d]))
        growth = dist(pts[a], pts[d]) / max(1e-9, dist(pts[a], pts[b]))
        ext.append(
            straight >= 145
            and growth > 1.50
            and dist(pts[0], pts[d]) > dist(pts[0], pts[b]) * 1.04
        )
    if all(ext):
        return "PALM"
    if not any(ext):
        thumb_only = (
            dist(pts[4], pts[5]) > 1.0 * scale and dist(pts[4], pts[0]) > 1.45 * scale
        )
        loose_index = dist(pts[8], pts[5]) > 0.46 * scale
        return "UNKNOWN" if thumb_only or loose_index else "FIST"
    if ext == [True, True, False, False] and dist(pts[8], pts[12]) > 0.28 * scale:
        return "V"
    if ext == [True, False, False, False]:
        dx, dy = pts[8][0] - pts[5][0], pts[8][1] - pts[5][1]
        if max(abs(dx), abs(dy)) < 0.45 * scale or min(abs(dx), abs(dy)) > 0.85 * max(
            abs(dx), abs(dy)
        ):
            return "UNKNOWN"
        return (
            ("RIGHT" if dx > 0 else "LEFT")
            if abs(dx) > abs(dy)
            else ("DOWN" if dy > 0 else "UP")
        )
    return "UNKNOWN"


class Stable:
    def __init__(self, n=3):
        self.n = n
        self.last = "UNKNOWN"
        self.count = 0

    def put(self, k):
        self.count = self.count + 1 if k == self.last else 1
        self.last = k
        return k if k in LABELS and self.count >= self.n else "UNKNOWN"


class PoseMap:
    def __init__(self, n=12):
        self.n = n
        self.reset()

    def reset(self):
        self.samples = []
        self.neutral = None
        self.last = None

    def relative(self, pts, aspect):
        if (
            not pts
            or len(pts) != 33
            or not finite([pts[i] for i in (11, 12, 14, 16)])
            or aspect <= 0
        ):
            return None
        l, s, e, w = [pts[i] for i in (11, 12, 14, 16)]
        if min(p[3] for p in (l, s, e, w)) < 0.55:
            return None
        width = math.hypot(l[0] - s[0], (l[1] - s[1]) * aspect)
        if width < 0.075:
            return None
        return ((w[0] - s[0]) / width, (w[1] - s[1]) * aspect / width)

    def put(self, pts, aspect):
        rel = self.relative(pts, aspect)
        if rel is None:
            self.last = None
            if self.neutral is None:
                self.samples = []
            return None
        if self.neutral is None:
            self.samples.append(rel)
            if len(self.samples) < self.n:
                return None
            self.neutral = tuple(
                statistics.median(s[i] for s in self.samples) for i in range(2)
            )
        xy = bounded(
            (
                HOME[0] + (rel[0] - self.neutral[0]) * 0.15,
                HOME[1] - (rel[1] - self.neutral[1]) * 0.16,
            )
        )
        self.last = (
            xy
            if self.last is None
            else tuple(0.4 * b + 0.6 * a for a, b in zip(self.last, xy))
        )
        return self.last


@dataclass
class Input:
    mode: str
    time: float
    valid: bool
    label: str = "UNKNOWN"
    xy: tuple | None = None


class Controller:
    def __init__(self):
        self.ref = HOME[:2]
        self.mode = None
        self.lock = True
        self.stopped = False
        self.event = None
        self.opening = 0.04
        self.events = 0
        self.status = "release enable"

    def stop(self):
        self.stopped = True
        self.lock = True
        self.event = None

    def reset_stop(self, enabled):
        if not enabled:
            self.stopped = False
            self.lock = True

    def update(self, s, now, dt, enabled):
        def hold(reason):
            self.event = None
            self.status = reason
            return self.ref

        if self.mode != s.mode:
            self.mode = s.mode
            self.lock = True
            self.event = None
        if self.stopped:
            return hold("STOP latched")
        ok = (
            s.valid
            and s.mode in ("gesture", "motion")
            and math.isfinite(s.time)
            and 0 <= now - s.time <= TTL
        )
        if s.mode == "motion":
            ok = ok and s.xy is not None and len(s.xy) == 2 and finite([s.xy])
        if not ok:
            self.lock = True
            return hold("tracking unavailable / stale")
        if not enabled:
            self.lock = False
            return hold("enable released")
        if self.lock:
            return hold("release, then hold E or Space")
        if s.mode == "gesture":
            if s.label in DIRECTIONS:
                dx, dy = DIRECTIONS[s.label]
                self.ref = advance(
                    self.ref,
                    (self.ref[0] + dx * SPEED * dt, self.ref[1] + dy * SPEED * dt),
                    dt,
                )
                self.event = None
            elif s.label in ("FIST", "V"):
                if s.label != self.event:
                    self.opening = 0.0 if s.label == "FIST" else 0.04
                    self.events += 1
                self.event = s.label
            elif s.label == "UNKNOWN":
                self.status = "unknown: hold"
                return self.ref  # jitter alone must not retrigger a gripper event
            else:
                return hold("palm: hold")
        else:
            self.ref = advance(self.ref, s.xy, dt)
            self.event = None
        self.status = "active"
        return self.ref


class Reach:
    def __init__(self, goal):
        self.goal = goal
        self.held = 0.0
        self.elapsed = 0.0
        self.done = None

    def step(self, p, dt, eligible=True):
        if self.done:
            return self.done
        self.elapsed += dt
        self.held = self.held + dt if eligible and dist(p, self.goal) <= RADIUS else 0.0
        if self.held + 1e-9 >= DWELL:
            self.done = "success"
        elif self.elapsed + 1e-9 >= TIMEOUT:
            self.done = "timeout"
        return self.done


def percentile(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    i = (len(s) - 1) * q
    j = int(i)
    return s[j] + (s[min(j + 1, len(s) - 1)] - s[j]) * (i - j)
