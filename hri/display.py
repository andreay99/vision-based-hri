"""One dashboard used by the live app and video recorder. BGR is the display format."""

import cv2, numpy as np
from .core import BOUNDS, HOME
from .vision import HAND_LINES, POSE_LINES

DARK = (42, 34, 26)
GREEN = (98, 190, 56)
BLUE = (223, 157, 42)
ORANGE = (42, 130, 244)


def txt(im, s, x, y, size=0.55, color=(220, 231, 235), weight=1):
    cv2.putText(
        im,
        str(s),
        (int(x), int(y)),
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        color,
        weight,
        cv2.LINE_AA,
    )


def letterbox(im, w, h):
    oh, ow = im.shape[:2]
    scale = min(w / ow, h / oh)
    nw, nh = max(1, int(ow * scale)), max(1, int(oh * scale))
    out = np.full((h, w, 3), 28, np.uint8)
    out[(h - nh) // 2 : (h - nh) // 2 + nh, (w - nw) // 2 : (w - nw) // 2 + nw] = (
        cv2.resize(im, (nw, nh))
    )
    return out


def dashboard(frame, obs, robot, ctl, goal, trail, tag, detail="", mirror=False):
    w, h = 960, 600
    out = np.full((h, w, 3), DARK, np.uint8)
    txt(out, "TEAM 1  /  VISION-BASED ROBOT CONTROL", 18, 28, 0.66, (245, 245, 245), 2)
    txt(out, tag, 18, 54, 0.53, (220, 233, 232))
    camera = cv2.flip(frame, 1) if mirror else frame.copy()
    ch, cw = camera.shape[:2]
    points = obs.points if obs else []
    lines = HAND_LINES if not obs or obs.sample.mode == "gesture" else POSE_LINES
    for i, j in lines:
        if len(points) <= max(i, j):
            continue
        a, b = points[i], points[j]
        if obs.sample.mode == "motion" and min(a[3], b[3]) < 0.55:
            continue
        ai = (round(a[0] * cw), round(a[1] * ch))
        bi = (round(b[0] * cw), round(b[1] * ch))
        cv2.line(camera, ai, bi, (40, 217, 255), max(2, cw // 280), cv2.LINE_AA)
        cv2.circle(camera, ai, max(2, cw // 175), (82, 228, 87), -1, cv2.LINE_AA)
        cv2.circle(camera, bi, max(2, cw // 175), (82, 228, 87), -1, cv2.LINE_AA)
    out[77:355, 14:465] = letterbox(camera, 451, 278)
    out[77:355, 478:946] = letterbox(
        cv2.cvtColor(robot.render(448, 290), cv2.COLOR_RGB2BGR), 468, 278
    )
    txt(out, "RGB INPUT + DETECTED LANDMARKS", 17, 376, 0.46)
    txt(out, "PYBULLET  /  PANDA", 480, 376, 0.46)
    raw = obs.raw if obs else "no frame"
    stable = obs.sample.label if obs else "-"
    txt(
        out,
        "Tracker: " + raw + "   |   Stable: " + stable,
        18,
        415,
        0.63,
        (250, 250, 250),
        1,
    )
    txt(out, "Control: " + ctl.status, 18, 447, 0.58, (156, 223, 242))
    pt = robot.pos()
    txt(out, f"Tool: ({pt[0]:.3f}, {pt[1]:+.3f}, {pt[2]:.3f}) m", 18, 480, 0.54)
    txt(out, f"Gripper opening: {1000 * robot.aperture():.0f} mm", 18, 507, 0.54)
    txt(out, detail[:84], 18, 565, 0.49, (249, 249, 249))
    x0, y0, x1, y1 = 639, 400, 930, 526
    cv2.rectangle(out, (x0, y0), (x1, y1), (140, 157, 160), 1)

    def p(xy):
        return (
            int(x0 + (xy[0] - 0.35) / 0.25 * (x1 - x0)),
            int(y1 - (xy[1] + 0.16) / 0.32 * (y1 - y0)),
        )

    if len(trail) > 1:
        cv2.polylines(
            out,
            [np.asarray([p(z) for z in trail], np.int32)],
            False,
            BLUE,
            2,
            cv2.LINE_AA,
        )
    if goal:
        gx, gy = p(goal)
        cv2.ellipse(
            out,
            (gx, gy),
            (round((x1 - x0) * 0.03 / 0.25), round((y1 - y0) * 0.03 / 0.32)),
            0,
            0,
            360,
            ORANGE,
            1,
        )
        cv2.drawMarker(out, (gx, gy), ORANGE, cv2.MARKER_CROSS, 14, 2)
    cv2.circle(out, p(pt), 5, (126, 241, 249), -1)
    txt(out, "PLAN VIEW  /  tool path", 640, 548, 0.43)
    return out
