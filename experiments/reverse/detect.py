"""Can the direction of travel (forward / reverse) be read from the tracks?

Forward: road points move down the picture. Reverse: up. Pitch bumps move far and near points alike,
so the far points' vertical flow is subtracted. A reversed frame pair (p0 <-> p1) has exactly the
geometry of backing up, so it stands in for reversing, which the data does not contain.

usage: detect.py SET [--horizon PIXELS]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from eval import records   # noqa: E402


def measure(q, cy, f, cx):
    """Signed road motion in camera heights per frame pair, or nan. Positive is forward."""
    u0, v0 = (q[:, 0] - cx) / f, (q[:, 1] - cy) / f
    du, dv = (q[:, 2] - q[:, 0]) / f, (q[:, 3] - q[:, 1]) / f
    far = v0 < -.03
    yaw, pitch = 0.0, 0.0
    if far.sum() >= 6:                   # distant points move only because the camera turns
        yaw = np.median(du[far] / (1 + u0[far] ** 2))
        pitch = np.median(dv[far] - u0[far] * v0[far] * yaw)
    near = (v0 > .10) & (np.abs(u0) < 2.2 * v0)
    dv = dv - u0 * v0 * yaw - (1 + v0 ** 2) * pitch
    du = du - (1 + u0 ** 2) * yaw
    near &= np.hypot(du, dv) > .5 / f    # the hood and dirt on the glass do not move
    if near.sum() < 6:
        return np.zeros(0)
    return dv[near] / (v0[near] * (v0[near] + dv[near]).clip(.05))     # 1/y0 - 1/y1, per point


def series(rec, swap):
    f, cx, cy = rec["cam"]
    ends = np.cumsum(rec["n"])
    out = [None] * len(rec["n"])
    for i, (a, b) in enumerate(zip(ends - rec["n"], ends)):
        q = rec["q"][a:b]
        if swap:
            q = q[:, [2, 3, 0, 1]]
        out[i] = measure(q, cy, f, cx)
    return out


class Detector:
    """Says 'reversing' after the road has clearly moved backwards for a while, at low speed.

    Points are counted, not averaged: those that move about as far as the speed sensor says, forwards,
    against those that move about as far backwards. Traffic and reflections match neither."""
    def __init__(self, thr, hold, height, least=4):
        self.thr, self.hold, self.height, self.least = thr, hold, height, least
        self.acc, self.rev = 0.0, False

    def step(self, z, kmh, dt):
        if kmh < .5:                     # stopped: the next move may be either way
            self.acc, self.rev = 0.0, False
            return False
        want = max(kmh, 3.0) / 3.6 * dt / self.height
        ratio = z / want
        fwd = int(((ratio > .5) & (ratio < 2.0)).sum())
        back = int(((ratio < -.5) & (ratio > -2.0)).sum())
        if fwd + back >= self.least and abs(fwd - back) > self.thr * (fwd + back):
            self.acc = float(np.clip(self.acc + (dt if back > fwd else -dt), -self.hold, self.hold))
        if kmh > 25:                     # nobody reverses this fast
            self.acc, self.rev = -self.hold, False
        elif self.acc >= self.hold - 1e-9:
            self.rev = True
        elif self.acc <= 0:
            self.rev = False
        return self.rev


def main():
    for name in records.names_for(sys.argv[1]):
        r = records.load(name)
        v = np.interp(r["t"], r["speed_t"], r["speed_v"]) * 3.6
        fwd, back = series(r, False), series(r, True)
        slow = (v > 3) & (v < 20)
        line = f"{name:18s} slow {r['dt'][slow].sum():5.0f} s"
        h = float(r["height"])
        for thr, hold, least in ((.3, .5, 4), (.5, .5, 4), (.5, 1.0, 4), (.5, .5, 8)):
            det = Detector(thr, hold, h, least)
            false = sum(det.step(m, s, d) * d for m, s, d in zip(fwd, v, r["dt"]))
            det = Detector(thr, hold, h, least)
            out = np.array([det.step(m, s, d) for m, s, d in zip(back, v, r["dt"])])
            found = r["dt"][out & slow].sum() / max(r["dt"][slow].sum(), 1e-9)
            line += f" | {thr}/{hold}/{least}: false {false:5.1f} s, found {100 * found:3.0f}%"
        print(line)


if __name__ == "__main__":
    main()
