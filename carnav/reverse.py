"""Is the car backing up? A speed sensor reads the same both ways; the road in the picture does not.

Each point below the horizon gives its own distance travelled (in camera heights), assuming it lies
on the road. Count the points that moved about as far as the speed sensor says, forwards, against
those that moved about as far backwards; traffic, reflections and the hood match neither. Back up
for a second at walking pace and it says so.

Measured with experiments/reverse/detect.py (reversing imitated by swapping the two frames of each
pair; no drive with real reversing on purpose has been recorded).
"""
import numpy as np

THRESHOLD = .5      # |forwards - backwards| / (forwards + backwards) for a frame pair to count
HOLD = 1.0          # seconds of backward pairs before saying so
LEAST = 4           # points needed
MAX_KMH = 25.0      # nobody backs up faster


def point_distances(q, f, cx, cy, foe=(0.0, 0.0)):
    """q: N x 4 pixel tracks. Road distance travelled per point, in camera heights, forwards positive."""
    u0, v0 = (q[:, 0] - cx) / f, (q[:, 1] - cy) / f
    du, dv = (q[:, 2] - q[:, 0]) / f, (q[:, 3] - q[:, 1]) / f
    far = v0 < foe[1] - .03
    yaw, pitch = 0.0, 0.0
    if far.sum() >= 6:                   # distant points move only because the camera turns
        yaw = np.median(du[far] / (1 + u0[far] ** 2))
        pitch = np.median(dv[far] - u0[far] * v0[far] * yaw)
    dv = dv - u0 * v0 * yaw - (1 + v0 ** 2) * pitch
    du = du - (1 + u0 ** 2) * yaw
    u, v = u0 - foe[0], v0 - foe[1]
    near = (v > .10) & (np.abs(u) < 2.2 * v)
    near &= np.hypot(du, dv) > .5 / f    # the hood and dirt on the glass do not move
    if near.sum() < LEAST:
        return np.zeros(0)
    return dv[near] / (v[near] * (v[near] + dv[near]).clip(.05))     # 1/y0 - 1/y1, per point


class Detector:
    def __init__(self):
        self.acc, self.reversing = 0.0, False

    def step(self, z, ms, dt, height):
        """z: point_distances of one frame pair covering dt seconds; ms: speed sensor. True: reversing."""
        kmh = ms * 3.6
        if kmh < .5:                     # stopped: the next move may be either way
            self.acc, self.reversing = 0.0, False
            return False
        ratio = z / (max(kmh, 3.0) / 3.6 * dt / height)
        forwards = int(((ratio > .5) & (ratio < 2.0)).sum())
        backwards = int(((ratio < -.5) & (ratio > -2.0)).sum())
        total = forwards + backwards
        if total >= LEAST and abs(forwards - backwards) > THRESHOLD * total:
            self.acc = float(np.clip(self.acc + (dt if backwards > forwards else -dt), -HOLD, HOLD))
        if kmh > MAX_KMH:
            self.acc, self.reversing = -HOLD, False
        elif self.acc >= HOLD - 1e-9:
            self.reversing = True
        elif self.acc <= 0:
            self.reversing = False
        return self.reversing
