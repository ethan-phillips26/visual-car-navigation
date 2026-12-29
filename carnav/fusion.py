"""Gyro + camera turn fusion, one step at a time (causal).

The gyro does the turning; the camera and quiet stops hold the gyro's zero.
"Stopped" needs zero distance AND a quiet gyro, because an OBD speed of 0 also covers creeping.
Same as ev.fuse in experiments/us/code.
"""
from collections import deque

import numpy as np

D = np.radians


class GyroFusion:
    def __init__(self, zero=None, zero_sig=D(6.0), cam_sig=D(5.0)):
        """zero: gyro zero (rad/s) if already calibrated, e.g. while parked at start-up."""
        self.b = 0.0 if zero is None else zero   # gyro zero estimate, rad/s
        self.P = zero_sig ** 2                   # its variance
        self.first = zero is None                # the first quiet stop may move it any distance
        # Camera turn-rate noise per step, rad/s. Far above the frame-to-frame noise on purpose: camera errors
        # last several seconds, and 5 deg/s (was 1.2) stops one bad stretch at night from moving the zero.
        self.cam_sig = cam_sig
        self.g = deque(maxlen=10)
        self.d = deque(maxlen=10)
        self.noise = None       # typical spread of this gyro's readings while the car stands, rad/s
        self.standing = 0       # consecutive quiet steps

    def step(self, rate, dt, dist, cam_yaw=0.0, cam_quality=0.0):
        """rate: gyro turn rate rad/s (left positive). Returns the turn over this step, rad."""
        self.P += D(.03) ** 2 * dt
        self.g.append(rate)
        self.d.append(dist)
        quiet = False
        w = None
        if len(self.g) == 10 and all(x <= 0 for x in self.d):
            w = np.array(self.g)
            spread = w.std()
            # "Quiet" is relative to the sensor: a noisy chip or an idling engine must not switch this off.
            self.noise = spread if self.noise is None else self.noise + .02 * (spread - self.noise)
            quiet = spread < min(max(D(.2), 1.6 * self.noise), D(1.5))
        # A turn seen by the camera means the car is creeping round something, not standing.
        self.standing = self.standing + 1 if quiet and (cam_quality == 0 or cam_yaw == 0) else 0
        # A reading far from the known zero is doubted, unless the car has plainly stood still for 10 s:
        # otherwise one bad calibration would make every later stop be ignored for good.
        if quiet and (self.first or abs(w.mean() - self.b) < D(1.0) or self.standing >= 100):
            R = D(.15) ** 2
            z = w.mean()
            self.first = False
        else:
            c = cam_yaw / dt
            z = rate - c
            R = (self.cam_sig + .15 * abs(c)) ** 2 / max(cam_quality, .05) ** 2
            if dist <= .1 or cam_quality < .25:
                R = np.inf
            else:  # doubtful readings count less, but are never shut out
                R *= max(1.0, (z - self.b) ** 2 / (4 * (self.P + R))) ** 2
        if np.isfinite(R):
            K = self.P / (self.P + R)
            self.b += K * (z - self.b)
            self.P *= 1 - K
        r = rate - self.b
        return 0.0 if quiet or (dist <= 0 and abs(r) < D(.7)) else r * dt
