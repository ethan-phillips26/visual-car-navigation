"""The running navigator: feed it frames, speed and gyro samples with time stamps; it keeps the position.

All times are seconds on one monotonic clock. Call order: add_speed / add_gyro as samples arrive,
then add_frame for each camera frame (10 per second), or tick(t) every 0.1 s without a camera.
Both return an Estimate once a step has been made, else None.

Speed comes from an OBD adapter if there is one, otherwise from the camera (much less accurate).
Turning comes from the gyro held by the camera if there is a gyro, otherwise from the camera alone.
"""
import json
import os
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from . import filter as pf
from . import fusion, reverse, solver, speed, tracker
from .geo import compass_to_heading, heading_to_compass

D = np.radians
WANT_F = 455.0      # the solver was developed with about this focal length in pixels
STEP = 0.1          # seconds between the two frames of a pair


@dataclass
class Camera:
    """Intrinsics of the frames handed to add_frame (full size, pixels)."""
    f: float
    cx: float
    cy: float
    dist: tuple = ()        # OpenCV distortion coefficients, if the lens needs them
    height: float = 1.2     # camera above the road, m (only matters without an OBD speed)


@dataclass
class Estimate:
    t: float
    lat: float
    lon: float
    compass: float      # degrees clockwise from north
    speed: float        # m/s used for this step
    spread: float       # uncertainty, m: how far the independent filters disagree (at least their own spread)
    fit: float          # running log-likelihood of the path on the roads (0 is perfect)


class Navigator:
    def __init__(self, roadmap, start_latlon, start_compass, camera=None, use_obd=True, use_gyro=True,
                 gyro_zero=None, p0=10.0, h0=5.0, seed=0, particles=pf.BANK_PARTICLES, bank=pf.BANK,
                 camera_every=1, speed_factor=None):
        """speed_factor: true distance / OBD distance as learned on earlier drives (see `speed_factor`)."""
        if camera is None and not (use_obd and use_gyro):
            raise ValueError("without a camera both an OBD speed and a gyro are needed")
        self.map = roadmap
        self.camera = camera
        self.use_obd, self.use_gyro = use_obd, use_gyro
        self.camera_every = max(int(camera_every), 1)
        params = dict(n=particles, p0=p0, h0=h0)
        if not use_obd:
            params.update(sscale=.05, rw_scale=.003)
        if not use_gyro:
            params.update(tgain=.12)
        if use_obd and speed_factor:
            params.update(scale0=float(np.clip(speed_factor, .9, 1.1)), sscale=.008)
        self._factor = speed_factor if use_obd else None
        self.driven = 0.0
        start = roadmap.local.xy([start_latlon[0]], [start_latlon[1]])[0]
        heading = None if start_compass is None else compass_to_heading(start_compass)
        self.filter = pf.FilterBank(roadmap, start, heading, pf.Params(**params),
                                    seed=seed, k=bank)
        self.fusion = None
        if use_gyro:
            kw = {} if gyro_zero is None else dict(zero=gyro_zero, zero_sig=D(.15))
            self.fusion = fusion.GyroFusion(**kw)
        self.speeds = deque(maxlen=50)      # (t, m/s)
        self.gyros = deque(maxlen=4000)     # (t, rad/s, left positive)
        self.scale = self.ego = self.trk = None
        self.prev = None                    # (t, small image)
        self.last_t = None
        self.pairs = 0
        self.cam_speed = 0.0
        self.reverse = reverse.Detector()   # only with an OBD speed, which has no sign

    # ---- inputs ----
    def add_speed(self, t, ms):
        self.speeds.append((t, float(ms)))

    def add_gyro(self, t, rate):
        self.gyros.append((t, float(rate)))

    def add_frame(self, t, gray):
        """gray: full-size greyscale frame. Frames closer together than 0.07 s are ignored."""
        if self.camera is None:
            return self.tick(t)
        if self.prev is not None and t - self.prev[0] < .07:
            return None
        small = self._shrink(gray)
        if not self.use_gyro and self.prev is not None and t - self.prev[0] >= .15:
            # Without a gyro the turn over a gap has to come from the pair that follows it, so the first
            # frame after a gap only primes that pair; its turn rate is then applied to the whole gap.
            self.prev = (t, small)
            return None
        prev, self.prev = self.prev, (t, small)
        if prev is None:
            self.last_t = t
            return None
        pair = None
        if t - prev[0] < .15:           # a proper pair; after a gap the frame only starts the next one
            self.pairs += 1
            if self.pairs % self.camera_every == 0 or not self.use_gyro:
                pair = self._solve(prev, (t, small))
        return self._advance(t, pair)

    def tick(self, t):
        if self.last_t is None:
            self.last_t = t
            return None
        if t - self.last_t < STEP - 1e-3:
            return None
        return self._advance(t, None)

    # ---- internals ----
    def _shrink(self, gray):
        if self.scale is None:
            c = self.camera
            self.scale = min(WANT_F / c.f, 1.0)
            h, w = gray.shape
            self.size = (int(round(w * self.scale)), int(round(h * self.scale)))
            self.K = np.array([[c.f * self.scale, 0, c.cx * self.scale], [0, c.f * self.scale, c.cy * self.scale],
                               [0, 0, 1.0]])
            self.ego = solver.Ego(self.K[0, 0], self.K[0, 2], self.K[1, 2])
            self.trk = tracker.Tracker((self.size[1], self.size[0]))
        if (gray.shape[1], gray.shape[0]) == self.size:
            return gray
        return cv2.resize(gray, self.size, interpolation=cv2.INTER_AREA)

    def _speed_at(self, t):
        """Latest reading not from the future; None if older than 1.5 s."""
        for ts, v in reversed(self.speeds):
            if ts <= t + 1e-6:
                return v if t - ts < 1.5 else None
        return None

    def _solve(self, prev, cur):
        q = self.trk.track(prev[1], cur[1])
        if self.camera.dist and len(q):
            d = np.asarray(self.camera.dist, float)
            for k in (0, 2):
                q[:, k:k + 2] = cv2.undistortPoints(
                    q[:, k:k + 2].reshape(-1, 1, 2), self.K, d, P=self.K,
                    criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-6)).reshape(-1, 2)
        dt = cur[0] - prev[0]
        hint = None
        if self.use_obd:
            v = self._speed_at(cur[0])
            hint = None if v is None else v * dt
            if v is not None:
                z = reverse.point_distances(q, self.K[0, 0], self.K[0, 2], self.K[1, 2], self.ego.foe)
                self.reverse.step(z, v, dt, self.camera.height)
        yaw, dh, quality = self.ego.step(q.astype(float), hint)
        self.cam_speed = dh * self.camera.height / dt
        return yaw * STEP / dt, quality, dt

    def _advance(self, t, pair):
        dt = t - self.last_t
        if dt <= 0:
            return None
        self.last_t = t
        dt_used = min(dt, 2.0)
        if self.use_obd:
            v = self._speed_at(t)
            if v is None:      # adapter silent: fall back to the camera, else assume stopped
                v = self.cam_speed if self.camera is not None else 0.0
            dist = float(speed.obd_distance(v, dt_used))
        else:
            v = self.cam_speed
            dist = v * dt_used
            dist = 0.0 if dist < .02 else dist
        # camera turn over this step (the pair covers STEP of it)
        cam_yaw, quality = (pair[0] * dt_used / STEP, pair[1]) if pair else (0.0, 0.0)
        if self.use_gyro:
            samples = [w for ts, w in self.gyros if t - dt_used < ts <= t + 1e-6]
            if samples:
                yaw = self.fusion.step(float(np.mean(samples)), dt_used, dist, cam_yaw, quality)
            else:              # gyro silent
                yaw = cam_yaw
        else:
            yaw = cam_yaw if pair else 0.0
        self.driven += dist
        if self.reverse.reversing:
            dist = -dist
        x, y, h, sd, fit = self.filter.step(dist, yaw, dt=dt_used)
        # remember the speed correction once enough road has been matched and the filters agree
        if self.use_obd and self.driven > 3000 and sd < 40:
            f = [m.fsc for m in self.filter.filters if m.fsc is not None]
            if f:
                self._factor = float(np.clip(np.mean(f), .9, 1.1))
        lat, lon = self.map.local.latlon(x, y)
        return Estimate(t, float(lat), float(lon), float(heading_to_compass(h)), v, float(sd), float(fit))

    def set_map(self, roadmap):
        """Swap in another window of the same map (same reference point)."""
        self.map = roadmap
        self.filter.set_map(roadmap)

    def guess_gyro_zero(self, zero, sig=D(.5)):
        """A gyro zero that is only a hint (from last time): the first quiet stop may replace it."""
        if self.fusion is not None:
            self.fusion.b, self.fusion.P = zero, sig ** 2

    @property
    def gyro_zero(self):
        return None if self.fusion is None else self.fusion.b

    @property
    def speed_factor(self):
        """True distance / OBD distance for this car, or None if not known yet. Store it for next time."""
        return self._factor


def save_state(path, est, gyro_zero, speed_factor=None):
    """Where the car is now, so the next start needs no input."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(dict(lat=est.lat, lon=est.lon, compass=est.compass, spread=est.spread, gyro_zero=gyro_zero,
                       speed_factor=speed_factor), f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_state(path):
    with open(path) as f:
        return json.load(f)
