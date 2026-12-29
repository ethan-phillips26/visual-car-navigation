#!/usr/bin/env python3
"""The program that runs in the car: camera + OBD speed + gyro + road map -> "lat,lon" lines.

    tools/navigate.py --map home.npz --rig rig.json --state state.json --log-dir logs \\
        | scripts/phone_location.py
    tools/navigate.py --state state.json --set-start LAT LON HEADING   # where the car is now
    tools/navigate.py --map MAP --replay DRIVE            # a recording, as fast as possible
    tools/navigate.py --map MAP --fake DRIVE              # a recording through stand-in hardware, real time
    tools/navigate.py --map MAP --phone --start-gps --view  # live from the iPhone app over USB

Only "lat,lon" lines go to standard output. Messages go to standard error and the log folder.
The start position comes from --start, else from the state file saved while driving.
--set-start also works while the program is running: it starts over from the given position.
--map is Overpass JSON or a compact map from tools/get_map.py. --rig is camera.json from
tools/calibrate.py.

NOT TESTED ON A PI OR IN A CAR.
"""
import argparse
import heapq
import json
import math
import os
import signal
import stat
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from carnav import drive, live, phone, roadmap, sensors, view   # noqa: E402
from carnav.geo import Local                          # noqa: E402

D = math.radians

# =====================================================================================================
# Output, logs
# =====================================================================================================

class Output:
    """The position lines. Never blocks: if the reader stalls, lines are dropped."""

    def __init__(self, fd):
        self.fd = fd
        mode = os.fstat(fd).st_mode
        if stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode):
            os.set_blocking(fd, False)
        self.dropped = 0

    def line(self, lat, lon):
        try:
            os.write(self.fd, f"{lat:.6f},{lon:.6f}\n".encode())
        except BlockingIOError:
            self.dropped += 1


class Logs:
    """run_NNNN.txt (messages) and run_NNNN.csv (one row per step) in the log folder."""

    COLUMNS = ("t", "lat", "lon", "compass", "speed", "spread", "fit", "out_lat", "out_lon", "kmh",
               "gyro_dps", "frames", "dropped", "step_ms")

    def __init__(self, folder):
        self.txt = self.csv = None
        if folder:
            os.makedirs(folder, exist_ok=True)
            taken = [int(n[4:8]) for n in os.listdir(folder) if n[:4] == "run_" and n[4:8].isdigit()]
            stem = f"{folder}/run_{max(taken, default=0) + 1:04d}"
            self.txt = open(stem + ".txt", "w", buffering=1)
            self.csv = drive.CsvWriter(stem + ".csv", self.COLUMNS)
            self.path = stem

    def message(self, msg):
        line = f"{time.monotonic():10.1f} {msg}"
        print(line, file=sys.stderr, flush=True)
        if self.txt:
            self.txt.write(line + "\n")

    def row(self, *values):
        if self.csv:
            self.csv.row(*values)

    def sync(self):
        for f in (self.txt, self.csv):
            if f:
                os.fsync(f.fileno())

    def close(self):
        for f in (self.txt, self.csv):
            if f:
                f.close()


# =====================================================================================================
# Road map, a window at a time
# =====================================================================================================

class Roads:
    """The RoadMap near the car. Compact maps are built a window at a time, ahead of need."""

    def __init__(self, path, local, start, radius, log, background=True):
        self.path, self.local, self.radius, self.log, self.background = path, local, radius * 1000, log, background
        self.compact = str(path).endswith(".npz")
        self.thread = self.new = None
        if self.compact:
            self.store = roadmap.CompactMap(path)
            self.centre = local.xy([start[0]], [start[1]])[0]
            self.map = roadmap.RoadMap.from_compact(self.store, local, start[0], start[1], self.radius)
        else:
            self.map = roadmap.RoadMap.from_overpass(path, local)
        d, _ = self.map.t2.query(local.xy([start[0]], [start[1]])[0])
        if d > 100:
            log(f"WARNING: the nearest road in the map is {d:.0f} m from the start position")

    def covers(self, lat, lon):
        """Is there map all round this place?"""
        if not self.compact:
            return True
        here = self.local.xy([lat], [lon])[0]
        return bool(np.abs(here - self.centre).max() <= self.radius - min(1500.0, self.radius / 2))

    def _build(self, lat, lon):
        try:
            self.new = roadmap.RoadMap.from_compact(self.store, self.local, lat, lon, self.radius)
        except ValueError as e:
            self.log(f"map: {e}")

    def update(self, lat, lon, nav):
        """Call with each position: starts a new window near the edge and swaps it in when ready."""
        if not self.compact:
            return
        if self.new is not None:
            self.map, self.new = self.new, None
            nav.set_map(self.map)
        if self.thread is not None and self.thread.is_alive():
            return
        if not self.covers(lat, lon):
            self.centre = self.local.xy([lat], [lon])[0]
            if self.background:
                self.thread = threading.Thread(target=self._build, args=(lat, lon), daemon=True)
                self.thread.start()
            else:
                self._build(lat, lon)


# =====================================================================================================
# Sensor events -> positions
# =====================================================================================================

class Navigate:
    """Takes sensor events in time order; the same for live sensors and recordings.

    Events: ("speed", t, kmh), ("imu", t, gyro, accel), ("frame", t, grey), ("tick", t), and from the
    phone ("gps", t, lat, lon, accuracy, speed, course, simulated) and ("compass", t, heading, accuracy).
    """

    def __init__(self, opts, rig, out, logs, use_camera, use_obd, use_gyro, start=None, live_mode=False,
                 truth=None):
        self.o, self.rig, self.out, self.logs = opts, rig, out, logs
        self.log = logs.message
        self.use_camera, self.use_obd, self.use_gyro = use_camera, use_obd, use_gyro
        self.live_mode = live_mode
        self.truth = truth                  # (t, lat, lon) of a reference track, for scoring replays
        self.start = start                  # dict(lat, lon, compass, p0, h0, gyro_zero, speed_factor) or None
        self.nav = self.roads = self.est = None
        self.imu = deque(maxlen=6000)       # last minute, for the parked reading
        self.speeds = deque(maxlen=600)
        self.t_first = None
        self.moved = False
        self.up = None
        self.restart = False
        self.last = dict(speed=None, imu=None, frame=None)
        self.silent = set()
        self.next_out = self.next_save = self.next_status = self.next_sync = self.next_poll = 0.0
        self.saver = None
        self.frames = self.steps = self.dropped = 0
        self.step_ms = 0.0
        self.errors = []
        self.gyro_dps = 0.0
        self.view = None
        self.gps = self.gps_error = None    # last (t, lat, lon) of the phone's GPS, and the distance to it
        self.gps_new = False
        self.first_fix = self.compass = self.captured = None
        self.past = deque(maxlen=60)        # recent estimates: GPS arrives late

    # ---- where to start -------------------------------------------------------------------------
    def poll_start(self, t):
        """--set-start leaves STATE.start behind; take it up, also while running."""
        if not self.o.state:
            return
        path = self.o.state + ".start"
        if not os.path.exists(path):
            return
        try:
            s = live.load_state(path)
            self.start = dict(lat=s["lat"], lon=s["lon"], compass=s["compass"], p0=15.0, h0=15.0, gyro_zero=None,
                              speed_factor=self.speed_factor())
        except (OSError, ValueError, KeyError) as e:
            self.log(f"start: cannot read {path}: {e}")
        else:
            self.log(f"start position set to {s['lat']:.5f},{s['lon']:.5f}")
            self.t_first = t                    # it is where the car is now: older motion does not count
            if self.nav:                        # already driving: start over from there, at once
                self.start["gyro_zero"] = self.nav.gyro_zero
                self.nav = None
                self.restart = True
        os.remove(path)

    def speed_factor(self):
        """The car's speedometer correction: learned by the navigator, else as loaded at start."""
        return getattr(self.nav, "speed_factor", None) or (self.start or {}).get("speed_factor")

    # ---- events ---------------------------------------------------------------------------------
    def feed(self, ev):
        kind, t = ev[0], ev[1]
        if self.t_first is None:
            self.t_first = t
        if self.live_mode and t >= self.next_poll:
            self.next_poll = t + 2
            self.poll_start(t)
        if kind == "speed":
            self.speeds.append((t, ev[2]))
            self.moved |= ev[2] > 0
            self.last["speed"] = t
            if self.nav:
                self.nav.add_speed(t, ev[2] / 3.6)
        elif kind == "imu":
            self.imu.append((t, ev[2], ev[3]))
            self.last["imu"] = t
            if self.nav and self.use_gyro:
                w = float(np.dot(ev[2], self.up))
                self.gyro_dps = math.degrees(w)
                self.nav.add_gyro(t, w)
        elif kind == "gps":
            self.phone_gps(t, *ev[2:])
        elif kind == "compass" and ev[3] >= 1:      # calibrated at least roughly
            self.compass = ev[2]
        if self.nav is None:
            if kind == "tick":
                self.maybe_begin(t)
            elif kind == "frame":
                self.last["frame"] = t
            return
        if kind == "frame":
            self.frames += 1
            self.frame(t, ev[2])
        elif kind == "tick":
            self.check_sensors(t)
            last = self.last["frame"]
            # not while frames are merely slow to process: a tick would overtake them
            if not self.use_camera or last is None or t - last > 1.0:
                self.step(lambda: self.nav.tick(t))

    def phone_gps(self, t, lat, lon, accuracy, speed, course, simulated):
        """The phone's GPS gives the start if asked to, and a score. It never moves the position."""
        if simulated or accuracy > 25:
            return
        self.gps, self.gps_new = (t, lat, lon), True
        self.first_fix = self.first_fix or dict(accuracy=accuracy, lat=lat, lon=lon)
        if speed > 3 and course >= 0:
            self.first_fix = dict(accuracy=accuracy, lat=lat, lon=lon, course=course)

    def start_from_gps(self, t):
        """Position from the first good fix; heading from --heading, the app's first screen, GPS if moving, or the phone's compass."""
        fix = self.first_fix
        if fix is None:
            return
        compass, h0, how = self.o.heading, 10.0, "as given"
        if compass is None and self.captured is not None:
            compass, how = self.captured, "captured in the app"
        if compass is None and "course" in fix:
            compass, how = fix["course"], "from GPS"
        if compass is None and self.compass is not None:
            compass, h0, how = self.compass, 20.0, "from the phone's compass"
        if compass is None:
            if t - self.t_first < self.o.calib:
                return
            self.log("WARNING: heading unknown: the position can be on the wrong street until a few turns "
                     "have been driven; give --heading DEG")
        else:
            self.log(f"heading {compass:.0f} {how}")
        self.start = dict(lat=fix["lat"], lon=fix["lon"], compass=compass, p0=max(fix["accuracy"], 10.0), h0=h0,
                          gyro_zero=None)
        self.log(f"start position from the phone's GPS, within {fix['accuracy']:.0f} m; GPS is not used after this")

    def compare_gps(self):
        if not self.gps_new or self.past[-1].t < self.gps[0]:
            return
        self.gps_new = False
        t, lat, lon = self.gps
        if t < self.past[0].t:
            return
        times = [e.t for e in self.past]
        dy = (np.interp(t, times, [e.lat for e in self.past]) - lat) * 110_990.0
        dx = (np.interp(t, times, [e.lon for e in self.past]) - lon) * 111_320.0 * math.cos(D(lat))
        self.gps_error = math.hypot(dx, dy)
        self.errors.append(self.gps_error)

    def frame(self, t, grey):
        self.last["frame"] = t
        if not self.use_camera:
            return
        nav = self.nav
        self.step(lambda: nav.add_frame(t, grey))

    def step(self, call):
        begun = time.perf_counter()
        est = call()
        if est is None:
            return
        self.step_ms = 1000 * (time.perf_counter() - begun)
        self.steps += 1
        self.report(est)

    # ---- start-up --------------------------------------------------------------------------------
    def maybe_begin(self, t):
        if self.start is None and self.o.start_gps:
            self.start_from_gps(t)
        if self.start is None:
            if not self.live_mode:
                raise SystemExit("no start position: give --start, or a state file")
            if "start" not in self.silent:
                self.silent.add("start")
                self.log("waiting for the phone's GPS to give the start" if self.o.start_gps else
                         "waiting for a start position: tools/navigate.py --state "
                         f"{self.o.state} --set-start LAT LON HEADING")
            return
        if self.restart:
            self.restart = False
            return self.begin(t, None)
        waited = t - self.t_first
        parked = None
        if self.use_gyro and not self.imu:
            if waited < self.o.calib:
                return
            if not self.use_camera:
                raise SystemExit("no gyro samples, and there is no camera to turn by")
            self.log("WARNING: no gyro samples; going on without it")
            self.use_gyro = False
        if self.use_gyro:
            have_speed = self.use_obd and bool(self.speeds)
            parked = sensors.parked_reading(list(self.imu), self.speeds, have_speed)
            if parked is None and not self.moved and waited < self.o.calib:
                return
        self.begin(t, parked)

    def find_up(self, parked):
        if parked is None and self.up is not None:
            return self.up
        rig_up = self.rig.get("gyro_up")
        if parked is not None:
            up = parked[1] / np.linalg.norm(parked[1])
            if rig_up is not None and np.dot(up, rig_up) / np.linalg.norm(rig_up) < math.cos(D(10)):
                self.log("WARNING: the gyro board has moved since it was set up (using today's reading)")
            return up
        if rig_up is not None:
            return np.asarray(rig_up, float) / np.linalg.norm(rig_up)
        self.log("WARNING: gyro direction guessed while moving; set it once: tools/calibrate.py gyro")
        return drive.gyro_up_from_accel(np.array([a for _, _, a in self.imu]))

    def begin(self, t, parked):
        s = self.start
        zero = guess = None
        if self.use_gyro:
            self.up = self.find_up(parked)
            if parked is not None:
                zero = float(np.dot(parked[0], self.up))
                self.log(f"parked gyro zero {math.degrees(zero):+.2f} deg/s")
            else:
                if s.get("gyro_zero") is not None:
                    guess = float(s["gyro_zero"])
                elif self.rig.get("gyro_zero") is not None:
                    guess = float(np.dot(self.rig["gyro_zero"], self.up))
                self.log("not parked at start: gyro zero " +
                         ("unknown, learned while driving" if guess is None else "taken from last time"))
        c = self.rig["camera"]
        camera = None
        if self.use_camera:
            camera = live.Camera(c["f"], c["cx"], c["cy"], tuple(c.get("dist") or ()), c.get("height", 1.2))
        if self.roads is None or not self.roads.covers(s["lat"], s["lon"]) \
                or abs(s["lat"] - self.roads.local.lat0) + abs(s["lon"] - self.roads.local.lon0) > .2:
            self.roads = Roads(self.o.map, Local(s["lat"], s["lon"]), (s["lat"], s["lon"]), self.o.map_radius,
                               self.log, background=self.live_mode)
        self.nav = live.Navigator(self.roads.map, (s["lat"], s["lon"]), s["compass"], camera, use_obd=self.use_obd,
                                  use_gyro=self.use_gyro, gyro_zero=zero, p0=s["p0"], h0=s["h0"], seed=self.o.seed,
                                  camera_every=self.o.camera_every,
                                  **({"speed_factor": s["speed_factor"]} if s.get("speed_factor") else {}))
        if guess is not None:       # less certain than a parked reading; the first quiet stop may replace it
            self.nav.guess_gyro_zero(guess)
        heading = "unknown" if s["compass"] is None else f"{s['compass']:.0f}"
        self.log(f"navigating from {s['lat']:.5f},{s['lon']:.5f} heading {heading}"
                 f" (camera {'on' if camera else 'off'}, obd {'on' if self.use_obd else 'off'},"
                 f" gyro {'on' if self.use_gyro else 'off'})")
        self.catch_up(t)

    def catch_up(self, now):
        """Give the new navigator what was measured while it waited, so no turning or distance is lost."""
        events = [(t, 0, "speed", v) for t, v in self.speeds]
        if self.use_gyro:
            events += [(t, 1, "imu", g) for t, g, _ in self.imu]
        events += [(t, 2, "tick", None) for t in np.arange(max(self.t_first, now - 60), now, .1)]
        for t, _, kind, value in sorted(events, key=lambda e: e[:2]):
            if t > now:
                continue
            if kind == "speed":
                self.nav.add_speed(t, value / 3.6)
            elif kind == "imu":
                self.nav.add_gyro(t, float(np.dot(value, self.up)))
            else:
                self.nav.tick(t)

    # ---- after each step --------------------------------------------------------------------------
    def printed_position(self, est):
        """Where the car will be about now: the estimate is as old as the frame and its processing."""
        lead = self.o.lead
        if self.live_mode:
            lead += min(max(time.monotonic() - est.t, 0.0), .6)
        d = est.speed * lead
        return (est.lat + d * math.cos(D(est.compass)) / 110_990.0,
                est.lon + d * math.sin(D(est.compass)) / (111_320.0 * math.cos(D(est.lat))))

    def report(self, est):
        self.est = est
        tries = self.nav.filter.rescues
        if tries and tries[-1] is not getattr(self, "last_rescue", None):
            self.last_rescue = tries[-1]
            self.log("was uncertain: recovered by replaying from the last sure point" if tries[-1][1] else
                     "was uncertain: replaying from the last sure point gave no clear answer")
        lat, lon = self.printed_position(est)
        t = est.t
        if t >= self.next_out:
            if self.o.max_spread and est.spread > self.o.max_spread:
                if "lost" not in self.silent:
                    self.silent.add("lost")
                    self.log(f"uncertain by {est.spread:.0f} m: holding the last position")
            else:
                self.silent.discard("lost")
                self.out.line(lat, lon)
            self.next_out = t + self.o.every - .02
        kmh = self.speeds[-1][1] if self.speeds else -1
        self.logs.row(float(t), f"{est.lat:.7f}", f"{est.lon:.7f}", round(est.compass, 1), round(est.speed, 2),
                      round(est.spread, 1), round(est.fit, 3), f"{lat:.7f}", f"{lon:.7f}", int(kmh),
                      round(self.gyro_dps, 2), self.frames, self.dropped, round(self.step_ms, 1))
        self.roads.update(est.lat, est.lon, self.nav)
        self.past.append(est)
        self.compare_gps()
        recent = self.gps is not None and t - self.gps[0] < 5
        if self.view:
            self.view.update(est, self.roads.map, self.gps[1:] if recent else None,
                             self.gps_error if recent else None)
        if self.o.state and t >= self.next_save:
            self.next_save = t + self.o.save_every
            self.save()
        if t >= self.next_sync:
            self.next_sync = t + 10
            if self.live_mode:
                threading.Thread(target=self.logs.sync, daemon=True).start()
        if t >= self.next_status:
            self.next_status = t + 30
            self.log(f"at {est.lat:.5f},{est.lon:.5f} heading {est.compass:.0f}, {est.speed * 3.6:.0f} km/h, "
                     f"uncertain {est.spread:.0f} m; {self.frames} frames, {self.dropped} dropped, "
                     f"step {self.step_ms:.0f} ms" +
                     (f"; GPS {self.gps_error:.0f} m away" if recent and self.gps_error is not None else ""))
        if self.truth is not None:
            tt, la, lo = self.truth
            if tt[0] - .5 <= t <= tt[-1] + .5:
                dy = (est.lat - np.interp(t, tt, la)) * 110_990.0
                dx = (est.lon - np.interp(t, tt, lo)) * 111_320.0 * math.cos(D(est.lat))
                self.errors.append(math.hypot(dx, dy))

    def save(self, wait=False):
        """Write the state file from another thread: a slow USB stick must not stall the camera."""
        if self.est is None or self.nav is None:
            return
        if self.saver is not None and self.saver.is_alive():
            if not wait:
                return
            self.saver.join()
        factor = self.speed_factor()
        args = (self.o.state, self.est, self.nav.gyro_zero) + ((factor,) if factor else ())
        self.saver = threading.Thread(target=live.save_state, args=args)
        self.saver.start()
        if wait:
            self.saver.join()

    def check_sensors(self, t):
        for name, used, limit, fallback in (
                ("speed", self.use_obd, 5.0, "using the camera for speed" if self.use_camera else "assuming stopped"),
                ("imu", self.use_gyro, 2.0, "using the camera for turning" if self.use_camera else "assuming straight"),
                ("frame", self.use_camera, 3.0, "gyro and OBD only")):
            if not used:
                continue
            last = self.last[name]
            gone = t - (last if last is not None else self.t_first) > limit
            what = dict(speed="OBD speed", imu="gyro", frame="camera")[name]
            if gone and name not in self.silent:
                self.silent.add(name)
                self.log(f"WARNING: no {what}: {fallback}")
            elif not gone and name in self.silent:
                self.silent.discard(name)
                self.log(f"{what} is back")

    def finish(self):
        if self.o.state:
            self.save(wait=True)
        if self.errors:
            e = np.array(self.errors)
            self.log(f"position error m: median {np.median(e):.1f}  p95 {np.percentile(e, 95):.1f}  "
                     f"max {e.max():.0f}  within 25 m {100 * np.mean(e < 25):.0f}%")
        self.log(f"{self.steps} steps, {self.frames} frames, {self.dropped} frames dropped")


# =====================================================================================================
# Recordings as events
# =====================================================================================================

def replay_events(folder, use_camera, use_obd, use_gyro, seconds=None, realtime=False):
    """A drive folder as events, in time order."""
    times = drive.read_csv(f"{folder}/frames.csv")["t"]
    t0, t1 = times[0], times[-1]
    streams = []
    if use_obd and os.path.exists(f"{folder}/obd.csv"):
        d = drive.read_csv(f"{folder}/obd.csv")
        streams.append([((float(t), 0), ("speed", float(t), float(v))) for t, v in zip(d["t"], d["kmh"])])
    if use_gyro and os.path.exists(f"{folder}/imu.csv"):
        d = drive.read_csv(f"{folder}/imu.csv")
        g, a = np.column_stack([d["gx"], d["gy"], d["gz"]]), np.column_stack([d["ax"], d["ay"], d["az"]])
        streams.append([((float(t), 1), ("imu", float(t), g[i], a[i])) for i, t in enumerate(d["t"])])
    if use_camera:
        streams.append(((float(t), 2), ("frame", float(t), grey)) for t, grey in drive.frames(folder))
    streams.append([((float(t), 3), ("tick", float(t))) for t in np.arange(t0 + .05, t1, .1)])
    wall = time.monotonic()
    for (t, _), ev in heapq.merge(*streams, key=lambda e: e[0]):
        if seconds is not None and t - t0 > seconds:
            return
        if realtime:
            delay = (t - t0) - (time.monotonic() - wall)
            if delay > 0:
                time.sleep(delay)
        yield ev


# =====================================================================================================

def load_rig(path, size, log):
    """path: a camera.json, or the contents of a drive's meta.json."""
    rig = {}
    if isinstance(path, dict):
        rig = dict(path)
    elif path:
        with open(path) as f:
            rig = json.load(f)
    if not rig.get("camera"):
        log("WARNING: camera not calibrated (tools/calibrate.py); guessing its focal length")
        rig["camera"] = drive.nominal_camera(size)
    elif size:
        rig["camera"] = drive.scale_camera(rig["camera"], size)
    return rig


def first_start(o, meta=None, log=print):
    """The start position: --start, else the saved state, else (replays) the recording's own."""
    saved = None
    if o.state and os.path.exists(o.state):
        try:
            saved = live.load_state(o.state)
            saved["lat"], saved["lon"], saved["compass"] = (float(saved[k]) for k in ("lat", "lon", "compass"))
        except (OSError, ValueError, KeyError, TypeError) as e:
            log(f"saved state not usable: {e}")
            saved = None
    zero = saved.get("gyro_zero") if saved else None
    factor = saved.get("speed_factor") if saved else None
    if o.start:
        lat, lon = o.start
        compass, h0 = o.heading, 15.0
        if compass is None:
            near = saved and math.hypot((saved["lat"] - lat) * 111e3, (saved["lon"] - lon) * 85e3) < 200
            compass, h0 = (saved["compass"], 30.0) if near else (None, 10.0)
            if not near:        # live.Navigator then starts along the nearby roads, both ways
                log("start heading unknown: the position may take a while to settle")
        return dict(lat=lat, lon=lon, compass=compass, p0=15.0, h0=h0, gyro_zero=zero, speed_factor=factor)
    if saved:
        spread = float(saved.get("spread", 30.0))
        if spread > 100:
            log(f"WARNING: the saved position was uncertain ({spread:.0f} m); consider --set-start")
        return dict(lat=saved["lat"], lon=saved["lon"], compass=saved["compass"],
                    p0=min(max(spread, 10.0), 100.0), h0=10.0, gyro_zero=zero, speed_factor=factor)
    if meta and meta.get("start"):
        s = meta["start"]
        return dict(lat=s["lat"], lon=s["lon"], compass=s["compass"], p0=10.0, h0=5.0, gyro_zero=None)
    return None


def ref_start(ref):
    """Start position and heading from a reference track: the first 20 m of movement."""
    lat, lon = ref["lat"], ref["lon"]
    east = (lon - lon[0]) * np.cos(np.radians(lat[0]))
    i = int(np.argmax(np.hypot(lat - lat[0], east) > 2e-4))
    compass = float(np.degrees(np.arctan2(east[i], lat[i] - lat[0])) % 360) if i else None
    return dict(lat=float(lat[0]), lon=float(lon[0]), compass=compass, p0=10.0, h0=5.0, gyro_zero=None)


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map")
    ap.add_argument("--rig", help="camera.json from tools/calibrate.py")
    ap.add_argument("--state", help="file the position is saved to and started from")
    ap.add_argument("--log-dir")
    ap.add_argument("--start", nargs=2, type=float, metavar=("LAT", "LON"))
    ap.add_argument("--heading", type=float, help="degrees clockwise from north, with --start or --start-gps")
    ap.add_argument("--set-start", nargs=3, type=float, metavar=("LAT", "LON", "HEADING"))
    ap.add_argument("--camera", default="auto", help="auto, picamera, usb, usb:/dev/..., none")
    ap.add_argument("--obd", default="auto", help="auto, a serial port, none")
    ap.add_argument("--imu", default="auto", help="auto, lsm6dsox, mpu6050, none")
    ap.add_argument("--size", default="576x324", help="camera frame size")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--camera-every", type=int, default=1, help="with a gyro, solve only every Nth frame pair")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between printed positions")
    ap.add_argument("--save-every", type=float, default=5.0)
    ap.add_argument("--calib", type=float, default=8.0, help="seconds to wait for a parked gyro reading")
    ap.add_argument("--map-radius", type=float, default=4.0, help="km of a compact map held in memory")
    ap.add_argument("--max-spread", type=float, help="print nothing while less certain than this many metres")
    ap.add_argument("--lead", type=float, default=0.0, help="extra seconds to move the printed position forward")
    ap.add_argument("--cv-threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replay", metavar="DRIVE")
    ap.add_argument("--realtime", action="store_true", help="with --replay: at the recorded speed")
    ap.add_argument("--fake", metavar="DRIVE", help="recorded sensors through the live code, in real time")
    ap.add_argument("--phone", nargs="?", const="usb", metavar="FOLDER",
                    help="live from the iPhone app over USB (or from a folder being written, for tests)")
    ap.add_argument("--phone-speed", choices=("arkit", "gps", "none"), default="arkit")
    ap.add_argument("--start-gps", action="store_true", help="with --phone: take only the start from its GPS")
    ap.add_argument("--view", action="store_true", help="show the position on a page on this computer")
    ap.add_argument("--view-port", type=int, default=8765)
    ap.add_argument("--seconds", type=float, help="stop after this long")
    return ap


def run(o, out_fd, stop=None):
    """Returns the Navigate object (tests read its errors)."""
    logs = Logs(o.log_dir)
    log = logs.message
    stop = stop or threading.Event()
    cv2.setNumThreads(o.cv_threads)
    out = Output(out_fd)
    size = tuple(int(x) for x in o.size.lower().split("x"))
    folder = o.replay or o.fake
    meta = truth = ref = None
    rig_path = o.rig
    if folder:
        with open(f"{folder}/meta.json") as f:
            meta = json.load(f)
        rig_path = o.rig or f"{folder}/meta.json"
        size = tuple(meta.get("camera", {}).get("size") or ()) or None
        if size is None:
            size = next(drive.frames(folder, meta))[1].shape[::-1]
        if os.path.exists(f"{folder}/ref.csv"):
            ref = drive.read_csv(f"{folder}/ref.csv")
            truth = (ref["t"], ref["lat"], ref["lon"])
    source = None
    if o.phone:
        source = phone.PhoneSensors(o.phone_speed, None if o.phone == "usb" else phone.LocalFiles(o.phone), log)
        source.start()
        meta = source.wait_ready(stop)
        if meta is None:
            source.stop()
            logs.close()
            return None
        size, rig_path = tuple(meta["camera"]["size"]), o.rig or meta
    rig = load_rig(rig_path, size, log)
    start = None if o.start_gps else first_start(o, meta, log)
    if start is None and ref is not None and len(ref["t"]):
        start = ref_start(ref)
    use_camera = o.camera != "none"
    use_obd = o.obd != "none"
    use_gyro = o.imu != "none"
    if o.phone:
        use_obd = use_obd and o.phone_speed != "none"
    if folder:
        use_obd = use_obd and os.path.exists(f"{folder}/obd.csv")
        use_gyro = use_gyro and os.path.exists(f"{folder}/imu.csv")

    def need_camera_or_both():
        if not use_camera and not (use_obd and use_gyro):
            raise SystemExit("without a camera both an OBD speed and a gyro are needed")

    if o.replay:
        need_camera_or_both()
        app = Navigate(o, rig, out, logs, use_camera, use_obd, use_gyro, start, truth=truth)
        for ev in replay_events(folder, use_camera, use_obd, use_gyro, o.seconds, o.realtime):
            if stop.is_set():
                break
            app.feed(ev)
        app.finish()
        logs.close()
        return app

    camera = obd = imu = None
    done = lambda: False                                            # noqa: E731
    if o.fake:
        t = drive.read_csv(f"{folder}/frames.csv")["t"]
        clock = sensors.ReplayClock(t[0], lead=1.0)
        recorded = sensors.RecordedSensors(folder, clock)
        if use_camera:
            camera = lambda: sensors.FileCamera(folder, size, clock)    # noqa: E731
        if use_obd:
            obd = recorded.connect_obd
        if use_gyro:
            imu = recorded.open_imu
        limit = min(t[-1] - t[0], o.seconds or 1e12)
        done = lambda: clock.source_now() - t[0] > limit + .5           # noqa: E731
    else:
        if use_camera and not o.phone:
            camera = lambda: sensors.open_camera(o.camera, size, o.fps, log=log)    # noqa: E731
        if use_obd and not o.phone:
            obd = lambda: sensors.connect_obd(o.obd)                    # noqa: E731
        if use_gyro and not o.phone:
            imu = lambda: sensors.open_imu(o.imu)                       # noqa: E731
        if o.seconds:
            end = time.monotonic() + o.seconds
            done = lambda: time.monotonic() > end                       # noqa: E731
    if source is None:
        source = sensors.SensorSet(camera, obd, imu, o.fps, log)
        source.start()
    page = None
    try:
        if use_gyro and not source.wait_for_gyro():
            log("WARNING: no gyro found; going on without it")
            use_gyro = False
        need_camera_or_both()
        if start is not None:
            out.line(start["lat"], start["lon"])
        app = Navigate(o, rig, out, logs, use_camera, use_obd, use_gyro, start, live_mode=True, truth=truth)
        if o.phone:
            app.captured = meta.get("heading")
        if o.view:
            page = app.view = view.View(lambda: getattr(source, "jpeg", None), o.view_port)
            log(f"open {page.url}")
        try:
            for ev in source.events(stop, done):
                app.dropped = source.frames.dropped
                app.feed(ev)
        finally:
            app.finish()
    finally:
        source.stop()
        if page:
            page.close()
        logs.close()
    return app


def main():
    o = parser().parse_args()
    if o.set_start:
        if not o.state:
            raise SystemExit("--set-start needs --state")
        lat, lon, compass = o.set_start
        if not (abs(lat) <= 90 and abs(lon) <= 180):
            raise SystemExit("latitude, longitude, heading")
        state = {}
        try:                        # keep what was learned about the car
            state = live.load_state(o.state)
        except (OSError, ValueError):
            pass
        state.update(lat=lat, lon=lon, compass=compass % 360, spread=15.0)
        os.makedirs(os.path.dirname(os.path.abspath(o.state)), exist_ok=True)
        drive.write_json(o.state, state)
        drive.write_json(o.state + ".start", state)     # for a navigator that is already running
        print(f"start position saved in {o.state}", file=sys.stderr)
        return
    if not o.map:
        raise SystemExit("--map is required")
    if o.replay and o.fake:
        raise SystemExit("--replay or --fake, not both")
    if o.phone and (o.replay or o.fake):
        raise SystemExit("--phone is live: not with --replay or --fake")
    if o.start_gps and not o.phone:
        raise SystemExit("--start-gps needs --phone")
    out_fd = os.dup(1)
    os.dup2(2, 1)           # anything else that prints (libraries too) goes to standard error
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    try:
        run(o, out_fd, stop)
    except BrokenPipeError:
        print("the program reading the positions has stopped", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
