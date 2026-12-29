#!/usr/bin/env python3
"""Record a drive on the Pi: camera, OBD speed, gyro and accelerometer into a drive folder.

    tools/record.py /data/drives --rig /data/nav/camera.json     # until Ctrl+C or power off
    tools/record.py DIR --obd none --imu none --seconds 120      # camera only, e.g. for calibration
    tools/record.py DIR --fake DRIVE                             # stand-in hardware, for testing

Each run makes DIR/drive_0001, drive_0002, ... (see "Recording format" in README.md). Everything is appended
and synced to the stick about once a second, so cutting the power loses only the last second or so.
The reference position comes later from the phone's GPS track (tools/import_ref.py).

NOT TESTED ON A PI OR IN A CAR.
"""
import argparse
import json
import math
import os
import shutil
import signal
import sys
import threading
import time
from collections import deque

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from carnav import drive, sensors       # noqa: E402


def say(msg):
    print(msg, file=sys.stderr, flush=True)


class Recorder:
    def __init__(self, folder, size, rig, quality, log=say):
        camera = rig.get("camera")
        if camera:
            camera = drive.scale_camera(camera, size)
        else:
            log("WARNING: camera not calibrated; meta.json gets a guess (tools/calibrate.py)")
            camera = drive.nominal_camera(size)
        meta = dict(camera=camera, mono_start=time.monotonic(), wall_start=time.time(),
                    note="wall_start is only as good as the Pi's clock, which has no battery")
        for key in ("gyro_up", "gyro_zero"):
            if rig.get(key) is not None:
                meta[key] = rig[key]
        self.rig, self.quality, self.log = rig, quality, log
        self.w = drive.DriveWriter(folder, meta)
        self.logfile = open(f"{folder}/record.log", "w", buffering=1)
        self.imu = deque(maxlen=800)
        self.speeds = deque(maxlen=200)
        self.parked = False
        self.check_at = 0.0

    def message(self, msg):
        self.log(msg)
        self.logfile.write(f"{time.monotonic():.1f} {msg}\n")

    def feed(self, ev):
        kind, t = ev[0], ev[1]
        if kind == "frame":
            self.w.add_frame(t, drive.encode_jpeg(ev[2], self.quality))
        elif kind == "speed":
            self.speeds.append((t, ev[2]))
            self.w.add_obd(t, ev[2])
        elif kind == "imu":
            self.imu.append((t, ev[2], ev[3]))
            self.w.add_imu(t, ev[2], ev[3])
        elif kind == "tick" and not self.parked and t >= self.check_at:
            self.check_at = t + .5
            self.check_parked()

    def check_parked(self):
        """The first time the car stands still, note which way is up and the gyro's zero."""
        r = sensors.parked_reading(list(self.imu), self.speeds, bool(self.speeds))
        if r is None:
            return
        gyro, accel = r
        up = accel / np.linalg.norm(accel)
        self.parked = True
        meta = self.w.meta
        if "gyro_up" not in meta:
            meta["gyro_up"] = [round(float(x), 5) for x in up]
        elif np.dot(up, meta["gyro_up"]) / np.linalg.norm(meta["gyro_up"]) < math.cos(math.radians(10)):
            self.message("WARNING: the gyro board points differently from its calibration")
            meta["gyro_up"] = [round(float(x), 5) for x in up]
        meta["gyro_zero"] = [round(float(x), 6) for x in gyro]
        self.w.write_meta()
        self.message(f"parked reading: up {np.round(up, 3)}, gyro zero {np.round(np.degrees(gyro), 2)} deg/s")

    def close(self):
        self.w.close()
        self.logfile.close()


def sync_forever(writer, stop, every=1.0):
    """fsync away from the main loop: on a slow USB stick it can take a while."""
    while not stop.wait(every):
        try:
            writer.sync()
        except (OSError, ValueError) as e:     # ValueError: closed while we were about to
            say(f"sync failed: {e}")


def record(o, stop=None):
    """Returns the drive folder."""
    stop = stop or threading.Event()
    size = tuple(int(x) for x in o.size.lower().split("x"))
    rig = {}
    if o.rig:
        with open(o.rig) as f:
            rig = json.load(f)

    camera = obd = imu = None
    done = lambda: False                                            # noqa: E731
    if o.fake:
        with open(f"{o.fake}/meta.json") as f:
            source_meta = json.load(f)
        rig = rig or {k: source_meta[k] for k in ("camera", "gyro_up") if k in source_meta}
        size = tuple(source_meta["camera"]["size"])
        t = drive.read_csv(f"{o.fake}/frames.csv")["t"]
        clock = sensors.ReplayClock(t[0], lead=1.0)
        recorded = sensors.RecordedSensors(o.fake, clock)
        if o.camera != "none":
            camera = lambda: sensors.FileCamera(o.fake, size, clock)   # noqa: E731
        if o.obd != "none" and recorded.obd is not None:
            obd = recorded.connect_obd
        if o.imu != "none" and recorded.imu is not None:
            imu = recorded.open_imu
        done = lambda: clock.source_now() > t[-1] + .5                  # noqa: E731
    else:
        if o.camera != "none":
            camera = lambda: sensors.open_camera(o.camera, size, o.fps, log=say)    # noqa: E731
        if o.obd != "none":
            obd = lambda: sensors.connect_obd(o.obd)                    # noqa: E731
        if o.imu != "none":
            imu = lambda: sensors.open_imu(o.imu)                       # noqa: E731
    if not (camera or obd or imu):
        raise SystemExit("nothing to record")

    folder = drive.next_drive_dir(o.out)
    rec = Recorder(folder, size, rig, o.quality)
    rec.message(f"recording to {folder}")
    # unlike navigation, keep every frame: queue them if the stick is slow for a moment
    source = sensors.SensorSet(camera, obd, imu, o.fps, rec.message, backlog=(100, 100))
    syncer = threading.Thread(target=sync_forever, args=(rec.w, stop), daemon=True)
    source.start()
    syncer.start()
    started = last = time.monotonic()
    before = dict(rec.w.count)
    try:
        for ev in source.events(stop, done):
            rec.feed(ev)
            now = time.monotonic()
            if o.seconds and now - started > o.seconds:
                break
            if now - last >= o.report:
                free = shutil.disk_usage(folder).free / 1e9
                rate = {k: (v - before[k]) / (now - last) for k, v in rec.w.count.items()}
                before, last = dict(rec.w.count), now
                kmh = rec.speeds[-1][1] if rec.speeds else "-"
                gyro = f"{np.degrees(np.linalg.norm(rec.imu[-1][1])):.1f}" if rec.imu else "-"
                rec.message(f"camera {rate['frames']:.1f}/s  obd {rate['obd']:.1f}/s  imu {rate['imu']:.0f}/s  "
                            f"dropped {source.frames.dropped}  speed {kmh} km/h  gyro {gyro} deg/s  "
                            f"{rec.w.offset / 1e6:.0f} MB written, {free:.1f} GB free")
                for name, on, key in (("camera", camera, "frames"), ("OBD adapter", obd, "obd"),
                                      ("gyro", imu, "imu")):
                    if on and rate[key] == 0:
                        rec.message(f"WARNING: nothing from the {name}")
                if free < o.min_free:
                    rec.message(f"less than {o.min_free} GB free: stopping")
                    break
    finally:
        stop.set()
        source.stop()
        syncer.join(timeout=10)
        rec.message(f"done: {rec.w.count['frames']} frames, {rec.w.count['obd']} speed readings, "
                    f"{rec.w.count['imu']} gyro samples, {source.frames.dropped} frames dropped")
        if not rec.parked and imu:
            rec.message("note: the car never stood still long enough for a parked gyro reading")
        rec.close()
    return folder


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="folder that collects the drives")
    ap.add_argument("--rig", help="camera.json from tools/calibrate.py")
    ap.add_argument("--camera", default="auto", help="auto, picamera, usb, usb:/dev/..., none")
    ap.add_argument("--obd", default="auto", help="auto, a serial port, none")
    ap.add_argument("--imu", default="auto", help="auto, lsm6dsox, mpu6050, none")
    ap.add_argument("--size", default="576x324", help="frame size to store")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--quality", type=int, default=90, help="JPEG quality")
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--report", type=float, default=5.0, help="seconds between status lines")
    ap.add_argument("--min-free", type=float, default=1.0, help="stop when the disk has less than this many GB")
    ap.add_argument("--fake", metavar="DRIVE", help="use a recording instead of hardware")
    return ap


def main():
    o = parser().parse_args()
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    record(o, stop)


if __name__ == "__main__":
    main()
