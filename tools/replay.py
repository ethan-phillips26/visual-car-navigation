#!/usr/bin/env python3
"""Run a recorded drive through the live pipeline, printing "lat,lon" lines.

    tools/replay.py --drive DIR --map MAP.json            # a folder written by tools/record.py
    tools/replay.py --comma d2_city                       # a comma2k19 test drive
    ... --realtime | scripts/phone_location.py --dry-run  # at the speed it was recorded

Only "lat,lon" lines go to standard output; progress and the score go to standard error.
With a reference position (comma2k19, or ref.csv in the drive folder) the error is reported.

Drive folder:  meta.json, frames.csv, video.mjpeg, obd.csv (t,kmh), imu.csv (t,gx,gy,gz,ax,ay,az),
ref.csv (t,lat,lon; optional).  See "Recording format" in README.md.
"""
import argparse
import heapq
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from carnav import drive, live, roadmap, speed     # noqa: E402
from carnav.geo import Local, heading_to_compass  # noqa: E402

SPEED, GYRO, FRAME = 0, 1, 2


class CommaSource:
    def __init__(self, name, with_video=True):
        from eval import records
        self.rec = records
        self.name = name
        self.series = records.comma_series(name)
        self.local = records.SF
        self.camera = live.Camera(910.0, 581.5, 436.5, height=1.165)
        self.with_video = with_video
        t = self.series["t"]
        self.truth = (t, self.series["truth"])
        la, lo = self.local.latlon(*self.series["truth"][0])
        self.start = (float(la), float(lo), float(heading_to_compass(self.series["head"][0])))
        self.map_path = f"{records.DATA}/osm/sf.json"

    def events(self):
        rec = self.rec
        t = self.series["t"]
        dirs = rec.segment_dirs(self.name)
        # OBD readings as the simulated adapter delivers them: 3 a second, 0.2 s late
        tk = np.arange(t[0], t[-1], 1 / 3.0)
        v = speed.simulate_obd(t, self.series["speed"], tk + 0.2)
        spd = ((float(a) + .2, SPEED, float(b)) for a, b in zip(tk, v))

        def gyro():
            for d in dirs:
                base = d + "/processed_log/IMU/gyro_uncalibrated/"
                try:
                    gt, gv = rec._npy(base + "t"), rec._npy(base + "value")
                except (OSError, ValueError):
                    continue
                order = np.argsort(gt)
                for a, b in zip(gt[order], gv[order]):
                    yield float(a), GYRO, float(-b[2])

        def frames():
            if not self.with_video:
                for a in t[::2]:
                    yield float(a), FRAME, None
                return
            for d in dirs:
                ft = rec._npy(d + "/global_pose/frame_times")
                for i, (a, g) in enumerate(drive.video_frames(d + "/video.hevc", ft)):
                    if i % 2 == 0:
                        yield float(a), FRAME, g

        yield from heapq.merge(spd, gyro(), frames(), key=lambda e: e[0])


class FolderSource:
    def __init__(self, folder, map_path, with_video=True):
        self.dir = folder
        with open(f"{folder}/meta.json") as f:
            self.meta = json.load(f)
        c = self.meta["camera"]
        self.camera = live.Camera(c["f"], c["cx"], c["cy"], tuple(c.get("dist", ())), c.get("height", 1.2))
        self.with_video = with_video
        ref = drive.read_csv(f"{folder}/ref.csv") if os.path.exists(f"{folder}/ref.csv") else None
        start = self.meta.get("start")
        if start is None and ref is None:
            raise SystemExit("meta.json needs a start position (or provide ref.csv)")
        if start is None:
            i = int(np.argmax(np.hypot(ref["lat"] - ref["lat"][0], (ref["lon"] - ref["lon"][0]) * .8) > 2e-4))
            dn, de = ref["lat"][i] - ref["lat"][0], (ref["lon"][i] - ref["lon"][0]) * np.cos(np.radians(ref["lat"][0]))
            start = dict(lat=ref["lat"][0], lon=ref["lon"][0], compass=float(np.degrees(np.arctan2(de, dn)) % 360))
        self.start = (start["lat"], start["lon"], start["compass"])
        self.local = Local(self.start[0], self.start[1])
        self.truth = None if ref is None else (ref["t"], self.local.xy(ref["lat"], ref["lon"]))
        self.map_path = map_path

    def yaw_rate(self, imu):
        """Turn rate about the vertical (left positive) from the three gyro axes."""
        if "gyro_up" in self.meta:
            up = np.asarray(self.meta["gyro_up"], float)
        else:
            up = drive.gyro_up_from_accel(np.column_stack([imu["ax"], imu["ay"], imu["az"]]))
        up = up / np.linalg.norm(up)
        zero = np.asarray(self.meta.get("gyro_zero", (0, 0, 0)), float)
        w = np.column_stack([imu["gx"], imu["gy"], imu["gz"]]) - zero
        return w @ up

    def events(self):
        d = self.dir
        streams = []
        if os.path.exists(f"{d}/obd.csv"):
            obd = drive.read_csv(f"{d}/obd.csv")
            streams.append([(float(a), SPEED, float(b) / 3.6) for a, b in zip(obd["t"], obd["kmh"])])
        if os.path.exists(f"{d}/imu.csv"):
            imu = drive.read_csv(f"{d}/imu.csv")
            streams.append([(float(a), GYRO, float(b)) for a, b in zip(imu["t"], self.yaw_rate(imu))])
        if self.with_video:
            streams.append((float(a), FRAME, g) for a, g in drive.frames(d, self.meta))
        else:
            times = drive.read_csv(f"{d}/frames.csv")["t"]
            streams.append([(float(a), FRAME, None) for a in times])
        yield from heapq.merge(*streams, key=lambda e: e[0])


def load_roads(source):
    """Overpass JSON, or the part of a compact map around the drive."""
    lat, lon = source.start[:2]
    radius = 15000.0
    if source.truth is not None:        # everything within 3 km of where the drive went
        x, y = source.local.xy([lat], [lon])[0]
        radius = float(max(np.abs(source.truth[1] - [x, y]).max(), 0) + 3000)
    return roadmap.load(source.map_path, source.local, center=(lat, lon), radius=radius)


def run(source, args, out=sys.stdout):
    road = load_roads(source)
    has_obd, has_gyro = not args.no_obd, not args.no_gyro
    camera = None if args.no_camera else source.camera
    nav = live.Navigator(road, source.start[:2], source.start[2], camera, use_obd=has_obd, use_gyro=has_gyro,
                         seed=args.seed, camera_every=args.camera_every)
    errors, next_print, wall0, t0 = [], None, None, None
    steps = 0
    started = time.perf_counter()
    for t, kind, value in source.events():
        if t0 is None:
            t0, wall0 = t, time.monotonic()
        if args.seconds and t - t0 > args.seconds:
            break
        if args.realtime:
            delay = (t - t0) - (time.monotonic() - wall0)
            if delay > 0:
                time.sleep(delay)
        if kind == SPEED:
            nav.add_speed(t, value)
            continue
        if kind == GYRO:
            nav.add_gyro(t, value)
            continue
        est = nav.add_frame(t, value) if value is not None else nav.tick(t)
        if est is None:
            continue
        steps += 1
        if next_print is None or t >= next_print:
            print(f"{est.lat:.6f},{est.lon:.6f}", file=out, flush=True)
            next_print = t + args.every
        if source.truth is not None:
            tt, xy = source.truth
            if tt[0] - .5 <= t <= tt[-1] + .5:
                x, y = source.local.xy([est.lat], [est.lon])[0]
                errors.append(np.hypot(x - np.interp(t, tt, xy[:, 0]), y - np.interp(t, tt, xy[:, 1])))
    took = time.perf_counter() - started
    drive = (t - t0) if t0 is not None else 0
    print(f"{steps} steps over {drive:.0f} s of driving in {took:.0f} s", file=sys.stderr)
    if errors:
        e = np.array(errors)
        print(f"position error m: median {np.median(e):.1f}  p95 {np.percentile(e, 95):.1f}  max {e.max():.0f}  "
              f"within 25 m {100 * np.mean(e < 25):.0f}%", file=sys.stderr)
    return np.array(errors)


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--drive", help="drive folder")
    src.add_argument("--comma", help="name of a comma2k19 drive from eval/splits.py")
    ap.add_argument("--map", help="roads from tools/get_map.py (or Overpass JSON); not needed with --comma")
    ap.add_argument("--no-camera", action="store_true", help="OBD speed and gyro only")
    ap.add_argument("--no-obd", action="store_true")
    ap.add_argument("--no-gyro", action="store_true")
    ap.add_argument("--camera-every", type=int, default=1, help="with a gyro, solve only every Nth frame pair")
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between printed positions")
    ap.add_argument("--seconds", type=float, help="stop after this much driving")
    ap.add_argument("--seed", type=int, default=0)
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    if a.drive and not a.map:
        raise SystemExit("--drive needs --map")
    if a.comma:
        source = CommaSource(a.comma, with_video=not a.no_camera)
        if a.map:
            source.map_path = a.map
    else:
        source = FolderSource(a.drive, a.map, with_video=not a.no_camera)
    run(source, a)
