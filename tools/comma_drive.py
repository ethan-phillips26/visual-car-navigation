#!/usr/bin/env python3
"""Turn a comma2k19 test drive into a drive folder, as tools/record.py would have written it.

    tools/comma_drive.py d4_rav4 OUT_DIR [--seconds 180] [--gpx OUT_DIR/phone.gpx]

For testing the car software on the laptop. The speed readings are a simulated OBD adapter
(carnav.speed.simulate_obd), the gyro and accelerometer are the dashcam's own, the camera frames
are the half-size video at 10 per second, and ref.csv is the dataset's reference position.
--gpx also writes what a phone's GPS logger might have recorded: 1 point a second, a few metres of
noise, on a clock of its own, starting before the drive and ending after it.
"""
import argparse
import datetime
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from carnav import drive, speed                 # noqa: E402
from carnav.geo import heading_to_compass       # noqa: E402
from eval import records, splits                # noqa: E402

GPX_EPOCH = datetime.datetime(2027, 1, 5, 12, 0, 0, tzinfo=datetime.timezone.utc).timestamp()


def read_imu(dirs):
    parts = {"gt": [], "gv": [], "at": [], "av": []}
    for d in dirs:
        for key, name in (("g", "gyro_uncalibrated"), ("a", "accelerometer")):
            base = f"{d}/processed_log/IMU/{name}/"
            try:
                t, v = records._npy(base + "t"), records._npy(base + "value")
            except (OSError, ValueError):
                continue
            parts[key + "t"].append(t)
            parts[key + "v"].append(v[:, :3])
    out = {}
    for k in ("g", "a"):
        t, v = np.concatenate(parts[k + "t"]), np.concatenate(parts[k + "v"])
        order = np.argsort(t)
        out[k] = (t[order], v[order])
    return out


def write_gpx(path, times, lat, lon, seed=1, noise=3.0, pad=60.0):
    """times: the drive's clock. Returns the true offset: drive time = GPX time + offset."""
    g = np.random.default_rng(seed)
    t0 = times[0]
    grid = np.arange(t0 - pad, times[-1] + pad, 1.0) + .37
    la, lo = np.interp(grid, times, lat), np.interp(grid, times, lon)     # parked before and after
    n = np.zeros(2)
    with open(path, "w") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<gpx version="1.1" creator="comma_drive" '
                'xmlns="http://www.topografix.com/GPX/1/1">\n<trk><trkseg>\n')
        for t, a, o in zip(grid, la, lo):
            n = .97 * n + g.normal(0, noise * np.sqrt(1 - .97 ** 2), 2)    # GPS error drifts slowly
            stamp = datetime.datetime.fromtimestamp(GPX_EPOCH + (t - t0), datetime.timezone.utc)
            f.write(f'<trkpt lat="{a + n[0] / 110990:.7f}" lon="{o + n[1] / (111320 * np.cos(np.radians(a))):.7f}">'
                    f'<time>{stamp.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]}Z</time></trkpt>\n')
        f.write("</trkseg></trk>\n</gpx>\n")
    return float(t0 - GPX_EPOCH)


def convert(name, out, seconds=None, skip=0.0, gpx=None, quality=90, height=None, obd_delay=.2):
    dirs = records.segment_dirs(name)
    series = records.comma_series(name)
    t = series["t"]
    start_t = t[0] + skip
    end_t = t[-1] if seconds is None else min(t[-1], start_t + seconds)
    os.makedirs(out, exist_ok=True)

    imu = read_imu(dirs)
    gt, gv = imu["g"]
    at, av = imu["a"]
    accel = np.column_stack([np.interp(gt, at, av[:, k]) for k in range(3)])
    camera = dict(f=455.0, cx=290.75, cy=218.25, dist=[], size=[582, 437],
                  height=height or splits.HEIGHT[splits.all_comma()[name][1].split("|")[0]])
    lat, lon = records.SF.latlon(series["truth"][:, 0], series["truth"][:, 1])
    i0 = int(np.searchsorted(t, start_t))
    meta = dict(camera=camera, gyro_up=drive.gyro_up_from_accel(accel).round(5).tolist(),
                start=dict(lat=float(lat[i0]), lon=float(lon[i0]),
                           compass=float(heading_to_compass(series["head"][i0]))),
                source=f"comma2k19 {name}")
    w = drive.DriveWriter(out, meta)

    for s in np.arange(gt.searchsorted(start_t), gt.searchsorted(end_t)):
        w.add_imu(gt[s], gv[s], accel[s])
    tk = np.arange(start_t, end_t, 1 / 3.0)
    v = speed.simulate_obd(t, series["speed"], tk + obd_delay, lat=obd_delay)
    for a, b in zip(tk, v):
        w.add_obd(a + obd_delay, round(b * 3.6))

    for d in dirs:
        ft = records._npy(d + "/global_pose/frame_times")
        if ft[-1] < start_t or ft[0] > end_t:
            continue
        for i, (a, grey) in enumerate(drive.video_frames(d + "/video.hevc", ft)):
            if i % 2 or a < start_t:
                continue
            if a > end_t:
                break
            small = cv2.resize(grey, tuple(camera["size"]), interpolation=cv2.INTER_AREA)
            w.add_frame(a, drive.encode_jpeg(small, quality))
    w.close()

    keep = (t >= start_t) & (t <= end_t)
    ref = drive.CsvWriter(f"{out}/ref.csv", ("t", "lat", "lon"))
    for a, b, c in zip(t[keep][::2], lat[keep][::2], lon[keep][::2]):
        ref.row(float(a), f"{b:.7f}", f"{c:.7f}")
    ref.close()
    offset = None
    if gpx:
        offset = write_gpx(gpx, t[keep], lat[keep], lon[keep])
    return w.count, offset


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--skip", type=float, default=0.0, help="start this many seconds into the drive")
    ap.add_argument("--gpx")
    a = ap.parse_args()
    count, offset = convert(a.name, a.out, a.seconds, a.skip, a.gpx)
    print(json.dumps(dict(count, gpx_offset=offset)), file=sys.stderr)
