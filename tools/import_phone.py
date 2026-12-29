#!/usr/bin/env python3
"""Prepare a drive recorded with the iPhone app (ios/) for tools/navigate.py --replay.

    tools/import_phone.py DRIVE_DIR --speed gps      # GPS speed, made to look like an OBD adapter's
    tools/import_phone.py DRIVE_DIR --speed arkit    # speed from ARKit's own tracking, no GPS
    tools/import_phone.py DRIVE_DIR --speed none     # camera and gyro only

Writes ref.csv (GPS positions, for the start and the score) and obd.csv (the chosen speed), and adds
the gyro's direction and zero to meta.json. Can be run again with another --speed. Also reports how
well ARKit's distance agrees with GPS.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from carnav import drive, sensors, speed        # noqa: E402

MAX_ACCURACY = 25.0     # m: GPS positions worse than this are left out
OBD_HZ = 3.0            # readings a second of the imitated adapter
ARKIT_HZ = 5.0
ARKIT_WINDOW = 0.5      # s: distance is measured over this
MAX_SPEED = 70.0        # m/s: a faster ARKit step is its map jumping, not the car
COMPARE = 10.0          # s: stretches over which distances are compared


def say(msg):
    print(msg, file=sys.stderr, flush=True)


def write_csv(path, head, columns, formats):
    with open(path + ".tmp", "w") as f:
        f.write(",".join(head) + "\n")
        for row in zip(*columns):
            f.write(",".join(format(v, s) for v, s in zip(row, formats)) + "\n")
    os.replace(path + ".tmp", path)


def in_order(d):
    """Rows sorted by time, one per time."""
    order = np.argsort(d["t"], kind="stable")
    keep = order[np.r_[True, np.diff(d["t"][order]) > 1e-4]] if len(order) else order
    return {k: v[keep] for k, v in d.items()}


def gps_speed(gps):
    """(t, m/s) of the readings with a valid speed."""
    ok = gps["speed"] >= 0
    return gps["t"][ok], gps["speed"][ok]


def arkit_speed(pose):
    """(t, m/s) from ARKit's position, using only the past. Nothing where it was not tracking."""
    t, good = pose["t"], pose["state"] == 2
    xyz = np.column_stack([pose["x"], pose["y"], pose["z"]])
    out_t, out_v = [], []
    due = -np.inf
    for i in range(len(t)):
        j = int(np.searchsorted(t, t[i] - ARKIT_WINDOW - .01))
        if t[i] < due or t[i] - t[j] < .6 * ARKIT_WINDOW or not good[j:i + 1].all():
            continue
        step = np.linalg.norm(np.diff(xyz[j:i + 1], axis=0), axis=1) / np.diff(t[j:i + 1])
        if step.max() > MAX_SPEED:
            continue
        out_t.append(t[i])
        out_v.append(np.linalg.norm(xyz[i] - xyz[j]) / (t[i] - t[j]))
        due = t[i] + 1 / ARKIT_HZ - .01
    return np.array(out_t), np.array(out_v)


def distance_ratios(t, v, gt, gv):
    """ARKit distance / GPS distance over stretches where both exist and the car was moving."""
    out = []
    if len(t) < 2 or len(gt) < 2:
        return np.array(out)
    for a in np.arange(max(t[0], gt[0]), min(t[-1], gt[-1]) - COMPARE, COMPARE):
        mine, gps = (t >= a) & (t <= a + COMPARE), (gt >= a) & (gt <= a + COMPARE)
        if mine.sum() < .8 * COMPARE * ARKIT_HZ or gps.sum() < .7 * COMPARE or gv[gps].mean() < 3:
            continue
        out.append(v[mine].mean() / gv[gps].mean())
    return np.array(out)


def parked(imu, speeds):
    """First parked reading of the gyro, as the recorder on the Pi takes it: (gyro, accel) or None."""
    t = imu["t"]
    g = np.column_stack([imu["gx"], imu["gy"], imu["gz"]])
    a = np.column_stack([imu["ax"], imu["ay"], imu["az"]])
    span = sensors.PARKED_SECONDS + .5
    for end in np.arange(t[0] + span, t[-1], .5):
        i, j = np.searchsorted(t, (end - span, end))
        seen = [s for s in speeds if s[0] <= end]
        if speeds and not seen:
            continue
        r = sensors.parked_reading(list(zip(t[i:j], g[i:j], a[i:j])), seen, bool(speeds))
        if r is not None:
            return r
    return None


def import_phone(folder, source="gps", log=say):
    """-> report dict."""
    with open(f"{folder}/meta.json") as f:
        meta = json.load(f)
    frames = drive.read_csv(f"{folder}/frames.csv")["t"]
    imu = in_order(drive.read_csv(f"{folder}/imu.csv"))
    gps = in_order(drive.read_csv(f"{folder}/gps.csv"))
    pose = in_order(drive.read_csv(f"{folder}/arkit.csv"))
    if len(frames) < 2 or len(imu["t"]) < 2:
        raise SystemExit(f"{folder}: no pictures or no motion data")
    if gps["simulated"].any():
        raise SystemExit("the phone's location was simulated during this drive: its GPS is not a reference")

    length = frames[-1] - frames[0]
    report = dict(seconds=float(length), frame_rate=float((len(frames) - 1) / length),
                  longest_frame_gap=float(np.diff(frames).max()),
                  motion_rate=float((len(imu["t"]) - 1) / (imu["t"][-1] - imu["t"][0])))
    log(f"{length:.0f} s, {report['frame_rate']:.1f} pictures/s (longest gap {report['longest_frame_gap']:.2f} s), "
        f"motion {report['motion_rate']:.0f}/s")

    good = gps["accuracy"] <= MAX_ACCURACY
    if good.sum() < 2:
        raise SystemExit(f"fewer than two GPS positions within {MAX_ACCURACY:.0f} m")
    write_csv(f"{folder}/ref.csv", ("t", "lat", "lon"), (gps["t"][good], gps["lat"][good], gps["lon"][good]),
              (".3f", ".8f", ".8f"))
    log(f"GPS: {good.sum()} of {len(good)} positions used, typically within {np.median(gps['accuracy'][good]):.0f} m")

    gt, gv = gps_speed(gps)
    at, av = arkit_speed(pose)
    report["arkit_tracking"] = float((pose["state"] == 2).mean()) if len(pose["t"]) else 0.0
    ratios = distance_ratios(at, av, gt, gv)
    log(f"ARKit: tracking {report['arkit_tracking']:.0%} of the time")
    if len(ratios):
        report["arkit_ratio"] = [float(x) for x in np.percentile(ratios, (10, 50, 90))]
        lo, mid, hi = report["arkit_ratio"]
        log(f"ARKit distance / GPS distance over {COMPARE:.0f} s: median {mid:.2f}, "
            f"8 in 10 between {lo:.2f} and {hi:.2f} ({len(ratios)} stretches)")
    else:
        log("ARKit distance could not be compared with GPS")

    path = f"{folder}/obd.csv"
    speeds = []
    if source == "none":
        if os.path.exists(path):
            os.remove(path)
    else:
        if source == "gps":
            if len(gt) < 2:
                raise SystemExit("no GPS speed in this drive")
            t = np.arange(gt[0], gt[-1], 1 / OBD_HZ)
            kmh = speed.simulate_obd(gt, gv, t, hz=OBD_HZ) * 3.6
        else:
            if len(at) < 2:
                raise SystemExit("ARKit never tracked long enough to give a speed")
            t, kmh = at, av * 3.6
        kmh = np.floor(kmh + 1e-6)
        write_csv(path, drive.OBD_HEAD, (t, kmh), (".6f", ".0f"))
        speeds = list(zip(t, kmh))
    log(f"speed for the replay: {source}")

    for key in ("gyro_up", "gyro_zero"):
        meta.pop(key, None)
    still = parked(imu, speeds)
    if still is None:
        log("WARNING: the car never stood still long enough for a parked gyro reading")
        meta["gyro_up"] = [float(x) for x in drive.gyro_up_from_accel(
            np.column_stack([imu["ax"], imu["ay"], imu["az"]]))]
    else:
        meta["gyro_up"] = [float(x) for x in still[1] / np.linalg.norm(still[1])]
        meta["gyro_zero"] = [float(x) for x in still[0]]
    meta["speed_source"] = source
    drive.write_json(f"{folder}/meta.json", meta)
    report["parked"] = still is not None
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("drive")
    ap.add_argument("--speed", choices=("gps", "arkit", "none"), default="gps")
    o = ap.parse_args()
    import_phone(o.drive, o.speed)


if __name__ == "__main__":
    main()
