#!/usr/bin/env python3
"""Turn the phone's GPS track of a test drive (GPX) into ref.csv in the drive folder.

    tools/import_ref.py DRIVE_DIR track.gpx

The Pi has no clock that can be trusted, so the two recordings are lined up by their content: the
speed from the GPS track against the speed from the OBD adapter, then (finer) the turn rate from
the GPS track against the gyro. Without an OBD adapter the turns alone are used, which needs a
drive with several turns. The phone must have been recording real GPS (no simulation running).
"""
import argparse
import datetime
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from carnav import drive            # noqa: E402
from carnav.geo import Local        # noqa: E402

DT = .2                 # grid for matching, s
SPEED_WIN = 2.0         # s: both speeds are averaged over this
TURN_WIN = 4.0          # s: and both turn rates over this


def say(msg):
    print(msg, file=sys.stderr, flush=True)


def read_gpx(path):
    """-> (epoch seconds, lat, lon), sorted, one point per time."""
    pts = []
    for el in ET.parse(path).getroot().iter():
        if el.tag.rsplit("}", 1)[-1] != "trkpt":
            continue
        stamp = next((c.text for c in el if c.tag.rsplit("}", 1)[-1] == "time" and c.text), None)
        if stamp is None:
            continue
        t = datetime.datetime.fromisoformat(stamp.strip().replace("Z", "+00:00"))
        if t.tzinfo is None:
            t = t.replace(tzinfo=datetime.timezone.utc)
        pts.append((t.timestamp(), float(el.get("lat")), float(el.get("lon"))))
    if len(pts) < 10:
        raise SystemExit(f"{path}: fewer than 10 track points with times")
    a = np.array(sorted(pts))
    a = a[np.r_[True, np.diff(a[:, 0]) > 1e-3]]
    return a[:, 0], a[:, 1], a[:, 2]


class Mean:
    """Average of a time series over [t - w/2, t + w/2], for any t."""

    def __init__(self, t, v, window):
        self.g = np.arange(t[0], t[-1], .05)
        self.c = np.r_[0.0, np.cumsum(np.interp(self.g, t, v))]
        self.half = window / 2

    def __call__(self, t):
        i = np.searchsorted(self.g, t - self.half)
        j = np.searchsorted(self.g, t + self.half)
        return (self.c[j] - self.c[i]) / np.maximum(j - i, 1)

    def inside(self, t):
        return (t - self.half >= self.g[0]) & (t + self.half <= self.g[-1])


class Track:
    """Speed (m/s) and turn rate (rad/s, left positive) along a GPX track, on its own clock."""

    def __init__(self, t, lat, lon):
        self.t = np.arange(t[0], t[-1], DT)
        xy = Local(lat[0], lon[0]).xy(lat, lon)
        x, y = np.interp(self.t, t, xy[:, 0]), np.interp(self.t, t, xy[:, 1])
        # distance covered across the window (central difference of position)
        self.speed, self.vx, self.vy = self._diff(x, y, SPEED_WIN)
        s, vx, vy = self._diff(x, y, 2.0)
        course = np.unwrap(np.arctan2(vy, vx))
        k = int(round(TURN_WIN / DT / 2))
        self.turn = np.zeros(len(self.t))
        self.turn[k:-k] = (course[2 * k:] - course[:-2 * k]) / (2 * k * DT)
        self.turn_ok = np.zeros(len(self.t), bool)
        slow = s < 4.0                      # course is meaningless when slow
        for i in range(k, len(self.t) - k):
            self.turn_ok[i] = not slow[i - k:i + k + 1].any()
        # a gap in the track makes straight-line motion up: leave those stretches out
        gap = np.zeros(len(self.t), bool)
        for a, b in zip(t[:-1], t[1:]):
            if b - a > 4:
                gap |= (self.t > a) & (self.t < b)
        self.speed_ok = ~gap
        self.turn_ok &= ~gap

    @staticmethod
    def _diff(x, y, window):
        k = int(round(window / DT / 2))
        vx, vy = np.zeros(len(x)), np.zeros(len(y))
        vx[k:-k] = (x[2 * k:] - x[:-2 * k]) / (2 * k * DT)
        vy[k:-k] = (y[2 * k:] - y[:-2 * k]) / (2 * k * DT)
        return np.hypot(vx, vy), vx, vy


def drive_signals(folder):
    with open(f"{folder}/meta.json") as f:
        meta = json.load(f)
    frames = drive.read_csv(f"{folder}/frames.csv")["t"]
    speed = turn = None
    if os.path.exists(f"{folder}/obd.csv"):
        obd = drive.read_csv(f"{folder}/obd.csv")
        if len(obd["t"]) > 20:
            speed = Mean(obd["t"], obd["kmh"] / 3.6, SPEED_WIN)
    if os.path.exists(f"{folder}/imu.csv"):
        imu = drive.read_csv(f"{folder}/imu.csv")
        if len(imu["t"]) > 100:
            try:
                up = np.asarray(meta["gyro_up"], float) if "gyro_up" in meta else \
                    drive.gyro_up_from_accel(np.column_stack([imu["ax"], imu["ay"], imu["az"]]))
                up = up / np.linalg.norm(up)
                w = np.column_stack([imu["gx"], imu["gy"], imu["gz"]]) @ up
                turn = Mean(imu["t"], w, TURN_WIN)
            except ValueError as e:
                say(f"gyro not used: {e}")
    return meta, frames, speed, turn


def overlaps(track, signal, offsets, ok):
    """For each offset: indices of track samples that fall inside the drive."""
    for d in offsets:
        i = np.flatnonzero(ok & signal.inside(track.t + d))
        yield d, i


def speed_scores(track, speed, offsets, need):
    """RMS speed difference (m/s) at each offset, inf where there is too little to compare."""
    out = np.full(len(offsets), np.inf)
    for n, (d, i) in enumerate(overlaps(track, speed, offsets, track.speed_ok)):
        if len(i) < need:
            continue
        a, b = speed(track.t[i] + d), track.speed[i]
        if a.std() < 1.0:                   # parked all the way through says nothing
            continue
        out[n] = np.sqrt(np.mean(np.minimum((a - b) ** 2, 25.0))) * (1 + .3 * (1 - min(len(i) / (need / .6), 1)))
    return out


def turn_scores(track, turn, offsets, need):
    """Correlation of the turn rates at each offset, nan where there is too little turning."""
    out = np.full(len(offsets), np.nan)
    for n, (d, i) in enumerate(overlaps(track, turn, offsets, track.turn_ok)):
        if len(i) < need:
            continue
        a, b = turn(track.t[i] + d), track.turn[i]
        if a.std() < np.radians(1.5) or b.std() < 1e-6:
            continue
        out[n] = np.corrcoef(a, b)[0, 1]
    return out


def best_and_rival(offsets, cost, apart=15.0):
    """Index of the lowest cost, and the lowest cost elsewhere (how unique the answer is)."""
    i = int(np.nanargmin(cost))
    far = np.abs(offsets - offsets[i]) > apart
    rest = cost[far]
    rest = rest[np.isfinite(rest)]
    return i, (rest.min() if len(rest) else np.inf)


def align(track, frames, speed, turn):
    """-> (offset so that drive time = GPS time + offset, report dict)."""
    t0, t1 = frames[0], frames[-1]
    duration = min(t1 - t0, track.t[-1] - track.t[0])
    offsets = np.arange(t0 - track.t[-1] + 30, t1 - track.t[0] - 30, 1.0)
    if not len(offsets):
        raise SystemExit("the drive or the track is shorter than 30 s")
    info = {}
    if speed is not None:
        need = int(.6 * duration / DT)
        cost = speed_scores(track, speed, offsets, need)
        if not np.isfinite(cost).any():
            raise SystemExit("could not compare speeds: does the track cover this drive, with some movement?")
        i, rival = best_and_rival(offsets, cost)
        fine = np.arange(offsets[i] - 2, offsets[i] + 2.01, .05)
        fc = speed_scores(track, speed, fine, need)
        d = float(fine[np.argmin(fc)])
        info = dict(method="speed", speed_rms_ms=float(fc.min()), uniqueness=float(rival / max(cost[i], .05)))
    elif turn is not None:
        need = int(.3 * duration / DT)
        c = turn_scores(track, turn, offsets, need)
        if not np.isfinite(c).any():
            raise SystemExit("no OBD speed, and not enough turns to line the track up: use --offset")
        cost = 1 - c
        i, rival = best_and_rival(offsets, cost)
        d = float(offsets[i])
        info = dict(method="turns", uniqueness=float(rival / max(cost[i], .02)))
    else:
        raise SystemExit("the drive has neither speed nor gyro: use --offset")

    if turn is not None:        # finer: the gyro has none of the speed reading's delay
        fine = np.arange(d - 3, d + 3.01, .05)
        need = int(30 / DT)
        c = turn_scores(track, turn, fine, need)
        if np.isfinite(c).any():
            best = float(np.nanmax(c))
            info["turn_correlation"] = best
            if best > .6:
                t = float(fine[np.nanargmax(c)])
                if speed is not None:
                    info["speed_delay_s"] = round(d - t, 2)
                d = t
                info["method"] += "+turns" if info["method"] == "speed" else ""
            elif np.nanmin(c) < -.6:
                info["warning"] = "turns match upside down: gyro_up in meta.json has the wrong sign"
    return d, info


def import_ref(folder, gpx, offset=None, dry_run=False):
    meta, frames, speed, turn = drive_signals(folder)
    if not len(frames):
        raise SystemExit(f"{folder} has no frames")
    t, lat, lon = read_gpx(gpx)
    info = dict(method="given")
    if offset is None:
        offset, info = align(Track(t, lat, lon), frames, speed, turn)
    td = t + offset
    keep = (td >= frames[0] - 2) & (td <= frames[-1] + 2)
    if keep.sum() < 10:
        raise SystemExit("the track does not overlap the drive")
    covered = (min(td[keep][-1], frames[-1]) - max(td[keep][0], frames[0])) / max(frames[-1] - frames[0], 1)
    gaps = int((np.diff(td[keep]) > 5).sum())
    info.update(offset_s=round(float(offset), 3), points=int(keep.sum()), covers=round(float(covered), 3),
                gaps_over_5s=gaps, file=os.path.basename(gpx))
    good = info["method"] == "given" or (info.get("uniqueness", 0) > 1.3 and info.get("speed_rms_ms", 0) < 2.0)
    say(json.dumps(info, indent=1))
    if "warning" in info:
        say("WARNING: " + info["warning"])
    if not good:
        say("WARNING: the match is doubtful; check it before trusting any error figures")
    if not dry_run:
        w = drive.CsvWriter(f"{folder}/ref.csv", ("t", "lat", "lon"))
        for a, b, c in zip(td[keep], lat[keep], lon[keep]):
            w.row(float(a), f"{b:.7f}", f"{c:.7f}")
        w.close()
        meta["ref"] = info
        drive.write_json(f"{folder}/meta.json", meta)
        say(f"wrote {folder}/ref.csv")
    return offset, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("drive")
    ap.add_argument("gpx")
    ap.add_argument("--offset", type=float, help="drive time minus GPS epoch time, s (skips the matching)")
    ap.add_argument("--dry-run", action="store_true", help="report the match, write nothing")
    a = ap.parse_args()
    import_ref(a.drive, a.gpx, a.offset, a.dry_run)
