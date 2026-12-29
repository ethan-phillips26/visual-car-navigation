"""End-to-end check of the reverse detector in the live pipeline.

A "departure from a parking space" is made from a real drive: find where the car pulls away from a
standstill, play the first ~LEN metres BACKWARD (frames in reverse order, gyro negated: the car backs
from B to A), then play forward from A as recorded. Runs the navigator with and without the detector.

usage: e2e.py DRIVE [--len 25] [--after 90]
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from carnav import drive, live, reverse, speed     # noqa: E402
from carnav.geo import heading_to_compass          # noqa: E402
from eval import records                           # noqa: E402
sys.path.insert(1, ROOT + "/tools")
from replay import CommaSource, load_roads         # noqa: E402


def departures(series, length, after):
    """(index of standstill, index where `length` m have been driven), slow all the way."""
    t, v = series["t"], series["speed"]
    dist = np.r_[0, np.cumsum(v[1:] * np.diff(t))]
    out, i = [], 0
    while i < len(t) - 1:
        if v[i] < .1 and v[min(i + 1, len(v) - 1)] >= .1:
            j = int(np.searchsorted(dist, dist[i] + length))
            if j < len(t) and t[j] + 1 < t[-1] - after and v[i:j].max() < 6.5 and t[j] - t[i] < 30:
                out.append((i, j))
                i = j
        i += 1
    return out


def run(name, length, after, which=0, seed=0):
    src = CommaSource(name)
    s = src.series
    t = s["t"]
    deps = departures(s, length, after)
    if len(deps) <= which:
        return None
    i, j = deps[which]
    t_a, t_b, t_end = t[i] - 2.0, t[j], t[j] + after
    # frames between t_a and t_end
    frames = []
    for d in records.segment_dirs(name):
        ft = records._npy(d + "/global_pose/frame_times")
        if ft[-1] < t_a or ft[0] > t_end:
            continue
        for k, (a, g) in enumerate(drive.video_frames(d + "/video.hevc", ft)):
            if k % 2 == 0 and t_a <= a <= t_end:
                frames.append((float(a), g))
    gyro_t = np.arange(t_a, t_end, .01)
    g = -np.concatenate([records._npy(d + "/processed_log/IMU/gyro_uncalibrated/value")[:, 2:3]
                         for d in records.segment_dirs(name)])[:, 0]
    gt = np.concatenate([records._npy(d + "/processed_log/IMU/gyro_uncalibrated/t") for d in records.segment_dirs(name)])
    o = np.argsort(gt)
    g, gt = -g[o] if False else g[o], gt[o]
    zero = float(np.median(np.interp(t[s["speed"] < .05], gt, g))) if (s["speed"] < .05).any() else 0.0

    # the made-up drive: clock T. Backward part: t_b -> t_a, then forward t_a -> t_end
    back = t_b - t_a

    def source_time(T):
        return np.where(T < back, t_b - T, t_a + (T - back))

    T_frames = [(t_b - a, f) for a, f in reversed(frames) if a <= t_b] + [(back + a - t_a, f) for a, f in frames if a >= t_a]
    T_gyro = np.arange(0, back + (t_end - t_a), .01)
    st = source_time(T_gyro)
    w = np.interp(st, gt, g)
    w = np.where(T_gyro < back, -(w - zero) + zero, w)          # turning reverses with time; the zero error does not
    T_spd = np.arange(0, T_gyro[-1], 1 / 3.)
    spd = speed.simulate_obd(T_gyro, np.interp(source_time(T_gyro), t, s["speed"]), T_spd)
    xy = np.column_stack([np.interp(source_time(T_gyro), t, s["truth"][:, k]) for k in (0, 1)])

    road = load_roads(src)
    lat, lon = src.local.latlon(*np.array([np.interp(t_b, t, s["truth"][:, k]) for k in (0, 1)]))
    head = np.interp(t_b, t, s["head"])
    events = sorted([(a + .2, 0, v) for a, v in zip(T_spd, spd)] + [(a, 1, v) for a, v in zip(T_gyro, w)]
                    + [(a, 2, f) for a, f in T_frames], key=lambda e: (e[0], e[1]))
    res = {}
    for label in ("with detector", "without"):
        nav = live.Navigator(road, (float(lat), float(lon)), float(heading_to_compass(head)), src.camera,
                             gyro_zero=zero, seed=seed)
        if label == "without":
            nav.reverse.step = lambda *a, **k: False
        err, fired = [], []
        for T, kind, v in events:
            if kind == 0:
                nav.add_speed(T, v)
            elif kind == 1:
                nav.add_gyro(T, v)
            else:
                est = nav.add_frame(T, v)
                if est is None:
                    continue
                p = src.local.xy([est.lat], [est.lon])[0]
                truth = np.array([np.interp(T, T_gyro, xy[:, k]) for k in (0, 1)])
                err.append((T, np.linalg.norm(p - truth)))
                fired.append((T, nav.reverse.reversing))
        err, fired = np.array(err), np.array(fired)
        b = err[:, 0] < back
        true_back = fired[:, 0] < back
        res[label] = (np.median(err[b, 1]), err[b, 1].max(), err[np.abs(err[:, 0] - back).argmin(), 1],
                      np.median(err[~b, 1]), err[~b, 1].max(), 100 * np.mean(fired[true_back, 1]),
                      int(fired[~true_back, 1].sum()))
    return back, res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("drives", nargs="+")
    ap.add_argument("--len", type=float, default=25)
    ap.add_argument("--after", type=float, default=60)
    a = ap.parse_args()
    for name in a.drives:
        for which in range(3):
            out = run(name, a.len, a.after, which)
            if out is None:
                break
            back, res = out
            for label, r in res.items():
                print(f"{name} #{which} back {back:.0f} s | {label:13s}: backing median {r[0]:5.1f} max {r[1]:5.1f} "
                      f"at end {r[2]:5.1f} | after median {r[3]:5.1f} max {r[4]:5.1f} | fired {r[5]:.0f}% of backing, "
                      f"{r[6]} steps after", flush=True)
