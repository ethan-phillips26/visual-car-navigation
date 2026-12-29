"""Per-drive sensor errors against the reference (for understanding failures; uses truth).

usage: diagnose.py SET_OR_NAMES
Camera: distance ratio and 1 sigma turn error over 10 s windows (solver with and without OBD hint).
Gyro: its zero error (median over the drive) and how much that moves; quiet stops available.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval import evaluate as ev, records   # noqa: E402


def windows(x, n=100):
    return np.add.reduceat(x, np.arange(0, len(x), n))


if __name__ == "__main__":
    names = records.names_for(sys.argv[1])
    deg = np.degrees
    print(f"{'drive':18s} {'cam dist':>8s} {'cam turn err deg/10s':>21s} {'obd+cam turn':>12s} "
          f"{'gyro zero deg/s':>15s} {'moves':>6s} {'stops':>6s} {'first stop s':>12s}")
    for n in names:
        rec = records.load(n)
        dt = rec["dt"]
        true_turn = np.r_[0, np.diff(np.unwrap(rec["head"]))]
        true_dist = rec["vtrue"] * dt
        c = ev.ego_output(n, "c", {}, {})
        s = ev.ego_output(n, "s", {}, {})
        height = float(rec["height"])
        ratio = (c[:, 1] * height).sum() / true_dist.sum()
        ec = deg(windows(c[:, 0] - true_turn))
        es = deg(windows(s[:, 0] - true_turn))
        line = f"{n:18s} {ratio:8.2f} {np.sqrt(np.mean(ec**2)):10.1f} ({np.percentile(np.abs(ec), 99):5.1f} p99) " \
               f"{np.sqrt(np.mean(es**2)):12.1f}"
        if "gyro" in rec:
            moving = rec["vtrue"] > 3
            e = windows((rec["gyro"] - true_turn / dt) * moving) / np.maximum(windows(moving.astype(float)), 1)
            e = e[windows(moving.astype(float)) > 50]
            stop = rec["vtrue"] < .1
            edges = np.flatnonzero(np.diff(np.r_[0, stop.astype(int), 0]))
            spans = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a > 20]
            first = (rec["t"][spans[0][0]] - rec["t"][0]) if spans else np.nan
            line += f" {deg(np.median(e)):15.2f} {deg(np.percentile(e, 90) - np.percentile(e, 10)):6.2f} " \
                    f"{len(spans):6d} {first:12.0f}"
        print(line)
