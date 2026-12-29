"""Where the detector fires on unswapped data: is the car really going backwards there?"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/experiments/reverse")
import detect                      # noqa: E402
from eval import records           # noqa: E402

for name in sys.argv[1:]:
    r = records.load(name)
    v = np.interp(r["t"], r["speed_t"], r["speed_v"]) * 3.6
    det = detect.Detector(.5, 1.0, float(r["height"]))
    on = np.array([det.step(m, s, d) for m, s, d in zip(detect.series(r, False), v, r["dt"])])
    # velocity of the reference along its heading (heading is radians, x east, y north)
    vel = np.gradient(r["truth"], r["t"], axis=0)
    along = vel[:, 0] * np.cos(r["head"]) + vel[:, 1] * np.sin(r["head"])
    idx = np.where(on)[0]
    if not len(idx):
        print(name, "never fires")
        continue
    for g in np.split(idx, np.where(np.diff(idx) > 5)[0] + 1):
        print(f"{name}: at {r['t'][g[0]] - r['t'][0]:.0f} s for {r['dt'][g].sum():.1f} s, "
              f"speed sensor {v[g].mean():.0f} km/h, reference along heading {along[g].mean():+.1f} m/s")
