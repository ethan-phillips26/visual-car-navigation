"""Per-pair view of the detector during the backward part of e2e.py."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/experiments/reverse")
import e2e                                         # noqa: E402
from carnav import live, reverse                   # noqa: E402

name, which = sys.argv[1], int(sys.argv[2])
real = reverse.Detector.step


def spy(self, z, ms, dt, height):
    want = max(ms * 3.6, 3.0) / 3.6 * dt / height
    r = z / want
    out = real(self, z, ms, dt, height)
    spy.n += 1
    if spy.n <= 200 and spy.n % 3 == 0:
        print(f"pair {spy.n:4d} v {ms * 3.6:4.0f} km/h points {len(z):3d} fwd {int(((r > .5) & (r < 2)).sum()):3d} "
              f"back {int(((r < -.5) & (r > -2)).sum()):3d} median ratio {np.median(r) if len(r) else np.nan:+.2f} "
              f"-> {'REVERSING' if out else ''}")
    return out


spy.n = 0
reverse.Detector.step = spy
e2e.run(name, 25, 5, which)
