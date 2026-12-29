"""Would "go back to the last confident point and replay with many particles" have saved the lost runs?

Online information only: a checkpoint is taken whenever the bank is confident (spread < CONF); when
the spread later exceeds TRIG, a big filter starts at the newest checkpoint at least BACK metres
before the trigger and replays the odometry from there to the end. The truth is used only to score.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from carnav import filter as pf              # noqa: E402
from eval import evaluate, records           # noqa: E402

CONF, TRIG, BACK = 25.0, 150.0, 800.0
CASES = [("boreas_night", 0), ("boreas_night", 3), ("pie_s3", 0), ("pie_s3", 1), ("pie_s3", 3)]


def run(name, seed, n=int(os.environ.get("N", 20000))):
    evaluate.load_maps([name], {})
    r = records.load(name)
    first = int(len(r["dt"]) * (seed % 5) / 5)
    evaluate.ego_output(name, "s", {}, {})
    dist, yaw, rec = evaluate.inputs(name, "obd+fus", {}, {}, None, seed, first)
    g = np.random.default_rng(100 + seed)
    th = np.radians(5) * g.normal()
    start = rec["truth"][first] + g.normal(0, 7, 2)
    M = evaluate.MAPS[evaluate.map_key(name)]
    bank = pf.FilterBank(M, start, rec["head"][first] + th, pf.Params(n=pf.BANK_PARTICLES), seed=seed, k=pf.BANK)
    checks, driven, trig = [(first, 0.0, start, rec["head"][first] + th, None)], 0.0, None
    for i in range(first, len(dist)):
        x, y, h, sd, fit = bank.step(dist[i], yaw[i], dt=rec["dt"][i])
        driven += dist[i]
        if sd < CONF and fit > -1.5 and driven - checks[-1][1] > 200:
            sc = float(np.mean([f.fsc for f in bank.filters if f.fsc is not None] or [1.0]))
            checks.append((i + 1, driven, np.array([x, y]), h, sc))
        if sd > TRIG:
            trig = i
            break
    if trig is None:
        print(f"{name} seed {seed}: never triggered")
        return
    old = [c for c in checks if driven - c[1] >= BACK] or checks[:1]
    j, at, xy0, h0, sc = old[-1]
    p = pf.Params(n=n, p0=25.0, h0=8.0, **({} if sc is None else dict(scale0=sc, sscale=.02)))
    f = pf.MapFilter(M, xy0, h0, p, seed=seed + 7)
    err = []
    for i in range(j, len(dist)):
        x, y, h, sd, fit = f.step(dist[i], yaw[i], dt=rec["dt"][i])
        err.append((np.hypot(x - rec["truth"][i, 0], y - rec["truth"][i, 1]), sd, i))
    e = np.array(err)
    k = trig - j
    print(f"{name} seed {seed}: trigger {(trig - first) / 600:.1f} min, checkpoint {(driven - at) / 1000:.1f} km back "
          f"(true error there {np.linalg.norm(xy0 - rec['truth'][j - 1 if j else 0]):.0f} m) | replay at trigger: err {e[k, 0]:.0f} "
          f"sd {e[k, 1]:.0f} | rest of drive median {np.median(e[k:, 0]):.0f} p95 {np.percentile(e[k:, 0], 95):.0f} "
          f"max {e[k:, 0].max():.0f}", flush=True)


if __name__ == "__main__":
    for c in CASES:
        run(*c)
