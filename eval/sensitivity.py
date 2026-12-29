"""How much do the assumptions matter? Scores OBD + camera + gyro under one changed assumption at a time.

usage: sensitivity.py [SETS] [--seeds N] [--procs N]      (default dev,val, 2 seeds)
"""
import argparse
import contextlib
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval import evaluate as ev, records   # noqa: E402

BASE = ["bank=5", "n=1500"]
CASES = {
    "as assumed": [],
    "OBD 1 reading/s": ["obd.hz=1"],
    "OBD 0.8 s late": ["obd.lat=0.8"],
    "OBD reads exact": ["obd.gain=1.0"],
    "OBD reads 8% high": ["obd.gain=1.08"],
    "gyro noise +0.5 deg/s": ["gyro.noise=0.5"],
    "gyro zero +3 deg/s": ["gyro.bias=3"],
    "gyro scale +3%": ["gyro.scale=1.03"],
    "focal length -10%": ["solver.focal=0.9"],
    "focal length +10%": ["solver.focal=1.1"],
    "start 30 m, 20 deg off": ["start.pos=30", "start.deg=20"],
    "start 100 m off": ["start.pos=100"],
    "start heading 60 deg off": ["start.deg=60"],
    "start heading unknown": ["start.unknown=1"],
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="?", default="dev,val")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--mode", default="obd+fus")
    ap.add_argument("--only")
    ap.add_argument("--cases", help='own cases, "label:p=v,p=v;label:..." instead of the built-in list')
    ap.add_argument("--base", default=",".join(BASE), help="parameters used in every case")
    a = ap.parse_args()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    names = records.names_for(a.sets)
    print(f"{a.mode}, {a.sets}, {a.seeds} seeds     median     p95     p99   worst  <25m  >100m  lost")
    cases = CASES
    if a.cases:
        cases = {c.split(":")[0]: [p for p in c.split(":", 1)[1].split(",") if p] for c in a.cases.split(";")}
    for label, params in cases.items():
        if a.only and label not in a.only.split(";"):
            continue
        kw = ev.parse_params([p for p in a.base.split(",") if p] + params)
        ev.MAPS.clear() if kw[3] else None
        res = ev.evaluate(names, [a.mode], a.seeds, *kw, procs=a.procs)
        with contextlib.redirect_stdout(io.StringIO()):
            s = ev.summarise(res, [a.mode], names)[a.mode]
        print(f"{label:28s} {s['median']:7.1f} {s['p95']:7.1f} {s['p99']:7.1f} {s['worst']:7.0f} "
              f"{100 * s['within25']:4.0f}% {100 * s['over100']:5.2f}% {s['lost_runs']:3d}/{s['runs']}", flush=True)
