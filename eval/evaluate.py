"""Score the positioning on recorded drives, several seeds each.

    .venv/bin/python eval/evaluate.py dev                      # tuning drives
    .venv/bin/python eval/evaluate.py val --seeds 5            # accept / reject
    .venv/bin/python eval/evaluate.py dev,val --modes obd+fus --param rate=0.12
    .venv/bin/python eval/evaluate.py boreas,pie              # other cities and cameras (eval/splits.py)

Modes are SPEED+TURN.  SPEED: obd (simulated OBD-II), can (car's exact speed), cam (camera only).
TURN: cam (camera), fus (camera + gyro), gyro (gyro only).
The start is the true position and heading with error added (about 10 m, 5 degrees).
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from dataclasses import fields

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from carnav import filter as pf, fusion, roadmap, solver, speed   # noqa: E402
from carnav.geo import Local                                      # noqa: E402
from eval import records                                          # noqa: E402

EGO = f"{records.DATA}/cache/ego"
OSM = f"{records.DATA}/osm"
MAPS = {}


def code_key(*modules):
    h = hashlib.sha256()
    for m in modules:
        h.update(open(m.__file__, "rb").read())
    return h.hexdigest()[:12]


SOLVER_KEY = code_key(solver)    # of the code actually loaded, even if the file changes during a run


def run_solver(rec, dist, solver_kw):
    cam = tuple(rec["cam"])
    kw = dict(solver_kw)
    every = int(kw.pop("every", 1))   # solve only every Nth pair (saves CPU); the rest report quality 0
    fs = kw.pop("focal", 1.0)         # sensitivity: the solver is told a focal length this factor off
    cam = (cam[0] * fs, cam[1], cam[2])
    ego = solver.Ego(*cam, **kw)
    q = rec["q"].astype(float)
    o = np.r_[0, np.cumsum(rec["n"])]
    return np.array([(*ego.step(q[o[i]:o[i + 1]], None if dist is None else dist[i]), *ego.foe)
                     if i % every == 0 else (0.0, ego.s, 0.0, *ego.foe) for i in range(len(rec["n"]))])


def obd_speed(rec, obd_kw):
    """Speed (m/s) from the OBD adapter at each pair: simulated from the true speed, unless the record
    holds a real OBD reading (speed_is_obd, PIE), which is used as it is (last reading before t)."""
    if rec.get("speed_is_obd"):
        i = np.searchsorted(rec["speed_t"], rec["t"] + 1e-6, side="right") - 1
        return rec["speed_v"][np.clip(i, 0, len(rec["speed_v"]) - 1)]
    return speed.simulate_obd(rec["speed_t"], rec["speed_v"], rec["t"], **obd_kw)


def obd_raw(rec, obd_kw):
    """Distance per pair as read from the adapter (before the rounding correction)."""
    return obd_speed(rec, obd_kw) * rec["dt"]


def ego_output(name, kind, solver_kw, obd_kw):
    """Cached camera motion. kind 's': with OBD distance hint, 'c': camera only."""
    tag = json.dumps([solver_kw, obd_kw if kind == "s" else {}], sort_keys=True)
    d = f"{EGO}/{SOLVER_KEY}-{hashlib.sha256(tag.encode()).hexdigest()[:8]}"
    f = f"{d}/{name}_{kind}.npy"
    if not os.path.exists(f):
        os.makedirs(d, exist_ok=True)
        rec = records.load(name)
        dist = None
        if kind == "s":
            dist = obd_raw(rec, obd_kw)
        out = run_solver(rec, dist, solver_kw)
        np.save(f + ".tmp.npy", out)
        os.replace(f + ".tmp.npy", f)
    return np.load(f)


def startup_zero(rec, sig_deg, rng, first=0):
    """Emulates calibrating the gyro while parked before the drive: its true zero over the first 30 s,
    measured with `sig_deg` deg/s of error. The recorded drives start mid-drive, so it has to come from
    the reference. Only the gyro zero is taken from it."""
    true_rate = np.r_[0, np.diff(np.unwrap(rec["head"]))] / rec["dt"]
    i = slice(first, min(first + 300, len(rec["dt"])))
    moving = rec["vtrue"][i] > 3
    err = rec["gyro"][i] - true_rate[i]
    z = np.median(err[moving]) if moving.sum() > 50 else np.median(err)
    return z + np.radians(sig_deg) * rng.normal()


def inputs(name, mode, solver_kw, obd_kw, gyro_kw=None, seed=0, first=0):
    """(distance per pair, turn per pair, record). The gyro fusion starts at pair `first`."""
    rec = records.load(name)
    spd, yawsrc = mode.split("+")
    kind = "c" if spd == "cam" else "s"
    cam = ego_output(name, kind, solver_kw, obd_kw)
    dt = rec["dt"]
    if spd == "obd":
        dist = speed.obd_distance(obd_speed(rec, obd_kw), dt)
    else:
        if spd == "cam":
            dist = cam[:, 1]
        else:
            dist = np.interp(rec["t"], rec["speed_t"], rec["speed_v"]) * dt
        dist = np.where(dist < .02, 0, dist)
    if yawsrc == "cam":
        yaw = cam[:, 0]
    else:
        g = rec["gyro"]
        kw = dict(gyro_kw or {})
        # sensitivity: a worse gyro (scale error, extra zero offset and white noise, deg/s)
        g = g * kw.pop("scale", 1.0) + np.radians(kw.pop("bias", 0.0)) \
            + np.radians(kw.pop("noise", 0.0)) * np.random.default_rng(300 + seed).normal(size=len(g))
        sig = kw.pop("calib", None)
        args = dict(cam_sig=np.radians(kw.pop("cam_sig", 5.0)))
        if sig is not None:
            args.update(zero=startup_zero(rec, sig, np.random.default_rng(200 + seed), first), zero_sig=np.radians(max(sig, .1)))
        fus = fusion.GyroFusion(**args)
        use_cam = yawsrc == "fus"
        yaw = np.array([fus.step(g[i], dt[i], dist[i], cam[i, 0], cam[i, 2] if use_cam else 0.0) if i >= first else 0.0
                        for i in range(len(dt))])
    return dist, yaw, rec


def car_park(xy, heading, length, left, rng):
    """A made-up way out of a car park to put before a drive: `length` m straight, then a 90 degree turn
    onto the road, ending at (xy, heading). Returns (start xy, start heading, distances, turns)."""
    ds, radius = .3, 6.0
    arc = int(round(radius * np.pi / 2 / ds))
    turn = np.r_[np.zeros(int(round(length / ds))), np.full(arc, (1 if left else -1) * np.pi / 2 / arc)]
    at, h = np.array(xy, float), float(heading)
    for w in turn[::-1]:                        # walk it backwards from the end
        h -= w
        at = at - ds * np.array([np.cos(h + w / 2), np.sin(h + w / 2)])
    n = len(turn)
    return at, h, ds * (1 + .02 * rng.normal(size=n)), turn + .001 * rng.normal(size=n)


def run_one(job):
    name, mode, seed, opts = job
    st = opts.get("start", {})
    first = int(st.get("at", 0) * len(records.load(name)["dt"])) if st.get("at") else 0
    if st.get("starts"):     # seed s starts s % starts of the way through the drive: tests mid-drive starts
        first = int(len(records.load(name)["dt"]) * (seed % int(st["starts"])) / int(st["starts"]))
    dist, yaw, rec = inputs(name, mode, opts["solver"], opts["obd"], opts.get("gyro"), seed, first)
    params = dict(opts["filter"])
    if mode.startswith("cam"):   # camera height known to 3 %
        g = np.random.default_rng(100 + seed)
        dist = dist * float(rec["height"]) * (1 + .03 * g.normal())
        params = {**dict(sscale=.05, rw_scale=.003), **params}
    if mode.endswith("+cam"):
        params = {**dict(tgain=.12), **params}
    origin, facing, dt = rec["truth"][first], rec["head"][first], rec["dt"]
    lead = 0
    if st.get("lot"):
        origin, facing, d0, y0 = car_park(origin, facing, st["lot"], seed % 2, np.random.default_rng(400 + seed))
        lead = len(d0)
        dist, yaw = np.r_[d0, dist[first:]], np.r_[y0, yaw[first:]]
        dt = np.r_[np.full(lead, .1), dt[first:]]
    else:
        dist, yaw, dt = dist[first:], yaw[first:], dt[first:]
    g = np.random.default_rng(100 + seed)
    th = np.radians(st.get("deg", 5)) * g.normal()
    start = origin + g.normal(0, st.get("pos", 7), 2)
    k = params.pop("bank", pf.BANK)       # by default what the live pipeline runs
    if k > 1:
        params.setdefault("n", pf.BANK_PARTICLES)
    heading = None if st.get("unknown") else facing + th
    f = pf.FilterBank(MAPS[map_key(name)], start, heading, pf.Params(**params), seed=seed, k=k)
    out = np.empty((len(dist), 5))
    for i in range(len(dist)):
        out[i] = f.step(dist[i], yaw[i], dt=dt[i])
    out = out[lead:]                            # only the recorded drive is scored
    err = np.linalg.norm(out[:, :2] - rec["truth"][first:], axis=1)
    return (name, mode, seed, err.astype(np.float32), out[:, 3].astype(np.float32), out[:, 4].astype(np.float32),
            out[:, :2].astype(np.float32))


def map_key(name):
    return name if name.startswith(("kitti_", "boreas_", "pie_")) else "sf"


def load_maps(names, map_kw):
    for n in names:
        k = map_key(n)
        if k in MAPS:
            continue
        if k == "sf":
            MAPS[k] = roadmap.RoadMap.from_overpass(f"{OSM}/sf.json", records.SF, **map_kw)
        elif k.startswith(("boreas_", "pie_")):     # one map per drive, projected like its truth
            MAPS[k] = roadmap.RoadMap.from_overpass(f"{OSM}/{k}.json", Local(*records.load(n)["ref"]), **map_kw)
        else:
            ref = records.load(n)["ref"]
            MAPS[k] = roadmap.RoadMap.from_overpass(
                f"{records.DATA}/kitti/roads_{n.split('_')[1]}.json", Local(*ref), **map_kw)


def _solve(job):
    ego_output(*job)


def evaluate(names, modes, seeds, filter_kw=None, solver_kw=None, obd_kw=None, map_kw=None, gyro_kw=None,
             start_kw=None, procs=12):
    filter_kw, solver_kw, obd_kw, map_kw, gyro_kw = (dict(x or {}) for x in
                                                     (filter_kw, solver_kw, obd_kw, map_kw, gyro_kw))
    load_maps(names, map_kw)
    kinds = sorted({"c" if m.startswith("cam") else "s" for m in modes})
    opts = dict(filter=filter_kw, solver=solver_kw, obd=obd_kw, gyro=gyro_kw, start=dict(start_kw or {}))
    jobs = [(n, m, s, opts) for n in names for m in modes for s in range(seeds)
            if not (m.split("+")[1] != "cam" and "gyro" not in records.load(n))]
    with mp.get_context("fork").Pool(procs) as pool:
        pool.map(_solve, [(n, k, solver_kw, obd_kw) for n in names for k in kinds], chunksize=1)
        return pool.map(run_one, jobs, chunksize=1)


def summarise(results, modes, names):
    """Per drive: medians over seeds. ALL: every time step of every run pooled, so failures show."""
    summary = {}
    head = f"{'mode':9s} {'drive':18s} {'median':>7s} {'p95':>7s} {'max':>7s} {'worst':>7s} {'<25m':>5s} {'lost':>5s}"
    print(head)
    for m in modes:
        pooled, runs = [], []
        for n in names:
            E = [r[3] for r in results if r[0] == n and r[1] == m]
            if not E:
                continue
            med = np.median([np.median(e) for e in E])
            p95 = np.median([np.percentile(e, 95) for e in E])
            mx = [e.max() for e in E]
            lost = sum(x > 300 for x in mx)
            print(f"{m:9s} {n:18s} {med:7.1f} {p95:7.1f} {np.median(mx):7.0f} {max(mx):7.0f} "
                  f"{100 * np.mean([np.mean(e < 25) for e in E]):4.0f}% {lost:2d}/{len(E)}")
            pooled += E
            runs += mx
        if not pooled:
            continue
        a = np.concatenate(pooled)
        s = dict(median=float(np.median(a)), p95=float(np.percentile(a, 95)), p99=float(np.percentile(a, 99)),
                 worst=float(a.max()), within25=float(np.mean(a < 25)), over100=float(np.mean(a > 100)),
                 lost_runs=int(sum(x > 300 for x in runs)), runs=len(runs))
        summary[m] = s
        print(f"{m:9s} {'ALL (pooled)':18s} median {s['median']:.1f}  p95 {s['p95']:.1f}  p99 {s['p99']:.1f}  "
              f"worst {s['worst']:.0f} m | within 25 m {100 * s['within25']:.1f}%  over 100 m "
              f"{100 * s['over100']:.2f}%  runs ever over 300 m: {s['lost_runs']}/{s['runs']}")
    return summary


def parse_params(items):
    filter_kw, solver_kw, obd_kw, map_kw, gyro_kw, start_kw = {}, {}, {}, {}, {}, {}
    ints = {f.name for f in fields(pf.Params) if f.type in (int, "int")}
    for it in items or []:
        k, v = it.split("=")
        v = float(v)
        if k.startswith("solver."):
            solver_kw[k[7:]] = v
        elif k.startswith("obd."):
            obd_kw[k[4:]] = v
        elif k.startswith("gyro."):
            gyro_kw[k[5:]] = v
        elif k.startswith("start."):
            start_kw[k[6:]] = v
        elif k in ("sp", "sa", "keep_right"):
            map_kw[k] = v
        elif k == "bank":
            filter_kw[k] = int(v)
        elif k in {f.name for f in fields(pf.Params)}:
            filter_kw[k] = int(v) if k in ints else v
        else:
            raise SystemExit(f"unknown parameter {k}")
    return filter_kw, solver_kw, obd_kw, map_kw, gyro_kw, start_kw


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", help="dev, val, test, kitti, boreas, boreas_test, pie, pie_test, or drive names, comma separated")
    ap.add_argument("--modes", default="obd+cam,obd+fus,cam+cam,cam+fus")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--param", action="append", help="filter/map name=value, solver.name=value, obd.name=value, gyro.calib=0.1")
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--json", help="append the summary to this file")
    ap.add_argument("--dump", help="save per-step error, spread and fit to this .npz")
    a = ap.parse_args()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    t0 = time.time()
    names = records.names_for(a.which)
    modes = a.modes.split(",")
    res = evaluate(names, modes, a.seeds, *parse_params(a.param), procs=a.procs)
    summary = summarise(res, modes, names)
    if a.json:
        with open(a.json, "a") as f:
            f.write(json.dumps(dict(time=time.strftime("%m-%d %H:%M"), which=a.which, seeds=a.seeds,
                                    param=a.param, summary=summary)) + "\n")
    if a.dump:
        d = {}
        for n, m, s, err, sd, fit, xy in res:
            d[f"{n}|{m}|{s}"] = np.stack([err, sd, fit, xy[:, 0], xy[:, 1]])
        np.savez(a.dump, **d)
    print(f"{time.time() - t0:.0f} s")
