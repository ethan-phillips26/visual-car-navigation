"""One record file per drive: everything the pipeline and the scorer need, at the camera's 10 Hz.

usage: records.py SET_OR_NAMES [--workers N]        (SET: dev, val, test, kitti, boreas, pie, ...)

A record holds, per 0.1 s frame pair: time, dt, point tracks, gyro turn rate, and the reference
(truth) position, heading and speed; plus the 20 Hz car-speed series and camera intrinsics.
Truth is only for scoring and for the start position.
"""
import argparse
import glob
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from carnav.geo import Local          # noqa: E402
from eval import splits               # noqa: E402

DATA = os.environ.get("CARNAV_DATA", os.path.expanduser("~/visualcarnav-data"))
C2K = f"{DATA}/c2k"
TRACKS = f"{DATA}/tracks"
REC = f"{DATA}/cache/rec"
SF = Local(37.65, -122.44)            # reference point of all comma2k19 records
COMMA_CAM = (455.0, 290.75, 218.25)   # f, cx, cy at half size


def path(name):
    return f"{REC}/{name}.npz"


def load(name):
    with np.load(path(name)) as z:
        return {k: z[k] for k in z.files}


def _npy(p):
    with open(p, "rb") as f:
        if f.read(6) != b"\x93NUMPY":
            raise ValueError(p)
    return np.load(p, allow_pickle=False)


def _geo(e):
    """ECEF -> latitude, longitude (degrees)."""
    x, y, z = e.T
    a = 6378137.0
    f = 1 / 298.257223563
    b = a * (1 - f)
    e2 = f * (2 - f)
    ep = e2 / (1 - e2)
    p = np.hypot(x, y)
    t = np.arctan2(z * a, p * b)
    la = np.arctan2(z + ep * b * np.sin(t) ** 3, p - e2 * a * np.cos(t) ** 3)
    return np.degrees(la), np.degrees(np.arctan2(y, x))


def segment_dirs(name):
    c, rt, a, b = splits.all_comma()[name]
    return [f"{C2K}/Chunk_{c}/{rt}/{s}" for s in range(a, b + 1)]


def comma_series(name):
    """20 Hz series on the video frame clock."""
    g = {k: [] for k in ("t", "p", "v", "q", "ct", "cv", "gt", "gv")}
    frames = []
    for d in segment_dirs(name):
        G, L = d + "/global_pose/", d + "/processed_log/"
        t = _npy(G + "frame_times")
        g["t"].append(t)
        g["p"].append(_npy(G + "frame_positions"))
        g["v"].append(_npy(G + "frame_velocities"))
        g["q"].append(_npy(G + "frame_orientations"))
        frames.append(len(t))
        for k, q in (("c", "CAN/speed"), ("g", "IMU/gyro_uncalibrated")):
            try:
                x, y = _npy(f"{L}{q}/t"), _npy(f"{L}{q}/value")
            except (OSError, ValueError):
                continue
            if k == "g" and len(x) < 100:
                continue
            g[k + "t"].append(x)
            g[k + "v"].append(y.reshape(len(x), -1))
    g = {k: np.concatenate(v) if v else None for k, v in g.items()}
    t = g["t"]
    la, lo = _geo(g["p"])
    P = SF.xy(la, lo)
    sl, cl = np.sin(np.radians(la)), np.cos(np.radians(la))
    so, co = np.sin(np.radians(lo)), np.cos(np.radians(lo))
    V = g["v"]
    E = -so * V[:, 0] + co * V[:, 1]
    N = -sl * co * V[:, 0] - sl * so * V[:, 1] + cl * V[:, 2]
    sp = np.hypot(E, N)

    def interp(tt, vv):
        o = np.argsort(tt)
        return np.interp(t, tt[o], vv[o])

    # heading: the camera's forward axis from the reference orientation, lined up with the travel direction
    w, x, y, z = g["q"].T
    fw = np.column_stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
    fE = -so * fw[:, 0] + co * fw[:, 1]
    fN = -sl * co * fw[:, 0] - sl * so * fw[:, 1] + cl * fw[:, 2]
    yo = np.unwrap(np.arctan2(fN, fE))
    off = np.angle(np.mean(np.exp(1j * (np.arctan2(N, E) - yo))[sp > 8]))
    out = dict(t=t, frames=np.array(frames), truth=P, head=yo + off, vtrue=sp, speed=interp(g["ct"], g["cv"][:, 0]))
    if g["gv"] is not None:
        out["gyro"] = -interp(g["gt"], g["gv"][:, 2])   # comma's z axis points down
    return out


def make_record(name, pair_end, n, q, series, cam=COMMA_CAM, height=None):
    """pair_end: index into the series of the later frame of each pair."""
    t = series["t"]
    j = pair_end
    dt = np.r_[.1, np.diff(t[j])]
    rec = dict(t=t[j], dt=dt, n=np.asarray(n, np.int32), q=np.asarray(q, np.float32),
               truth=series["truth"][j], head=series["head"][j], vtrue=series["vtrue"][j],
               speed_t=t, speed_v=series["speed"], cam=np.array(cam))
    if "gyro" in series:
        rec["gyro"] = np.interp(t[j] - dt / 2, t, series["gyro"])
    if height is not None:
        rec["height"] = np.array(height)
    return rec


def save(name, rec):
    os.makedirs(REC, exist_ok=True)
    tmp = path(name) + ".tmp.npz"
    np.savez(tmp, **rec)
    os.replace(tmp, path(name))


def read_tracks(prefix):
    return [dict(np.load(f)) for f in sorted(glob.glob(f"{prefix}_[0-9][0-9][0-9].npz"))]


def build_comma(name):
    series = comma_series(name)
    parts = read_tracks(f"{TRACKS}/{name}")
    nseg = len(segment_dirs(name))
    if len(parts) != nseg:
        raise SystemExit(f"{name}: {len(parts)} track files for {nseg} segments (run tools/make_tracks.py)")
    fr = np.r_[0, np.cumsum(series["frames"])]
    idx = np.concatenate([fr[k] + x["i"] for k, x in enumerate(parts)])
    n = np.concatenate([x["n"] for x in parts])
    q = np.concatenate([x["q"] for x in parts])
    end = np.minimum(idx + 2, len(series["t"]) - 1)
    height = splits.HEIGHT[splits.all_comma()[name][1].split("|")[0]]
    save(name, make_record(name, end, n, q, series, height=height))


def kitti_dir(drive):
    return f"{DATA}/kitti/2011_09_30/2011_09_30_drive_{drive}_sync"


def build_kitti(name):
    """name: kitti_0018"""
    drive = name.split("_")[1]
    for line in open(f"{DATA}/kitti/2011_09_30/calib_cam_to_cam.txt"):
        if line.startswith("P_rect_00:"):
            P = np.array(line.split()[1:], float)
    cam = (P[0] / 2, P[2] / 2, P[6] / 2)
    ox = np.array([np.loadtxt(f) for f in sorted(glob.glob(f"{kitti_dir(drive)}/oxts/data/*.txt"))])
    stamps = [s.strip() for s in open(f"{kitti_dir(drive)}/image_00/timestamps.txt")]
    t = np.array([np.datetime64(s.replace(" ", "T")) for s in stamps])
    t = (t - t[0]) / np.timedelta64(1, "s")
    local = Local(ox[0, 0], ox[0, 1])
    series = dict(t=t, truth=local.xy(ox[:, 0], ox[:, 1]), head=np.unwrap(ox[:, 5]),
                  vtrue=np.abs(ox[:, 8]), speed=np.abs(ox[:, 8]))
    tr = dict(np.load(f"{TRACKS}/k{drive}_000.npz"))
    end = np.arange(1, len(tr["n"]) + 1)
    rec = make_record(name, end, tr["n"], tr["q"], series, cam=cam, height=splits.HEIGHT["kitti"])
    rec["ref"] = np.array([local.lat0, local.lon0])
    save(name, rec)


def names_for(which):
    sets = {"dev": splits.DEV, "val": splits.VAL, "test": splits.TEST,
            "kitti": [f"kitti_{d}" for d in splits.KITTI],
            "boreas": splits.BOREAS, "boreas_test": splits.BOREAS_TEST,
            "pie": splits.PIE, "pie_test": splits.PIE_TEST}
    out = []
    for w in which.split(","):
        out += list(sets.get(w, [w]))
    return out


def build(name):
    if name.startswith("boreas_"):
        from eval import boreas          # here to avoid a circular import
        boreas.build(name)
    elif name.startswith("pie_"):
        from eval import pie
        pie.build(name)
    else:
        (build_kitti if name.startswith("kitti_") else build_comma)(name)
    return name


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    with mp.get_context("fork").Pool(a.workers) as pool:
        for n in pool.imap_unordered(build, names_for(a.which)):
            r = load(n)
            print(f"{n:18s} {len(r['dt'])} pairs, {r['dt'].sum() / 60:.1f} min, "
                  f"{(r['vtrue'] * r['dt']).sum() / 1000:.1f} km, gyro {'yes' if 'gyro' in r else 'no'}")
