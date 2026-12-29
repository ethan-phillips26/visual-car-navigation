"""Fit a visual-odometry path to OpenStreetMap roads with a particle filter, and score it.

usage: match.py VO.npz ROADS_CACHE.json [--plot OUT.png] [--seeds 5]

Start: the first GPS fix and heading with added error (10 m, 5 degrees), standing in for
picking the start on a map. No GPS is used after that except to score.
The road query sends the drive's bounding box to the Overpass API.
"""
import argparse
import json
import os

import numpy as np
import requests
from scipy.spatial import cKDTree

p = argparse.ArgumentParser()
p.add_argument("vo")
p.add_argument("roads")
p.add_argument("--plot")
p.add_argument("--seeds", type=int, default=5)
a = p.parse_args()
d = np.load(a.vo)
lat, lon = d["lat"], d["lon"]
lat0, lon0 = lat[0], lon[0]
kx, ky = 111_320.0 * np.cos(np.radians(lat0)), 110_540.0


def xy(la, lo):
    return np.column_stack([(np.asarray(lo) - lon0) * kx, (np.asarray(la) - lat0) * ky])


truth = xy(lat, lon)

if not os.path.exists(a.roads):
    m = 0.004
    box = f"{lat.min() - m},{lon.min() - m},{lat.max() + m},{lon.max() + m}"
    kinds = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|service"
    q = f'[out:json][timeout:60];way["highway"~"^({kinds})(_link)?$"]({box});out geom;'
    r = requests.post("https://overpass-api.de/api/interpreter", data={"data": q},
                      headers={"User-Agent": "road-matching-test/0.1"}, timeout=90)
    r.raise_for_status()
    open(a.roads, "w").write(r.text)

pts, ang = [], []
for way in json.load(open(a.roads))["elements"]:
    g = xy([n["lat"] for n in way["geometry"]], [n["lon"] for n in way["geometry"]])
    for s, e in zip(g[:-1], g[1:]):
        n = max(int(np.linalg.norm(e - s)), 1)
        pts.extend(s + (e - s) * np.linspace(0, 1, n + 1)[:, None])
        ang.extend([np.arctan2(e[1] - s[1], e[0] - s[0])] * (n + 1))
pts, ang = np.array(pts), np.array(ang)
tree = cKDTree(pts)


def dead_reckon(dist, turns):
    heading = d["gps_yaw"][0] + np.cumsum(turns)
    return np.cumsum(np.column_stack([dist * np.cos(heading), dist * np.sin(heading)]), axis=0)


def particle_filter(dist, turns, seed, n=3000, scale_spread=0.1):
    rng = np.random.default_rng(seed)
    pos = truth[0] + rng.normal(0, 10, (n, 2))
    head = d["gps_yaw"][0] + rng.normal(0, np.radians(5), n)
    scale = rng.normal(1, scale_spread, n)
    logw = np.zeros(n)
    est, since = [], 0.0
    for dy, ds in zip(turns, dist):
        if ds > 0:
            root = np.sqrt(ds)
            head += dy + rng.normal(0, np.radians(0.35) * root, n)
            scale = np.clip(scale + rng.normal(0, 0.006 * root, n), 0.6, 1.6)
            step = ds * scale
            pos += np.column_stack([step * np.cos(head), step * np.sin(head)]) + rng.normal(0, 0.15 * root, (n, 2))
            since += ds
        if since >= 3.0:
            since = 0.0
            dd, i = tree.query(pos)
            off = np.angle(np.exp(2j * (head - ang[i]))) / 2  # roads have no direction here
            like = np.exp(-0.5 * (dd / 6.0) ** 2) * np.exp(-0.5 * (off / np.radians(15)) ** 2)
            logw += 0.5 * np.log(like + 0.02)  # floor: car parks, map errors
            logw -= logw.max()
        w = np.exp(logw)
        w /= w.sum()
        best = pos[np.argmax(w)]
        near = np.linalg.norm(pos - best, axis=1) < 30
        est.append(np.average(pos[near], axis=0, weights=w[near] + 1e-300))
        if 1 / np.sum(w * w) < n / 2:
            idx = np.searchsorted(np.cumsum(w), (rng.random() + np.arange(n)) / n).clip(0, n - 1)
            pos, head, scale, logw = pos[idx].copy(), head[idx].copy(), scale[idx].copy(), np.zeros(n)
    return np.array(est)


def score(path):
    e = np.linalg.norm(path - truth, axis=1)
    return np.array([np.median(e), np.percentile(e, 95), e.max(), e[-1], 100 * np.mean(e < 25)])


def row(name, s):
    print(f"  {name:32s} median {s[0]:6.1f}  p95 {s[1]:6.1f}  max {s[2]:6.1f}  end {s[3]:6.1f} m   within 25 m: {s[4]:3.0f}%")


paths = {}
for label, dist, spread in (("camera only", d["dist_cam"], 0.15), ("camera + car speed", d["dist_speed"], 0.02)):
    # a car cannot turn while stopped (only knowable with the car's speed)
    turns = np.where(dist < 0.05, 0.0, d["dyaw"]) if "speed" in label else d["dyaw"]
    raw = dead_reckon(dist, turns)
    row(f"{label}, no map", score(raw))
    runs = [particle_filter(dist, turns, s, scale_spread=spread) for s in range(a.seeds)]
    scores = np.array([score(r) for r in runs])
    order = np.argsort(scores[:, 0])
    row(f"{label} + map (typical run)", scores[order[len(order) // 2]])
    row(f"{label} + map (worst run)", scores[order[-1]])
    paths[label] = (raw, runs[order[len(order) // 2]])

if a.plot:
    import cv2
    every = np.vstack([truth] + [p for pair in paths.values() for p in pair[1:]])
    lo, hi = every.min(0) - 60, every.max(0) + 60
    s = 1000 / max(hi - lo)
    size = ((hi - lo) * s).astype(int)
    img = np.full((size[1], size[0], 3), 255, np.uint8)

    def px(q):
        return np.column_stack([(q[:, 0] - lo[0]) * s, (hi[1] - q[:, 1]) * s]).astype(np.int32)

    for q in px(pts):
        cv2.circle(img, (int(q[0]), int(q[1])), 1, (200, 200, 200), -1)
    colours = {"GPS (truth)": (0, 0, 0), "camera only + map": (0, 0, 220), "camera + speed + map": (220, 120, 0)}
    for (name, c), path in zip(colours.items(), [truth, paths["camera only"][1], paths["camera + car speed"][1]]):
        cv2.polylines(img, [px(path)], False, c, 2, cv2.LINE_AA)
    for k, (name, c) in enumerate(colours.items()):
        cv2.putText(img, name, (10, 22 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2, cv2.LINE_AA)
    cv2.imwrite(a.plot, img)
