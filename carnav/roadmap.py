"""Drivable roads from OpenStreetMap as dense directed points, with nearest-road lookup.

Map data (c) OpenStreetMap contributors, ODbL.
"""
import array
import json

import numpy as np
from scipy.spatial import cKDTree

from .geo import Local

HIGHWAY_KINDS = ("motorway|trunk|primary|secondary|tertiary|unclassified|residential|"
                 "living_street|service")


def overpass_query(south, west, north, east, timeout=60):
    return (f'[out:json][timeout:{timeout}];way["highway"~"^({HIGHWAY_KINDS})(_link)?$"]'
            f"({south},{west},{north},{east});out geom;")


def way_attrs(tags):
    """OSM tags of a road -> (one way, lanes, is a service road, points must be reversed)."""
    kind = tags["highway"]
    ow = tags.get("oneway")
    if ow in ("yes", "1", "true") or (kind.startswith("motorway") and ow != "no") \
            or tags.get("junction") == "roundabout":
        one = 1
    else:
        one = -1 if ow == "-1" else 0
    reverse = one == -1
    if reverse:
        one = 1
    try:
        lanes = float(tags.get("lanes", 0))
    except ValueError:
        lanes = 0
    lanes = lanes or (3 if kind == "motorway" else 2 if not one else 1)
    return one, lanes, kind == "service", reverse


def parse_overpass(path_or_dict, local, step=2.0):
    """Overpass JSON -> (points, direction, oneway flag, [is_service, lanes]) sampled every `step` m."""
    data = path_or_dict
    if not isinstance(data, dict):
        with open(data) as f:
            data = json.load(f)
    P, A, O, W = [], [], [], []
    for way in data["elements"]:
        if "geometry" not in way:
            continue
        one, lanes, service, reverse = way_attrs(way["tags"])
        g = local.xy([n["lat"] for n in way["geometry"]], [n["lon"] for n in way["geometry"]])
        if reverse:
            g = g[::-1]
        for s, e in zip(g[:-1], g[1:]):
            length = np.linalg.norm(e - s)
            n = max(int(length / step), 1)
            f = np.linspace(0, 1, n + 1)[:, None]
            P.append(s + (e - s) * f)
            A.append(np.full(n + 1, np.arctan2(*(e - s)[::-1])))
            O.append(np.full(n + 1, one))
            W.append(np.column_stack([np.full(n + 1, service), np.full(n + 1, lanes)]))
    return np.concatenate(P), np.concatenate(A), np.concatenate(O), np.concatenate(W)


# ---- compact maps (tools/get_map.py) ------------------------------------------------------------
# One .npz of road segments in OSM's own 1e-7 degree integers: small enough to hold a whole region in
# memory, and a window of it gives the same points as parse_overpass would.

def pack_ways(ways):
    """Iterable of Overpass-style way dicts -> arrays of road segments, in driving order."""
    ll, flags, lane_counts = array.array("i"), array.array("B"), array.array("f")
    for way in ways:
        if "geometry" not in way:
            continue
        one, lanes, service, reverse = way_attrs(way["tags"])
        p = [(int(round(n["lat"] * 1e7)), int(round(n["lon"] * 1e7))) for n in way["geometry"]]
        if reverse:
            p.reverse()
        for (a0, o0), (a1, o1) in zip(p[:-1], p[1:]):
            ll.extend((a0, o0, a1 - a0, o1 - o0))
            flags.append(int(one) | (int(service) << 1))
            lane_counts.append(lanes)
    return dict(ll=np.frombuffer(ll, np.int32).reshape(-1, 4), flags=np.frombuffer(flags, np.uint8),
                lanes=np.frombuffer(lane_counts, np.float32))


def save_compact(path, seg):
    with open(path, "wb") as f:     # a file object, so numpy does not add its own extension
        np.savez_compressed(f, format=np.array(1), **seg)


class CompactMap:
    """The segments of a compact map file, loaded once; RoadMaps are built from windows of it."""

    def __init__(self, path):
        with np.load(path) as z:
            if int(z["format"]) != 1:
                raise ValueError(f"{path}: unknown map format")
            ll, self.flags, self.lanes = z["ll"], z["flags"], z["lanes"]
        self.a = ll[:, :2].copy()           # lat, lon of the start, 1e-7 deg
        self.b = self.a + ll[:, 2:]         # and of the end
        self.path = path

    def __len__(self):
        return len(self.flags)

    def bounds(self):
        """(south, west, north, east) in degrees."""
        lo, hi = np.minimum(self.a, self.b).min(0) / 1e7, np.maximum(self.a, self.b).max(0) / 1e7
        return lo[0], lo[1], hi[0], hi[1]

    def select(self, lat, lon, radius):
        """Segments that reach into a square of half-width `radius` metres around (lat, lon)."""
        half = np.array([radius / 110_990.0, radius / (111_320.0 * np.cos(np.radians(lat)))]) * 1e7
        c = np.array([lat, lon]) * 1e7
        return np.flatnonzero((np.minimum(self.a, self.b) <= c + half).all(1)
                              & (np.maximum(self.a, self.b) >= c - half).all(1))

    def points(self, local, lat=None, lon=None, radius=None, step=2.0):
        """Same arrays as parse_overpass, for the whole map or a window of it."""
        i = slice(None) if radius is None else self.select(lat, lon, radius)
        a, b, flags, lanes = self.a[i], self.b[i], self.flags[i], self.lanes[i]
        if not len(flags):
            raise ValueError(f"{self.path} has no roads near {lat}, {lon}: get a map that covers it")
        s = local.xy(a[:, 0] / 1e7, a[:, 1] / 1e7)
        e = local.xy(b[:, 0] / 1e7, b[:, 1] / 1e7)
        d = e - s
        n = np.maximum((np.sqrt((d * d).sum(1)) / step).astype(int), 1)
        count = n + 1
        k = np.repeat(np.arange(len(n)), count)                 # segment of each point
        j = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        frac = j * (1.0 / n)[k]
        frac[j == n[k]] = 1.0
        return (s[k] + d[k] * frac[:, None], np.arctan2(d[:, 1], d[:, 0])[k], (flags & 1).astype(int)[k],
                np.column_stack([(flags & 2) > 0, lanes.astype(float)])[k])


def load(path, local, center=None, radius=None, **kw):
    """A RoadMap from Overpass JSON or a compact .npz (there, optionally only a window)."""
    if str(path).endswith(".npz"):
        lat, lon = center if center is not None else (None, None)
        return RoadMap.from_compact(path, local, lat, lon, radius if center is not None else None, **kw)
    return RoadMap.from_overpass(path, local, **kw)


class RoadMap:
    """Lane-offset, direction-aware road points.

    Two-way roads are split into two one-way lines `keep_right` metres right of the centre line
    (use a negative value for left-hand traffic). `loglik` scores a position and heading.
    """

    def __init__(self, P, A, O, W, local, sp=5.0, sa=np.radians(8), keep_right=1.6):
        two = O == 0
        n = np.column_stack([np.sin(A), -np.cos(A)])  # unit vector to the right of travel
        P2 = np.concatenate([P + n * (two * keep_right)[:, None], (P - n * keep_right)[two]])
        A2 = np.concatenate([A, A[two] + np.pi])
        W2 = np.concatenate([W, W[two]])
        self.local = local
        self.sp, self.sa = sp, sa
        self.half = np.where(np.concatenate([O, O[two]]) == 1, np.clip((W2[:, 1] - 1) * 1.75, 0, 7), 0.0)
        self.svc = W2[:, 0] > 0
        self.A, self.P = A2, P2
        self.t2 = cKDTree(P2)
        self.k = sp / sa
        self.t = cKDTree(np.column_stack([P2, self.k * np.cos(A2), self.k * np.sin(A2)]))

    @classmethod
    def from_overpass(cls, path, local, **kw):
        return cls(*parse_overpass(path, local), local, **kw)

    @classmethod
    def from_compact(cls, source, local, lat=None, lon=None, radius=None, **kw):
        """source: a compact map file or CompactMap. radius (m) around (lat, lon) limits what is built."""
        m = source if isinstance(source, CompactMap) else CompactMap(source)
        return cls(*m.points(local, lat, lon, radius), local, **kw)

    def loglik(self, pos, h):
        d, i = self.t.query(np.column_stack([pos, self.k * np.cos(h), self.k * np.sin(h)]),
                            distance_upper_bound=6 * self.sp)
        bad = ~np.isfinite(d)
        i = np.where(bad, 0, i)
        v = pos - self.P[i]
        lat = np.abs(-np.sin(self.A[i]) * v[:, 0] + np.cos(self.A[i]) * v[:, 1])
        lon = np.cos(self.A[i]) * v[:, 0] + np.sin(self.A[i]) * v[:, 1]
        dh = np.angle(np.exp(1j * (h - self.A[i])))
        lat = np.maximum(lat - self.half[i], 0)
        L = -.5 * ((lat ** 2 + np.minimum(lon ** 2, 1e4) * (np.abs(lon) > 1.5)) / self.sp ** 2
                   + (dh / self.sa) ** 2) - .7 * self.svc[i]
        return np.where(bad, -60.0, L)
