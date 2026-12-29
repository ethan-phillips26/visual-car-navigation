#!/usr/bin/env python3
"""Make an offline road map for the car (the Pi has no internet there).

    tools/get_map.py --around LAT LON --radius 40 -o home.npz       # download with Overpass
    tools/get_map.py --bbox SOUTH WEST NORTH EAST -o area.npz
    tools/get_map.py --from-pbf STATE-latest.osm.pbf -o home.npz    # from a download.geofabrik.de file
    tools/get_map.py --from-json roads.json -o roads.npz            # from a saved Overpass reply
    tools/get_map.py --info home.npz

--around/--bbox send the area to a public Overpass server. For the area around your home, a state
file from Geofabrik with --from-pbf only reveals the state (needs: pip install osmium).
--around/--bbox also clip a --from-pbf file.

Map data (c) OpenStreetMap contributors, ODbL.
"""
import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from carnav import roadmap      # noqa: E402

SERVER = "https://overpass-api.de/api/interpreter"
AGENT = "carnav-get-map/1.0"
CHUNK = 0.15                    # degrees: one request per square this size
MAX_CHUNKS = 120
HIGHWAY = re.compile(f"^({roadmap.HIGHWAY_KINDS})(_link)?$")


def say(msg):
    print(msg, file=sys.stderr, flush=True)


def box_around(lat, lon, km):
    dlat = km * 1000 / 110_990.0
    dlon = km * 1000 / (111_320.0 * math.cos(math.radians(lat)))
    return lat - dlat, lon - dlon, lat + dlat, lon + dlon


def chunks(south, west, north, east, size=CHUNK):
    ny = max(math.ceil((north - south) / size - 1e-9), 1)
    nx = max(math.ceil((east - west) / size - 1e-9), 1)
    for i in range(ny):
        for j in range(nx):
            yield (south + (north - south) * i / ny, west + (east - west) * j / nx,
                   south + (north - south) * (i + 1) / ny, west + (east - west) * (j + 1) / nx)


def fetch(box, server=SERVER, tries=6, opener=urllib.request.urlopen):
    """One Overpass request, waiting and retrying when the server is busy."""
    body = urllib.parse.urlencode(dict(data=roadmap.overpass_query(*(round(v, 7) for v in box),
                                                                   timeout=120))).encode()
    req = urllib.request.Request(server, data=body, headers={"User-Agent": AGENT})
    for attempt in range(tries):
        try:
            with opener(req, timeout=180) as r:
                data = json.load(r)
            if "remark" in data and "error" in data["remark"]:
                raise ValueError(data["remark"])     # for example ran out of time: partial result
            return data
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code not in (429, 502, 503, 504):
                raise
            if attempt == tries - 1:
                raise
            wait = 15 * (attempt + 1)
            say(f"  server busy or failed ({e}); waiting {wait} s")
            time.sleep(wait)


def overpass_ways(box, server=SERVER, force=False, pause=2.0):
    parts = list(chunks(*box))
    if len(parts) > MAX_CHUNKS and not force:
        raise SystemExit(f"that area takes {len(parts)} requests; use a smaller one or --from-pbf (or --force)")
    seen = set()
    for i, part in enumerate(parts):
        if i:
            time.sleep(pause)
        say(f"downloading part {i + 1} of {len(parts)}")
        for el in fetch(part, server)["elements"]:
            if el.get("type") == "way" and el["id"] not in seen:     # roads crossing parts come twice
                seen.add(el["id"])
                yield el


def pbf_ways(path, box=None):
    """Roads of an .osm.pbf file as Overpass-style way dicts."""
    try:
        import osmium
    except ImportError:
        raise SystemExit("--from-pbf needs pyosmium: .venv/bin/pip install osmium   (or uv pip install osmium)")
    reader = osmium.FileProcessor(path).with_locations().with_filter(osmium.filter.KeyFilter("highway"))
    for w in reader:
        if not w.is_way() or not HIGHWAY.match(w.tags.get("highway", "")):
            continue
        geometry = [dict(lat=n.location.lat, lon=n.location.lon) for n in w.nodes if n.location.valid()]
        if box and not any(box[0] <= p["lat"] <= box[2] and box[1] <= p["lon"] <= box[3] for p in geometry):
            continue
        yield dict(type="way", id=w.id, tags={t.k: t.v for t in w.tags}, geometry=geometry)


def json_ways(paths):
    seen = set()
    for p in paths:
        with open(p) as f:
            for el in json.load(f)["elements"]:
                if el.get("id") is None or el["id"] not in seen:
                    seen.add(el.get("id"))
                    yield el


def info(path):
    m = roadmap.CompactMap(path)
    s, w, n, e = m.bounds()
    say(f"{path}: {len(m)} road segments, {os.path.getsize(path) / 1e6:.1f} MB")
    say(f"  latitude {s:.4f} to {n:.4f}, longitude {w:.4f} to {e:.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--around", nargs=2, type=float, metavar=("LAT", "LON"))
    ap.add_argument("--radius", type=float, default=30.0, help="km, with --around (default 30)")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("SOUTH", "WEST", "NORTH", "EAST"))
    ap.add_argument("--from-pbf")
    ap.add_argument("--from-json", nargs="+")
    ap.add_argument("--info")
    ap.add_argument("-o", "--out")
    ap.add_argument("--server", default=SERVER)
    ap.add_argument("--force", action="store_true", help="allow a very large download")
    a = ap.parse_args(argv)
    if a.info:
        return info(a.info)
    if not a.out:
        ap.error("-o OUT.npz is required")
    if not a.out.endswith(".npz"):
        ap.error("the output name must end in .npz")
    if a.around and a.bbox:
        ap.error("give --around or --bbox, not both")
    box = box_around(*a.around, a.radius) if a.around else tuple(a.bbox) if a.bbox else None
    if box and not (box[0] < box[2] and box[1] < box[3]):
        ap.error("a box is SOUTH WEST NORTH EAST, smaller numbers first")
    if a.from_pbf:
        ways = pbf_ways(a.from_pbf, box)
    elif a.from_json:
        ways = json_ways(a.from_json)
    elif box:
        ways = overpass_ways(box, a.server, a.force)
    else:
        ap.error("give an area (--around or --bbox) or a source file")
    seg = roadmap.pack_ways(ways)
    if not len(seg["flags"]):
        raise SystemExit("no roads found there")
    roadmap.save_compact(a.out + ".tmp", seg)
    os.replace(a.out + ".tmp", a.out)
    info(a.out)


if __name__ == "__main__":
    main()
