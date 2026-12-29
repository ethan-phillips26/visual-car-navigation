"""Get comma2k19 drives named in eval/splits.py: fetch logs and video, compute point tracks,
delete the video. One drive at a time, so the disk never holds more than one drive's video.

    .venv/bin/python -I tools/make_tracks.py test --workers 4
    .venv/bin/python -I tools/make_tracks.py t1_night_mixed --keep-video
    .venv/bin/python -I tools/make_tracks.py d4_rav4 --check      # recompute one segment, compare

The tracks are what experiments/us/code/tracks.py produced for DEV and VAL (same tracker, every
2nd frame, half size). Needs ~/visualcarnav-data/idx/index.json (experiments/us/code/parse.py).
"""
import argparse
import json
import multiprocessing as mp
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(1, ROOT + "/experiments/us/code")
from eval import records, splits          # noqa: E402

DATA = records.DATA
WANT = ("/global_pose/", "/processed_log/CAN/speed/", "/processed_log/IMU/gyro_uncalibrated/")


def entries_for(name, index):
    c, rt, a, b = splits.all_comma()[name]
    keep = {f"Chunk_{c}/{rt}/{s}" for s in range(a, b + 1)}
    out = []
    for e in index:
        n = e[1]
        if "/".join(n.split("/")[:3]) in keep and (n.endswith("/video.hevc") or any(w in n for w in WANT)):
            out.append(e)
    return out


def track_segment(job):
    """(output file or None, segment folder, next segment folder or None) -> (n, i, q)"""
    out, d, nxt = job
    if out and os.path.exists(out):
        return None
    import av
    import cv2
    from carnav.tracker import Tracker
    cv2.setNumThreads(1)

    def frames(f):
        with av.open(f) as c:
            for i, fr in enumerate(c.decode(video=0)):
                if i % 2 == 0:
                    yield i, cv2.resize(fr.to_ndarray(format="gray"), None, fx=.5, fy=.5,
                                        interpolation=cv2.INTER_AREA)

    def both():
        last = 0
        for i, g in frames(d + "/video.hevc"):
            last = i
            yield i, g
        if nxt:
            for _, g in frames(nxt + "/video.hevc"):
                yield last + 2, g
                break

    tracker, prev, tracks, index = None, None, [], []
    for i, g in both():
        if prev is not None:
            tracker = tracker or Tracker(g.shape)
            tracks.append(tracker.track(prev[1], g))
            index.append(prev[0])
        prev = (i, g)
    res = dict(n=np.array([len(t) for t in tracks]), i=np.array(index), q=np.concatenate(tracks))
    if out:
        np.savez(out + ".tmp.npz", **res)
        os.replace(out + ".tmp.npz", out)
    return res


def jobs_for(name):
    dirs = records.segment_dirs(name)
    return [(f"{records.TRACKS}/{name}_{k:03d}.npz", d, dirs[k + 1] if k + 1 < len(dirs) else None)
            for k, d in enumerate(dirs)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--keep-video", action="store_true")
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--check", action="store_true", help="recompute the first segment and compare")
    a = ap.parse_args()
    names = records.names_for(a.which)
    if a.check:
        for name in names:
            out, d, nxt = jobs_for(name)[0]
            new, old = track_segment((None, d, nxt)), dict(np.load(out))
            same = all(new[k].shape == old[k].shape and np.array_equal(new[k], old[k]) for k in ("n", "i", "q"))
            print(f"{name}: {'identical' if same else 'DIFFERENT'} ({len(new['n'])} pairs)")
        return
    from fetch import fetch
    with open(f"{DATA}/idx/index.json") as f:
        index = json.load(f)
    os.makedirs(records.TRACKS, exist_ok=True)
    for name in names:
        jobs = jobs_for(name)
        if all(os.path.exists(j[0]) for j in jobs):
            print(f"{name}: tracks already there")
            continue
        entries = entries_for(name, index)
        print(f"{name}: {len(jobs)} segments", flush=True)
        fetch(DATA, entries, 24)
        missing = [e[1] for e in entries if e[3] and not os.path.exists(f"{DATA}/c2k/{e[1]}")]
        if missing:
            print(f"{name}: {len(missing)} files did not arrive; run again")
            continue
        if a.fetch_only:
            continue
        with mp.get_context("fork").Pool(a.workers) as pool:
            pool.map(track_segment, jobs, chunksize=1)
        print(f"{name}: tracked", flush=True)
        if not a.keep_video:
            for _, d, _ in jobs:
                if os.path.exists(d + "/video.hevc"):
                    os.remove(d + "/video.hevc")


if __name__ == "__main__":
    main()
