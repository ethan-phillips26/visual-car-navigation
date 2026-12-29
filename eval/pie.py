"""PIE drives (Toronto, consumer dashcam; MIT licence, https://github.com/aras62/PIE) as records.

    .venv/bin/python eval/pie.py fetch NAMES       # annotations and calibration
    .venv/bin/python eval/pie.py track NAMES       # stream the video, keep only point tracks
    .venv/bin/python eval/pie.py maps  NAMES       # OpenStreetMap roads for each drive
    .venv/bin/python eval/records.py pie           # build the records from the above

NAMES: set names (pie, pie_test) or drive names. A drive is a few consecutive 10-minute clips, about
1.5 GB each, decoded straight from the server and never written to disk.

What these records hold:
  - speed: the car's real OBD speed, whole km/h (speed_is_obd=1, used as it is, not re-simulated);
  - gyro: the dashcam's real gyro, -gyroZ in deg/s. The files give no units; this axis and unit match
    the camera's own turn estimate on the dev drive (10 s turns: correlation 0.998, gain 1.04). The
    logged values arrive 0.3 s after the video, measured the same way, and are shifted back;
  - truth: the dashcam's own consumer GPS. Accuracy unknown. On the downtown dev drive it is 2.7 m
    (median) and 18 m (95th percentile) from the nearest mapped road, so scores there include it,
    and its heading is poor at low speed;
  - points are undistorted with the published calibration (fisheye model: it straightens building
    edges, the plain model does not) and levelled by the published 10 degree camera pitch.
"""
import argparse
import io
import json
import multiprocessing as mp
import os
import sys
import time
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from carnav.geo import Local, compass_to_heading   # noqa: E402
from eval import boreas, records, splits           # noqa: E402

VIDEO = "https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips"
GIT = "https://raw.githubusercontent.com/aras62/PIE/master"
RAW = f"{records.DATA}/pie"
FULL = (1920, 1080)
SIZE = (832, 468)               # tracked image: focal length about 435 px
EVERY = 3                       # 30 fps -> 10 Hz
GYRO_LAG = 9                    # video frames (0.3 s) the logged gyro trails the picture
PITCH = 10.0                    # camera points up by this much, degrees (cam_pitch_deg -10)
MAX_ANGLE = 50.0                # drop points further than this from the levelled forward axis
REF = (43.65, -79.42)           # flat-earth reference point (west-central Toronto)
FIELDS = ("latitude", "longitude", "OBD_speed", "GPS_speed", "heading_angle", "gyroZ")


def clips(name):
    return {**splits.PIE, **splits.PIE_TEST}[name]


def fetch():
    os.makedirs(RAW, exist_ok=True)
    for remote, local in (("annotations/annotations_vehicle.zip", "annotations_vehicle.zip"),
                          ("camera_params/calibration_data.json", "calibration_data.json")):
        if not os.path.exists(f"{RAW}/{local}"):
            data = boreas.http(f"{GIT}/{remote}")
            with open(f"{RAW}/{local}", "wb") as f:
                f.write(data)


def annotations(name):
    """Per-video-frame values, and the number of frames of each clip."""
    s, vids = clips(name)
    out = {k: [] for k in FIELDS}
    counts = []
    with zipfile.ZipFile(f"{RAW}/annotations_vehicle.zip") as z:
        for v in vids:
            xml = z.read(f"annotations_vehicle/set{s:02d}/video_{v:04d}_obd.xml")
            if b"<!ENTITY" in xml or b"<!DOCTYPE" in xml:
                raise ValueError("unexpected XML declarations")
            frames = ET.parse(io.BytesIO(xml)).getroot().findall(".//frame")
            if [int(f.get("id")) for f in frames] != list(range(len(frames))):
                raise ValueError(f"{name}: frame ids are not 0..n-1")
            counts.append(len(frames))
            for k in FIELDS:
                out[k].append(np.array([float(f.get(k)) for f in frames]))
    return {k: np.concatenate(v) for k, v in out.items()}, counts


def track(name):
    out = f"{records.TRACKS}/{name}.npz"
    if os.path.exists(out):
        return name
    t0 = time.time()
    s, vids = clips(name)
    _, counts = annotations(name)
    got = []

    def frames():
        for v, count in zip(vids, counts):
            url = f"{VIDEO}/set{s:02d}/video_{v:04d}.mp4"
            k = 0
            for g in boreas.stream_frames(url, SIZE, every=EVERY):
                k += 1
                yield g
            got.append(k)
            if k != (count + EVERY - 1) // EVERY:
                raise RuntimeError(f"{url}: {k} frames read, {count} annotated")
            print(f"  {name} clip {v}: {k} frames, {time.time() - t0:.0f} s", flush=True)

    x = boreas.track_frames(frames())
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    x["frame"] = np.concatenate([o + EVERY * np.arange(k) for o, k in zip(offsets, got)])
    boreas.save_npz(out, **x)
    print(f"{name}: {len(x['bright'])} frames, {x['n'].mean():.0f} points/pair, {time.time() - t0:.0f} s")
    return name


def camera():
    """K and fisheye distortion at the tracked size."""
    with open(f"{RAW}/calibration_data.json") as f:
        c = json.load(f)
    K = np.array(c["K"], float)
    K[0] *= SIZE[0] / FULL[0]
    K[1] *= SIZE[1] / FULL[1]
    return K, np.array(c["D"], float).reshape(4, 1)


def rectify(q):
    """Tracked pixel pairs (distorted image) -> pixels of a level pinhole camera, and which to keep."""
    import cv2
    K, D = camera()
    f, c = (K[0, 0] + K[1, 1]) / 2, K[:2, 2]
    a = np.radians(PITCH)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    out, keep = np.empty_like(q, dtype=np.float32), np.ones(len(q), bool)
    for i in (0, 2):
        u = cv2.fisheye.undistortPoints(q[:, i:i + 2].reshape(-1, 1, 2).astype(np.float64), K, D)
        ray = np.column_stack([u.reshape(-1, 2), np.ones(len(q))]) @ R.T
        xy = ray[:, :2] / ray[:, 2:]
        keep &= (ray[:, 2] > 0) & (np.hypot(*xy.T) < np.tan(np.radians(MAX_ANGLE)))
        out[:, i:i + 2] = xy * f + c
    return out, keep, (float(f), float(c[0]), float(c[1]))


def series(name):
    """Truth, speed and gyro on the 30 fps video clock."""
    a, _ = annotations(name)
    n = len(a["latitude"])
    t = np.arange(n) / 30.0
    # one-second median: removes the steps of the ~10 Hz GPS and single bad fixes
    lat, lon = median_filter(a["latitude"], 31), median_filter(a["longitude"], 31)
    xy = Local(*REF).xy(lat, lon)
    # GPS course while moving and the fix is believable (its speed agrees with the car's); held
    # (interpolated) elsewhere, where it is noise
    obd, gps = a["OBD_speed"], a["GPS_speed"]
    good = (obd > 10) & (np.abs(gps - obd) < .15 * obd + 2)
    head = np.interp(t, t[good], np.unwrap(compass_to_heading(a["heading_angle"][good])))
    head = uniform_filter1d(head, 31)
    v = a["OBD_speed"] / 3.6
    return dict(t=t, truth=xy, head=head, vtrue=v, speed=v), -np.radians(a["gyroZ"]), (lat, lon)


def build(name):
    s, gyro, _ = series(name)
    with np.load(f"{records.TRACKS}/{name}.npz") as z:
        n, q, frame = z["n"], z["q"], z["frame"]
    q, keep, cam = rectify(q)
    o = np.r_[0, np.cumsum(n)]
    n = np.array([keep[o[i]:o[i + 1]].sum() for i in range(len(n))])
    end = frame[1:]
    rec = records.make_record(name, end, n, q[keep], s, cam=cam, height=splits.HEIGHT["pie"])
    # mean gyro rate over the video frames of each pair
    total = np.r_[0, np.cumsum(np.r_[gyro[GYRO_LAG:], np.repeat(gyro[-1], GYRO_LAG)])]
    rec["gyro"] = (total[end + 1] - total[frame[:-1] + 1]) / (end - frame[:-1])
    rec["gyro_simulated"] = np.array(0)
    rec["speed_is_obd"] = np.array(1)
    rec["ref"] = np.array(REF)
    records.save(name, rec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("fetch", "track", "maps"))
    ap.add_argument("which")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    fetch()
    names = records.names_for(a.which)
    if a.cmd == "fetch":
        for nm in names:
            s, _, (la, lo) = series(nm)
            print(f"{nm}: {s['t'][-1] / 60:.1f} min, {(s['vtrue'] / 30).sum() / 1000:.1f} km, "
                  f"lat {la.min():.3f}..{la.max():.3f} lon {lo.min():.3f}..{lo.max():.3f}")
    elif a.cmd == "maps":
        for nm in names:
            _, _, (la, lo) = series(nm)
            boreas.fetch_map(nm, la, lo)
    else:
        with mp.get_context("fork").Pool(a.workers) as pool:
            for _ in pool.imap_unordered(track, names, chunksize=1):
                pass
