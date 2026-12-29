"""Boreas drives (Toronto; CC BY 4.0, https://registry.opendata.aws/boreas/) as evaluation records.

    .venv/bin/python eval/boreas.py fetch NAMES     # poses and calibration (a few MB)
    .venv/bin/python eval/boreas.py track NAMES     # stream the video, keep only point tracks
    .venv/bin/python eval/boreas.py maps  NAMES     # OpenStreetMap roads for each drive
    .venv/bin/python eval/records.py boreas         # build the records from the above

NAMES: set names (boreas, boreas_test) or drive names. The video is decoded straight from the
public S3 bucket and never written to disk.

Truth is the post-processed Applanix pose of the camera (2-4 cm). What is NOT real in these records:
  - gyro: simulated from the true yaw rate (gyro_simulated=1), see `simulated_gyro`;
  - speed: the true speed from the poses (speed_is_obd=0), so evaluate.py simulates an OBD adapter.
"""
import argparse
import csv
import multiprocessing as mp
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from carnav.geo import Local            # noqa: E402
from carnav.roadmap import overpass_query  # noqa: E402
from eval import records, splits        # noqa: E402

BUCKET = "https://boreas.s3.amazonaws.com"
AGENT = "road-matching-test/0.3"
RAW = f"{records.DATA}/boreas"
FULL = (2448, 2048)                     # camera image
SIZE = (816, 682)                       # tracked image: focal length about 480 px
# Origin of the dataset's ENU frame: latitude and longitude from the first pose of
# boreas-2020-11-26-13-58; the height was fitted so the conversion matches the lat/lon that
# gps_post_process.csv gives (within 4 mm, up to 73 km away, on three sequences).
ORIGIN = (0.7641426285512647, -1.3869452891961105, 154.0)
# One flat-earth reference point per area.
AREAS = {"glenshields": (43.79, -79.47), "skyway": (43.165, -79.20),
         "downtown": (43.65, -79.39), "freeway": (43.99, -79.43)}


# ---------------------------------------------------------------- download helpers

def http(url, data=None, timeout=300, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:      # noqa: BLE001
            if k == tries - 1:
                raise
            print(f"  retry {url.split('?')[0]}: {e}", flush=True)
            time.sleep(15 * (k + 1))


def stream_frames(url, size, every=1):
    """Greyscale frames of a remote video, resized to `size`, every `every`-th one."""
    w, h = size
    vf = f"scale={w}:{h}:flags=area"
    if every > 1:
        vf = f"select=not(mod(n\\,{every}))," + vf
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-user_agent", AGENT, "-reconnect", "1",
           "-reconnect_streamed", "1", "-reconnect_on_network_error", "1", "-reconnect_delay_max", "60",
           "-rw_timeout", "60000000", "-threads", "2", "-i", url, "-map", "0:v:0", "-vf", vf,
           "-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=4 * w * h)
    try:
        while True:
            buf = p.stdout.read(w * h)
            if len(buf) < w * h:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w)
        if p.wait() != 0:
            raise RuntimeError(f"ffmpeg failed on {url}")
    finally:
        if p.poll() is None:
            p.kill()


def track_frames(frames, thumb_step=None):
    """Run the tracker over consecutive frames. Returns a dict of arrays.

    n, q: tracked points per pair; bright: mean image level per frame;
    thumbs: every frame shrunk by `thumb_step` (only if asked for, for alignment checks).
    """
    import cv2
    from carnav.tracker import Tracker
    cv2.setNumThreads(1)
    tracker = prev = None
    N, Q, bright, thumbs = [], [], [], []
    for g in frames:
        bright.append(g.mean())
        if thumb_step:
            thumbs.append(cv2.resize(g, (g.shape[1] // thumb_step, g.shape[0] // thumb_step),
                                     interpolation=cv2.INTER_AREA))
        if prev is not None:
            tracker = tracker or Tracker(g.shape)
            t = tracker.track(prev, g)
            N.append(len(t))
            Q.append(t.astype(np.float32))
        prev = g
    out = dict(n=np.array(N, np.int32), q=np.concatenate(Q), bright=np.array(bright, np.float32))
    if thumb_step:
        out["thumbs"] = np.stack(thumbs)
    return out


def save_npz(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path + ".tmp.npz", **arrays)
    os.replace(path + ".tmp.npz", path)


def names_in(which):
    return records.names_for(which)


# ---------------------------------------------------------------- Boreas files

def sequence(name):
    return "boreas-" + {**splits.BOREAS, **splits.BOREAS_TEST}[name]


def fetch(name):
    d = f"{RAW}/{name}"
    os.makedirs(d, exist_ok=True)
    for remote in ("applanix/camera_poses.csv", "calib/P_camera.txt"):
        local = f"{d}/{os.path.basename(remote)}"
        if not os.path.exists(local):
            with open(local, "wb") as f:
                f.write(http(f"{BUCKET}/{sequence(name)}/{remote}"))


def poses(name):
    with open(f"{RAW}/{name}/camera_poses.csv") as f:
        rows = csv.reader(f)
        head = next(rows)
        a = np.array([[float(x) for x in r] for r in rows])
    return {k: a[:, i] for i, k in enumerate(head)}


def camera(name):
    """(f, cx, cy) of the tracked (resized) image. Images in the dataset are already rectified."""
    P = np.loadtxt(f"{RAW}/{name}/P_camera.txt")
    sx, sy = SIZE[0] / FULL[0], SIZE[1] / FULL[1]
    return (float(P[0, 0] * sx + P[1, 1] * sy) / 2, float(P[0, 2] * sx), float(P[1, 2] * sy))


def track(name):
    out = f"{records.TRACKS}/{name}.npz"
    if os.path.exists(out):
        return name
    t0 = time.time()
    fetch(name)
    rows = len(poses(name)["GPSTime"])
    mismatch = name in ALIGN
    x = track_frames(stream_frames(f"{BUCKET}/{sequence(name)}/video.mp4", SIZE),
                     thumb_step=8 if mismatch else None)
    nframes = len(x["bright"])
    if mismatch:
        x["frame_of_pose"] = align(name, x.pop("thumbs"))
    elif nframes != rows:
        raise RuntimeError(f"{name}: {nframes} video frames, {rows} poses")
    save_npz(out, **x)
    print(f"{name}: {nframes} frames, {rows} poses, {x['n'].mean():.0f} points/pair, "
          f"{time.time() - t0:.0f} s", flush=True)
    return name


# ---------------------------------------------------------------- video/pose alignment

# Sequences whose video does not have one frame per pose row.
ALIGN = {"boreas_night"}


def align(name, thumbs, samples=80):
    """Video frame index of every pose row, found by matching a sample of the dataset's PNG frames
    (whose names are the pose timestamps) against all video frames. Image content only."""
    import cv2
    keys, token = [], ""
    while True:
        x = http(f"{BUCKET}/?list-type=2&prefix={sequence(name)}/camera/&max-keys=1000{token}").decode()
        keys += [k.split("</Key>")[0] for k in x.split("<Key>")[1:]]
        if "<NextContinuationToken>" not in x:
            break
        token = "&continuation-token=" + urllib.parse.quote(
            x.split("<NextContinuationToken>")[1].split("<")[0])
    stamps = np.array([int(os.path.basename(k)[:-4]) for k in keys])
    P = poses(name)
    if len(stamps) != len(P["GPSTime"]) or np.abs(stamps - P["GPSTime"]).max() > 1000:
        raise RuntimeError(f"{name}: PNG names do not match the pose rows")
    n, nf = len(keys), len(thumbs)
    T = thumbs.reshape(nf, -1).astype(np.float32)
    T -= T.mean(1, keepdims=True)

    def match(i):
        png = cv2.imdecode(np.frombuffer(http(f"{BUCKET}/{keys[i]}"), np.uint8), cv2.IMREAD_GRAYSCALE)
        g = cv2.resize(png, SIZE, interpolation=cv2.INTER_AREA)
        g = cv2.resize(g, (thumbs.shape[2], thumbs.shape[1]), interpolation=cv2.INTER_AREA)
        g = g.astype(np.float32).ravel()
        g -= g.mean()
        lo, hi = max(i - 50, 0), min(i + (nf - n) + 50, nf)
        d = ((T[lo:hi] - g) ** 2).mean(1)
        j = int(d.argmin())
        other = np.delete(d, range(max(j - 2, 0), min(j + 3, len(d))))
        return lo + j, float(d[j]), float(other.min()) if len(other) else np.inf

    ids = np.unique(np.linspace(0, n - 1, samples).astype(int))
    found = {int(i): match(int(i)) for i in ids}
    # refine wherever the offset (video frame - pose row) jumps between neighbouring samples
    while True:
        k = sorted(found)
        gaps = [(a, b) for a, b in zip(k[:-1], k[1:])
                if b - a > 8 and abs((found[b][0] - b) - (found[a][0] - a)) > 1
                and found[a][1] < .5 * found[a][2] and found[b][1] < .5 * found[b][2]]
        if not gaps or len(found) > 400:
            break
        for a, b in gaps:
            found[(a + b) // 2] = match((a + b) // 2)
    # keep only clear matches (stopped periods look alike)
    k = np.array([i for i in sorted(found) if found[i][1] < .5 * found[i][2]])
    j = np.array([found[i][0] for i in k])
    off = j - k
    print(f"{name}: {nf} video frames, {n} poses; {len(k)}/{len(found)} clear matches; "
          f"offset {off.min()}..{off.max()}, decreasing steps {(np.diff(off) < 0).sum()}", flush=True)
    np.savetxt(f"{RAW}/{name}/align.txt", np.column_stack([k, j]), fmt="%d", header="pose_row video_frame")
    return np.clip(np.round(np.interp(np.arange(n), k, j)), 0, nf - 1).astype(np.int64)


# ---------------------------------------------------------------- truth, maps, record

def geodetic(east, north, up):
    """The dataset's ENU metres -> latitude, longitude (degrees), through ECEF."""
    lat0, lon0, h0 = ORIGIN
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    s, c, so, co = np.sin(lat0), np.cos(lat0), np.sin(lon0), np.cos(lon0)
    N = a / np.sqrt(1 - e2 * s * s)
    X = (N + h0) * c * co - so * east - s * co * north + c * co * up
    Y = (N + h0) * c * so + co * east - s * so * north + c * so * up
    Z = (N * (1 - e2) + h0) * s + c * north + s * up
    return records._geo(np.column_stack([X, Y, Z]))


def optical_axis(P):
    """East/north direction of the camera's forward (z) axis, from the pose's roll, pitch, heading.

    pyboreas: C_enu_sensor = roll(r) @ pitch(p) @ yaw(y), each a passive rotation.
    """
    r, p, y = P["roll"], P["pitch"], P["heading"]
    # third column of roll(r) @ pitch(p) @ yaw(y)
    east = -np.sin(p)
    north = np.sin(r) * np.cos(p)
    return east, north


def series(name, area):
    """Truth on the camera's frame clock."""
    P = poses(name)
    lat, lon = geodetic(P["easting"], P["northing"], P["altitude"])
    ref = AREAS[area]
    xy = Local(*ref).xy(lat, lon)
    t = (P["GPSTime"] - P["GPSTime"][0]) / 1e6
    ve, vn = P["vel_east"], P["vel_north"]
    speed = np.hypot(ve, vn)
    east, north = optical_axis(P)
    yaw = np.unwrap(np.arctan2(north, east))
    # line the camera's axis up with the direction of travel (mounting angle)
    fast = speed > min(8.0, np.percentile(speed, 75))
    d = np.angle(np.exp(1j * (np.arctan2(vn, ve) - yaw)))[fast]
    off = np.angle(np.mean(np.exp(1j * d)))
    spread = np.degrees(np.std(np.angle(np.exp(1j * (d - off)))))
    if spread > 5:
        raise RuntimeError(f"{name}: camera axis and travel direction disagree ({spread:.1f} deg)")
    return dict(t=t, truth=xy, head=yaw + off, vtrue=speed, speed=speed), ref, (lat, lon)


def simulated_gyro(name, head, dt):
    """A consumer gyro made from the true yaw rate: constant bias uniform in +-1 deg/s, a random walk of
    0.005 deg/s per sqrt(s), 0.1 deg/s white noise per 0.1 s sample. Fixed seed per drive."""
    g = np.random.default_rng(zlib.crc32(name.encode()))
    rate = np.r_[0.0, np.diff(np.unwrap(head))] / dt
    bias = g.uniform(-1, 1)
    walk = np.cumsum(g.normal(0, .005, len(dt)) * np.sqrt(dt))
    return rate + np.radians(bias + walk + g.normal(0, .1, len(dt))), bias


def build(name):
    """name: a key of splits.BOREAS or BOREAS_TEST."""
    area = splits.BOREAS_AREA[name]
    s, ref, _ = series(name, area)
    with np.load(f"{records.TRACKS}/{name}.npz") as z:
        n, q = z["n"], z["q"]
        frame_of_pose = z["frame_of_pose"] if "frame_of_pose" in z.files else None
    rows = len(s["t"])
    if frame_of_pose is None:
        end = np.arange(1, rows)
    else:
        # The tracks are between consecutive video frames; the record follows the video frames that
        # have a pose, joining the pairs in between is not possible, so each video frame gets the
        # truth interpolated at its own time.
        nf = len(n) + 1
        row = np.interp(np.arange(nf), frame_of_pose, np.arange(rows))
        for k in ("t", "vtrue", "speed", "head"):
            s[k] = np.interp(row, np.arange(rows), s[k])
        s["truth"] = np.column_stack([np.interp(row, np.arange(rows), s["truth"][:, i]) for i in range(2)])
        first, last = int(frame_of_pose[0]), int(frame_of_pose[-1])
        o = np.r_[0, np.cumsum(n)]
        # drop video frames outside the pose range, and extra frames (no time passed: a repeat)
        keep = [i for i in range(nf) if first <= i <= last]
        keep = [keep[0]] + [b for a, b in zip(keep[:-1], keep[1:]) if s["t"][b] - s["t"][a] > .02]
        end = np.array(keep[1:])
        n = n[end - 1]
        q = np.concatenate([q[o[i - 1]:o[i]] for i in end])
    rec = records.make_record(name, end, n, q, s, cam=camera(name), height=splits.HEIGHT["boreas"])
    rec["gyro"], bias = simulated_gyro(name, rec["head"], rec["dt"])
    rec["gyro_simulated"] = np.array(1)
    rec["gyro_sim_bias_dps"] = np.array(bias)
    rec["speed_is_obd"] = np.array(0)
    rec["ref"] = np.array(ref)
    records.save(name, rec)


def fetch_map(name, lat, lon, margin=.015):
    """OpenStreetMap roads in the drive's bounding box plus a margin of about 1.5 km."""
    path = f"{records.DATA}/osm/{name}.json"
    if os.path.exists(path):
        return
    box = (lat.min() - margin, lon.min() - margin * 1.4, lat.max() + margin, lon.max() + margin * 1.4)
    q = overpass_query(*[round(float(v), 4) for v in box], timeout=180)
    data = http("https://overpass-api.de/api/interpreter",
                data=urllib.parse.urlencode({"data": q}).encode(), timeout=300, tries=6)
    if b'"elements"' not in data[:2000] or b'"remark"' in data[-600:]:
        raise RuntimeError(f"{name}: bad Overpass answer: {data[-600:]!r}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)
    print(f"{name}: map {len(data) / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("fetch", "track", "maps"))
    ap.add_argument("which")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    names = names_in(a.which)
    if a.cmd == "fetch":
        for nm in names:
            fetch(nm)
            _, _, (la, lo) = series(nm, splits.BOREAS_AREA[nm])
            s, _, _ = series(nm, splits.BOREAS_AREA[nm])
            print(f"{nm}: {len(s['t'])} poses, {s['t'][-1] / 60:.1f} min, "
                  f"{(s['vtrue'][1:] * np.diff(s['t'])).sum() / 1000:.1f} km, "
                  f"lat {la.min():.3f}..{la.max():.3f} lon {lo.min():.3f}..{lo.max():.3f}, "
                  f"largest time gap {np.diff(s['t']).max():.2f} s")
    elif a.cmd == "maps":
        for nm in names:
            fetch(nm)
            _, _, (la, lo) = series(nm, splits.BOREAS_AREA[nm])
            fetch_map(nm, la, lo)
    else:
        with mp.get_context("fork").Pool(a.workers) as pool:
            for _ in pool.imap_unordered(track, names, chunksize=1):
                pass
