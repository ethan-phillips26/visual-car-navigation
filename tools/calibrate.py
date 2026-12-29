#!/usr/bin/env python3
"""Camera intrinsics from views of a chessboard, and the gyro's mounting from a parked recording.

    tools/calibrate.py board -o board.pdf                     # print it, tape it to something flat
    tools/calibrate.py camera DRIVE_OR_PHOTOS... -o camera.json --height 1.25
    tools/calibrate.py gyro PARKED_DRIVE -o camera.json
    tools/calibrate.py selftest                               # synthetic views with known answers

`camera` takes a drive folder recorded with the board in front of the camera (tools/record.py),
video files or photos, all of one size. -o merges the "camera" block (or "gyro_up"/"gyro_zero")
into a JSON file; a drive's meta.json works too. --height is the camera's height above the road
in metres (tape measure). The board's printed size does not matter for intrinsics.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from carnav import drive, sensors       # noqa: E402

COLS, ROWS = 9, 6           # inner corners: a 10 x 7 squares board


def say(msg):
    print(msg, file=sys.stderr, flush=True)


# ---- the board --------------------------------------------------------------------------------------

def make_board(path, cols=COLS, rows=ROWS, paper="letter"):
    """A page-filling chessboard at 300 dpi, landscape. PDF or any image format."""
    from PIL import Image
    w, h = dict(letter=(3300, 2550), a4=(3508, 2480))[paper]
    sq = min((w - 300) // (cols + 1), (h - 300) // (rows + 1))
    img = np.full((h, w), 255, np.uint8)
    x0, y0 = (w - sq * (cols + 1)) // 2, (h - sq * (rows + 1)) // 2
    for i in range(cols + 1):
        for j in range(rows + 1):
            if (i + j) % 2 == 0:
                img[y0 + j * sq:y0 + (j + 1) * sq, x0 + i * sq:x0 + (i + 1) * sq] = 0
    Image.fromarray(img).save(path, resolution=300.0)
    return sq


# ---- finding it -------------------------------------------------------------------------------------

def find_board(grey, cols=COLS, rows=ROWS):
    """Corner positions (N x 2) or None."""
    ok, pts = cv2.findChessboardCornersSB(grey, (cols, rows), flags=cv2.CALIB_CB_NORMALIZE_IMAGE
                                          | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    return pts.reshape(-1, 2).astype(np.float32) if ok else None


def images_from(path):
    """Grey frames of a drive folder, a video or a single photo."""
    if os.path.isdir(path):
        for _, grey in drive.frames(path):
            yield grey
        return
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is not None:
        yield img
        return
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot read {path}")
    while True:
        ok, img = cap.read()
        if not ok:
            return
        yield cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def collect(paths, cols=COLS, rows=ROWS, step=5, most=60):
    """Views of the board that differ enough from each other. -> (list of corner arrays, (w, h))."""
    views, size = [], None
    for path in paths:
        photo = os.path.isfile(path) and cv2.haveImageReader(path)
        for i, grey in enumerate(images_from(path)):
            if len(views) >= most:
                return views, size
            if not photo and i % step:
                continue
            if size is None:
                size = grey.shape[1], grey.shape[0]
            elif size != (grey.shape[1], grey.shape[0]):
                raise SystemExit(f"{path}: pictures of different sizes; calibrate one camera setting at a time")
            pts = find_board(grey, cols, rows)
            if pts is None:
                continue
            # a board that has not moved adds nothing but weight
            if not photo and any(np.abs(pts - v).mean() < .04 * size[0] for v in views):
                continue
            views.append(pts)
    return views, size


# ---- solving ----------------------------------------------------------------------------------------

def solve(views, size, cols=COLS, rows=ROWS, k3=False):
    """Pinhole with square pixels and OpenCV distortion. -> dict (the "camera" block plus quality figures)."""
    if len(views) < 6:
        raise SystemExit(f"only {len(views)} usable views of the board; need at least 6, better 20 to 40")
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2)
    flags = cv2.CALIB_FIX_ASPECT_RATIO | (0 if k3 else cv2.CALIB_FIX_K3)

    def fit(v):
        out = cv2.calibrateCameraExtended([obj] * len(v), [p.reshape(-1, 1, 2) for p in v], size, np.eye(3), None,
                                          flags=flags)
        rms, K, dist, _, _, std, _, per_view = out
        return rms, K, dist.ravel(), std.ravel(), per_view.ravel()

    rms, K, dist, std, err = fit(views)
    good = err <= max(2.5 * np.median(err), .5)
    if not good.all() and good.sum() >= 6:      # blurred or badly found views
        views = [v for v, g in zip(views, good) if g]
        rms, K, dist, std, err = fit(views)
    hull = cv2.convexHull(np.concatenate(views))
    return dict(f=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]), dist=[float(round(x, 6)) for x in dist[:5]],
                size=[int(size[0]), int(size[1])], calibrated=True, rms_px=float(round(rms, 3)),
                views=len(views), coverage=float(round(cv2.contourArea(hull) / (size[0] * size[1]), 2)),
                f_std=float(round(std[1], 2)), c_std=[float(round(std[2], 2)), float(round(std[3], 2))])


def merge_into(path, **changes):
    """Update keys of a JSON file (camera.json or meta.json), keeping the rest."""
    data = {}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    for k, v in changes.items():
        data[k] = dict(data.get(k, {}), **v) if isinstance(v, dict) else v
    drive.write_json(path, data)


def calibrate_camera(paths, out, height=None, cols=COLS, rows=ROWS, k3=False):
    views, size = collect(paths, cols, rows)
    say(f"{len(views)} views of the board found")
    cam = solve(views, size, cols, rows, k3)
    if height is not None:
        cam["height"] = height
    hfov = 2 * np.degrees(np.arctan(cam["size"][0] / 2 / cam["f"]))
    say(f"f {cam['f']:.1f} +/- {cam['f_std']} px (field of view {hfov:.1f} deg), centre {cam['cx']:.1f}, "
        f"{cam['cy']:.1f}, distortion {cam['dist']}")
    say(f"reprojection error {cam['rms_px']} px over {cam['views']} views, board covered "
        f"{100 * cam['coverage']:.0f}% of the picture")
    if cam["rms_px"] > 1:
        say("WARNING: large error: blurred pictures, a bent board or a wrong --cols/--rows?")
    if cam["coverage"] < .6 or cam["views"] < 20:
        say("WARNING: show the board in all corners of the picture, tilted different ways (25 views or more)")
    if out:
        merge_into(out, camera=cam)
        say(f"wrote {out}")
    return cam


# ---- gyro mounting ----------------------------------------------------------------------------------

def parked_gyro(folder, window=3.0):
    """Up direction and gyro zero from the parts of a recording where the car stands still."""
    imu = drive.read_csv(f"{folder}/imu.csv")
    t, g = imu["t"], np.column_stack([imu["gx"], imu["gy"], imu["gz"]])
    a = np.column_stack([imu["ax"], imu["ay"], imu["az"]])
    speeds = []
    if os.path.exists(f"{folder}/obd.csv"):
        obd = drive.read_csv(f"{folder}/obd.csv")
        speeds = list(zip(obd["t"], obd["kmh"]))
    zeros, accels = [], []
    start = t[0]
    while start + window <= t[-1]:
        i = (t >= start) & (t < start + window + .05)
        rows = [(x, y, z) for x, y, z in zip(t[i], g[i], a[i])]
        near = [(s, v) for s, v in speeds if start - 2 <= s <= start + window + 1]
        r = sensors.parked_reading(rows, near, bool(near))
        if r is not None:
            zeros.append(r[0])
            accels.append(r[1])
        start += window
    if not zeros:
        raise SystemExit("no quiet standing stretch of 3 s in this recording (engine idling is fine, doors shut)")
    zeros = np.array(zeros)
    up = np.mean(accels, axis=0)
    up /= np.linalg.norm(up)
    return dict(gyro_up=[round(float(x), 5) for x in up],
                gyro_zero=[round(float(x), 6) for x in np.median(zeros, axis=0)]), \
        len(zeros), np.degrees(zeros.std(0))


def calibrate_gyro(folder, out):
    result, n, spread = parked_gyro(folder)
    say(f"{n} quiet stretches; up = {result['gyro_up']}; zero = "
        f"{np.round(np.degrees(result['gyro_zero']), 2).tolist()} deg/s (varies {np.round(spread, 3).tolist()})")
    if out:
        merge_into(out, **result)
        say(f"wrote {out}")
    return result


# ---- self-test --------------------------------------------------------------------------------------

def undistort(px, K, dist):
    """Pixels -> directions, iterated until it has converged (OpenCV's default stops after 5 steps)."""
    return cv2.undistortPoints(px, K, dist, criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
                                                     40, 1e-10)).reshape(-1, 2)


def render_board(K, dist, rvec, tvec, size, cols=COLS, rows=ROWS, over=3, blur=.6, noise=3.0, rng=None):
    """What a camera with these intrinsics sees of the board (units: squares) at this pose."""
    w, h = size
    u = (np.arange(w * over) + .5) / over - .5
    v = (np.arange(h * over) + .5) / over - .5
    px = np.stack(np.meshgrid(u, v), -1).reshape(-1, 1, 2)
    rays = undistort(px, K, dist)
    d = np.column_stack([rays, np.ones(len(rays))])
    R = cv2.Rodrigues(np.asarray(rvec, float))[0]
    dr, tr = d @ R, R.T @ np.asarray(tvec, float)       # ray and camera centre in board coordinates
    s = tr[2] / dr[:, 2]
    x, y = s * dr[:, 0] - tr[0], s * dr[:, 1] - tr[1]
    img = np.full(len(x), 115.0)                        # background
    paper = (x > -1.6) & (x < cols + .6) & (y > -1.6) & (y < rows + .6) & (s > 0)
    img[paper] = 225.0
    black = (x > -1) & (x < cols) & (y > -1) & (y < rows) & (s > 0) & ((np.floor(x) + np.floor(y)) % 2 == 0)
    img[black] = 30.0
    img = img.reshape(h * over, w * over).astype(np.float32)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if noise:
        img = img + (rng or np.random.default_rng(0)).normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def synthetic_views(K, dist, size, n=30, cols=COLS, rows=ROWS, seed=0, **kw):
    """n pictures of the board, spread over the whole image at various angles."""
    g = np.random.default_rng(seed)
    w, h = size
    obj = np.array([[x, y, 0] for y in (-1, rows) for x in (-1, cols)], float)
    out = []
    while len(out) < n:
        rvec = np.radians(g.uniform([-35, -35, -15], [35, 35, 15]))
        width = g.uniform(.3, .75) * w                  # how wide the board appears
        z = K[0, 0] * (cols + 1) / width
        target = np.array([g.uniform(.15, .85) * w, g.uniform(.15, .85) * h])
        ray = undistort(target.reshape(1, 1, 2), K, dist)[0]
        R = cv2.Rodrigues(rvec)[0]
        tvec = np.array([ray[0] * z, ray[1] * z, z]) - R @ np.array([(cols - 1) / 2, (rows - 1) / 2, 0])
        px = cv2.projectPoints(obj, rvec, tvec, K, dist)[0].reshape(-1, 2)
        if (px < 4).any() or (px[:, 0] > w - 5).any() or (px[:, 1] > h - 5).any():
            continue
        out.append(render_board(K, dist, rvec, tvec, size, cols, rows, rng=g, **kw))
    return out


def model_error(K, dist, cam):
    """Pixels between the true and the recovered projection of the same directions, over the picture."""
    w, h = cam["size"]
    px = np.stack(np.meshgrid(np.linspace(0, w - 1, 33), np.linspace(0, h - 1, 19)), -1).reshape(-1, 1, 2)
    rays = undistort(px, K, dist)
    K2 = np.array([[cam["f"], 0, cam["cx"]], [0, cam["f"], cam["cy"]], [0, 0, 1.0]])
    q = cv2.projectPoints(np.column_stack([rays, np.ones(len(rays))]), np.zeros(3), np.zeros(3), K2,
                          np.array(cam["dist"]))[0].reshape(-1, 2)
    e = np.linalg.norm(q - px.reshape(-1, 2), axis=1)
    return float(e.mean()), float(e.max())


# cameras like the ones under consideration, with made-up imperfections
SELFTEST = {
    "Camera Module 3 (66 deg)": ((576, 324), 443.5, 292.0, 157.0, [.04, -.11, .001, -.0007, 0]),
    "same, recorded at 1152x648": ((1152, 648), 887.0, 585.0, 315.0, [.04, -.11, .001, -.0007, 0]),
    "wide USB camera (90 deg)": ((640, 360), 320.0, 325.0, 176.0, [-.30, .09, -.001, .001, 0]),
}


def selftest(n=30):
    results = {}
    for name, (size, f, cx, cy, dist) in SELFTEST.items():
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        dist = np.array(dist, float)
        views = [p for p in (find_board(i) for i in synthetic_views(K, dist, size, n)) if p is not None]
        cam = solve(views, size)
        mean, worst = model_error(K, dist, cam)
        results[name] = dict(views=len(views), f_error_pct=100 * (cam["f"] / f - 1), cx_error=cam["cx"] - cx,
                             cy_error=cam["cy"] - cy, mean_px=mean, max_px=worst, rms_px=cam["rms_px"])
        r = results[name]
        print(f"{name:30s} {r['views']:2d}/{n} views  f {r['f_error_pct']:+.2f}%  centre {r['cx_error']:+.1f}, "
              f"{r['cy_error']:+.1f} px  model error mean {mean:.2f} max {worst:.2f} px  rms {cam['rms_px']}")
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("board", help="write a printable chessboard")
    b.add_argument("-o", "--out", default="board.pdf")
    b.add_argument("--paper", choices=("letter", "a4"), default="letter")
    c = sub.add_parser("camera", help="intrinsics from views of the board")
    c.add_argument("inputs", nargs="+")
    c.add_argument("-o", "--out")
    c.add_argument("--height", type=float, help="camera above the road, m")
    c.add_argument("--k3", action="store_true", help="fit a third radial term (very wide lenses)")
    for p in (b, c):
        p.add_argument("--cols", type=int, default=COLS, help="inner corners across")
        p.add_argument("--rows", type=int, default=ROWS, help="inner corners down")
    g = sub.add_parser("gyro", help="gyro mounting and zero from a parked recording")
    g.add_argument("drive")
    g.add_argument("-o", "--out")
    sub.add_parser("selftest", help="check against synthetic views")
    a = ap.parse_args(argv)
    if a.cmd == "board":
        make_board(a.out, a.cols, a.rows, a.paper)
        say(f"wrote {a.out}: print landscape, tape it flat to something stiff")
    elif a.cmd == "camera":
        calibrate_camera(a.inputs, a.out, a.height, a.cols, a.rows, a.k3)
    elif a.cmd == "gyro":
        calibrate_gyro(a.drive, a.out)
    else:
        selftest()


if __name__ == "__main__":
    main()
