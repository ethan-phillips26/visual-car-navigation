"""Monocular visual odometry on a KITTI raw drive.

usage: vo.py DRIVE_DIR CALIB_DIR OUT.npz [--width-scale 0.5]

Writes per-frame yaw change and distance. Distance has two versions:
  dist_cam   camera only (scale from the road surface and the camera height)
  dist_speed from the recorded vehicle speed (stands in for a car speed sensor)
GPS is stored for scoring; only the first fix and heading may be used to start.
"""
import argparse
import glob
import time

import cv2
import numpy as np

CAMERA_HEIGHT = 1.65  # metres, KITTI's documented mounting height

p = argparse.ArgumentParser()
p.add_argument("drive")
p.add_argument("calib")
p.add_argument("out")
p.add_argument("--width-scale", type=float, default=1.0)
a = p.parse_args()
cv2.setRNGSeed(0)

for line in open(f"{a.calib}/calib_cam_to_cam.txt"):
    if line.startswith("P_rect_00:"):
        P = np.array(line.split()[1:], float).reshape(3, 4)
K = P[:, :3].copy()
K[:2] *= a.width_scale

frames = sorted(glob.glob(f"{a.drive}/image_00/data/*.png"))
oxts = np.array([np.loadtxt(f) for f in sorted(glob.glob(f"{a.drive}/oxts/data/*.txt"))])
stamps = [s.strip() for s in open(f"{a.drive}/image_00/timestamps.txt")]
t = np.array([np.datetime64(s.replace(" ", "T")) for s in stamps])
t = (t - t[0]) / np.timedelta64(1, "s")
assert len(frames) == len(oxts) == len(t)


def load(f):
    im = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    if a.width_scale != 1.0:
        im = cv2.resize(im, None, fx=a.width_scale, fy=a.width_scale, interpolation=cv2.INTER_AREA)
    return im


dyaw, dist_cam, spent = [0.0], [0.0], []
recent, scales = load(frames[0]), []
last_dist = last_yaw = 0.0
for i in range(1, len(frames)):
    cur = load(frames[i])
    start = time.perf_counter()
    yaw, dist = last_yaw, last_dist  # held if this frame gives nothing
    p0 = cv2.goodFeaturesToTrack(recent, 1500, 0.01, 8 * a.width_scale)
    if p0 is not None:
        p1, ok, _ = cv2.calcOpticalFlowPyrLK(recent, cur, p0, None, winSize=(21, 21), maxLevel=3)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(cur, recent, p1, None, winSize=(21, 21), maxLevel=3)
        good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm((p0 - back).reshape(-1, 2), axis=1) < 1.0)
        q0, q1 = p0[good].reshape(-1, 2), p1[good].reshape(-1, 2)
        if len(q0) >= 20:
            if np.median(np.linalg.norm(q1 - q0, axis=1)) < 1.0 * a.width_scale:
                yaw, dist = 0.0, 0.0  # standing still
            else:
                E, mask = cv2.findEssentialMat(q0, q1, K, cv2.RANSAC, 0.999, 1.0)
                if E is not None and E.shape == (3, 3):
                    _, R, tr, mask = cv2.recoverPose(E, q0, q1, K, mask=mask)
                    rel = R.T
                    yaw = -np.arctan2(rel[0, 2], rel[2, 2])  # positive = left turn
                    if abs(yaw) > np.radians(6):  # impossible in 0.1 s: moving traffic fooled it
                        yaw = 0.0
                    # road surface: inliers low and central in the image
                    inl = mask.ravel() > 0
                    roi = inl & (q0[:, 1] > K[1, 2] + 30 * a.width_scale) & (np.abs(q0[:, 0] - K[0, 2]) < 0.3 * cur.shape[1])
                    if roi.sum() >= 8:
                        X = cv2.triangulatePoints(K @ np.eye(3, 4), K @ np.hstack([R, tr]), q0[roi].T, q1[roi].T)
                        X = (X[:3] / X[3]).T
                        h = X[(X[:, 2] > 0) & (X[:, 1] > 0), 1]
                        if len(h) >= 8:
                            scales.append(CAMERA_HEIGHT / np.median(h))
                    if scales:
                        dist = float(np.clip(np.median(scales[-5:]), 0, 4.0))  # max 4 m per frame
    spent.append(time.perf_counter() - start)
    dyaw.append(yaw)
    dist_cam.append(dist)
    last_dist, last_yaw = dist, yaw
    recent = cur

dt = np.diff(t, prepend=t[0])
np.savez(a.out, dyaw=dyaw, dist_cam=dist_cam, dist_speed=np.abs(oxts[:, 8]) * dt, t=t,
         lat=oxts[:, 0], lon=oxts[:, 1], gps_yaw=oxts[:, 5])
true = np.sum(np.abs(oxts[:, 8]) * dt)
print(f"{len(frames)} frames, {t[-1]:.0f} s, {true:.0f} m driven; camera-only distance {np.sum(dist_cam):.0f} m "
      f"({np.sum(dist_cam) / true:.2f}x); {1000 * np.median(spent):.1f} ms/frame median")
