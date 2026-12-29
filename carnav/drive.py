"""Drive folders: the recording format shared by record, replay, navigate and calibrate.

See "Recording format" in README.md. The car cuts the Pi's power without warning, so everything is append-only:
no container with an index at the end, and readers drop whatever is half written.
"""
import json
import os

import cv2
import numpy as np

FRAMES_HEAD = ("t", "offset", "bytes")
OBD_HEAD = ("t", "kmh")
IMU_HEAD = ("t", "gx", "gy", "gz", "ax", "ay", "az")
# Horizontal field of view used when the camera has not been calibrated (Camera Module 3 standard).
NOMINAL_HFOV = 66.0
NOMINAL_HEIGHT = 1.2


def read_csv(path):
    """CSV with a header row -> {column: float array}. Bad or half-written rows are skipped."""
    with open(path, "rb") as f:
        data = f.read().replace(b"\0", b"")
    lines = data.decode("ascii", "replace").split("\n")
    lines.pop()                             # after the last newline: empty, or a half-written row
    if not lines:
        raise ValueError(f"{path}: empty")
    head = lines[0].strip().split(",")
    rows = []
    for line in lines[1:]:
        cells = line.strip().split(",")
        if len(cells) != len(head):
            continue
        try:
            row = [float(x) for x in cells]
        except ValueError:
            continue
        if np.isfinite(row).all():
            rows.append(row)
    a = np.array(rows, float).reshape(len(rows), len(head))
    return {k: a[:, i] for i, k in enumerate(head)}


def write_json(path, obj):
    """Replace a JSON file so that a power cut leaves the old one or the new one."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    sync_dir(os.path.dirname(os.path.abspath(path)))


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def nominal_camera(size, hfov=NOMINAL_HFOV, height=NOMINAL_HEIGHT):
    """A guess at the intrinsics, for when there is no calibration."""
    w, h = size
    f = w / 2 / np.tan(np.radians(hfov) / 2)
    return dict(f=float(f), cx=(w - 1) / 2, cy=(h - 1) / 2, dist=[], size=[int(w), int(h)], height=height,
                calibrated=False)


def scale_camera(cam, size):
    """Intrinsics calibrated at cam["size"], converted to frames of another size with the same shape.

    Only right if both sizes show the same field of view (a resize, not a crop).
    """
    w, h = size
    if "size" not in cam or tuple(cam["size"]) == (w, h):
        return dict(cam)
    w0, h0 = cam["size"]
    if abs(w0 / h0 - w / h) > .01:
        raise ValueError(f"camera was calibrated at {w0}x{h0}, frames are {w}x{h}: different shape, calibrate again")
    s = w / w0
    out = dict(cam, f=cam["f"] * s, cx=(cam["cx"] + .5) * s - .5, cy=(cam["cy"] + .5) * s - .5, size=[w, h])
    return out


def next_drive_dir(root):
    """root/drive_0001, drive_0002, ... (the Pi has no clock to name them by)."""
    os.makedirs(root, exist_ok=True)
    taken = [int(n[6:]) for n in os.listdir(root) if n.startswith("drive_") and n[6:].isdigit()]
    path = os.path.join(root, f"drive_{max(taken, default=0) + 1:04d}")
    os.mkdir(path)
    sync_dir(root)
    return path


class CsvWriter:
    def __init__(self, path, head):
        self.f = open(path, "w", buffering=1)     # line buffered: every row reaches the kernel at once
        self.f.write(",".join(head) + "\n")

    def row(self, *values):
        self.f.write(",".join(format(v, ".6f") if isinstance(v, float) else str(v) for v in values) + "\n")

    def fileno(self):
        return self.f.fileno()

    def close(self):
        self.f.close()


class DriveWriter:
    """Appends sensor data to a new drive folder. Call sync() now and then."""

    def __init__(self, folder, meta):
        self.dir = folder
        self.meta = dict(meta, format=1, video="video.mjpeg")
        self.video = open(f"{folder}/video.mjpeg", "wb")
        self.offset = 0
        self.frames = CsvWriter(f"{folder}/frames.csv", FRAMES_HEAD)
        self.obd = CsvWriter(f"{folder}/obd.csv", OBD_HEAD)
        self.imu = CsvWriter(f"{folder}/imu.csv", IMU_HEAD)
        self.count = dict(frames=0, obd=0, imu=0)
        self.write_meta()

    def write_meta(self):
        write_json(f"{self.dir}/meta.json", self.meta)

    def add_frame(self, t, jpeg):
        # picture first, then the row that points to it: a row never promises more than was written
        self.video.write(jpeg)
        self.video.flush()
        self.frames.row(float(t), self.offset, len(jpeg))
        self.offset += len(jpeg)
        self.count["frames"] += 1

    def add_obd(self, t, kmh):
        self.obd.row(float(t), int(kmh))
        self.count["obd"] += 1

    def add_imu(self, t, gyro, accel):
        self.imu.row(float(t), *(float(v) for v in gyro), *(float(v) for v in accel))
        self.count["imu"] += 1

    def files(self):
        return self.video, self.frames, self.obd, self.imu

    def sync(self):
        for f in self.files():
            os.fsync(f.fileno())

    def close(self):
        self.write_meta()
        self.sync()
        for f in self.files():
            f.close()


def encode_jpeg(gray, quality=90):
    ok, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def _mjpeg(path, rows):
    with open(path, "rb") as f:
        for t, offset, n in zip(rows["t"], rows["offset"], rows["bytes"]):
            f.seek(int(offset))
            data = f.read(int(n))
            # stop at the first picture that did not make it to disk whole
            if len(data) != int(n) or data[:2] != b"\xff\xd8" or data[-2:] != b"\xff\xd9":
                return
            gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                return
            yield float(t), gray


def video_frames(path, times):
    """(t, grey frame) from an ordinary video file, one time stamp per frame."""
    import av
    with av.open(path) as c:
        for i, fr in enumerate(c.decode(video=0)):
            if i >= len(times):
                return
            yield times[i], fr.to_ndarray(format="gray")


def frames(folder, meta=None):
    """(t, grey frame) for every frame of a drive folder."""
    if meta is None:
        with open(f"{folder}/meta.json") as f:
            meta = json.load(f)
    video = meta.get("video", "video.mp4")
    rows = read_csv(f"{folder}/frames.csv")
    path = f"{folder}/{video}"
    if video.endswith(".mjpeg") and "offset" in rows:
        yield from _mjpeg(path, rows)
    else:
        yield from video_frames(path, rows["t"])


def gyro_up_from_accel(accel):
    """Unit vector pointing up, in the sensor's axes, from accelerometer samples (N x 3, m/s^2).

    At rest the accelerometer reads +1 g upwards; over a whole drive the other accelerations
    mostly cancel.
    """
    a = np.median(np.asarray(accel, float).reshape(-1, 3), axis=0)
    n = np.linalg.norm(a)
    if not 7.0 < n < 13.0:
        raise ValueError(f"accelerometer reads {n:.1f} m/s^2 at rest, expected about 9.8")
    return a / n
