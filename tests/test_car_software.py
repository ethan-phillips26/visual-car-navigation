#!/usr/bin/env python3
"""Tests of the car software with stand-in hardware and made-up drives (no dataset needed).

    .venv/bin/python tests/test_car_software.py            # all
    .venv/bin/python tests/test_car_software.py obd imu    # tests whose names contain these

Also runs under pytest. They show the code does what it means to; they cannot show that the real
adapter, gyro board or camera behave like the stand-ins.
"""
import datetime
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2                                                      # noqa: E402
from carnav import drive, live, phone, roadmap, sensors                # noqa: E402
from carnav import filter as pf                             # noqa: E402
from carnav.geo import Local                                    # noqa: E402

PY = sys.executable
LAT0, LON0 = 40.0, -105.0


def tmp():
    return tempfile.TemporaryDirectory(prefix="carnav-test-")


# ---- made-up world ---------------------------------------------------------------------------------

def street_grid(path, nx=6, ny=6, spacing=(230.0, 170.0)):
    """Overpass-style JSON of a grid of two-way streets with uneven blocks."""
    loc = Local(LAT0, LON0)
    rng = np.random.default_rng(3)
    xs = np.cumsum(np.r_[0, rng.uniform(.6, 1.4, nx) * spacing[0]]) - 300
    ys = np.cumsum(np.r_[0, rng.uniform(.6, 1.4, ny) * spacing[1]]) - 200
    ways = []

    def way(pts, **tags):
        la, lo = loc.latlon(np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
        ways.append(dict(type="way", id=len(ways) + 1, tags=dict(highway="residential", **tags),
                         geometry=[dict(lat=round(float(a), 7), lon=round(float(o), 7)) for a, o in zip(la, lo)]))

    for x in xs:
        way([(x, ys[0]), (x, ys[-1])])
    for y in ys:
        way([(xs[0], y), (xs[-1], y)])
    with open(path, "w") as f:
        json.dump(dict(elements=ways), f)
    return xs, ys


def synthetic_drive(folder, xs, ys, seconds=None, parked=8.0, with_video=False, seed=0, gyro_zero=(.01, -.02, .03)):
    """A drive round the grid: parked, then right-angle turns at 30 km/h, with stops. Returns the truth."""
    rng = np.random.default_rng(seed)
    loc = Local(LAT0, LON0)
    # corner indices into the grid, driven on the right-hand side
    route = [(1, 1), (1, 3), (3, 3), (3, 1), (4, 1), (4, 4), (2, 4), (2, 2), (5, 2)]
    pts = np.array([[xs[i], ys[j]] for i, j in route])
    dt = .01
    R, v_max = 8.0, 8.33
    # path as a sequence of (distance step, heading)
    heads = [math.atan2(*(pts[k + 1] - pts[k])[::-1]) for k in range(len(pts) - 1)]
    segments = []
    for k, h in enumerate(heads):
        length = np.linalg.norm(pts[k + 1] - pts[k])
        length -= (R if k else 0) + (R if k + 1 < len(heads) else 0)
        segments.append(("line", length, h))
        if k + 1 < len(heads):
            dh = math.atan2(math.sin(heads[k + 1] - h), math.cos(heads[k + 1] - h))
            segments.append(("arc", abs(dh) * R, dh))
    x, y = pts[0] + 1.8 * np.array([math.sin(heads[0]), -math.cos(heads[0])])
    h, t, v = heads[0], 100.0, 0.0
    T, X, Y, V, W = [], [], [], [], []

    def log(w):
        T.append(t), X.append(x), Y.append(y), V.append(v), W.append(w)

    for _ in range(int(parked / dt)):
        log(0.0)
        t += dt
    for n, (kind, length, arg) in enumerate(segments):
        done = 0.0
        while done < length:
            target = v_max if kind == "line" else 4.0
            v += max(min(target - v, 2.0 * dt), -3.0 * dt)
            v = max(v, 1.0)
            step = v * dt
            w = 0.0
            if kind == "arc":
                w = math.copysign(v / R, arg)
            else:
                h = arg
            h += w * dt
            x += step * math.cos(h)
            y += step * math.sin(h)
            done += step
            t += dt
            log(w)
        if n == 4:                  # a red light
            v = 0.0
            for _ in range(int(6 / dt)):
                log(0.0)
                t += dt
    T, X, Y, V, W = map(np.array, (T, X, Y, V, W))
    if seconds:
        keep = T < T[0] + seconds
        T, X, Y, V, W = T[keep], X[keep], Y[keep], V[keep], W[keep]

    up = np.array([.05, -.03, -.998])
    up /= np.linalg.norm(up)
    os.makedirs(folder, exist_ok=True)
    cam = dict(f=280.0, cx=159.5, cy=89.5, dist=[], size=[320, 180], height=1.2)
    la, lo = loc.latlon(X, Y)
    w = drive.DriveWriter(folder, dict(camera=cam, gyro_up=up.round(5).tolist(),
                                       start=dict(lat=float(la[0]), lon=float(lo[0]),
                                                  compass=float((90 - math.degrees(heads[0])) % 360))))
    for i in range(0, len(T), 10):              # 10 Hz
        w.add_obd(T[i], int(V[i] * 3.6))
    zero = np.array(gyro_zero)
    for i in range(0, len(T), 1):               # 100 Hz
        g = W[i] * up + zero + rng.normal(0, .0008, 3)
        w.add_imu(T[i], g, 9.81 * up + rng.normal(0, .03, 3))
    if with_video:
        base = (rng.integers(0, 255, (45, 80))).astype(np.uint8)
        base = cv2.resize(base, (320, 180), interpolation=cv2.INTER_NEAREST)
        for i in range(0, len(T), 10):
            w.add_frame(T[i], drive.encode_jpeg(np.roll(base, i // 10, axis=1)))
    else:
        dummy = drive.encode_jpeg(np.zeros((180, 320), np.uint8))
        for i in range(0, len(T), 10):
            w.add_frame(T[i], dummy)
    w.close()
    ref = drive.CsvWriter(f"{folder}/ref.csv", ("t", "lat", "lon"))
    for i in range(0, len(T), 20):
        ref.row(float(T[i]), f"{la[i]:.7f}", f"{lo[i]:.7f}")
    ref.close()
    return T, la, lo, V


def write_gpx(path, T, la, lo, offset, pad=40.0, noise=2.0, seed=5):
    """GPX as a phone would log it; drive time = epoch + offset."""
    g = np.random.default_rng(seed)
    grid = np.arange(T[0] - pad, T[-1] + pad, 1.0) + .21
    n = np.zeros(2)
    with open(path, "w") as f:
        f.write('<?xml version="1.0"?><gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>\n')
        for t, a, o in zip(grid, np.interp(grid, T, la), np.interp(grid, T, lo)):
            n = .97 * n + g.normal(0, noise * .24, 2)
            stamp = datetime.datetime.fromtimestamp(t - offset, datetime.timezone.utc)
            f.write(f'<trkpt lat="{a + n[0] / 111e3:.7f}" lon="{o + n[1] / 85e3:.7f}"><ele>1600</ele>'
                    f'<time>{stamp.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]}Z</time></trkpt>\n')
        f.write("</trkseg></trk></gpx>\n")


# ---- OBD -------------------------------------------------------------------------------------------

def pty_adapter(fake):
    """The stand-in adapter behind a real serial device, so that pyserial itself is exercised."""
    import pty
    import tty
    master, slave = pty.openpty()
    tty.setraw(slave)
    stop = threading.Event()

    def pump():
        import select
        while not stop.is_set():
            if select.select([master], [], [], .002)[0]:
                try:
                    fake.write(os.read(master, 100))
                except OSError:
                    return
            n = fake.in_waiting
            if n:
                os.write(master, fake.read(n))

    threading.Thread(target=pump, daemon=True).start()
    return os.ttyname(slave), stop, (master, slave)


def test_obd_over_a_serial_port():
    speeds = [0, 13, 55, 255]
    fake = sensors.FakeELM327(lambda: speeds[0])
    port, stop, fds = pty_adapter(fake)
    try:
        elm, p, baud = sensors.connect_obd(port)
        assert (p, baud) == (port, 115200)
        for v in (0, 13, 55, 255):
            speeds[0] = v
            kmh, t = elm.speed()
            assert kmh == v and abs(t - time.monotonic()) < .5, (kmh, v)
        assert fake.log[:8] == ["ATZ", "ATE0", "ATL0", "ATS0", "ATH0", "ATAT1", "ATSP0", "0100"], fake.log
        assert "ATSH7E0" in fake.log
        elm.close()
    finally:
        stop.set()


def test_obd_clone_no_data_and_ignition_off():
    value = [42]
    elm = sensors.ELM327(sensors.FakeELM327(lambda: value[0], clone=True))
    elm.init()
    assert elm.speed()[0] == 42 and elm.suffix == ""        # fell back to plain 010D
    value[0] = None
    assert elm.speed()[0] is None
    try:
        sensors.ELM327(sensors.FakeELM327(lambda: 0, ignition=False)).init()
    except sensors.CarSilent:
        pass
    else:
        raise AssertionError("ignition off not noticed")


def test_obd_finds_the_baud_rate_and_reconnects():
    class Garbage(sensors.FakeELM327):
        def write(self, data):
            self.out, self.ready = b"\xfe\x13\x00", 0

    opened = []

    def open_link(port, baud):
        opened.append(baud)
        if baud != 38400:
            return Garbage(lambda: 0)
        return sensors.FakeELM327(lambda: 30)

    elm, _, baud = sensors.connect_obd("x", open_link=open_link)
    assert baud == 38400 and elm.speed()[0] == 30

    # a link that dies after a few readings is opened again
    class Dying(sensors.FakeELM327):
        left = 40

        def write(self, data):
            self.left -= 1
            if self.left < 0:
                raise OSError("unplugged")
            return super().write(data)

    got, connects = [], []

    def connect():
        connects.append(1)
        elm = sensors.ELM327(Dying(lambda: 7, delay=0))
        elm.init()
        return elm, "x", 0

    th = sensors.OBDThread(lambda t, v: got.append(v), hz=200, connect=connect, log=lambda m: None)
    th.start()
    end = time.monotonic() + 8
    while (len(connects) < 3 or len(got) < 60) and time.monotonic() < end:
        time.sleep(.05)
    th.stop()
    th.join(2)
    assert len(connects) >= 3 and len(got) >= 60 and set(got) == {7}, (len(connects), len(got))


# ---- gyro ------------------------------------------------------------------------------------------

def test_imu_both_boards_read_what_is_there():
    gyro, accel = (.1, -.2, .5), (.3, -.4, 9.7)
    for name, lsb in (("lsm6dsox", math.radians(8.75e-3)), ("mpu6050", math.radians(1 / 131))):
        bus = sensors.FakeI2C(name, lambda: (gyro, accel))
        dev = sensors.open_imu("auto", bus=bus)
        assert dev.name == name
        sample = None
        while sample is None:
            sample = dev.read()
        assert np.allclose(sample[0], gyro, atol=lsb), (name, sample)
        assert np.allclose(sample[1], accel, atol=.005), (name, sample)
    # registers, from the data sheets
    bus = sensors.FakeI2C("lsm6dsox", lambda: (gyro, accel))
    sensors.open_imu("lsm6dsox", bus=bus)
    assert (bus.reg[0x10], bus.reg[0x11], bus.reg[0x12]) == (0x40, 0x40, 0x44)
    bus = sensors.FakeI2C("mpu6050", lambda: (gyro, accel))
    sensors.open_imu("mpu6050", bus=bus)
    assert (bus.reg[0x6B], bus.reg[0x19], bus.reg[0x1A], bus.reg[0x1B], bus.reg[0x1C]) == (1, 9, 3, 0, 0)
    try:
        sensors.open_imu("lsm6dsox", bus=sensors.FakeI2C("mpu6050", lambda: (gyro, accel)))
    except sensors.IMUError:
        pass
    else:
        raise AssertionError("found a board that is not there")


def test_imu_thread_rate_and_recovery():
    bus = sensors.FakeI2C("lsm6dsox", lambda: ((0, 0, .1), (0, 0, 9.81)))
    got = []
    th = sensors.IMUThread(lambda t, g, a: got.append(t), opener=lambda: sensors.open_imu(bus=bus),
                           log=lambda m: None)
    th.start()
    time.sleep(1.5)
    bus._reset()                    # a brown-out: the board forgets its settings
    time.sleep(2.5)
    n = len(got)
    time.sleep(1.0)
    th.stop()
    th.join(2)
    rate = len(got) - n
    assert 60 < rate < 140 and th.errors >= 1, (rate, th.errors)


# ---- camera ----------------------------------------------------------------------------------------

TUNING = {"version": 2.0, "algorithms": [
    {"rpi.black_level": {"black_level": 4096}},
    {"rpi.agc": {"channels": [{"exposure_modes": {
        "normal": {"shutter": [100, 66666], "gain": [1, 16]},
        "short": {"shutter": [100, 5000, 20000, 66666], "gain": [1, 4, 8, 16]}}}]}}]}


def test_exposure_is_capped_in_the_tuning_file():
    out = sensors.limit_exposure(TUNING, 8333)
    short = out["algorithms"][1]["rpi.agc"]["channels"][0]["exposure_modes"]["short"]
    assert max(short["shutter"]) == 8333 and short["shutter"] == sorted(short["shutter"])
    assert TUNING["algorithms"][1]["rpi.agc"]["channels"][0]["exposure_modes"]["short"]["shutter"][-1] == 66666
    assert sensors.limit_exposure({"algorithms": []}, 8333) is None


def test_pi_camera_calls_against_a_stand_in_library():
    calls = {}

    class Request:
        def make_array(self, name):
            a = np.zeros((324 * 3 // 2, 640), np.uint8)      # stride wider than the picture
            a[:324, :576] = 77
            return a

        def get_metadata(self):
            return {"SensorTimestamp": int(time.monotonic() * 1e9) - 20_000_000}

        def release(self):
            calls["released"] = True

    class Picamera2:
        camera_controls = {"AfMode": 1, "AeExposureMode": 1}

        def __init__(self, tuning=None):
            calls["tuning"] = tuning

        @staticmethod
        def global_camera_info():
            return [{"Model": "imx708"}]

        @staticmethod
        def load_tuning_file(name, dir=None):
            calls["tuning_file"] = name
            return TUNING

        def create_video_configuration(self, **kw):
            calls["config"] = kw
            return kw

        def configure(self, c):
            pass

        def set_controls(self, c):
            calls["controls"] = c

        def start(self):
            pass

        def capture_request(self):
            return Request()

    controls = types.SimpleNamespace(AeExposureModeEnum=types.SimpleNamespace(Short=1),
                                     AfModeEnum=types.SimpleNamespace(Manual=0))
    cam = sensors.PiCamera((576, 324), 10, library=Picamera2, controls=controls, log=lambda m: None)
    t, grey = cam.read()
    assert grey.shape == (324, 576) and grey.min() == 77 and calls["released"]
    assert -.05 < time.monotonic() - t < .2
    assert calls["tuning_file"] == "imx708.json" and calls["tuning"] is not None
    assert calls["config"]["controls"]["FrameDurationLimits"] == (100000, 100000)
    assert calls["config"]["sensor"]["output_size"] == (2304, 1296)
    assert calls["controls"] == {"AeExposureMode": 1, "AfMode": 0, "LensPosition": 0.0}


V4L2_LIST = """
User Controls
                           gain 0x00980913 (int)    : min=0 max=255 step=1 default=0 value=0
           power_line_frequency 0x00980918 (menu)   : min=0 max=2 default=2 value=2 (60 Hz)
Camera Controls
                  auto_exposure 0x009a0901 (menu)   : min=0 max=3 default=3 value=3 (Aperture Priority Mode)
         exposure_time_absolute 0x009a0902 (int)    : min=3 max=2047 step=1 default=250 value=250 flags=inactive
     exposure_dynamic_framerate 0x009a0903 (bool)   : default=0 value=1
                 focus_absolute 0x009a090a (int)    : min=0 max=250 step=5 default=0 value=30
     focus_automatic_continuous 0x009a090c (bool)   : default=1 value=1
"""


def test_usb_camera_controls_and_auto_exposure():
    state = dict(exposure_time_absolute=250, gain=0)
    scene = [1.0]                   # brightness per unit of exposure
    sent = []

    def run(cmd, **kw):
        sent.append(cmd[-1])
        if cmd[-1] != "--list-ctrls":
            for item in cmd[-1].split(","):
                k, v = item.split("=")
                state[k] = int(v)
        return types.SimpleNamespace(returncode=0, stdout=V4L2_LIST, stderr="")

    class Capture:
        def isOpened(self):
            return True

        def set(self, *a):
            return True

        def get(self, prop):
            return time.monotonic() * 1000

        def read(self):
            level = scene[0] * state["exposure_time_absolute"] * (1 + 7 * state["gain"] / 255)
            return True, np.full((720, 1280, 3), min(level, 255), np.uint8)

        def release(self):
            pass

    cam = sensors.UsbCamera("/dev/video9", (576, 324), capture=Capture(), run=run, log=lambda m: None)
    for want in ("focus_automatic_continuous=0", "focus_absolute=0", "power_line_frequency=2",
                 "exposure_dynamic_framerate=0", "auto_exposure=1"):
        assert want in sent, (want, sent)
    for light in (1.0, .3, 20.0):               # day, night, glare
        scene[0] = light
        for _ in range(120):
            t, grey = cam.read()
        assert grey.shape == (324, 576)
        assert state["exposure_time_absolute"] <= 83, state
        assert 70 < grey.mean() < 140, (light, grey.mean(), state)


def test_frames_are_cropped_not_squashed():
    img = np.zeros((480, 640), np.uint8)
    img[240 - 20:240 + 20, 320 - 20:320 + 20] = 255
    out = sensors.fit_frame(img, (576, 324))
    ys, xs = np.nonzero(out > 128)
    assert out.shape == (324, 576) and abs((xs.max() - xs.min()) - (ys.max() - ys.min())) <= 1
    q = sensors.FrameQueue()
    for i in range(10):
        q.put(i, None)
    assert q.dropped >= 6 and [q.get()[0], q.get()[0]][-1] >= 8


# ---- files -----------------------------------------------------------------------------------------

def test_a_power_cut_costs_only_the_tail():
    with tmp() as d:
        w = drive.DriveWriter(d, dict(camera=drive.nominal_camera((320, 180))))
        for i in range(20):
            w.add_frame(i * .1, drive.encode_jpeg(np.full((180, 320), i * 10, np.uint8)))
            w.add_obd(i * .1, 10 + i)
            w.add_imu(i * .1, (0, 0, 0), (0, 0, 9.8))
        w.close()
        assert len(list(drive.frames(d))) == 20
        # picture 18 half written, the last pictures missing, rows cut off, zeros where data should be
        rows = drive.read_csv(f"{d}/frames.csv")
        os.truncate(f"{d}/video.mjpeg", int(rows["offset"][17] + rows["bytes"][17] // 2))
        with open(f"{d}/obd.csv", "rb+") as f:
            f.seek(-2, 2)
            f.truncate()                    # the last row reads "1.900000,2" if taken at its word
        with open(f"{d}/imu.csv", "ab") as f:
            f.write(b"\0" * 500)
        frames = list(drive.frames(d))
        assert len(frames) == 17 and abs(frames[16][1].mean() - 160) < 2
        obd = drive.read_csv(f"{d}/obd.csv")
        assert len(obd["t"]) == 19 and obd["kmh"][-1] == 28
        assert len(drive.read_csv(f"{d}/imu.csv")["t"]) == 20


def test_drive_folders_are_numbered_and_camera_scales():
    with tmp() as d:
        a, b = drive.next_drive_dir(d), drive.next_drive_dir(d)
        assert a.endswith("drive_0001") and b.endswith("drive_0002")
    cam = dict(f=900.0, cx=575.5, cy=323.5, dist=[.1, 0, 0, 0, 0], size=[1152, 648], height=1.3)
    small = drive.scale_camera(cam, (576, 324))
    assert (small["f"], small["cx"], small["cy"], small["height"]) == (450.0, 287.5, 161.5, 1.3)
    try:
        drive.scale_camera(cam, (640, 480))
    except ValueError:
        pass
    else:
        raise AssertionError("another shape accepted")


# ---- map -------------------------------------------------------------------------------------------

def test_compact_map_gives_the_same_roads():
    ways = [
        dict(type="way", id=1, tags=dict(highway="motorway"), geometry=[(40.0, -105.0), (40.0101, -105.0)]),
        dict(type="way", id=2, tags=dict(highway="primary", oneway="-1", lanes="3"),
             geometry=[(40.001, -105.001), (40.001, -104.99), (40.0015, -104.98)]),
        dict(type="way", id=3, tags=dict(highway="service", lanes="2;3"), geometry=[(40.002, -105.0),
                                                                                    (40.0021, -105.0)]),
        dict(type="way", id=4, tags=dict(highway="tertiary", junction="roundabout", lanes="1.5"),
             geometry=[(40.003, -105.0), (40.0031, -105.0001), (40.003, -105.0002)]),
        dict(type="way", id=5, tags=dict(highway="residential"), geometry=[(40.2, -105.2), (40.2001, -105.2)]),
        dict(type="way", id=6, tags=dict(highway="motorway_link", oneway="no"),
             geometry=[(40.004, -105.0), (40.0041, -105.0)])]
    for w in ways:
        w["geometry"] = [dict(lat=a, lon=o) for a, o in w["geometry"]]
    loc = Local(40.0, -105.0)
    with tmp() as d:
        roadmap.save_compact(f"{d}/m.npz", roadmap.pack_ways(ways))
        m = roadmap.CompactMap(f"{d}/m.npz")
        want = roadmap.parse_overpass(dict(elements=ways), loc)
        got = m.points(loc)
        for x, y in zip(want, got):
            assert x.shape == y.shape and np.array_equal(x, y)
        near = m.points(loc, 40.0, -105.0, 2000)
        assert len(near[0]) < len(got[0]) and np.abs(near[0][:, 1]).max() < 2500
        r = roadmap.load(f"{d}/m.npz", loc, center=(40.0, -105.0), radius=2000)
        full = roadmap.RoadMap.from_overpass(dict(elements=ways), loc)
        pos, h = np.array([[0.0, 100.0], [3.0, 200.0]]), np.radians([90.0, 90.0])
        assert np.array_equal(r.loglik(pos, h), full.loglik(pos, h))
        try:
            m.points(loc, 45.0, -105.0, 500)
        except ValueError:
            pass
        else:
            raise AssertionError("empty window accepted")


def test_get_map_download_retries_and_joins_parts():
    import get_map
    asked, waits = [], []

    class Reply:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            import io
            return io.BytesIO(json.dumps(self.data).encode())

        def __exit__(self, *a):
            return False

    way = dict(type="way", id=7, tags=dict(highway="primary"), geometry=[dict(lat=40, lon=-105),
                                                                         dict(lat=40.01, lon=-105)])
    old = get_map.fetch, time.sleep
    assert len(list(get_map.chunks(40.0, -105.3, 40.3, -105.0))) == 4

    def opener(req, timeout):
        asked.append(req.data)
        if len(asked) == 1:
            raise TimeoutError("busy")
        return Reply(dict(elements=[way]))

    try:
        time.sleep = lambda s: waits.append(s)
        get_map.fetch = lambda box, server: old[0](box, server, opener=opener)
        ways = list(get_map.overpass_ways((40.0, -105.3, 40.3, -105.0)))
    finally:
        get_map.fetch, time.sleep = old
    assert len(ways) == 1 and len(asked) == 5 and 15 in waits, (len(ways), len(asked), waits)


# ---- reference track -------------------------------------------------------------------------------

def test_gps_track_is_lined_up_with_the_drive():
    import import_ref
    with tmp() as d:
        xs, ys = street_grid(f"{d}/map.json")
        T, la, lo, _ = synthetic_drive(f"{d}/drive", xs, ys)
        offset = -1_800_000_000.0 + 37.25
        write_gpx(f"{d}/phone.gpx", T, la, lo, offset)
        got, info = import_ref.import_ref(f"{d}/drive", f"{d}/phone.gpx")
        assert abs(got - offset) < .5, (got - offset, info)
        ref = drive.read_csv(f"{d}/drive/ref.csv")
        err = np.hypot((ref["lat"] - np.interp(ref["t"], T, la)) * 111e3,
                       (ref["lon"] - np.interp(ref["t"], T, lo)) * 85e3)
        assert np.median(err) < 5, np.median(err)
        # without an adapter the turns have to do
        os.remove(f"{d}/drive/obd.csv")
        got, info = import_ref.import_ref(f"{d}/drive", f"{d}/phone.gpx", dry_run=True)
        assert abs(got - offset) < 1.0, (got - offset, info)


def phone_drive(folder, xs, ys):
    """A synthetic drive as the iPhone app writes it: GPS once a second, ARKit measuring 4 % short."""
    T, la, lo, _ = synthetic_drive(folder, xs, ys)
    for name in ("obd.csv", "ref.csv"):         # the import tool makes these
        os.remove(f"{folder}/{name}")
    x, y = (lo - lo[0]) * 111_320 * math.cos(math.radians(la[0])), (la - la[0]) * 111_320
    frames = np.arange(T[0] + .05, T[-1], .1)
    with open(f"{folder}/frames.csv", "w") as f:
        f.write("t,offset,bytes\n" + "".join(f"{t:.6f},0,0\n" for t in frames))
    with open(f"{folder}/gps.csv", "w") as f:
        f.write("t,lat,lon,accuracy,speed,speed_accuracy,course,simulated\n")
        for t in np.arange(T[0], T[-1], 1.0):
            a, b = (np.hypot(np.interp(t + s, T, x) - np.interp(t - s, T, x),
                             np.interp(t + s, T, y) - np.interp(t - s, T, y)) / (2 * s) for s in (.1, .2))
            f.write(f"{t:.3f},{np.interp(t, T, la):.8f},{np.interp(t, T, lo):.8f},4.00,{(a + b) / 2:.3f},0.3,0,0\n")
    with open(f"{folder}/arkit.csv", "w") as f:
        f.write("t,x,y,z,qx,qy,qz,qw,state\n")
        for t in frames:
            state = 1 if 40 < t - T[0] < 45 else 2
            f.write(f"{t:.6f},{.96 * np.interp(t, T, x):.5f},0,{-.96 * np.interp(t, T, y):.5f},0,0,0,1,{state}\n")
    meta = json.load(open(f"{folder}/meta.json"))
    drive.write_json(f"{folder}/meta.json", {k: meta[k] for k in ("format", "camera", "video")})
    return meta["gyro_up"]


def test_phone_recording_is_prepared_for_replay():
    import import_phone
    with tmp() as d:
        xs, ys = street_grid(f"{d}/map.json")
        up = phone_drive(f"{d}/drive", xs, ys)
        for source in ("gps", "arkit"):
            r = import_phone.import_phone(f"{d}/drive", source)
            assert abs(r["arkit_ratio"][1] - .96) < .02 and r["parked"], r
            assert abs(r["frame_rate"] - 10) < .1 and .9 < r["arkit_tracking"] < 1, r
            meta = json.load(open(f"{d}/drive/meta.json"))
            assert np.allclose(meta["gyro_up"], up, atol=.01), meta
            assert np.allclose(meta["gyro_zero"], (.01, -.02, .03), atol=.002), meta
            assert meta["speed_source"] == source and "camera" in meta
            p, lines = navigate_cli("--map", f"{d}/map.json", "--replay", f"{d}/drive", "--camera", "none")
            assert p.returncode == 0, p.stderr
            assert float(p.stderr.split("median ")[1].split()[0]) < 15, p.stderr
        obd = drive.read_csv(f"{d}/drive/obd.csv")          # no speed while ARKit had lost track
        t0 = drive.read_csv(f"{d}/drive/frames.csv")["t"][0]
        assert not ((obd["t"] > t0 + 40.2) & (obd["t"] < t0 + 44.8)).any()
        import_phone.import_phone(f"{d}/drive", "none")
        assert not os.path.exists(f"{d}/drive/obd.csv")


def test_phone_recording_with_simulated_location_is_refused():
    import import_phone
    with tmp() as d:
        xs, ys = street_grid(f"{d}/map.json")
        phone_drive(f"{d}/drive", xs, ys)
        text = open(f"{d}/drive/gps.csv").read()
        with open(f"{d}/drive/gps.csv", "w") as f:
            f.write(text.replace(",0,0\n", ",0,1\n"))
        try:
            import_phone.import_phone(f"{d}/drive")
        except SystemExit as e:
            assert "simulated" in str(e)
        else:
            raise AssertionError("a simulated track was accepted")
        assert not os.path.exists(f"{d}/drive/ref.csv")


def write_live(src, dst, seconds, stop):
    """Writes the drive `src` to `dst` at the speed it was recorded, as the app does."""
    jpeg = cv2.imencode(".jpg", np.random.default_rng(0).integers(0, 255, (180, 320), np.uint8))[1].tobytes()
    os.makedirs(dst)
    rows = []
    out = {n: open(f"{dst}/{n}", "wb", buffering=0) for n in ("video.mjpeg", "frames.csv", "imu.csv", "gps.csv",
                                                              "arkit.csv", "compass.csv")
           if n == "video.mjpeg" or n == "frames.csv" or os.path.exists(f"{src}/{n}")}
    for n in list(out)[1:]:
        head, *lines = open(f"{src}/{n}").read().splitlines()
        out[n].write((head + "\n").encode())
        rows += [(float(l.split(",")[0]), n, l) for l in lines]
    rows.sort(key=lambda r: r[0])
    t0, begun, at = rows[0][0], time.monotonic(), 0
    meta = open(f"{src}/meta.json").read()
    for t, n, line in rows:
        if t - t0 > seconds or stop.is_set():
            break
        time.sleep(max(t - t0 - (time.monotonic() - begun), 0))
        if n == "frames.csv":
            out["video.mjpeg"].write(jpeg)
            line, at = f"{t:.6f},{at},{len(jpeg)}", at + len(jpeg)
            if meta:
                open(f"{dst}/meta.json", "w").write(meta)
                meta = None
        out[n].write((line + "\n").encode())
    for f in out.values():
        f.close()
    return begun - t0       # phone clock -> time.monotonic()


def test_phone_live_follows_a_new_drive():
    import import_phone
    with tmp() as d:
        xs, ys = street_grid(f"{d}/map.json")
        phone_drive(f"{d}/src", xs, ys)
        stop = threading.Event()
        write_live(f"{d}/src", f"{d}/phone/drive_0001", .3, stop)       # an old one, finished
        source = phone.PhoneSensors(files=phone.LocalFiles(f"{d}/phone"), log=lambda m: None)
        source.start()
        time.sleep(.5)
        assert not source.ready.is_set()
        offset = []
        writer = threading.Thread(target=lambda: offset.append(
            write_live(f"{d}/src", f"{d}/phone/drive_0002", 14, stop)))
        writer.start()
        try:
            assert source.wait_ready(stop)["camera"]["f"] == 280.0
            events = list(source.events(stop, lambda: offset and time.monotonic() - offset[0] > 114.5))
        finally:
            stop.set()
            source.stop()
        by = {k: [e for e in events if e[0] == k] for k in ("imu", "frame", "speed", "gps")}
        assert len(by["imu"]) > 1350 and len(by["gps"]) >= 13, {k: len(v) for k, v in by.items()}
        ft = np.array([e[1] for e in by["frame"]])                      # soon after the start, then no gaps
        assert ft[0] - offset[0] - 100 < 4 and ft[-1] - offset[0] > 113.5, (ft[0], ft[-1], offset)
        assert np.diff(ft).max() < .11 and source.frames.dropped == 0, np.diff(ft).max()
        assert by["frame"][0][2].shape == (180, 320)
        t = np.array([e[1] for e in by["imu"]])
        assert (np.diff(t) > 0).all()                                   # each reading once, in order
        shift = by["gps"][3][1] - 103.0 - offset[0]
        assert abs(shift) < .03, shift                                  # the clocks line up
        pose = drive.read_csv(f"{d}/src/arkit.csv")                     # same speed as the import tool finds
        at, av = import_phone.arkit_speed({k: v[pose["t"] < 113] for k, v in pose.items()})
        n = min(len(at), len(by["speed"]))
        assert n > 50 and [e[2] for e in by["speed"][:n]] == list(np.floor(av[:n] * 3.6 + 1e-6))


def test_heading_sources_in_order():
    import navigate
    for given, captured, course, compass, want in ((5, 3, 7, 8, 5), (None, 3, 7, 8, 3), (None, None, 7, 8, 7),
                                                   (None, None, None, 8, 8), (None, None, None, None, None)):
        o = navigate.parser().parse_args(["--start-gps"] + ([] if given is None else ["--heading", str(given)]))
        app = navigate.Navigate(o, {}, None, navigate.Logs(None), False, True, True, None, live_mode=True)
        app.captured, app.t_first = captured, 0.0
        app.feed(("gps", 1.0, LAT0, LON0, 5.0, 0.0 if course is None else 9.0, course or 0.0, True))
        assert app.first_fix is None                            # simulated
        app.feed(("gps", 1.0, LAT0, LON0, 5.0, 0.0 if course is None else 9.0, course or 0.0, False))
        app.feed(("compass", 1.0, 99.0, 0))                     # not calibrated
        if compass is not None:
            app.feed(("compass", 1.1, float(compass), 1))
        app.start_from_gps(20.0)
        assert app.start["compass"] == want, (want, app.start)


def test_navigate_live_from_the_phone():
    import urllib.error
    import urllib.request
    with tmp() as d:
        xs, ys = street_grid(f"{d}/map.json")
        phone_drive(f"{d}/src", xs, ys)
        with open(f"{d}/src/compass.csv", "w") as f:        # 8 degrees off, as a compass in a car may be
            f.write("t,heading,accuracy\n" + "".join(f"{100 + k / 2:.3f},8.0,{min(k, 2) - 1}\n" for k in range(16)))
        meta = json.load(open(f"{d}/src/meta.json"))
        drive.write_json(f"{d}/src/meta.json", dict(meta, heading=3.0, mono_start=100.0))
        os.makedirs(f"{d}/phone")
        stop = threading.Event()
        writer = threading.Thread(target=write_live, args=(f"{d}/src", f"{d}/phone/drive_0001", 27, stop))
        p = subprocess.Popen([PY, os.path.join(ROOT, "tools/navigate.py"), "--map", f"{d}/map.json", "--phone",
                              f"{d}/phone", "--start-gps", "--camera", "none", "--view", "--view-port", "18765"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            time.sleep(2)
            writer.start()
            time.sleep(23)

            def get(path, **headers):
                r = urllib.request.Request("http://127.0.0.1:18765" + path, headers=headers)
                return urllib.request.urlopen(r, timeout=5).read()
            state = json.loads(get("/state"))
            assert state["error"] is not None and state["error"] < 40 and state["kmh"] > 10, state
            assert len(json.loads(get("/roads"))) > 100 and get("/frame.jpg")[:2] == b"\xff\xd8"
            try:
                get("/state", Host="elsewhere.example")
                raise AssertionError("answered a foreign host name")
            except urllib.error.HTTPError as e:
                assert e.code == 403
            p.send_signal(signal.SIGINT)
            out, err = p.communicate(timeout=20)
        finally:
            stop.set()
            p.kill()
            writer.join()
        assert p.returncode == 0 and "start position from the phone" in err and "heading 3 captured in the app" in err, err
        assert float(err.split("median ")[1].split()[0]) < 25, err
        assert len(out.splitlines()) > 10, out


# ---- calibration -----------------------------------------------------------------------------------

def test_camera_calibration_recovers_known_values():
    import calibrate
    size, f, cx, cy, dist = calibrate.SELFTEST["Camera Module 3 (66 deg)"]
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    with tmp() as d:
        cv2.setNumThreads(2)
        for i, img in enumerate(calibrate.synthetic_views(K, np.array(dist, float), size, 24, seed=4)):
            cv2.imwrite(f"{d}/view{i:02d}.png", img)
        with open(f"{d}/camera.json", "w") as fh:
            json.dump(dict(gyro_up=[0, 0, 1], camera=dict(height=1.3)), fh)
        cam = calibrate.calibrate_camera([f"{d}/view{i:02d}.png" for i in range(24)], f"{d}/camera.json")
        saved = json.load(open(f"{d}/camera.json"))
        assert saved["gyro_up"] == [0, 0, 1] and saved["camera"]["height"] == 1.3 and saved["camera"]["size"] == [576, 324]
        assert abs(cam["f"] / f - 1) < .01 and abs(cam["cx"] - cx) < 4 and abs(cam["cy"] - cy) < 4, cam
        assert calibrate.model_error(K, np.array(dist, float), cam)[0] < 1.5
        assert calibrate.make_board(f"{d}/board.pdf") == 300 and os.path.getsize(f"{d}/board.pdf") > 1000


def test_gyro_calibration_from_a_parked_recording():
    import calibrate
    with tmp() as d:
        xs, ys = street_grid(f"{d}/map.json")
        synthetic_drive(f"{d}/drive", xs, ys, seconds=30, parked=10, gyro_zero=(.02, -.01, .05))
        r = calibrate.calibrate_gyro(f"{d}/drive", f"{d}/camera.json")
        assert np.allclose(r["gyro_zero"], (.02, -.01, .05), atol=.001), r
        up = np.array([.05, -.03, -.998])
        assert np.dot(r["gyro_up"], up / np.linalg.norm(up)) > .9999


# ---- navigate and record ---------------------------------------------------------------------------

def navigate_cli(*args, timeout=300):
    p = subprocess.run([PY, os.path.join(ROOT, "tools/navigate.py"), *args], capture_output=True, text=True,
                       timeout=timeout)
    lines = [l for l in p.stdout.splitlines() if l]
    for l in lines:                             # nothing but positions on standard output
        lat, lon = (float(x) for x in l.split(","))
        assert abs(lat - LAT0) < .1 and abs(lon - LON0) < .1
    return p, lines


def test_navigate_replay_without_a_camera():
    with tmp() as d:
        xs, ys = street_grid(f"{d}/map.json")
        synthetic_drive(f"{d}/drive", xs, ys)
        p, lines = navigate_cli("--map", f"{d}/map.json", "--replay", f"{d}/drive", "--camera", "none",
                                "--state", f"{d}/state.json", "--log-dir", f"{d}/log")
        assert p.returncode == 0, p.stderr
        med = float(p.stderr.split("median ")[1].split()[0])
        assert med < 15 and "parked gyro zero" in p.stderr, p.stderr
        assert len(lines) > 60
        state = json.load(open(f"{d}/state.json"))
        rows = open(f"{d}/log/run_0001.csv").read().splitlines()
        assert rows[0].startswith("t,lat,lon") and len(rows) > 500
        assert abs(state["lat"] - float(rows[-1].split(",")[1])) < .002
        # the saved position is where the next run starts
        import navigate
        o = navigate.parser().parse_args(["--state", f"{d}/state.json"])
        s = navigate.first_start(o)
        assert s["lat"] == state["lat"] and s["compass"] == state["compass"] and s["p0"] >= 10
        # --set-start moves it and keeps what was learned about the car
        drive.write_json(f"{d}/state.json", dict(state, speed_factor=.97))
        subprocess.run([PY, os.path.join(ROOT, "tools/navigate.py"), "--state", f"{d}/state.json", "--set-start",
                        "40.001", "-105.002", "270"], check=True, capture_output=True)
        s = navigate.first_start(o)
        assert (s["lat"], s["compass"], s["speed_factor"]) == (40.001, 270.0, .97), s


def test_navigate_degrades_without_sensors_and_with_unknown_heading():
    with tmp() as d:
        xs, ys = street_grid(f"{d}/map.json")
        T, la, lo, _ = synthetic_drive(f"{d}/drive", xs, ys)
        p, _ = navigate_cli("--map", f"{d}/map.json", "--replay", f"{d}/drive", "--camera", "none", "--obd", "none")
        assert p.returncode != 0 and "both an OBD speed and a gyro" in p.stderr
        p, _ = navigate_cli("--map", f"{d}/map.json", "--replay", f"{d}/drive", "--camera", "none",
                            "--start", f"{la[0]:.6f}", f"{lo[0]:.6f}")
        assert p.returncode == 0 and "heading unknown" in p.stderr, p.stderr
        assert float(p.stderr.split("median ")[1].split()[0]) < 40, p.stderr


def test_set_start_while_running_moves_the_position():
    import navigate
    with tmp() as d:
        xs, ys = street_grid(f"{d}/map.json")
        synthetic_drive(f"{d}/drive", xs, ys, seconds=40)
        o = navigate.parser().parse_args(["--map", f"{d}/map.json", "--state", f"{d}/state.json",
                                          "--camera", "none"])
        meta = json.load(open(f"{d}/drive/meta.json"))
        rd, wr = os.pipe()
        out = navigate.Output(wr)
        app = navigate.Navigate(o, meta, out, navigate.Logs(None), False, True, True,
                                navigate.first_start(o, meta), live_mode=True)
        moved = False
        for ev in navigate.replay_events(f"{d}/drive", False, True, True):
            app.feed(ev)
            if not moved and ev[1] > 125 and app.est is not None:
                loc = Local(LAT0, LON0)
                la, lo = loc.latlon(xs[2], ys[2])
                subprocess.run([PY, os.path.join(ROOT, "tools/navigate.py"), "--state", f"{d}/state.json",
                                "--set-start", f"{la:.6f}", f"{lo:.6f}", "90"], check=True, capture_output=True)
                moved = ev[1]
            if moved and ev[1] > moved + 3.5:
                break
        assert moved and not os.path.exists(f"{d}/state.json.start")
        x, y = Local(LAT0, LON0).xy([app.est.lat], [app.est.lon])[0]
        assert math.hypot(x - xs[2], y - ys[2]) < 60, (x - xs[2], y - ys[2])
        os.close(rd)
        os.close(wr)


def test_map_window_follows_the_car():
    import navigate
    with tmp() as d:
        ways = [dict(type="way", id=i, tags=dict(highway="primary"),
                     geometry=[dict(lat=round(40 + .01 * i, 7), lon=-105.0),
                               dict(lat=round(40 + .01 * (i + 1), 7), lon=-105.0)]) for i in range(12)]
        roadmap.save_compact(f"{d}/m.npz", roadmap.pack_ways(ways))
        loc = Local(40.0, -105.0)
        roads = navigate.Roads(f"{d}/m.npz", loc, (40.0, -105.0), 3.0, print, background=False)
        nav = types.SimpleNamespace(map=roads.map, filter=types.SimpleNamespace(filters=[types.SimpleNamespace(M=None)]))
        nav.set_map = lambda m: live.Navigator.set_map(nav, m)
        nav.filter.set_map = lambda m: pf.FilterBank.set_map(nav.filter, m)
        assert roads.covers(40.0, -105.0) and not roads.covers(40.05, -105.0)
        first = roads.map.P[:, 1].max()
        for k in range(1, 10):                  # drive 10 km north
            roads.update(40.0 + .01 * k, -105.0, nav)
        assert roads.map.P[:, 1].max() > first + 5000 and nav.map is roads.map and nav.filter.filters[0].M is roads.map
        assert roads.map.P[:, 1].min() > 1000   # and the start has been let go


def test_output_drops_lines_rather_than_block():
    import navigate
    rd, wr = os.pipe()
    out = navigate.Output(wr)
    start = time.monotonic()
    for _ in range(20000):
        out.line(40.0, -105.0)
    assert time.monotonic() - start < 5 and out.dropped > 0
    os.close(rd)
    os.close(wr)


def test_record_with_stand_ins_and_survive_a_kill():
    with tmp() as d:
        xs, ys = street_grid(f"{d}/map.json")
        synthetic_drive(f"{d}/src", xs, ys, seconds=60, with_video=True)
        p = subprocess.Popen([PY, os.path.join(ROOT, "tools/record.py"), f"{d}/out", "--fake", f"{d}/src",
                              "--report", "2"], stderr=subprocess.PIPE, text=True)
        time.sleep(9)
        p.send_signal(signal.SIGKILL)           # as abrupt as software gets to a power cut
        err = p.communicate()[1]
        folder = f"{d}/out/drive_0001"
        frames = list(drive.frames(folder))
        obd, imu = drive.read_csv(f"{folder}/obd.csv"), drive.read_csv(f"{folder}/imu.csv")
        meta = json.load(open(f"{folder}/meta.json"))
        span = frames[-1][0] - frames[0][0]
        assert 5 < span < 10, (span, err)
        assert len(frames) / span > 9 and len(obd["t"]) / span > 8 and len(imu["t"]) / span > 60, err
        assert meta["camera"]["size"] == [320, 180] and "gyro_zero" in meta and "parked reading" in err, err
        assert np.allclose(meta["gyro_zero"], (.01, -.02, .03), atol=.002), meta["gyro_zero"]


if __name__ == "__main__":
    wanted = sys.argv[1:]
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (not wanted or any(w in name for w in wanted)):
            start = time.monotonic()
            try:
                fn()
            except Exception:
                import traceback
                failed += 1
                print(f"FAIL {name}")
                traceback.print_exc()
            else:
                print(f"ok   {name}  ({time.monotonic() - start:.1f} s)", flush=True)
    print("all passed" if not failed else f"{failed} FAILED")
    sys.exit(1 if failed else 0)
