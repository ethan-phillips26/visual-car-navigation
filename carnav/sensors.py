"""Sensors in the car: speed (OBD-II adapter), turn rate (gyro board on I2C) and camera.

Every time stamp is time.monotonic() seconds, so the three line up. The Pi has no real-time clock,
so wall-clock time is not used for anything here.

Hardware libraries (pyserial, smbus2, picamera2) are imported only where a real device is opened.
Each sensor has a stand-in (FakeELM327, FakeI2C, FileCamera) that the real driver code runs against.

NOTHING HERE HAS RUN AGAINST REAL HARDWARE. Adapter commands follow the ELM327 command list, gyro
registers follow the LSM6DSOX / MPU-6050 register maps (LSM6DSOX checked against the Linux driver
st_lsm6dsx), camera calls follow picamera2 0.3.39.
"""
import copy
import glob
import math
import os
import queue
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

from . import drive

G = 9.80665


def log_stderr(msg):
    print(msg, file=sys.stderr, flush=True)


# =====================================================================================================
# OBD-II speed over an ELM327 or STN adapter
# =====================================================================================================

class OBDError(Exception):
    pass


class CarSilent(OBDError):
    """The adapter answers but the car does not (usually ignition off)."""


class ELM327:
    """One adapter on an open serial link (pyserial's Serial, or a stand-in with the same methods)."""

    def __init__(self, link, clock=time.monotonic):
        self.link, self.clock = link, clock
        self.suffix = "1"       # "return after one reply": faster, but old clones reject it

    def command(self, text, limit=1.0):
        """Send one line, return the reply up to the '>' prompt."""
        self.link.reset_input_buffer()
        self.link.write(text.encode("ascii") + b"\r")
        buf, end = b"", self.clock() + limit
        while b">" not in buf:
            if self.clock() > end:
                raise TimeoutError(f"adapter did not answer {text!r}")
            buf += self.link.read(self.link.in_waiting or 1)
        reply = buf.split(b">")[0].replace(b"\0", b"").decode("ascii", "replace")
        return reply.replace("\n", "\r").strip()

    def init(self):
        """Reset and configure. Returns the protocol number the adapter settled on."""
        banner = self.command("ATZ", 3.0)
        if "ELM" not in banner.upper() and "STN" not in banner.upper():
            raise OBDError(f"not an ELM327-type adapter: {banner!r}")
        for c in ("ATE0", "ATL0", "ATS0", "ATH0", "ATAT1", "ATSP0"):
            r = self.command(c)
            if "OK" not in r:
                raise OBDError(f"{c} answered {r!r}")
        r = self.command("0100", 12.0)      # first request runs the protocol search
        if "4100" not in r.replace(" ", ""):
            raise CarSilent(f"no answer from the car ({r!r}); is the ignition on?")
        proto = self.command("ATDPN").strip()
        if proto.lstrip("A") == "6":        # CAN 11 bit 500 k: ask the engine computer only
            self.command("ATSH7E0")
            if self.speed()[0] is None:     # not on this car: back to asking everyone
                self.command("ATSH7DF")
        return proto

    def speed(self):
        """(km/h or None, time.monotonic() at the middle of the exchange)."""
        t0 = self.clock()
        r = self.command("010D" + self.suffix)
        t = (t0 + self.clock()) / 2
        if self.suffix and r.endswith("?"):
            self.suffix = ""
            return self.speed()
        for line in r.split("\r"):
            line = line.replace(" ", "").upper()
            if line.startswith("410D") and len(line) >= 6:
                try:
                    return int(line[4:6], 16), t
                except ValueError:
                    pass
        return None, t          # NO DATA, STOPPED, CAN ERROR, SEARCHING...

    def close(self):
        self.link.close()


def serial_ports():
    """Stable names first: ttyUSB numbers change between boots."""
    return (sorted(glob.glob("/dev/serial/by-id/*"))
            or sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*")))


def open_serial(port, baud):
    import serial
    return serial.Serial(port, baud, timeout=.05, write_timeout=1.0)


def connect_obd(port="auto", bauds=(115200, 38400), open_link=open_serial):
    """Find and initialise the adapter. Returns (ELM327, port, baud).

    OBDLink adapters talk at 115200 baud, many cheap ELM327 clones at 38400.
    """
    ports = serial_ports() if port in (None, "auto") else [port]
    if not ports:
        raise OBDError("no USB serial adapter found")
    errors = []
    for p in ports:
        for baud in bauds:
            link = None
            try:
                link = open_link(p, baud)
                elm = ELM327(link)
                elm.init()
                return elm, p, baud
            except CarSilent:
                link.close()
                raise
            except (OSError, OBDError) as e:     # TimeoutError and SerialException are OSErrors
                errors.append(f"{p} at {baud}: {e}")
                if link is not None:
                    link.close()
    raise OBDError("; ".join(errors))


# =====================================================================================================
# Gyro and accelerometer on I2C
# =====================================================================================================

class IMUError(Exception):
    pass


class _Board:
    def __init__(self, bus, address):
        self.bus, self.address = bus, address

    def _write(self, reg, value):
        self.bus.write_byte_data(self.address, reg, value)

    def _read(self, reg):
        return self.bus.read_byte_data(self.address, reg)


class LSM6DSOX(_Board):
    """ST LSM6DSOX (Adafruit 4438: address 0x6A). 104 Hz, +/-250 deg/s, +/-2 g."""
    name = "lsm6dsox"
    addresses = (0x6A, 0x6B)
    who_reg, who_ids = 0x0F, (0x6C,)
    CTRL1_XL, CTRL2_G, CTRL3_C, STATUS, OUTX_L_G = 0x10, 0x11, 0x12, 0x1E, 0x22
    gyro_lsb = math.radians(8.75e-3)    # 8.75 mdps per count at +/-250 deg/s
    accel_lsb = 0.061e-3 * G            # 0.061 mg per count at +/-2 g

    def configure(self):
        self._write(self.CTRL3_C, 0x01)             # software reset; the bit clears itself
        end = time.monotonic() + .5
        while self._read(self.CTRL3_C) & 0x01:
            if time.monotonic() > end:
                raise IMUError("LSM6DSOX does not finish its reset")
            time.sleep(.005)
        self._write(self.CTRL3_C, 0x44)             # block data update, address auto-increment
        self._write(self.CTRL1_XL, 0x40)            # accelerometer 104 Hz, +/-2 g
        self._write(self.CTRL2_G, 0x40)             # gyro 104 Hz, +/-250 deg/s
        time.sleep(.1)                              # gyro start-up

    def read(self):
        """(gyro rad/s, accel m/s^2) in the sensor's axes, or None if there is no new sample."""
        if not self._read(self.STATUS) & 0x02:      # GDA: gyro data available
            return None
        b = bytes(self.bus.read_i2c_block_data(self.address, self.OUTX_L_G, 12))
        v = struct.unpack("<6h", b)                 # little endian: gyro x y z, accel x y z
        return tuple(x * self.gyro_lsb for x in v[:3]), tuple(x * self.accel_lsb for x in v[3:])


class MPU6050(_Board):
    """InvenSense MPU-6050 (GY-521 boards: address 0x68). 100 Hz, +/-250 deg/s, +/-2 g."""
    name = "mpu6050"
    addresses = (0x68, 0x69)
    who_reg, who_ids = 0x75, (0x68,)
    SMPLRT_DIV, CONFIG, GYRO_CONFIG, ACCEL_CONFIG = 0x19, 0x1A, 0x1B, 0x1C
    INT_ENABLE, INT_STATUS, ACCEL_XOUT_H, PWR_MGMT_1 = 0x38, 0x3A, 0x3B, 0x6B
    gyro_lsb = math.radians(1 / 131.0)  # 131 counts per deg/s at +/-250 deg/s
    accel_lsb = G / 16384.0             # 16384 counts per g at +/-2 g

    def configure(self):
        self._write(self.PWR_MGMT_1, 0x80)          # device reset
        time.sleep(.1)
        self._write(self.PWR_MGMT_1, 0x01)          # wake up, clock from the X gyro
        time.sleep(.05)
        self._write(self.CONFIG, 0x03)              # low-pass about 44 Hz, 1 kHz internal rate
        self._write(self.SMPLRT_DIV, 9)             # 1 kHz / (1 + 9) = 100 Hz
        self._write(self.GYRO_CONFIG, 0x00)         # +/-250 deg/s
        self._write(self.ACCEL_CONFIG, 0x00)        # +/-2 g
        self._write(self.INT_ENABLE, 0x01)          # data-ready, so INT_STATUS reports it
        time.sleep(.1)

    def read(self):
        if not self._read(self.INT_STATUS) & 0x01:
            return None
        b = bytes(self.bus.read_i2c_block_data(self.address, self.ACCEL_XOUT_H, 14))
        v = struct.unpack(">7h", b)                 # big endian: accel, temperature, gyro
        return tuple(x * self.gyro_lsb for x in v[4:]), tuple(x * self.accel_lsb for x in v[:3])


IMU_CHIPS = (LSM6DSOX, MPU6050)


def open_imu(kind="auto", bus=None, bus_number=1):
    """Find a supported gyro board on the I2C bus and configure it."""
    if bus is None:
        from smbus2 import SMBus
        bus = SMBus(bus_number)
        try:
            return open_imu(kind, bus, bus_number)
        except Exception:
            bus.close()         # this is retried every few seconds while the board is missing
            raise
    for chip in IMU_CHIPS:
        if kind not in ("auto", chip.name):
            continue
        for address in chip.addresses:
            try:
                who = bus.read_byte_data(address, chip.who_reg)
            except OSError:
                continue
            if who in chip.who_ids:
                dev = chip(bus, address)
                dev.configure()
                return dev
    raise IMUError(f"no gyro board found on I2C bus {bus_number} (i2cdetect -y {bus_number} shows what is there)")


# ---- is the car standing still? -----------------------------------------------------------------------
QUIET_GYRO = math.radians(.3)   # rad/s: per-axis scatter of a parked car's gyro, engine running
QUIET_ACCEL = .4                # m/s^2
PARKED_SECONDS = 3.0


def parked_reading(imu, speeds, have_speed):
    """If the last PARKED_SECONDS show a standing car: (mean gyro, mean accel), else None.

    imu: [(t, gyro, accel)], speeds: [(t, kmh)].
    """
    if not imu or imu[-1][0] - imu[0][0] < PARKED_SECONDS:
        return None
    t1 = imu[-1][0]
    w = [(g, a) for t, g, a in imu if t > t1 - PARKED_SECONDS]
    if len(w) < 30:
        return None
    if any(v > 0 for t, v in speeds if t > t1 - PARKED_SECONDS - 1):
        return None
    g, a = np.array([x[0] for x in w]), np.array([x[1] for x in w])
    if g.std(0).max() > QUIET_GYRO or a.std(0).max() > QUIET_ACCEL or not 9.0 < np.linalg.norm(a.mean(0)) < 10.6:
        return None
    if not have_speed and np.linalg.norm(g.mean(0)) > math.radians(5):     # without a speed, a steady turn looks quiet
        return None
    return g.mean(0), a.mean(0)


# =====================================================================================================
# Camera
# =====================================================================================================

class CameraError(Exception):
    pass


class EndOfStream(Exception):
    """A stand-in camera ran out of recording."""


def monotonic_stamp(seconds, clock=time.monotonic):
    """A driver's frame time if it is on the monotonic clock, else the time of arrival."""
    now = clock()
    if seconds and -.05 <= now - seconds < 1.0:
        return seconds
    return now


def limit_exposure(tuning, max_us):
    """Copy of a libcamera tuning file whose "short" exposure mode never exposes longer than max_us.

    The stock short mode goes to 20 and then 66 ms, which smears the road at night. Returns None if
    the file has no exposure modes where expected.
    """
    shutter = [min(100, max_us), min(2000, max_us), min(5000, max_us), max_us, max_us]
    table = dict(shutter=shutter, gain=[1.0, 2.0, 4.0, 8.0, 16.0])
    out = copy.deepcopy(tuning)
    found = []

    def walk(x):
        if isinstance(x, dict):
            modes = x.get("exposure_modes")
            if isinstance(modes, dict):
                modes["short"] = copy.deepcopy(table)
                found.append(1)
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(out)
    return out if found else None


class PiCamera:
    """A Raspberry Pi camera module through picamera2. Delivers grey frames of `size`."""

    def __init__(self, size=(576, 324), fps=10.0, max_exposure_us=8333, lens_position=0.0, tuning_dir=None,
                 library=None, controls=None, log=log_stderr):
        if library is None:
            from picamera2 import Picamera2 as library
        if controls is None:
            from libcamera import controls
        info = library.global_camera_info()
        if not info:
            raise CameraError("no Pi camera module detected")
        model = info[0].get("Model", "")
        tuning = None
        try:
            tuning = limit_exposure(library.load_tuning_file(f"{model}.json", dir=tuning_dir), max_exposure_us)
        except (RuntimeError, OSError, ValueError) as e:
            log(f"camera: tuning file for {model!r} not loaded ({e})")
        if tuning is None:
            log("camera: exposure time is NOT limited; night pictures may be smeared")
        self.cam = library(tuning=tuning) if tuning else library()
        try:
            self._start(size, fps, model, lens_position, controls)
        except Exception:
            getattr(self.cam, "close", lambda: None)()      # or the next try finds it busy
            raise
        self.size = tuple(size)
        self.info = f"Pi camera {model} {size[0]}x{size[1]} at {fps:g} fps, exposure up to {max_exposure_us} us"

    def _start(self, size, fps, model, lens_position, controls):
        period = int(round(1e6 / fps))
        config = dict(main={"size": tuple(size), "format": "YUV420"},
                      controls={"FrameDurationLimits": (period, period)}, buffer_count=6)
        if model.startswith("imx708"):      # Camera Module 3: the binned full-width mode, not the crop
            config["sensor"] = {"output_size": (2304, 1296), "bit_depth": 10}
        self.cam.configure(self.cam.create_video_configuration(**config))
        settings = {"AeExposureMode": controls.AeExposureModeEnum.Short}
        if "AfMode" in self.cam.camera_controls:        # lock the focus at infinity
            settings.update(AfMode=controls.AfModeEnum.Manual, LensPosition=float(lens_position))
        self.cam.set_controls(settings)
        self.cam.start()

    def read(self):
        request = self.cam.capture_request()
        try:
            w, h = self.size
            grey = request.make_array("main")[:h, :w].copy()   # the Y plane comes first in YUV420
            meta = request.get_metadata()
        finally:
            request.release()
        ts = meta.get("SensorTimestamp")
        return monotonic_stamp(ts / 1e9 if ts else None), grey

    def close(self):
        self.cam.stop()
        self.cam.close()


def fit_frame(img, size):
    """Crop to the wanted shape (centred), then resize. Grey output."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if size is None:
        return img
    w, h = size
    H, W = img.shape
    if W * h > H * w + h:           # too wide
        cut = int(round(H * w / h))
        img = img[:, (W - cut) // 2:(W - cut) // 2 + cut]
    elif H * w > W * h + w:         # too tall
        cut = int(round(W * h / w))
        img = img[(H - cut) // 2:(H - cut) // 2 + cut]
    if img.shape == (h, w):
        return img
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


class SoftAE:
    """Automatic exposure with a ceiling, for USB cameras: exposure up to the cap, then gain.

    Units are whatever the camera's controls use. Gain's effect on brightness is assumed to be
    about 8x over its range (the real curve is unknown; the loop only needs the direction).
    """

    def __init__(self, apply, exposure_range, gain_range, target=100.0, every=3):
        self.apply, self.target, self.every = apply, target, every
        self.e_lo, self.e_hi = exposure_range
        self.g_lo, self.g_hi = gain_range
        self.exposure, self.gain = self.e_hi, self.g_lo
        self.n = 0
        apply(int(self.exposure), int(self.gain))

    def update(self, grey):
        self.n += 1
        if self.n % self.every:     # give the last change time to show
            return
        ratio = self.target / max(float(grey[::4, ::4].mean()), 1.0)
        if .85 < ratio < 1.18:
            return
        ratio = min(max(ratio, .6), 1.6)
        span = max(self.g_hi - self.g_lo, 1)
        total = self.exposure * (1 + 7 * (self.gain - self.g_lo) / span) * ratio
        exposure = min(max(total, self.e_lo), self.e_hi)
        gain = min(max(self.g_lo + (total / exposure - 1) / 7 * span, self.g_lo), self.g_hi)
        if (int(exposure), int(gain)) != (int(self.exposure), int(self.gain)):
            self.apply(int(exposure), int(gain))
        self.exposure, self.gain = exposure, gain


def parse_controls(text):
    """`v4l2-ctl --list-ctrls` -> {name: (min, max, value)}."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\w+)\s+0x[0-9a-f]+\s+\(\w+\)\s*:(.*)", line)
        if not m:
            continue
        nums = dict(re.findall(r"(\w+)=(-?\d+)", m.group(2)))
        out[m.group(1)] = (int(nums.get("min", 0)), int(nums.get("max", 1)), int(nums.get("value", 0)))
    return out


class UsbCamera:
    """A USB (UVC) camera through OpenCV's V4L2 backend. Delivers grey frames of `size`."""

    def __init__(self, device="auto", size=(576, 324), fps=10.0, max_exposure_us=8333, capture_size=(1280, 720),
                 capture=None, run=subprocess.run, log=log_stderr):
        if device in (None, "auto"):
            found = sorted(glob.glob("/dev/v4l/by-id/*-video-index0"))
            device = found[0] if found else 0
        self.device, self.size, self.log, self.run = device, size, log, run
        self.cap = capture or cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise CameraError(f"cannot open camera {device}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, capture_size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, capture_size[1])
        self.cap.set(cv2.CAP_PROP_FPS, 30)          # read fast, keep what is needed
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ae = self._set_controls(max_exposure_us)
        self.info = f"USB camera {device}, frames {size[0]}x{size[1]}"

    def _ctl(self, *args):
        dev = f"/dev/video{self.device}" if isinstance(self.device, int) else self.device
        return self.run(["v4l2-ctl", "-d", dev, *args], capture_output=True, text=True, timeout=5)

    def _set(self, controls, value, *names):
        """Set the first of `names` that the camera has (names changed between kernel versions)."""
        for n in names:
            if n in controls:
                r = self._ctl("-c", f"{n}={value}")
                if r.returncode:
                    self.log(f"camera: could not set {n}={value}: {r.stderr.strip()}")
                return n
        return None

    def _set_controls(self, max_exposure_us):
        if self.run is subprocess.run and not shutil.which("v4l2-ctl"):
            self.log("camera: v4l2-ctl missing (apt install v4l-utils); focus and exposure left automatic")
            return None
        c = parse_controls(self._ctl("--list-ctrls").stdout)
        self._set(c, 0, "focus_automatic_continuous", "focus_auto")
        self._set(c, 0, "focus_absolute")                           # infinity on most UVC cameras
        self._set(c, 2, "power_line_frequency")                     # 60 Hz
        self._set(c, 0, "exposure_dynamic_framerate", "exposure_auto_priority")
        exp = next((n for n in ("exposure_time_absolute", "exposure_absolute") if n in c), None)
        if exp is None or "gain" not in c or not self._set(c, 1, "auto_exposure", "exposure_auto"):
            self.log("camera: no manual exposure and gain; exposure left automatic (night may smear)")
            return None
        cap = max(int(max_exposure_us / 100), c[exp][0])            # V4L2 counts in 100 us

        def apply(exposure, gain):
            self._ctl("-c", f"{exp}={exposure},gain={gain}")

        return SoftAE(apply, (max(c[exp][0], 1), min(cap, c[exp][1])), c["gain"][:2])

    def read(self):
        ok, img = self.cap.read()
        if not ok:
            raise CameraError("camera stopped delivering frames")
        t = monotonic_stamp(self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
        grey = fit_frame(img, self.size)
        if self.ae:
            self.ae.update(grey)
        return t, grey

    def close(self):
        self.cap.release()


class ReplayClock:
    """Maps the time stamps of a recording onto time.monotonic(), starting now."""

    def __init__(self, t0, lead=0.0):
        self.t0, self.mono0 = float(t0), time.monotonic() + lead

    def mono(self, t):
        return self.mono0 + (t - self.t0)

    def source_now(self):
        return self.t0 + (time.monotonic() - self.mono0)

    def wait(self, t):
        delay = self.mono(t) - time.monotonic()
        if delay > 0:
            time.sleep(delay)


class FileCamera:
    """A drive folder or a video file played as if it were a camera, in real time."""

    def __init__(self, path, size=None, clock=None):
        if os.path.isdir(path):
            self.frames = drive.frames(path)
        else:
            self.frames = self._file(path)
        self.size, self.clock = size, clock
        self.info = f"recording {path}"

    @staticmethod
    def _file(path):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise CameraError(f"cannot open {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                return
            yield i / fps, img
            i += 1

    def read(self):
        item = next(self.frames, None)
        if item is None:
            raise EndOfStream
        t, img = item
        if self.clock is None:
            self.clock = ReplayClock(t)
        self.clock.wait(t)
        return self.clock.mono(t), fit_frame(img, self.size)

    def close(self):
        pass


def open_camera(spec="auto", size=(576, 324), fps=10.0, max_exposure_us=8333, clock=None, log=log_stderr):
    """spec: auto, picamera, usb, usb:/dev/..., or file:PATH (a recording standing in for a camera)."""
    if spec.startswith("file:"):
        return FileCamera(spec[5:], size, clock)
    if spec == "picamera":
        return PiCamera(size, fps, max_exposure_us, log=log)
    if spec == "usb" or spec.startswith("usb:"):
        return UsbCamera(spec[4:] or "auto", size, fps, max_exposure_us, log=log)
    if spec != "auto":
        raise CameraError(f"unknown camera {spec!r}")
    try:
        return PiCamera(size, fps, max_exposure_us, log=log)
    except (ImportError, CameraError) as e:
        log(f"camera: no Pi camera module ({e}); trying USB")
    return UsbCamera("auto", size, fps, max_exposure_us, log=log)


# =====================================================================================================
# Reader threads: open a device, read it forever, reopen it after errors
# =====================================================================================================

class SensorThread(threading.Thread):
    def __init__(self, name, log=log_stderr):
        super().__init__(name=name, daemon=True)
        self.log = log
        self.halt = threading.Event()
        self.count = self.errors = 0
        self.connected = False
        self.finished = False           # a stand-in ran out of data
        self._said = (None, 0.0)

    def say(self, msg):
        """Log, without repeating the same message more than twice a minute."""
        last, when = self._said
        if msg != last or time.monotonic() - when > 30:
            self.log(f"{self.name}: {msg}")
            self._said = (msg, time.monotonic())

    def run(self):
        wait = .5
        while not self.halt.is_set():
            before = self.count
            try:
                self.serve()
            except EndOfStream:
                break
            except Exception as e:      # whatever went wrong: report, wait, open the device again
                self.errors += 1
                self.say(f"{type(e).__name__}: {e}")
            self.connected = False
            wait = .5 if self.count > before else min(wait * 2, 10)
            self.halt.wait(wait)
        self.connected = False
        self.finished = True

    def stop(self):
        self.halt.set()


class OBDThread(SensorThread):
    """Calls sink(t, kmh) for every reading."""

    def __init__(self, sink, port="auto", hz=10.0, connect=None, log=log_stderr):
        super().__init__("obd", log)
        self.sink, self.hz = sink, hz
        self.connect = connect or (lambda: connect_obd(port))

    def serve(self):
        elm, port, baud = self.connect()
        try:
            self.say(f"connected ({port}, {baud} baud)")
            self.connected = True
            fails = 0
            while not self.halt.is_set():
                start = time.monotonic()
                kmh, t = elm.speed()
                if kmh is None:
                    fails += 1
                    if fails >= 5:
                        raise CarSilent("the car stopped answering")
                else:
                    fails = 0
                    self.count += 1
                    self.sink(t, kmh)
                self.halt.wait(max(1 / self.hz - (time.monotonic() - start), 0))
        finally:
            elm.close()


class IMUThread(SensorThread):
    """Calls sink(t, gyro, accel) for every sample."""

    def __init__(self, sink, kind="auto", opener=None, log=log_stderr):
        super().__init__("imu", log)
        self.sink = sink
        self.opener = opener or (lambda: open_imu(kind))
        self.chip = None

    def serve(self):
        dev = self.opener()
        try:
            self._read(dev)
        finally:
            getattr(dev.bus, "close", lambda: None)()

    def _read(self, dev):
        self.chip = dev.name
        self.say(f"{dev.name} at 0x{dev.address:02x}")
        self.connected = True
        last = time.monotonic()
        while not self.halt.is_set():
            sample = dev.read()
            now = time.monotonic()
            if sample is None:
                if now - last > 1.0:        # for example after a brown-out reset it
                    raise IMUError("no new samples")
                self.halt.wait(.003)
                continue
            last = now
            self.count += 1
            self.sink(now, *sample)


class CameraThread(SensorThread):
    """Calls sink(t, grey) at about `fps` frames a second, however fast the camera delivers."""

    def __init__(self, sink, opener, fps=10.0, log=log_stderr):
        super().__init__("camera", log)
        self.sink, self.opener, self.fps = sink, opener, fps
        self.last = None

    def serve(self):
        cam = self.opener()
        try:
            self.say(cam.info)
            self.connected = True
            while not self.halt.is_set():
                t, grey = cam.read()
                if self.last is not None and t - self.last < 1 / self.fps - .02:
                    continue
                self.last = t
                self.count += 1
                self.sink(t, grey)
        finally:
            cam.close()


class FrameQueue:
    """Frames waiting to be processed.

    The camera solver needs two neighbouring frames, so a slow reader must not get every other
    frame: when it falls behind, everything but the newest two is thrown away.
    """

    def __init__(self, limit=3, keep=2):
        self.q = deque()
        self.limit, self.keep = limit, keep
        self.dropped = 0

    def put(self, t, grey):
        self.q.append((t, grey))
        if len(self.q) > self.limit:
            while len(self.q) > self.keep:
                try:
                    self.q.popleft()
                except IndexError:
                    break
                self.dropped += 1

    def get(self):
        try:
            return self.q.popleft()
        except IndexError:
            return None


class SensorSet:
    """Reader threads for the three sensors, and their events in the order they should be used.

    Events: ("speed", t, kmh), ("imu", t, gyro, accel), ("frame", t, grey), ("tick", t).
    """

    def __init__(self, camera=None, obd=None, imu=None, fps=10.0, log=log_stderr, backlog=(3, 2)):
        """camera: opener() -> camera; obd: connect() -> (ELM327, port, baud); imu: opener() -> board."""
        self.q = queue.SimpleQueue()
        self.frames = FrameQueue(*backlog)
        self.threads = []
        self.imu = self.camera = self.obd = None
        if obd:
            self.obd = OBDThread(lambda t, v: self.q.put(("speed", t, v)), connect=obd, log=log)
        if imu:
            self.imu = IMUThread(lambda t, g, a: self.q.put(("imu", t, g, a)), opener=imu, log=log)
        if camera:
            self.camera = CameraThread(self.frames.put, camera, fps, log=log)
        self.threads = [x for x in (self.obd, self.imu, self.camera) if x]

    def start(self):
        for t in self.threads:
            t.start()

    def stop(self):
        for t in self.threads:
            t.stop()
        for t in self.threads:
            t.join(timeout=3)

    def wait_for_gyro(self, seconds=4.0):
        end = time.monotonic() + seconds
        while self.imu and not self.imu.count and time.monotonic() < end:
            time.sleep(.05)
        return bool(self.imu and self.imu.count)

    def events(self, stop, done=lambda: False):
        next_tick = 0.0
        while not stop.is_set() and not done():
            item = self.frames.get()        # before the queue: every sample up to this frame goes first
            batch = []
            while True:
                try:
                    batch.append(self.q.get_nowait())
                except queue.Empty:
                    break
            yield from sorted(batch, key=lambda e: e[1])
            if item:
                yield ("frame", *item)
            now = time.monotonic()
            if now >= next_tick:
                next_tick = now + .1
                yield ("tick", now - .1)
            if not item and not batch:
                time.sleep(.005)


# =====================================================================================================
# Stand-ins
# =====================================================================================================

class FakeELM327:
    """Behaves like a serial port with an adapter on it. speed() returns km/h or None."""

    def __init__(self, speed, delay=.02, banner="ELM327 v1.5", clone=False, ignition=True):
        self.speed, self.delay, self.banner = speed, delay, banner
        self.clone, self.ignition = clone, ignition
        self.echo = True
        self.out, self.ready = b"", 0.0
        self.line = b""
        self.log = []

    def _answer(self, c):
        self.log.append(c)
        if c == "ATZ":
            self.echo = True
            return "\r\r" + self.banner
        if c == "ATE0":
            r = "OK"
            if self.echo:
                r = c + "\r" + r
                self.echo = False
            return r
        if c == "ATDPN":
            return "A6"
        if c.startswith("AT"):
            return "OK"
        if not self.ignition:
            return "SEARCHING...\rUNABLE TO CONNECT"
        if c == "0100":
            return "SEARCHING...\r4100BE3EA813"
        if c in ("010D", "010D1"):
            if self.clone and c == "010D1":
                return "?"
            v = self.speed()
            return "NO DATA" if v is None else f"410D{max(0, min(int(v), 255)):02X}"
        return "?"

    def write(self, data):
        self.line += data
        while b"\r" in self.line:
            cmd, self.line = self.line.split(b"\r", 1)
            c = cmd.decode("ascii", "replace").replace(" ", "").upper()
            echo = (c + "\r") if self.echo and c not in ("ATZ", "ATE0") else ""
            self.out += (echo + self._answer(c) + "\r\r>").encode("ascii")
            self.ready = time.monotonic() + self.delay
        return len(data)

    @property
    def in_waiting(self):
        return len(self.out) if time.monotonic() >= self.ready else 0

    def read(self, n=1):
        if not self.out or time.monotonic() < self.ready:
            time.sleep(.002)
            return b""
        chunk, self.out = self.out[:n], self.out[n:]
        return chunk

    def reset_input_buffer(self):
        self.out = b""

    def close(self):
        pass


class FakeI2C:
    """Register-level stand-in for one gyro board. sample() -> (gyro rad/s, accel m/s^2).

    The counts it returns follow the full-scale and power settings written to it, so a driver that
    configures the chip wrongly reads wrong numbers or none.
    """

    def __init__(self, chip, sample, rate=104.0, address=None):
        self.chip, self.sample, self.rate = chip, sample, rate
        self.address = address if address is not None else (0x6A if chip == "lsm6dsox" else 0x68)
        self.reg = bytearray(128)
        self._reset()
        self.next = 0.0

    def _reset(self):
        self.reg = bytearray(128)
        if self.chip == "lsm6dsox":
            self.reg[0x0F], self.reg[0x12] = 0x6C, 0x04        # IF_INC is on after reset
        else:
            self.reg[0x75], self.reg[0x6B] = 0x68, 0x40        # asleep after reset

    def _check(self, address):
        if address != self.address:
            raise OSError(121, "Remote I/O error")

    def _ready(self):
        if self.chip == "lsm6dsox":
            on = self.reg[0x11] >> 4 != 0
        else:
            on = not self.reg[0x6B] & 0x40 and self.reg[0x38] & 0x01
        if on and time.monotonic() >= self.next:
            return True
        return False

    def write_byte_data(self, address, reg, value):
        self._check(address)
        if (self.chip == "lsm6dsox" and reg == 0x12 and value & 0x01) or \
                (self.chip == "mpu6050" and reg == 0x6B and value & 0x80):
            self._reset()
            return
        self.reg[reg] = value

    def read_byte_data(self, address, reg):
        self._check(address)
        if self.chip == "lsm6dsox" and reg == 0x1E:
            return 0x07 if self._ready() else 0x00
        if self.chip == "mpu6050" and reg == 0x3A:
            return 0x01 if self._ready() else 0x00
        return self.reg[reg]

    def read_i2c_block_data(self, address, reg, n):
        self._check(address)
        self.next = max(self.next + 1 / self.rate, time.monotonic() + .2 / self.rate)
        gyro, accel = self.sample()

        def counts(values, lsb):
            return [max(-32768, min(32767, int(round(v / lsb)))) for v in values]

        if self.chip == "lsm6dsox":
            assert reg == 0x22 and n == 12 and self.reg[0x12] & 0x04, "block read needs IF_INC"
            gfs = (self.reg[0x11] >> 2) & 3
            afs = (self.reg[0x10] >> 2) & 3
            g_lsb = math.radians([8.75e-3, 17.5e-3, 35e-3, 70e-3][gfs])
            a_lsb = [0.061e-3, 0.488e-3, 0.122e-3, 0.244e-3][afs] * G
            return list(struct.pack("<6h", *counts(gyro, g_lsb), *counts(accel, a_lsb)))
        assert reg == 0x3B and n == 14
        g_lsb = math.radians(1 / [131.0, 65.5, 32.8, 16.4][(self.reg[0x1B] >> 3) & 3])
        a_lsb = G / [16384, 8192, 4096, 2048][(self.reg[0x1C] >> 3) & 3]
        return list(struct.pack(">7h", *counts(accel, a_lsb), 0, *counts(gyro, g_lsb)))


class RecordedSensors:
    """The speed and gyro of a drive folder, looked up at the replay clock's time."""

    def __init__(self, folder, clock):
        self.clock = clock
        self.obd = self.imu = None
        if os.path.exists(f"{folder}/obd.csv"):
            self.obd = drive.read_csv(f"{folder}/obd.csv")
        if os.path.exists(f"{folder}/imu.csv"):
            self.imu = drive.read_csv(f"{folder}/imu.csv")

    def _index(self, table):
        return int(np.searchsorted(table["t"], self.clock.source_now(), side="right")) - 1

    def kmh(self):
        if self.obd is None:
            return None
        return self.obd["kmh"][max(self._index(self.obd), 0)]

    def imu_sample(self):
        d = self.imu
        i = max(self._index(d), 0)
        return (d["gx"][i], d["gy"][i], d["gz"][i]), (d["ax"][i], d["ay"][i], d["az"][i])

    def connect_obd(self):
        if self.obd is None:
            raise OBDError("the recording has no speed")
        link = FakeELM327(self.kmh)
        elm = ELM327(link)
        elm.init()
        return elm, "stand-in", 0

    def open_imu(self):
        if self.imu is None:
            raise IMUError("the recording has no gyro")
        return open_imu("lsm6dsox", bus=FakeI2C("lsm6dsox", self.imu_sample))
