"""Live sensors from the iPhone app (ios/), read over the USB cable while it records.

The app writes every picture and reading to its drive folder at once. This follows those files as they
grow, so no network and no change to the app are needed. The phone's time stamps are moved onto
time.monotonic().

    python -m carnav.phone [SECONDS]        # is live data arriving, how much and how late
"""
import asyncio
import inspect
import json
import os
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

from .sensors import SensorSet, log_stderr

APP = "carnav-recorder"
POLL = .01              # s between looks at the files
SETTLE = 1.0            # s of data used to line up the two clocks
QUIET = 2.0             # s without data before looking for a newer drive
HEADING_LASTS = 60.0    # s after the start of a recording
TIMEOUT = 5.0           # s for one answer from the phone
ARKIT_WINDOW = .5       # s, as in tools/import_phone.py
ARKIT_EVERY = .2
MAX_SPEED = 70.0        # m/s


async def _value(x):
    return await x if inspect.isawaitable(x) else x


class PhoneFiles:
    """The app's Documents folder over USB."""

    async def open(self):
        from pymobiledevice3.lockdown import create_using_usbmux
        from pymobiledevice3.services.house_arrest import HouseArrestService
        from pymobiledevice3.services.installation_proxy import InstallationProxyService
        lockdown = await _value(create_using_usbmux())
        apps = await _value(InstallationProxyService(lockdown).get_apps(application_type="User"))
        names = [a for a in apps if APP in a]
        if not names:
            raise OSError("the Carnav app is not on this phone")
        self.afc = await _value(HouseArrestService.create(lockdown, names[0], documents_only=True))

    async def drives(self):
        return [n for n in await self.afc.listdir("/Documents") if n.startswith("drive_")]

    async def open_file(self, path):
        return await self.afc.fopen("/Documents/" + path, "r")

    async def read(self, f, n):
        return await self.afc.fread(f, n)

    async def seek(self, f, offset, whence=os.SEEK_SET):
        await self.afc.fseek(f, offset, whence)

    async def close_file(self, f):
        await self.afc.fclose(f)

    async def close(self):
        if getattr(self, "afc", None) is not None:
            await _value(self.afc.close())


class LocalFiles:
    """The same for a folder on this computer; used by the tests."""

    def __init__(self, root):
        self.root = root

    async def open(self):
        pass

    async def drives(self):
        return [n for n in os.listdir(self.root) if n.startswith("drive_")]

    async def open_file(self, path):
        return open(os.path.join(self.root, path), "rb")

    async def read(self, f, n):
        return f.read(n)

    async def seek(self, f, offset, whence=os.SEEK_SET):
        f.seek(offset, whence)

    async def close_file(self, f):
        f.close()

    async def close(self):
        pass


class ArkitSpeed:
    """Speed from ARKit's position, one row at a time. Same rule as import_phone.arkit_speed."""

    def __init__(self):
        self.rows = deque()
        self.due = -np.inf

    def add(self, t, xyz, state):
        """-> m/s or None."""
        rows = self.rows
        if rows and t - rows[-1][0] <= 1e-4:
            return None
        rows.append((t, np.asarray(xyz, float), state == 2))
        while rows[0][0] < t - ARKIT_WINDOW - .01:
            rows.popleft()
        span = t - rows[0][0]
        if t < self.due or span < .6 * ARKIT_WINDOW or not all(r[2] for r in rows):
            return None
        r = list(rows)
        if max(np.linalg.norm(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(r, r[1:])) > MAX_SPEED:
            return None
        self.due = t + ARKIT_EVERY - .01
        return float(np.linalg.norm(r[-1][1] - r[0][1]) / span)


class _Table:
    """One growing CSV file."""

    def __init__(self, f, skip_line):
        self.f, self.rest, self.skip = f, b"", skip_line

    async def rows(self, files):
        data = b""
        while True:
            part = await files.read(self.f, 65536)
            data += part
            if len(part) < 65536:
                break
        if not data:
            return []
        *lines, self.rest = (self.rest + data).split(b"\n")
        if self.skip and lines:         # the header, or a line joined half way
            lines, self.skip = lines[1:], False
        out = []
        for line in lines:
            try:
                out.append([float(v) for v in line.split(b",")])
            except ValueError:
                pass
        return out


class PhoneSensors(SensorSet):
    """Takes the place of SensorSet. Extra events: ("gps", t, lat, lon, accuracy, speed, course, simulated)
    and ("compass", t, heading, accuracy), which older versions of the app do not record.

    GPS is passed on for the start position and for scoring; it is a speed only with speed="gps".
    """

    TABLES = ("frames", "imu", "arkit", "gps", "compass")      # frames first: readings up to a picture are then in

    def __init__(self, speed="arkit", files=None, log=log_stderr):
        super().__init__(log=log)
        self.speed, self.files, self.log = speed, files or PhoneFiles(), log
        self.meta = self.jpeg = None
        self.ready = threading.Event()
        self.halt = threading.Event()
        self.count = dict(frames=0, imu=0, arkit=0, gps=0, compass=0, speed=0)
        self.late = deque(maxlen=100)       # s from the time stamp to a decoded picture
        self.said = None
        self.thread = threading.Thread(target=lambda: asyncio.run(self._run()), name="phone", daemon=True)

    # ---- as SensorSet ----
    def start(self):
        self.thread.start()

    def stop(self):
        self.halt.set()
        self.thread.join(timeout=TIMEOUT + 1)

    def wait_for_gyro(self, seconds=4.0):
        end = time.monotonic() + seconds
        while not self.count["imu"] and time.monotonic() < end:
            time.sleep(.05)
        return bool(self.count["imu"])

    def wait_ready(self, stop):
        """Waits for live data. -> the drive's meta.json, or None if `stop` was set first."""
        while not stop.is_set():
            if self.ready.wait(.1):
                return self.meta
        return None

    # ---- the reader thread ----
    def _say(self, msg):
        if msg != self.said:
            self.said = msg
            self.log(f"phone: {msg}")

    async def _ask(self, call):
        return await asyncio.wait_for(call, TIMEOUT)

    async def _run(self):
        first = True
        while not self.halt.is_set():
            try:
                await asyncio.wait_for(self.files.open(), 20)
                await self._follow(first)
            except Exception as e:      # unplugged, locked, app removed: whatever it was, try again
                self._say(f"no connection ({type(e).__name__}: {e}); trying again")
            finally:
                try:
                    await self._ask(self.files.close())
                except Exception:
                    pass
            first = False
            if not self.halt.is_set():
                await asyncio.sleep(1)

    async def _follow(self, first):
        """Follow the newest drive, and any newer one that appears."""
        known = None
        while not self.halt.is_set():
            names = await self._ask(self.files.drives())
            newest = max(names, default=None)
            if newest is None or newest == known:
                self._say("waiting: press Record in the Carnav app")
                await asyncio.sleep(.3)
                continue
            # A drive that was there already is joined at its end; one that has just begun is read whole.
            fresh = known is not None or (not names and first)
            known = newest
            await self._drive(newest, from_start=fresh)

    async def _drive(self, name, from_start):
        """Returns when a newer drive has been started."""
        files, tables = self.files, {}
        video = None
        try:
            for k in self.TABLES:
                try:
                    f = await self._ask(files.open_file(f"{name}/{k}.csv"))
                except Exception:
                    if k == "compass":
                        continue
                    raise
                if not from_start:
                    await self._ask(files.seek(f, 0, os.SEEK_END))
                tables[k] = _Table(f, skip_line=True)
            video = await self._ask(files.open_file(f"{name}/video.mjpeg"))
            await self._read(name, tables, video)
        finally:
            for f in [t.f for t in tables.values()] + [video]:
                if f is not None:
                    try:
                        await self._ask(files.close_file(f))
                    except Exception:
                        pass

    async def _read(self, name, tables, video):
        files, arkit = self.files, ArkitSpeed()
        offset = None           # phone clock -> time.monotonic()
        best, begun = np.inf, None
        last = looked = time.monotonic()
        held = []
        while not self.halt.is_set():
            got = {k: await self._ask(t.rows(files)) for k, t in tables.items()}
            now = time.monotonic()
            if not any(got.values()):
                if now - last > QUIET and now - looked > .3:
                    looked = now
                    if max(await self._ask(files.drives()), default=name) != name:
                        return
                    self._say("waiting: press Record in the Carnav app")
                await asyncio.sleep(POLL)
                continue
            last = now
            pictures = [r for r in got["frames"] if len(r) == 3]
            samples = self._samples(got, arkit)
            if offset is None:
                # The delay of a reading varies; the least delayed one lines the clocks up best.
                newest = [r[0] for r in got["imu"][-1:]]
                if newest:
                    begun = begun or now
                    best = min(best, now - newest[0])
                held += samples
                if begun is None or now - begun < SETTLE:
                    await asyncio.sleep(POLL)
                    continue
                meta = await self._meta(name)
                if meta is None:            # written with the first picture
                    await asyncio.sleep(.1)
                    continue
                offset = best
                # The heading captured before recording holds only until the car has been driven.
                if held and held[-1][1] - meta.get("mono_start", held[-1][1]) > HEADING_LASTS:
                    meta.pop("heading", None)
                self.meta = meta
                samples, held = held, []
                self._say(f"live from {name}")
            for e in sorted(samples, key=lambda e: e[1]):
                self.q.put((e[0], e[1] + offset, *e[2:]))
                self.count[e[0]] += 1
            self.ready.set()
            self.frames.dropped += max(len(pictures) - self.frames.keep, 0)
            for t, at, size in pictures[-self.frames.keep:]:
                await self._ask(files.seek(video, int(at)))
                jpeg = await self._ask(files.read(video, int(size)))
                grey = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE) if jpeg else None
                if grey is None:
                    continue
                self.jpeg = jpeg
                self.count["frames"] += 1
                self.late.append(time.monotonic() - t - offset)
                self.frames.put(t + offset, grey)
            await asyncio.sleep(POLL)

    def _samples(self, got, arkit):
        """Rows as events, still on the phone's clock."""
        out = [("imu", r[0], np.array(r[1:4]), np.array(r[4:7])) for r in got["imu"] if len(r) == 7]
        for r in got["arkit"]:
            if len(r) == 9:
                self.count["arkit"] += 1
                v = arkit.add(r[0], r[1:4], r[8])
                if v is not None and self.speed == "arkit":
                    out.append(("speed", r[0], float(np.floor(v * 3.6 + 1e-6))))
        out += [("compass", *r) for r in got.get("compass", ()) if len(r) == 3]
        for r in got["gps"]:
            if len(r) == 8:
                t, lat, lon, accuracy, v, _, course, simulated = r
                out.append(("gps", t, lat, lon, accuracy, v, course, bool(simulated)))
                if self.speed == "gps" and v >= 0 and not simulated:
                    out.append(("speed", t, float(np.floor(v * 3.6 + 1e-6))))
        return out

    async def _meta(self, name):
        try:
            f = await self._ask(self.files.open_file(f"{name}/meta.json"))
        except Exception:
            return None
        try:
            meta = json.loads(await self._ask(self.files.read(f, 65536)))
        except ValueError:
            return None
        finally:
            await self._ask(self.files.close_file(f))
        return meta if meta.get("camera") else None


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    source = PhoneSensors()
    stop = threading.Event()
    source.start()
    try:
        if source.wait_ready(stop) is None:
            return
        before, begun = dict(source.count), time.monotonic()
        speeds = []
        for ev in source.events(stop, lambda: time.monotonic() - begun > seconds):
            if ev[0] == "speed":
                speeds.append(ev[2])
        span = time.monotonic() - begun
        print("per second: " + ", ".join(f"{k} {(source.count[k] - before[k]) / span:.1f}" for k in before))
        if source.late:
            late = np.array(source.late) * 1000
            print(f"pictures arrive {np.median(late):.0f} ms late (worst {late.max():.0f} ms), "
                  f"{source.frames.dropped} dropped")
        if speeds:
            print(f"ARKit speed {min(speeds):.0f} to {max(speeds):.0f} km/h")
    except KeyboardInterrupt:
        pass
    finally:
        source.stop()


if __name__ == "__main__":
    main()
