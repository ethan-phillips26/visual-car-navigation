#!/usr/bin/env python3
"""Send positions to a plugged-in iPhone (iOS 17.4+) over one developer session.

  echo "40.0,-105.0" | phone_location.py          # lines of "lat,lon" on stdin
  phone_location.py --line 40.0 -105.0            # made-up drive: 500 m north at 30 km/h
  add --dry-run to print instead of using a phone

The simulated location is cleared on exit, including Ctrl+C. If the phone connection drops,
it reconnects and resends the last position (--once to exit instead).

The first version of this script worked against a real iPhone. The reconnect and input
changes have only been tested with --dry-run and a fake phone, never against a phone.
"""
import argparse
import asyncio
import contextlib
import math
import os
import signal
import sys
import threading

SEND_TIMEOUT = 10  # seconds before a silent phone counts as disconnected
RETRY = 3          # seconds between reconnect attempts


def parse(line):
    """'lat,lon' -> (lat, lon), or None for blank/invalid input."""
    try:
        lat, lon = (float(v) for v in line.split(","))
    except ValueError:
        return None
    if not (math.isfinite(lat) and math.isfinite(lon) and abs(lat) <= 90 and abs(lon) <= 180):
        return None
    return lat, lon


async def stdin_points(queue):
    """Lines from a pipe, file or terminal. A thread does the reading, so any of them works."""
    loop = asyncio.get_running_loop()

    def read():
        rest = b""
        while True:
            chunk = os.read(sys.stdin.fileno(), 4096)
            *lines, rest = (rest + chunk).split(b"\n")
            if not chunk:
                lines = [rest] if rest else []
            for line in lines:
                loop.call_soon_threadsafe(queue.put_nowait, line)
            if not chunk:
                loop.call_soon_threadsafe(queue.put_nowait, None)
                return

    threading.Thread(target=read, daemon=True).start()
    while (line := await queue.get()) is not None:
        if point := parse(line.decode(errors="replace").strip()):
            yield point
        else:
            print(f"ignored: {line!r}", file=sys.stderr)


async def line_points(lat, lon, metres=500.0, kmh=30.0):
    step = kmh / 3.6  # metres per second, one update per second
    for i in range(int(metres / step) + 1):
        yield lat + i * step / 111_320.0, lon
        await asyncio.sleep(1)


class DryRun:
    async def set(self, lat, lon):
        print(f"set {lat:.6f} {lon:.6f}", flush=True)

    async def clear(self):
        print("clear", flush=True)


@contextlib.asynccontextmanager
async def phone():
    from pymobiledevice3.remote.userspace_tunnel import UserspaceRsdTunnel
    from pymobiledevice3.services.dvt.instruments.dvt_provider import DvtProvider
    from pymobiledevice3.services.dvt.instruments.location_simulation import LocationSimulation

    async with UserspaceRsdTunnel() as rsd, DvtProvider(rsd) as dvt, LocationSimulation(dvt) as sim:
        yield sim


def newest(queue):
    """After a reconnect the positions that piled up are history: keep only the latest one."""
    items = []
    while not queue.empty():
        items.append(queue.get_nowait())
    ended = bool(items) and items[-1] is None     # the end-of-input mark must stay behind the last position
    if ended:
        items.pop()
    if items:
        queue.put_nowait(items[-1])
    if ended:
        queue.put_nowait(None)


async def run(args):
    queue = asyncio.Queue()
    points = line_points(*args.line) if args.line else stdin_points(queue)
    last = None

    async def send(sim):
        nonlocal last
        if last:  # after a reconnect, put the phone back, then continue from the newest position
            await asyncio.wait_for(sim.set(*last), SEND_TIMEOUT)
            newest(queue)
        async for point in points:
            last = point
            await asyncio.wait_for(sim.set(*point), SEND_TIMEOUT)
        if args.line:
            print("route finished; holding last position, Ctrl+C to clear", file=sys.stderr)
            await asyncio.Event().wait()

    async def session():
        async with (contextlib.nullcontext(DryRun()) if args.dry_run else phone()) as sim:
            try:
                await send(sim)
            finally:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(sim.clear(), SEND_TIMEOUT)

    async def keep_connected():
        while True:
            try:
                return await session()
            except Exception as e:  # unplugged, locked, phone restarted: try again
                if args.once:
                    raise
                print(f"phone connection failed: {type(e).__name__}: {e}; retrying", file=sys.stderr)
                await asyncio.sleep(RETRY)

    task = asyncio.ensure_future(keep_connected())
    for sig in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig, task.cancel)
    with contextlib.suppress(asyncio.CancelledError):
        await task


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--line", nargs=2, type=float, metavar=("LAT", "LON"))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--once", action="store_true", help="exit on a phone error instead of reconnecting")
    asyncio.run(run(p.parse_args()))
