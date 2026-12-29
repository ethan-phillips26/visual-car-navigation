"""Vehicle speed from an OBD-II adapter."""
import numpy as np


def obd_distance(speed_ms, dt):
    """Distance over `dt` seconds from an OBD speed reading (whole km/h, rounded down), in metres.

    A non-zero reading gets half a km/h back, on average undoing the rounding.
    """
    d = np.where(speed_ms > 0, speed_ms * dt + .5 / 3.6 * dt, 0.0)
    return np.where(d < .02, 0.0, d)


def simulate_obd(t, v, tq, hz=3.0, lat=.2, gain=1.03):
    """Speed (m/s) as an OBD-II adapter would report it at times `tq`.

    Whole km/h rounded down, `hz` readings a second, `lat` seconds late, reading `gain` high.
    These are assumptions, not measured from an adapter.
    """
    tk = np.arange(t[0], t[-1] + 1, 1 / hz)
    val = np.floor(np.interp(tk, t, v) * 3.6 * gain) / 3.6
    return val[np.clip(np.searchsorted(tk, tq - lat, side="right") - 1, 0, len(tk) - 1)]
