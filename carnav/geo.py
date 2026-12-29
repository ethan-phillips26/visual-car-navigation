"""Flat local coordinates around a reference point: x metres east, y metres north.

Headings are radians counter-clockwise from east (so a left turn is positive).
Good to well under 1 % over a few tens of kilometres.
"""
import numpy as np


class Local:
    def __init__(self, lat0, lon0):
        self.lat0, self.lon0 = float(lat0), float(lon0)
        self.kx = 111_320.0 * np.cos(np.radians(self.lat0))
        self.ky = 110_990.0

    def xy(self, lat, lon):
        return np.column_stack([(np.asarray(lon) - self.lon0) * self.kx,
                                (np.asarray(lat) - self.lat0) * self.ky])

    def latlon(self, x, y):
        return self.lat0 + np.asarray(y) / self.ky, self.lon0 + np.asarray(x) / self.kx


def compass_to_heading(deg):
    """Compass bearing (degrees clockwise from north) to heading (radians CCW from east)."""
    return np.radians(90.0 - deg)


def heading_to_compass(rad):
    return (90.0 - np.degrees(rad)) % 360.0
