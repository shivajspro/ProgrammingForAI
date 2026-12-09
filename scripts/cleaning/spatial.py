import json
import math

import numpy as np
from matplotlib.path import Path

A = 6378137.0
F = 1 / 298.257222101
K0 = 0.99982
LAT0 = math.radians(53.5)
LON0 = math.radians(-8.0)
FE, FN = 600000.0, 750000.0


def _meridian_arc(phi, a, e2):
    e4, e6 = e2 * e2, e2 * e2 * e2
    return a * ((1 - e2 / 4 - 3 * e4 / 64 - 5 * e6 / 256) * phi
                - (3 * e2 / 8 + 3 * e4 / 32 + 45 * e6 / 1024) * np.sin(2 * phi)
                + (15 * e4 / 256 + 45 * e6 / 1024) * np.sin(4 * phi)
                - (35 * e6 / 3072) * np.sin(6 * phi))


def wgs84_to_itm(lat, lng):
    lat = np.asarray(lat, dtype=float)
    lng = np.asarray(lng, dtype=float)
    e2 = F * (2 - F)
    ep2 = e2 / (1 - e2)
    phi, lam = np.radians(lat), np.radians(lng)
    n = A / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    t = np.tan(phi) ** 2
    c = ep2 * np.cos(phi) ** 2
    a_ = (lam - LON0) * np.cos(phi)
    m = _meridian_arc(phi, A, e2)
    m0 = _meridian_arc(LAT0, A, e2)
    x = FE + K0 * n * (a_ + (1 - t + c) * a_ ** 3 / 6 + (5 - 18 * t + t ** 2 + 72 * c - 58 * ep2) * a_ ** 5 / 120)
    y = FN + K0 * (m - m0 + n * np.tan(phi) * (a_ ** 2 / 2 + (5 - t + 9 * c + 4 * c ** 2) * a_ ** 4 / 24
                                              + (61 - 58 * t + t ** 2 + 600 * c - 330 * ep2) * a_ ** 6 / 720))
    return x, y


def _polygons(geometry):
    if geometry["type"] == "Polygon":
        return [geometry["coordinates"]]
    if geometry["type"] == "MultiPolygon":
        return geometry["coordinates"]
    return []


def assign_small_areas(x, y, boundaries, code_col="SA_PUB2022", geom_col="geometry_geojson"):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    result = np.full(len(x), None, dtype=object)
    valid = np.where(~np.isnan(x) & ~np.isnan(y))[0]
    order = valid[np.argsort(x[valid])]
    xs = x[order]
    for code, text in zip(boundaries[code_col], boundaries[geom_col]):
        geometry = json.loads(text) if isinstance(text, str) else text
        if not geometry:
            continue
        for polygon in _polygons(geometry):
            outer = np.asarray(polygon[0], dtype=float)
            lo, hi = np.searchsorted(xs, outer[:, 0].min()), np.searchsorted(xs, outer[:, 0].max(), side="right")
            if lo == hi:
                continue
            cand = order[lo:hi]
            cand = cand[(y[cand] >= outer[:, 1].min()) & (y[cand] <= outer[:, 1].max())]
            cand = cand[result[cand] == None]  # noqa: E711
            if len(cand) == 0:
                continue
            pts = np.column_stack([x[cand], y[cand]])
            inside = Path(outer).contains_points(pts)
            for hole in polygon[1:]:
                inside &= ~Path(np.asarray(hole, dtype=float)).contains_points(pts)
            result[cand[inside]] = code
    return result
