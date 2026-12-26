"""Offline (no AI) reading of a photo: find the ways out (doors, doorways, windows, EXIT signs,
corridor ends) and the hazards, and place them on a top-view plan with a simple camera model.

Camera model: level camera at 1.6 m, horizontal field of view ~75 deg, horizon at mid-height.
A point on the floor at image row v (below the horizon) is at depth z = h * f / (v - v0).
This is rough, but good enough to say "door on the left, about 3 m away".
"""

import math

import numpy as np
from scipy import ndimage

CAM_H = 1.6          # metres
HFOV = math.radians(85)
SIGN_H = 2.3         # EXIT signs hang about here


class Cam:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.f = (w / 2) / math.tan(HFOV / 2)
        self.u0, self.v0 = w / 2, h * 0.42      # photos are usually taken looking a bit down

    def floor(self, u, v):
        """Image point on the floor -> (lateral x, depth z) in metres from the camera."""
        dv = max(v - self.v0, self.h * 0.02)
        z = CAM_H * self.f / dv
        z = float(np.clip(z, 0.7, 9.0))
        return (u - self.u0) * z / self.f, z

    def at_height(self, u, v, height):
        """Image point known to be at `height` metres (e.g. a sign) -> (x, z)."""
        dv = self.v0 - v
        if (height - CAM_H) * dv <= 0:
            return None
        z = float(np.clip((height - CAM_H) * self.f / dv, 0.7, 9.0))
        return (u - self.u0) * z / self.f, z


def _small(img, width=320):
    s = width / img.width
    return img.resize((width, max(1, round(img.height * s)))), 1 / s


def _hsv(img):
    hsv = np.asarray(img.convert("HSV")).astype(np.float32) / 255.0
    return hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]


def _boxes(mask, min_px):
    lab, _ = ndimage.label(mask)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        ys, xs = sl
        area = int((lab[sl] == i).sum())
        if area >= min_px:
            out.append((xs.start, ys.start, xs.stop, ys.stop, area))
    return out


def find_doors(small, hue, sat, val):
    """Door / doorway candidates: tall, fairly uniform regions that cross the horizon (camera at 1.6 m)."""
    from PIL import ImageFilter
    from sklearn.cluster import KMeans
    lab = np.asarray(small.filter(ImageFilter.MedianFilter(5)).convert("LAB")).astype(np.float32)
    H, W, _ = lab.shape
    k = 12
    labels = KMeans(k, n_init=2, random_state=0).fit(lab.reshape(-1, 3)).labels_.reshape(H, W)
    out = []
    for c in range(k):
        comp, _ = ndimage.label(ndimage.binary_opening(labels == c, iterations=2))
        for i, sl in enumerate(ndimage.find_objects(comp), 1):
            if sl is None:
                continue
            ys, xs = sl
            h, w = ys.stop - ys.start, xs.stop - xs.start
            fill = float((comp[sl] == i).sum()) / (h * w)
            if (h >= 0.2 * H and ys.start < 0.5 * H and ys.stop > 0.6 * H and 0.025 * W <= w < 0.3 * W
                    and h / w >= 1.4 and fill > 0.55):
                region = comp[sl] == i
                mean_v = float(val[sl][region].mean())
                # skip things that are fire or bright sky
                if float(sat[sl][region].mean()) > 0.75 and mean_v > 0.85:
                    continue
                out.append(dict(x0=xs.start, y0=ys.start, x1=xs.stop, y1=ys.stop, dark=mean_v < 0.15,
                                score=h * fill))
    out.sort(key=lambda d: -d["score"])
    keep = []
    for d in out:
        if all(min(d["x1"], q["x1"]) - max(d["x0"], q["x0"]) < 0.3 * (d["x1"] - d["x0"]) for q in keep):
            keep.append(d)
    return keep[:4]


def find_windows(small, hue, sat, val):
    H, W = val.shape
    bright = ((val > 0.85) & (sat < 0.22)) | ((hue > 190) & (hue < 250) & (sat > 0.25) & (val > 0.45))
    bright[int(0.85 * H):] = False
    out = []
    for (x0, y0, x1, y1, area) in _boxes(ndimage.binary_closing(ndimage.binary_opening(bright), iterations=3), 0.003 * W * H):
        bw, bh = x1 - x0, y1 - y0
        fill = area / max(bw * bh, 1)
        if fill > 0.35 and 0.3 < bh / max(bw, 1) < 3.5 and y1 > 0.25 * H and y0 < 0.6 * H:
            # a ceiling light is flat and near the top: skip
            if bh < 0.06 * H and y1 < 0.3 * H:
                continue
            out.append(dict(x0=x0, y0=y0, x1=x1, y1=y1))
    return out[:3]


def find_exit_signs(small, hue, sat, val):
    H, W = val.shape
    rgb = np.asarray(small).astype(np.float32)
    green = ((hue > 90) & (hue < 170) & (((sat > 0.3) & (val > 0.4)) | ((sat > 0.5) & (val > 0.25)))
             & (rgb[..., 1] > 1.3 * rgb[..., 0]) & (rgb[..., 1] > 1.1 * rgb[..., 2]))
    out = []
    for (x0, y0, x1, y1, area) in _boxes(green, 5):
        if y1 < 0.6 * H and (x1 - x0) >= 1.2 * (y1 - y0) * 0.6:
            out.append(dict(x0=x0, y0=y0, x1=x1, y1=y1))
    return out[:3]


def find_hazards(small, hue, sat, val):
    H, W = val.shape
    fire = ((hue < 50) | (hue > 345)) & (sat > 0.6) & (val > 0.85)
    smoke = (sat < 0.25) & (val < 0.22)
    smoke[int(0.45 * H):] = False                    # smoke rises: only the upper part
    out = []
    for kind, mask, frac in [("fire", fire, 0.003), ("smoke", smoke, 0.06)]:
        for (x0, y0, x1, y1, area) in _boxes(ndimage.binary_opening(mask, iterations=1), frac * W * H):
            out.append(dict(kind=kind, x0=x0, y0=y0, x1=x1, y1=y1, area=area))
    return out


def analyse_image(img):
    """Returns dict with lists of detections in full-resolution pixel coordinates plus floor positions."""
    small, k = _small(img)
    hue, sat, val = _hsv(small)
    cam = Cam(small.width, small.height)
    res = {"doors": [], "windows": [], "signs": [], "hazards": [], "corridor": None}

    def full(d):
        return {kk: (int(v * k) if kk in ("x0", "y0", "x1", "y1") else v) for kk, v in d.items()}

    for d in find_doors(small, hue, sat, val):
        x, z = cam.floor((d["x0"] + d["x1"]) / 2, d["y1"])
        res["doors"].append({**full(d), "x": x, "z": z})
    for d in find_windows(small, hue, sat, val):
        # window sill ~0.9 m: use its bottom edge
        p = cam.at_height((d["x0"] + d["x1"]) / 2, d["y1"], 0.9)
        if p is None:
            p = cam.floor((d["x0"] + d["x1"]) / 2, d["y1"] + (d["y1"] - d["y0"]) * 0.6)
        res["windows"].append({**full(d), "x": p[0], "z": p[1]})
    for d in find_exit_signs(small, hue, sat, val):
        p = cam.at_height((d["x0"] + d["x1"]) / 2, (d["y0"] + d["y1"]) / 2, SIGN_H) or (0.0, 4.0)
        res["signs"].append({**full(d), "x": p[0], "z": p[1]})
    for d in find_hazards(small, hue, sat, val):
        if d["kind"] == "fire":
            x, z = cam.floor((d["x0"] + d["x1"]) / 2, max(d["y1"], cam.v0 + 2))
        else:
            x, z = cam.floor((d["x0"] + d["x1"]) / 2, small.height * 0.7)
        res["hazards"].append({**full(d), "x": x, "z": z,
                               "r": max(0.6, (d["x1"] - d["x0"]) / cam.f * z * 0.5)})
    # corridor: the far end is small and near the centre -> the room is long and narrow
    res["cam"] = cam
    return res
