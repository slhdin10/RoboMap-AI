"""The environment in 3D: a list of boxes and cylinders, each with a height range.

Two rasters are built from it:
  * `solid`: a 2 cm top-down footprint of everything lower than the car's
    height, used for collisions and for the 2D ground truth;
  * `vox`: a 5 cm voxel grid of the whole room, used by the 3D ultrasonic sensor.
A table is a slab on four legs: the car can drive under it, a 2D sonar would
only see the legs, and the 3D sonar sees the top.
"""

import numpy as np
from scipy import ndimage

from . import config as C


def box(x, y, w, h, z0=0.0, z1=C.WORLD_Z, label="box"):
    return {"kind": "box", "x": x, "y": y, "w": w, "h": h, "z0": z0, "z1": z1, "label": label}


def cyl(cx, cy, r, z0=0.0, z1=C.WORLD_Z, label="pillar"):
    return {"kind": "cyl", "cx": cx, "cy": cy, "r": r, "z0": z0, "z1": z1, "label": label}


def table(x, y, w, h, top=72.0, label="table"):
    leg = 6
    parts = [box(x, y, w, h, top - 5, top, label + "-top")]
    for lx, ly in [(x, y), (x + w - leg, y), (x, y + h - leg), (x + w - leg, y + h - leg)]:
        parts.append(box(lx, ly, leg, leg, 0, top - 5, label + "-leg"))
    return parts


def walls():
    t = C.WALL_THICKNESS
    return [box(0, 0, C.WORLD_W, t, label="wall"), box(0, C.WORLD_H - t, C.WORLD_W, t, label="wall"),
            box(0, 0, t, C.WORLD_H, label="wall"), box(C.WORLD_W - t, 0, t, C.WORLD_H, label="wall")]


def _mask(shape, res, prim):
    """2D boolean mask of a primitive on a raster with `res` cm pixels."""
    h, w = shape
    if prim["kind"] == "box":
        m = np.zeros(shape, dtype=bool)
        c0, c1 = int(prim["x"] / res), int(np.ceil((prim["x"] + prim["w"]) / res))
        r0, r1 = int(prim["y"] / res), int(np.ceil((prim["y"] + prim["h"]) / res))
        m[max(r0, 0):max(r1, 0), max(c0, 0):max(c1, 0)] = True
        return m
    yy, xx = np.ogrid[0:h, 0:w]
    return ((xx + 0.5) * res - prim["cx"]) ** 2 + ((yy + 0.5) * res - prim["cy"]) ** 2 <= prim["r"] ** 2


class World:
    def __init__(self, prims, hazards=None, exits=None, name="room"):
        self.prims = prims
        self.hazards = hazards or []      # rescue scenarios: fire / smoke zones
        self.exits = exits or []          # rescue scenarios: doors / windows
        self.name = name
        rh, rw = C.WORLD_H // C.RASTER_RES, C.WORLD_W // C.RASTER_RES
        self.rh, self.rw = rh, rw
        self.solid = np.zeros((rh, rw), dtype=bool)
        self.top = np.zeros((rh, rw), dtype=np.float32)       # tallest thing above each pixel
        vh, vw = C.WORLD_H // C.VOX, C.WORLD_W // C.VOX
        nz = C.WORLD_Z // C.VOX + 2                            # + floor layer + ceiling layer
        self.vox = np.zeros((nz, vh, vw), dtype=bool)
        self.vox[0] = True                                     # floor (absorbs sound)
        self.vox[-1] = True                                    # ceiling
        for p in prims:
            m = _mask((rh, rw), C.RASTER_RES, p)
            if p["z0"] < C.ROBOT_HEIGHT:
                self.solid |= m
            self.top[m] = np.maximum(self.top[m], p["z1"])
            mv = _mask((vh, vw), C.VOX, p)
            k0 = int(p["z0"] // C.VOX) + 1
            k1 = int(np.ceil(p["z1"] / C.VOX)) + 1
            self.vox[max(k0, 1):min(k1, nz - 1)] |= mv[None]
        self._normals()
        self.truth_grid = self._truth_grid()
        self.truth3d = self._truth3d()
        # what to draw in 3D: no 'outside' filler, walls cut at 1.2 m (doll-house view)
        inside = np.ones((C.MAP_ROWS, C.MAP_COLS), bool)
        for p in prims:
            if p["label"] == "outside":
                k = C.CELL // C.RASTER_RES
                m = _mask((rh, rw), C.RASTER_RES, p)[:C.MAP_ROWS * k, :C.MAP_COLS * k]
                inside &= ~(m.reshape(C.MAP_ROWS, k, C.MAP_COLS, k).mean(axis=(1, 3)) > 0.5)
        self.display3d = self.truth3d & inside[None]
        self.display3d[12:] = False

    # ------------------------------------------------------------------
    @classmethod
    def default(cls):
        """The original RoboMap-AI layout, now with heights, plus a table and a pillar."""
        prims = walls() + [
            box(250, 150, 120, 180, 0, 90, "cabinet"),
            box(500, 100, 80, 250, 0, 200, "shelf"),
            box(350, 500, 180, 70, 0, 40, "low box"),
            cyl(820, 180, 35, label="pillar"),
            box(10, 560, 25, 120, 100, 115, "wall shelf"),   # hangs on the wall, 1 m up
        ] + table(690, 390, 170, 110)
        return cls(prims, name="default room")

    @classmethod
    def random(cls, rng=None):
        rng = rng or np.random.default_rng()
        prims = walls()
        for _ in range(rng.integers(0, 3)):                    # partition walls
            if rng.random() < 0.5:
                prims.append(box(rng.uniform(200, C.WORLD_W - 200), rng.uniform(0, 250), 10,
                                 rng.uniform(200, 450), label="wall"))
            else:
                prims.append(box(rng.uniform(0, 400), rng.uniform(150, C.WORLD_H - 150),
                                 rng.uniform(250, 550), 10, label="wall"))
        for _ in range(rng.integers(3, 9)):                    # furniture of many heights
            w, h = rng.uniform(30, 170), rng.uniform(30, 170)
            x, y = rng.uniform(30, C.WORLD_W - w - 30), rng.uniform(30, C.WORLD_H - h - 30)
            prims.append(box(x, y, w, h, 0, float(rng.choice([30, 50, 80, 120, 180, 220])), "box"))
        for _ in range(rng.integers(0, 3)):                    # tables
            w, h = rng.uniform(70, 180), rng.uniform(50, 110)
            prims += table(rng.uniform(40, C.WORLD_W - w - 40), rng.uniform(40, C.WORLD_H - h - 40),
                           w, h, top=float(rng.uniform(45, 80)))
        for _ in range(rng.integers(0, 3)):                    # pillars
            prims.append(cyl(rng.uniform(80, C.WORLD_W - 80), rng.uniform(80, C.WORLD_H - 80),
                             rng.uniform(12, 45)))
        if rng.random() < 0.35:                                # wall-mounted shelf
            x = rng.uniform(40, C.WORLD_W - 200)
            prims.append(box(x, C.WALL_THICKNESS, rng.uniform(80, 180), 25, 90, 105, "wall shelf"))
        return cls(prims, name="random room")

    # ------------------------------------------------------------------
    def _normals(self):
        smooth = ndimage.gaussian_filter(self.vox.astype(np.float32), 1.0)
        gz, gy, gx = np.gradient(smooth)
        n = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2) + 1e-6
        self.nx = (-gx / n).astype(np.float32)
        self.ny = (-gy / n).astype(np.float32)
        self.nz = (-gz / n).astype(np.float32)

    def is_solid(self, x, y):
        """2D footprint lookup (things that block the car); outside counts as solid."""
        ix = np.floor(np.asarray(x) / C.RASTER_RES).astype(np.int32)
        iy = np.floor(np.asarray(y) / C.RASTER_RES).astype(np.int32)
        inside = (ix >= 0) & (ix < self.rw) & (iy >= 0) & (iy < self.rh)
        out = np.ones(ix.shape, dtype=bool)
        out[inside] = self.solid[iy[inside], ix[inside]]
        return out

    def vox_index(self, x, y, z):
        ix = np.clip(np.floor(x / C.VOX).astype(np.int32), 0, self.vox.shape[2] - 1)
        iy = np.clip(np.floor(y / C.VOX).astype(np.int32), 0, self.vox.shape[1] - 1)
        iz = np.clip(np.floor(z / C.VOX).astype(np.int32) + 1, 0, self.vox.shape[0] - 1)
        return iz, iy, ix

    def collides(self, x, y, radius=C.ROBOT_RADIUS):
        a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        xs = np.concatenate([[x], x + radius * np.cos(a)])
        ys = np.concatenate([[y], y + radius * np.sin(a)])
        return bool(self.is_solid(xs, ys).any())

    def random_free_pose(self, rng, clearance=30):
        if not hasattr(self, "_clear"):
            self._clear = ndimage.distance_transform_edt(~self.solid) * C.RASTER_RES
            self._free_cache = {}
        if clearance not in self._free_cache:
            self._free_cache[clearance] = np.nonzero(self._clear > clearance)
        ys, xs = self._free_cache[clearance]
        i = rng.integers(len(xs))
        return ((xs[i] + 0.5) * C.RASTER_RES, (ys[i] + 0.5) * C.RASTER_RES, rng.uniform(0, 360))

    def _truth_grid(self):
        k = C.CELL // C.RASTER_RES
        blocks = self.solid[:C.MAP_ROWS * k, :C.MAP_COLS * k]
        frac = blocks.reshape(C.MAP_ROWS, k, C.MAP_COLS, k).mean(axis=(1, 3))
        return (frac >= 0.3).astype(np.int8)

    def _truth3d(self):
        k, kz = C.CELL // C.VOX, C.MAP_Z_CELL // C.VOX
        v = self.vox[1:1 + C.MAP_LAYERS * kz, :C.MAP_ROWS * k, :C.MAP_COLS * k]
        frac = v.reshape(C.MAP_LAYERS, kz, C.MAP_ROWS, k, C.MAP_COLS, k).mean(axis=(1, 3, 5))
        return frac >= 0.3
