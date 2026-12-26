"""Probabilistic occupancy grid fused from the echo model's predictions."""

import numpy as np

from . import config as C

_CX = (np.arange(C.MAP_COLS) + 0.5) * C.CELL
_CY = (np.arange(C.MAP_ROWS) + 0.5) * C.CELL
_EDGES = np.arange(C.DIST_BINS + 1) * C.MAX_RANGE / C.DIST_BINS
_SIGMA = np.radians(C.BEAM_HALF_ANGLE / 1.6)
_HALF = np.radians(C.BEAM_HALF_ANGLE + 2.0)


class LogOddsMap:
    def __init__(self):
        self.L = np.zeros((C.MAP_ROWS, C.MAP_COLS), dtype=np.float32)

    def update(self, x, y, angle_deg, proba):
        """Bayesian update of the cells inside the beam cone.

        proba: (DIST_BINS + 1,) distribution over the nearest-echo distance.
        For a cell at range r:  evidence of "occupied" = P(echo comes from r),
        evidence of "free" = P(echo comes from further than r).
        """
        reach = C.MAX_RANGE + C.CELL
        c0, c1 = max(0, int((x - reach) // C.CELL)), min(C.MAP_COLS, int((x + reach) // C.CELL) + 1)
        r0, r1 = max(0, int((y - reach) // C.CELL)), min(C.MAP_ROWS, int((y + reach) // C.CELL) + 1)
        dx = _CX[None, c0:c1] - x
        dy = _CY[r0:r1, None] - y
        r = np.hypot(dx, dy)
        diff = (np.arctan2(dy, dx) - np.radians(angle_deg) + np.pi) % (2 * np.pi) - np.pi
        mask = (np.abs(diff) <= _HALF) & (r <= C.MAX_RANGE) & (r > C.CELL * 0.7)
        if not mask.any():
            return
        cum = np.concatenate([[0.0], np.cumsum(proba[:C.DIST_BINS])])
        h = C.CELL * 0.6
        rm = r[mask]
        f_hi = np.interp(rm + h, _EDGES, cum)
        f_lo = np.interp(rm - h, _EDGES, cum)
        p_occ = f_hi - f_lo
        p_beyond = 1.0 - f_hi
        g = np.exp(-0.5 * (diff[mask] / _SIGMA) ** 2)
        delta = g * (C.L_OCC * p_occ - C.L_FREE * p_beyond)
        sub = self.L[r0:r1, c0:c1]
        sub[mask] = np.clip(sub[mask] + delta, -C.L_CLAMP, C.L_CLAMP)

    def prob(self):
        return 1.0 / (1.0 + np.exp(-self.L))

    def known(self):
        return np.abs(self.L) > C.KNOWN_THRESHOLD

    def ternary(self):
        """-1 unknown, 0 free, 1 occupied."""
        t = np.full(self.L.shape, -1, dtype=np.int8)
        t[self.L < -C.KNOWN_THRESHOLD] = 0
        t[self.L > C.KNOWN_THRESHOLD] = 1
        return t


_CZ = (np.arange(C.MAP_LAYERS) + 0.5) * C.MAP_Z_CELL
_HALF3 = np.cos(np.radians(C.BEAM_HALF_ANGLE + 3.0))


class LogOddsMap3D:
    """Voxel occupancy map (10 cm cubes, 0..2 m) built from the 3D sonar."""

    def __init__(self):
        self.L = np.zeros((C.MAP_LAYERS, C.MAP_ROWS, C.MAP_COLS), dtype=np.float32)

    def update(self, x, y, z, pan_deg, tilt_deg, proba):
        yaw, pitch = np.radians(pan_deg), np.radians(tilt_deg)
        axis = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
        reach = C.MAX_RANGE + C.CELL
        c0, c1 = max(0, int((x - reach) // C.CELL)), min(C.MAP_COLS, int((x + reach) // C.CELL) + 1)
        r0, r1 = max(0, int((y - reach) // C.CELL)), min(C.MAP_ROWS, int((y + reach) // C.CELL) + 1)
        # Only the layers the cone can reach
        lo = np.sin(pitch - np.radians(C.BEAM_HALF_ANGLE + 3))
        hi = np.sin(pitch + np.radians(C.BEAM_HALF_ANGLE + 3))
        z_lo, z_hi = z + C.MAX_RANGE * min(lo, 0), z + C.MAX_RANGE * max(hi, 0)
        k0 = max(0, int(z_lo // C.MAP_Z_CELL))
        k1 = min(C.MAP_LAYERS, int(z_hi // C.MAP_Z_CELL) + 1)
        if k0 >= k1:
            return
        dx = _CX[None, None, c0:c1] - x
        dy = _CY[None, r0:r1, None] - y
        dz = _CZ[k0:k1, None, None] - z
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        cosang = (dx * axis[0] + dy * axis[1] + dz * axis[2]) / np.maximum(r, 1e-6)
        mask = (cosang >= _HALF3) & (r <= C.MAX_RANGE) & (r > C.CELL * 0.7)
        if not mask.any():
            return
        cum = np.concatenate([[0.0], np.cumsum(proba[:C.DIST_BINS])])
        h = C.CELL * 0.6
        rm = r[mask]
        f_hi = np.interp(rm + h, _EDGES, cum)
        f_lo = np.interp(rm - h, _EDGES, cum)
        ang = np.arccos(np.clip(cosang[mask], -1, 1))
        g = np.exp(-0.5 * (ang / _SIGMA) ** 2)
        delta = g * (C.L_OCC * (f_hi - f_lo) - C.L_FREE * (1.0 - f_hi))
        sub = self.L[k0:k1, r0:r1, c0:c1]
        sub[mask] = np.clip(sub[mask] + delta, -C.L_CLAMP, C.L_CLAMP)

    def footprint(self):
        """2D log-odds of what blocks the car (the layers below the car's height).

        Occupied if any low layer is occupied. Otherwise the most confident free value:
        the sensor cannot see the floor right in front of it, so one free layer is enough."""
        low = self.L[:C.FOOT_LAYERS]
        mx = low.max(axis=0)
        return np.where(mx > C.KNOWN_THRESHOLD, mx, low.min(axis=0))

    def mark_free(self, x, y, radius=C.ROBOT_RADIUS):
        """The car is standing here, so the cells under it are free."""
        r0, r1 = max(int((y - radius) // C.CELL), 0), int((y + radius) // C.CELL) + 1
        c0, c1 = max(int((x - radius) // C.CELL), 0), int((x + radius) // C.CELL) + 1
        cy = (np.arange(r0, r1) + 0.5) * C.CELL
        cx = (np.arange(c0, c1) + 0.5) * C.CELL
        under = np.hypot(cx[None, :] - x, cy[:, None] - y) <= radius - 4   # cell centres under the car
        sub = self.L[:C.FOOT_LAYERS, r0:r1, c0:c1]
        sub[:, under[:sub.shape[1], :sub.shape[2]]] = -C.L_CLAMP

    def mark_bump(self, x, y, contact_angles, radius=C.ROBOT_RADIUS):
        """The bumper touched something: mark the contact points as obstacles."""
        for ang in contact_angles:
            a = np.radians(ang)
            px, py = x + (radius + 6) * np.cos(a), y + (radius + 6) * np.sin(a)
            r, c = int(py // C.CELL), int(px // C.CELL)
            if 0 <= r < C.MAP_ROWS and 0 <= c < C.MAP_COLS:
                self.L[:C.FOOT_LAYERS, r, c] = C.L_CLAMP

    def column_max(self):
        """2D log-odds of 'something at any height' (for display)."""
        return self.L.max(axis=0)

    def height_map(self):
        """Top of the highest occupied voxel in each column, cm (0 where none)."""
        occ = self.L > C.KNOWN_THRESHOLD
        top = np.where(occ.any(0), (C.MAP_LAYERS - np.argmax(occ[::-1], axis=0)) * C.MAP_Z_CELL, 0)
        return top.astype(np.float32)

    def known(self):
        return np.abs(self.L) > C.KNOWN_THRESHOLD
