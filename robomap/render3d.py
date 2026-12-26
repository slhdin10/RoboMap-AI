"""Isometric 3D view of the map, rotatable with Q / E.

What is drawn:
  * voxels the 3D sonar found occupied, coloured by height;
  * obstacles only guessed by the completion model (purple, low blocks);
  * the floor, coloured by the AI map (free = teal, unseen = dark);
  * optional rescue layers: fire / smoke zones, exits, escape route.
"""

import math

import numpy as np
import pygame

from . import config as C

BG = (16, 19, 26)
ZS = C.MAP_Z_CELL / C.CELL          # height of one layer, in cell units
_STOPS = np.array([[60, 190, 200], [120, 220, 140], [245, 205, 80], [245, 140, 70], [230, 80, 90]], np.float32)


def height_color(z_cm):
    t = min(max(z_cm / 200.0, 0.0), 1.0) * (len(_STOPS) - 1)
    i = min(int(t), len(_STOPS) - 2)
    return _STOPS[i] + (_STOPS[i + 1] - _STOPS[i]) * (t - i)


HEIGHT_LUT = [tuple(int(v) for v in height_color(z)) for z in range(0, 261)]   # 1 cm steps


def _runs(col):
    """(start, end) index pairs of True runs in a 1D bool array."""
    d = np.diff(np.concatenate([[0], col.astype(np.int8), [0]]))
    return list(zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist()))


class IsoView:
    def __init__(self, width, height):
        self.w, self.h = width, height
        self.yaw = 35.0
        self._lut_key = None
        self.surface = pygame.Surface((width, height))

    # ------------------------------------------------------------------
    def _setup(self):
        key = (round(self.yaw, 2), self.w, self.h)
        if key == self._lut_key:
            return
        self._lut_key = key
        y = math.radians(self.yaw)
        self.cy_, self.sy_ = math.cos(y), math.sin(y)
        self.c30, self.s30 = math.cos(math.radians(30)), math.sin(math.radians(30))
        hc, hr = C.MAP_COLS / 2, C.MAP_ROWS / 2
        top = C.MAP_LAYERS * ZS
        corners = [self._uv(c, r) for c, r in [(0, 0), (C.MAP_COLS, 0), (0, C.MAP_ROWS), (C.MAP_COLS, C.MAP_ROWS)]]
        span_x = max(abs(u - v) for u, v in corners) * self.c30
        span_y = max(abs(u + v) for u, v in corners) * self.s30 + top * 0.5
        self.s = min(0.47 * self.w / span_x, 0.45 * self.h / span_y)
        self.ox, self.oy = self.w / 2, self.h / 2 + top * self.s * 0.22
        sx, sy = np.meshgrid(np.arange(self.w), np.arange(self.h))
        a = (sx - self.ox) / (self.s * self.c30)
        b = (sy - self.oy) / (self.s * self.s30)
        u, v = (a + b) / 2, (b - a) / 2
        c = u * self.cy_ + v * self.sy_ + hc
        r = -u * self.sy_ + v * self.cy_ + hr
        self.valid = ((c >= 0) & (c < C.MAP_COLS) & (r >= 0) & (r < C.MAP_ROWS)).T
        self.lut_c = np.clip(c, 0, C.MAP_COLS - 1).astype(np.int32).T
        self.lut_r = np.clip(r, 0, C.MAP_ROWS - 1).astype(np.int32).T
        self.grid_line = (((c % 1) < 0.06) | ((r % 1) < 0.06)).T

    def _uv(self, c, r):
        dc, dr = c - C.MAP_COLS / 2, r - C.MAP_ROWS / 2
        return dc * self.cy_ - dr * self.sy_, dc * self.sy_ + dr * self.cy_

    def project(self, c, r, z=0.0):
        u, v = self._uv(c, r)
        return (self.ox + (u - v) * self.s * self.c30,
                self.oy + (u + v) * self.s * self.s30 - z * self.s)

    # ------------------------------------------------------------------
    def _box(self, r, c, z0, z1, color, occ_cols):
        """Draw a cell-sized box from height z0 to z1 (in cell units)."""
        faces = [((0, 0), (1, 0), (0, -1)), ((1, 0), (1, 1), (1, 0)),
                 ((1, 1), (0, 1), (0, 1)), ((0, 1), (0, 0), (-1, 0))]
        for a0, a1, n in faces:
            nu = n[0] * self.cy_ - n[1] * self.sy_
            nv = n[0] * self.sy_ + n[1] * self.cy_
            if nu + nv <= 0:
                continue
            nb = occ_cols.get((r + n[1], c + n[0]))
            if nb is not None and nb[int(round(z0 / ZS)):int(round(z1 / ZS))].all():
                continue
            shade = 0.5 + 0.28 * (0.5 + 0.5 * (nu - nv) / 1.42)
            pts = [self.project(c + a0[0], r + a0[1], z0), self.project(c + a1[0], r + a1[1], z0),
                   self.project(c + a1[0], r + a1[1], z1), self.project(c + a0[0], r + a0[1], z1)]
            pygame.draw.polygon(self.surface, tuple(int(x) for x in color * shade), pts)
        top = [self.project(c + dx, r + dy, z1) for dx, dy in [(0, 0), (1, 0), (1, 1), (0, 1)]]
        pygame.draw.polygon(self.surface, tuple(int(x) for x in color), top)

    def render(self, occ3, floor_prob, seen2d, guessed2d=None, robot=None, rescue=None):
        """occ3: (layers, rows, cols) bool voxels to draw; floor_prob: 2D AI map."""
        self._setup()
        known_free = floor_prob < 0.5
        conf = np.clip(np.abs(floor_prob - 0.5) * 2, 0, 1)[..., None]
        free_col = np.array([150, 205, 190], np.float32)
        unk_col = np.array([42, 48, 60], np.float32)
        floor = unk_col + (free_col - unk_col) * conf
        dim = ~seen2d & known_free
        floor[dim] = unk_col + (floor[dim] - unk_col) * 0.45
        floor[~known_free] = [70, 60, 76]
        if rescue is not None:
            floor = rescue.tint_floor(floor)
        img = floor[self.lut_r, self.lut_c]
        img[self.grid_line] *= 0.82
        img[~self.valid] = BG
        pygame.surfarray.blit_array(self.surface, img.astype(np.uint8))

        # Columns to draw: sensed voxels + guessed footprints
        occ_cols = {}
        rows, cols = np.nonzero(occ3.any(axis=0))
        for r, c in zip(rows.tolist(), cols.tolist()):
            occ_cols[(r, c)] = occ3[:, r, c]
        guess = []
        if guessed2d is not None:
            gr, gc = np.nonzero(guessed2d & ~occ3.any(axis=0))
            guess = list(zip(gr.tolist(), gc.tolist()))
        items = [(k, False) for k in occ_cols] + [(k, True) for k in guess]
        if items:
            depth = [sum(self._uv(c + 0.5, r + 0.5)) for (r, c), _ in items]
            for i in np.argsort(depth):
                (r, c), guessed = items[i]
                if guessed:
                    self._box(r, c, 0, 2 * ZS, np.array([165, 115, 225], np.float32), occ_cols)
                    continue
                for k0, k1 in _runs(occ_cols[(r, c)]):
                    self._box(r, c, k0 * ZS, k1 * ZS, height_color(k1 * C.MAP_Z_CELL), occ_cols)

        if rescue is not None:
            rescue.draw_3d(self)
        if robot is not None:
            rc, rr = robot.x / C.CELL, robot.y / C.CELL
            body = [self.project(rc + dx, rr + dy, 0.9) for dx, dy in self._car_outline(robot.angle)]
            pygame.draw.polygon(self.surface, (60, 150, 255), body)
            pygame.draw.polygon(self.surface, (200, 225, 255), body, 1)
            a = math.radians(robot.angle)
            cx, cy = self.project(rc, rr, 1.2)
            hx, hy = self.project(rc + 2.4 * math.cos(a), rr + 2.4 * math.sin(a), 1.2)
            pygame.draw.line(self.surface, (255, 90, 80), (cx, cy), (hx, hy), 2)
        return self.surface

    @staticmethod
    def _car_outline(angle):
        a = math.radians(angle)
        ca, sa = math.cos(a), math.sin(a)
        L, W = 1.8, 1.1
        return [(ca * x - sa * y, sa * x + ca * y) for x, y in [(L, -W), (L, W), (-L, W), (-L, -W)]]
