"""Download the map: one ZIP with pictures, a 3D model and the raw data.

Contents of robomap_map_<date>.zip
  map_2d.png        top view: free / obstacle seen / obstacle guessed / unknown
                    (+ hazards, exits and escape route in rescue mode)
  map_3d.png        the isometric 3D view, large
  map_3d.obj/.mtl   3D model of the occupied voxels (metres), opens in Blender,
                    Windows 3D Viewer, MeshLab, online OBJ viewers...
  map_data.npz      numpy arrays: ai_prob (rows x cols), occupied3d (layers x rows x cols), seen
  map_info.json     sizes, units, legend, scene summary
"""

import io
import json
import os
import time
import zipfile

import numpy as np
import pygame
from PIL import Image, ImageDraw

from . import config as C
from .render3d import HEIGHT_LUT, IsoView

BANDS = [(0, 40), (40, 80), (80, 120), (120, 160), (160, 260)]   # cm, one material per band


def _obj(occ3, guessed):
    """Exposed faces of the voxels as an OBJ mesh (+ MTL)."""
    L, R, Cc = occ3.shape
    s, sz = C.CELL / 100.0, C.MAP_Z_CELL / 100.0
    verts, faces = [], {}
    vidx = {}

    def v(x, y, z):
        key = (x, y, z)
        if key not in vidx:
            vidx[key] = len(verts) + 1
            # OBJ is y-up: x = east, y = height, z = south
            verts.append(f"v {x * s:.2f} {z * sz:.2f} {y * s:.2f}")
        return vidx[key]

    def add(mat, quad):
        faces.setdefault(mat, []).append("f " + " ".join(str(v(*p)) for p in quad))

    def solid(k, r, c):
        return 0 <= k < L and 0 <= r < R and 0 <= c < Cc and occ3[k, r, c]

    ks, rs, cs = np.nonzero(occ3)
    for k, r, c in zip(ks.tolist(), rs.tolist(), cs.tolist()):
        z_cm = (k + 1) * C.MAP_Z_CELL
        mat = next(i for i, (a, b) in enumerate(BANDS) if a <= z_cm < b or i == len(BANDS) - 1)
        mat = f"h{mat}"
        x0, x1, y0, y1, z0, z1 = c, c + 1, r, r + 1, k, k + 1
        if not solid(k + 1, r, c):
            add(mat, [(x0, y0, z1), (x0, y1, z1), (x1, y1, z1), (x1, y0, z1)])
        if not solid(k - 1, r, c):
            add(mat, [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)])
        if not solid(k, r - 1, c):
            add(mat, [(x0, y0, z0), (x0, y0, z1), (x1, y0, z1), (x1, y0, z0)])
        if not solid(k, r + 1, c):
            add(mat, [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)])
        if not solid(k, r, c - 1):
            add(mat, [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)])
        if not solid(k, r, c + 1):
            add(mat, [(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)])
    if guessed is not None:                       # obstacles only guessed by the AI: low purple blocks
        for r, c in zip(*[a.tolist() for a in np.nonzero(guessed & ~occ3.any(axis=0))]):
            x0, x1, y0, y1 = c, c + 1, r, r + 1
            add("guessed", [(x0, y0, 2), (x0, y1, 2), (x1, y1, 2), (x1, y0, 2)])
            add("guessed", [(x0, y0, 0), (x0, y0, 2), (x1, y0, 2), (x1, y0, 0)])
            add("guessed", [(x0, y1, 0), (x1, y1, 0), (x1, y1, 2), (x0, y1, 2)])
            add("guessed", [(x0, y0, 0), (x0, y1, 0), (x0, y1, 2), (x0, y0, 2)])
            add("guessed", [(x1, y0, 0), (x1, y0, 2), (x1, y1, 2), (x1, y1, 0)])
    # floor
    add("floor", [(0, 0, 0), (0, R, 0), (Cc, R, 0), (Cc, 0, 0)])

    mtl = []
    for i, (a, b) in enumerate(BANDS):
        col = HEIGHT_LUT[min((a + b) // 2, 260)]
        mtl.append(f"newmtl h{i}\nKd {col[0] / 255:.3f} {col[1] / 255:.3f} {col[2] / 255:.3f}\n")
    mtl.append("newmtl guessed\nKd 0.647 0.451 0.882\n")
    mtl.append("newmtl floor\nKd 0.85 0.87 0.9\n")
    obj = ["# RoboMap AI map - units: metres, y = height", "mtllib map_3d.mtl"] + verts
    for mat, fs in faces.items():
        obj.append(f"usemtl {mat}")
        obj.extend(fs)
    return "\n".join(obj) + "\n", "\n".join(mtl)


def _map_2d(prob, seen, rescue, px=8):
    conf = np.clip(np.abs(prob - 0.5) * 2, 0, 1)[..., None]
    unk = np.array([60, 66, 80], np.float32)
    free = np.array([215, 238, 230], np.float32)
    occ = np.where(seen[..., None], np.array([245, 150, 70], np.float32), np.array([170, 120, 230], np.float32))
    rgb = unk + (np.where((prob > 0.5)[..., None], occ, free) - unk) * conf
    img = Image.fromarray(rgb.astype(np.uint8)).resize((prob.shape[1] * px, prob.shape[0] * px), Image.NEAREST)
    canvas = Image.new("RGB", (img.width, img.height + 40), (22, 26, 34))
    canvas.paste(img, (0, 0))
    d = ImageDraw.Draw(canvas, "RGBA")
    k = px / C.CELL
    if rescue is not None:
        from .rescue import KIND_COLORS
        for h in rescue.world.hazards:
            col = KIND_COLORS.get(h["kind"], (230, 120, 200))
            r = h["r"] * k
            d.ellipse([h["x"] * k - r, h["y"] * k - r, h["x"] * k + r, h["y"] * k + r], fill=col + (90,))
        for rt in rescue.best.values():
            pts = [((c + 0.5) * px, (rr + 0.5) * px) for rr, c in rt["cells"]]
            if len(pts) > 1:
                d.line(pts, fill=(40, 200, 120, 255), width=5)
        for e in rescue.world.exits:
            col = {"open": (40, 200, 120), "blocked": (220, 60, 60), "unknown": (240, 180, 50)}[e["status"]]
            d.rectangle([e["x"] * k - 8, e["y"] * k - 8, e["x"] * k + 8, e["y"] * k + 8], fill=col, outline=(255, 255, 255))
    x = 10
    for label, col in [("free", (215, 238, 230)), ("obstacle seen", (245, 150, 70)),
                       ("obstacle guessed", (170, 120, 230)), ("unknown", (60, 66, 80))] + \
            ([("escape route", (40, 200, 120)), ("fire", (240, 80, 50))] if rescue is not None else []):
        d.rectangle([x, img.height + 13, x + 14, img.height + 27], fill=col)
        d.text((x + 18, img.height + 13), label, fill=(225, 230, 238))
        x += 30 + int(d.textlength(label))
    return canvas


def export_map(occ3, prob, seen, guessed, robot=None, rescue=None, title="map", out_dir="exports"):
    """Write the ZIP and return its path."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, time.strftime("robomap_map_%Y%m%d_%H%M%S.zip"))
    view = IsoView(1600, 1100)
    surf = view.render(occ3, prob, seen, guessed, robot, rescue)
    png3d = io.BytesIO()
    Image.frombytes("RGB", surf.get_size(), pygame.image.tobytes(surf, "RGB")).save(png3d, "PNG")
    png2d = io.BytesIO()
    _map_2d(prob, seen, rescue).save(png2d, "PNG")
    obj, mtl = _obj(occ3, guessed)
    data = io.BytesIO()
    np.savez_compressed(data, ai_prob=prob.astype(np.float32), occupied3d=occ3, seen=seen)
    info = {"title": title, "cell_cm": C.CELL, "layer_cm": C.MAP_Z_CELL, "rows": int(prob.shape[0]),
            "cols": int(prob.shape[1]), "layers": int(occ3.shape[0]),
            "ai_prob": "probability that a cell blocks the car (0 = free, 1 = obstacle)",
            "occupied3d": "voxels the 3D ultrasonic sensor found occupied, [layer, row, col], layer 0 = 0-10 cm",
            "obj": "metres, y axis = height"}
    if rescue is not None:
        info["scene"] = {"type": rescue.scene.scene_type, "danger": rescue.scene.danger_level,
                         "summary": rescue.scene.summary, "recommendations": rescue.scene.recommendations,
                         "routes": [{k: v for k, v in r.items() if k != "cells"} for r in rescue.best.values()]}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("map_2d.png", png2d.getvalue())
        z.writestr("map_3d.png", png3d.getvalue())
        z.writestr("map_3d.obj", obj)
        z.writestr("map_3d.mtl", mtl)
        z.writestr("map_data.npz", data.getvalue())
        z.writestr("map_info.json", json.dumps(info, ensure_ascii=False, indent=1))
        z.writestr("README.txt", __doc__)
    return path
