"""Rescue assistant: read photos of a dangerous place and plan the way out.

    python -m robomap.rescue photo1.jpg [photo2.jpg ...]     # analyse with Claude (vision)
    python -m robomap.rescue photo.jpg --offline             # rough local analysis, no AI
    python -m robomap.rescue --demo                          # built-in burning-house example

For each run it writes, in ./rescue_out/ (or --out):
  * scene.json       the analysis (hazards, exits, people, furniture, advice) + the routes;
  * plan.png         top view with hazard zones, exits and the safest escape route;
  * photo_N.png      each photo with the hazards / exits it found boxed in;
  * report.html      everything on one page, ready to show.
Then  `python main.py --scenario rescue_out/scene.json`  lets the car explore that place:
the room is rebuilt in the simulator, and the escape route is recomputed live on the
map the car builds with its ultrasonic sensor.
"""

from __future__ import annotations

import argparse
import base64
import heapq
import html
import io
import json
import math
import os
from typing import List, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pydantic import BaseModel, Field

from . import config as C

MODEL = "claude-opus-5-6"
MAX_EDGE, MAX_TOKENS_IMG = 2576, 4784      # Claude's high-resolution image limits

# ----------------------------------------------------------------------
# What we ask Claude to return (structured output)
# ----------------------------------------------------------------------
HazardKind = Literal["fire", "smoke", "collapse", "debris", "water", "electrical", "gas", "hole", "other"]


class ImageBox(BaseModel):
    image_index: int = Field(description="1-based index of the photo")
    x0: int
    y0: int
    x1: int
    y1: int


class Hazard(BaseModel):
    kind: HazardKind
    description: str
    severity: int = Field(description="1 (minor) to 5 (deadly)")
    plan_x: float = Field(description="centre on the top-view plan, metres")
    plan_y: float
    radius_m: float = Field(description="radius of the dangerous zone, metres")
    boxes: List[ImageBox] = Field(description="where it is visible in the photos, pixel boxes")


class Exit(BaseModel):
    kind: Literal["door", "window", "stairs", "corridor", "opening"]
    description: str
    status: Literal["open", "blocked", "unknown"]
    seen_in_photo: bool = Field(description="false when the exit is not visible but implied, e.g. the way the photographer came in")
    plan_x: float
    plan_y: float
    boxes: List[ImageBox]


class Obstacle(BaseModel):
    label: str
    plan_x: float = Field(description="centre, metres")
    plan_y: float
    width_m: float
    depth_m: float
    height_m: float


class Person(BaseModel):
    description: str
    plan_x: float
    plan_y: float
    boxes: List[ImageBox]


class SceneAnalysis(BaseModel):
    scene_type: str = Field(description="e.g. burning house, abandoned hotel corridor")
    summary: str
    danger_level: int = Field(description="1 (safe) to 5 (extreme)")
    room_width_m: float = Field(description="top-view size of the area shown, along x")
    room_depth_m: float = Field(description="along y")
    camera_x: float = Field(description="where the photographer stood on the plan, metres")
    camera_y: float
    obstacles: List[Obstacle]
    hazards: List[Hazard]
    exits: List[Exit]
    people: List[Person]
    recommendations: List[str] = Field(description="ordered, concrete steps to get out: which exit, which side to walk, what to avoid")
    robot_mission: List[str] = Field(description="what a small ultrasonic scouting robot should check first")


SYSTEM = """You are the vision module of a small rescue robot. People send you photos of dangerous \
places: a house on fire, an abandoned hotel, a collapsed building. From the photos you build a \
top-view plan of the area and help get people out safely.

Your main job is the WAYS OUT. List every way out of the area: doors (open, closed or ajar), \
doorways, corridors that continue, stairs, windows a person could use, EXIT signs (the exit is \
under or next to the sign). Also add the way the photographer came in (usually behind the camera) \
with seen_in_photo=false. Hazards matter only because the routes must avoid them.

Coordinates:
- The plan is a top view in metres. Origin (0, 0) is the top-left corner of the area, x grows to \
the right, y grows downwards. Estimate room_width_m and room_depth_m from visible cues (doors are \
about 0.9 m wide and 2 m high, ceilings about 2.5 m).
- Put exits on or near the edges of the plan, where they really are relative to the camera.
- Image boxes are absolute pixel coordinates (x0, y0, x1, y1) in the photo as you receive it, \
origin top-left. Give one box per photo where the item is visible; an empty list if it is not \
visible in any photo.

Be honest about uncertainty: if you cannot see an exit, say so in the recommendations and do not \
invent one; mark an exit "unknown" when you cannot tell whether it is passable. Never put people at \
risk with advice that requires crossing fire or unstable structures. Write descriptions, summary and \
recommendations in {language}."""


# ----------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------
def resized_size(width, height, max_edge=MAX_EDGE, max_tokens=MAX_TOKENS_IMG):
    """The size Claude would resize an image to; we resize ourselves so boxes match."""
    def fits(w, h):
        return (math.ceil(w / 28) * 28 <= max_edge and math.ceil(h / 28) * 28 <= max_edge
                and math.ceil(w / 28) * math.ceil(h / 28) <= max_tokens)
    if fits(width, height):
        return width, height
    if height > width:
        h, w = resized_size(height, width, max_edge, max_tokens)
        return w, h
    aspect = width / height
    lo, hi = 1, width
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


def load_photo(path):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = resized_size(*img.size)
    if (w, h) != img.size:
        img = img.resize((w, h), Image.LANCZOS)
    return img


def _jpeg_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.standard_b64encode(buf.getvalue()).decode("ascii")


# ----------------------------------------------------------------------
# Analysis with Claude
# ----------------------------------------------------------------------
def analyse_with_claude(photos, language="French", note=""):
    import anthropic
    try:
        client = anthropic.Anthropic()
    except anthropic.AnthropicError as e:      # no API key / no `ant auth login` profile
        raise SystemExit(f"No Claude credentials ({e}). Run `ant auth login` or set ANTHROPIC_API_KEY.")
    content = []
    for i, img in enumerate(photos, 1):
        content.append({"type": "text", "text": f"Photo {i} ({img.width}x{img.height} px):"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                     "data": _jpeg_b64(img)}})
    content.append({"type": "text", "text": "Analyse these photos and build the rescue plan."
                    + (f" Extra information from the team: {note}" if note else "")})
    last_error = None
    for _ in range(2):          # one retry if the output did not match the schema
        try:
            response = client.beta.messages.parse(
                model=MODEL,
                max_tokens=16000,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": "high"},
                system=SYSTEM.format(language=language),
                messages=[{"role": "user", "content": content}],
                output_format=SceneAnalysis,
            )
        except anthropic.AuthenticationError:
            raise SystemExit("No valid Claude credentials. Run `ant auth login` or set ANTHROPIC_API_KEY, "
                             "or use --offline.")
        except anthropic.RateLimitError:
            raise SystemExit("Claude API rate limit reached. Wait a minute and try again.")
        except anthropic.APIStatusError as e:
            raise SystemExit(f"Claude API error ({e.status_code}): {e.message}")
        except anthropic.APIConnectionError:
            raise SystemExit("Cannot reach the Claude API (network). Use --offline for a local analysis.")
        except TypeError as e:       # the SDK found no credentials at all
            raise SystemExit(f"No Claude credentials: run `ant auth login` or set ANTHROPIC_API_KEY ({e}).")
        except ValueError as e:      # JSON / validation problem in the reply
            last_error = e
            continue
        if response.stop_reason == "refusal":
            raise SystemExit("The model declined to analyse these photos.")
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            last_error = RuntimeError(f"no usable output ({response.stop_reason})")
            continue
        return response.parsed_output
    raise SystemExit(f"Analysis failed: {last_error}")


# ----------------------------------------------------------------------
# Offline fallback: colour-based fire / smoke detection, very rough plan
# ----------------------------------------------------------------------
def analyse_offline(photos, language="French"):
    """No AI: find ways out (EXIT signs, doors, doorways, windows) and fire/smoke with simple image rules,
    place them with a level-camera model, and add the way the photographer came in."""
    from .photo_exits import analyse_image
    B = ImageBox
    img = photos[0]
    r = analyse_image(img)
    items = [("door", d) for d in r["doors"]] + [("window", d) for d in r["windows"]] + \
            [("sign", d) for d in r["signs"]] + [("hazard", d) for d in r["hazards"]]
    zmax = max([d["z"] for _, d in items] or [1.0])
    if zmax > 6.5:                                   # a single room photo rarely shows more than ~6.5 m
        for _, d in items:
            d["x"], d["z"] = d["x"] * 6.5 / zmax, d["z"] * 6.5 / zmax
    xs = [d["x"] for _, d in items] or [0.0]
    zs = [d["z"] for _, d in items] or [3.0]
    left = min(min(xs) - 0.4, -1.5)
    right = max(max(xs) + 0.4, 1.5)
    far = max(max(zs) + 0.3, 3.0)
    cam_x, cam_y = -left, far + 0.6
    width, depth = right - left, far + 1.0

    def to_plan(d):
        return round(d["x"] - left, 2), round(cam_y - d["z"], 2)

    def snap(px, py):
        """Put an exit on the nearest wall (left, right or far wall; the near wall is behind the camera)."""
        dist = {"left": px, "right": width - px, "far": py}
        side = min(dist, key=dist.get)
        if side == "left":
            return 0.0, py, "à gauche"
        if side == "right":
            return width, py, "à droite"
        return px, 0.0, "en face"

    hazards = []
    for d in sorted(r["hazards"], key=lambda d: -d["area"])[:8]:
        px, py = to_plan(d)
        fire = d["kind"] == "fire"
        hazards.append(Hazard(kind=d["kind"], severity=4 if fire else 2,
                              description="flammes" if fire else "fumée sous le plafond",
                              plan_x=px, plan_y=py, radius_m=round(min(d["r"], 1.5) if fire else 1.5, 2),
                              boxes=[B(image_index=1, x0=d["x0"], y0=d["y0"], x1=d["x1"], y1=d["y1"])]))

    def near_fire(px, py):
        return any(h.kind == "fire" and math.hypot(h.plan_x - px, h.plan_y - py) < h.radius_m + 0.7 for h in hazards)

    exits = []
    used_doors = set()
    for s_ in r["signs"]:
        # the door under the sign, if we found one, else the wall under the sign
        best = None
        for i, d in enumerate(r["doors"]):
            if d["x0"] - 0.05 * img.width <= (s_["x0"] + s_["x1"]) / 2 <= d["x1"] + 0.05 * img.width:
                best = i
        boxes = [B(image_index=1, x0=s_["x0"], y0=s_["y0"], x1=s_["x1"], y1=s_["y1"])]
        if best is not None:
            used_doors.add(best)
            d = r["doors"][best]
            boxes.append(B(image_index=1, x0=d["x0"], y0=d["y0"], x1=d["x1"], y1=d["y1"]))
            px, py = to_plan(d)
        else:
            px, py = to_plan(s_)
        px, py, where = snap(px, py)
        status = "blocked" if near_fire(px, py) else "open"
        exits.append(Exit(kind="door", description=f"sortie de secours (panneau EXIT) {where}", status=status,
                          seen_in_photo=True, plan_x=px, plan_y=py, boxes=boxes))
    for i, d in enumerate(r["doors"]):
        if i in used_doors:
            continue
        px, py, where = snap(*to_plan(d))
        status = "blocked" if near_fire(px, py) else ("open" if d["dark"] else "unknown")
        exits.append(Exit(kind="door", description=("passage ouvert " if d["dark"] else "porte ") + where,
                          status=status, seen_in_photo=True, plan_x=px, plan_y=py,
                          boxes=[B(image_index=1, x0=d["x0"], y0=d["y0"], x1=d["x1"], y1=d["y1"])]))
    for d in r["windows"]:
        px, py, where = snap(*to_plan(d))
        exits.append(Exit(kind="window", description=f"fenêtre {where} (si rez-de-chaussée)",
                          status="blocked" if near_fire(px, py) else "unknown", seen_in_photo=True,
                          plan_x=px, plan_y=py,
                          boxes=[B(image_index=1, x0=d["x0"], y0=d["y0"], x1=d["x1"], y1=d["y1"])]))
    exits.append(Exit(kind="door", description="par où vous êtes entré (derrière vous, pas visible)",
                      status="unknown", seen_in_photo=False, plan_x=round(cam_x, 2), plan_y=round(depth, 2), boxes=[]))
    fire = any(h.kind == "fire" for h in hazards)
    return SceneAnalysis(
        scene_type="analyse locale (sans IA vision)",
        summary=("Analyse hors ligne : sorties repérées par des règles simples (panneaux EXIT, portes, fenêtres) "
                 "et feu/fumée par couleur. Distances approximatives. Pour un vrai plan, utilisez l'analyse Claude."),
        danger_level=4 if fire else 2,
        room_width_m=round(width, 2), room_depth_m=round(depth, 2), camera_x=round(cam_x, 2), camera_y=round(cam_y, 2),
        obstacles=[], hazards=hazards, exits=exits, people=[],
        recommendations=["Rester bas : la fumée monte.", "Suivre le chemin 1 ; s'il est bloqué, le chemin 2."],
        robot_mission=["Aller jusqu'aux sorties pour confirmer qu'elles sont praticables."])


# ----------------------------------------------------------------------
# Built-in example
# ----------------------------------------------------------------------
def demo_scene():
    B = lambda i, x0, y0, x1, y1: ImageBox(image_index=i, x0=x0, y0=y0, x1=x1, y1=y1)  # noqa: E731
    return SceneAnalysis(
        scene_type="maison en feu (exemple intégré)",
        summary="Salon d'une maison : feu actif près du canapé et de la cuisine ouverte, fumée au plafond. "
                "Une personne est signalée près de la fenêtre de gauche.",
        danger_level=4, room_width_m=9.0, room_depth_m=6.5, camera_x=4.5, camera_y=6.2,
        obstacles=[Obstacle(label="canapé", plan_x=5.2, plan_y=2.6, width_m=2.2, depth_m=0.9, height_m=0.8),
                   Obstacle(label="table", plan_x=2.4, plan_y=3.8, width_m=1.4, depth_m=0.9, height_m=0.75),
                   Obstacle(label="plan de travail cuisine", plan_x=7.6, plan_y=1.0, width_m=2.4, depth_m=0.6, height_m=0.9),
                   Obstacle(label="armoire", plan_x=0.6, plan_y=1.0, width_m=0.6, depth_m=1.4, height_m=2.0),
                   Obstacle(label="cloison", plan_x=6.0, plan_y=4.6, width_m=0.15, depth_m=2.2, height_m=2.5)],
        hazards=[Hazard(kind="fire", description="feu actif sur le canapé", severity=5, plan_x=5.4, plan_y=2.4,
                        radius_m=1.2, boxes=[B(1, 420, 260, 700, 470)]),
                 Hazard(kind="fire", description="flammes dans la cuisine", severity=4, plan_x=7.8, plan_y=1.3,
                        radius_m=1.0, boxes=[B(1, 760, 150, 960, 380)]),
                 Hazard(kind="smoke", description="fumée épaisse au plafond", severity=3, plan_x=5.5, plan_y=2.0,
                        radius_m=2.6, boxes=[B(1, 200, 0, 1000, 180)]),
                 Hazard(kind="debris", description="débris tombés du plafond", severity=3, plan_x=3.4, plan_y=1.6,
                        radius_m=0.6, boxes=[B(1, 300, 330, 410, 430)])],
        exits=[Exit(kind="door", description="porte d'entrée", status="open", seen_in_photo=True, plan_x=0.0, plan_y=5.2, boxes=[]),
               Exit(kind="door", description="porte vers la cuisine / jardin", status="blocked", seen_in_photo=True,
                    plan_x=9.0, plan_y=1.8, boxes=[B(1, 960, 160, 1060, 420)]),
               Exit(kind="window", description="grande fenêtre côté rue", status="unknown", seen_in_photo=True,
                    plan_x=1.5, plan_y=0.0, boxes=[B(1, 60, 80, 220, 300)])],
        people=[Person(description="personne signalée près de la fenêtre", plan_x=1.6, plan_y=1.2, boxes=[])],
        recommendations=["Sortir par la porte d'entrée (ouest), en longeant le mur sud, loin du canapé en feu.",
                         "Rester accroupi : la fumée est concentrée sous le plafond.",
                         "Ne pas utiliser la porte de la cuisine : elle est derrière les flammes.",
                         "Évacuer d'abord la personne près de la fenêtre en contournant la table par le sud."],
        robot_mission=["Confirmer que le passage entre la table et la cloison est libre.",
                       "Mesurer la distance entre le canapé en feu et le chemin d'évacuation.",
                       "Vérifier si la fenêtre côté rue est accessible."])


# ----------------------------------------------------------------------
# Plan + escape routes
# ----------------------------------------------------------------------
HAZARD_RULES = {      # kind: (blocks the core?, cost multiplier in the halo)
    "fire": (True, 40.0), "collapse": (True, 30.0), "hole": (True, 30.0), "gas": (False, 25.0),
    "electrical": (False, 15.0), "smoke": (False, 6.0), "debris": (False, 5.0), "water": (False, 3.0),
    "other": (False, 5.0)}


class Plan:
    """Scene converted to the simulator's frame (cm, 10 cm cells)."""

    def __init__(self, scene: SceneAnalysis):
        self.scene = scene
        inner_w, inner_h = C.WORLD_W - 2 * C.WALL_THICKNESS, C.WORLD_H - 2 * C.WALL_THICKNESS
        self.scale = min(inner_w / max(scene.room_width_m, 1.0), inner_h / max(scene.room_depth_m, 1.0), 100.0)
        self.ox = (C.WORLD_W - scene.room_width_m * self.scale) / 2
        self.oy = (C.WORLD_H - scene.room_depth_m * self.scale) / 2

    def to_world(self, px, py):
        return self.ox + px * self.scale, self.oy + py * self.scale

    def cell(self, px, py):
        x, y = self.to_world(px, py)
        return (int(np.clip(y // C.CELL, 1, C.MAP_ROWS - 2)), int(np.clip(x // C.CELL, 1, C.MAP_COLS - 2)))

    # -- grids ---------------------------------------------------------
    def hazard_cost(self):
        """(cost multiplier grid >= 1, blocked grid) from the hazards."""
        cost = np.ones((C.MAP_ROWS, C.MAP_COLS), np.float32)
        blocked = np.zeros(cost.shape, bool)
        rr, cc = np.mgrid[0:C.MAP_ROWS, 0:C.MAP_COLS]
        for h in self.scene.hazards:
            x, y = self.to_world(h.plan_x, h.plan_y)
            d = np.hypot((cc + 0.5) * C.CELL - x, (rr + 0.5) * C.CELL - y)
            rad = max(h.radius_m * self.scale, 30.0)
            core, mult = HAZARD_RULES.get(h.kind, (False, 5.0))
            mult *= h.severity / 3.0
            halo = np.clip(1 - (d - rad) / (rad + 60), 0, 1)
            cost += mult * np.where(d <= rad, 1.0, halo ** 2)
            if core:
                blocked |= d <= rad * 0.75
        return cost, blocked

    def exit_cells(self):
        out = []
        for e in self.scene.exits:
            if e.status == "blocked":
                continue
            out.append((self.cell(e.plan_x, e.plan_y), e))
        return out

    def starts(self):
        if self.scene.people:
            return [(self.cell(p.plan_x, p.plan_y), p.description) for p in self.scene.people]
        return [(self.cell(self.scene.camera_x, self.scene.camera_y), "photographer position")]

    def world(self):
        """Rebuild the place in the simulator: walls with door gaps, furniture."""
        from .world import World, box
        t = C.WALL_THICKNESS
        x0, y0 = self.ox - t, self.oy - t
        x1, y1 = self.ox + self.scene.room_width_m * self.scale, self.oy + self.scene.room_depth_m * self.scale
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(C.WORLD_W - t, x1), min(C.WORLD_H - t, y1)
        segs = {"top": [(x0, y0, x1 - x0 + t, t)], "bottom": [(x0, y1, x1 - x0 + t, t)],
                "left": [(x0, y0, t, y1 - y0 + t)], "right": [(x1, y0, t, y1 - y0 + t)]}
        exits = []
        for e in self.scene.exits:
            ex, ey = self.to_world(e.plan_x, e.plan_y)
            side = min([("left", abs(ex - x0)), ("right", abs(ex - x1)), ("top", abs(ey - y0)),
                        ("bottom", abs(ey - y1))], key=lambda s: s[1])[0]
            gap = 0.9 * self.scale if e.kind != "window" else 0.0   # windows are not walkable gaps
            exits.append({"x": ex, "y": ey, "kind": e.kind, "status": e.status, "label": e.description,
                          "side": side})
            if gap <= 0 or e.status == "blocked":
                continue
            new = []
            for (sx, sy, sw, sh) in segs[side]:
                if side in ("top", "bottom"):
                    a, b = ex - gap / 2, ex + gap / 2
                    if b <= sx or a >= sx + sw:
                        new.append((sx, sy, sw, sh)); continue
                    if a > sx: new.append((sx, sy, a - sx, sh))
                    if b < sx + sw: new.append((b, sy, sx + sw - b, sh))
                else:
                    a, b = ey - gap / 2, ey + gap / 2
                    if b <= sy or a >= sy + sh:
                        new.append((sx, sy, sw, sh)); continue
                    if a > sy: new.append((sx, sy, sw, a - sy))
                    if b < sy + sh: new.append((sx, b, sw, sy + sh - b))
            segs[side] = new
        prims = [box(*s, label="wall") for v in segs.values() for s in v]
        # outside the room is solid
        for (bx, by, bw, bh) in [(0, 0, C.WORLD_W, y0), (0, y1 + t, C.WORLD_W, C.WORLD_H - y1 - t),
                                 (0, 0, x0, C.WORLD_H), (x1 + t, 0, C.WORLD_W - x1 - t, C.WORLD_H)]:
            if bw > 1 and bh > 1:
                prims.append(box(bx, by, bw, bh, label="outside"))
        for o in self.scene.obstacles:
            cx, cy = self.to_world(o.plan_x, o.plan_y)
            w, d = max(o.width_m * self.scale, 8), max(o.depth_m * self.scale, 8)
            prims.append(box(cx - w / 2, cy - d / 2, w, d, 0, min(o.height_m * 100, C.WORLD_Z), o.label))
        hazards = []
        for h in self.scene.hazards:
            hx, hy = self.to_world(h.plan_x, h.plan_y)
            hazards.append({"x": hx, "y": hy, "r": max(h.radius_m * self.scale, 30.0), "kind": h.kind,
                            "severity": h.severity, "label": h.description})
        return World(prims, hazards=hazards, exits=exits, name=self.scene.scene_type)


def plan_routes(occ_prob, plan: Plan, known=None):
    """Safest path from every start to every usable exit (Dijkstra on cost = length x danger).

    occ_prob: 2D probability that a cell is blocked (ground truth, or the car's AI map).
    known: optional bool grid; unknown cells cost a bit more (we have not seen them).
    """
    from scipy import ndimage
    cost, blocked = plan.hazard_cost()
    walls = ndimage.binary_dilation(occ_prob > 0.5, iterations=1)
    if known is not None:
        cost = cost * np.where(known, 1.0, 1.6)
    routes = []
    for start, who in plan.starts():
        for goal, ex in plan.exit_cells():
            path, total = _dijkstra(cost, walls | blocked, start, goal)
            if path:
                penalty = ((1.3 if ex.status == "unknown" else 1.0) * (2.0 if ex.kind == "window" else 1.0)
                           * (2.5 if not ex.seen_in_photo else 1.0))
                routes.append({"score": round(total * penalty, 1), "from": who, "exit": ex.description, "exit_kind": ex.kind,
                               "exit_status": ex.status, "seen": ex.seen_in_photo, "cells": path,
                               "exit_cell": goal, "start_cell": start,
                               "length_m": round(len(path) * C.CELL / plan.scale, 1),
                               "risk": round(total / max(len(path), 1), 2)})
    routes.sort(key=lambda r: (r["from"], r["score"]))
    return routes


def ways_out(routes, plan, n=3):
    """The n best routes to different exits from the first start (the person or the photographer),
    each with a sentence that says where to go."""
    if not routes:
        return []
    first = routes[0]["from"]
    out, seen = [], set()
    for r in sorted(routes, key=lambda r: (not r.get("seen", True), r["score"])):   # seen exits first
        if r["from"] != first or r["exit"] in seen:
            continue
        seen.add(r["exit"])
        out.append(dict(r, text=describe_route(r, plan)))
        if len(out) == n:
            break
    return out


def describe_route(r, plan):
    (sr, sc), (er, ec) = r["start_cell"], r["exit_cell"]
    dx, dy = ec - sc, er - sr                       # plan: camera looks towards -y
    ang = math.degrees(math.atan2(dx, -dy))
    if abs(ang) < 30:
        where = "devant vous"
    elif abs(ang) > 150:
        where = "derrière vous"
    else:
        where = ("à droite" if ang > 0 else "à gauche") + (" devant" if abs(ang) < 75 else "")
    kind = {"door": "porte", "window": "fenêtre", "stairs": "escalier", "corridor": "couloir",
            "opening": "passage"}.get(r["exit_kind"], r["exit_kind"])
    txt = f"{r['exit']} — {kind} {where}, {r['length_m']} m"
    # closest approach to a fire / blocking hazard
    worst = None
    for h in plan.scene.hazards:
        if h.kind == "smoke":
            continue
        hx, hy = plan.to_world(h.plan_x, h.plan_y)
        dmin = min(math.hypot((c + 0.5) * C.CELL - hx, (rr + 0.5) * C.CELL - hy) for rr, c in r["cells"])
        m = max(0.0, dmin / plan.scale - h.radius_m)
        if worst is None or m < worst[0]:
            worst = (m, h)
    if worst is not None:
        word = {"fire": "du feu", "collapse": "de l'effondrement", "debris": "des débris"}.get(worst[1].kind, "du danger")
        txt += f". Reste à {worst[0]:.1f} m {word}"
    if r["exit_status"] == "unknown":
        txt += ". À vérifier (porte fermée ?)" if r["exit_kind"] == "door" else ". À vérifier"
    if not r.get("seen", True):
        txt += ". Sortie supposée, pas visible sur la photo"
    return txt


def _dijkstra(cost, blocked, start, goal):
    rows, cols = cost.shape
    blocked = blocked.copy()
    for (r, c) in (start, goal):                       # always allow the endpoints
        blocked[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = False
    dist = np.full(cost.shape, np.inf)
    prev = {}
    dist[start] = 0
    heap = [(0.0, start)]
    steps = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    while heap:
        d, cur = heapq.heappop(heap)
        if cur == goal:
            break
        if d > dist[cur]:
            continue
        for dr, dc, w in steps:
            n = (cur[0] + dr, cur[1] + dc)
            if 0 <= n[0] < rows and 0 <= n[1] < cols and not blocked[n]:
                nd = d + w * cost[n]
                if nd < dist[n]:
                    dist[n] = nd
                    prev[n] = cur
                    heapq.heappush(heap, (nd, n))
    if not np.isfinite(dist[goal]):
        return None, np.inf
    path, cur = [], goal
    while cur != start:
        path.append(cur)
        cur = prev[cur]
    path.append(start)
    return path[::-1], float(dist[goal])


# ----------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------
KIND_COLORS = {"fire": (240, 80, 50), "smoke": (150, 150, 160), "collapse": (190, 120, 60),
               "debris": (200, 160, 90), "water": (70, 140, 230), "electrical": (250, 220, 60),
               "gas": (180, 230, 90), "hole": (120, 70, 160), "other": (230, 120, 200)}


def _font(size):
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_plan(world, plan, routes, path_png, px_per_cell=8):
    W, H = C.MAP_COLS * px_per_cell, C.MAP_ROWS * px_per_cell
    k = px_per_cell / C.CELL
    img = Image.new("RGB", (W, H + 60), (22, 26, 34))
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, 0, W, H], fill=(226, 230, 236))
    for p in world.prims:
        col = (52, 60, 76) if p["label"] in ("wall", "outside") else (110, 120, 140)
        if p["kind"] == "box":
            d.rectangle([p["x"] * k, p["y"] * k, (p["x"] + p["w"]) * k, (p["y"] + p["h"]) * k], fill=col)
        if p["label"] not in ("wall", "outside") and p["kind"] == "box" and p["w"] * k > 40:
            d.text((p["x"] * k + 3, p["y"] * k + 2), p["label"], fill=(255, 255, 255), font=_font(11))
    for h in world.hazards:
        col = KIND_COLORS.get(h["kind"], (230, 120, 200))
        for f, a in ([(1.0, 70)] if h["kind"] == "smoke" else [(1.6, 40), (1.0, 110)]):
            r = h["r"] * f * k
            d.ellipse([h["x"] * k - r, h["y"] * k - r, h["x"] * k + r, h["y"] * k + r], fill=col + (a,))
        d.text((h["x"] * k - 20, h["y"] * k - 6), h["kind"].upper(), fill=(40, 10, 10), font=_font(11))
    ways = ways_out(routes, plan)
    cols = [(40, 200, 120), (60, 150, 245), (235, 170, 40)]
    for i, r in reversed(list(enumerate(ways))):
        pts = [((c + 0.5) * px_per_cell, (rr + 0.5) * px_per_cell) for rr, c in r["cells"]]
        d.line(pts, fill=cols[i] + (255,), width=6 if i == 0 else 4)
    for e in world.exits:
        col = {"open": (40, 200, 120), "blocked": (220, 60, 60), "unknown": (240, 180, 50)}[e["status"]]
        d.rectangle([e["x"] * k - 9, e["y"] * k - 9, e["x"] * k + 9, e["y"] * k + 9], fill=col, outline=(255, 255, 255))
        d.text((e["x"] * k + 11, e["y"] * k - 7), e["kind"], fill=(20, 20, 20), font=_font(12))
    for (r, c), who in plan.starts():
        x, y = (c + 0.5) * px_per_cell, (r + 0.5) * px_per_cell
        d.ellipse([x - 8, y - 8, x + 8, y + 8], fill=(230, 70, 150), outline=(255, 255, 255), width=2)
    for i, r in enumerate(ways):
        er, ec = r["exit_cell"]
        x, y = (ec + 0.5) * px_per_cell, (er + 0.5) * px_per_cell
        d.ellipse([x - 13, y - 13, x + 13, y + 13], fill=cols[i], outline=(255, 255, 255), width=2)
        d.text((x - 5, y - 9), str(i + 1), fill=(10, 14, 20), font=_font(16))
    legend = [("chemin 1 (le plus sûr)", (40, 200, 120)), ("chemin 2", (60, 150, 245)), ("chemin 3", (235, 170, 40)),
              ("vous", (230, 70, 150)), ("bloquée", (220, 60, 60)), ("feu", KIND_COLORS["fire"])]
    x = 10
    for label, col in legend:
        d.rectangle([x, H + 22, x + 14, H + 36], fill=col)
        d.text((x + 18, H + 21), label, fill=(225, 230, 238), font=_font(13))
        x += 30 + int(d.textlength(label, font=_font(13)))
    img.save(path_png)


def annotate_photo(img, scene, index, path_png):
    img = img.copy()
    d = ImageDraw.Draw(img, "RGBA")
    fs = max(14, img.width // 60)
    items = [(h.kind, h.description, h.boxes, KIND_COLORS.get(h.kind, (230, 120, 200))) for h in scene.hazards]
    items += [(f"{e.kind} ({e.status})", e.description, e.boxes,
               {"open": (40, 200, 120), "blocked": (220, 60, 60), "unknown": (240, 180, 50)}[e.status])
              for e in scene.exits]
    items += [("personne", p.description, p.boxes, (60, 140, 245)) for p in scene.people]
    for title, _desc, boxes, col in items:
        for b in boxes:
            if b.image_index != index:
                continue
            x0, x1 = sorted((max(0, min(b.x0, img.width)), max(0, min(b.x1, img.width))))
            y0, y1 = sorted((max(0, min(b.y0, img.height)), max(0, min(b.y1, img.height))))
            d.rectangle([x0, y0, x1, y1], outline=col + (255,), width=max(3, fs // 5), fill=col + (35,))
            tw = d.textlength(title, font=_font(fs))
            d.rectangle([x0, max(0, y0 - fs - 6), x0 + tw + 10, max(fs + 6, y0)], fill=col + (230,))
            d.text((x0 + 5, max(0, y0 - fs - 6) + 2), title, fill=(255, 255, 255), font=_font(fs))
    img.save(path_png)


def write_html(scene, routes, files, path_html):
    def img_tag(p):
        with open(p, "rb") as f:
            return f'<img src="data:image/png;base64,{base64.b64encode(f.read()).decode()}">'
    best = {}
    for r in routes:
        best.setdefault(r["from"], r)
    e = html.escape
    rows = "".join(f"<tr><td>{e(h.kind)}</td><td>{h.severity}/5</td><td>{e(h.description)}</td></tr>" for h in scene.hazards)
    exits = "".join(f"<tr><td>{e(x.kind)}</td><td class='{x.status}'>{e(x.status)}</td><td>{e(x.description)}</td></tr>"
                    for x in scene.exits)
    plan = Plan(scene)
    rts = "".join(f"<li><b>Chemin {i + 1}</b> : {e(r['text'])}</li>" for i, r in enumerate(ways_out(routes, plan))) \
        or "<li>Aucun chemin sûr trouvé : se mettre à l'abri, fermer la porte, se signaler et appeler les secours.</li>"
    recs = "".join(f"<li>{e(x)}</li>" for x in scene.recommendations)
    mission = "".join(f"<li>{e(x)}</li>" for x in scene.robot_mission)
    photos = "".join(img_tag(p) for p in files["photos"])
    page = f"""<!DOCTYPE html><html lang="fr"><meta charset="utf-8"><title>RoboMap AI – plan d'évacuation</title>
<style>body{{font-family:system-ui,sans-serif;background:#12151c;color:#e2e6ee;max-width:1100px;margin:auto;padding:24px}}
h1{{color:#50d2aa}} h2{{color:#f59646;border-bottom:1px solid #333;padding-bottom:4px}} img{{max-width:100%;border-radius:8px;margin:8px 0}}
table{{border-collapse:collapse;width:100%}} td{{border-bottom:1px solid #2a2f3c;padding:6px}}
.open{{color:#3c8}} .blocked{{color:#e55}} .unknown{{color:#eb3}} .lvl{{font-size:28px;color:#f55}}</style>
<h1>RoboMap AI – analyse de la scène</h1>
<p><b>{e(scene.scene_type)}</b> · danger <span class="lvl">{scene.danger_level}/5</span></p><p>{e(scene.summary)}</p>
<h2>Comment sortir</h2><ol style="font-size:18px">{rts}</ol>{img_tag(files['plan'])}
<h2>Conseils</h2><ol>{recs}</ol>
<h2>Dangers</h2><table>{rows}</table><h2>Sorties</h2><table>{exits}</table>
<h2>Mission du robot</h2><ul>{mission}</ul><h2>Photos analysées</h2>{photos}
<p style="color:#888">Plan estimé à partir de photos : à confirmer sur place. Ne remplace pas les consignes des secours.</p></html>"""
    with open(path_html, "w", encoding="utf-8") as f:
        f.write(page)


def run(scene, photos, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    plan = Plan(scene)
    world = plan.world()
    routes = plan_routes(world.truth_grid.astype(np.float32), plan)
    files = {"plan": os.path.join(out_dir, "plan.png"), "photos": []}
    draw_plan(world, plan, routes, files["plan"])
    for i, img in enumerate(photos, 1):
        p = os.path.join(out_dir, f"photo_{i}.png")
        annotate_photo(img, scene, i, p)
        files["photos"].append(p)
    data = {"scene": scene.model_dump(), "routes": [{k: v for k, v in r.items()} for r in routes]}
    with open(os.path.join(out_dir, "scene.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    write_html(scene, routes, files, os.path.join(out_dir, "report.html"))
    return routes


def load_scene(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)["scene"]
    for e in data.get("exits", []):
        e.setdefault("seen_in_photo", True)
    return SceneAnalysis.model_validate(data)


def main():
    ap = argparse.ArgumentParser(description="RoboMap AI rescue analysis")
    ap.add_argument("photos", nargs="*")
    ap.add_argument("--offline", action="store_true", help="no AI: colour-based fire/smoke detection only")
    ap.add_argument("--demo", action="store_true", help="built-in burning-house example, no photo needed")
    ap.add_argument("--note", default="", help="extra information for the analysis")
    ap.add_argument("--language", default="French")
    ap.add_argument("--out", default="rescue_out")
    a = ap.parse_args()
    photos = [load_photo(p) for p in a.photos]
    if a.demo:
        scene = demo_scene()
    elif not photos:
        ap.error("give at least one photo, or --demo")
    elif a.offline:
        scene = analyse_offline(photos, a.language)
    else:
        print(f"Analysing {len(photos)} photo(s) with {MODEL}...")
        scene = analyse_with_claude(photos, a.language, a.note)
    routes = run(scene, photos, a.out)
    print(f"{scene.scene_type} | danger {scene.danger_level}/5 | {len(scene.hazards)} hazards, "
          f"{len(scene.exits)} exits, {len(routes)} routes")
    print("Report:", os.path.join(a.out, "report.html"))
    print("Simulate:", f"python main.py --scenario {os.path.join(a.out, 'scene.json')}")


if __name__ == "__main__":
    main()
