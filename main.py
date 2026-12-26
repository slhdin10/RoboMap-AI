"""RoboMap AI v3: a self-driving car maps a place in 3D with ultrasonic echoes.

The car drives itself (autopilot). Its ultrasonic sensor sits on a pan/tilt servo
and scans left-right at several elevations, so it maps the room in 3D: table tops,
shelves and furniture heights, not only what is at floor level.

Rescue mode: `python -m robomap.rescue photo.jpg` analyses photos of a dangerous
place; `python main.py --scenario rescue_out/scene.json` rebuilds that place and the
car explores it while the escape route is recomputed live on the car's map.

Controls
  TAB        autopilot on / off (manual: W / S drive, A / D turn)
  V          main view: world  <->  3D map       Q / E   rotate the 3D view
  T          3D view: what the car mapped  <->  the real room
  M          AI map over the world               N       new random room
  R          reset the map                       SPACE   pause
  P          screenshot                          ESC     quit
"""

import argparse
import math
import os
import sys
import threading
import time
from collections import deque

import numpy as np

parser = argparse.ArgumentParser(description="RoboMap AI v3")
parser.add_argument("--manual", action="store_true", help="start with the autopilot off")
parser.add_argument("--auto", action="store_true", help=argparse.SUPPRESS)   # v2 flag, now the default
parser.add_argument("--seed", type=int, default=None, help="random room seed (default: original layout)")
parser.add_argument("--scenario", default=None, help="scene.json from robomap.rescue")
parser.add_argument("--frames", type=int, default=0, help="run N frames then quit (testing)")
parser.add_argument("--screenshot", default=None, help="save a screenshot at the end")
parser.add_argument("--view3d", action="store_true", help="start in the 3D view")
parser.add_argument("--photo", default=None, help="analyse this photo at start (same as the PHOTO button)")
parser.add_argument("--download", action="store_true", help="save the map (ZIP) before quitting")
parser.add_argument("--plan", default=None, help="open a saved analysis (scene.json) as a 3D plan")
args = parser.parse_args()
if args.frames:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame  # noqa: E402

from robomap import config as C  # noqa: E402
from robomap.completion import fuse  # noqa: E402
from robomap.echo_model import EchoModel  # noqa: E402
from robomap.explorer import Explorer  # noqa: E402
from robomap.mapping import LogOddsMap3D  # noqa: E402
from robomap.render3d import HEIGHT_LUT, IsoView, height_color  # noqa: E402
from robomap.robot import Robot  # noqa: E402
from robomap.sonar import CLASSIC_THRESHOLD, ping  # noqa: E402
from robomap.train import load_or_train  # noqa: E402
from robomap.world import World  # noqa: E402

# ----------------------------------------------------------------------
# Layout and theme
# ----------------------------------------------------------------------
WORLD_VIEW = (C.WORLD_W, C.WORLD_H)
PANEL_X, PANEL_W = C.WORLD_W, 500
WIN_W, WIN_H = PANEL_X + PANEL_W, C.WORLD_H
FPS = 60
PINGS_PER_FRAME = 2
COMPLETION_EVERY = 0.30
VIEW3D_EVERY = 0.5
ROUTE_EVERY = 1.0

BG = (16, 19, 26)
PANEL = (23, 27, 36)
CARD = (31, 36, 48)
LINE = (55, 62, 78)
TEXT = (225, 230, 238)
MUTED = (140, 150, 168)
ACCENT = (80, 210, 170)
ORANGE = (245, 150, 70)
CYAN = (90, 200, 255)
PURPLE = (170, 120, 230)
FLOOR = (226, 230, 236)
WALL = (52, 60, 76)

pygame.init()
screen = pygame.display.set_mode((WIN_W, WIN_H))
pygame.display.set_caption("RoboMap AI v3 - 3D ultrasonic mapping")
clock = pygame.time.Clock()


def font(size, bold=False):
    return pygame.font.SysFont("dejavusans,arial,helvetica", size, bold=bold)


F_TITLE, F_H, F_TXT, F_SMALL = font(22, True), font(13, True), font(13), font(11)

echo_model, completion_model = load_or_train()

from robomap.rescue_layer import RescueLayer  # noqa: E402
from robomap import rescue as rescue_mod  # noqa: E402
from robomap.export import export_map  # noqa: E402

rescue = None
if args.scenario:
    rescue = RescueLayer(args.scenario)
photo_mode = False          # showing the plan built from a photo (the car has not explored yet)
photo_thumb = None
toast = ("", 0.0)           # (message, until wall-clock time)
analysis = {}               # state of the background photo analysis


# ----------------------------------------------------------------------
# Simulation state
# ----------------------------------------------------------------------
class Sim:
    def __init__(self, world):
        self.world = world
        self.rng = np.random.default_rng()
        if rescue is not None:
            (r, c), _ = rescue.plan.starts()[0]
            x, y = (c + 0.5) * C.CELL, (r + 0.5) * C.CELL
            if world.collides(x, y):
                x, y, _ = world.random_free_pose(self.rng, 40)
        elif args.seed is None:
            x, y = 100.0, 100.0
        else:
            x, y, _ = world.random_free_pose(self.rng, 40)
        self.robot = Robot(x, y, 0.0)
        self.map = LogOddsMap3D()
        self.foot = np.zeros((C.MAP_ROWS, C.MAP_COLS), np.float32)
        self.ai_prob = np.full(self.foot.shape, 0.5, np.float32)
        self.last_ping = None
        self.last_proba = None
        self.hits = deque(maxlen=1400)
        self.front = deque(maxlen=120)        # recent (time, absolute pan, tilt, AI distance)
        self.trail = deque(maxlen=3000)
        self.waves = deque(maxlen=40)
        self.err_ai = deque(maxlen=300)
        self.err_classic = deque(maxlen=300)
        self.pings = 0
        self.explorer = Explorer()
        self.last_completion = -1.0
        self.last_view3d = -1.0
        self.last_route = -1.0
        self.dirty3d = True
        self.world_surface = render_world(world)

    def sense(self, now):
        r = self.robot
        self.map.mark_free(r.x, r.y)
        for _ in range(PINGS_PER_FRAME):
            r.sweep()
            p = ping(self.world, r.x, r.y, r.beam_angle, r.tilt, self.rng)
            proba = echo_model.predict_proba(p.waveform)[0]
            self.map.update(r.x, r.y, C.SENSOR_Z, r.beam_angle, r.tilt, proba)
            self.last_ping, self.last_proba = p, proba
            self.pings += 1
            d_ai = EchoModel.expected_dist(proba)
            self.err_ai.append(abs(d_ai - p.true_dist))
            self.err_classic.append(abs(p.classic_dist - p.true_dist))
            self.front.append((now, r.beam_angle, r.tilt, d_ai))
            if d_ai < C.MAX_RANGE - 1:
                a, t = math.radians(r.beam_angle), math.radians(r.tilt)
                hz = C.SENSOR_Z + d_ai * math.sin(t)
                self.hits.append((r.x + d_ai * math.cos(t) * math.cos(a), r.y + d_ai * math.cos(t) * math.sin(a), hz, now))
        if self.pings % 8 < PINGS_PER_FRAME:
            self.waves.append((now, r.x, r.y, r.beam_angle, EchoModel.expected_dist(self.last_proba)))

    def complete(self, now):
        self.foot = self.map.footprint()
        comp = completion_model.predict(self.foot)
        self.ai_prob = fuse(self.foot, comp)
        self.last_completion = now
        if now - self.last_view3d > VIEW3D_EVERY:
            self.dirty3d = True
            self.last_view3d = now
        if rescue is not None and not photo_mode and now - self.last_route > ROUTE_EVERY:
            rescue.update_routes(self.ai_prob, np.abs(self.foot) > C.KNOWN_THRESHOLD)
            self.last_route = now


def render_world(world):
    """Top-down picture of the room, every object coloured by its height."""
    surf = pygame.Surface(WORLD_VIEW)
    surf.fill(FLOOR)
    for x in range(0, C.WORLD_W, 50):
        pygame.draw.line(surf, (212, 217, 225), (x, 0), (x, C.WORLD_H))
    for y in range(0, C.WORLD_H, 50):
        pygame.draw.line(surf, (212, 217, 225), (0, y), (C.WORLD_W, y))
    over = pygame.Surface(WORLD_VIEW, pygame.SRCALPHA)
    for p in sorted(world.prims, key=lambda q: q["z1"]):
        if p["label"] in ("wall", "outside"):
            col = WALL + (255,)
        else:
            col = tuple(int(v * 0.75) for v in height_color(p["z1"])) + (255,)
        if p["label"].endswith("-top"):
            col = col[:3] + (120,)              # table tops: see-through
        if p["kind"] == "box":
            pygame.draw.rect(over, col, (p["x"], p["y"], p["w"], p["h"]))
            if p["label"].endswith("-top"):
                pygame.draw.rect(over, col[:3] + (255,), (p["x"], p["y"], p["w"], p["h"]), 2)
        else:
            pygame.draw.circle(over, col, (p["cx"], p["cy"]), p["r"])
        if p["label"] not in ("wall", "outside") and not p["label"].endswith("-leg"):
            w = p.get("w", 2 * p.get("r", 0))
            if w > 60:
                lbl = F_SMALL.render(f"{p['label'].replace('-top', '')} {p['z1'] / 100:.1f} m", True, (255, 255, 255))
                x = p.get("x", p.get("cx", 0) - p.get("r", 0)) + 4
                y = p.get("y", p.get("cy", 0) - p.get("r", 0)) + 3
                over.blit(lbl, (x, y))
    surf.blit(over, (0, 0))
    return surf


def make_world():
    if rescue is not None:
        return rescue.world
    if args.seed is None:
        return World.default()
    return World.random(np.random.default_rng(args.seed))


sim = Sim(make_world())
auto_mode = not args.manual
view3d_main = args.view3d
show_truth3d = False
show_overlay = False
paused = False
iso_small = IsoView(PANEL_W - 30, 190)
iso_big = IsoView(*WORLD_VIEW)
iso_big.yaw = iso_small.yaw
world_buffer = pygame.Surface(WORLD_VIEW)


# ----------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------
def card(rect, title=None):
    pygame.draw.rect(screen, CARD, rect, border_radius=8)
    if title:
        screen.blit(F_H.render(title, True, MUTED), (rect[0] + 10, rect[1] + 7))


def text(s, pos, f=F_TXT, color=TEXT, target=None):
    (target or screen).blit(f.render(s, True, color), pos)


def grid_surface(rgb, size):
    surf = pygame.surfarray.make_surface(np.ascontiguousarray(rgb.transpose(1, 0, 2)))
    return pygame.transform.scale(surf, size)


def prob_colors(prob, seen):
    """free = teal, unknown = slate, obstacle = orange (seen by sonar) / purple (guessed)."""
    conf = np.clip(np.abs(prob - 0.5) * 2, 0, 1)[..., None]
    unk = np.array([60, 66, 80], np.float32)
    free = np.array([175, 225, 210], np.float32)
    occ = np.where(seen[..., None], np.array(ORANGE, np.float32), np.array(PURPLE, np.float32))
    target = np.where((prob > 0.5)[..., None], occ, free)
    col = unk + (target - unk) * conf
    dim = ~seen & (prob < 0.5)
    col[dim] = unk + (col[dim] - unk) * 0.45
    return col.astype(np.uint8)


_HLUT = np.array(HEIGHT_LUT, np.float32)


def height_colors(heights, free_mask, unknown_mask):
    rgb = _HLUT[np.clip(heights.astype(int), 0, len(_HLUT) - 1)]
    rgb[free_mask] = (235, 238, 242)
    rgb[unknown_mask] = (60, 66, 80)
    return rgb.astype(np.uint8)


def draw_car(target, r):
    a = math.radians(r.angle)
    ca, sa = math.cos(a), math.sin(a)

    def tr(px, py):
        return (r.x + ca * px - sa * py, r.y + sa * px + ca * py)
    for wx, wy in [(-10, -12), (-10, 12), (10, -12), (10, 12)]:       # wheels
        pygame.draw.polygon(target, (25, 28, 35), [tr(wx + dx, wy + dy) for dx, dy in [(-5, -3), (5, -3), (5, 3), (-5, 3)]])
    body = [tr(x, y) for x, y in [(17, -9), (17, 9), (-15, 10), (-15, -10)]]
    pygame.draw.polygon(target, (60, 140, 245), body)
    pygame.draw.polygon(target, (190, 220, 255), body, 2)
    # the ONE ultrasonic sensor, on its pan/tilt servo at the front of the car
    b = math.radians(r.beam_angle)
    hx, hy = tr(9, 0)
    pygame.draw.circle(target, (30, 34, 44), (hx, hy), 6)
    pygame.draw.line(target, (255, 200, 80), (hx, hy), (hx + 11 * math.cos(b), hy + 11 * math.sin(b)), 4)
    pygame.draw.circle(target, (255, 200, 80), (hx, hy), 4)


def draw_world_view(now, target=screen):
    target.blit(sim.world_surface, (0, 0))
    if show_overlay:
        s = grid_surface(prob_colors(sim.ai_prob, np.abs(sim.foot) > C.KNOWN_THRESHOLD), WORLD_VIEW)
        s.set_alpha(150)
        target.blit(s, (0, 0))
    if rescue is not None:
        rescue.draw_2d(target, now)
    overlay = pygame.Surface(WORLD_VIEW, pygame.SRCALPHA)
    r = sim.robot
    if len(sim.trail) > 2:
        pygame.draw.lines(overlay, (60, 150, 255, 90), False, list(sim.trail), 2)
    if auto_mode and sim.explorer.path:
        pygame.draw.lines(overlay, (80, 210, 170, 200), False, [(r.x, r.y)] + sim.explorer.path, 2)
        pygame.draw.circle(overlay, (80, 210, 170, 230), sim.explorer.path[-1], 6, 2)

    # beam footprint (top view of the 3D cone), clipped by what the rays hit
    a = math.radians(r.beam_angle)
    h = math.radians(C.BEAM_HALF_ANGLE)
    if sim.last_ping is not None:
        d3 = sim.last_ping.ray_dir
        dist = sim.last_ping.ray_dist
        horiz = np.hypot(d3[:, 0], d3[:, 1]) * dist
        ang = np.arctan2(d3[:, 1], d3[:, 0])
        order = np.argsort(((ang - a + np.pi) % (2 * np.pi)))
        pts = [(r.x, r.y)] + [(r.x + float(horiz[i]) * math.cos(ang[i]), r.y + float(horiz[i]) * math.sin(ang[i])) for i in order]
        pygame.draw.polygon(overlay, (90, 200, 255, 34), pts)

    speed = 900.0
    for t0, x0, y0, ang0, d in sim.waves:
        rad = (now - t0) * speed
        a0 = math.radians(ang0)
        if rad < d:
            alpha = int(200 * (1 - rad / C.MAX_RANGE))
            if rad > 4:
                pygame.draw.arc(overlay, (90, 200, 255, max(alpha, 30)), pygame.Rect(x0 - rad, y0 - rad, 2 * rad, 2 * rad), -a0 - h, -a0 + h, 2)
        elif rad < 2 * d and d < C.MAX_RANGE:
            back = 2 * d - rad
            alpha = int(220 * back / max(d, 1))
            if back > 4:
                pygame.draw.arc(overlay, (245, 150, 70, max(alpha, 30)), pygame.Rect(x0 - back, y0 - back, 2 * back, 2 * back),
                                -a0 - h * 0.6, -a0 + h * 0.6, 2)
    for x, y, z, t in sim.hits:                       # echo points, coloured by height
        alpha = int(max(0, 230 - (now - t) * 22))
        if alpha > 0:
            pygame.draw.circle(overlay, HEIGHT_LUT[min(max(int(z), 0), 260)] + (alpha,), (x, y), 2)
    target.blit(overlay, (0, 0))
    draw_car(target, r)

    if auto_mode:
        mode = "AUTOPILOT" + ("  -  EXPLORATION COMPLETE" if sim.explorer.done else "")
    else:
        mode = "MANUAL (TAB = autopilot)"
    badge = F_H.render(mode + ("   (PAUSED)" if paused else ""), True, (255, 255, 255))
    pygame.draw.rect(target, (30, 36, 48), (10, 10, badge.get_width() + 20, 26), border_radius=6)
    target.blit(badge, (20, 15))
    if rescue is not None:
        draw_ways(target, 10, 42, 520)


def draw_scope(rect):
    card(rect, "ULTRASONIC ECHO")
    p, proba = sim.last_ping, sim.last_proba
    if p is None:
        return
    proba = proba.astype(np.float64)
    x0, y0, w, h = rect[0] + 12, rect[1] + 28, rect[2] - 24, rect[3] - 52
    pygame.draw.rect(screen, (22, 26, 35), (x0, y0, w, h), border_radius=4)
    tmax = 2 * (C.MAX_RANGE / 100) / C.SPEED_OF_SOUND * 1000

    def xpos(dist):
        return x0 + w * min(dist, C.MAX_RANGE) / C.MAX_RANGE
    bw = w / C.DIST_BINS
    peak = float(max(proba[:C.DIST_BINS].max(), 1e-6))
    for k in range(C.DIST_BINS):
        bh = float((h - 6) * proba[k] / max(peak, 0.25))
        if bh > 0.5:
            pygame.draw.rect(screen, (95, 70, 50), (x0 + k * bw, y0 + h - bh, bw - 1, bh))
    ty = y0 + h - h * CLASSIC_THRESHOLD / 1.2
    for xx in range(int(x0), int(x0 + w), 8):
        pygame.draw.line(screen, (90, 96, 112), (xx, ty), (xx + 4, ty))
    pts = [(x0 + w * (i + 0.5) / len(p.waveform), y0 + h - h * min(v, 1.2) / 1.2) for i, v in enumerate(p.waveform.tolist())]
    pygame.draw.lines(screen, CYAN, False, pts, 2)
    d_ai = EchoModel.expected_dist(proba)
    for d, col in [(p.true_dist, ACCENT), (p.classic_dist, MUTED), (d_ai, ORANGE)]:
        if d < C.MAX_RANGE:
            pygame.draw.line(screen, col, (xpos(d), y0), (xpos(d), y0 + h), 2)
    for ms in range(0, int(tmax) + 1, 5):
        text(f"{ms} ms", (x0 + w * ms / tmax - 8, y0 + h + 3), F_SMALL, MUTED)
    fmt = lambda d: "--" if d >= C.MAX_RANGE else f"{d:.0f} cm"  # noqa: E731
    text(f"pan {p.angle % 360:.0f}°  tilt {p.tilt:+.0f}°", (x0 + w - 110, y0 + 4), F_SMALL, MUTED)
    parts = [(f"true {fmt(p.true_dist)}", ACCENT),
             (f"AI {fmt(d_ai)}", ORANGE), (f"threshold {fmt(p.classic_dist)}", MUTED)]
    surfs = [F_SMALL.render(s_, True, c_) for s_, c_ in parts]
    x = rect[0] + rect[2] - 12 - sum(sf.get_width() for sf in surfs) - 10 * (len(surfs) - 1)
    for sf in surfs:
        screen.blit(sf, (x, rect[1] + 9))
        x += sf.get_width() + 10


def draw_maps(y):
    size = (148, 104)
    xs = [PANEL_X + 15, PANEL_X + 15 + 159, PANEL_X + 15 + 318]
    if not hasattr(sim, "truth_rgb"):
        k = C.CELL // C.RASTER_RES
        top = sim.world.top[:C.MAP_ROWS * k, :C.MAP_COLS * k].reshape(C.MAP_ROWS, k, C.MAP_COLS, k).max(axis=(1, 3))
        sim.truth_rgb = height_colors(top, top == 0, np.zeros(top.shape, bool))
    truth = sim.truth_rgb
    hmap = sim.map.height_map()
    colmax = sim.map.column_max()
    sonar = height_colors(hmap, (hmap == 0) & (colmax < -C.KNOWN_THRESHOLD), (hmap == 0) & (colmax >= -C.KNOWN_THRESHOLD))
    ai_rgb = prob_colors(sim.ai_prob, np.abs(sim.foot) > C.KNOWN_THRESHOLD)
    for x, title, rgb in zip(xs, ["REAL ROOM (height)", "3D SONAR (height)", "AI MAP (car level)"], [truth, sonar, ai_rgb]):
        text(title, (x, y), F_SMALL, MUTED)
        screen.blit(grid_surface(rgb, size), (x, y + 16))
        pygame.draw.rect(screen, LINE, (x - 1, y + 15, size[0] + 2, size[1] + 2), 1)
        rx, ry = x + sim.robot.x / C.WORLD_W * size[0], y + 16 + sim.robot.y / C.WORLD_H * size[1]
        pygame.draw.circle(screen, (60, 140, 245), (rx, ry), 3)


def map_metrics():
    truth = sim.world.truth_grid
    known = np.abs(sim.foot) > C.KNOWN_THRESHOLD
    explored = known.mean() * 100
    ai_pred = sim.ai_prob > 0.5
    acc_ai = (ai_pred == truth).mean() * 100
    iou = (ai_pred & (truth == 1)).sum() / max((ai_pred | (truth == 1)).sum(), 1) * 100
    occ3 = sim.map.L > C.KNOWN_THRESHOLD
    known3 = sim.map.known()
    acc3 = (occ3[known3] == sim.world.truth3d[known3]).mean() * 100 if known3.any() else 0.0
    return explored, acc_ai, iou, acc3, int(occ3.sum())


def draw_stats(rect, now):
    card(rect)
    if photo_mode and rescue is not None:           # the ways out, short form
        text("WAYS OUT  (best first)", (rect[0] + 12, rect[1] + 6), F_H, (40, 230, 130))
        for i, (col, line) in enumerate(rescue.status_lines()[:3]):
            line = line.split(". Reste")[0].split(". À vérifier")[0]
            while F_SMALL.size(line)[0] > rect[2] - 24 and len(line) > 10:
                line = line[:-2]
            text(line, (rect[0] + 12, rect[1] + 28 + i * 20), F_SMALL, col)
        return
    if now - getattr(sim, "t_metrics", -1) > 0.5 or not hasattr(sim, "metrics"):
        sim.metrics, sim.t_metrics = map_metrics(), now
    explored, acc_ai, iou, acc3, nvox = sim.metrics
    mae_ai = np.mean(sim.err_ai) if sim.err_ai else 0
    mae_c = np.mean(sim.err_classic) if sim.err_classic else 0
    col1 = [("Explored (floor)", f"{explored:.1f}%"), ("AI map accuracy", f"{acc_ai:.1f}%"),
            ("Obstacle IoU", f"{iou:.1f}%"), ("3D voxel accuracy", f"{acc3:.1f}%")]
    col2 = [("Echo error (AI)", f"{mae_ai:.1f} cm"), ("Echo error (threshold)", f"{mae_c:.1f} cm"),
            ("Occupied voxels", f"{nvox}"), ("Distance driven", f"{sim.robot.distance / 100:.1f} m")]
    for i, (k, v) in enumerate(col1):
        text(k, (rect[0] + 12, rect[1] + 10 + i * 19), F_SMALL, MUTED)
        text(v, (rect[0] + 150, rect[1] + 9 + i * 19), F_H, ACCENT if i == 1 else TEXT)
    for i, (k, v) in enumerate(col2):
        text(k, (rect[0] + 245, rect[1] + 10 + i * 19), F_SMALL, MUTED)
        text(v, (rect[0] + 395, rect[1] + 9 + i * 19), F_H, ORANGE if i == 0 else TEXT)


def current_map():
    """(occupied voxels, 2D map, seen mask, guessed mask, title) of what is on screen."""
    if show_truth3d:
        floor = sim.world.truth_grid.astype(np.float32) * 0.98 + 0.01
        title = "plan estimated from the photo" if photo_mode else "real room"
        return sim.world.display3d, floor, np.ones(floor.shape, bool), None, title
    seen = np.abs(sim.foot) > C.KNOWN_THRESHOLD
    return (sim.map.L > C.KNOWN_THRESHOLD, sim.ai_prob, seen, (sim.ai_prob > 0.5) & ~seen,
            "map predicted by the car's AI")


def render_3d(view):
    occ3, floor, seen, guessed, _ = current_map()
    view.render(occ3, floor, seen, guessed, None if photo_mode else sim.robot, rescue)


# ----------------------------------------------------------------------
# Buttons, photo analysis, map download
# ----------------------------------------------------------------------
def say(msg, seconds=5.0):
    global toast
    toast = (msg, time.time() + seconds)
    print(msg)


def set_autopilot(on):
    global auto_mode, photo_mode, show_truth3d, view3d_main
    auto_mode = on
    sim.explorer = Explorer()
    if on and photo_mode:              # leave the photo plan: the car now explores that place
        photo_mode = False
        show_truth3d = False
        view3d_main = False
        sim.dirty3d = True


def download_map():
    occ3, floor, seen, guessed, title = current_map()
    try:
        path = export_map(occ3, floor, seen, guessed, None if photo_mode else sim.robot, rescue, title)
        say(f"Map saved: {os.path.abspath(path)}", 8)
    except Exception as e:  # keep the app running whatever happens on disk
        say(f"Could not save the map: {e}", 8)


def _analyse_job(path, state):
    try:
        photos = [rescue_mod.load_photo(path)]
        try:
            scene = rescue_mod.analyse_with_claude(photos, "French")
            state["mode"] = "Claude vision"
        except (SystemExit, Exception) as e:        # no key / no network: rough local analysis
            scene = rescue_mod.analyse_offline(photos, "French")
            print("Claude not available:", e)
            state["mode"] = "local analysis: Claude not available, see console"
        stem = os.path.splitext(os.path.basename(path))[0][:30]
        out = os.path.join("rescue_out", time.strftime(f"{stem}_%H%M%S"))
        rescue_mod.run(scene, photos, out)
        state.update(done=True, scene=os.path.join(out, "scene.json"), out=out,
                     thumb=os.path.join(out, "photo_1.png"))
    except Exception as e:
        state.update(done=True, error=str(e))


def start_photo(path=None):
    if analysis.get("running"):
        say("A photo is already being analysed...")
        return
    if path is None:
        try:
            import tkinter
            from tkinter import filedialog
            root = tkinter.Tk()
            root.withdraw()
            path = filedialog.askopenfilename(title="Photo of the place",
                                              filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp"), ("All", "*.*")])
            root.destroy()
        except Exception:
            say("No file dialog here: drag and drop the photo onto the window.", 8)
            return
        if not path:
            return
    analysis.clear()
    analysis.update(running=True, started=time.time(), path=path)
    threading.Thread(target=_analyse_job, args=(path, analysis), daemon=True).start()


def poll_photo():
    """When the analysis is finished, show its 3D plan with hazards and the escape route."""
    global rescue, sim, photo_mode, show_truth3d, view3d_main, auto_mode, photo_thumb
    if not analysis.get("running") or not analysis.get("done"):
        return
    analysis["running"] = False
    if "error" in analysis:
        say(f"Photo analysis failed: {analysis['error']}", 10)
        return
    rescue = RescueLayer(analysis["scene"])
    sim = Sim(rescue.world)
    rescue.update_routes(rescue.world.truth_grid.astype(np.float32), None)
    photo_mode, show_truth3d, view3d_main, auto_mode = True, True, True, False
    try:
        img = pygame.image.load(analysis["thumb"])
        k = min(460 / img.get_width(), 186 / img.get_height())
        photo_thumb = pygame.transform.smoothscale(img, (int(img.get_width() * k), int(img.get_height() * k)))
    except Exception:
        photo_thumb = None
    say(f"Plan ready ({analysis['mode']}). Report: {os.path.abspath(analysis['out'])}/report.html", 10)


def leave_rescue():
    global rescue, sim, photo_mode, show_truth3d, photo_thumb
    rescue, photo_mode, show_truth3d, photo_thumb = None, False, False, None
    args.seed = None
    sim = Sim(make_world())


BUTTONS = []


def draw_buttons():
    """Floating buttons at the top right of the main view."""
    BUTTONS.clear()
    items = [("DOWNLOAD MAP", download_map, (40, 150, 110)),
             ("PHOTO > 3D PLAN", lambda: start_photo(), (200, 90, 70)),
             (("AUTOPILOT ON" if auto_mode else "AUTOPILOT OFF") if not photo_mode else "EXPLORE WITH THE CAR",
              lambda: set_autopilot(not auto_mode), (60, 120, 220) if auto_mode or photo_mode else (90, 96, 112))]
    if rescue is not None:
        items.append(("NORMAL ROOM", leave_rescue, (90, 96, 112)))
    x = C.WORLD_W - 12
    mouse = pygame.mouse.get_pos()
    for label, action, col in items:
        surf = F_H.render(label, True, (255, 255, 255))
        rect = pygame.Rect(0, 12, surf.get_width() + 24, 30)
        rect.right = x
        hover = rect.collidepoint(mouse)
        pygame.draw.rect(screen, tuple(min(255, c + 25) for c in col) if hover else col, rect, border_radius=7)
        screen.blit(surf, (rect.x + 12, rect.y + 7))
        BUTTONS.append((rect, action))
        x = rect.x - 8
    if analysis.get("running"):                 # analysis in progress
        dots = "." * (int(time.time() * 3) % 4)
        msg = F_H.render(f"Analysing the photo{dots}  ({time.time() - analysis['started']:.0f} s)", True, (255, 255, 255))
        box = pygame.Rect(0, 0, msg.get_width() + 40, 44)
        box.center = (C.WORLD_W // 2, C.WORLD_H // 2)
        pygame.draw.rect(screen, (30, 36, 48), box, border_radius=10)
        pygame.draw.rect(screen, (200, 90, 70), box, 2, border_radius=10)
        screen.blit(msg, (box.x + 20, box.y + 14))
    if toast[0] and time.time() < toast[1]:
        msg = F_SMALL.render(toast[0], True, (255, 255, 255))
        box = pygame.Rect(12, C.WORLD_H - 40, min(msg.get_width() + 24, C.WORLD_W - 24), 28)
        pygame.draw.rect(screen, (30, 36, 48), box, border_radius=7)
        screen.blit(msg, (box.x + 12, box.y + 7))


def draw_panel(now):
    pygame.draw.rect(screen, PANEL, (PANEL_X, 0, PANEL_W, WIN_H))
    pygame.draw.line(screen, LINE, (PANEL_X, 0), (PANEL_X, WIN_H), 1)
    title = F_TITLE.render("ROBOMAP AI", True, ACCENT)
    screen.blit(title, (PANEL_X + 15, 10))
    text("3D ultrasonic  >  neural network  >  map" + ("  >  way out" if rescue else ""),
         (PANEL_X + 27 + title.get_width(), 18), F_SMALL, MUTED)
    draw_scope((PANEL_X + 10, 42, PANEL_W - 20, 140))
    draw_maps(190)
    if photo_mode and photo_thumb is not None:
        card((PANEL_X + 10, 318, PANEL_W - 20, 214), "PHOTO ANALYSED (report.html in rescue_out/)")
        screen.blit(photo_thumb, (PANEL_X + (PANEL_W - photo_thumb.get_width()) // 2, 340))
    elif view3d_main:
        card((PANEL_X + 10, 318, PANEL_W - 20, 214), "WORLD (V: back to the world view)")
        draw_world_view(now, world_buffer)
        screen.blit(pygame.transform.smoothscale(world_buffer, (266, 186)), (PANEL_X + (PANEL_W - 266) // 2, 342))
    else:
        label = "REAL ROOM 3D (T)" if show_truth3d else "3D MAP FROM THE SONAR"
        card((PANEL_X + 10, 318, PANEL_W - 20, 214), f"{label}   V: full screen  Q/E: rotate")
        if sim.dirty3d:
            render_3d(iso_small)
            sim.dirty3d = False
        screen.blit(iso_small.surface, (PANEL_X + 15, 340))
    draw_stats((PANEL_X + 10, 540, PANEL_W - 20, 88), now)
    keys = ["TAB autopilot", "V 3D", "T real/mapped", "Q/E rotate", "M overlay"]
    keys2 = ["N new room", "R reset", "SPACE pause", "P screenshot", f"FPS {clock.get_fps():.0f}"]
    text("   ".join(keys), (PANEL_X + 15, 640), F_SMALL, MUTED)
    text("   ".join(keys2), (PANEL_X + 15, 658), F_SMALL, MUTED)
    for i, (lbl, col) in enumerate([("low", height_color(10)), ("1 m", height_color(100)), ("2 m+", height_color(200)),
                                    ("guessed", PURPLE), ("free", (175, 225, 210)), ("unknown", (60, 66, 80))]):
        x = PANEL_X + 15 + i * 78
        pygame.draw.rect(screen, tuple(int(v) for v in col), (x, 681, 10, 10), border_radius=2)
        text(lbl, (x + 15, 678), F_SMALL, MUTED)


def draw_big3d():
    if sim.dirty3d or getattr(draw_big3d, "yaw", None) != iso_big.yaw:
        render_3d(iso_big)
        draw_big3d.yaw = iso_big.yaw
        sim.dirty3d = False
    screen.blit(iso_big.surface, (0, 0))
    if photo_mode:
        title = "WAYS OUT ESTIMATED FROM THE PHOTO"
        sub = "1 = safest way out, then 2, 3   pink dot = you   Q/E rotate"
    elif show_truth3d:
        title, sub = "REAL ROOM (press T for the car's map)", "Q/E rotate   T car's map"
    else:
        title = "3D MAP BUILT BY THE CAR'S ULTRASONIC SENSOR"
        sub = "colour = height   purple = obstacle guessed by the AI   Q/E rotate   T real room"
    text(title, (20, 52), F_H, TEXT)
    text(sub, (20, 72), F_SMALL, MUTED)
    if rescue is not None:
        draw_ways(screen, 14, 94, 600)


def wrap(line, font, width):
    words, out, cur = line.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if font.size(t)[0] > width and cur:
            out.append(cur)
            cur = w
        else:
            cur = t
    return out + ([cur] if cur else [])


def draw_ways(target, x, y, width):
    """Numbered ways out, wrapped, on a dark card."""
    rows = []
    for col, line in rescue.status_lines():
        for j, part in enumerate(wrap(line, F_SMALL, width - 30)):
            rows.append((col if j == 0 else TEXT, part, j > 0))
    h = 30 + 16 * len(rows)
    card_s = pygame.Surface((width, h), pygame.SRCALPHA)
    card_s.fill((20, 24, 32, 215))
    target.blit(card_s, (x, y))
    text("WAYS OUT", (x + 10, y + 6), F_H, (40, 230, 130), target)
    for i, (col, part, cont) in enumerate(rows):
        text(part, (x + (26 if cont else 10), y + 28 + 16 * i), F_SMALL, col, target)


# ----------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------
def handle_events():
    global view3d_main, show_overlay, paused, sim, show_truth3d
    for e in pygame.event.get():
        if e.type == pygame.QUIT:
            return False
        if e.type == pygame.DROPFILE:                       # photo dragged onto the window
            start_photo(e.file)
            continue
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            for rect, action in BUTTONS:
                if rect.collidepoint(e.pos):
                    action()
                    break
            continue
        if e.type != pygame.KEYDOWN:
            continue
        if e.key == pygame.K_ESCAPE:
            return False
        elif e.key == pygame.K_TAB:
            set_autopilot(not auto_mode)
        elif e.key == pygame.K_v:
            view3d_main = not view3d_main
            sim.dirty3d = True
        elif e.key == pygame.K_t:
            show_truth3d = not show_truth3d
            sim.dirty3d = True
        elif e.key == pygame.K_m:
            show_overlay = not show_overlay
        elif e.key == pygame.K_SPACE:
            paused = not paused
        elif e.key == pygame.K_r:
            sim = Sim(sim.world)
        elif e.key == pygame.K_n:
            if rescue is not None:
                leave_rescue()
            args.seed = int(time.time()) % 100000
            sim = Sim(make_world())
        elif e.key == pygame.K_o:
            start_photo()
        elif e.key == pygame.K_d and (e.mod & pygame.KMOD_CTRL):
            download_map()
        elif e.key == pygame.K_p:
            name = time.strftime("robomap_%Y%m%d_%H%M%S.png")
            pygame.image.save(screen, name)
            print("saved", name)
    return True


def front_distance(now):
    """Closest echo straight ahead (within 20 degrees) in the last 0.4 s, cm."""
    best = None
    for t, pan, tilt, d in sim.front:
        if now - t > 0.4 or tilt > 10 or d >= C.MAX_RANGE - 1:
            continue
        if abs((pan - sim.robot.angle + 180) % 360 - 180) <= 20:
            d_h = d * math.cos(math.radians(tilt))
            best = d_h if best is None else min(best, d_h)
    return best


def drive(now):
    r = sim.robot
    if auto_mode:
        no_go = rescue.explorer_blocked() if rescue is not None else None
        v, w = sim.explorer.update(r, sim.foot, now, no_go, front_distance(now))
    else:
        keys = pygame.key.get_pressed()
        w = (keys[pygame.K_d] - keys[pygame.K_a]) * C.ROBOT_TURN
        v = (keys[pygame.K_w] - keys[pygame.K_s]) * C.ROBOT_SPEED
    was_moving, w_before = abs(r.v) > 0.3, r.w
    r.drive(v, w, sim.world)
    if args.frames:                        # smoothness stats for testing
        sim.stops = getattr(sim, "stops", 0) + (was_moving and abs(r.v) <= 0.3)
        sim.jerk = getattr(sim, "jerk", 0.0) + abs(r.w - w_before)
    if r.blocked:                          # bumper hit: remember it, back up, pick another goal
        sim.map.mark_bump(r.x, r.y, r.contacts)
        if auto_mode:
            sim.explorer.on_blocked(backing_up=r.blocked_reversing)
    sim.trail.append((r.x, r.y))


def main():
    frame = 0
    running = True
    sim_time = 0.0
    if args.photo:
        start_photo(args.photo)
    if args.plan:
        out = os.path.dirname(args.plan)
        analysis.update(running=True, done=True, scene=args.plan, out=out, mode="saved analysis",
                        thumb=os.path.join(out, "photo_1.png"))
    while running:
        running = handle_events()
        poll_photo()
        dt = 1.0 / FPS if args.frames else clock.get_time() / 1000.0
        if not paused and not photo_mode:
            sim_time += dt
            drive(sim_time)
            sim.sense(sim_time)
            if sim_time - sim.last_completion > COMPLETION_EVERY:
                sim.complete(sim_time)
        keys = pygame.key.get_pressed()
        rot = keys[pygame.K_e] - keys[pygame.K_q]
        if rot:
            iso_small.yaw = iso_big.yaw = (iso_big.yaw + rot * 2) % 360
            sim.dirty3d = True

        screen.fill(BG)
        if view3d_main:
            draw_big3d()
        else:
            draw_world_view(sim_time)
        draw_panel(sim_time)
        draw_buttons()
        pygame.display.flip()
        clock.tick(0 if args.frames else FPS)
        frame += 1
        if args.frames and frame >= args.frames:
            running = False
    if args.frames:
        m = map_metrics()
        print(f"STATS stops={getattr(sim, 'stops', 0)} jerk={getattr(sim, 'jerk', 0) / args.frames:.3f} done={sim.explorer.done} brakes={sim.explorer.brakes} sonar={getattr(Explorer, 'sonar_brakes', 0)} bumps={getattr(sim.explorer, 'bumps', 0)} driven={sim.robot.distance/100:.1f}m explored={m[0]:.1f}% acc={m[1]:.1f}%")
    if args.download:
        download_map()
    if args.screenshot:
        pygame.image.save(screen, args.screenshot)
        print("screenshot:", args.screenshot)
    pygame.quit()


if __name__ == "__main__":
    main()
    sys.exit()
