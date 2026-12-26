"""Rescue overlay for the simulator: hazards, exits, people and the live escape route."""

import math

import numpy as np
import pygame

from . import config as C
from .rescue import KIND_COLORS, Plan, load_scene, plan_routes, ways_out

ROUTE_COLORS = [(40, 230, 130), (80, 180, 255), (240, 190, 60)]


class RescueLayer:
    def __init__(self, scene_path):
        self.scene = load_scene(scene_path)
        self.plan = Plan(self.scene)
        self.world = self.plan.world()
        self.cost, self.blocked = self.plan.hazard_cost()
        self.routes = []
        self.best = {}
        self.ways = []
        # floor tint (rows, cols, 4): colour + strength
        self.tint = np.zeros((C.MAP_ROWS, C.MAP_COLS, 4), np.float32)
        rr, cc = np.mgrid[0:C.MAP_ROWS, 0:C.MAP_COLS]
        for h in self.world.hazards:
            d = np.hypot((cc + 0.5) * C.CELL - h["x"], (rr + 0.5) * C.CELL - h["y"])
            a = np.clip(1.2 - d / h["r"], 0, 1) * (0.25 if h["kind"] == "smoke" else 0.5)
            col = np.array(KIND_COLORS.get(h["kind"], (230, 120, 200)), np.float32)
            upd = a > self.tint[..., 3]
            self.tint[upd, :3] = col
            self.tint[upd, 3] = a[upd]

    # ------------------------------------------------------------------
    def update_routes(self, ai_prob, known2d):
        """Recompute the escape routes on the car's own map."""
        self.routes = plan_routes(ai_prob, self.plan, known=known2d)
        self.best = {}
        for r in self.routes:
            self.best.setdefault(r["from"], r)
        self.ways = ways_out(self.routes, self.plan)

    def explorer_blocked(self):
        return self.blocked

    def tint_floor(self, floor):
        a = self.tint[..., 3:4]
        return floor * (1 - a) + self.tint[..., :3] * a

    def status_lines(self):
        """(colour, text) per way out, best first."""
        if not self.ways:
            return [((240, 90, 70), "Aucun chemin sûr trouvé : se mettre à l'abri, fermer la porte, appeler les secours.")]
        return [(ROUTE_COLORS[i], f"{i + 1}. {w['text']}") for i, w in enumerate(self.ways)]

    # ------------------------------------------------------------------
    def draw_2d(self, surf, now):
        """Hazard glow, exits, people and the best route on the top-down world view."""
        overlay = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
        for h in self.world.hazards:
            col = KIND_COLORS.get(h["kind"], (230, 120, 200))
            pulse = 0.85 + 0.15 * math.sin(now * 6 + h["x"])
            for f, a in ([(1.0, 60)] if h["kind"] == "smoke" else [(1.5, 35), (1.0, 80), (0.5, 140)]):
                pygame.draw.circle(overlay, col + (int(a * pulse),), (h["x"], h["y"]), h["r"] * f)
        for i, r in reversed(list(enumerate(self.ways))):
            pts = [((c + 0.5) * C.CELL, (rr + 0.5) * C.CELL) for rr, c in r["cells"]]
            if len(pts) > 1:
                pygame.draw.lines(overlay, ROUTE_COLORS[i] + (240,), False, pts, 6 if i == 0 else 3)
        surf.blit(overlay, (0, 0))
        font = pygame.font.SysFont("dejavusans", 14, bold=True)
        for i, r in enumerate(self.ways):
            er, ec = r["exit_cell"]
            p = ((ec + 0.5) * C.CELL, (er + 0.5) * C.CELL - 22)
            pygame.draw.circle(surf, ROUTE_COLORS[i], p, 11)
            t = font.render(str(i + 1), True, (10, 14, 20))
            surf.blit(t, t.get_rect(center=p))
        for e in self.world.exits:
            col = {"open": (40, 200, 120), "blocked": (220, 60, 60), "unknown": (240, 180, 50)}[e["status"]]
            pygame.draw.rect(surf, col, (e["x"] - 10, e["y"] - 10, 20, 20), border_radius=4)
            pygame.draw.rect(surf, (255, 255, 255), (e["x"] - 10, e["y"] - 10, 20, 20), 2, border_radius=4)
        for (r, c), _who in self.plan.starts():
            pygame.draw.circle(surf, (255, 255, 255), ((c + 0.5) * C.CELL, (r + 0.5) * C.CELL), 10)
            pygame.draw.circle(surf, (230, 70, 150), ((c + 0.5) * C.CELL, (r + 0.5) * C.CELL), 8)

    def draw_3d(self, view):
        for h in self.world.hazards:                     # hazard markers standing in the plan
            c, r = h["x"] / C.CELL, h["y"] / C.CELL
            col = KIND_COLORS.get(h["kind"], (230, 120, 200))
            if h["kind"] == "fire":
                base = view.project(c, r, 9)
                for i, (k, cc) in enumerate([(1.0, (230, 70, 40)), (0.65, (250, 150, 40)), (0.35, (255, 225, 120))]):
                    w, hgt = 5 * k * view.s / 4, 14 * k * view.s / 4
                    pts = [(base[0] - w, base[1]), (base[0], base[1] - hgt), (base[0] + w, base[1])]
                    pygame.draw.polygon(view.surface, cc, pts)
                    pygame.draw.circle(view.surface, cc, (base[0], base[1]), w)
            elif h["kind"] == "smoke":
                p = view.project(c, r, 18)
                for dx, rad in [(-4, 5), (0, 7), (4, 5)]:
                    pygame.draw.circle(view.surface, (120, 120, 130), (p[0] + dx * view.s / 4, p[1]), rad * view.s / 4)
            else:
                p = view.project(c, r, 6)
                pygame.draw.circle(view.surface, col, p, 5 * view.s / 4)
                pygame.draw.circle(view.surface, (255, 255, 255), p, 5 * view.s / 4, 1)
        for i, r in reversed(list(enumerate(self.ways))):
            pts = [view.project(c + 0.5, rr + 0.5, 0.15 + 0.1 * i) for rr, c in r["cells"]]
            if len(pts) > 1:
                pygame.draw.lines(view.surface, ROUTE_COLORS[i], False, pts, 5 if i == 0 else 3)
        for e in self.world.exits:
            col = {"open": (40, 200, 120), "blocked": (220, 60, 60), "unknown": (240, 180, 50)}[e["status"]]
            c, r = e["x"] / C.CELL, e["y"] / C.CELL
            base, top = view.project(c, r, 0), view.project(c, r, 6)
            pygame.draw.line(view.surface, col, base, top, 3)
            pygame.draw.circle(view.surface, col, top, 5)
        for (r, c), _who in self.plan.starts():
            p = view.project(c + 0.5, r + 0.5, 1.5)
            pygame.draw.circle(view.surface, (230, 70, 150), p, 6)
            pygame.draw.circle(view.surface, (255, 255, 255), p, 6, 1)
        font = pygame.font.SysFont("dejavusans", 15, bold=True)
        for i, r in enumerate(self.ways):                 # numbered badge over each way out
            er, ec = r["exit_cell"]
            p = view.project(ec + 0.5, er + 0.5, 14)
            pygame.draw.circle(view.surface, ROUTE_COLORS[i], p, 13)
            pygame.draw.circle(view.surface, (255, 255, 255), p, 13, 2)
            t = font.render(str(i + 1), True, (10, 14, 20))
            view.surface.blit(t, t.get_rect(center=p))
