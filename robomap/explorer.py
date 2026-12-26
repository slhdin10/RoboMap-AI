"""Frontier-based autonomous exploration on the robot's own (believed) map.

The robot only uses what it has mapped itself, never the ground truth:
  1. find "frontiers": free cells next to unknown space;
  2. search the cheapest path to one, staying in the middle of free space;
  3. drive there while sweeping the sonar, re-planning as the map grows.
"""

import heapq

import numpy as np
from scipy import ndimage

from . import config as C

_NEIGH = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


class Explorer:
    def __init__(self):
        self.path = []              # (x, y) waypoints in cm
        self.done = False
        self.spin_left = 360.0      # start with a full turn to look around
        self.backoff = 0
        self.failures = 0
        self.blacklist = np.zeros((C.MAP_ROWS, C.MAP_COLS), dtype=bool)
        self.goal = None
        self.t_plan = -1e9
        self.t_progress = 0.0
        self.last_pos = None
        self.bumps = 0
        self.goal_brakes = 0
        self.brakes = 0

    # ------------------------------------------------------------------
    def plan(self, L, x, y, no_go=None):
        occ = L > C.KNOWN_THRESHOLD
        if no_go is not None:          # e.g. fire zones known from the photo analysis
            occ = occ | no_go
        free = L < -C.KNOWN_THRESHOLD
        unknown = ~(occ | free)
        start = (min(int(y // C.CELL), C.MAP_ROWS - 1), min(int(x // C.CELL), C.MAP_COLS - 1))
        for margin in (2, 1):          # keep 20 cm from known obstacles; 10 cm only if no other way
            blocked = ndimage.binary_dilation(occ, iterations=margin)
            walkable = free & ~blocked
            frontier = walkable & ndimage.binary_dilation(unknown) & ~self.blacklist
            walkable = walkable.copy()
            walkable[start] = True
            # let the car leave a spot that is too close to a wall, but only by moving away from it
            r0, c0 = start
            near = free & ~ndimage.binary_dilation(occ, iterations=1)
            walkable[max(0, r0 - 2):r0 + 3, max(0, c0 - 2):c0 + 3] |= near[max(0, r0 - 2):r0 + 3, max(0, c0 - 2):c0 + 3]
            # stay in the middle of free space: cells close to obstacles cost more
            clearance = ndimage.distance_transform_edt(~occ)
            cost = 1.0 + 3.0 * np.clip(4.0 - clearance, 0, None)
            cells = self._search(walkable, frontier, start, cost)
            if cells:
                self.goal = cells[-1]
                self.path = [((c + 0.5) * C.CELL, (r + 0.5) * C.CELL) for r, c in cells[2::2]]
                if not self.path or self.path[-1] != ((cells[-1][1] + 0.5) * C.CELL, (cells[-1][0] + 0.5) * C.CELL):
                    self.path.append(((cells[-1][1] + 0.5) * C.CELL, (cells[-1][0] + 0.5) * C.CELL))
                return True
        self.path, self.goal = [], None
        return False

    @staticmethod
    def _search(walkable, frontier, start, cost):
        """Dijkstra from the car to the cheapest frontier cell."""
        dist = {start: 0.0}
        prev = {start: None}
        heap = [(0.0, start)]
        while heap:
            d, cur = heapq.heappop(heap)
            if d > dist[cur]:
                continue
            if frontier[cur] and max(abs(cur[0] - start[0]), abs(cur[1] - start[1])) > 3:
                out = []
                while cur is not None:
                    out.append(cur)
                    cur = prev[cur]
                return out[::-1]
            for dr, dc in _NEIGH:
                nxt = (cur[0] + dr, cur[1] + dc)
                if 0 <= nxt[0] < C.MAP_ROWS and 0 <= nxt[1] < C.MAP_COLS and walkable[nxt]:
                    nd = d + (1.414 if dr and dc else 1.0) * cost[nxt]
                    if nd < dist.get(nxt, np.inf):
                        dist[nxt] = nd
                        prev[nxt] = cur
                        heapq.heappush(heap, (nd, nxt))
        return None

    def _abandon_goal(self):
        if self.goal is not None:
            r, c = self.goal
            self.blacklist[max(0, r - 2):r + 3, max(0, c - 2):c + 3] = True
        self.path, self.goal = [], None

    # ------------------------------------------------------------------
    def update(self, robot, L, now, no_go=None, front_cm=None):
        """Decide this frame's target (speed cm/frame, turn rate deg/frame)."""
        if self.backoff > 0:
            self.backoff -= 1
            return -0.7, 0.0
        if self.spin_left > 0:
            self.spin_left -= abs(robot.w) if abs(robot.w) > 0.5 else 0.5
            return 0.0, C.ROBOT_TURN

        # Stuck detection: no progress for 2.5 s while following a path
        pos = (robot.x, robot.y)
        if self.last_pos is None or np.hypot(pos[0] - self.last_pos[0], pos[1] - self.last_pos[1]) > 15:
            self.last_pos, self.t_progress = pos, now
        elif self.path and now - self.t_progress > 2.5:
            self._abandon_goal()
            self.t_progress = now

        if not self.path or now - self.t_plan > 1.5:
            if self.done and now - self.t_plan < 4.0:
                return 0.0, 0.0
            self.t_plan = now
            old_goal = self.goal
            if self.plan(L, robot.x, robot.y, no_go):
                self.failures, self.done = 0, False
                if self.goal != old_goal:
                    self.goal_brakes = 0
            else:
                self.failures += 1
                if self.failures <= 2:
                    self.spin_left = 360.0      # look around, then try again
                else:
                    self.done = True
                return 0.0, 0.0

        # Pure pursuit: aim at a point ~35 cm ahead on the path, so the car follows curves
        while len(self.path) > 1 and np.hypot(self.path[0][0] - robot.x, self.path[0][1] - robot.y) < 18:
            self.path.pop(0)
        target = self.path[-1]
        for p in self.path:
            if np.hypot(p[0] - robot.x, p[1] - robot.y) >= 35:
                target = p
                break
        dist_goal = np.hypot(self.path[-1][0] - robot.x, self.path[-1][1] - robot.y)
        if dist_goal < C.CELL * 0.8:
            self.path = []
            return 0.0, 0.0
        want = np.degrees(np.arctan2(target[1] - robot.y, target[0] - robot.x))
        err = (want - robot.angle + 180) % 360 - 180
        w = float(np.clip(0.12 * err, -C.ROBOT_TURN, C.ROBOT_TURN))
        if abs(err) > 50:                       # facing the wrong way: turn first
            return 0.0, w
        v = C.ROBOT_SPEED * np.cos(np.radians(err)) ** 2
        v *= np.clip(dist_goal / 40.0, 0.4, 1.0)                    # slow down near the goal
        if front_cm is not None and front_cm < 100:                 # slow down near obstacles
            v *= np.clip((front_cm - 30.0) / 70.0, 0.3, 1.0)
        if self.obstacle_ahead(robot, L, front_cm):
            self.brakes += 1
            self.goal_brakes += 1
            robot.v = min(robot.v, 0.0)          # emergency stop
            if self.goal_brakes > 3:            # this goal keeps being blocked: give it up
                self._abandon_goal()
            else:                               # something is in the way: stop and re-plan
                self.path = []
            self.t_plan = -1e9
            return 0.0, w
        return float(v), w

    @staticmethod
    def obstacle_ahead(robot, L, front_cm):
        """Brake check before moving: the last echoes in front, and the car's own map."""
        if front_cm is not None and front_cm < C.ROBOT_RADIUS + 18:
            Explorer.sonar_brakes = getattr(Explorer, "sonar_brakes", 0) + 1
            return True
        a = np.radians(robot.angle)
        look = 4 + robot.v * 6                              # where the car will be in a few frames
        nx = robot.x + look * np.cos(a)
        ny = robot.y + look * np.sin(a)
        rel = np.radians(np.arange(-80, 81, 16))           # front half of the bumper
        px = list(nx + (C.ROBOT_RADIUS + 2) * np.cos(a + rel))
        py = list(ny + (C.ROBOT_RADIUS + 2) * np.sin(a + rel))
        for fwd in (C.ROBOT_RADIUS + 12, C.ROBOT_RADIUS + 20):   # look a bit further straight ahead
            for side in (-(C.ROBOT_RADIUS - 3), 0.0, C.ROBOT_RADIUS - 3):
                px.append(robot.x + fwd * np.cos(a) - side * np.sin(a))
                py.append(robot.y + fwd * np.sin(a) + side * np.cos(a))
        for x, y in zip(px, py):
            r, c = int(y // C.CELL), int(x // C.CELL)
            if not (0 <= r < C.MAP_ROWS and 0 <= c < C.MAP_COLS) or L[r, c] > C.KNOWN_THRESHOLD:
                return True
        return False

    def on_blocked(self, backing_up=False):
        if backing_up:                  # something behind too: stop reversing
            self.backoff = 0
            return
        self.bumps += 1
        self.backoff = 6
        self._abandon_goal()
        self.t_plan = -1e9
