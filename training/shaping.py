"""Bounded, pixel-derived training rewards for Combat Tank.

The policy never receives privileged state: every signal here is derived from
the same raw RGB frame that is subsequently preprocessed for the policy.
"""
from collections import deque
import cv2
import numpy as np


TANK_A_COLOR = np.array([111, 111, 225])
TANK_B_COLOR = np.array([198, 111, 193])
WALL_COLOR = np.array([238, 209, 128])
FIRE_ACTIONS = frozenset((1, 11, 12, 14, 15, 16, 17))
MOVE_ACTIONS = frozenset((3, 4, 6, 7, 8, 9, 11, 12, 14, 15, 16, 17))


def _centroid(frame, color, tolerance=10):
    low = np.clip(color - tolerance, 0, 255).astype(np.uint8)
    high = np.clip(color + tolerance, 0, 255).astype(np.uint8)
    mask = cv2.inRange(np.asarray(frame), low, high)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def direct_los_potential(frame, tolerance=10, samples=200, wall_thickness=1) -> float:
    """Return 1 only when both tanks are visible with no wall between them."""
    frame = np.asarray(frame)
    first = _centroid(frame, TANK_A_COLOR, tolerance)
    second = _centroid(frame, TANK_B_COLOR, tolerance)
    if first is None or second is None:
        return 0.0

    low = np.clip(WALL_COLOR - tolerance, 0, 255).astype(np.uint8)
    high = np.clip(WALL_COLOR + tolerance, 0, 255).astype(np.uint8)
    walls = cv2.inRange(frame, low, high)
    if wall_thickness:
        width = 2 * wall_thickness + 1
        walls = cv2.dilate(walls, np.ones((width, width), dtype=np.uint8))
    height, width = walls.shape
    t = np.linspace(0.0, 1.0, samples)
    xs = np.clip(np.rint(first[0] + (second[0] - first[0]) * t).astype(int), 0, width - 1)
    ys = np.clip(np.rint(first[1] + (second[1] - first[1]) * t).astype(int), 0, height - 1)
    return float(not walls[ys, xs].any())


def potential_shaping(previous: float, following: float, gamma: float) -> float:
    """Ng et al. potential shaping term, gamma*Phi(s') - Phi(s)."""
    return gamma * following - previous


def combat_state_target(frame, live_side: str, tolerance=10):
    """Dense visual-supervision target: self/foe xy positions and direct LOS.

    Coordinates are normalized to [0, 1]. The target is derived only from
    pixels available to the policy, not emulator RAM or privileged state.
    """
    frame = np.asarray(frame)
    first = _centroid(frame, TANK_A_COLOR, tolerance)
    second = _centroid(frame, TANK_B_COLOR, tolerance)
    if first is None or second is None:
        return np.zeros(5, dtype=np.float32), 0.0
    own, foe = (first, second) if live_side == "first_0" else (second, first)
    h, w = frame.shape[:2]
    target = np.asarray([
        own[0] / max(w - 1, 1), own[1] / max(h - 1, 1),
        foe[0] / max(w - 1, 1), foe[1] / max(h - 1, 1),
        direct_los_potential(frame, tolerance=tolerance),
    ], dtype=np.float32)
    return target, 1.0


class CombatRewardShaper:
    """Small dense signals whose combined influence stays below a real hit.

    Navigation uses change in coarse maze-path distance, rather than a
    standing proximity bonus.  All components have independent episode caps,
    preventing any single heuristic from becoming the objective.
    """

    def __init__(self, scale=1.0, grid_size=8):
        self.scale = float(scale)
        self.grid_size = int(grid_size)
        self.reset_state()

    def reset_state(self):
        self.side = "first_0"
        self.previous_own = None
        self.previous_distance = None
        self.previous_los = False
        self.blocked_run = 0
        self.scored = False
        self.visited = set()
        self.free_grid = None
        self.spent = {"navigation": 0.0, "stuck": 0.0, "los": 0.0,
                      "bad_shot": 0.0, "exploration": 0.0,
                      "scoreless": 0.0}

    def set_scale(self, scale):
        self.scale = float(scale)

    @staticmethod
    def _positions(frame, side):
        first = _centroid(frame, TANK_A_COLOR)
        second = _centroid(frame, TANK_B_COLOR)
        if first is None or second is None:
            return None, None
        return (first, second) if side == "first_0" else (second, first)

    def _make_grid(self, frame):
        low = np.clip(WALL_COLOR - 10, 0, 255).astype(np.uint8)
        high = np.clip(WALL_COLOR + 10, 0, 255).astype(np.uint8)
        walls = cv2.inRange(np.asarray(frame), low, high) > 0
        h, w = walls.shape
        gh = (h + self.grid_size - 1) // self.grid_size
        gw = (w + self.grid_size - 1) // self.grid_size
        blocked = np.zeros((gh, gw), dtype=bool)
        for y in range(gh):
            for x in range(gw):
                cell = walls[y*self.grid_size:min((y+1)*self.grid_size, h),
                             x*self.grid_size:min((x+1)*self.grid_size, w)]
                blocked[y, x] = bool(cell.mean() > 0.10)
        # The outer Atari border is not navigable.
        blocked[[0, -1], :] = True
        blocked[:, [0, -1]] = True
        return ~blocked

    def _cell(self, point):
        return (int(point[1] // self.grid_size), int(point[0] // self.grid_size))

    def _nearest_free(self, cell):
        if self.free_grid is None:
            return None
        h, w = self.free_grid.shape
        y, x = np.clip(cell, (0, 0), (h - 1, w - 1))
        y, x = int(y), int(x)
        if self.free_grid[y, x]:
            return y, x
        for radius in range(1, 4):
            for yy in range(max(0, y-radius), min(h, y+radius+1)):
                for xx in range(max(0, x-radius), min(w, x+radius+1)):
                    if self.free_grid[yy, xx]:
                        return yy, xx
        return None

    def _path_distance(self, own, foe):
        start = self._nearest_free(self._cell(own))
        goal = self._nearest_free(self._cell(foe))
        if start is None or goal is None:
            return None
        if start == goal:
            return 0.0
        h, w = self.free_grid.shape
        queue = deque([(start[0], start[1], 0)])
        seen = {start}
        while queue:
            y, x, distance = queue.popleft()
            for dy, dx in ((-1,0),(1,0),(0,-1),(0,1),
                           (-1,-1),(-1,1),(1,-1),(1,1)):
                yy, xx = y+dy, x+dx
                if not (0 <= yy < h and 0 <= xx < w):
                    continue
                nxt = (yy, xx)
                if nxt in seen or not self.free_grid[yy, xx]:
                    continue
                if nxt == goal:
                    return float(distance + (1.4142 if dy and dx else 1.0))
                seen.add(nxt)
                queue.append((yy, xx, distance + (1.4142 if dy and dx else 1.0)))
        return None

    def _bounded(self, name, value, cap):
        remaining = max(0.0, float(cap) - self.spent[name])
        value = float(np.clip(value, -remaining, remaining))
        self.spent[name] += abs(value)
        return value

    def reset(self, frame, side):
        self.reset_state()
        self.side = side
        self.free_grid = self._make_grid(frame)
        own, foe = self._positions(frame, side)
        if own is not None:
            self.previous_own = own
            self.previous_distance = self._path_distance(own, foe)
            self.previous_los = bool(direct_los_potential(frame))
            self.visited.add(self._cell(own))

    def step(self, frame, side, action, environment_reward, done):
        components = {name: 0.0 for name in self.spent}
        self.scored |= bool(environment_reward != 0)
        own, foe = self._positions(frame, side)
        if own is not None and not done:
            distance = self._path_distance(own, foe)
            if distance is not None and self.previous_distance is not None:
                delta = self.previous_distance - distance
                components["navigation"] = self._bounded(
                    "navigation", np.clip(delta * 0.00075, -0.0015, 0.0015), 0.15)

            displacement = (None if self.previous_own is None else
                            float(np.hypot(own[0]-self.previous_own[0],
                                           own[1]-self.previous_own[1])))
            if int(action) in MOVE_ACTIONS and displacement is not None and displacement < 0.35:
                self.blocked_run += 1
            else:
                self.blocked_run = 0
            if self.blocked_run > 12:
                components["stuck"] = self._bounded("stuck", -0.0005, 0.10)

            los = bool(direct_los_potential(frame))
            if los and not self.previous_los:
                components["los"] = self._bounded("los", 0.01, 0.05)
            elif self.previous_los and not los:
                components["los"] = self._bounded("los", -0.005, 0.05)
            if int(action) in FIRE_ACTIONS and not los:
                components["bad_shot"] = self._bounded("bad_shot", -0.0002, 0.05)

            cell = self._cell(own)
            if cell not in self.visited:
                self.visited.add(cell)
                components["exploration"] = self._bounded("exploration", 0.002, 0.05)
            self.previous_own = own
            self.previous_distance = distance
            self.previous_los = los

        if done and not self.scored:
            components["scoreless"] = self._bounded("scoreless", -0.02, 0.02)
        return {name: value * self.scale for name, value in components.items()}
