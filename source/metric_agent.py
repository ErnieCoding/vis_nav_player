"""
Metric navigation: know where we are to the centimetre, plan the cheapest route through the
maze's free cells, drive it straight, turn only at corners.

    uv run source/build_metric_map.py --data data/<id>     # once, before: the metric map
    uv run source/metric_agent.py --local 3 --data data/tick-21-3
    uv run source/challenge_run.py --agent metric_agent:MetricAgent --challenge <id>

The map (nav/metric_map.py) gives the free 0.2 m cells and the goal pose. Each step:

  where am I    the pose predicted from the move just made (0.03 m a FORWARD tick, 3.44 deg a
                turn tick, measured values for arcs), corrected against the floor's
                checkerboard and the walls' grid (nav/floor.py); a drive that did not change
                the picture did not move (pushing a wall: the floor repeats every 0.2 m)
  where to go   Dijkstra over (cell, heading) with the oracle's own costs: 6.67 ticks per
                0.2 m, 26.2 per 90 deg turn, plus the final turn to the goal heading; the next
                waypoint is the end of the straight stretch ahead (the next corner)
  how           turn in place at corners only; drive straight, correcting small heading
                errors with arcs; never drive into a wall the camera sees ahead (the map is
                wrong there: block it and re-plan)
  at the goal   onto the cell's centre, turn to the goal heading, check in
"""

from __future__ import annotations

import heapq
import math
from pathlib import Path

import cli
import numpy as np
from nav.floor import floor_view, has_edge, refine
from nav.homing import Facing
from nav.matching import Matcher
from nav.metric_map import (
    ARC_M,
    ARC_RAD,
    CELL,
    SPAWN,
    TICK_M,
    TICK_RAD,
    MetricMap,
    build_metric_map,
    cell_of,
    metric_map_file,
)
from vis_nav_sdk import Action, Agent, Observation, SessionInfo, run

FWD_COST = CELL / TICK_M  # ticks per cell
TURN_COST = math.radians(90) / TICK_RAD  # ticks per quarter turn
DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # heading 0, 90, 180, 270 deg
TURN_TOL = math.radians(4.0)  # at a corner: turn in place when further off than this
ARC_TOL = math.radians(2.0)  # driving: correct with an arc when further off than this
REACHED_M = 0.03  # a corner / the goal centre counts as reached this close
MAX_BURST = 8  # forward ticks per move at most (then look again)
STILL_DIFF = 6.0  # a drive that changed the mean pixel by less than this did not move
WALL_AHEAD_X = 0.10  # a wall base this close to our line of travel...
WALL_MARGIN = 0.08  # ...nearer than the waypoint plus this is in the way
BACKOFF_TICKS = 2
FACE_TOL_DEG = 3.0  # at the goal: correct the heading when the front view says this far off
FACE_SURE = 20  # ...on this much evidence (matches a pure turn explains)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class MetricAgent(Agent):
    def __init__(self, data_dir: Path) -> None:
        path = metric_map_file(data_dir)
        if path.exists():
            self.map = MetricMap.load(path)
        else:
            self.map = build_metric_map(data_dir)
            self.map.save(path)
        self.goal = self.map.goal
        self.goal_cell = self.map.goal_cell
        self.facing = Facing(Matcher())
        self._reset()

    def _reset(self) -> None:
        self.free = set(self.map.free) | {self.goal_cell}
        self.blocked: set = set()  # (cell, cell) moves found impossible this attempt
        self.pose = SPAWN
        self.sig_xy, self.sig_yaw = 0.01, math.radians(1.0)
        self.last_step: int | None = None
        self.last_move: tuple[Action, int] | None = None
        self.last_image = None
        self.path: list = []
        self.status = ""
        self.mode = "navigate"
        self.stuck = 0  # drives in a row that did not move us
        self.backoff = 0
        self.faced = 0
        self.share = 0.0

    def setup(self, info: SessionInfo) -> None:
        self._reset()
        self.facing.start(info)

    # -- where am I

    def track(self, obs: Observation) -> None:
        moved_ok = True
        if self.last_step is not None and obs.step != self.last_step and self.last_move:
            action, _ = self.last_move
            ticks = obs.step - self.last_step  # what really ran
            drives = bool(action & (Action.FORWARD | Action.BACKWARD))
            if drives and self.last_image is not None:
                change = float(np.mean(np.abs(obs.image.astype(np.int16) - self.last_image)))
                if change < STILL_DIFF:
                    moved_ok = False
            self.pose = self.predict(self.pose, action, ticks, moved_ok)
            self.sig_xy += 0.01 * ticks * drives
            self.sig_yaw += math.radians(0.3) * ticks
            self.stuck = 0 if moved_ok or not drives else self.stuck + 1
        view = floor_view(obs.image)
        self.view = view
        xy = min(0.09, max(0.03, 2.5 * self.sig_xy))  # under half the 0.2 m wall spacing
        yaw_deg = min(30.0, max(3.0, math.degrees(2.5 * self.sig_yaw)))
        self.pose, self.share = refine(self.pose, view, xy=xy, yaw_deg=yaw_deg, steps=9)
        if has_edge(view) or len(view.wall_x) > 20:
            self.sig_xy, self.sig_yaw = 0.005, math.radians(0.5)
        self.last_step = obs.step
        self.last_image = obs.image.astype(np.int16)

    @staticmethod
    def predict(pose, action: Action, ticks: int, moved: bool):
        x, y, yaw = pose
        fwd = bool(action & Action.FORWARD) - bool(action & Action.BACKWARD)
        turn = bool(action & Action.LEFT) - bool(action & Action.RIGHT)
        if fwd and turn:
            step_m, step_rad = ARC_M, ARC_RAD * turn * fwd
        else:
            step_m, step_rad = TICK_M, TICK_RAD * turn
        for _ in range(ticks):
            yaw += step_rad
            if fwd and moved:
                x += fwd * step_m * math.cos(yaw)
                y += fwd * step_m * math.sin(yaw)
        return x, y, yaw

    def cell(self) -> tuple[int, int]:
        c = cell_of(self.pose[0], self.pose[1])
        if c in self.free:
            return c
        x, y = self.pose[0], self.pose[1]
        return min(self.free, key=lambda d: math.hypot(d[0] * CELL - x, d[1] * CELL - y))

    # -- where to go

    def plan(self, start: tuple[int, int]) -> list[tuple[int, int]]:
        """The cheapest cell path from ``start`` to the goal: Dijkstra over (cell, heading)
        with the oracle's costs (moves, quarter turns, the final turn to the goal heading)."""
        yaw = self.pose[2]
        dist: dict = {}
        prev: dict = {}
        heap = []
        for d in range(4):
            cost = abs(wrap(math.radians(90 * d) - yaw)) / TICK_RAD
            heapq.heappush(heap, (cost, start, d))
            dist[(start, d)] = cost
        best_end, best_cost = None, math.inf
        gyaw = self.goal[2]
        while heap:
            cost, c, d = heapq.heappop(heap)
            if cost > dist.get((c, d), math.inf) or cost >= best_cost:
                continue
            if c == self.goal_cell:
                total = cost + abs(wrap(gyaw - math.radians(90 * d))) / TICK_RAD
                if total < best_cost:
                    best_end, best_cost = (c, d), total
            steps = [((c[0] + DIRS[d][0], c[1] + DIRS[d][1]), d, FWD_COST)]
            steps += [(c, (d + 1) % 4, TURN_COST), (c, (d + 3) % 4, TURN_COST)]
            for n, nd, step in steps:
                if n != c and (n not in self.free or (c, n) in self.blocked):
                    continue
                new = cost + step
                if new < dist.get((n, nd), math.inf):
                    dist[(n, nd)] = new
                    prev[(n, nd)] = (c, d)
                    heapq.heappush(heap, (new, n, nd))
        if best_end is None:
            return []
        states, s = [], best_end
        while True:
            states.append(s)
            if s not in prev:
                break
            s = prev[s]
        cells = []
        for c, _ in reversed(states):
            if not cells or cells[-1] != c:
                cells.append(c)
        return cells

    def waypoint(self, path: list) -> tuple[tuple[int, int], int]:
        """The end of the straight stretch that starts the path, and its index."""
        if len(path) < 2:
            return path[0], 0
        step = (path[1][0] - path[0][0], path[1][1] - path[0][1])
        k = 1
        while (
            k + 1 < len(path) and (path[k + 1][0] - path[k][0], path[k + 1][1] - path[k][1]) == step
        ):
            k += 1
        return path[k], k

    # -- deciding

    def act(self, obs: Observation) -> Action | tuple[Action, int]:
        self.track(obs)
        move = self.decide(obs)
        self.last_move = move if isinstance(move, tuple) else (move, 1)
        return move

    def decide(self, obs: Observation) -> Action | tuple[Action, int]:
        if self.backoff:
            ticks, self.backoff = self.backoff, 0
            return (Action.BACKWARD, ticks)
        here = self.cell()
        if self.stuck >= 2 and self.path and len(self.path) > 1:
            # Two drives that did not move us: a wall the map does not have. Block the move.
            a, b = self.path[0], self.path[1]
            self.blocked |= {(a, b), (b, a)}
            self.stuck = 0
            self.backoff = BACKOFF_TICKS
            self.status = f"stuck between {a} and {b}: blocked, re-planning"
        x, y, yaw = self.pose
        if here == self.goal_cell:
            gx, gy, gyaw = self.goal
            if math.hypot(gx - x, gy - y) > REACHED_M:
                self.mode = "goal: centre"
                return self.drive_to((gx, gy), final=True)
            self.mode = "goal: heading"
            return self.line_up(obs.image, gyaw)
        self.mode = "navigate"
        self.path = self.plan(here)
        if not self.path:
            self.status = "no route: unblocking everything"
            self.blocked.clear()
            self.path = self.plan(here)
            if not self.path:
                return (Action.LEFT, 6)
        corner, k = self.waypoint(self.path)
        target = (corner[0] * CELL, corner[1] * CELL)
        centre = (here[0] * CELL, here[1] * CELL)
        bearing = math.atan2(target[1] - y, target[0] - x)
        if (
            abs(wrap(bearing - yaw)) > math.radians(45)
            and math.hypot(centre[0] - x, centre[1] - y) > REACHED_M
        ):
            # a corner: turn only once on the cell's centre
            ahead = abs(wrap(math.atan2(centre[1] - y, centre[0] - x) - yaw)) < math.pi / 2
            if ahead or math.hypot(centre[0] - x, centre[1] - y) > 0.06:
                self.status = f"to the centre of {here} before turning toward {corner}"
                return self.drive_to(centre, final=False)
        if self.wall_ahead(target):
            # the camera sees a wall before the waypoint: the map is wrong here
            nxt = self.path[1] if len(self.path) > 1 else corner
            self.blocked |= {(here, nxt), (nxt, here)}
            self.status = f"wall ahead between {here} and {nxt}: blocked, re-planning"
            return self.decide(obs)
        self.status = f"at {here}: {len(self.path) - 1} cells to go, heading for {corner}"
        return self.drive_to(target, final=False)

    def wall_ahead(self, target) -> bool:
        """Does the camera see a wall's base on our line of travel, before ``target``?"""
        x, y, yaw = self.pose
        dist = math.hypot(target[0] - x, target[1] - y)
        bearing = wrap(math.atan2(target[1] - y, target[0] - x) - yaw)
        if dist < 0.15 or abs(bearing) > math.radians(10) or not len(self.view.wall_x):
            return False
        in_way = (np.abs(self.view.wall_x) < WALL_AHEAD_X) & (self.view.wall_z < dist - WALL_MARGIN)
        return int(in_way.sum()) >= 3

    def drive_to(self, target, final: bool) -> tuple[Action, int]:
        x, y, yaw = self.pose
        dx, dy = target[0] - x, target[1] - y
        dist = math.hypot(dx, dy)
        err = wrap(math.atan2(dy, dx) - yaw)
        if dist > REACHED_M and abs(err) > TURN_TOL:
            if abs(err) > math.radians(20) or dist < 0.25:
                ticks = max(1, round(abs(err) / TICK_RAD))
                return (Action.LEFT if err > 0 else Action.RIGHT, ticks)
        along = dist * math.cos(err)
        ticks = max(1, min(MAX_BURST, round(along / TICK_M)))
        if abs(err) > ARC_TOL and along > 0.1:
            arc = max(1, min(ticks, round(abs(err) / ARC_RAD)))
            return (Action.FORWARD | (Action.LEFT if err > 0 else Action.RIGHT), arc)
        return (Action.FORWARD, ticks)

    def line_up(self, image, goal_yaw: float) -> Action | tuple[Action, int]:
        """On the goal's centre: face the goal heading, cross-check with the front view."""
        err = math.degrees(wrap(goal_yaw - self.pose[2]))
        if abs(err) > 1.72:
            self.status = f"at the goal: turning {err:+.1f} deg to the goal heading"
            return (Action.LEFT if err > 0 else Action.RIGHT, max(1, round(abs(err) / 3.44)))
        if self.faced < 1:
            self.faced += 1
            measured = self.facing.turn_to_front(image)
            if measured is not None:
                turn, explained, matches = measured
                if explained >= FACE_SURE and abs(turn) > FACE_TOL_DEG:
                    self.status = f"at the goal: the front view says {turn:+.1f} deg"
                    return (
                        Action.LEFT if turn > 0 else Action.RIGHT,
                        max(1, round(abs(turn) / 3.44)),
                    )
        self.status = "at the goal: checking in"
        return Action.CHECKIN

    # -- for the flight recorder and the window

    def debug(self) -> dict:
        x, y, yaw = self.pose
        return {
            "mode": self.mode,
            "pose": [round(x, 3), round(y, 3), round(math.degrees(yaw), 1)],
            "cell": list(self.cell()),
            "share": round(self.share, 3),
            "floor_px": len(self.view) if hasattr(self, "view") else 0,
            "walls": len(self.view.wall_x) if hasattr(self, "view") else 0,
            "to_go": len(self.path) - 1 if self.path else None,
            "blocked": len(self.blocked) // 2,
            "status": self.status,
        }

    def hud(self) -> list[str]:
        x, y, yaw = self.pose
        return [f"pose ({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg)", self.status[:70]]


if __name__ == "__main__":
    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data folder")
    args = parser.parse_args()
    agent = MetricAgent(cli.exploration_data(args, args.data))
    run(agent, cli.challenge(args), **cli.run_options(args))
