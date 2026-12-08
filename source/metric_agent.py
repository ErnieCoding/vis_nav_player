"""
Metric navigation: know where we are to the centimetre, plan the cheapest route through the
maze's free cells, drive it straight, turn only at corners.

    uv run source/build_metric_map.py --data data/<id>     # once, before: the metric map
    uv run source/metric_agent.py --local 3 --data data/tick-21-3
    uv run source/challenge_run.py --agent metric_agent:MetricAgent --challenge <id>

The map (nav/metric_map.py) gives the free 0.2 m cells and the goal pose. Each step:

  where am I    the pose predicted from the move just made (0.03 m a FORWARD tick, 0.06 rad a
                turn tick, measured values for arcs), the turn measured from the last two
                frames where they overlap, then corrected against the floor's checkerboard
                and the walls' grid (nav/floor.py). A drive that did not change the picture
                did not move (pushing a wall: the floor repeats every 0.2 m); a drive that
                twisted the picture hit something, and gets a wider search.
  where to go   Dijkstra over (cell, heading) with the oracle's own costs: 6.67 ticks per
                0.2 m, 26.2 per 90 deg turn, plus the final turn to the goal heading; the next
                waypoint is the end of the straight stretch ahead (the next corner)
  how           turn in place at corners only, by the exact angle toward the next corner
                (which also absorbs any sideways offset); drive straight in long bursts;
                never drive into a wall the camera sees ahead (the map is wrong there:
                block it and re-plan)
  at the goal   onto the cell's centre, turn to the goal heading, check in
"""

from __future__ import annotations

import heapq
import math
from pathlib import Path

import cli
import numpy as np
from nav.floor import floor_view, has_edge, refine
from nav.geometry import rotation_fit
from nav.matching import Matcher
from nav.metric_map import (
    ARC_M,
    ARC_RAD,
    CELL,
    SPAWN,
    MetricMap,
    build_metric_map,
    cell_of,
    metric_map_file,
)
from vis_nav_sdk import Action, Agent, Observation, SessionInfo, run

TICK_M = 0.0301  # measured: one FORWARD tick, 3.01 +- 0.2 cm
TICK_RAD = 0.06  # one LEFT/RIGHT tick (3.4377 deg; 26 ticks = 89.4 +- 0.25 deg measured)
FWD_COST = CELL / 0.03  # the oracle's ticks per cell
TURN_COST = math.radians(90) / TICK_RAD  # the oracle's ticks per quarter turn
DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # heading 0, 90, 180, 270 deg
TURN_TOL = math.radians(2.6)  # turn in place when the bearing is further off than this
ARC_TOL = math.radians(1.6)  # driving: correct with an arc when further off than this
CENTRE_M = 0.035  # a corner's centre counts as reached this close (along the travel)
GOAL_M = 0.04  # the goal's centre counts as reached this close
MAX_BURST = 40  # forward ticks per move at most (1.2 m; measured noise 0.2 cm a tick)
STILL_DIFF = 4.0  # a drive that changed the mean pixel by less than this did not move
WALL_AHEAD_X = 0.08  # a wall base this close to our line of travel...
WALL_MARGIN = 0.12  # ...nearer than the waypoint minus this is in the way
BACKOFF_TICKS = 3
FACE_TOL_DEG = 1.8  # at the goal: turn when further off the goal heading than this
WIDE_GAIN = 0.03  # a wide search's pose wins over the small one's by this much agreement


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
        self.matcher = Matcher()
        self._reset()

    def _reset(self) -> None:
        self.free = set(self.map.free) | {self.goal_cell}
        self.blocked: set = set()  # (cell, cell) moves found impossible this attempt
        self.pose = SPAWN
        self.last_step: int | None = None
        self.last_move: tuple[Action, int] | None = None
        self.last_image = None
        self.last_feat = None
        self.path: list = []
        self.status = ""
        self.mode = "navigate"
        self.stuck = 0  # drives in a row that did not move us
        self.backoff = 0
        self.share = 0.0
        self.track_note = ""
        self.plan_cost = None

    def setup(self, info: SessionInfo) -> None:
        self._reset()

    # -- where am I

    def track(self, obs: Observation) -> None:
        image16 = obs.image.astype(np.int16)
        feat = None
        xy, yaw_deg, wide = 0.02, 1.5, False
        self.track_note = ""
        if self.last_step is not None and self.last_move:
            action, _ = self.last_move
            ticks = obs.step - self.last_step  # what really ran
            drives = bool(action & (Action.FORWARD | Action.BACKWARD))
            turns = bool(action & (Action.LEFT | Action.RIGHT))
            moved = True
            if drives and ticks > 0:
                change = float(np.mean(np.abs(image16 - self.last_image)))
                if change < STILL_DIFF:
                    moved = False
                    self.track_note = f"no move (change {change:.1f})"
            if drives and ticks > 0:
                self.stuck = 0 if moved else self.stuck + 1
            pred = self.predict(self.pose, action, ticks, moved)
            if ticks > 0 and (turns or (drives and ticks <= 3)):
                # the turn from the images: exact for a pure turn, and for a short drive
                # close enough to show a collision's twist
                feat = self.matcher.features(obs.image)
                if self.last_feat is None:
                    self.last_feat = self.matcher.features(self.last_image.astype(np.uint8))
                pa, pb = self.matcher.match(self.last_feat, feat)
                expect = math.degrees(wrap(pred[2] - self.pose[2]))
                if len(pa) >= 12 and abs(expect) < 100:
                    turn, explained = rotation_fit(pa, pb)
                    if explained >= 12 and abs(turn - expect) < 15:
                        if abs(turn - expect) > 2.0:
                            self.track_note += f" image turn {turn:+.1f} vs {expect:+.1f}"
                            wide = drives
                        pred = (pred[0], pred[1], self.pose[2] + math.radians(turn))
            if drives:
                xy = 0.015 + 0.004 * ticks
                yaw_deg = 1.5 + 0.05 * ticks
                wide = wide or not moved
            if turns and not drives:
                xy, yaw_deg = 0.015, 1.5 + 0.06 * ticks
            self.pose = pred
        view = floor_view(obs.image)
        self.view = view
        pose_s, share = refine(self.pose, view, xy=min(xy, 0.08), yaw_deg=min(yaw_deg, 8.0), steps=7)
        if wide or (self.last_move and self.last_move[0] & (Action.FORWARD | Action.BACKWARD)):
            pose_w, share_w = refine(self.pose, view, xy=0.06, yaw_deg=12.0, steps=7, yaw_steps=13)
            if share_w > share + WIDE_GAIN:
                self.track_note += f" wide {share_w:.2f}>{share:.2f}"
                pose_s, share = pose_w, share_w
        if len(view) >= 20:
            self.pose = pose_s
        self.share = share
        self.last_step = obs.step
        self.last_image = image16
        self.last_feat = feat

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
        self.plan_cost = best_cost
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

    @staticmethod
    def waypoint(path: list) -> tuple[tuple[int, int], int]:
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

    def decide(self, obs: Observation, depth: int = 0) -> Action | tuple[Action, int]:
        if self.backoff:
            ticks, self.backoff = self.backoff, 0
            return (Action.BACKWARD, ticks)
        x, y, yaw = self.pose
        if self.stuck >= 2 and self.path and len(self.path) > 1:
            # Two drives that did not move us: a wall the map does not have. Block the move.
            a, b = self.path[0], self.path[1]
            self.blocked |= {(a, b), (b, a)}
            self.stuck = 0
            self.backoff = BACKOFF_TICKS
            self.status = f"stuck between {a} and {b}: blocked, re-planning"
            return (Action.BACKWARD, BACKOFF_TICKS)
        here = self.cell()
        gx, gy, gyaw = self.goal
        if here == self.goal_cell or math.hypot(gx - x, gy - y) < 0.12:
            if math.hypot(gx - x, gy - y) > GOAL_M:
                self.mode = "goal: centre"
                return self.drive_to((gx, gy), stop=0.0)
            self.mode = "goal: heading"
            err = math.degrees(wrap(gyaw - yaw))
            if abs(err) > FACE_TOL_DEG:
                self.status = f"at the goal: turning {err:+.1f} deg to the goal heading"
                return (Action.LEFT if err > 0 else Action.RIGHT, max(1, round(abs(err) / 3.4377)))
            self.status = "at the goal: checking in"
            return Action.CHECKIN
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
        if corner == self.goal_cell:
            target = (gx, gy)
        centre = (here[0] * CELL, here[1] * CELL)
        bearing = math.atan2(target[1] - y, target[0] - x)
        off_centre = math.hypot(centre[0] - x, centre[1] - y)
        if abs(wrap(bearing - yaw)) > math.radians(30) and off_centre > CENTRE_M:
            # a corner: turn only on the cell's centre (driving there first)
            to_centre = math.atan2(centre[1] - y, centre[0] - x)
            along = off_centre * math.cos(wrap(to_centre - yaw))
            if abs(along) > CENTRE_M:
                self.status = f"to the centre of {here} before turning toward {corner}"
                return self.drive_to(centre, stop=0.0)
        if self.wall_ahead(target):
            # the camera sees a wall before the waypoint: the map is wrong here
            nxt = self.path[1] if len(self.path) > 1 else corner
            self.blocked |= {(here, nxt), (nxt, here)}
            self.status = f"wall ahead between {here} and {nxt}: blocked, re-planning"
            if depth < 3:
                return self.decide(obs, depth + 1)
        self.status = f"at {here}: {len(self.path) - 1} cells to go, heading for {corner}"
        return self.drive_to(target, stop=0.0)

    def wall_ahead(self, target) -> bool:
        """Does the camera see a wall's base on our line of travel, before ``target``?"""
        x, y, yaw = self.pose
        dist = math.hypot(target[0] - x, target[1] - y)
        bearing = wrap(math.atan2(target[1] - y, target[0] - x) - yaw)
        if dist < 0.15 or abs(bearing) > math.radians(10) or not len(self.view.wall_x):
            return False
        in_way = (np.abs(self.view.wall_x) < WALL_AHEAD_X) & (
            self.view.wall_z < dist - WALL_MARGIN
        )
        return int(in_way.sum()) >= 3

    def drive_to(self, target, stop: float) -> tuple[Action, int]:
        x, y, yaw = self.pose
        dx, dy = target[0] - x, target[1] - y
        dist = math.hypot(dx, dy)
        err = wrap(math.atan2(dy, dx) - yaw)
        if abs(err) > TURN_TOL and (abs(err) > math.radians(12) or dist < 0.3):
            if dist < 0.02:
                return (Action.FORWARD, 1)
            ticks = max(1, round(abs(err) / TICK_RAD))
            if abs(err) > math.radians(100) and dist < 0.08:
                # just behind us and close: back up instead of turning around
                return (Action.BACKWARD, max(1, round(dist / TICK_M)))
            return (Action.LEFT if err > 0 else Action.RIGHT, ticks)
        along = dist * math.cos(err) - stop
        ticks = max(1, min(MAX_BURST, round(along / TICK_M)))
        if abs(err) > ARC_TOL and along > 0.15:
            arc = max(1, min(ticks, round(abs(err) / ARC_RAD)))
            return (Action.FORWARD | (Action.LEFT if err > 0 else Action.RIGHT), arc)
        return (Action.FORWARD, ticks)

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
            "plan_cost": None if self.plan_cost is None else round(self.plan_cost, 1),
            "blocked": len(self.blocked) // 2,
            "track": self.track_note,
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
