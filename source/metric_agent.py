"""
Metric navigation: know where we are to the centimetre, plan the cheapest route through the
maze's free cells, drive it straight, turn only at corners.

    uv run source/build_metric_map.py --data data/<id>     # once, before: the metric map
    uv run source/metric_agent.py --local 3 --data data/tick-21-3
    uv run source/challenge_run.py --agent metric_agent:MetricAgent --challenge <id>

The map (nav/metric_map.py) gives the free 0.2 m cells and the goal pose. Each step:

  where am I    the pose predicted from the move just made (0.0301 m a FORWARD tick, 0.06 rad
                a turn tick, measured values for arcs), the turn measured from the last two
                frames where they overlap, then corrected against the floor's checkerboard
                and the walls' grid (nav/floor.py). A drive that did not change the picture
                did not move (pushing a wall: the floor repeats every 0.2 m); a drive that
                twisted the picture hit something, and gets a wider search; a pose that no
                longer explains the frame (wall bases off the grid lines) is searched for
                all around.
  where to go   Dijkstra over (cell, heading) with the oracle's own costs: 6.67 ticks per
                0.2 m, 26.2 per 90 deg turn, plus the final turn to the goal heading. The
                route is kept (no flip-flopping between equal routes) until we leave it or a
                move on it proves impossible.
  how           drive each straight stretch along the cells' centre line (steering toward a
                point a little ahead on the line, with arcs: cheap); at a corner, stop on the
                cell's centre along the travel direction and turn in place by the exact angle;
                never drive into a wall the camera sees across the route (the map is wrong
                there: block it and re-plan)
  at the goal   onto the cell's centre, turn to the goal heading, check in
"""

from __future__ import annotations

import heapq
import math
from pathlib import Path

import cli
import numpy as np
from nav.floor import fit_shares, floor_view, refine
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
TICK_DEG = math.degrees(TICK_RAD)
FWD_COST = CELL / 0.03  # the oracle's ticks per cell
TURN_COST = math.radians(90) / TICK_RAD  # the oracle's ticks per quarter turn
DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # heading 0, 90, 180, 270 deg
ALIGNED = math.radians(25)  # heading this close to a stretch's direction: drive it
CENTRE_M = 0.03  # a corner's centre counts as reached this close (along the travel)
GOAL_M = 0.035  # the goal's centre counts as reached this close
LOOKAHEAD = 0.30  # steer toward the centre line this far ahead
ARC_TOL = math.radians(2.0)  # correct the heading with an arc when further off than this
MAX_ARC = 6  # arc ticks per move at most (then look again)
MAX_BURST = 20  # forward ticks per move at most (0.6 m: then look again)
STILL_DIFF = 4.0  # a drive that changed the mean pixel by less than this did not move
WALL_ON_ROUTE = 0.04  # a wall base this close to the route's centre line blocks it...
WALL_POINTS = 6  # ...when this many are, before the stretch's end
BACKOFF_TICKS = 3
FACE_TOL_DEG = 2.2  # at the goal: turn when further off the goal heading than this
WIDE_GAIN = 0.03  # a wide search's pose wins over the small one's by this much agreement
LOST_LINES = 0.45  # fewer wall base points than this share on grid lines: lost
LOST_COLOUR = 0.85  # fewer floor pixels than this share of the right colour: lost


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
        self.path_i = 0
        self.status = ""
        self.mode = "navigate"
        self.stuck = 0  # drives in a row that did not move us
        self.share = 0.0
        self.shares = (float("nan"), float("nan"))
        self.track_note = ""
        self.plan_cost = None
        self.replans = 0
        self.recoveries = 0
        self.arc_rad = ARC_RAD  # an arc tick's turn (the team agent measures it as it drives)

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
                self.stuck = 0 if moved else self.stuck + 1
            pred = self.predict(self.pose, action, ticks, moved)
            if ticks > 0 and (turns or (drives and ticks <= 8)):
                # the turn from the images: exact for a pure turn, and for a short drive
                # close enough to show a collision's twist
                feat = self.matcher.features(obs.image)
                if self.last_feat is None:
                    self.last_feat = self.matcher.features(self.last_image.astype(np.uint8))
                pa, pb = self.matcher.match(self.last_feat, feat)
                expect = math.degrees(wrap(pred[2] - self.pose[2]))
                if len(pa) >= 12 and abs(expect) < 100:
                    turn, explained = rotation_fit(pa, pb)
                    trust = explained >= 12 and (not drives or explained >= 0.4 * len(pa))
                    if trust and abs(turn - expect) < 60:
                        if abs(turn - expect) > 2.0:
                            self.track_note += f" image turn {turn:+.1f} vs {expect:+.1f}"
                            wide = drives
                        pred = (pred[0], pred[1], self.pose[2] + math.radians(turn))
            if drives:
                xy = 0.015 + 0.003 * ticks
                yaw_deg = 1.5 + 0.05 * ticks
                wide = wide or not moved
            if turns and not drives:
                xy, yaw_deg = 0.015, 1.5 + 0.04 * ticks
            self.pose = pred
        view = floor_view(obs.image)
        self.view = view
        pose_s, share = refine(self.pose, view, xy=min(xy, 0.08), yaw_deg=min(yaw_deg, 8.0), steps=7)
        drove = self.last_move is not None and bool(
            self.last_move[0] & (Action.FORWARD | Action.BACKWARD)
        )
        if wide or drove:
            pose_w, share_w = refine(self.pose, view, xy=0.06, yaw_deg=12.0, steps=7, yaw_steps=13)
            if share_w > share + WIDE_GAIN:
                self.track_note += f" wide {share_w:.2f}>{share:.2f}"
                pose_s, share = pose_w, share_w
        if len(view) >= 20:
            self.pose = pose_s
        self.shares = fit_shares(self.pose, view)
        if self.lost():
            self.recover(view)
        self.share = share
        self.last_step = obs.step
        self.last_image = image16
        self.last_feat = feat

    def lost(self) -> bool:
        colour, lines = self.shares
        return (lines == lines and lines < LOST_LINES) or (colour == colour and colour < LOST_COLOUR)

    def recover(self, view) -> None:
        """The pose no longer explains the frame (a collision twisted us more than a search
        around the prediction covers): search every heading, a little around the position."""
        best, best_score = self.pose, -1.0
        for yaw0 in np.radians(np.arange(-180.0, 180.0, 10.0)):
            cand, score = refine(
                (self.pose[0], self.pose[1], self.pose[2] + yaw0), view, xy=0.06, yaw_deg=6.0,
                steps=7, yaw_steps=7,
            )
            # prefer headings near the believed one when the frame cannot tell
            score -= 0.002 * abs(math.degrees(yaw0)) / 180.0
            if score > best_score:
                best, best_score = cand, score
        shares = fit_shares(best, view)
        before = self.shares
        good = lambda s: (s[1] if s[1] == s[1] else 1.0) + (s[0] if s[0] == s[0] else 1.0)  # noqa: E731
        if good(shares) > good(before) + 0.1:
            self.recoveries += 1
            self.track_note += (
                f" RECOVERED {math.degrees(wrap(best[2] - self.pose[2])):+.0f} deg "
                f"({before[0]:.2f},{before[1]:.2f})->({shares[0]:.2f},{shares[1]:.2f})"
            )
            self.pose, self.shares = best, shares
            self.path = []  # re-plan from where we really are

    @staticmethod
    def predict(pose, action: Action, ticks: int, moved: bool, arc_rad: float = ARC_RAD):
        x, y, yaw = pose
        fwd = bool(action & Action.FORWARD) - bool(action & Action.BACKWARD)
        turn = bool(action & Action.LEFT) - bool(action & Action.RIGHT)
        if fwd and turn:
            step_m, step_rad = ARC_M, arc_rad * turn * fwd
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
            heapq.heappush(heap, (cost, 0, start, d))
            dist[(start, d)] = cost
        best_end, best_cost = None, math.inf
        gyaw = self.goal[2]
        while heap:
            cost, turns, c, d = heapq.heappop(heap)
            if cost > dist.get((c, d), math.inf) or cost >= best_cost:
                continue
            if c == self.goal_cell:
                total = cost + abs(wrap(gyaw - math.radians(90 * d))) / TICK_RAD
                if total < best_cost:
                    best_end, best_cost = (c, d), total
            steps = [((c[0] + DIRS[d][0], c[1] + DIRS[d][1]), d, FWD_COST, 0)]
            steps += [(c, (d + 1) % 4, TURN_COST, 1), (c, (d + 3) % 4, TURN_COST, 1)]
            for n, nd, step, turned in steps:
                if n != c and (n not in self.free or (c, n) in self.blocked):
                    continue
                new = cost + step
                if new < dist.get((n, nd), math.inf):
                    dist[(n, nd)] = new
                    prev[(n, nd)] = (c, d)
                    heapq.heappush(heap, (new, turns + turned, n, nd))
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

    def on_route(self, here) -> bool:
        """Is ``here`` on the kept route, at or a little past where we were? (Moves the
        route's index along.)"""
        if not self.path:
            return False
        for k in range(self.path_i, min(len(self.path), self.path_i + 6)):
            if self.path[k] == here:
                self.path_i = k
                return True
        return False

    def stretch(self) -> tuple[int, tuple[int, int] | None]:
        """From the route's current cell: the index of the end of the straight stretch that
        starts there, and its direction (None at the route's end)."""
        p, i = self.path, self.path_i
        if i + 1 >= len(p):
            return i, None
        step = (p[i + 1][0] - p[i][0], p[i + 1][1] - p[i][1])
        k = i + 1
        while k + 1 < len(p) and (p[k + 1][0] - p[k][0], p[k + 1][1] - p[k][1]) == step:
            k += 1
        return k, step

    # -- deciding

    def act(self, obs: Observation) -> Action | tuple[Action, int]:
        self.track(obs)
        move = self.decide(obs)
        self.last_move = move if isinstance(move, tuple) else (move, 1)
        return move

    def decide(self, obs: Observation, depth: int = 0) -> Action | tuple[Action, int]:
        x, y, yaw = self.pose
        if self.stuck >= 2 and self.path and self.path_i + 1 < len(self.path):
            # Two drives that did not move us: a wall the map does not have. Block the move.
            a, b = self.path[self.path_i], self.path[self.path_i + 1]
            self.blocked |= {(a, b), (b, a)}
            self.stuck = 0
            self.path = []
            self.status = f"stuck between {a} and {b}: blocked, re-planning"
            return (Action.BACKWARD, BACKOFF_TICKS)
        here = self.cell()
        gx, gy, gyaw = self.goal
        if here == self.goal_cell:
            d = math.hypot(gx - x, gy - y)
            along = d * math.cos(wrap(math.atan2(gy - y, gx - x) - yaw))
            if d > GOAL_M and (abs(along) > GOAL_M or d > 0.07):
                self.mode = "goal: centre"
                self.status = f"onto the goal's centre ({100 * d:.1f} cm off)"
                return self.drive_to((gx, gy))
            self.mode = "goal: heading"
            err = math.degrees(wrap(gyaw - yaw))
            if abs(err) > FACE_TOL_DEG:
                self.status = f"at the goal: turning {err:+.1f} deg to the goal heading"
                return turn_move(err)
            self.status = f"at the goal ({100 * d:.1f} cm, {err:+.1f} deg): checking in"
            return Action.CHECKIN
        self.mode = "navigate"
        if not self.on_route(here):
            self.path, self.path_i = self.plan(here), 0
            self.replans += 1
            if not self.path:
                self.status = "no route: unblocking everything"
                self.blocked.clear()
                self.path = self.plan(here)
                if not self.path:
                    return (Action.LEFT, 6)
        end, step = self.stretch()
        if step is None:  # the route's last cell is ours but we are not on the goal cell
            self.path = []
            return self.drive_to((gx, gy))
        heading = math.atan2(step[1], step[0])
        centre = (here[0] * CELL, here[1] * CELL)
        if abs(wrap(heading - yaw)) > ALIGNED:
            # a corner: stop on the cell's centre along our travel, then turn by the exact
            # angle toward a point on the next stretch's centre line
            along = (centre[0] - x) * math.cos(yaw) + (centre[1] - y) * math.sin(yaw)
            if abs(along) > CENTRE_M:
                self.status = f"onto the centre of {here} ({100 * along:+.1f} cm) to turn"
                return straight_move(along)
            target = self.lookahead(here, step, end, LOOKAHEAD + 0.2)
            err = math.degrees(wrap(math.atan2(target[1] - y, target[0] - x) - yaw))
            self.status = f"corner at {here}: turning {err:+.1f} deg toward {self.path[end]}"
            return turn_move(err)
        blocked = self.wall_across(here, step, end)
        if blocked is not None and depth < 3:
            a, b = blocked
            self.blocked |= {(a, b), (b, a)}
            self.path = []
            self.status = f"wall across the route between {a} and {b}: blocked, re-planning"
            return self.decide(obs, depth + 1)
        # drive the stretch along its centre line
        stop = self.path[end]
        stop_xy = (gx, gy) if stop == self.goal_cell else (stop[0] * CELL, stop[1] * CELL)
        remaining = (stop_xy[0] - x) * math.cos(heading) + (stop_xy[1] - y) * math.sin(heading)
        target = self.lookahead(here, step, end, LOOKAHEAD)
        err = wrap(math.atan2(target[1] - y, target[0] - x) - yaw)
        self.status = (
            f"at {here}: stretch to {stop} ({100 * remaining:.0f} cm), "
            f"{len(self.path) - 1 - self.path_i} cells to go"
        )
        if remaining < CENTRE_M:
            return straight_move(remaining)
        ticks = max(1, min(MAX_BURST, round(remaining / TICK_M)))
        if abs(err) > ARC_TOL and remaining > 0.08:
            arc = max(1, min(ticks, MAX_ARC, round(abs(err) / ARC_RAD)))
            return (Action.FORWARD | (Action.LEFT if err > 0 else Action.RIGHT), arc)
        return (Action.FORWARD, ticks)

    def lookahead(self, here, step, end, ahead: float) -> tuple[float, float]:
        """A point on the stretch's centre line ``ahead`` metres past our projection on it
        (not past the stretch's end)."""
        x, y, _ = self.pose
        ox, oy = here[0] * CELL, here[1] * CELL
        ux, uy = step
        s = (x - ox) * ux + (y - oy) * uy  # our position along the line
        length = math.hypot(self.path[end][0] - here[0], self.path[end][1] - here[1]) * CELL
        s = min(max(s + ahead, ahead * 0.5), max(length, ahead * 0.5))
        return ox + ux * s, oy + uy * s

    def wall_across(self, here, step, end):
        """A wall the camera sees on the route's centre line, between here and the stretch's
        end: the (cell, next cell) move it blocks, or None."""
        view = self.view
        if len(view.wall_x) < WALL_POINTS:
            return None
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        bx = x + view.wall_z * c + view.wall_x * s
        by = y + view.wall_z * s - view.wall_x * c
        ox, oy = here[0] * CELL, here[1] * CELL
        ux, uy = step
        along = (bx - ox) * ux + (by - oy) * uy
        side = -(bx - ox) * uy + (by - oy) * ux
        length = math.hypot(self.path[end][0] - here[0], self.path[end][1] - here[1]) * CELL
        hit = (np.abs(side) < WALL_ON_ROUTE) & (along > 0.05) & (along < length + 0.02)
        if int(hit.sum()) < WALL_POINTS:
            return None
        k = int(np.floor(float(np.median(along[hit])) / CELL))
        a = (here[0] + ux * k, here[1] + uy * k)
        b = (a[0] + ux, a[1] + uy)
        return a, b

    def drive_to(self, target) -> tuple[Action, int]:
        x, y, yaw = self.pose
        dx, dy = target[0] - x, target[1] - y
        dist = math.hypot(dx, dy)
        err = wrap(math.atan2(dy, dx) - yaw)
        along = dist * math.cos(err)
        if abs(err) > math.radians(100) and dist < 0.1:
            return straight_move(along)  # just behind us: back up
        if abs(err) > math.radians(8) and dist > 0.03:
            return turn_move(math.degrees(err))
        return straight_move(along)

    # -- for the flight recorder and the window

    def debug(self) -> dict:
        x, y, yaw = self.pose
        return {
            "mode": self.mode,
            "pose": [round(x, 3), round(y, 3), round(math.degrees(yaw), 1)],
            "cell": list(self.cell()),
            "share": round(self.share, 3),
            "colour": round(self.shares[0], 3) if self.shares[0] == self.shares[0] else None,
            "lines": round(self.shares[1], 3) if self.shares[1] == self.shares[1] else None,
            "floor_px": len(self.view) if hasattr(self, "view") else 0,
            "walls": len(self.view.wall_x) if hasattr(self, "view") else 0,
            "to_go": len(self.path) - 1 - self.path_i if self.path else None,
            "plan_cost": None if self.plan_cost is None else round(self.plan_cost, 1),
            "replans": self.replans,
            "recoveries": self.recoveries,
            "blocked": len(self.blocked) // 2,
            "track": self.track_note,
            "status": self.status,
        }

    def hud(self) -> list[str]:
        x, y, yaw = self.pose
        return [f"pose ({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg)", self.status[:70]]


def turn_move(degrees: float) -> tuple[Action, int]:
    ticks = max(1, round(abs(degrees) / TICK_DEG))
    return (Action.LEFT if degrees > 0 else Action.RIGHT, ticks)


def straight_move(metres: float) -> tuple[Action, int]:
    ticks = max(1, min(MAX_BURST, round(abs(metres) / TICK_M)))
    return (Action.FORWARD if metres > 0 else Action.BACKWARD, ticks)


if __name__ == "__main__":
    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data folder")
    args = parser.parse_args()
    agent = MetricAgent(cli.exploration_data(args, args.data))
    run(agent, cli.challenge(args), **cli.run_options(args))
