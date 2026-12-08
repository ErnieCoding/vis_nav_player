"""A metric map of the maze, built once from the exploration data (one photo per tick).

Every recorded drive starts at the spawn, the same pose our run starts from, and records the
action of every tick. So each photo's pose (x, y, yaw in metres and radians, the world's
frame) can be tracked tick by tick: predicted from the previous photo by its action (0.03 m
per FORWARD tick, 3.44 deg per turn tick), the turn measured from the two images where they
show one, and corrected against the floor's 1 m checkerboard and the walls' 0.2 m grid
(nav/floor.py). Then:

  free / walls  where the floor was seen near a cell's centre, and where the walls' bases
                run (walls are thin panels through the centres of the maze's wall cells, so
                their base points land in wall cells only)
  goal          the pose the four goal views were taken from: photos that match a goal view
                as a pure turn are on the goal spot; their poses and turns give its centre
                and the heading of view 0

Coordinates: cell (i, j) is centred at (0.2 i, 0.2 j). Validate against the truth on
practice mazes with source/testbed/check_metric_map.py.
"""

from __future__ import annotations

import math
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from nav.data import Photo, load_photos, read_image, split_goal_photo, write_atomic
from nav.floor import floor_view, refine
from nav.geometry import rotation_fit
from nav.matching import Matcher

CELL = 0.2
SPAWN = (0.2, 2.6, 0.0)  # every drive and every attempt starts here (all mazes)
TICK_M = 0.03
TICK_RAD = math.radians(3.44)
ARC_M, ARC_RAD = 0.0265, math.radians(1.52)  # one tick of FORWARD|LEFT (measured)
STILL_DIFF = 6.0  # a drive tick that changed the mean pixel by less than this did not move
SEEN_RANGE = 1.2  # floor pixels within this distance count as seeing their cell
CENTRE_R = 0.07  # ...and only those within this distance of the cell's centre
SEEN_MIN = 12  # a cell is free when its centre's floor was seen this often...
WALL_SHARE = 0.25  # ...and wall base points there number less than this share of that
WALL_MIN = 6  # a cell with this many wall base points (and few floor sightings) is a wall
GOAL_EXPLAINED = 25  # a photo on the goal spot: a goal view matches it as a pure turn this well
GOAL_STRIDE = 2  # goal search: every this-many-th photo


@dataclass
class MetricMap:
    poses: np.ndarray  # (N, 3) every photo's x, y, yaw
    routes: np.ndarray  # (N,) the drive each photo belongs to
    keys: list[str]  # "traj_0/12.jpg"
    free: set[tuple[int, int]]
    walls: set[tuple[int, int]]
    goal: tuple[float, float, float]
    quality: np.ndarray  # (N,) share of floor pixels agreeing with the tracked pose
    floor_seen: dict = field(default_factory=dict)  # cell -> floor sightings near its centre
    wall_seen: dict = field(default_factory=dict)  # cell -> wall base points

    @property
    def goal_cell(self) -> tuple[int, int]:
        return cell_of(self.goal[0], self.goal[1])

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, pickle.dumps(self))

    @staticmethod
    def load(path: Path) -> MetricMap:
        return pickle.loads(Path(path).read_bytes())


def cell_of(x: float, y: float) -> tuple[int, int]:
    return round(x / CELL), round(y / CELL)


def metric_map_file(data_dir: Path) -> Path:
    return Path("cache") / Path(data_dir).name / "metric_map.pkl"


def one_tick(pose, actions) -> tuple[float, float, float]:
    """The pose after one tick of ``actions``. Arcs (a drive and a turn together) move and
    turn less per tick; reversing inverts the steering."""
    x, y, yaw = pose
    fwd = ("FORWARD" in actions) - ("BACKWARD" in actions)
    turn = ("LEFT" in actions) - ("RIGHT" in actions)
    if fwd and turn:
        yaw += ARC_RAD * turn * fwd
        return x + fwd * ARC_M * math.cos(yaw), y + fwd * ARC_M * math.sin(yaw), yaw
    yaw += TICK_RAD * turn
    return x + fwd * TICK_M * math.cos(yaw), y + fwd * TICK_M * math.sin(yaw), yaw


def track_route(photos: list[Photo]) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    """One drive's poses, tick by tick, and what its photos saw (for the cells)."""
    matcher = Matcher()
    poses = np.zeros((len(photos), 3))
    quality = np.zeros(len(photos))
    floor_seen: dict = {}
    wall_seen: dict = {}
    pose = SPAWN
    prev_image, prev_diff, prev_feat = None, None, None
    for k, photo in enumerate(photos):
        image = read_image(photo)
        diff_image = image.astype(np.int16)
        pred = one_tick(pose, photo.actions)  # the label is the tick that led to this photo
        turning = "LEFT" in photo.actions or "RIGHT" in photo.actions
        drives = "FORWARD" in photo.actions or "BACKWARD" in photo.actions
        if prev_diff is not None and drives:
            change = float(np.mean(np.abs(diff_image - prev_diff)))
            if change < STILL_DIFF:  # pushing a wall: no move (the floor repeats every 0.2 m)
                pred = (pose[0], pose[1], pred[2])
        feat = None
        if prev_image is not None and turning and not drives:
            # the turn from the images (a label can lie: scraping a wall turns the robot)
            if prev_feat is None:
                prev_feat = matcher.features(prev_image)
            feat = matcher.features(image)
            turn, explained = rotation_fit(*matcher.match(prev_feat, feat))
            if explained >= 12:
                pred = (pose[0], pose[1], pose[2] + math.radians(turn))
        view = floor_view(image)
        # one tick of prediction is off by ~1 cm and a fraction of a degree: a small search
        # (125 poses; measured on maze 21-3 drive 0, 800 photos: 0.66 cm median / 3.4 cm max,
        # heading 0.39 deg median / 4 deg max; 64 ms a photo on a loaded machine vs 157 ms)
        pose, share = refine(pred, view, xy=0.02, yaw_deg=1.5, steps=5)
        poses[k], quality[k] = pose, share
        count_seen(floor_seen, wall_seen, view, pose)
        prev_image, prev_diff, prev_feat = image, diff_image, feat
    return poses, quality, floor_seen, wall_seen


def count_seen(floor_seen: dict, wall_seen: dict, view, pose) -> None:
    """Floor pixels near a cell's centre, and wall base points, by cell."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    near = view.z < SEEN_RANGE
    wx = x + view.z[near] * c + view.x[near] * s
    wy = y + view.z[near] * s - view.x[near] * c
    ci, cj = np.round(wx / CELL).astype(int), np.round(wy / CELL).astype(int)
    central = np.hypot(wx - ci * CELL, wy - cj * CELL) < CENTRE_R
    for cell in zip(ci[central].tolist(), cj[central].tolist(), strict=True):
        floor_seen[cell] = floor_seen.get(cell, 0) + 1
    bx = x + view.wall_z * c + view.wall_x * s
    by = y + view.wall_z * s - view.wall_x * c
    for cell in zip(
        np.round(bx / CELL).astype(int).tolist(),
        np.round(by / CELL).astype(int).tolist(),
        strict=True,
    ):
        wall_seen[cell] = wall_seen.get(cell, 0) + 1


def classify(floor_seen: dict, wall_seen: dict, poses: np.ndarray) -> tuple[set, set]:
    """Free cells: the floor near the centre seen often, few wall base points; connected to
    the spawn. Walls: many wall base points and few floor sightings."""
    walls = {
        c for c, n in wall_seen.items() if n >= WALL_MIN and n >= WALL_SHARE * floor_seen.get(c, 0)
    }
    candidates = {c for c, n in floor_seen.items() if n >= SEEN_MIN and c not in walls}
    # keep what is connected to where the drives start
    start = cell_of(SPAWN[0], SPAWN[1])
    free, todo = set(), [start] if start in candidates else []
    while todo:
        c = todo.pop()
        if c in free:
            continue
        free.add(c)
        i, j = c
        todo += [n for n in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)) if n in candidates]
    return free, walls


def _track(job):
    return track_route(job)


def find_goal(photos: list[Photo], poses: np.ndarray, free: set, goal_views) -> tuple:
    """The goal pose: where the goal views were taken, facing view 0.

    A photo taken on (or within a few cm of) the goal spot sees a goal view as a pure turn;
    from its pose and that turn follows the heading of view 0. The goal is the free cell
    whose centre those photos crowd around (weighted by how well they match), and the
    heading is their weighted circular mean, from the photos nearest that centre."""
    from nav.homing import VIEW_TURN

    matcher = Matcher()
    views = [matcher.features(v) for v in goal_views]
    hits = []  # (photo index, explained, heading of view 0)
    for i in range(0, len(photos), GOAL_STRIDE):
        feat = matcher.photo_features(photos[i])
        for k, view in enumerate(views):
            pa, pb = matcher.match(feat, view)
            if len(pa) < GOAL_EXPLAINED:
                continue
            turn, explained = rotation_fit(pa, pb, horizontal_only=True)
            if explained >= GOAL_EXPLAINED:
                heading = poses[i, 2] + math.radians(turn - VIEW_TURN[k])
                hits.append((i, explained, heading))
        matcher._cache.clear()
    if not hits:
        raise RuntimeError("no photo matches a goal view as a pure turn")
    idx = np.array([h[0] for h in hits])
    w = np.array([h[1] for h in hits], float)
    # the cell the strong matches crowd around: weighted vote over cells near each hit
    votes: dict = {}
    for i, weight in zip(idx, w, strict=True):
        c = cell_of(poses[i, 0], poses[i, 1])
        d = math.hypot(poses[i, 0] - c[0] * CELL, poses[i, 1] - c[1] * CELL)
        votes[c] = votes.get(c, 0.0) + weight * math.exp(-((d / 0.05) ** 2))
    ranked = sorted(votes, key=votes.get, reverse=True)
    goal_cell = next((c for c in ranked if c in free), ranked[0])
    gx, gy = goal_cell[0] * CELL, goal_cell[1] * CELL
    d = np.hypot(poses[idx, 0] - gx, poses[idx, 1] - gy)
    near = d < 0.06
    if not near.any():
        near = d <= np.sort(d)[min(4, len(d) - 1)]
    headings = np.array([h[2] for h in hits])[near]
    weights = w[near] * np.exp(-((d[near] / 0.04) ** 2))
    yaw = math.atan2(
        float((weights * np.sin(headings)).sum()), float((weights * np.cos(headings)).sum())
    )
    print(
        f"goal: cell {goal_cell} ({gx:.2f}, {gy:.2f}), heading {math.degrees(yaw):.1f} deg, "
        f"from {int(near.sum())} photos on the spot ({len(hits)} goal-view matches in all)"
    )
    return gx, gy, yaw


def build_metric_map(data_dir: Path) -> MetricMap:
    photos = load_photos(data_dir)
    routes = sorted({p.route for p in photos})
    jobs = [[p for p in photos if p.route == r] for r in routes]
    print(f"metric map: tracking {len(photos)} photos on {len(jobs)} drives", flush=True)
    poses_l, quality_l, floor_seen, wall_seen = [], [], {}, {}
    with ProcessPoolExecutor(len(jobs)) as pool:
        for poses, quality, fs, ws in pool.map(_track, jobs):
            poses_l.append(poses)
            quality_l.append(quality)
            for c, n in fs.items():
                floor_seen[c] = floor_seen.get(c, 0) + n
            for c, n in ws.items():
                wall_seen[c] = wall_seen.get(c, 0) + n
    poses = np.concatenate(poses_l)
    quality = np.concatenate(quality_l)
    free, walls = classify(floor_seen, wall_seen, poses)
    print(f"metric map: {len(free)} free cells, {len(walls)} wall cells", flush=True)
    goal = find_goal(photos, poses, free, split_goal_photo(data_dir))
    return MetricMap(
        poses=poses,
        routes=np.array([p.route for p in photos]),
        keys=[p.key for p in photos],
        free=free,
        walls=walls,
        goal=goal,
        quality=quality,
        floor_seen=floor_seen,
        wall_seen=wall_seen,
    )


def draw(
    m: MetricMap, path: Path, extra: list | None = None, truth_grid: list | None = None
) -> None:
    """A picture of the map: free cells, walls, drives, goal (and the truth grid if given)."""
    xs = [c[0] for c in m.free | m.walls]
    ys = [c[1] for c in m.free | m.walls]
    i0, i1, j0, j1 = min(xs) - 1, max(xs) + 1, min(ys) - 1, max(ys) + 1
    s = 12
    img = np.full(((j1 - j0 + 1) * s, (i1 - i0 + 1) * s, 3), 40, np.uint8)

    def box(c, col):
        i, j = c
        x, y = (i - i0) * s, (j1 - j) * s
        cv2.rectangle(img, (x + 1, y + 1), (x + s - 2, y + s - 2), col, -1)

    if truth_grid is not None:
        for j, row in enumerate(truth_grid):
            for i, ch in enumerate(row):
                if ch == "#" and i0 <= i <= i1 and j0 <= j <= j1:
                    box((i, j), (90, 90, 90))
    for c in m.free:
        box(c, (200, 200, 200))
    for c in m.walls:
        box(c, (60, 60, 200))
    for x, y, _ in m.poses[::10]:
        cv2.circle(
            img,
            (int((x / CELL - i0 + 0.5) * s), int((j1 - y / CELL + 0.5) * s)),
            1,
            (255, 160, 0),
            -1,
        )
    gx, gy, gyaw = m.goal
    gp = (int((gx / CELL - i0 + 0.5) * s), int((j1 - gy / CELL + 0.5) * s))
    cv2.circle(img, gp, 5, (0, 200, 0), -1)
    cv2.line(
        img,
        gp,
        (int(gp[0] + 12 * math.cos(gyaw)), int(gp[1] - 12 * math.sin(gyaw))),
        (0, 255, 0),
        2,
    )
    for pts, col in extra or []:
        for a, b in zip(pts, pts[1:]):
            pa = (int((a[0] / CELL - i0 + 0.5) * s), int((j1 - a[1] / CELL + 0.5) * s))
            pb = (int((b[0] / CELL - i0 + 0.5) * s), int((j1 - b[1] / CELL + 0.5) * s))
            cv2.line(img, pa, pb, col, 1)
    cv2.imwrite(str(path), img)
