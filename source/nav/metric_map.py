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
from nav.floor import floor_view, has_edge, refine
from nav.geometry import planar_fit, rotation_fit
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
STOOD_M = 0.05  # a tracked pose this close to a cell's centre makes the cell free
CHECK_ALL_DRIVES = False  # also cross-check drives recorded every tick (they track well)
PANEL_M = 0.05  # a robot centre this close to a wall cell's centre stands on its panel
CONFLICT_WINDOW = 10  # cross-drive check: of this many photos in a row...
CONFLICT_RUN = 6  # ...this many standing in the other drives' wall cells: the drive went wrong
CUT_BACK = 40  # ...and is mapped only up to this many photos before that
WIDE_GAIN = 0.03  # a wide search's pose wins over the small one's by this much floor agreement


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


def ticks_per_photo(photos: list[Photo], sample: int = 400) -> int:
    """How many simulator ticks one recorded photo spans. Most drives record every tick, but
    one challenge's recording (51x51) kept one photo in 4 ticks, each labelled with one
    action: its turns measure 13.75 deg a photo instead of 3.44. Measured from the images."""
    matcher = Matcher()
    turns = []
    for a, b in zip(photos[:sample], photos[1:sample]):
        if b.route != a.route or b.actions not in (("LEFT",), ("RIGHT",)):
            continue
        pa, pb = matcher.match(matcher.features(read_image(a)), matcher.features(read_image(b)))
        turn, explained = rotation_fit(pa, pb)
        if explained >= 20:
            turns.append(abs(turn))
    if len(turns) < 10:
        return 1
    return max(1, round(float(np.median(turns)) / math.degrees(TICK_RAD)))


def track_route(photos: list[Photo], ticks: int = 1) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    """One drive's poses, photo by photo, and what its photos saw (for the cells). ``ticks``:
    simulator ticks per photo (each photo's label held for that many ticks)."""
    cv2.setNumThreads(1)  # one process per drive: no thread pool each on top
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
        pred = pose
        for _ in range(ticks):  # the label is the tick(s) that led to this photo
            pred = one_tick(pred, photo.actions)
        turning = "LEFT" in photo.actions or "RIGHT" in photo.actions
        drives = "FORWARD" in photo.actions or "BACKWARD" in photo.actions
        if prev_diff is not None and drives:
            change = float(np.mean(np.abs(diff_image - prev_diff)))
            if change < STILL_DIFF:  # pushing a wall: no move (the floor repeats every 0.2 m)
                pred = (pose[0], pose[1], pred[2])
        feat = None
        twist = 0.0
        if prev_image is not None and (turning or drives):
            # the turn from the images (a label can lie: scraping a wall turns the robot,
            # and a drive into a wall slides and twists it by up to 10 deg a tick)
            if prev_feat is None:
                prev_feat = matcher.features(prev_image)
            feat = matcher.features(image)
            pa, pb = matcher.match(prev_feat, feat)
            if turning and not drives:
                turn, explained = rotation_fit(pa, pb)
                if explained >= 12:
                    pred = (pose[0], pose[1], pose[2] + math.radians(turn))
            elif len(pa) >= 12:
                # a collision moves the robot ~1 cm: still close to a pure turn, and the
                # rotation fit measures it to under a degree (planar_fit: up to 6 deg off)
                twist, explained = rotation_fit(pa, pb)
                if explained >= 12 and abs(twist - math.degrees(pred[2] - pose[2])) > 2.0:
                    pred = (pred[0], pred[1], pose[2] + math.radians(twist))
        view = floor_view(image)
        # one tick of prediction is off by ~1 cm and a fraction of a degree: a small search
        # (125 poses; measured on maze 21-3 drive 0, 800 photos: 0.66 cm median / 3.4 cm max,
        # heading 0.39 deg median / 4 deg max; 64 ms a photo on a loaded machine vs 157 ms)
        more = ticks - 1  # several ticks a photo: more drift to search
        pose_s, share = refine(
            pred, view, xy=0.02 + 0.01 * more, yaw_deg=1.5 + 0.5 * more, steps=5 + 2 * (more > 0)
        )
        if drives:
            # a collision moves and twists the robot more than one tick of noise: also look
            # wider, and keep it if the floor agrees clearly better
            pose_w, share_w = refine(
                pred, view, xy=0.05 + 0.02 * more, yaw_deg=12.0 + 4 * more, steps=7 + 2 * (more > 0),
                yaw_steps=13 + 6 * (more > 0),
            )
            if share_w > share + WIDE_GAIN:
                pose_s, share = pose_w, share_w
        pose = pose_s
        poses[k], quality[k] = pose, share
        count_seen(floor_seen, wall_seen, view, pose)
        prev_image, prev_diff, prev_feat = image, diff_image, feat
    return poses, quality, floor_seen, wall_seen


LOOSE_MAX_TICKS = 5  # a loosely recorded photo spans 3 or 5 ticks: at most 0.15 m + 2 cm search,
# short of one 0.2 m grid period (6 ticks + 2 cm aliased a whole cell along corridors)
SNAP_GAIN = 0.05  # a period-wide search's pose replaces the tracked one by this much agreement
SNAP_LATERAL = 0.04  # ...and only by a shift along the heading (a slip along a corridor)
LOOSE_VOTE = 0.015  # floor agreement given up for a distance the images' vote rules out
LOOSE_PRIOR = 0.008  # floor agreement given up per tick of driving away from the labels' guess


def track_route_loose(photos: list[Photo]) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    """``track_route`` for a recording that keeps one photo every few ticks (3 or 5), each
    labelled only with the action of its own tick: what happened in between is unknown. The
    turn comes from the images (rotation fit); the distance driven from the floor, trying 0
    to LOOSE_MAX_TICKS ticks along the heading, the labels' guess winning near-ties."""
    cv2.setNumThreads(1)
    matcher = Matcher()
    poses = np.zeros((len(photos), 3))
    quality = np.zeros(len(photos))
    floor_seen: dict = {}
    wall_seen: dict = {}
    pose = SPAWN
    prev_diff, prev_feat, prev_actions = None, None, ()
    for k, photo in enumerate(photos):
        image = read_image(photo)
        diff_image = image.astype(np.int16)
        view = floor_view(image)
        feat = matcher.features(image)
        if prev_diff is None or float(np.mean(np.abs(diff_image - prev_diff))) < STILL_DIFF:
            pose, share = refine(pose, view, xy=0.015, yaw_deg=1.5, steps=5)
        else:
            pa, pb = matcher.match(prev_feat, feat)
            turn, explained = rotation_fit(pa, pb)
            # turn hypotheses, each with its search span: a well-explained rotation alone;
            # otherwise also a weakly explained one, the planar fit's (a collision twists the
            # robot by up to 10 deg a tick, and few matches survive) and the labels' guess
            label = ("LEFT" in photo.actions) - ("RIGHT" in photo.actions)
            if explained >= 12:
                turns = [(math.radians(turn), 3.0, 5)]
            else:
                turns = [(3 * TICK_RAD * label, 14.0, 15)]
                if explained >= 4:
                    turns.append((math.radians(turn), 4.0, 5))
                if len(pa) >= 8:
                    theta = planar_fit(pa, pb)[0]
                    turns.append((theta, 4.0, 5))
            # the labels' guess: a photo labelled FORWARD drove most of its interval
            if "FORWARD" in photo.actions:
                guess = 4.0
            else:
                guess = 1.5 if "FORWARD" in prev_actions else 0.3
            # the images' vote: a pure rotation explains nearly all matches only if the
            # robot stayed put; few explained matches mean it drove (along a corridor the
            # floor cannot tell 15 cm forward from 5 cm back: one 0.2 m grid period apart)
            fit_share = explained / len(pa) if len(pa) >= 20 else None
            best, best_score, share = pose, -1e9, 0.0
            for dyaw, yaw_span, yaw_steps in turns:
                yaw = pose[2] + dyaw
                heading = (pose[2] + yaw) / 2
                for n in range(LOOSE_MAX_TICKS + 1):
                    d = n * TICK_M
                    cand = (pose[0] + d * math.cos(heading), pose[1] + d * math.sin(heading), yaw)
                    p, sh = refine(
                        cand, view, xy=0.02, yaw_deg=yaw_span, steps=5, yaw_steps=yaw_steps
                    )
                    score = sh - LOOSE_PRIOR * abs(n - guess)
                    if fit_share is not None and fit_share >= 0.75 and n > 1:
                        score -= LOOSE_VOTE
                    if fit_share is not None and fit_share < 0.35 and n == 0:
                        score -= LOOSE_VOTE
                    if score > best_score:
                        best, best_score, share = p, score, sh
            pose = best
            if has_edge(view):
                # a floor square's edge in view: the 1 m checkerboard tells 0.2 m grid
                # periods apart, so look a whole period around (undoes a slip along a corridor)
                pose_w, share_w = refine(pose, view, xy=0.24, yaw_deg=2.0, steps=13, yaw_steps=5)
                dx, dy = pose_w[0] - pose[0], pose_w[1] - pose[1]
                lateral = abs(-math.sin(pose[2]) * dx + math.cos(pose[2]) * dy)
                if share_w > share + SNAP_GAIN and lateral < SNAP_LATERAL:
                    pose, share = pose_w, share_w
        poses[k], quality[k] = pose, share
        count_seen(floor_seen, wall_seen, view, pose)
        prev_diff, prev_feat, prev_actions = diff_image, feat, photo.actions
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
    # the robot stood there: free, though the camera never sees the floor under itself (the
    # spawn cell of one challenge was never looked back at, and nothing connected to it)
    start = cell_of(SPAWN[0], SPAWN[1])
    stood = np.hypot(*(poses[:, :2] - np.round(poses[:, :2] / CELL) * CELL).T) < STOOD_M
    candidates |= {cell_of(x, y) for x, y in poses[stood, :2]} - walls
    candidates.add(start)
    free, todo = set(), [start] if start in candidates else []
    while todo:
        c = todo.pop()
        if c in free:
            continue
        free.add(c)
        i, j = c
        todo += [n for n in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)) if n in candidates]
    return free, walls


def _photo_sightings(job):
    """Each photo's own sightings (floor near cell centres, wall base points), for the
    cross-drive check."""
    photos, poses = job
    cv2.setNumThreads(1)
    out = []
    for photo, pose in zip(photos, poses):
        fs: dict = {}
        ws: dict = {}
        count_seen(fs, ws, floor_view(read_image(photo)), tuple(pose))
        out.append((fs, ws))
    return out


def add_counts(total: dict, part: dict, sign: int = 1) -> None:
    for c, n in part.items():
        total[c] = total.get(c, 0) + sign * n


def consistent_photos(photos, poses, sightings) -> np.ndarray:
    """Which photos to map with: each drive is checked against the map the other drives make.
    A drive whose tracking went wrong (a collision spun it further than measured, and the
    floor grid, the same turned by 90 deg, kept agreeing) soon puts the robot on the others'
    walls, which it cannot be: within PANEL_M of a wall cell's centre (the panel runs through
    it). The drive whose share of such poses is worst is cut CUT_BACK photos before its first
    run of them (CONFLICT_RUN of CONFLICT_WINDOW); then the rest are checked again, without
    it, until none conflicts."""
    keep = np.ones(len(photos), bool)
    routes = sorted({p.route for p in photos})
    while True:
        total_fs: dict = {}
        total_ws: dict = {}
        for i in np.flatnonzero(keep):
            add_counts(total_fs, sightings[i][0])
            add_counts(total_ws, sightings[i][1])
        worst = None
        for r in routes:
            idx = [i for i, p in enumerate(photos) if p.route == r and keep[i]]
            if not idx:
                continue
            other_fs, other_ws = dict(total_fs), dict(total_ws)
            for i in idx:
                add_counts(other_fs, sightings[i][0], -1)
                add_counts(other_ws, sightings[i][1], -1)
            others = keep & np.array([p.route != r for p in photos])
            _, walls = classify(other_fs, other_ws, poses[others])
            on_wall = np.zeros(len(idx))
            for k, i in enumerate(idx):
                c = cell_of(poses[i, 0], poses[i, 1])
                if c in walls and math.hypot(poses[i, 0] - c[0] * CELL, poses[i, 1] - c[1] * CELL) < PANEL_M:
                    on_wall[k] = 1
            runs = np.convolve(on_wall, np.ones(CONFLICT_WINDOW), "valid")
            bad = np.flatnonzero(runs >= CONFLICT_RUN)
            if len(bad):
                share = float(on_wall[bad[0]:].mean())
                if worst is None or share > worst[0]:
                    worst = (share, r, idx, int(bad[0]))
        if worst is None:
            return keep
        share, r, idx, first = worst
        cut = max(0, first - CUT_BACK)
        keep[idx[cut:]] = False
        print(
            f"metric map: drive {r} stands on the other drives' walls from photo {first} "
            f"({share:.0%} of the rest): mapping its first {cut} of {len(idx)} photos",
            flush=True,
        )


def _track(job):
    photos, ticks = job
    return track_route_loose(photos) if ticks > 1 else track_route(photos)


GOAL_CAM_H = 0.16  # measured: the goal views' camera stands 0.16 m above the floor (ours 0.21)
GOAL_LINE_TOL = 0.01  # a goal view's wall base this close to a grid line counts as on it
GOAL_NEAR_M = 0.35  # photos this close to a candidate goal cell vouch for it
GOAL_SHORTLIST = 0.9  # candidates within this share of the best geometric score


def goal_scans(goal_views) -> list:
    """The four goal views as floor views (camera GOAL_CAM_H high), with each view's turn
    from view 0 in radians."""
    from nav.homing import VIEW_TURN

    return [(math.radians(VIEW_TURN[k]), floor_view(v, GOAL_CAM_H)) for k, v in enumerate(goal_views)]


def goal_yaw_mod90(scans) -> tuple[float, float]:
    """View 0's heading modulo 90 deg: the goal sits on a cell centre and the walls' bases
    run along the 0.2 m grid lines through cell centres, so with the camera at the origin
    the right heading puts every wall base point on a line. Returns (yaw, share on lines)."""
    r, alpha = [], []
    for offset, view in scans:
        r.append(np.hypot(view.wall_x, view.wall_z))
        alpha.append(offset + np.arctan2(-view.wall_x, view.wall_z))
    r, alpha = np.concatenate(r), np.concatenate(alpha)
    if len(r) < 10:
        return 0.0, 0.0

    def score(psis):
        ang = psis[:, None] + alpha[None, :]
        wx, wy = r * np.cos(ang) / CELL, r * np.sin(ang) / CELL
        off = np.minimum(np.abs(wx - np.round(wx)), np.abs(wy - np.round(wy))) * CELL
        return (off < GOAL_LINE_TOL).sum(1)

    coarse = np.radians(np.arange(0.0, 90.0, 0.25))
    best = coarse[int(np.argmax(score(coarse)))]
    fine = best + np.radians(np.arange(-0.5, 0.501, 0.02))
    counts = score(fine)
    # the middle of the best plateau
    top = fine[counts == counts.max()]
    yaw = float(np.mean(top))
    return yaw, float(counts.max()) / len(r)


def goal_geometry_scores(scans, yaw0: float, cells, free: set, walls: set) -> dict:
    """For each candidate (cell, yaw = yaw0 + 90 k): how well the four goal views fit there:
    floor colours against the checkerboard, and the wall bases on the map's walls (not in
    cells the map knows to be free). (Floor pixels inside wall cells are fine: the floor
    reaches the panel through the wall cell's centre.)"""
    out = {}
    for c in cells:
        cx, cy = c[0] * CELL, c[1] * CELL
        for k in range(4):
            yaw = yaw0 + k * math.pi / 2
            total = 0.0
            for offset, view in scans:
                a = yaw + offset
                ca, sa = math.cos(a), math.sin(a)
                wx = cx + view.z * ca + view.x * sa
                wy = cy + view.z * sa - view.x * ca
                odd = (np.floor(wx) + np.floor(wy)) % 2 == 1
                total += float((odd == view.blue).sum())
                if len(view.wall_x):
                    bx = cx + view.wall_z * ca + view.wall_x * sa
                    by = cy + view.wall_z * sa - view.wall_x * ca
                    bc = zip(np.round(bx / CELL).astype(int).tolist(), np.round(by / CELL).astype(int).tolist())
                    for wc in bc:
                        if wc in free:
                            total -= 5.0
                        elif wc in walls:
                            total += 2.0
            out[(c, k)] = total
    return out


def find_goal(
    photos: list[Photo], poses: np.ndarray, free: set, goal_views, walls: set | None = None,
    floor_seen: dict | None = None,
) -> tuple:
    """The goal pose: where the goal views were taken, facing view 0.

    Goals stand on cell centres. The goal views' wall bases fix view 0's heading modulo
    90 deg (goal_yaw_mod90); every seen cell and each of the four headings is then scored by
    how well the goal views' floor and walls fit the map there; among the best of those,
    the exploration photos taken nearby that match a goal view (as a turn, through the
    tracked pose) pick the cell, and the heading branch they agree with."""
    from nav.homing import VIEW_TURN

    walls = walls or set()
    scans = goal_scans(goal_views)
    yaw0, on_lines = goal_yaw_mod90(scans)
    cells = set(free)
    if floor_seen:
        cells |= {c for c, n in floor_seen.items() if n >= 3 and c not in walls}
    geo = goal_geometry_scores(scans, yaw0, cells, free, walls)
    best_geo = max(geo.values())
    floor_px = sum(len(v) for _, v in scans)
    shortlist = [ck for ck, s in geo.items() if s >= best_geo - (1 - GOAL_SHORTLIST) * floor_px]
    # appearance: photos near each shortlisted cell, matched against the goal views
    matcher = Matcher()
    views = [matcher.features(v) for v in goal_views]
    near_photos = set()
    for (c, _k) in shortlist:
        d = np.hypot(poses[:, 0] - c[0] * CELL, poses[:, 1] - c[1] * CELL)
        near_photos |= set(np.flatnonzero(d < GOAL_NEAR_M).tolist())
    support: dict = {ck: 0.0 for ck in shortlist}
    for i in sorted(near_photos)[:: max(1, len(near_photos) // 1500)]:
        feat = matcher.features(read_image(photos[i]))
        for k, view in enumerate(views):
            pa, pb = matcher.match(feat, view)
            if len(pa) < 8:
                continue
            turn, explained = rotation_fit(pa, pb, horizontal_only=True)
            if explained < 6:
                continue
            heading = poses[i, 2] + math.radians(turn - VIEW_TURN[k])
            for (c, kk) in shortlist:
                d = math.hypot(poses[i, 0] - c[0] * CELL, poses[i, 1] - c[1] * CELL)
                if d > GOAL_NEAR_M:
                    continue
                dyaw = abs(wrap_angle(heading - (yaw0 + kk * math.pi / 2)))
                if dyaw < math.radians(35):
                    support[(c, kk)] += explained * math.exp(-((d / 0.15) ** 2))
    ranked = sorted(shortlist, key=lambda ck: (support[ck], geo[ck]), reverse=True)
    (gc, gk) = ranked[0]
    gyaw = wrap_angle(yaw0 + gk * math.pi / 2)
    print(
        f"goal: cell {gc} ({gc[0] * CELL:.2f}, {gc[1] * CELL:.2f}), heading "
        f"{math.degrees(gyaw):.1f} deg (mod-90 fit {on_lines:.0%} on lines; "
        f"{len(shortlist)} geometric candidates, support "
        + ", ".join(f"{ck}:{support[ck]:.0f}/{geo[ck]:.0f}" for ck in ranked[:4])
        + ")",
        flush=True,
    )
    return gc[0] * CELL, gc[1] * CELL, gyaw


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def build_metric_map(data_dir: Path) -> MetricMap:
    photos = load_photos(data_dir)
    routes = sorted({p.route for p in photos})
    jobs = [[p for p in photos if p.route == r] for r in routes]
    ticks = ticks_per_photo(photos)
    print(
        f"metric map: tracking {len(photos)} photos on {len(jobs)} drives, {ticks} tick(s) a photo",
        flush=True,
    )
    track_path = metric_map_file(data_dir).with_name("metric_track.pkl")
    if track_path.exists():
        poses, quality, floor_seen, wall_seen = pickle.loads(track_path.read_bytes())
    else:
        poses_l, quality_l, floor_seen, wall_seen = [], [], {}, {}
        with ProcessPoolExecutor(len(jobs)) as pool:
            for poses, quality, fs, ws in pool.map(_track, [(j, ticks) for j in jobs]):
                poses_l.append(poses)
                quality_l.append(quality)
                for c, n in fs.items():
                    floor_seen[c] = floor_seen.get(c, 0) + n
                for c, n in ws.items():
                    wall_seen[c] = wall_seen.get(c, 0) + n
        poses = np.concatenate(poses_l)
        quality = np.concatenate(quality_l)
        track_path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(track_path, pickle.dumps((poses, quality, floor_seen, wall_seen)))
    if ticks > 1 or CHECK_ALL_DRIVES:
        # loosely recorded drives can go wrong for good: check them against each other
        with ProcessPoolExecutor(len(jobs)) as pool:
            parts = pool.map(_photo_sightings, [(j, poses[[p.index for p in j]]) for j in jobs])
            sightings = [None] * len(photos)
            for job, part in zip(jobs, parts):
                for p, sight in zip(job, part):
                    sightings[p.index] = sight
        keep = consistent_photos(photos, poses, sightings)
        if not keep.all():
            floor_seen, wall_seen = {}, {}
            for i in np.flatnonzero(keep):
                add_counts(floor_seen, sightings[i][0])
                add_counts(wall_seen, sightings[i][1])
    else:
        keep = np.ones(len(photos), bool)
    free, walls = classify(floor_seen, wall_seen, poses[keep])
    print(f"metric map: {len(free)} free cells, {len(walls)} wall cells", flush=True)
    kept = [p for p, k in zip(photos, keep) if k]
    goal = find_goal(
        kept, poses[keep], free, split_goal_photo(data_dir), walls=walls, floor_seen=floor_seen
    )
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
