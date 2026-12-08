"""Approach 5: the map as a 2D pose graph (SLAM back end), then an occupancy grid.

Every recorded drive starts at the spawn and logs the action of every tick. So each drive can
be dead-reckoned: one tick of FORWARD is 3.01 cm, one tick of LEFT/RIGHT 3.44 deg, and the
turn of each turning tick is measured on the images (rotation fit) since a label can lie.
(Drives recorded a photo every few ticks, as on the 51x51 server maze, take their odometry from
the floor-grid tracker instead: metric_map.track_route_loose.) Dead reckoning drifts, so the
photos become the nodes of a pose graph (one keyframe every KEY_EVERY photos) whose edges are
measurements, and least squares (Gauss-Newton, Cauchy loss) finds the poses that agree best
with all of them at once:

  odometry      keyframe to keyframe: the ticks in between, composed
  spawn         each drive's first keyframe is at the spawn
  wall heading  the maze is a grid: the wall bases a photo sees fix its heading modulo 90 deg
  loop closure  two keyframes of different drives (or far apart in one) that VLAD says look
                alike and whose SIFT matches fit a pure rotation stood on the same spot:
                same position, heading difference = that rotation
  floor grid    landmarks laid out in the world frame (the 1 m checkerboard, the 0.2 m wall
                grid): a keyframe whose floor fits one pose near its estimate clearly is
                observed there (three rounds, each tighter)

The robust loss keeps a wrong loop closure from bending the graph. The solved poses then place
every photo's floor and wall sightings into an occupancy grid (free and wall cells, as in
metric_map.classify); a drive that still went wrong stands on the other drives' walls and is
cut (metric_map.consistent_photos). The goal comes from the goal views' geometry
(metric_map.find_goal). The result is a MetricMap, so the metric controller drives on it.
"""

from __future__ import annotations

import functools
import math
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import csr_matrix, identity
from scipy.sparse.linalg import spsolve

from nav.data import Photo, load_photos, read_image, split_goal_photo, write_atomic
from nav.floor import CAM_H, fit_shares, floor_view, has_edge, refine
from nav.geometry import FX, rotation_fit
from nav.matching import Matcher
from nav.metric_map import (
    SPAWN,
    STILL_DIFF,
    MetricMap,
    add_counts,
    classify,
    consistent_photos,
    count_seen,
    find_goal,
    one_tick,
    ticks_per_photo,
    track_route_loose,
)
from nav.place_recognition import make_recognizer

KEY_EVERY = 5  # one keyframe (graph node) every this many photos
SIGMA_STEP_M = 0.004  # odometry noise per tick driven (metres)
SIGMA_STEP_RAD = math.radians(0.25)  # ...per tick turned (image-measured: 0.13 deg median)
SIGMA_SPAWN = 0.002
SIGMA_WALL_HEADING = math.radians(1.5)
SIGMA_CLOSE_M = 0.05
SIGMA_CLOSE_RAD = math.radians(1.0)
GRID_COLOUR = 0.97  # a floor-grid fit counts when this share of floor pixels agrees...
GRID_LINES = 0.7  # ...and this share of wall base points stand on grid lines
# rounds of floor-grid observations: (search radius, sigma) in metres. Annealed: the first
# round's offsets are tens of cm, which a tight sigma would call outliers (robust loss)
GRID_ROUNDS = ((0.3, 0.15), (0.15, 0.05), (0.08, 0.02))
CLOSE_TOP = 10  # loop closure candidates per keyframe (VLAD shortlist)
CLOSE_GAP = 60  # ...not within this many photos of it on the same drive
CLOSE_EXPLAINED = 20  # ...and accepted when a pure rotation explains this many matches
CLOSE_SHARE = 0.4  # ...and this share of them
CLOSE_TURN_GATE = math.radians(10.0)  # ...and its turn agrees with the estimated headings
CLOSE_GATES_M = (1.2, 0.5)  # ...and the estimate puts them this close (two rounds)
SIGHT_COLOUR = 0.93  # a photo's sightings count if this share of its floor fits its pose...
SIGHT_LINES = 0.6  # ...and this share of its wall base points stand on grid lines
ROBUST_C = 3.0  # Cauchy loss scale, in sigmas
IDLE_TURN_DEG = 1.0  # an IDLE photo turned when the images see this much of a turn
TWIST_MIN_DEG, TWIST_MAX_DEG = 3.0, 25.0  # a drive's wall-heading change in here: a twist...
TWIST_AGREE_DEG = 3.0  # ...when the rotation fit measures the same within this
WALL_MIN_POINTS = 25  # wall base points needed to measure the heading


DEBUG: dict = {}  # the last build's loop closures and first solve (for the testbed)


def pose_graph_file(data_dir: Path) -> Path:
    return Path("cache") / Path(data_dir).name / "pose_graph_map.pkl"


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def wrap90(a):
    q = np.pi / 2
    return (a + q / 2) % q - q / 2


def wall_heading(view) -> float | None:
    """The camera's heading modulo 90 deg from its wall base points (radians, 0..pi/2), or
    None. With the camera at the origin, the right heading lines the points up into few
    rows and columns: the histogram of their world x and y (1 cm bins) is sharpest."""
    x, z = view.wall_x, view.wall_z
    if len(x) < WALL_MIN_POINTS:
        return None
    # a wall base's depth comes from its pixel row: far points share a handful of depths
    # (5 cm a row at 1 m), which lines them up in camera rows and fakes a heading of 0 deg.
    # Spread each over its row's depth range (the same spread every call: a fixed seed).
    step = z * z / (FX * CAM_H)
    rng = np.random.default_rng(len(z))
    z = z + (rng.random(len(z)) - 0.5) * step
    x = x * (1 + (rng.random(len(z)) - 0.5) * step / np.maximum(z, 1e-3))

    def sharpness(a: float) -> float:
        c, s = math.cos(a), math.sin(a)
        wx = z * c + x * s
        wy = z * s - x * c
        hx = np.bincount(np.floor((wx - wx.min()) / 0.01).astype(int))
        hy = np.bincount(np.floor((wy - wy.min()) / 0.01).astype(int))
        return float((hx.astype(float) ** 2).sum() + (hy.astype(float) ** 2).sum())

    coarse = np.radians(np.arange(0.0, 90.0, 1.0))
    scores = np.array([sharpness(a) for a in coarse])
    best = coarse[int(np.argmax(scores))]
    fine = best + np.radians(np.arange(-1.0, 1.01, 0.1))
    best = fine[int(np.argmax([sharpness(a) for a in fine]))]
    # a clear winner only: the sharpest heading well above the typical one
    if scores.max() < 1.6 * np.median(scores):
        return None
    return float(best % (np.pi / 2))


def drive_odometry(job):
    """One drive, photo by photo: each photo's motion since the previous one in the previous
    photo's frame (dx forward, dy left, dtheta), its ticks driven and turned, and its wall
    heading measurement."""
    photos, ticks = job
    cv2.setNumThreads(1)
    matcher = Matcher()
    out = []
    prev_diff, prev_feat, prev_heading, twisting = None, None, None, False
    for photo in photos:
        image = read_image(photo)
        diff_image = image.astype(np.int16)
        view = floor_view(image)
        heading = wall_heading(view)
        turning = "LEFT" in photo.actions or "RIGHT" in photo.actions
        drives = "FORWARD" in photo.actions or "BACKWARD" in photo.actions
        delta = (0.0, 0.0, 0.0)
        feat = None
        if photo is not None:
            pose = (0.0, 0.0, 0.0)
            for _ in range(ticks):
                pose = one_tick(pose, photo.actions)
            still = (
                prev_diff is not None
                and float(np.mean(np.abs(diff_image - prev_diff))) < STILL_DIFF
            )
            if still:
                pose = (0.0, 0.0, 0.0)
            elif prev_feat is not None:
                # every photo that changed: an IDLE one too (a collision can spin the robot on
                # for a few ticks after its drive)
                feat = matcher.features(image)
                pa, pb = matcher.match(prev_feat, feat)
                turn, trust = None, False
                if len(pa) >= 8:
                    turn, explained = rotation_fit(pa, pb)
                    trust = explained >= 12
                    if trust and drives and not turning:
                        # a drive: a rotation-only fit mistakes nearby points' parallax for a
                        # twist. Measured on 3671 forward photos with truth (75 real twists,
                        # collisions): this rule takes 71, 6 of them false, and misses 10
                        trust = abs(turn) > 3.0 and explained >= 0.4 * len(pa)
                    elif trust and not turning:
                        # no move asked for: a turn the images clearly see
                        trust = abs(turn) > IDLE_TURN_DEG and explained >= 0.4 * len(pa)
                twist = None
                if not turning and heading is not None and prev_heading is not None:
                    # a drive sliding along a wall twists a few degrees a tick, with too few
                    # matches for the rule above; the wall heading sees the twist: take it when
                    # the rotation fit agrees, or when the drive is already twisting
                    change = math.degrees(float(wrap90(heading - prev_heading)))
                    if TWIST_MIN_DEG < abs(change) < TWIST_MAX_DEG:
                        if (
                            turn is not None
                            and abs(turn) > TWIST_MIN_DEG - 1
                            and abs(turn - change) < TWIST_AGREE_DEG
                        ):
                            twist = (turn + change) / 2
                        elif turn is None and twisting:
                            twist = change
                if not trust and twist is not None:
                    turn, trust = twist, True
                twisting = bool(
                    trust and turn is not None and abs(turn) > TWIST_MIN_DEG and not turning
                )
                if trust:
                    # rotate the drive's direction too: the turn happened along the way
                    d = math.hypot(pose[0], pose[1])
                    t = math.radians(turn)
                    pose = (d * math.cos(t / 2), d * math.sin(t / 2), t)
            delta = pose
        if feat is None:
            feat = matcher.features(image)
        n_drive = ticks * (("FORWARD" in photo.actions) + ("BACKWARD" in photo.actions))
        n_turn = ticks * (("LEFT" in photo.actions) + ("RIGHT" in photo.actions))
        out.append((delta, n_drive, n_turn, heading))
        prev_diff, prev_feat, prev_heading = diff_image, feat, heading
    return out


def compose(a, b):
    """Pose b (in a's frame) after pose a."""
    x, y, t = a
    c, s = math.cos(t), math.sin(t)
    return x + c * b[0] - s * b[1], y + s * b[0] + c * b[1], t + b[2]


def between(a, b):
    """Pose b in a's frame."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    c, s = math.cos(a[2]), math.sin(a[2])
    return c * dx + s * dy, -s * dx + c * dy, float(wrap(b[2] - a[2]))


HEADING_GATE = math.radians(8.0)  # a wall heading this far from the prediction is doubted...
HEADING_REACQUIRE = 3  # ...unless this many doubted ones in a row agree with each other


def snap_headings(drive_odometry_rows, start=SPAWN):
    """Dead reckoning of one drive with the heading held to the wall headings: each photo's
    (x, y, theta) and whether its wall heading was used. A reading far from the prediction
    is doubted (one wall seen obliquely gives a wrong one, and a few in a row could walk the
    heading past 45 deg onto the wrong quarter); a run of doubted readings that agree with
    each other wins (the odometry was wrong: a collision's twist)."""
    pose = start
    out, used = [], []
    doubted: list[float] = []
    for delta, _, _, heading in drive_odometry_rows:
        pose = compose(pose, delta)
        ok = False
        if heading is not None:
            off = float(wrap90(pose[2] - heading))
            if abs(off) < HEADING_GATE:
                pose, ok, doubted = (pose[0], pose[1], pose[2] - off), True, []
            else:
                doubted.append(heading)
                agree = len(doubted) >= HEADING_REACQUIRE and all(
                    abs(float(wrap90(h - doubted[-1]))) < math.radians(2.0)
                    for h in doubted[-HEADING_REACQUIRE:]
                )
                if agree:
                    pose, ok, doubted = (pose[0], pose[1], pose[2] - off), True, []
        out.append(pose)
        used.append(ok)
    return out, used


class PoseGraph:
    def __init__(self) -> None:
        self.n = 0
        self.odom = []  # (i, j, (dx, dy, dt), sigma_m, sigma_rad)
        self.anchors = []  # (i, pose, sigma)
        self.headings = []  # (i, heading mod 90 in the camera's world frame)
        self.closures = []  # (i, j, turn, sigma_m, sigma_rad)

    def solve(self, x0: np.ndarray, iterations: int = 30) -> np.ndarray:
        """Gauss-Newton with the analytic (sparse) Jacobian; a robust (Cauchy) loss by
        iteratively reweighting: a residual of r sigmas weighs 1 / (1 + (r / ROBUST_C)^2)."""
        x = np.array(x0, float).copy()
        n = self.n
        odom, anchors, headings, closures = self.odom, self.anchors, self.headings, self.closures
        oi = np.array([o[0] for o in odom], int)
        oj = np.array([o[1] for o in odom], int)
        od = np.array([o[2] for o in odom], float).reshape(-1, 3)
        osm = np.array([o[3] for o in odom], float)
        osr = np.array([o[4] for o in odom], float)
        ai = np.array([a[0] for a in anchors], int)
        ap = np.array([a[1] for a in anchors], float).reshape(-1, 3)
        asg = np.array([a[2] for a in anchors], float)
        hi = np.array([h[0] for h in headings], int)
        hv = np.array([h[1] for h in headings], float)
        ci = np.array([c[0] for c in closures], int)
        cj = np.array([c[1] for c in closures], int)
        ct = np.array([c[2] for c in closures], float)
        csm = np.array([c[3] for c in closures], float)
        csr = np.array([c[4] for c in closures], float)
        for it in range(iterations):
            rows, cols, vals, res = [], [], [], []
            r0 = 0

            def add(block_rows, var_cols, values):
                rows.append(block_rows)
                cols.append(var_cols)
                vals.append(values)

            # odometry
            k = len(oi)
            if k:
                th = x[oi, 2]
                c, s_ = np.cos(th), np.sin(th)
                dx, dy = x[oj, 0] - x[oi, 0], x[oj, 1] - x[oi, 1]
                ex = (c * dx + s_ * dy - od[:, 0]) / osm
                ey = (-s_ * dx + c * dy - od[:, 1]) / osm
                et = wrap(x[oj, 2] - x[oi, 2] - od[:, 2]) / osr
                rx, ry, rt = r0 + np.arange(k), r0 + k + np.arange(k), r0 + 2 * k + np.arange(k)
                add(rx, 3 * oi, -c / osm)
                add(rx, 3 * oi + 1, -s_ / osm)
                add(rx, 3 * oi + 2, (-s_ * dx + c * dy) / osm)
                add(rx, 3 * oj, c / osm)
                add(rx, 3 * oj + 1, s_ / osm)
                add(ry, 3 * oi, s_ / osm)
                add(ry, 3 * oi + 1, -c / osm)
                add(ry, 3 * oi + 2, (-c * dx - s_ * dy) / osm)
                add(ry, 3 * oj, -s_ / osm)
                add(ry, 3 * oj + 1, c / osm)
                add(rt, 3 * oi + 2, -1 / osr)
                add(rt, 3 * oj + 2, 1 / osr)
                res += [ex, ey, et]
                r0 += 3 * k
            # anchors (spawn, floor grid)
            k = len(ai)
            if k:
                for q, sig in ((0, asg), (1, asg), (2, asg * 10)):
                    e = (x[ai, q] - ap[:, q]) if q < 2 else wrap(x[ai, 2] - ap[:, 2])
                    add(r0 + np.arange(k), 3 * ai + q, 1 / sig)
                    res.append(e / sig)
                    r0 += k
            # wall headings
            k = len(hi)
            if k:
                add(r0 + np.arange(k), 3 * hi + 2, np.full(k, 1 / SIGMA_WALL_HEADING))
                res.append(wrap90(x[hi, 2] - hv) / SIGMA_WALL_HEADING)
                r0 += k
            # loop closures
            k = len(ci)
            if k:
                for q in range(3):
                    sig = csm if q < 2 else csr
                    e = (x[cj, q] - x[ci, q]) if q < 2 else wrap(x[cj, 2] - x[ci, 2] - ct)
                    rr = r0 + np.arange(k)
                    add(rr, 3 * cj + q, 1 / sig)
                    add(rr, 3 * ci + q, -1 / sig)
                    res.append(e / sig)
                    r0 += k
            r = np.concatenate(res)
            jac = csr_matrix(
                (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                shape=(r0, 3 * n),
            )
            w = 1.0 / (1.0 + (r / ROBUST_C) ** 2)
            jw = jac.multiply(w[:, None]).tocsr()
            h = (jac.T @ jw).tocsc() + 1e-6 * identity(3 * n, format="csc")
            g = jac.T @ (w * r)
            step = spsolve(h, -g)
            x += step.reshape(-1, 3)
            if it == 0:
                cost0 = float((w * r * r).sum())
            if np.abs(step).max() < 1e-5:
                break
        cost = float((w * r * r).sum())
        print(
            f"  solve: {r0} residuals, cost {cost0:.0f} -> {cost:.0f}, {it + 1} iterations",
            flush=True,
        )
        return x


def loose_odometry(photos: list[Photo], ticks: int):
    """Drives recorded a photo every few ticks (the 51x51 server maze: 3 or 5, and each photo
    labelled with its own tick's action only): the labels cannot say how far a photo moved,
    so the floor-grid tracker's poses give each photo's motion. No wall heading: the tracker
    already holds the heading to the grid."""
    cv2.setNumThreads(1)
    poses, *_ = track_route_loose(photos)
    out, prev = [], SPAWN
    for photo, pose in zip(photos, poses):
        pose = tuple(float(v) for v in pose)
        n_drive = ticks * (("FORWARD" in photo.actions) + ("BACKWARD" in photo.actions))
        n_turn = ticks * (("LEFT" in photo.actions) + ("RIGHT" in photo.actions))
        out.append((between(prev, pose), n_drive, n_turn, None))
        prev = pose
    return out


def _odometry(job):
    photos, ticks = job
    return loose_odometry(photos, ticks) if ticks > 1 else drive_odometry(job)


def _grid_fits(job):
    """Floor-grid landmark observations: for each keyframe, the pose near its estimate that
    the floor's checkerboard and the wall grid agree with best, if they clearly do."""
    photos, poses, xy = job
    cv2.setNumThreads(1)
    out = []
    for photo, pose in zip(photos, poses):
        view = floor_view(read_image(photo))
        if len(view) < 100:
            out.append(None)
            continue
        fit, _ = refine(tuple(pose), view, xy=xy, yaw_deg=2.0, steps=13, yaw_steps=5)
        colour, lines = fit_shares(fit, view)
        good = (
            colour == colour and colour >= GRID_COLOUR and (lines != lines or lines >= GRID_LINES)
        )
        out.append(fit if good and has_edge(view) else None)
    return out


def _sightings(job):
    """Each photo's own sightings (floor near cell centres, wall base points). A photo whose
    pose does not explain its own floor (odometry through a collision, between keyframes)
    would put walls in free cells: it sees nothing."""
    photos, poses, check = job
    cv2.setNumThreads(1)
    out = []
    for photo, pose in zip(photos, poses):
        fs: dict = {}
        ws: dict = {}
        view = floor_view(read_image(photo))
        colour, lines = fit_shares(tuple(pose), view) if check else (1.0, 1.0)
        if not (
            (colour == colour and colour < SIGHT_COLOUR) or (lines == lines and lines < SIGHT_LINES)
        ):
            count_seen(fs, ws, view, tuple(pose))
        out.append((fs, ws))
    return out


def fundamental_inliers(points_a: np.ndarray, points_b: np.ndarray) -> int:
    """SIFT matches agreeing with one fundamental matrix (RANSAC): same place or not."""
    if len(points_a) < 8:
        return 0
    _, mask = cv2.findFundamentalMat(points_a, points_b, cv2.FM_RANSAC, 1.0, 0.99)
    return 0 if mask is None else int(mask.sum())


def build_pose_graph_map(
    data_dir: Path,
    odometry_fn=None,
    grid: bool = True,
    fit_check: bool = True,
    closure_ransac: int = 0,
    goal_finder=None,
    closure_fn=None,
) -> MetricMap:
    """The pose-graph map (approach 5's defaults). The team approach (nav/visual_slam.py)
    passes its own odometry, no floor-grid landmarks and no floor-fit check, RANSAC-verified
    loop closures (``closure_ransac``: fundamental-matrix inliers needed), relative-pose loop
    closures of its own (``closure_fn``: edges like odometry's, two rounds, from the estimate
    so far) and its own goal."""
    t0 = time.time()
    data_dir = Path(data_dir)
    photos = load_photos(data_dir)
    routes = sorted({p.route for p in photos})
    drives = [[p for p in photos if p.route == r] for r in routes]
    ticks = ticks_per_photo(photos)
    print(f"pose graph: {len(photos)} photos on {len(drives)} drives, {ticks} tick(s) a photo")
    odo_name = f"odometry_{odometry_fn.__name__}.pkl" if odometry_fn else "pose_graph_odometry.pkl"
    odo_path = pose_graph_file(data_dir).with_name(odo_name)
    if odo_path.exists():
        odometry = pickle.loads(odo_path.read_bytes())
    else:
        with ProcessPoolExecutor(len(drives)) as pool:
            odometry = list(pool.map(odometry_fn or _odometry, [(d, ticks) for d in drives]))
        odo_path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(odo_path, pickle.dumps(odometry))
    print(f"pose graph: odometry done ({time.time() - t0:.0f} s)", flush=True)

    # dead reckoning (the initial guess) and the graph's nodes
    graph = PoseGraph()
    keys: list[int] = []  # photo index of each node
    dead = np.zeros((len(photos), 3))
    node_of_photo = {}
    base = 0
    for drive, odo in zip(drives, odometry):
        snapped, used = snap_headings(odo)
        last_node, acc, acc_drive, acc_turn = None, (0.0, 0.0, 0.0), 0, 0
        for k, (photo, (delta, n_drive, n_turn, heading)) in enumerate(zip(drive, odo)):
            pose = snapped[k]
            if not used[k]:
                heading = None
            if photo is not None:
                acc = compose(acc, delta)
                acc_drive += n_drive
                acc_turn += n_turn
            dead[photo.index] = pose
            if k % KEY_EVERY == 0 or k == len(drive) - 1:
                node = graph.n
                graph.n += 1
                keys.append(photo.index)
                node_of_photo[photo.index] = node
                if last_node is None:
                    graph.anchors.append((node, pose, SIGMA_SPAWN))
                else:
                    sm = SIGMA_STEP_M * math.sqrt(max(1, acc_drive)) + 0.002
                    sr = SIGMA_STEP_RAD * math.sqrt(max(1, acc_turn)) + math.radians(0.2)
                    graph.odom.append((last_node, node, acc, sm, sr))
                if heading is not None:
                    graph.headings.append((node, heading))
                last_node, acc, acc_drive, acc_turn = node, (0.0, 0.0, 0.0), 0, 0
        base += len(drive)
    print(
        f"pose graph: {graph.n} nodes, {len(graph.odom)} odometry edges, "
        f"{len(graph.headings)} wall headings",
        flush=True,
    )

    # first solve: odometry + spawn + wall headings
    x = np.array([dead[i] for i in keys])
    x = graph.solve(x, iterations=50)
    print(f"pose graph: solved without loop closures ({time.time() - t0:.0f} s)", flush=True)
    DEBUG["solved_without"] = {keys[i]: tuple(x[i]) for i in range(graph.n)}

    # loop closures: VLAD shortlist among keyframes, verified as same-spot pure rotations,
    # and consistent with the current estimate (headings are good to a fraction of a degree;
    # positions to a few tenths of a metre): two rounds, the second with a tighter gate
    key_photos = [photos[i] for i in keys]
    recognizer = make_recognizer("vlad", pose_graph_file(data_dir).parent / "pg_vlad")
    fingerprints = recognizer.fit(key_photos)
    matcher = Matcher()
    features = functools.lru_cache(maxsize=1500)(
        lambda k: matcher.features(read_image(key_photos[k]))
    )
    verified: dict = {}  # (a, b) -> (turn, explained, matches), measured once
    for gate_m in CLOSE_GATES_M:
        graph.closures = []
        for a in range(graph.n):
            sim = fingerprints @ fingerprints[a]
            top = np.argpartition(-sim, 60)[:60]
            order = top[np.argsort(-sim[top])]
            tried = 0
            for b in order:
                b = int(b)
                if b <= a:
                    continue
                pa_, pb_ = key_photos[a], key_photos[b]
                if pa_.route == pb_.route and abs(pa_.number - pb_.number) < CLOSE_GAP:
                    continue
                if math.hypot(*(x[a, :2] - x[b, :2])) > gate_m:
                    continue
                tried += 1
                if tried > CLOSE_TOP:
                    break
                if (a, b) not in verified:
                    m_a, m_b = matcher.match(features(a), features(b))
                    turn, explained = rotation_fit(m_a, m_b) if len(m_a) >= 8 else (0.0, 0)
                    inliers = fundamental_inliers(m_a, m_b) if closure_ransac else 0
                    verified[(a, b)] = (math.radians(turn), explained, len(m_a), inliers)
                turn, explained, n_matches, inliers = verified[(a, b)]
                if explained < CLOSE_EXPLAINED or explained < CLOSE_SHARE * n_matches:
                    continue
                if inliers < closure_ransac:
                    continue
                # rotation_fit(a's points, b's points): b's heading = a's + turn
                if abs(float(wrap(x[b, 2] - x[a, 2] - turn))) > CLOSE_TURN_GATE:
                    continue
                graph.closures.append((a, b, turn, SIGMA_CLOSE_M, SIGMA_CLOSE_RAD))
        print(
            f"pose graph: {len(graph.closures)} loop closures within {gate_m} m "
            f"({time.time() - t0:.0f} s)",
            flush=True,
        )
        DEBUG["closures"] = [(keys[a], keys[b], t) for a, b, t, *_ in graph.closures]
        x = graph.solve(x, iterations=60)
        DEBUG.setdefault("stages", []).append(
            (f"closures {gate_m} m", dict(zip(keys, map(tuple, x))))
        )
    if closure_fn is not None:
        base_odom = list(graph.odom)
        for round_ in range(2):
            edges = closure_fn(
                {
                    "round": round_,
                    "ticks": ticks,
                    "key_photos": key_photos,
                    "x": x,
                    "fingerprints": fingerprints,
                    "matcher": matcher,
                    "features": features,
                }
            )
            graph.odom = base_odom + edges
            print(
                f"pose graph: {len(edges)} relative loop closures, round {round_} "
                f"({time.time() - t0:.0f} s)",
                flush=True,
            )
            if edges:
                x = graph.solve(x, iterations=60)
            DEBUG["relative"] = [(keys[a], keys[b], e) for a, b, e, *_ in edges]
    print(f"pose graph: solved with loop closures ({time.time() - t0:.0f} s)", flush=True)

    # floor-grid landmarks: the checkerboard (1 m squares) and the wall grid (0.2 m) are laid
    # out in the world frame, so a keyframe's floor fixes its absolute pose; this removes
    # what loop closures cannot see: a drift every drive shares (forward ticks blocked
    # partway by walls make all of them read ~2% long)
    anchors = list(graph.anchors)
    by_drive = {}
    for node, i in enumerate(keys):
        by_drive.setdefault(photos[i].route, []).append(node)
    for xy, sigma in GRID_ROUNDS if grid else ():
        jobs = [([photos[keys[n]] for n in nodes], x[nodes], xy) for nodes in by_drive.values()]
        with ProcessPoolExecutor(len(jobs)) as pool:
            fits = list(pool.map(_grid_fits, jobs))
        graph.anchors = list(anchors)
        for nodes, fit in zip(by_drive.values(), fits):
            for node, f in zip(nodes, fit):
                if f is not None:
                    graph.anchors.append((node, f, sigma))
        print(
            f"pose graph: {len(graph.anchors) - len(anchors)} floor-grid observations within "
            f"{xy} m ({time.time() - t0:.0f} s)",
            flush=True,
        )
        DEBUG["grid"] = [(keys[a[0]], a[1]) for a in graph.anchors[len(anchors) :]]
        x = graph.solve(x, iterations=60)
        DEBUG.setdefault("stages", []).append((f"grid {xy} m", dict(zip(keys, map(tuple, x)))))

    # every photo: from its keyframe, by its own odometry
    poses = np.zeros((len(photos), 3))
    for drive, odo in zip(drives, odometry):
        pose = None
        for k, (photo, (delta, *_)) in enumerate(zip(drive, odo)):
            node = node_of_photo.get(photo.index)
            if node is not None:
                pose = tuple(x[node])
            else:
                pose = compose(pose, delta)
            poses[photo.index] = pose

    sightings: list = [None] * len(photos)
    with ProcessPoolExecutor(len(drives)) as pool:
        jobs = [(d, poses[[p.index for p in d]], fit_check) for d in drives]
        for drive, part in zip(drives, pool.map(_sightings, jobs)):
            for p, sight in zip(drive, part):
                sightings[p.index] = sight
    skipped = sum(1 for fs, ws in sightings if not fs and not ws)
    keep = consistent_photos(photos, poses, sightings)
    floor_seen: dict = {}
    wall_seen: dict = {}
    for i in np.flatnonzero(keep):
        add_counts(floor_seen, sightings[i][0])
        add_counts(wall_seen, sightings[i][1])
    free, walls = classify(floor_seen, wall_seen, poses[keep])
    print(
        f"pose graph: {len(free)} free cells, {len(walls)} wall cells "
        f"({skipped} photos left out of the grid: their pose does not fit their floor; "
        f"{int((~keep).sum())} cut by the cross-drive check)",
        flush=True,
    )
    kept = [p for p, k in zip(photos, keep) if k]
    if goal_finder is not None:
        goal = goal_finder(
            {
                "data_dir": data_dir,
                "photos": photos,
                "poses": poses,
                "keep": keep,
                "key_photos": key_photos,
                "x": x,
                "recognizer": recognizer,
                "fingerprints": fingerprints,
                "matcher": matcher,
                "features": features,
                "free": free,
                "walls": walls,
            }
        )
    else:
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
        quality=np.zeros(len(photos)),
        floor_seen=floor_seen,
        wall_seen=wall_seen,
    )
