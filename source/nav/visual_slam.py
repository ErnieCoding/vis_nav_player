"""The other team's approach: monocular visual pose-graph SLAM from keypoints (SIFT + VLAD +
RANSAC), built from the exploration photos; the live side is team_agent.py.

  odometry      photo to photo along each drive: the turn from the keypoints (a rotation fit:
                SIFT matches explained by one rotation), the distance from the wheel ticks
                (the action labels). A monocular camera alone has no scale, so the ticks give
                it, as wheel odometry does for a monocular SLAM. Where the ticks cannot say how
                far (drives recorded a photo every few ticks, labelled with one tick only: the
                51x51 maze) the floor gives the scale: see keypoint_motion.
  orientation   the low-level one: the wall bases a photo sees fix its heading modulo 90 deg
                (the maze is a grid), a factor on each keyframe; a drive that slides along a
                wall twists, and the wall heading's change confirms the keypoints' twist
  loop closure  keyframes VLAD says look alike (shortlist), whose SIFT matches RANSAC accepts
                (one fundamental matrix: FUNDAMENTAL_MIN inliers) and a pure rotation
                explains (the same spot): same position, heading difference = that rotation
  solve         a pose graph over the keyframes, Gauss-Newton with a robust loss
                (nav/pose_graph.py, without approach 5's floor-grid landmarks)
  goal          the goal views (front, left, back, right: all taken at the goal) matched the
                same way (VLAD shortlist, RANSAC, rotation fit) against the keyframes: the
                spot most of them recognise is the goal; its heading from the rotation fit

The map is a MetricMap (free and wall cells from what each photo's floor and wall bases show
at its solved pose), so the metric controller plans and drives on it.

Keypoint scale from the floor: a keypoint below the horizon that lies on the floor back-
projects to one point on it (the camera stands CAM_H above the floor). Keypoints on the lower
part of a wall back-project too far and make a motion look longer (by CAM_H / (CAM_H - h) for
a point h above the floor), and SIFT finds few on the plain floor squares; but every height's
points agree with their own rigid motion, and the floor's is the shortest: of the RANSAC
motions that enough keypoints agree with, keypoint_motion takes the shortest. Measured against
the answer key: no bias (ratio 0.996), spread about 15%.
"""

from __future__ import annotations

import functools
import math
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from nav.data import load_photos, read_image, split_goal_photo, write_atomic
from nav.floor import floor_view
from nav.geometry import CX, CY, FX, rotation_fit
from nav.matching import Features, Matcher
from nav.metric_map import MetricMap, cell_of
from nav.pose_graph import (
    between,
    build_pose_graph_map,
    compose,
    drive_odometry,
    fundamental_inliers,
    one_tick,
    wrap,
    wrap90,
)

CAM_H = 0.21  # our camera's height above the floor (metres)
GOAL_CAM_H = 0.16  # the goal views' camera
HORIZON_B = 0.06  # keypoints at least this far below the horizon (ray slope) can be floor
RANSAC_ITERS = 400
RANSAC_TOL = 0.01  # metres: a keypoint pair agrees with a floor motion this closely
KP_MIN = 6  # keypoints that must agree with a motion
TICK_TURN_RAD = 0.06  # one LEFT/RIGHT tick
TURN_SLACK_DEG = 4.0  # a photo's wall-heading change is its turn when under its ticks' worth +this
TURN_AGREE_DEG = 2.0  # ...and differs from the odometry's turn by more than this
SCAN_ODO_MIN = 20  # several ticks a photo: wall base points both photos need for their scans
SCAN_ODO_TOL_M = 0.02  # ...to pick the motion: a point agrees this close to the previous scan's
SCAN_ODO_SHARE = 0.5  # ...and the best candidate counts when this share of the scan agrees
SCAN_TIE, SCAN_AMBIG_M = 0.95, 0.04  # candidates this far apart scoring this close: no pick
SCAN_LABEL_KEEP = 0.85  # ...then the labels' guess, unless it scores below this share of the best
TWIST_MAX_M = 0.04  # a twist moves at most this far a tick
ROT_TWIST_INLIERS = 6  # a keypoint-witnessed twist: the rotation fit explains this many...
ROT_AGREE_DEG = 8.0  # ...its turn agrees with the walls' (modulo 90 deg) this closely...
ROT_TWIST_DEG = 15.0  # ...and differs from the pick's by this much
ROT_TWIST_DRIVE_M = 0.05  # with no ICP fit, the twist's drive (on 70594c50463a: 4-6 cm)
SCAN_TWIST_CHECK_DEG = 8.0  # a pick whose turn the wall heading's change is this far from...
SCAN_TWIST_SHARE = (
    0.5  # ...an ICP fit from the wall heading's turn counts at this share (and beats it)
)
FUNDAMENTAL_MIN = 20  # SIFT matches agreeing with one fundamental matrix: the same place
GOAL_TOP = 40  # goal search: keyframes checked per goal view (VLAD shortlist)
GOAL_INLIER_CAP = 60  # a match counts at most this many inliers toward its spot
GOAL_SPOT_M = 0.3  # keyframes this close together recognise the same spot
GOAL_FUNDAMENTAL = 12  # a goal view and a keyframe share one fundamental matrix: the same place
GOAL_AGREE_M = 0.1  # goal measurements this close to their median are kept
GOAL_SCAN_NEAR_M = 1.0  # the goal views' wall scan is laid onto keyframes this close
GOAL_SCAN_SHARE = 0.6  # ...and believed when this share of it lies on their walls...
GOAL_SCAN_PIN = 0.15  # ...and a shift loses this share of its pairs (an all-round scan has
# many points on walls along the shift)
GOAL_SCAN_SURE = 0.9  # ...or, pinned or not, when this share of it does
GOAL_MEASURE_M = 0.4  # keyframes this close to the goal spot measure the goal (keypoints)
GOAL_MEASURED_MIN = 2  # ...when at least this many photo-view pairs do
TRACE_M = 0.02  # the path between two photos is sampled this finely for the cells it crosses
TRACE_JUMP_M = 0.5  # ...unless the photos are this far apart (a jump, not a path)


def team_map_file(data_dir: Path) -> Path:
    return Path("cache") / Path(data_dir).name / "team_slam_map.pkl"


def floor_points(points: np.ndarray, cam_h: float = CAM_H) -> tuple[np.ndarray, np.ndarray]:
    """Keypoints (pixels) back-projected onto the floor: (n, 2) in the robot's frame
    (forward, left; metres), and which of them are below the horizon enough to be floor."""
    a = (points[:, 0] - CX) / FX
    b = (points[:, 1] - CY) / FX
    ok = b > HORIZON_B
    z = cam_h / np.where(ok, b, 1.0)
    return np.stack([z, -a * z], 1), ok


def keypoint_motion(
    matcher: Matcher,
    ref: Features,
    cur: Features,
    ref_h: float = CAM_H,
    cur_h: float = CAM_H,
    seed: int = 0,
):
    """The current camera's pose in the reference camera's frame (dx forward, dy left,
    dtheta) from the keypoints below the horizon both share: of the 2D rigid motions (RANSAC
    hypotheses from two pairs) that KP_MIN or more pairs agree with, the shortest (the
    floor's; raised points make a motion look longer), refined on its pairs. ``(pose,
    inliers)``; pose None when no motion has enough support."""
    pr, pc = matcher.match(ref, cur)
    if len(pr) < KP_MIN:
        return None, 0
    gr, okr = floor_points(pr, ref_h)
    gc, okc = floor_points(pc, cur_h)
    ok = okr & okc
    if ok.sum() < KP_MIN:
        return None, int(ok.sum())
    src, dst = gc[ok], gr[ok]
    n = len(src)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, RANSAC_ITERS)
    j = rng.integers(0, n, RANSAC_ITERS)
    va, vb = src[j] - src[i], dst[j] - dst[i]
    usable = (i != j) & (np.hypot(va[:, 0], va[:, 1]) > 0.05)
    if not usable.any():
        return None, 0
    i, j, va, vb = i[usable], j[usable], va[usable], vb[usable]
    th = np.arctan2(vb[:, 1], vb[:, 0]) - np.arctan2(va[:, 1], va[:, 0])
    c, s = np.cos(th), np.sin(th)
    tx = dst[i, 0] - (c * src[i, 0] - s * src[i, 1])
    ty = dst[i, 1] - (s * src[i, 0] + c * src[i, 1])
    px = c[:, None] * src[None, :, 0] - s[:, None] * src[None, :, 1] + tx[:, None]
    py = s[:, None] * src[None, :, 0] + c[:, None] * src[None, :, 1] + ty[:, None]
    agree = np.hypot(px - dst[None, :, 0], py - dst[None, :, 1]) < RANSAC_TOL
    support = agree.sum(1)
    good = np.flatnonzero(support >= KP_MIN)
    if not len(good):
        return None, int(support.max())
    k = good[int(np.argmin(np.hypot(tx[good], ty[good])))]
    inl = agree[k]
    a, b = src[inl], dst[inl]  # refit on the agreeing pairs (Kabsch, 2D)
    ma, mb = a.mean(0), b.mean(0)
    h = (a - ma).T @ (b - mb)
    theta = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    r = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    t = mb - r @ ma
    return (float(t[0]), float(t[1]), float(theta)), int(inl.sum())


def tick_candidates(prev_actions, actions, ticks: int) -> list:
    """Several ticks a photo, labelled with one tick's action: the motions its ticks may have
    made (in the previous photo's frame): some ticks still doing the previous photo's action,
    then some idle ones, then the rest doing this photo's."""
    out = []
    for j in range(ticks + 1):
        for idle in range(ticks - j + 1):
            pose = (0.0, 0.0, 0.0)
            for _ in range(j):
                pose = one_tick(pose, prev_actions)
            for _ in range(ticks - j - idle):
                pose = one_tick(pose, actions)
            out.append(pose)
    return out


def scan_pick(prev_scan: np.ndarray, scan: np.ndarray, candidates: list):
    """The candidate motion that lays this photo's wall scan best onto the previous photo's
    (the first of the best: candidates[0] wins ties), or None when the walls cannot tell; and
    whether they cannot tell the distance: candidates SCAN_AMBIG_M apart score within
    SCAN_TIE of the best (a corridor's side walls only: on eval-21-7 these picks stood still
    while the robot drove 15 cm; a scan laid on itself scores a few points more). Then
    candidates[0] (the labels' guess) unless it scores below SCAN_LABEL_KEEP of the best."""
    if len(prev_scan) < SCAN_ODO_MIN or len(scan) < SCAN_ODO_MIN:
        return None, False
    tree = cKDTree(prev_scan)
    scores = np.array(
        [int((tree.query(scan_to_world(scan, c))[0] < SCAN_ODO_TOL_M).sum()) for c in candidates]
    )
    best = int(np.argmax(scores))
    if scores[best] < SCAN_ODO_SHARE * len(scan):
        return None, False
    ties = np.flatnonzero(scores >= SCAN_TIE * scores[best])
    xy = np.array([candidates[i][:2] for i in ties])
    ambiguous = len(ties) > 1 and float(np.ptp(np.hypot(*(xy - xy[0]).T))) > SCAN_AMBIG_M
    if ambiguous and scores[0] >= SCAN_LABEL_KEEP * scores[best]:
        best = 0
    return candidates[best], ambiguous


def scan_twist(prev_scan: np.ndarray, scan: np.ndarray, delta, change, picked=None, ticks=5):
    """A collision that twisted the robot (on eval-21-7, 26-48 deg in a photo whose label says
    FORWARD): no candidate fits, or the wall heading turned SCAN_TWIST_CHECK_DEG away from the
    pick's turn. ICP of the wall scans from the wall heading's change (known modulo 90 deg) as
    the turn, about where the robot was or where the label puts it; the best fit, when it lays
    SCAN_TWIST_SHARE of the scan on the previous one and more of it than the pick does (both
    counted as scan_pick counts)."""
    if change is None or len(prev_scan) < SCAN_ODO_MIN or len(scan) < SCAN_ODO_MIN:
        return None
    if picked is not None:
        off = abs(float(wrap90(change - picked[2])))
        if off < math.radians(SCAN_TWIST_CHECK_DEG):
            return None
    tree = cKDTree(prev_scan)
    best = None
    for turn in (change, change + math.pi / 2, change - math.pi / 2):
        for x, y in ((0.0, 0.0), (delta[0], delta[1])):
            got = scan_match(scan, tree, prev_scan, (x, y, turn))
            if got is not None and (best is None or got[2] > best[2]):
                best = got
    if best is None or best[2] < SCAN_TWIST_SHARE or not plausible(best[0], ticks):
        return None

    def score(c) -> int:
        return int((tree.query(scan_to_world(scan, c))[0] < SCAN_ODO_TOL_M).sum())

    if picked is not None and score(best[0]) <= score(picked):
        return None
    return best[0]


def plausible(motion, ticks: int) -> bool:
    """A motion one photo's ticks can make: no further than TWIST_MAX_M a tick (and a little),
    no more than a quarter turn (on 70594c50463a an ICP fit made 1.5 m and 180 deg of one)."""
    return (
        math.hypot(motion[0], motion[1]) <= TWIST_MAX_M * ticks + 0.05
        and abs(motion[2]) <= math.pi / 2
    )


def keypoint_twist(matcher, prev, feat, prev_scan, scan, change, picked, delta, ticks):
    """A collision twist the scan alone cannot settle (on 70594c50463a: 35-47 deg in photos
    labelled FORWARD, the walls' change ambiguous near 45 deg and their ICP share 0.24-0.46):
    the keypoints' rotation and the wall heading's change agree on a turn (modulo 90 deg the
    walls are exact) far from the pick's (or, with none, the labels' guess's). The ICP from
    that turn gives the motion when it stays near it, else a short drive along it."""
    if change is None:
        return None
    picked = picked if picked is not None else delta
    pa, pb = matcher.match(prev, feat)
    if len(pa) < 8:
        return None
    turn_deg, explained = rotation_fit(pa, pb)
    if explained < ROT_TWIST_INLIERS:
        return None
    rot = math.radians(turn_deg)
    branch = change + math.pi / 2 * round((rot - change) / (math.pi / 2))
    if abs(branch - rot) > math.radians(ROT_AGREE_DEG):
        return None
    if abs(float(wrap(branch - picked[2]))) < math.radians(ROT_TWIST_DEG):
        return None
    if abs(branch) > math.pi / 2:
        return None
    if len(prev_scan) >= SCAN_ODO_MIN and len(scan) >= SCAN_ODO_MIN:
        got = scan_match(scan, cKDTree(prev_scan), prev_scan, (0.0, 0.0, branch))
        if (
            got is not None
            and abs(float(wrap(got[0][2] - branch))) < math.radians(ROT_AGREE_DEG)
            and plausible(got[0], ticks)
        ):
            return got[0]
    d = ROT_TWIST_DRIVE_M
    return (d * math.cos(branch / 2), d * math.sin(branch / 2), branch)


def team_odometry(job):
    """One drive's odometry rows (as nav/pose_graph.drive_odometry: motion, ticks driven,
    ticks turned, wall heading). One tick a photo: the keypoints' turns and the ticks'
    distances (drive_odometry). Several ticks a photo (each labelled with one tick's action):
    where both photos see walls, the candidate motion (tick_candidates) their wall scans agree
    with best (scan_pick); elsewhere the turn from the keypoints and the wall heading, the
    distance from the floor keypoints (keypoint_motion) when they measure it, else the labels'
    guess. Measured against the answer key (5 ticks a photo, eval-21-7 / eval-31-7): the
    labels' guess is off by 9 cm at p90, the scan's pick by 1.4 / 0.8 cm."""
    photos, ticks = job
    rows = drive_odometry(job)
    cv2.setNumThreads(1)
    matcher = Matcher()
    out = []
    prev = prev_scan = prev_actions = None
    prev_heading = None
    limit = math.radians(math.degrees(TICK_TURN_RAD) * ticks + TURN_SLACK_DEG)
    for photo, (delta, n_drive, n_turn, heading) in zip(photos, rows, strict=True):
        image = read_image(photo) if ticks > 1 else None
        scan = wall_scan(floor_view(image)) if ticks > 1 else None
        feat = matcher.features(image) if ticks > 1 else None
        picked, ambiguous = None, False
        if ticks > 1 and prev_scan is not None:
            picked, ambiguous = scan_pick(
                prev_scan, scan, [delta] + tick_candidates(prev_actions, photo.actions, ticks)
            )
        if ticks > 1 and prev_scan is not None:
            change = (
                None
                if heading is None or prev_heading is None
                else float(wrap90(heading - prev_heading))
            )
            twist = scan_twist(prev_scan, scan, delta, change, picked, ticks)
            if twist is None and prev is not None:
                twist = keypoint_twist(
                    matcher, prev, feat, prev_scan, scan, change, picked, delta, ticks
                )
            if twist is not None:
                picked, ambiguous = twist, False
        if picked is not None:
            delta = picked
        elif heading is not None and prev_heading is not None:
            # low-level orientation: the wall heading's change is the turn (modulo 90 deg, but
            # one photo's turn is far less); several ticks a photo carry one tick's label, so
            # the labels' guess is often several ticks wrong
            change = float(wrap90(heading - prev_heading))
            if abs(change) <= limit and abs(change - delta[2]) > math.radians(TURN_AGREE_DEG):
                d = math.hypot(delta[0], delta[1])
                sign = 1.0 if delta[0] >= 0 else -1.0
                delta = (sign * d * math.cos(change / 2), sign * d * math.sin(change / 2), change)
        prev_heading = heading
        # one tick a photo: the ticks measure the distance (the floor keypoints' shortest
        # motion reads short too often: against approach 5's map of 7334034f4eb3 the ticks
        # are 0.998 of the true distance, the keypoint check made them 0.950, flagging 213
        # full drives as stopped by a wall; only 5 of 5244 drive photos were). Several ticks a
        # photo, no walls to pick by: the floor measures it
        if (picked is None or ambiguous) and prev is not None and n_drive and ticks > 1:
            measured, _ = keypoint_motion(matcher, prev, feat)
            if measured is not None:
                d = math.hypot(measured[0], measured[1])
                if d < 0.04 * ticks + 0.02:
                    back = "BACKWARD" in photo.actions and "FORWARD" not in photo.actions
                    sign = -1.0 if delta[0] < 0 or (delta[0] == 0 and back) else 1.0
                    t = delta[2]
                    delta = (sign * d * math.cos(t / 2), sign * d * math.sin(t / 2), t)
        out.append((delta, n_drive, n_turn, heading))
        prev, prev_scan, prev_actions = feat, scan, photo.actions
    return out


def keypoint_goal(ctx: dict):
    """The goal pose from the goal views. Where: each view is matched against its VLAD
    shortlist of keyframes, and RANSAC says which show the same place (one fundamental matrix
    for GOAL_FUNDAMENTAL or more of their SIFT matches; the goal camera stands lower than
    ours, so a pure turn does not explain them). The spot whose keyframes (within
    GOAL_SPOT_M) have the most inliers, the best per view summed, is the goal's. Exactly:
    every exploration photo within GOAL_MEASURE_M of that spot whose floor keypoints place it
    relative to a goal view (keypoint_motion: 1-2 cm within 0.4 m) gives the goal pose; their
    median is it. The map's frame drifts, so the goal is not snapped to a cell centre: it
    stays where the photos around it see it."""
    from nav.homing import VIEW_TURN

    x = ctx["x"]
    recognizer, fingerprints = ctx["recognizer"], ctx["fingerprints"]
    matcher, features = ctx["matcher"], ctx["features"]
    views = [matcher.features(v) for v in split_goal_photo(ctx["data_dir"])]
    found = []  # (inliers, view, keyframe, matches)
    for k, (image, feat) in enumerate(zip(split_goal_photo(ctx["data_dir"]), views, strict=True)):
        sim = fingerprints @ recognizer.describe(image)
        for b in np.argsort(-sim)[:GOAL_TOP]:
            b = int(b)
            pa, pb = matcher.match(features(b), feat)
            if len(pa) < 8:
                continue
            inliers = fundamental_inliers(pa, pb)
            if inliers >= GOAL_FUNDAMENTAL:
                found.append((inliers, k, b, (pa, pb)))
    if not found:
        print("team slam: no keyframe recognises the goal views")
        return (float(x[0, 0]), float(x[0, 1]), float(x[0, 2]))
    best_score, best = -1.0, None
    for _, _, b, _ in found:
        per_view: dict = {}
        for e, k, b2, _ in found:
            if math.hypot(*(x[b2, :2] - x[b, :2])) < GOAL_SPOT_M:
                per_view[k] = max(per_view.get(k, 0), min(e, GOAL_INLIER_CAP))
        # the most views first: one view's huge match is more likely a wall texture seen
        # head-on elsewhere (a plane fits a fundamental matrix many ways) than the goal
        score = len(per_view) * 1000 + sum(per_view.values())
        if score > best_score:
            best_score, best = score, b
    near = [f for f in found if math.hypot(*(x[f[2], :2] - x[best, :2])) < GOAL_SPOT_M]
    w = np.array([f[0] for f in near], float)
    gx = float(w @ x[[f[2] for f in near], 0] / w.sum())
    gy = float(w @ x[[f[2] for f in near], 1] / w.sum())
    e, k, b, (pa, pb) = max(near, key=lambda f: f[0])
    turn, _ = rotation_fit(pa, pb, horizontal_only=True)
    gyaw = float(x[b, 2] + math.radians(turn) - math.radians(VIEW_TURN[k]))
    print(
        f"team slam: goal spot ({gx:.3f}, {gy:.3f}) from {len(near)} matches ({best_score // 1000}"
        f" views, {best_score % 1000:.0f} inliers capped), heading {math.degrees(gyaw):.1f} deg",
        flush=True,
    )
    # exactly: every photo near the spot that the floor keypoints place
    photos, poses = ctx["photos"], ctx["poses"]
    close = np.flatnonzero(np.hypot(poses[:, 0] - gx, poses[:, 1] - gy) < GOAL_MEASURE_M)
    estimates = []  # (x, y, yaw)
    for i in close:
        feat = matcher.features(read_image(photos[int(i)]))
        for k, view in enumerate(views):
            rel, _ = keypoint_motion(matcher, view, feat, GOAL_CAM_H, CAM_H)
            if rel is None:
                continue
            # rel: the photo in view k's frame; view k = the goal turned by VIEW_TURN[k]
            vx, vy, vyaw = compose(tuple(poses[i]), between(rel, (0.0, 0.0, 0.0)))
            estimates.append((vx, vy, vyaw - math.radians(VIEW_TURN[k])))
    if len(estimates) >= GOAL_MEASURED_MIN:
        e = np.array(estimates)
        mx, my = float(np.median(e[:, 0])), float(np.median(e[:, 1]))
        keep = np.hypot(e[:, 0] - mx, e[:, 1] - my) < GOAL_AGREE_M
        e = e[keep] if keep.sum() >= GOAL_MEASURED_MIN else e
        gx, gy = float(np.median(e[:, 0])), float(np.median(e[:, 1]))
        gyaw = float(np.angle(np.exp(1j * e[:, 2]).mean()))
        print(
            f"team slam: goal measured from {len(e)} photo-view pairs ({len(close)} photos "
            f"near): ({gx:.3f}, {gy:.3f}), heading {math.degrees(gyaw):.1f} deg",
            flush=True,
        )
    measured = scan_goal(ctx, (gx, gy, gyaw))
    if measured is not None:
        gx, gy, gyaw = measured
    return gx, gy, gyaw


def scan_goal(ctx: dict, guess):
    """The goal pose from the goal views' wall bases: the four views together are a scan all
    round the goal (the goal camera's height), laid by ICP onto the wall bases the keyframes
    near ``guess`` saw, from the guess's heading and its three quarter turns. None unless one
    lays on well (GOAL_SCAN_SHARE, both axes pinned)."""
    from scipy.spatial import cKDTree

    from nav.homing import VIEW_TURN

    parts = []
    for k, view in enumerate(split_goal_photo(ctx["data_dir"])):
        scan = wall_scan(floor_view(view, GOAL_CAM_H))
        c, s_ = math.cos(math.radians(VIEW_TURN[k])), math.sin(math.radians(VIEW_TURN[k]))
        parts.append(
            np.stack([c * scan[:, 0] - s_ * scan[:, 1], s_ * scan[:, 0] + c * scan[:, 1]], 1)
        )
    scan = np.concatenate(parts)
    x, key_photos = ctx["x"], ctx["key_photos"]
    near = np.flatnonzero(np.hypot(x[:, 0] - guess[0], x[:, 1] - guess[1]) < GOAL_SCAN_NEAR_M)
    if len(scan) < 40 or len(near) < 2:
        return None
    # one drive's keyframes: drives disagree by a few centimetres, which thickens the walls
    routes = np.array([key_photos[int(b)].route for b in near])
    values, counts = np.unique(routes, return_counts=True)
    if counts.max() >= 2:
        near = near[routes == values[np.argmax(counts)]]
    target = np.concatenate(
        [
            scan_to_world(wall_scan(floor_view(read_image(key_photos[int(b)]))), tuple(x[b]))
            for b in near
        ]
    )
    tree = cKDTree(target)
    best = None
    for q in range(4):
        found = scan_match(
            scan, tree, target, (guess[0], guess[1], guess[2] + q * math.pi / 2), GOAL_SCAN_PIN
        )
        if found is not None and (best is None or found[2] > best[2]):
            best = found
    if best is None:
        return None
    pose, pairs, share, pinned = best
    moved = math.hypot(pose[0] - guess[0], pose[1] - guess[1])
    print(
        f"team slam: goal views' wall scan: ({pose[0]:.3f}, {pose[1]:.3f}), heading "
        f"{math.degrees(pose[2]):.1f} deg ({pairs} pairs, share {share:.2f}, pinned {pinned}, "
        f"{100 * moved:.1f} cm from the guess)",
        flush=True,
    )
    if moved > GOAL_SPOT_M or share < GOAL_SCAN_SHARE:
        return None
    if not all(pinned) and share < GOAL_SCAN_SURE:
        return None
    return pose


def trajectory_cells(photos, poses: np.ndarray) -> tuple[set, set]:
    """The cells the robot stood on while exploring (every photo's solved pose and the path
    between consecutive photos, sampled every TRACE_M) and the moves it made between them
    (both ways). A route over these moves only goes where a drive went."""
    stood: set = set()
    moves: set = set()
    by_route: dict = {}
    for p in photos:
        by_route.setdefault(p.route, []).append(p.index)
    for idx in by_route.values():
        for a, b in zip(idx, idx[1:], strict=False):
            (xa, ya), (xb, yb) = poses[a, :2], poses[b, :2]
            length = math.hypot(xb - xa, yb - ya)
            if length > TRACE_JUMP_M:
                continue  # a jump in the solved poses: not a path
            n = max(1, int(math.ceil(length / TRACE_M)))
            cells = [cell_of(xa + (xb - xa) * t / n, ya + (yb - ya) * t / n) for t in range(n + 1)]
            stood.update(cells)
            for c, d in zip(cells, cells[1:], strict=False):
                if c == d:
                    continue
                if abs(c[0] - d[0]) + abs(c[1] - d[1]) == 1:
                    moves |= {(c, d), (d, c)}
                elif abs(c[0] - d[0]) == 1 and abs(c[1] - d[1]) == 1:
                    for m in ((c[0], d[1]), (d[0], c[1])):  # a corner cut: either way round
                        if m in stood:
                            moves |= {(c, m), (m, c), (m, d), (d, m)}
    return stood, moves


REL_ONE_TICK = True  # on one-tick data too (21-3: drive errors 7/32/14 cm -> 4/18/10)
REL_TOP = 12  # relative loop closures: VLAD candidates measured per keyframe
REL_GAP = 12  # ...not keyframes this close along the same drive (odometry's business)
REL_GATE_M = (0.6, 0.4)  # ...the estimate must put the pair this close (round 0, 1: ungated,
REL_FUNDAMENTAL = (40, 20)  # ...SIFT matches one fundamental matrix explains (per round)
REL_SCAN_SHARE = 0.6  # ...the wall scans agree this well at the measured relative pose
REL_AGREE_M, REL_AGREE_RAD = 0.15, math.radians(10)  # ...and with the keypoints' this closely
REL_SIGMA_PINNED, REL_SIGMA_FREE = 0.02, 0.05  # an edge's error: scan pins both axes / not
REL_SIGMA_RAD = math.radians(1.5)
REL_TURN_GATE = math.radians(20)  # ...and its turn agrees with the estimated headings this well
_REL_CACHE: dict = {}  # (first photo, second photo) -> measured (inliers, pose, sigma) or None


def relative_closures(ctx: dict) -> list:
    """Several ticks a photo: keyframes are a few tens of centimetres apart, so a drive
    rarely stands on another's exact spot (the same-spot closures find few). Relative-pose
    loop closures instead: two keyframes VLAD says look alike, whose SIFT matches RANSAC
    accepts (one fundamental matrix), get the pose the floor keypoints measure between them
    (keypoint_motion), refined by laying one's wall scan onto the other's (scan_match), and
    kept when both agree. Round 0 takes only strong pairs, wherever the estimate puts them
    (drives the odometry has not yet tied together); round 1 weaker ones the estimate puts
    close. Edges as odometry's: (a, b, b's pose in a's frame, sigma_m, sigma_rad)."""
    if ctx["ticks"] == 1 and not REL_ONE_TICK:
        return []
    key_photos, x = ctx["key_photos"], ctx["x"]
    fingerprints, matcher, features = ctx["fingerprints"], ctx["matcher"], ctx["features"]
    gate, need = REL_GATE_M[ctx["round"]], REL_FUNDAMENTAL[ctx["round"]]

    @functools.lru_cache(maxsize=4000)
    def scan(k: int) -> np.ndarray:
        return wall_scan(floor_view(read_image(key_photos[k])))

    edges = []
    for a in range(len(key_photos)):
        sim = fingerprints @ fingerprints[a]
        top = np.argpartition(-sim, 3 * REL_TOP)[: 3 * REL_TOP]
        tried = 0
        for b in top[np.argsort(-sim[top])]:
            b = int(b)
            pa, pb = key_photos[a], key_photos[b]
            if b <= a or (pa.route == pb.route and abs(a - b) < REL_GAP):
                continue
            if gate is not None and math.hypot(*(x[a, :2] - x[b, :2])) > gate:
                continue
            tried += 1
            if tried > REL_TOP:
                break
            pair = (pa.index, pb.index)
            if pair not in _REL_CACHE:
                _REL_CACHE[pair] = measure_relative(
                    matcher, features(a), features(b), scan(a), scan(b)
                )
            got = _REL_CACHE[pair]
            if got is None or got[0] < need:
                continue
            # the headings are good to a degree or two (wall headings), or off by quarter
            # turns where a drive flipped; an L-shaped corner's walls fit a quarter turn too
            if abs(math.remainder(x[b, 2] - x[a, 2] - got[1][2], 2 * math.pi)) > REL_TURN_GATE:
                continue
            edges.append((a, b, got[1], got[2], REL_SIGMA_RAD))
    return edges


def measure_relative(matcher: Matcher, feat_a, feat_b, scan_a, scan_b):
    """(fundamental inliers, b's pose in a's frame, sigma_m) for two keyframes the floor
    keypoints and the wall scans agree on, or None."""
    m_a, m_b = matcher.match(feat_a, feat_b)
    if len(m_a) < REL_FUNDAMENTAL[1]:
        return None
    inliers = fundamental_inliers(m_a, m_b)
    if inliers < REL_FUNDAMENTAL[1]:
        return None
    rel, _ = keypoint_motion(matcher, feat_a, feat_b)
    if rel is None or len(scan_a) < SCAN_ODO_MIN or len(scan_b) < SCAN_ODO_MIN:
        return None
    got = scan_match(scan_b, cKDTree(scan_a), scan_a, rel)
    if got is None or got[2] < REL_SCAN_SHARE:
        return None
    pose, _, _, pinned = got
    if math.hypot(pose[0] - rel[0], pose[1] - rel[1]) > REL_AGREE_M:
        return None
    if abs(math.remainder(pose[2] - rel[2], 2 * math.pi)) > REL_AGREE_RAD:
        return None
    return inliers, pose, REL_SIGMA_PINNED if all(pinned) else REL_SIGMA_FREE


def build_team_map(data_dir: Path) -> MetricMap:
    """The pose-graph map; its free cells are the trajectory's (``trajectory_cells``) and it
    carries the moves between them (``moves``) for the planner."""
    m = build_pose_graph_map(
        data_dir,
        odometry_fn=team_odometry,
        grid=False,
        fit_check=False,
        closure_ransac=FUNDAMENTAL_MIN,
        goal_finder=keypoint_goal,
        closure_fn=relative_closures,
    )
    photos = load_photos(data_dir)
    stood, moves = trajectory_cells(photos, m.poses)
    goal_cell = m.goal_cell
    if goal_cell not in stood:  # join the goal to the trajectory cells beside it
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            c = (goal_cell[0] + dx, goal_cell[1] + dy)
            if c in stood:
                moves |= {(goal_cell, c), (c, goal_cell)}
        stood.add(goal_cell)
    print(
        f"team slam: {len(stood)} trajectory cells, {len(moves) // 2} moves between them "
        f"(the free/wall classification had {len(m.free)} free cells)",
        flush=True,
    )
    m.free = stood
    m.moves = moves
    return m


# -- which parts of the map to trust: a drive's photos past a blind step

TRUST_BLIND = 5  # consecutive photos sharing fewer fundamental inliers: a blind step (a wall
# point-blank, or a collision twist between photos: the odometry guessed the motion)
TRUST_NEAR_M, TRUST_FACING = 0.25, math.radians(30)  # past one, the drive's photos are checked
# against photos of trusted parts the map puts this close, facing this alike...
TRUST_SAMPLES = 200  # ...this many of them along the part...
TRUST_TESTED = 5  # ...and the part distrusted when this many such pairs were checked...
TRUST_SHARE = 0.2  # ...and under this share were the same place (FUNDAMENTAL_MIN)


def _overlap(photos) -> list[int]:
    """Fundamental inliers each photo of one drive shares with the one before."""
    cv2.setNumThreads(1)
    matcher = Matcher()
    out, prev = [], None
    for photo in photos:
        feat = matcher.features(read_image(photo))
        if prev is None:
            out.append(10**6)
        else:
            out.append(fundamental_inliers(*matcher.match(prev, feat)))
        prev = feat
    return out


def trusted_photos(data_dir: Path, poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(part of each photo, whether the map's poses of it can be trusted). A drive's parts
    are split at blind steps; its first starts at the spawn. A later part hangs on a motion
    the odometry guessed: where the map puts it beside photos of trusted parts, facing alike,
    those must look like the same place; a part that does not (on 70594c50463a: drive 0 past
    photo 336, a collision with a wall end turned it ~80 deg and its later photos lie 2.8 m
    off, beside other drives' photos) is not used. Cached beside the map."""
    data_dir = Path(data_dir)
    photos = load_photos(data_dir)
    drives = [[p for p in photos if p.route == r] for r in sorted({p.route for p in photos})]
    path = team_map_file(data_dir).with_name("team_overlap.pkl")
    if path.exists():
        overlap = pickle.loads(path.read_bytes())
    else:
        with ProcessPoolExecutor(len(drives)) as pool:
            overlap = list(pool.map(_overlap, drives))
        write_atomic(path, pickle.dumps(overlap))
    part = np.zeros(len(photos), int)
    spawned: list[bool] = []
    for drive, shared in zip(drives, overlap, strict=True):
        for k, p in enumerate(drive):
            if k == 0 or shared[k] < TRUST_BLIND:
                spawned.append(k == 0)
            part[p.index] = len(spawned) - 1
    trust_path = path.with_name("team_trust.pkl")
    stamp = float(np.abs(poses).sum())
    if trust_path.exists():
        cached = pickle.loads(trust_path.read_bytes())
        if cached["stamp"] == stamp and len(cached["trusted"]) == len(photos):
            return part, cached["trusted"]
    matcher = Matcher()
    feats = functools.lru_cache(maxsize=2000)(lambda i: matcher.features(read_image(photos[i])))
    verdict = {s: True for s, sp in enumerate(spawned) if sp}  # part -> trusted
    changed = True
    while changed:
        changed = False
        sure = np.flatnonzero(np.isin(part, [s for s, ok in verdict.items() if ok]))
        tree = cKDTree(poses[sure, :2])
        for s in range(len(spawned)):
            if s in verdict:
                continue
            idx = np.flatnonzero(part == s)
            tested = same = 0
            for j in idx[:: max(1, len(idx) // TRUST_SAMPLES)]:
                near = [
                    int(sure[q])
                    for q in tree.query_ball_point(poses[j, :2], TRUST_NEAR_M)
                    if abs(wrap(poses[sure[q], 2] - poses[j, 2])) < TRUST_FACING
                ]
                if not near:
                    continue
                q = min(near, key=lambda q: math.hypot(*(poses[q, :2] - poses[j, :2])))
                tested += 1
                same += fundamental_inliers(*matcher.match(feats(int(j)), feats(q))) >= (
                    FUNDAMENTAL_MIN
                )
            if tested >= TRUST_TESTED:
                verdict[s] = same >= TRUST_SHARE * tested
                changed = True
                print(
                    f"map trust: part {s} ({len(idx)} photos past a blind step): {same} of "
                    f"{tested} beside trusted photos look alike: "
                    f"{'trusted' if verdict[s] else 'NOT USED'}",
                    flush=True,
                )
    trusted = np.array([verdict.get(s, True) for s in part])
    write_atomic(trust_path, pickle.dumps({"stamp": stamp, "trusted": trusted}))
    return part, trusted


# -- low-level position: the wall bases as a scan

SCAN_RANGE_M = 1.5  # wall base points this close to the camera form its scan
SCAN_TOL_M = (0.15, 0.025)  # ICP pairing distance: from this, down to this (by the 10th round)
SCAN_ROUNDS = 25
SCAN_SHIFT_M = 0.04  # a converged scan is checked by shifting it this far along each axis...
SCAN_PINNED = 0.4  # ...an axis is pinned when either shift loses this share of its pairs


def wall_scan(view) -> np.ndarray:
    """The wall base points of a frame (nav/floor.floor_view) within SCAN_RANGE_M, in the
    robot's frame (forward, left), metres: a laser scan of sorts."""
    scan = np.stack([view.wall_z, -view.wall_x], 1)
    return scan[np.hypot(scan[:, 0], scan[:, 1]) < SCAN_RANGE_M]


def scan_to_world(scan: np.ndarray, pose) -> np.ndarray:
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.stack(
        [pose[0] + c * scan[:, 0] - s * scan[:, 1], pose[1] + s * scan[:, 0] + c * scan[:, 1]], 1
    )


def scan_match(scan: np.ndarray, tree, target: np.ndarray, guess, pin: float = SCAN_PINNED):
    """ICP: the pose that lays ``scan`` (robot frame) onto ``target`` (world points, in the
    KD-tree ``tree``), from ``guess``. ``(pose, pairs, share, pinned)``: pinned says per world
    axis (x, y) whether the walls fix it (a corridor's walls fix only its cross direction).
    None when the scan does not hold together."""
    x, y, th = guess
    ok = None
    for it in range(SCAN_ROUNDS):
        p = scan_to_world(scan, (x, y, th))
        dist, j = tree.query(p)
        tol = max(SCAN_TOL_M[1], SCAN_TOL_M[0] * (1 - it / 10))
        ok = dist < tol
        if ok.sum() < 15:
            return None
        a, b = scan[ok], target[j[ok]]
        ma, mb = a.mean(0), b.mean(0)
        h = (a - ma).T @ (b - mb)
        th = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
        c, s = math.cos(th), math.sin(th)
        x, y = mb - np.array([[c, -s], [s, c]]) @ ma
    p = scan_to_world(scan, (x, y, th))
    pairs = int((tree.query(p)[0] < SCAN_TOL_M[1]).sum())
    pinned = []
    for axis in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
        lost = [
            1
            - (tree.query(p + sign * SCAN_SHIFT_M * axis)[0] < SCAN_TOL_M[1]).sum() / max(pairs, 1)
            for sign in (1, -1)
        ]
        pinned.append(min(lost) >= pin)
    return (float(x), float(y), float(th)), pairs, pairs / len(scan), pinned
