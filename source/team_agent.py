"""The other team's approach, live: visual pose-graph SLAM to get to the target, keypoint
odometry against the last best-matched image, and low-level algorithms to orient at the end.

    uv run source/team_agent.py --local 3 --data data/tick-21-3
    uv run source/challenge_run.py --agent team_agent:TeamAgent --challenge <id>

The map (nav/visual_slam.py) holds every exploration photo's pose (keypoint SLAM: SIFT, VLAD,
RANSAC, a pose graph) and the goal pose. Each step:

  where am I    the pose predicted from the move just made (ticks; the turn from the images'
                rotation fit; a drive that one rotation explains, or that the floor keypoints
                say went much less far, was stopped by a wall), then measured and blended in by
                how far each measurement is trusted (a Kalman gain per axis):
                  - the floor keypoints against exploration keyframes (the last best-matched
                    one and the VLAD-best nearby): a RANSAC rigid motion composed with the
                    keyframe's pose, its error growing with the distance to the keyframe;
                  - the wall bases in view (a scan) laid by ICP onto the ones the nearby
                    keyframes saw: a corridor's walls fix its cross direction, a corner both;
                  - near the goal, the four goal views: they measure the target itself.
                When nothing has held for a while: a global search (VLAD over every keyframe,
                then keypoints).
  orientation   the low-level one: the wall bases give the heading modulo 90 deg. Its change
                from the last frame measures a turn the ticks did not make (a drive that rubs a
                wall twists; an arc turns as far as it turns, which also calibrates the
                steering); the heading snaps to it when close, and when it is far the scan
                picks which of the four headings it allows fits the nearby walls.
  where to go   the trajectory: Dijkstra over the keyframes (along each drive, and across where
                drives pass close), straightened into the stretches that cost the fewest ticks
                while passing within a few cm of every keyframe they skip; each driven
                straight, with a turn on the spot at its corner, as the oracle drives
  at the end    low-level orientation: onto the goal, face its heading, then turn by what the
                front goal view's rotation fit still measures, and check in
"""

from __future__ import annotations

import functools
import heapq
import math
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from metric_agent import (
    BACKOFF_TICKS,
    GOAL_M,
    MAX_ARC,
    STILL_DIFF,
    TICK_DEG,
    TICK_M,
    TICK_RAD,
    MetricAgent,
    straight_move,
    turn_move,
    wrap,
)
from nav.data import load_photos, read_image, split_goal_photo
from nav.floor import floor_view
from nav.geometry import rotation_fit
from nav.homing import VIEW_TURN
from nav.matching import Matcher
from nav.metric_map import ARC_RAD, MetricMap, ticks_per_photo
from nav.place_recognition import make_recognizer
from nav.pose_graph import (
    KEY_EVERY,
    compose,
    fundamental_inliers,
    pose_graph_file,
    wall_heading,
    wrap90,
)
from nav.visual_slam import (
    CAM_H,
    GOAL_CAM_H,
    build_team_map,
    keypoint_motion,
    scan_match,
    scan_to_world,
    team_map_file,
    trusted_photos,
    wall_scan,
)
from scipy.spatial import cKDTree
from vis_nav_sdk import Action, Observation, run

NEAR_M = 0.6  # reference candidates: keyframes within this distance of the estimate...
NEAR_RAD = math.radians(75)  # ...and facing within this of our heading
CANDIDATES = 6  # ...the VLAD-best this many of them (and the last reference) are measured
FIX_BASE_M, FIX_SCALE = 0.006, 0.15  # a keyframe fix's error: this plus this x its distance
GOAL_BASE_M, GOAL_SCALE = 0.004, 0.08  # ...a goal view's (1-2 cm within 0.4 m, measured)
FIX_MAX_M = 0.45  # fixes from keyframes further than this are not used
STEP_SIGMA_M = 0.004  # the prediction's error per tick driven
TURN_SIGMA_M = 0.001  # ...per tick turned (the camera is not on the axis)
GATE_SIGMAS, GATE_FLOOR_M = 3.0, 0.03  # a fix this far beyond both uncertainties: doubt
GATE_RAD = math.radians(20)  # ...or this far off in heading
YAW_GAIN = 0.5  # a keyframe fix's heading counts this much (the wall heading holds it too)
LOST_AFTER = 8  # steps without a fix (or doubted ones) before a global search...
LOST_KEY_AFTER = 8  # ...or without a keypoint fix, whatever the wall scan says (it only refines
# the estimate near where we think we are: on 7334034f4eb3 it kept a wrong one for 4800 ticks)
DOUBT_AGREE_M = 0.05  # doubted fixes whose offsets from the prediction agree this closely...
DOUBT_STREAK = 2  # ...this many times in a row: the prediction is what is wrong (a collision)
DOUBT_CHECK_M = 0.15  # ...unless they move us further and the walls hold us where we are
SCAN_NEAR_M = 0.8  # the wall scan is matched against the keyframes' scans this close...
SCAN_KEYS = 10  # ...the nearest this many, of the nearest one's drive (drives disagree a little)
SCAN_SHARE, SCAN_PAIRS = 0.5, 30  # a scan match counts with this share and number of pairs
SCAN_SIGMA_PINNED, SCAN_SIGMA_FREE = 0.01, 0.06  # its error along a pinned / a free axis
SCAN_YAW_GAIN = 0.3  # its heading counts this much when both axes are pinned
SCAN_DOUBT_AGREE_M = 0.04  # doubted scans whose offsets on pinned axes agree this closely...
SCAN_DOUBT_STREAK = 3  # ...this many in a row, no keypoint fix among them: believe the walls
REORIENT_SHARE = 0.6  # a re-orientation needs its scan to match this well...
REORIENT_GAIN = 0.1  # ...and this much better than the believed heading's
REORIENT_CONFIRM = math.radians(60)  # a bigger one needs the views to agree (looks_like)...
REORIENT_LOOKS = 12  # ...this many SIFT matches on one fundamental matrix, and more than here
REORIENT_MOVE_M = 0.25  # ...and a reorientation whose wall fit moves us further is not one
FORCED_MAX = math.radians(75)  # a twist in doubt turns us at most this far from the heading
# before it, and only to a heading whose scan fits strictly better than the measured one (on the
# server such re-orientations turned us -166 and -103 deg on equal fits, 1.00 vs 1.00, and +105
# deg on a worse one, 0.75 vs 0.81: 7334034f4eb3 checked in 1 stretch from the goal 90 deg off)
CHECKIN_FIX_TICKS = 30  # check in only with a goal-view fix this recent...
CHECKIN_TRIES = 3  # ...unless this many looks around the goal found none...
CHECKIN_LOST = 30  # ...and only after this many steps without a keyframe fix (on
# 70594c50463a at the goal, 0.3 cm off, nothing matched for 8-18 steps; on 7334034f4eb3 the
# run that checked in 50 cm off had gone ~900)
LOOK_AROUND_TICKS = 26  # a look around: a quarter turn
REORIENT_TIE = 0.1  # headings whose scans match this close to the best are told apart by the views:
LOOK_NEAR_M, LOOK_FACING = 0.6, math.radians(40)  # keyframes this close, facing within this,
LOOK_KEYS = 4  # ...the nearest this many
TWIST_SURE = math.radians(12)  # an arc's walls this close to the prediction calibrate it
TWIST_TRUST = math.radians(30)  # a twist the walls measure smaller than this is believed outright;
# a bigger one may be a quarter turn the other way (on the testbed's runs the walls measured the
# true turn, modulo 90 deg, in 217 of 234 twists, the prediction in 13; it was the measured turn
# itself in all of those under 30 deg; wall contacts turn us, even 20-60 deg on one drive)
STRETCH_BAND_M = 0.15  # a stretch passes this close to the route keyframes it skips...
STRETCH_BACK_M = 0.04  # ...none of them this far back against its direction...
STRETCH_MAX_M = 2.5  # ...is at most this long...
CLEAR_M = 0.07  # ...and keeps this far from every wall base the route's keyframes saw (the
# robot: in the simulator it stops 6 cm short of a wall; at 3 cm stretches cut corners we hit)
WALL_SEEN_M = 0.8  # (wall bases seen this close: further ones are too rough)
WALL_NEAR_M = 0.3  # ...by the keyframes (of its part) this close to a route keyframe
STRETCH_BAND_MIN_M = 0.03  # each collision halves the band, down to this
STALLS_TIGHT, STALL_SPOT_M = 2, 0.3  # ...unless we stalled this often this close together
STRETCH_ALIGNED = math.radians(30)  # heading this close to a stretch's direction: drive it...
STRETCH_LOOK_M = 0.3  # ...steering for its line this far ahead...
STRETCH_ARC_TOL = math.radians(2.5)  # ...arcing when further off than this...
STRETCH_BURST = 8  # ...and driving at most this many ticks before looking again (a drive
# this short is checked for a wall that stopped it)
STRETCH_CENTRE_M = 0.03  # a stretch's end (a corner) counts as reached this close
BACK_MAX_M = 1.0  # a stretch this short may be driven backward when that saves turning...
BACK_COST = 1.15  # ...its ticks counted this much dearer (blind, steered by turns only)
BACK_TOL = math.radians(5)  # backward: turn on the spot when further off the line than this
ROUTE_OFF_M = 0.35  # further than this from the stretch we drive: re-plan
TURN_BLOCKED = 0.3  # a turn on the spot the frame saw less than this share of: blocked
RECOVERY = (  # stuck: these in turn, until a drive moves us again
    (Action.BACKWARD, 3),
    (Action.FORWARD, 2),
    (Action.LEFT, 9),
    (Action.BACKWARD, 3),
    (Action.RIGHT, 18),
    (Action.FORWARD, 2),
    (Action.LEFT, 9),
)
NO_PROGRESS_N = 4  # forward drives along one stretch that brought us less than...
NO_PROGRESS_M = 0.04  # ...this much nearer its end: stuck (a wall corner holding us)
BLIND_PX = 30  # fewer floor pixels than this in view: a wall point-blank ahead (blind)
BLIND_BACK_TICKS = 5  # blind and stuck: back off this far (the view needs floor to fix us)
BLIND_DRIVE_M = 0.1  # blind: a stretch that would drive on further than this means we are lost
ROUTE_JUMP_M = 0.5  # consecutive keyframes further apart than this are not joined
LINK_M = 0.12  # keyframes of different drives (or far apart on one) this close are joined...
LINK_COST = 0.05  # ...at this extra cost (metres)
SEEN_LINK_M = (0.2, 1.2)  # keyframes this far apart are joined straight across floor the
# wall scans saw (rays to the wall bases they saw run over free floor)...
SEEN_CLEAR_M = 0.045  # ...passing this clear of every wall base any keyframe saw (on the
# testbed's 1-tick maps 2% of such links cross a wall; at 0.08, 0.2%: but then 7334034f4eb3's
# top corridor, where its drives turned back 50 cm apart, stays unlinked and its plan 1114 ticks)
SEEN_END_M = 0.1  # ...bar this far from either end (where a keyframe stood: the wall is wrong)
SEEN_CELL_M = 0.04  # the seen-floor grid's cells
SEEN_STOP_M = 0.06  # a ray's floor ends this short of its wall base
SEEN_REP_M = 0.15  # one keyframe per square this size is linked
SEEN_COST = 0.1  # extra cost (metres) of a link no drive took
SEEN_DROP_M = 0.15  # a collision this close to a link of our route: the link goes
SEEN_PARTS_R = 0.8  # a link between two parts: their walls within this of its middle...
SEEN_PARTS_M, SEEN_PARTS_DEG = 0.05, 3.0  # ...laid onto each other (ICP) move this little at most
# (on 7334034f4eb3 the top corridor's link joined parts 11 cm apart there: we backed into a wall)
GOAL_KEY_M = 0.3  # the route ends at a keyframe this close to the goal
FINAL_M = 0.3  # this close to the goal: onto it directly
GOAL_TURN_TICKS = 12  # the goal heading in turns of at most this many ticks, each measured
# (on tick-21-11 one of 38 ticks, unmeasured, came out 23 deg short: 0 points)
FACE_GOAL_DEG = 4.0  # at the goal: turn when further off its heading than this (a tick is
# 3.44 deg: at 2.2 the heading dithered +3.9 / -3.0 on 70594c50463a; 10 deg still scores full)
ARC_SAMPLES = 15  # the arc turn per tick: the median of this many latest measured arcs
ARC_RAD_RANGE = (math.radians(0.8), math.radians(5.0))  # ...kept within this
GLOBAL_TOP = 12  # the global search measures the VLAD-best this many keyframes
GLOBAL_MIN = 10  # ...and believes one this many floor keypoints agree with
RELOC_CHECK_M = 0.5  # ...outright, unless it moves us further than this: then the walls
RELOC_SHARE, RELOC_AGREE_M = 0.6, 0.15  # must agree there (this share, ICP moving this little)
# and not where we believe we are, before this many steps without a keypoint fix (on
# 70594c50463a, 8 steps without one while the wall scans held us, an 11-inlier fix moved us 3.9 m
# and we backed into a corner for 2000 steps)
RELOC_HERE_STEPS = 40
GOAL_REF_M = 0.5  # within this of the goal, the goal views are the reference when they match
FACE_TOL_DEG = 1.5  # the final orientation: turn when the goal view says we are further off
FINAL_TURNS = 3  # ...at most this many times
WALL_SNAP = math.radians(15)  # the wall heading holds ours when this close (modulo 90 deg)
TWIST_RAD = math.radians(3)  # a wall heading change this far from the prediction: a twist
TWIST_MAX = math.radians(40)  # ...measured only for changes smaller than this
TWIST_PRED_MAX = math.radians(30)  # ...and only when the move itself turned less than this
BLOCKED_SHARE = 0.6  # a drive whose frame one rotation explains this share of: blocked...
BLOCKED_MATCHES = 20  # ...with this many matches...
BLOCKED_MIN_M = 0.05  # ...when it should have moved this far (measured: 99% of still pairs, 0%
# of drives over 6 cm)
SHORT_SHARE = 0.5  # a drive the floor keypoints say went less than this share of its ticks


class TeamAgent(MetricAgent):
    def __init__(self, data_dir: Path) -> None:
        path = team_map_file(data_dir)
        if path.exists():
            self.map = MetricMap.load(path)
        else:
            self.map = build_team_map(data_dir)
            self.map.save(path)
        self.goal = self.map.goal
        self.goal_cell = self.map.goal_cell
        self.matcher = Matcher()
        photos = load_photos(data_dir)
        # the pose graph's keyframes (and their VLAD fingerprints, cached by the map build);
        # drives that recorded a photo every few ticks: every photo, so that keyframes stand
        # as close as one tick a photo's do (every KEY_EVERY-th of those drives' photos stood
        # up to 75 cm apart: past ROUTE_JUMP_M, so the drives fell apart and no route was found)
        every = KEY_EVERY if ticks_per_photo(photos) == 1 else 1
        self.one_tick = ticks_per_photo(photos) == 1
        # parts of drives past a blind step the map's other photos do not vouch for are left
        # out (nav/visual_slam.trusted_photos); parts are routed as drives of their own
        part, trusted = trusted_photos(data_dir, self.map.poses)
        keys = []
        for r in sorted({p.route for p in photos}):
            drive = [p for p in photos if p.route == r]
            keys += [
                p.index
                for k, p in enumerate(drive)
                if (k % every == 0 or k == len(drive) - 1) and trusted[p.index]
            ]
        self.key_photos = [photos[i] for i in keys]
        self.key_pose = self.map.poses[keys]
        self.recognizer = make_recognizer("vlad", pose_graph_file(data_dir).parent / "pg_vlad")
        self.fingerprints = self.recognizer.fit(self.key_photos)
        self.key_feat = functools.lru_cache(maxsize=3000)(
            lambda k: self.matcher.features(read_image(self.key_photos[k]))
        )
        self.key_route = part[keys]
        self.key_scan = functools.lru_cache(maxsize=None)(
            lambda k: scan_to_world(
                wall_scan(floor_view(read_image(self.key_photos[k]))), tuple(self.key_pose[k])
            )
        )
        self.goal_views = [self.matcher.features(v) for v in split_goal_photo(data_dir)]
        self.goal_feat = self.goal_views[0]
        self.build_graph()
        self._reset()

    def _reset(self) -> None:
        super()._reset()
        self.ref = None
        self.ref_n = 0
        self.var = np.full(2, 0.002**2)  # the position's variance along x and y (m^2)
        self.scan_fixes = 0
        self.since_fix = 0
        self.since_key = 0  # steps without a keypoint fix
        self.goal_fix_step = None  # the step of the last goal-view fix
        self.checkin_tries = 0
        self.doubted = 0
        self.fixes = 0
        self.relocs = 0
        self.twists = 0
        self.final_turns = 0
        self.goal_fixes = 0
        self.loose = False
        self.last_wall = None  # (wall heading, our heading) of the last frame that had one
        self.arc_turns: list = []  # measured turn per arc tick (radians), latest last
        self.arc_rad = ARC_RAD
        self.reorients = 0
        self.last_doubt = None  # the last doubted fix's offset from the prediction
        self.doubt_streak = 0
        self.scan_doubt = None  # the last doubted scan's offset on its pinned axes
        self.scan_streak = 0
        self.route: list | None = None
        self.stretch: list = []  # the route as (start, end) stretches
        self.stretch_i = 0
        self.collisions = 0
        self.stalls, self.stall_at = 0, None  # no-progress events at one spot
        self.progress: list = []  # (stretch, metres left) at each forward drive, latest last
        self.recover_i = 0  # the next recovery (RECOVERY) when stuck
        self.finishing = False

    # -- where am I

    def track(self, obs: Observation) -> None:
        cv2.setNumThreads(1)
        image16 = obs.image.astype(np.int16)
        self.track_note = ""
        feat = self.matcher.features(obs.image)
        was_blind = self.blind()
        self.view = floor_view(obs.image)  # the controller's low-level wall check
        heading = wall_heading(self.view)
        doubt_heading = False
        twist_from = self.pose[2]
        if self.last_step is not None and self.last_move:
            action, _ = self.last_move
            ticks = obs.step - self.last_step
            drives = bool(action & (Action.FORWARD | Action.BACKWARD))
            turns = bool(action & (Action.LEFT | Action.RIGHT))
            # backing away from a wall we faced point-blank: the ticks moved us (rammed walls
            # in the simulator: 120 of 120 backed off 9 cm in 3 ticks), though the frame, all
            # wall close up, barely changes and a turn explains it
            backing = was_blind and drives and not turns and bool(action & Action.BACKWARD)
            moved = True
            turn_blocked = False
            doubt_heading = False
            if drives and ticks > 0 and not backing:
                change = float(np.mean(np.abs(image16 - self.last_image)))
                if change < STILL_DIFF:
                    moved = False
                    self.track_note = f"no move (change {change:.1f})"
            pred = self.predict(self.pose, action, ticks, moved, self.arc_rad)
            if ticks > 0 and self.last_feat is not None and (turns or (drives and ticks <= 8)):
                pa, pb = self.matcher.match(self.last_feat, feat)
                expect = math.degrees(wrap(pred[2] - self.pose[2]))
                if len(pa) >= 12 and abs(expect) < 100:
                    turn, explained = rotation_fit(pa, pb)
                    planned = math.hypot(pred[0] - self.pose[0], pred[1] - self.pose[1])
                    if (
                        drives
                        and moved
                        and not backing
                        and planned >= BLOCKED_MIN_M
                        and len(pa) >= BLOCKED_MATCHES
                        and explained >= BLOCKED_SHARE * len(pa)
                    ):
                        # one rotation explains the frame: the drive turned us but did not
                        # move us (a wall in the way); a real drive's parallax breaks the fit
                        moved = False
                        pred = self.predict(self.pose, action, ticks, False, self.arc_rad)
                        self.track_note += f" blocked (a turn explains {explained}/{len(pa)})"
                    trust = explained >= 12 and (not drives or explained >= 0.4 * len(pa))
                    if trust and abs(turn - expect) < 60:
                        pred = (pred[0], pred[1], self.pose[2] + math.radians(turn))
                        if drives and turns and moved and ticks >= 2 and turn * expect > 0:
                            self.learn_arc(abs(math.radians(turn)) / ticks)
                    if turns and not drives and trust and abs(turn) < TURN_BLOCKED * abs(expect):
                        # a turn on the spot the frame did not see: a wall holds us
                        turn_blocked = True
                        self.track_note += f" turn blocked ({turn:+.1f} of {expect:+.1f} deg)"
            if drives and moved and not was_blind and self.last_feat is not None:
                # keypoint odometry: the floor keypoints' motion since the last frame; a drive
                # stopped partway by a wall moves much less than its ticks say
                rel, n = keypoint_motion(self.matcher, self.last_feat, feat)
                planned = math.hypot(pred[0] - self.pose[0], pred[1] - self.pose[1])
                if rel is not None and planned > 0.03:
                    measured = math.hypot(rel[0], rel[1])
                    if measured < SHORT_SHARE * planned:
                        k = measured / planned
                        self.track_note += (
                            f" short drive {100 * measured:.0f}/{100 * planned:.0f} cm"
                        )
                        pred = (
                            self.pose[0] + k * (pred[0] - self.pose[0]),
                            self.pose[1] + k * (pred[1] - self.pose[1]),
                            pred[2],
                        )
            if drives and ticks > 0:
                self.stuck = 0 if moved else self.stuck + 1
                if moved and ticks >= 2:
                    self.recover_i = 0
            elif turns and ticks > 0:
                self.stuck = self.stuck + 1 if turn_blocked else 0
            # low-level orientation: the wall heading's change since the last frame
            if heading is not None and self.last_wall is not None and drives:
                h0, yaw0 = self.last_wall
                if yaw0 == self.pose[2]:  # the last frame's wall heading was ours then
                    measured = float(wrap90(heading - h0))
                    predicted = float(wrap(pred[2] - self.pose[2]))
                    gap = abs(measured - predicted)
                    if (
                        turns
                        and moved
                        and ticks >= 2
                        and measured * predicted > 0
                        and abs(measured) < TWIST_MAX
                        and gap <= TWIST_SURE
                    ):
                        # an arc: the walls measure how far it turned, which calibrates
                        # the steering
                        self.learn_arc(abs(measured) / ticks)
                    if (
                        abs(predicted) < TWIST_PRED_MAX
                        and abs(measured) < TWIST_MAX
                        and gap > TWIST_RAD
                    ):
                        self.twists += 1
                        self.track_note += (
                            f" twist {math.degrees(measured):+.0f} vs "
                            f"{math.degrees(predicted):+.0f} deg"
                        )
                        moved_m = math.hypot(pred[0] - self.pose[0], pred[1] - self.pose[1])
                        self.var += (0.5 * moved_m) ** 2  # a twist: the distance is in doubt
                        # the walls measured the turn (a wall contact twisted us); the
                        # wall heading repeats every 90 deg: a big twist may be a quarter
                        # turn the other way, which the scan and the views decide
                        pred = (pred[0], pred[1], self.pose[2] + measured)
                        doubt_heading = gap > TWIST_SURE and abs(measured) > TWIST_TRUST
            driven = ticks if drives and moved else 0
            turned = ticks if turns else 0
            self.var += (STEP_SIGMA_M * driven) ** 2 + (TURN_SIGMA_M * turned) ** 2
            self.pose = pred
        if heading is not None:
            off = float(wrap90(self.pose[2] - heading))
            if doubt_heading:
                self.reorient(heading, feat, force=True, around=twist_from)
            elif abs(off) < WALL_SNAP:
                self.pose = (self.pose[0], self.pose[1], self.pose[2] - off)
            else:
                self.reorient(heading, feat)
        self.localize(obs, feat)
        self.scan_fix()
        self.last_wall = None if heading is None else (heading, self.pose[2])
        self.last_step = obs.step
        self.last_image = image16
        self.last_feat = feat

    def measure(self, k: int, feat):
        """Our pose from keyframe k (or -1 - v: goal view v, taken at the goal facing
        VIEW_TURN[v] left of the goal heading): (pose, inliers, sigma), sigma the fix's
        expected error (metres), growing with the distance to the keyframe."""
        if k < 0:
            v = -1 - k
            gx, gy, gyaw = self.goal
            rel, n = keypoint_motion(self.matcher, self.goal_views[v], feat, GOAL_CAM_H, CAM_H)
            if rel is None:
                return None, n, math.inf
            view_pose = (gx, gy, gyaw + math.radians(VIEW_TURN[v]))
            sigma = GOAL_BASE_M + GOAL_SCALE * math.hypot(rel[0], rel[1])
            return compose(view_pose, rel), n, sigma
        rel, n = keypoint_motion(self.matcher, self.key_feat(k), feat)
        if rel is None:
            return None, n, math.inf
        dist = math.hypot(rel[0], rel[1])
        if dist > FIX_MAX_M:
            return None, n, math.inf
        sigma = FIX_BASE_M + FIX_SCALE * dist
        return compose(tuple(self.key_pose[k]), rel), n, sigma

    def candidates(self, obs: Observation, radius: float, facing: bool, top: int) -> list[int]:
        x, y, yaw = self.pose
        d = np.hypot(self.key_pose[:, 0] - x, self.key_pose[:, 1] - y)
        ok = d < radius
        if facing:
            ok &= np.abs((self.key_pose[:, 2] - yaw + np.pi) % (2 * np.pi) - np.pi) < NEAR_RAD
        near = np.flatnonzero(ok)
        if not len(near):
            return []
        sim = self.fingerprints[near] @ self.recognizer.describe(obs.image)
        return [int(k) for k in near[np.argsort(-sim)[:top]]]

    def localize(self, obs: Observation, feat) -> None:
        x, y, yaw = self.pose
        self.since_key += 1  # accept() zeroes it
        fixes = []  # (sigma, -inliers, pose, reference)
        if math.hypot(self.goal[0] - x, self.goal[1] - y) < GOAL_REF_M:
            for v in range(len(self.goal_views)):
                pose, n, sigma = self.measure(-1 - v, feat)
                if pose is not None:
                    fixes.append((sigma, -n, pose, -1 - v))
        if not any(f[3] < 0 for f in fixes):
            refs = self.candidates(obs, NEAR_M, True, CANDIDATES)
            if self.ref is not None and self.ref >= 0 and self.ref not in refs:
                refs.append(self.ref)
            for k in refs:
                pose, n, sigma = self.measure(k, feat)
                if pose is not None:
                    fixes.append((sigma, -n, pose, k))
        lost = self.since_fix >= LOST_AFTER or self.since_key >= LOST_KEY_AFTER
        if lost:
            # a global search: VLAD over every keyframe, whatever our estimate
            self.relocs += 1
            for k in self.candidates(obs, math.inf, False, GLOBAL_TOP):
                pose, n, sigma = self.measure(k, feat)
                if pose is not None and n >= GLOBAL_MIN:
                    fixes.append((sigma, -n, pose, k))
        if not fixes:
            self.since_fix += 1
            self.track_note += " no keypoint fix"
            return
        fixes.sort(key=lambda f: (f[0], f[1]))
        for sigma, neg_n, pose, k in fixes:
            off = math.hypot(pose[0] - x, pose[1] - y)
            turn = abs(wrap(pose[2] - yaw))
            gate = GATE_SIGMAS * math.sqrt(float(self.var.max()) + sigma**2) + GATE_FLOOR_M
            if lost and -neg_n >= GLOBAL_MIN:
                # lost: believe the closest well-supported fix outright; a jump further than
                # RELOC_CHECK_M only when our wall scan lies on the walls there too (the maze
                # repeats its wall pictures: on 70594c50463a a 40-inlier fix moved us 3.8 m
                # and the walls disagreed for the next 300 steps)
                if off > RELOC_CHECK_M and not self.walls_agree(pose):
                    self.track_note += f" reloc {100 * off:.0f} cm: walls disagree"
                    continue
                if (
                    off > RELOC_CHECK_M
                    and self.since_key < RELOC_HERE_STEPS
                    and self.walls_agree(self.pose)
                ):
                    self.track_note += f" reloc {100 * off:.0f} cm: the walls hold us here"
                    continue
                self.track_note += f" RELOCALIZED {100 * off:.0f} cm {math.degrees(turn):.0f} deg"
                self.pose = (pose[0], pose[1], yaw + wrap(pose[2] - yaw))
                self.var = np.full(2, sigma**2)
                self.accept(k, -neg_n)
                self.route = None  # re-plan from where we are
                return
            if off <= gate and turn <= GATE_RAD:
                gain = self.var / (self.var + sigma**2)
                yaw_gain = 0.8 if k < 0 else YAW_GAIN
                self.pose = (
                    x + float(gain[0]) * (pose[0] - x),
                    y + float(gain[1]) * (pose[1] - y),
                    yaw + yaw_gain * wrap(pose[2] - yaw),
                )
                self.var = (1 - gain) * self.var
                self.last_doubt, self.doubt_streak = None, 0
                self.accept(k, -neg_n)
                if k < 0:
                    self.goal_fixes += 1
                    self.goal_fix_step = obs.step
                    self.track_note += f" goal view {-1 - k} fix ({-neg_n}, {100 * sigma:.1f} cm)"
                return
        self.doubted += 1
        self.since_fix += 1
        sigma, neg_n, pose, k = fixes[0]
        offset = np.array([pose[0] - x, pose[1] - y])
        if abs(wrap(pose[2] - yaw)) <= GATE_RAD:
            agree = (
                self.last_doubt is not None
                and float(np.hypot(*(offset - self.last_doubt))) < DOUBT_AGREE_M
            )
            self.doubt_streak = self.doubt_streak + 1 if agree else 1
            self.last_doubt = offset
            if self.doubt_streak >= DOUBT_STREAK and self.walls_prefer(pose):
                # the fixes keep saying the same: our prediction drifted (a drive a wall
                # stopped or deflected unseen); believe them
                self.track_note += f" DOUBTS AGREE: moved {100 * float(np.hypot(*offset)):.0f} cm"
                self.pose = (pose[0], pose[1], yaw + YAW_GAIN * wrap(pose[2] - yaw))
                self.var = np.full(2, sigma**2 + 0.01**2)
                self.last_doubt, self.doubt_streak = None, 0
                self.accept(k, -neg_n)
                self.route = None
                return
        self.track_note += (
            f" doubt fix {100 * math.hypot(pose[0] - x, pose[1] - y):.0f} cm "
            f"{math.degrees(abs(wrap(pose[2] - yaw))):.0f} deg ({-neg_n})"
        )

    def walls_verdict(self, pose) -> bool | None:
        """Does this frame's wall scan lie on the map's walls at ``pose`` (ICP from it, not
        straying further than RELOC_AGREE_M)? None: too few wall points to tell."""
        scan = wall_scan(self.view)
        target = self.local_target(pose)
        if len(scan) < SCAN_PAIRS or target is None:
            return None
        found = scan_match(scan, cKDTree(target), target, pose)
        if found is None or found[1] < SCAN_PAIRS:
            return None
        fit, _, share, _ = found
        near = math.hypot(fit[0] - pose[0], fit[1] - pose[1]) < RELOC_AGREE_M
        return share >= RELOC_SHARE and near

    def walls_agree(self, pose) -> bool:
        return self.walls_verdict(pose) is True

    def walls_prefer(self, pose) -> bool:
        """May agreeing doubted fixes move us to ``pose``? Not when it is far and the walls
        hold us where we believe we are but not there (on eval 31x31 two doubted fixes moved
        us 29 cm off, into a corner we then backed into for 3000 steps)."""
        far = math.hypot(pose[0] - self.pose[0], pose[1] - self.pose[1])
        if far <= DOUBT_CHECK_M:
            return True
        if far > RELOC_CHECK_M:
            # as far as a relocalization: the walls must agree there (on 7334034f4eb3, wedged
            # against a wall the walls could not tell, two such fixes moved us 4.4 m)
            return self.walls_agree(pose)
        there, here = self.walls_verdict(pose), self.walls_verdict(self.pose)
        if there is False and here is True:
            self.track_note += " doubts agree but the walls keep us"
            return False
        return True

    def scan_fix(self) -> None:
        """The low-level position fix: this frame's wall bases laid onto the nearby keyframes'
        (ICP from the estimate), each world axis trusted as far as the walls pin it."""
        scan = wall_scan(self.view)
        if len(scan) < SCAN_PAIRS:
            return
        x, y, yaw = self.pose
        target = self.local_target()
        if target is None:
            return
        found = scan_match(scan, cKDTree(target), target, self.pose)
        if found is None:
            return
        pose, pairs, share, pinned = found
        if pairs < SCAN_PAIRS or share < SCAN_SHARE:
            return
        z = np.array(pose[:2])
        est = np.array([x, y])
        sig = np.array([SCAN_SIGMA_PINNED if p else SCAN_SIGMA_FREE for p in pinned])
        gate = GATE_SIGMAS * np.sqrt(self.var + sig**2) + GATE_FLOOR_M
        off = np.abs(z - est)
        if any(pin and o > g for pin, o, g in zip(pinned, off, gate, strict=True)):
            signed = np.where(pinned, z - est, 0.0)
            agree = (
                self.scan_doubt is not None
                and float(np.abs(signed - self.scan_doubt).max()) < SCAN_DOUBT_AGREE_M
            )
            self.scan_streak = self.scan_streak + 1 if agree else 1
            self.scan_doubt = signed
            if self.scan_streak >= SCAN_DOUBT_STREAK and self.since_key >= SCAN_DOUBT_STREAK:
                # the walls keep saying the same and no keypoints say otherwise: our position
                # is what is wrong (on eval 31x31 two agreeing doubted keypoint fixes moved us
                # 29 cm off, and the walls said so for 3000 steps while we pushed into a corner)
                new = np.where(pinned, z, est)
                self.pose = (float(new[0]), float(new[1]), yaw)
                self.var = np.where(pinned, sig**2 + 0.01**2, self.var)
                self.scan_doubt, self.scan_streak = None, 0
                self.track_note += (
                    f" SCAN DOUBTS AGREE: moved {100 * float(np.hypot(*signed)):.0f} cm"
                )
                return
            self.track_note += f" doubt scan {100 * off[0]:.0f},{100 * off[1]:.0f} cm"
            return
        self.scan_doubt, self.scan_streak = None, 0
        use = off <= gate  # a free axis that disagrees is left alone
        gain = np.where(use, self.var / (self.var + sig**2), 0.0)
        new = est + gain * (z - est)
        self.var = np.where(use, (1 - gain) * self.var, self.var)
        new_yaw = yaw
        if all(pinned) and abs(wrap(pose[2] - yaw)) < GATE_RAD:
            new_yaw = yaw + SCAN_YAW_GAIN * wrap(pose[2] - yaw)
        self.pose = (float(new[0]), float(new[1]), new_yaw)
        self.scan_fixes += 1
        self.since_fix = 0
        self.track_note += (
            f" scan {'xy' if all(pinned) else 'x' if pinned[0] else 'y' if pinned[1] else '-'}"
            f" ({pairs}, {share:.2f})"
        )

    def local_target(self, pose=None):
        """The wall bases the keyframes near our estimate (or ``pose``) saw, in the map's frame
        (the nearest SCAN_KEYS within SCAN_NEAR_M, of the nearest one's drive), or None."""
        x, y, _ = self.pose if pose is None else pose
        d = np.hypot(self.key_pose[:, 0] - x, self.key_pose[:, 1] - y)
        near = np.flatnonzero(d < SCAN_NEAR_M)
        if len(near) < 2:
            return None
        same = near[self.key_route[near] == self.key_route[near[np.argmin(d[near])]]]
        if len(same) >= 2:
            near = same
        near = near[np.argsort(d[near])[:SCAN_KEYS]]
        target = np.concatenate([self.key_scan(int(k)) for k in near])
        return target if len(target) >= SCAN_PAIRS else None

    def reorient(self, heading: float, feat, force: bool = False, around=None) -> None:
        """The walls say our heading is off by more than WALL_SNAP, or a big twist left it in
        doubt: they fix it modulo 90 deg, so of the four headings they allow, the one whose
        scan lays best onto the nearby keyframes' walls; where the walls fit several equally
        (a corridor fits its own reverse), the one the keyframes facing that way see as the
        same place (SIFT matches one fundamental matrix explains)."""
        scan = wall_scan(self.view)
        target = self.local_target()
        if len(scan) < SCAN_PAIRS or target is None:
            return
        tree = cKDTree(target)
        here = scan_match(scan, tree, target, self.pose)
        here_share = here[2] if here is not None and here[1] >= SCAN_PAIRS else 0.0
        found = []
        for k in range(4):
            guess = (self.pose[0], self.pose[1], heading + k * math.pi / 2)
            if force and abs(wrap(guess[2] - around)) > FORCED_MAX:
                continue
            match = scan_match(scan, tree, target, guess)
            if match is not None and match[1] >= SCAN_PAIRS:
                found.append(match)
        if not found:
            self.track_note += " walls unmatched"
            return
        top = max(f[2] for f in found)
        tied = [f for f in found if f[2] >= top - REORIENT_TIE]
        if len(tied) > 1:
            scored = [(self.looks_like(f[0], feat), f) for f in tied]
            looks, best = max(scored, key=lambda t: (t[0], t[1][2]))
            note = f", views {looks}"
        else:
            best, note = tied[0], ""
        better = best[2] > here_share if force else best[2] >= here_share + REORIENT_GAIN
        if best[2] < REORIENT_SHARE or not better:
            self.track_note += f" walls disagree ({here_share:.2f})"
            return
        pose = best[0]
        turn = wrap(pose[2] - self.pose[2])
        if abs(turn) < math.radians(1) and not force:
            return
        moved = math.hypot(pose[0] - self.pose[0], pose[1] - self.pose[1])
        if moved > REORIENT_MOVE_M:
            # the walls fit that heading only somewhere else: not a heading fix (on
            # 70594c50463a a +58 deg one moved us 66 cm, and we were lost from there)
            self.track_note += f" walls say {math.degrees(turn):+.0f} deg {100 * moved:.0f} cm away"
            return
        if abs(turn) > REORIENT_CONFIRM:
            # a corridor's walls fit its reverse, and a lost estimate fits wrong walls: a big
            # turn only when the keyframes that way see this frame (on 7334034f4eb3 an
            # unconfirmed +152 deg one put us 50 cm off, at the goal, and we checked in there)
            there = self.looks_like(pose, feat)
            here = self.looks_like(self.pose, feat)
            if there < REORIENT_LOOKS or there <= here:
                self.track_note += (
                    f" walls say {math.degrees(turn):+.0f} deg, views {there} vs {here}"
                )
                return
        self.track_note += (
            f" REORIENTED {math.degrees(turn):+.0f} deg ({best[2]:.2f} vs {here_share:.2f}{note})"
        )
        self.pose = (pose[0], pose[1], self.pose[2] + turn)
        self.var = self.var + SCAN_SIGMA_FREE**2
        self.reorients += 1
        self.route = None

    def looks_like(self, pose, feat) -> int:
        """How well the keyframes near ``pose`` and facing its way see this frame: the most
        SIFT matches one fundamental matrix explains."""
        d = np.hypot(self.key_pose[:, 0] - pose[0], self.key_pose[:, 1] - pose[1])
        facing = np.abs((self.key_pose[:, 2] - pose[2] + np.pi) % (2 * np.pi) - np.pi)
        near = np.flatnonzero((d < LOOK_NEAR_M) & (facing < LOOK_FACING))
        best = 0
        for k in near[np.argsort(d[near])[:LOOK_KEYS]]:
            pa, pb = self.matcher.match(self.key_feat(int(k)), feat)
            if len(pa) >= 8:
                best = max(best, fundamental_inliers(pa, pb))
        return best

    def learn_arc(self, per_tick: float) -> None:
        """An arc's measured turn per tick: the controller steers with their median."""
        self.arc_turns = (self.arc_turns + [per_tick])[-ARC_SAMPLES:]
        if len(self.arc_turns) >= 3:
            self.arc_rad = float(np.clip(np.median(self.arc_turns), *ARC_RAD_RANGE))

    def accept(self, k: int, n: int) -> None:
        self.ref, self.ref_n = k, n
        self.fixes += 1
        self.since_key = 0
        self.since_fix = 0
        self.doubted = 0
        self.share = n / 100.0

    # -- at the end: low-level orientation

    def decide(self, obs: Observation, depth: int = 0):
        """Follow the trajectory: Dijkstra over the keyframes (along each drive, and across
        where drives pass close) to the goal's, straightened into stretches (``stretches``)
        and driven one by one. Near the goal: onto it, face its heading, the goal view's last
        word, and check in."""
        x, y, yaw = self.pose
        gx, gy, gyaw = self.goal
        if self.stuck >= 2 or (self.stuck and self.blind()):
            # stuck, or a drive blocked with a wall point-blank ahead: back off (further from
            # a wall we cannot see the floor before: the view needs floor to fix our pose)
            self.stuck = 0
            self.collisions += 1  # straighten the route less from now on
            self.stalled()
            self.drop_seen()
            self.route = None
            # recoveries in turn: back off first, then whatever the walls leave us
            action, ticks = RECOVERY[self.recover_i % len(RECOVERY)]
            self.recover_i += 1
            if action == Action.BACKWARD and self.blind():
                ticks = BLIND_BACK_TICKS
            self.status = f"stuck: {action.name} {ticks} and re-planning"
            return (action, ticks)
        d_goal = math.hypot(gx - x, gy - y)
        if d_goal < FINAL_M or (self.finishing and d_goal < FINAL_M * 2):
            self.finishing = True
            return self.guard(self.last_metre())
        self.finishing = False
        self.mode = "route"
        if not self.on_route():
            self.replans += 1
            self.route = self.route_to_goal()
            if not self.route:
                self.stretch = []
                self.status = "no route over the keyframes: heading for the goal"
                return self.guard(self.drive_to((gx, gy)))
            points = np.vstack([self.key_pose[self.route, :2], [[gx, gy]]])
            # each collision: straighten less, down to a floor (on 7334034f4eb3 four collisions
            # from one false twist left 4 mm: 85 stretches, 802 ticks of corner turns)
            band = STRETCH_BAND_M * 0.5**self.collisions
            if self.stalls < STALLS_TIGHT:  # stalled at one spot again and again: no floor
                band = max(band, STRETCH_BAND_MIN_M)
            # ...and no backing along stretches (on eval 31x31, 25 deg off, a backward stretch
            # into a wall, the stuck recovery and the same stretch again looped 400 steps)
            back = BACK_MAX_M if self.stalls < STALLS_TIGHT else 0.0
            walls = self.route_walls(self.route)
            self.stretch, self.stretch_i = stretches(points, yaw, gyaw, walls, band, back), 0
            if any((min(a, b), max(a, b)) in self.seen for a, b in pairwise(self.route)):
                # the links no drive took shorten the route, not always its ticks (more turns
                # on eval 31x31): the cheaper of the two plans
                plain = self.route_to_goal(seen=False)
                if plain:
                    pts = np.vstack([self.key_pose[plain, :2], [[gx, gy]]])
                    other = stretches(pts, yaw, gyaw, self.route_walls(plain), band, back)
                    if plan_ticks(other, yaw, gyaw) < plan_ticks(self.stretch, yaw, gyaw):
                        self.route, self.stretch = plain, other
            self.progress = []
        return self.guard(self.stretch_move())

    def stretch_move(self):
        """Drive the route's stretches as the oracle would: straight along each one's line
        (arcing back onto it when off), and at a corner onto the corner along our travel,
        then a turn on the spot toward the next stretch's line."""
        x, y, yaw = self.pose
        here = np.array([x, y])
        while True:
            a, b, sense = self.stretch[self.stretch_i]
            length = float(np.hypot(*(b - a)))
            u = (b - a) / max(length, 1e-9)
            remaining = float(np.dot(b - here, u))
            if remaining > STRETCH_CENTRE_M or self.stretch_i == len(self.stretch) - 1:
                break
            self.stretch_i += 1
        back = sense < 0  # driven backward: our back leads
        facing = math.atan2(u[1], u[0]) + (math.pi if back else 0.0)
        s = float(np.dot(here - a, u))
        half = STRETCH_LOOK_M * 0.5
        ahead = min(max(s + STRETCH_LOOK_M, half), max(length, half))
        target = a + u * ahead
        bearing = math.atan2(target[1] - y, target[0] - x) + (math.pi if back else 0.0)
        err = wrap(bearing - yaw)
        left = len(self.stretch) - 1 - self.stretch_i
        if abs(wrap(facing - yaw)) > STRETCH_ALIGNED:
            if self.stretch_i > 0 and s < STRETCH_CENTRE_M:
                # a corner (the stretch not yet begun): onto it along our travel first; past
                # its start we turn for the line instead (on 7334034f4eb3, 30 cm off a
                # stretch's line, backing to its start and driving on again looped 3000 ticks)
                along = (a[0] - x) * math.cos(yaw) + (a[1] - y) * math.sin(yaw)
                if STRETCH_CENTRE_M < abs(along) < ROUTE_OFF_M:
                    self.status = f"onto the corner ({100 * along:+.1f} cm), {left} stretches left"
                    return straight_move(along)
            if abs(math.degrees(err)) > TICK_DEG * 0.6:
                self.status = f"corner: turning {math.degrees(err):+.1f} deg, {left} stretches left"
                return turn_move(math.degrees(err))
        if remaining < STRETCH_CENTRE_M:  # the last stretch's end, short of the goal
            self.status = "end of the route: heading for the goal"
            return self.drive_to(self.goal[:2])
        self.status = (
            f"stretch {self.stretch_i}{' backward' if back else ''}: {100 * remaining:.0f} cm to"
            f" go ({math.degrees(err):+.0f} deg), {left} stretches left"
        )
        ticks = max(1, min(STRETCH_BURST, round(remaining / TICK_M)))
        if back:
            if abs(err) > BACK_TOL and remaining > 0.06:
                return turn_move(math.degrees(err))
            return (Action.BACKWARD, ticks)
        self.progress = [p for p in self.progress if p[0] == self.stretch_i][-NO_PROGRESS_N:]
        self.progress.append((self.stretch_i, remaining))
        if len(self.progress) > NO_PROGRESS_N and self.progress[0][1] - remaining < NO_PROGRESS_M:
            # driving on and getting nowhere: a wall's corner holds us (our fixes put us
            # back each time); back off and straighten the route less
            self.progress = []
            self.collisions += 1
            self.stalled()
            self.drop_seen()
            self.route = None
            self.status = "no progress along the stretch: backing off and re-planning"
            return (Action.BACKWARD, BACKOFF_TICKS)
        if abs(err) > STRETCH_ARC_TOL and remaining > 0.08:
            arc = max(1, min(ticks, MAX_ARC, round(abs(err) / self.arc_rad)))
            return (Action.FORWARD | (Action.LEFT if err > 0 else Action.RIGHT), arc)
        return (Action.FORWARD, ticks)

    def stalled(self) -> None:
        """Count stalls at one spot (STALL_SPOT_M): repeated ones change how we re-plan."""
        x, y, _ = self.pose
        if (
            self.stall_at is not None
            and math.hypot(x - self.stall_at[0], y - self.stall_at[1]) < STALL_SPOT_M
        ):
            self.stalls += 1
        else:
            self.stalls, self.stall_at = 1, (x, y)

    def guard(self, move):
        """Blind (a wall point-blank ahead), a drive forward further than BLIND_DRIVE_M means
        our pose is wrong: back off instead, where the floor shows, and re-plan."""
        if isinstance(move, tuple) and self.blind():
            action, ticks = move
            if action & Action.FORWARD and ticks * TICK_M > BLIND_DRIVE_M:
                self.collisions += 1
                self.drop_seen()
                self.route = None
                self.status = "a wall point-blank ahead: backing off and re-planning"
                return (Action.BACKWARD, BLIND_BACK_TICKS)
        return move

    def blind(self) -> bool:
        """No floor in view: a wall stands closer ahead than the nearest floor the camera
        sees (16 cm)."""
        view = getattr(self, "view", None)
        return view is not None and len(view) < BLIND_PX

    def last_metre(self):
        x, y, yaw = self.pose
        gx, gy, gyaw = self.goal
        d = math.hypot(gx - x, gy - y)
        along = d * math.cos(wrap(math.atan2(gy - y, gx - x) - yaw))
        if d > GOAL_M and (abs(along) > GOAL_M or d > 0.07):
            self.mode = "goal: centre"
            self.status = f"onto the goal ({100 * d:.1f} cm off)"
            bearing = math.atan2(gy - y, gx - x)
            ahead = abs(wrap(bearing - yaw)) + abs(wrap(gyaw - bearing))
            behind = abs(wrap(bearing + math.pi - yaw)) + abs(wrap(gyaw - bearing - math.pi))
            if behind + math.radians(10) < ahead:
                # backing onto the goal leaves us facing (nearly) its heading
                err = wrap(bearing + math.pi - yaw)
                if abs(err) > math.radians(8) and d > 0.03:
                    return turn_move(math.degrees(err))
                return straight_move(-d * math.cos(err))
            return self.drive_to((gx, gy))
        self.mode = "goal: heading"
        err = math.degrees(wrap(gyaw - yaw))
        if abs(err) > FACE_GOAL_DEG:
            self.status = f"at the goal: turning {err:+.1f} deg to the goal heading"
            action, ticks = turn_move(err)
            return (action, min(ticks, GOAL_TURN_TICKS))
        seen = False  # the goal view, a turn away at most: we stand where it was taken
        if self.last_feat is not None:
            pa, pb = self.matcher.match(self.last_feat, self.goal_feat)
            if len(pa) >= 12:
                turn, explained = rotation_fit(pa, pb, horizontal_only=True)
                seen = explained >= 12 and abs(turn) < 20
                if seen and self.final_turns < FINAL_TURNS and abs(turn) > FACE_TOL_DEG:
                    self.final_turns += 1
                    self.status = f"goal view says turn {turn:+.1f} deg"
                    return turn_move(turn)
        recent = self.goal_fix_step is not None and (
            self.last_step - self.goal_fix_step <= CHECKIN_FIX_TICKS
        )
        # sure enough to check in: a goal view fix, or the goal view seen from here, or a
        # keyframe fix just now (on tick-21-11 at the goal only the goal view's turn matched)
        sure = recent or seen or self.since_key < CHECKIN_LOST
        if not sure and self.checkin_tries < CHECKIN_TRIES:
            # facing the goal heading at the goal, the goal views should match: they do not,
            # so we are not where we think; look around (the global search runs meanwhile)
            self.checkin_tries += 1
            self.since_key = max(self.since_key, LOST_KEY_AFTER)
            self.status = (
                f"at the goal but no goal view matches: looking around ({self.checkin_tries})"
            )
            return (Action.LEFT, LOOK_AROUND_TICKS)
        self.status = f"at the goal ({100 * d:.1f} cm, {err:+.1f} deg): checking in"
        return Action.CHECKIN

    # -- the keyframe graph

    def build_graph(self) -> None:
        n = len(self.key_pose)
        xy = self.key_pose[:, :2]
        self.graph = [[] for _ in range(n)]
        for a in range(n - 1):
            if self.key_route[a] == self.key_route[a + 1]:
                d = float(np.hypot(*(xy[a + 1] - xy[a])))
                if d < ROUTE_JUMP_M:
                    self.graph[a].append((a + 1, d))
                    self.graph[a + 1].append((a, d))
        for a, b in cKDTree(xy).query_pairs(LINK_M):
            if abs(a - b) > 1 or self.key_route[a] != self.key_route[b]:
                d = float(np.hypot(*(xy[b] - xy[a]))) + LINK_COST
                self.graph[a].append((b, d))
                self.graph[b].append((a, d))
        self.parts_cache: dict = {}
        self.seen = self.seen_links()
        for a, b in self.seen:
            d = float(np.hypot(*(xy[b] - xy[a]))) + LINK_COST + SEEN_COST
            self.graph[a].append((b, d))
            self.graph[b].append((a, d))
        self.key_tree = cKDTree(xy)

    def seen_links(self) -> set:
        """Keyframe pairs SEEN_LINK_M apart whose straight line runs over floor the keyframes'
        wall scans saw free and SEEN_CLEAR_M clear of every wall base they saw: where the
        exploration turned back short of where another drive turned (it never drove the floor
        between) the route may cross. Maps with a photo every few ticks: within one part only
        (their parts lie apart by more: 28% of such links crossed a wall on the testbed)."""
        xy = self.key_pose[:, :2]
        scans = [self.key_scan(k) for k in range(len(xy))]
        walls = np.vstack(scans)
        if not len(walls):
            return set()
        lo = np.minimum(xy.min(0), walls.min(0)) - 0.5
        hi = np.maximum(xy.max(0), walls.max(0)) + 0.5
        free = np.zeros(tuple(np.ceil((hi - lo) / SEEN_CELL_M).astype(int) + 1), bool)
        ts = np.arange(0.0, 1.6, 0.02)
        for k, scan in enumerate(scans):
            pts = scan[::2]
            if not len(pts):
                continue
            d = pts - xy[k]
            r = np.hypot(d[:, 0], d[:, 1])
            u = d / np.maximum(r, 1e-9)[:, None]
            ray = (xy[k] + u[:, None, :] * ts[None, :, None])[
                ts[None, :] < r[:, None] - SEEN_STOP_M
            ]
            c = np.floor((ray - lo) / SEEN_CELL_M).astype(int)
            free[c[:, 0], c[:, 1]] = True
        tree = cKDTree(walls)
        reps: dict = {}
        for k, c in enumerate(np.floor(xy / SEEN_REP_M).astype(int)):
            reps.setdefault((int(c[0]), int(c[1])), k)
        rep = np.array(sorted(reps.values()))
        links = set()
        for i, j in cKDTree(xy[rep]).query_pairs(SEEN_LINK_M[1]):
            a, b = sorted((int(rep[i]), int(rep[j])))
            if self.key_route[a] != self.key_route[b] and (
                not self.one_tick or not self.parts_agree(a, b)
            ):
                continue
            if any(e[0] == b for e in self.graph[a]):
                continue
            span = float(np.hypot(*(xy[b] - xy[a])))
            if span < SEEN_LINK_M[0]:
                continue
            s = np.linspace(0.0, span, max(2, int(span / 0.02) + 1))
            p = xy[a] + (xy[b] - xy[a]) * (s / span)[:, None]
            c = np.floor((p - lo) / SEEN_CELL_M).astype(int)
            if not free[c[:, 0], c[:, 1]].all():
                continue
            inner = p[(s > SEEN_END_M) & (s < span - SEEN_END_M)]
            if (
                len(inner)
                and np.isfinite(tree.query(inner, distance_upper_bound=SEEN_CLEAR_M)[0]).any()
            ):
                continue
            links.add((a, b))
        return links

    def parts_agree(self, a: int, b: int) -> bool:
        """Do keyframes a's and b's parts lie where each other's walls say, near the line
        a-b? (ICP of the walls b's part saw there onto a's: SEEN_PARTS_M, SEEN_PARTS_DEG;
        once per pair of parts and SEEN_PARTS_R square.)"""
        xy = self.key_pose[:, :2]
        mid = (xy[a] + xy[b]) / 2
        cell = tuple(np.floor(mid / SEEN_PARTS_R).astype(int))
        key = (int(self.key_route[a]), int(self.key_route[b]), *cell)
        if key in self.parts_cache:
            return self.parts_cache[key]
        centre = (np.array(cell) + 0.5) * SEEN_PARTS_R
        near = np.flatnonzero(np.hypot(*(xy - centre).T) < SEEN_PARTS_R)
        walls = []
        for part in key[:2]:
            keys = near[self.key_route[near] == part]
            pts = np.vstack([self.key_scan(int(k))[::3] for k in keys] or [np.zeros((0, 2))])
            pts = pts - centre
            pts = pts[np.hypot(*pts.T) < SEEN_PARTS_R + 0.3]
            # one point per 1 cm cell: thousands of repeats of the same wall slow ICP down
            walls.append(np.unique(np.round(pts, 2), axis=0) if len(pts) else pts)
        ok = False
        if min(len(w) for w in walls) >= 4 * SCAN_PAIRS:
            src = walls[1][:: max(1, len(walls[1]) // 400)]
            found = scan_match(src, cKDTree(walls[0]), walls[0], (0.0, 0.0, 0.0))
            if found is not None and found[2] >= SCAN_SHARE:
                fit = found[0]
                ok = (
                    math.hypot(fit[0], fit[1]) <= SEEN_PARTS_M
                    and abs(math.degrees(fit[2])) <= SEEN_PARTS_DEG
                )
        self.parts_cache[key] = ok
        return ok

    def drop_seen(self) -> None:
        """A collision: a link of our route no drive took, that we stand by, is not free."""
        here = np.array(self.pose[:2])
        route = self.route or []
        for a, b in zip(route[:-1], route[1:], strict=True):
            key = (min(a, b), max(a, b))
            if (
                key in self.seen
                and segment_distance(here, self.key_pose[a, :2], self.key_pose[b, :2]) < SEEN_DROP_M
            ):
                self.seen.discard(key)
                self.graph[a] = [e for e in self.graph[a] if e[0] != b]
                self.graph[b] = [e for e in self.graph[b] if e[0] != a]
                self.track_note += f" link {a}-{b} dropped"

    def route_to_goal(self, seen: bool = True) -> list[int]:
        x, y, _ = self.pose
        gx, gy, _ = self.goal
        d0, start = self.key_tree.query((x, y))
        ends = set(self.key_tree.query_ball_point((gx, gy), GOAL_KEY_M))
        if not ends:
            ends = {int(self.key_tree.query((gx, gy))[1])}
        dist = {int(start): float(d0)}
        prev: dict = {}
        heap = [(float(d0), int(start))]
        best, best_cost = None, math.inf
        while heap:
            c, a = heapq.heappop(heap)
            if c > dist.get(a, math.inf) or c >= best_cost:
                continue
            if a in ends:
                total = c + 1.5 * math.hypot(gx - self.key_pose[a, 0], gy - self.key_pose[a, 1])
                if total < best_cost:
                    best, best_cost = a, total
            for b, w in self.graph[a]:
                if not seen and (min(a, b), max(a, b)) in self.seen:
                    continue
                if c + w < dist.get(b, math.inf):
                    dist[b] = c + w
                    prev[b] = a
                    heapq.heappush(heap, (c + w, b))
        if best is None:
            return []
        route = [best]
        while route[-1] in prev:
            route.append(prev[route[-1]])
        return route[::-1]

    def route_walls(self, route: list[int]) -> np.ndarray:
        """The wall bases within WALL_SEEN_M of the keyframes the route's keyframes stand
        within WALL_NEAR_M of, of their own part (map frame): the route's own keyframes miss
        corners they drove past (on d86a8f47a756 a stretch cut a junction's corner 1 cm off
        walls other keyframes there saw, and we hit it in most runs)."""
        keys = set()
        tree = cKDTree(self.key_pose[:, :2])
        for k in route:
            near = tree.query_ball_point(self.key_pose[k, :2], WALL_NEAR_M)
            keys.update(j for j in near if self.key_route[j] == self.key_route[k])
        pts = []
        for k in sorted(keys):
            here = self.key_pose[k, :2]
            scan = self.key_scan(k)
            pts.append(scan[np.hypot(*(scan - here).T) < WALL_SEEN_M])
        return np.vstack(pts) if pts else np.zeros((0, 2))

    def on_route(self) -> bool:
        """Are we still near the stretch we drive (or the next)?"""
        if not self.stretch:
            return False
        here = np.array(self.pose[:2])
        near = self.stretch[self.stretch_i : self.stretch_i + 2]
        return min(segment_distance(here, a, b) for a, b, _ in near) <= ROUTE_OFF_M

    def debug(self) -> dict:
        out = super().debug()
        out.update(
            {
                "ref": self.ref,
                "ref_inliers": self.ref_n,
                "sigma_cm": [round(100 * math.sqrt(v), 1) for v in self.var],
                "scan_fixes": self.scan_fixes,
                "reorients": self.reorients,
                "arc_deg": round(math.degrees(self.arc_rad), 2),
                "fixes": self.fixes,
                "relocs": self.relocs,
                "since_key": self.since_key,
                "checkin_tries": self.checkin_tries,
                "twists": self.twists,
                "doubted": self.doubted,
                "goal_fixes": self.goal_fixes,
            }
        )
        return out


def stretches(
    points: np.ndarray,
    yaw: float,
    goal_yaw: float,
    walls: np.ndarray | None = None,
    band: float = STRETCH_BAND_M,
    back_max: float = BACK_MAX_M,
) -> list:
    """The route (keyframe positions, then the goal) as straight stretches, ``(start, end,
    sense)`` each (sense -1: driven backward), the next starting where one ends: the cheapest
    in ticks (forward ticks, the turns between stretches from our heading ``yaw``, and the
    last turn to ``goal_yaw``, as the oracle counts) of the polylines through route keyframes
    whose every stretch passes within ``band`` of the keyframes it skips (none doubling back)
    and CLEAR_M clear of the ``walls`` (wall base points). We drive straight where the
    exploration robot wove and turn where it turned; a short stretch is driven backward when
    that saves more turning than it costs."""
    n = len(points)
    tree = cKDTree(walls) if walls is not None and len(walls) else None

    def clear(a, b) -> bool:
        if tree is None:
            return True
        mid, half = (a + b) / 2, float(np.hypot(*(b - a))) / 2
        near = tree.query_ball_point(mid, half + CLEAR_M)
        if not near:
            return True
        w = walls[near]
        ab = b - a
        t = np.clip((w - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        return float(np.hypot(*(w - (a + t[:, None] * ab)).T).min()) >= CLEAR_M

    reach: list[list[int]] = [[] for _ in range(n)]
    for i in range(n - 1):
        reach[i].append(i + 1)
        for k in range(i + 2, n):
            ab = points[k] - points[i]
            span = float(np.hypot(*ab))
            if span > STRETCH_MAX_M:
                break
            if span < 1e-6:
                continue
            u = ab / span
            rel = points[i + 1 : k] - points[i]
            side = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
            along = rel @ u
            if (
                side.max() <= band
                and along.min() >= -STRETCH_BACK_M
                and along.max() <= span + STRETCH_BACK_M
                and clear(points[i], points[k])
            ):
                reach[i].append(k)

    def facing(i, k, sense):
        d = points[k] - points[i]
        return math.atan2(d[1], d[0]) + (0.0 if sense > 0 else math.pi)

    def ticks(i, k, sense, before):
        span = float(np.hypot(*(points[k] - points[i])))
        if sense < 0 and span > back_max:
            return math.inf
        turn = abs(wrap(facing(i, k, sense) - before)) / TICK_RAD
        drive = span / TICK_M * (1.0 if sense > 0 else BACK_COST)
        last = abs(wrap(goal_yaw - facing(i, k, sense))) / TICK_RAD if k == n - 1 else 0.0
        return drive + turn + last

    best: dict = {}
    prev: dict = {}
    heap = []
    for k in reach[0]:
        for sense in (1, -1):
            c = ticks(0, k, sense, yaw)
            if c < math.inf:
                best[(0, k, sense)] = c
                heap.append((c, 0, k, sense))
    heapq.heapify(heap)
    last = None
    while heap:
        c, i, k, sense = heapq.heappop(heap)
        if c > best.get((i, k, sense), math.inf):
            continue
        if k == n - 1:
            last = (i, k, sense)
            break
        h = facing(i, k, sense)
        for m in reach[k]:
            for s2 in (1, -1):
                c2 = c + ticks(k, m, s2, h)
                if c2 < best.get((k, m, s2), math.inf):
                    best[(k, m, s2)], prev[(k, m, s2)] = c2, (i, k, sense)
                    heapq.heappush(heap, (c2, k, m, s2))
    out = []
    while last is not None:
        i, k, sense = last
        if np.hypot(*(points[k] - points[i])) > 1e-3:
            out.append((points[i].astype(float), points[k].astype(float), sense))
        last = prev.get(last)
    return out[::-1] or [(points[0].astype(float), points[-1].astype(float), 1)]


def plan_ticks(stretch: list, yaw: float, goal_yaw: float) -> float:
    """Stretches' ticks as the oracle counts them: forward, the turns between, the last turn."""
    ticks, heading = 0.0, yaw
    for a, b, sense in stretch:
        facing = math.atan2(b[1] - a[1], b[0] - a[0]) + (0.0 if sense > 0 else math.pi)
        ticks += abs(wrap(facing - heading)) / TICK_RAD
        ticks += float(np.hypot(*(b - a))) / TICK_M * (1.0 if sense > 0 else BACK_COST)
        heading = facing
    return ticks + abs(wrap(goal_yaw - heading)) / TICK_RAD


def segment_distance(p, a, b) -> float:
    """The distance from point p to the segment a-b."""
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / max(float(np.dot(ab, ab)), 1e-9), 0.0, 1.0))
    return float(np.hypot(*(p - (a + t * ab))))


if __name__ == "__main__":
    import cli

    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data folder")
    args = parser.parse_args()
    agent = TeamAgent(cli.exploration_data(args, args.data))
    run(agent, cli.challenge(args), **cli.run_options(args))
