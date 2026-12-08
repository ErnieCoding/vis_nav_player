"""Approach 5: drive on the pose-graph map, localized by a particle filter (Monte Carlo
localization).

The map (nav/pose_graph.py) is a pose graph solved offline into an occupancy grid with the
goal's pose. Live, the robot's pose is a cloud of PARTICLES guesses, each a full (x, y, yaw):

  predict   every particle moves by the ticks that ran, each with its own noise (so the
            cloud spreads by what odometry cannot know); the turn comes from the images when
            they measure it (a rotation fit), since a wall collision twists the robot. An arc
            tick (FORWARD|LEFT) turns anywhere in ARC_TURN_DEG: the cloud covers that range
  update    each particle is weighted by how well the frame's floor (1 m checkerboard) and
            wall bases (0.2 m grid) agree with it, and by the map: a particle standing on a
            wall panel is impossible
  mixture   (Mixture MCL, Thrun et al. 2001) a share DUAL of the particles is drawn from the
            frame itself: the best-fitting pose near the estimate, weighted by how plausible
            the motion makes it, so the cloud cannot drift away from what the camera sees
  resample  when few particles carry the weight, draw a new cloud from the weights

The estimate is the mean of the cloud's densest cluster (a mean across two modes would sit
between them). When the frame no longer fits it (a collision spun the robot more than
measured), the pose is searched over every heading and, if that explains the frame much better,
the cloud is re-drawn around it (sensor resetting, Lenser and Veloso 2000). Planning and
driving are the metric controller's (metric_agent.MetricAgent).
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from metric_agent import STILL_DIFF, WIDE_GAIN, MetricAgent, wrap
from nav.floor import FloorView, agreement, fit_shares, floor_view, refine
from nav.geometry import rotation_fit
from nav.matching import Matcher
from nav.metric_map import CELL, SPAWN, MetricMap
from nav.pose_graph import build_pose_graph_map, pose_graph_file
from vis_nav_sdk import Action, Observation, run

PARTICLES = 300
KAPPA = 60.0  # likelihood: exp(KAPPA * share of the floor that agrees), relative to the best
PIXELS = 900  # floor pixels used to weigh the particles (a fixed random sample)
TICK_M = 0.0301
TICK_RAD = 0.06
ARC_TURN_DEG = (1.2, 3.8)  # one arc tick (FORWARD|LEFT) turns somewhere in here
ARC_STEP_M = (0.026, 0.031)  # ...and moves this far
SIGMA_STEP = 0.07  # a tick's length varies by this share (3.01 +- 0.2 cm measured)
SIGMA_TURN = 0.05  # a turning tick's angle varies by this share
SIGMA_MEASURED = math.radians(0.3)  # a pure turn measured by the images
SIGMA_MEASURED_DRIVE = math.radians(
    1.2
)  # a drive's or an arc's measured turn (blurred by the move)
JITTER_M, JITTER_RAD = 0.003, math.radians(0.25)  # added to resampled particles
PANEL_M = 0.05  # a particle this close to a wall cell's centre stands on its panel
ON_WALL = 1e-3  # ...and keeps this much of its weight
DUAL = 0.1  # mixture MCL: this share of the cloud is drawn from the frame each step
DUAL_SPREAD = (0.003, math.radians(0.3))
PRIOR_FLOOR = (0.02, math.radians(2.5))  # the motion prior is never tighter than this
CLUSTER_M, CLUSTER_RAD = 0.05, math.radians(6)  # the estimate's cluster
RESET_SPREAD = (0.008, math.radians(0.8))
RESET_GAIN = 0.1  # a heading search must explain the frame this much better to reset


class PoseGraphAgent(MetricAgent):
    def __init__(self, data_dir: Path) -> None:
        path = pose_graph_file(data_dir)
        if path.exists():
            self.map = MetricMap.load(path)
        else:
            self.map = build_pose_graph_map(data_dir)
            self.map.save(path)
        self.goal = self.map.goal
        self.goal_cell = self.map.goal_cell
        self.matcher = Matcher()
        self.walls = set(self.map.walls)
        self.rng = np.random.default_rng(0)
        self._reset()

    def _reset(self) -> None:
        super()._reset()
        self.particles = np.tile(np.array(SPAWN, float), (PARTICLES, 1))
        self.particles[:, :2] += self.rng.normal(0, 0.003, (PARTICLES, 2))
        self.particles[:, 2] += self.rng.normal(0, math.radians(0.3), PARTICLES)
        self.weights = np.full(PARTICLES, 1.0 / PARTICLES)
        self.ess = float(PARTICLES)
        self.resets = 0
        self.dual_won = 0

    # -- where am I: Monte Carlo localization

    def track(self, obs: Observation) -> None:
        cv2.setNumThreads(1)
        image16 = obs.image.astype(np.int16)
        feat = None
        self.track_note = ""
        xy, yaw_deg, wide = 0.02, 1.5, False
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
            measured = None
            if ticks > 0 and (turns or (drives and ticks <= 8)):
                feat = self.matcher.features(obs.image)
                if self.last_feat is None:
                    self.last_feat = self.matcher.features(self.last_image.astype(np.uint8))
                pa, pb = self.matcher.match(self.last_feat, feat)
                lo, hi = self.turn_range(action, ticks)
                if len(pa) >= 12 and max(abs(lo), abs(hi)) < math.radians(100):
                    turn, explained = rotation_fit(pa, pb)
                    trust = explained >= 12 and (not drives or explained >= 0.4 * len(pa))
                    t = math.radians(turn)
                    if trust and lo - math.radians(60) < t < hi + math.radians(60):
                        measured = t
                        if not lo - math.radians(2) <= t <= hi + math.radians(2):
                            self.track_note += f" image turn {turn:+.1f}"
                            wide = drives
            if ticks > 0:
                self.move_particles(action, ticks, moved, measured, drives)
            if drives:
                xy, yaw_deg = 0.015 + 0.003 * ticks, 1.5 + 0.05 * ticks
                wide = wide or not moved or bool(turns)
            if turns and not drives:
                xy, yaw_deg = 0.015, 1.5 + 0.04 * ticks
        view = floor_view(obs.image)
        self.view = view
        if len(view) >= 20:
            sample = self.sample(view)
            self.weigh(sample)
            self.estimate()
            self.dual(view, sample, xy, yaw_deg, wide or self.drove())
            self.estimate()
        self.shares = fit_shares(self.pose, view)
        if self.lost() and len(view) >= 20:
            self.recover(view)
        if self.ess < len(self.weights) / 2:
            self.resample()
        self.share = float(agreement(np.array([self.pose]), view)[0]) / max(1, len(view))
        self.last_step = obs.step
        self.last_image = image16
        self.last_feat = feat

    def drove(self) -> bool:
        return self.last_move is not None and bool(
            self.last_move[0] & (Action.FORWARD | Action.BACKWARD)
        )

    @staticmethod
    def turn_range(action: Action, ticks: int) -> tuple[float, float]:
        """The least and most the action can turn (radians, + = left)."""
        fwd = bool(action & Action.FORWARD) - bool(action & Action.BACKWARD)
        turn = bool(action & Action.LEFT) - bool(action & Action.RIGHT)
        if fwd and turn:
            a, b = (ticks * math.radians(d) * turn * fwd for d in ARC_TURN_DEG)
            return min(a, b), max(a, b)
        t = ticks * TICK_RAD * turn
        return t, t

    def sample(self, view: FloorView) -> FloorView:
        if len(view) <= PIXELS:
            return view
        keep = np.random.default_rng(len(view)).choice(len(view), PIXELS, replace=False)
        return FloorView(view.x[keep], view.z[keep], view.blue[keep], view.wall_x, view.wall_z)

    def move_particles(
        self, action: Action, ticks: int, moved: bool, measured, drives: bool
    ) -> None:
        n = len(self.particles)
        fwd = bool(action & Action.FORWARD) - bool(action & Action.BACKWARD)
        turn = bool(action & Action.LEFT) - bool(action & Action.RIGHT)
        arc = bool(fwd and turn)
        if measured is not None:
            sigma = SIGMA_MEASURED_DRIVE if drives else SIGMA_MEASURED
            dyaw = measured + self.rng.normal(0, sigma, n)
        elif arc:
            lo, hi = self.turn_range(action, ticks)
            dyaw = self.rng.uniform(lo, hi, n)
        else:
            dyaw = ticks * TICK_RAD * turn * (1 + self.rng.normal(0, SIGMA_TURN, n))
            dyaw += self.rng.normal(0, math.radians(0.2) * math.sqrt(ticks), n)
        dist = np.zeros(n)
        if fwd and moved:
            if arc:
                dist = fwd * ticks * self.rng.uniform(*ARC_STEP_M, n)
            else:
                dist = (
                    fwd
                    * ticks
                    * TICK_M
                    * (1 + self.rng.normal(0, SIGMA_STEP / math.sqrt(ticks), n))
                )
        p = self.particles
        mid = p[:, 2] + dyaw / 2
        p[:, 0] += dist * np.cos(mid)
        p[:, 1] += dist * np.sin(mid)
        p[:, 2] += dyaw
        if fwd and moved:  # lateral slip: a drive near a wall slides a little
            p[:, :2] += self.rng.normal(0, 0.002 * math.sqrt(ticks), (n, 2))

    def loglik(self, poses: np.ndarray, sample: FloorView) -> np.ndarray:
        """Unnormalised log likelihood of each pose: the floor's agreement, and the map."""
        share = agreement(poses, sample) / len(sample)
        out = KAPPA * share
        cells = np.round(poses[:, :2] / CELL).astype(int)
        near = np.hypot(*(poses[:, :2] - cells * CELL).T) < PANEL_M
        for k in np.flatnonzero(near):
            if (int(cells[k, 0]), int(cells[k, 1])) in self.walls:
                out[k] += math.log(ON_WALL)
        return out

    def weigh(self, sample: FloorView) -> None:
        ll = self.loglik(self.particles, sample)
        self.ll = ll
        w = self.weights * np.exp(ll - ll.max())
        total = w.sum()
        self.weights = w / total if total > 0 else np.full(len(w), 1.0 / len(w))
        self.ess = float(1.0 / (self.weights**2).sum())

    def dual(
        self, view: FloorView, sample: FloorView, xy: float, yaw_deg: float, wide: bool
    ) -> None:
        """Mixture MCL: draw DUAL of the particles from the frame (the best-fitting pose near
        the estimate), each weighted by its likelihood times how plausible the cloud's motion
        makes it, in place of the least likely particles."""
        pose_s, share = refine(
            self.pose, view, xy=min(xy, 0.08), yaw_deg=min(yaw_deg, 8.0), steps=7
        )
        if wide:
            pose_w, share_w = refine(self.pose, view, xy=0.06, yaw_deg=12.0, steps=7, yaw_steps=13)
            if share_w > share + WIDE_GAIN:
                pose_s = pose_w
        m = max(1, int(DUAL * len(self.particles)))
        new = np.tile(np.array(pose_s, float), (m, 1))
        new[:, :2] += self.rng.normal(0, DUAL_SPREAD[0], (m, 2))
        new[:, 2] += self.rng.normal(0, DUAL_SPREAD[1], m)
        # the motion prior: a Gaussian of the cloud (never tighter than PRIOR_FLOOR)
        p, w = self.particles, self.weights
        mean = np.array(self.pose)
        d = p - mean
        d[:, 2] = (d[:, 2] + np.pi) % (2 * np.pi) - np.pi
        var = (w[:, None] * d**2).sum(0) + np.array(
            [PRIOR_FLOOR[0], PRIOR_FLOOR[0], PRIOR_FLOOR[1]]
        ) ** 2
        dn = new - mean
        dn[:, 2] = (dn[:, 2] + np.pi) % (2 * np.pi) - np.pi
        log_prior = -0.5 * (dn**2 / var).sum(1)
        ll_new = self.loglik(new, sample) + log_prior
        top = self.ll.max()
        w_new = np.exp(np.clip(ll_new - top, -700, 50)) * w.mean()
        worst = np.argsort(w)[:m]
        self.particles[worst] = new
        self.weights[worst] = w_new
        self.ll[worst] = ll_new
        total = self.weights.sum()
        self.weights /= total
        self.ess = float(1.0 / (self.weights**2).sum())
        if self.weights[worst].sum() > 0.5:
            self.dual_won += 1

    def resample(self) -> None:
        """Systematic resampling, then a little jitter so the cloud keeps some spread."""
        n = len(self.weights)
        positions = (self.rng.random() + np.arange(n)) / n
        idx = np.searchsorted(np.cumsum(self.weights), positions)
        idx = np.minimum(idx, n - 1)
        self.particles = self.particles[idx].copy()
        self.particles[:, :2] += self.rng.normal(0, JITTER_M, (n, 2))
        self.particles[:, 2] += self.rng.normal(0, JITTER_RAD, n)
        self.weights = np.full(n, 1.0 / n)
        self.ess = float(n)

    def estimate(self) -> None:
        """The weighted mean of the densest cluster: seeded at the particle with the most
        weight within CLUSTER of it, then two mean-shift steps."""
        p, w = self.particles, self.weights
        dxy = p[:, None, :2] - p[None, :, :2]
        dyaw = np.abs((p[:, None, 2] - p[None, :, 2] + np.pi) % (2 * np.pi) - np.pi)
        near = (np.hypot(dxy[..., 0], dxy[..., 1]) < CLUSTER_M) & (dyaw < CLUSTER_RAD)
        centre = p[int(np.argmax(near @ w))].copy()
        for _ in range(2):
            d = p - centre
            d[:, 2] = (d[:, 2] + np.pi) % (2 * np.pi) - np.pi
            inside = (np.hypot(d[:, 0], d[:, 1]) < CLUSTER_M) & (np.abs(d[:, 2]) < CLUSTER_RAD)
            wi = w * inside
            if wi.sum() <= 0:
                break
            centre = centre + (wi @ d) / wi.sum()
        # keep the heading continuous with the last estimate (the controller compares angles)
        yaw = self.pose[2] + wrap(centre[2] - self.pose[2])
        self.pose = (float(centre[0]), float(centre[1]), float(yaw))

    def recover(self, view) -> None:
        """Lost: search every heading around the estimate (the metric agent's recovery); if
        that explains the frame much better, re-draw the cloud around it (sensor resetting)."""
        before = self.shares
        old = self.pose
        super().recover(view)
        if self.pose is old:
            return
        n = len(self.particles)
        cloud = np.tile(np.array(self.pose, float), (n, 1))
        cloud[:, :2] += self.rng.normal(0, RESET_SPREAD[0], (n, 2))
        cloud[:, 2] += self.rng.normal(0, RESET_SPREAD[1], n)
        self.particles = cloud
        self.weights = np.full(n, 1.0 / n)
        self.ess = float(n)
        self.resets += 1
        self.track_note = self.track_note.replace(
            "RECOVERED", f"RESET({before[0]:.2f},{before[1]:.2f})"
        )

    def debug(self) -> dict:
        out = super().debug()
        spread = np.sqrt(
            self.weights @ ((self.particles[:, :2] - np.array(self.pose[:2])) ** 2).sum(1)
        )
        out.update(
            {
                "ess": round(self.ess, 1),
                "spread_cm": round(100 * float(spread), 1),
                "resets": self.resets,
                "dual_won": self.dual_won,
            }
        )
        return out


if __name__ == "__main__":
    import cli

    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data folder")
    args = parser.parse_args()
    agent = PoseGraphAgent(cli.exploration_data(args, args.data))
    run(agent, cli.challenge(args), **cli.run_options(args))
