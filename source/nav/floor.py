"""Where am I, to the centimetre: the floor is a checkerboard.

The floor texture (``floor.png`` in the texture pack) is a 2x2 blue/white checkerboard,
tiled so that each square is 1 m on a side with its edges on whole metres of the world's x
and y. Measured on rendered frames: 99.9% of floor pixels agree with that, for a camera
0.21 m above the floor. The maze's 0.2 m cells sit on the same grid (cell centres at
multiples of 0.2 m).

So the floor pixels of one frame pin down the camera's position modulo the pattern's 2 m
period, and its heading, sharply wherever a square's edge is in view. Odometry from frame
to frame keeps track of which period we are in. ``refine`` searches around a predicted
pose for the pose whose projected floor pixels agree best with the checkerboard; among
equally good poses it keeps the one nearest the prediction, so directions the frame says
nothing about (no edge across them) stay where odometry put them.

Coordinates: x, y in metres, yaw in radians counter-clockwise (the simulator's convention).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

FX, CX, CY = 92.0, 160.0, 120.0  # the course camera
CAM_H = 0.21  # camera height above the floor (fitted on rendered frames)
SQUARE = 1.0  # side of one floor square, metres
BLUE = np.array([218, 181, 157])  # BGR as rendered (lighting dims the texture's colours)
WHITE = np.array([232, 232, 232])
COLOUR_TOL = 30  # sum of absolute BGR differences that still counts as that colour
MAX_RANGE = 2.5  # floor pixels further than this (metres) are too coarse to use
ROWS = slice(126, 240, 3)  # pixel rows sampled (the horizon is row 120)
PASS_PIXELS = (400, 800, 1_000_000)  # floor pixels used by refine's three passes
CELL_M = 0.2  # maze grid; walls stand on the lines EDGE + k * CELL_M
EDGE = 0.0  # measured: walls are thin panels through the "wall" cells' centres
CY_ROW = 121  # first pixel row below the horizon
WALL_COLS = slice(1, 320, 2)  # columns searched for a wall's base
WALL_RANGE = 1.0  # wall bases further than this are too coarse (5 cm per pixel at 1 m)
WALL_TOL = 0.02  # a wall base this close to a cell edge counts
WALL_WEIGHT = 5  # one wall base point is worth this many floor pixels
COLS = slice(2, 320, 4)


@dataclass
class FloorView:
    """The floor pixels of one frame, in camera coordinates: ``x`` to the right, ``z``
    ahead (metres on the floor), and which of them are blue."""

    x: np.ndarray
    z: np.ndarray
    blue: np.ndarray
    wall_x: np.ndarray = field(default_factory=lambda: np.zeros(0))  # where the floor meets
    wall_z: np.ndarray = field(default_factory=lambda: np.zeros(0))  # ...a wall's base

    def __len__(self) -> int:
        return len(self.x)


def floor_view(image: np.ndarray, cam_h: float = CAM_H) -> FloorView:
    """Classify a frame's lower half into blue / white floor pixels and project them onto
    the floor."""
    patch = image[ROWS, COLS].astype(np.int16)
    blue = np.abs(patch - BLUE).sum(-1) < COLOUR_TOL
    white = np.abs(patch - WHITE).sum(-1) < COLOUR_TOL
    rows = np.arange(240)[ROWS][:, None] + np.zeros(patch.shape[1])[None, :]
    cols = np.arange(320)[COLS][None, :] + np.zeros(patch.shape[0])[:, None]
    floor = blue | white
    v, u = rows[floor], cols[floor]
    z = cam_h * FX / (v - CY)
    x = (u - CX) / FX * z
    near = z < MAX_RANGE
    wall_x, wall_z = wall_bases(image, cam_h)
    return FloorView(x[near], z[near], blue[floor][near], wall_x, wall_z)


def wall_bases(image: np.ndarray, cam_h: float = CAM_H) -> tuple[np.ndarray, np.ndarray]:
    """Where the floor meets a wall, column by column, projected onto the floor (within
    WALL_RANGE, where one pixel is still a few cm). Walls stand on the 0.2 m cell edges, so
    these points lie on the lines x or y = 0.2 k: every frame with a wall in view pins
    the heading (modulo 90 deg) and the position within a cell, even on one floor colour."""
    patch = image[CY_ROW:, WALL_COLS].astype(np.int16)
    floor = (np.abs(patch - BLUE).sum(-1) < COLOUR_TOL) | (
        np.abs(patch - WHITE).sum(-1) < COLOUR_TOL
    )
    run = floor[:-2] & floor[1:-1] & floor[2:]  # floor here and in the two rows below
    first = np.argmax(run, axis=0)  # the first such row in each column
    ok = run[first, np.arange(run.shape[1])] & (first > 0)  # floor starts below a non-floor row
    v = CY_ROW + first[ok] - 0.5  # the boundary, between the two rows
    u = np.arange(320)[WALL_COLS][ok].astype(float)
    z = cam_h * FX / (v - CY)
    x = (u - CX) / FX * z
    near = (z < WALL_RANGE) & (z > 0.05)
    return x[near], z[near]


def has_edge(view: FloorView) -> bool:
    """Does the frame show both colours (so a square's edge pins the pose down)?"""
    return len(view) >= 50 and 0.05 < float(view.blue.mean()) < 0.95


def agreement(poses: np.ndarray, view: FloorView) -> np.ndarray:
    """For each pose (N, 3): how many floor pixels have the colour the checkerboard puts
    there (blue on odd squares), plus WALL_WEIGHT for each wall base point that lands on a
    cell edge."""
    x, y, yaw = poses[:, 0:1], poses[:, 1:2], poses[:, 2:3]
    c, s = np.cos(yaw), np.sin(yaw)
    wx = x + view.z * c + view.x * s
    wy = y + view.z * s - view.x * c
    odd = (np.floor(wx / SQUARE) + np.floor(wy / SQUARE)) % 2 == 1
    score = (odd == view.blue).sum(1)
    if len(view.wall_x):
        bx = x + view.wall_z * c + view.wall_x * s
        by = y + view.wall_z * s - view.wall_x * c
        rx, ry = (bx - EDGE) / CELL_M, (by - EDGE) / CELL_M
        off = np.minimum(np.abs(rx - np.round(rx)), np.abs(ry - np.round(ry))) * CELL_M
        score = score + WALL_WEIGHT * (off < WALL_TOL).sum(1)
    return score


def refine(
    pose: tuple[float, float, float],
    view: FloorView,
    xy: float = 0.15,
    yaw_deg: float = 8.0,
    steps: int = 9,
    yaw_steps: int | None = None,
) -> tuple[tuple[float, float, float], float]:
    """The pose near ``pose`` (within ``xy`` metres and ``yaw_deg``) that agrees best with
    the floor, and the share of floor pixels that agree. Three passes, each finer, around
    the best so far; ties go to the candidate nearest the prediction."""
    if len(view) < 20:
        return pose, 0.0
    best = np.array(pose, float)
    span = np.array([xy, xy, math.radians(yaw_deg)])
    order = np.random.default_rng(0).permutation(len(view))
    for size in PASS_PIXELS:
        # coarse passes on a sample of the pixels, the last on all of them
        keep = order[:size] if size < len(view) else order
        sample = FloorView(view.x[keep], view.z[keep], view.blue[keep], view.wall_x, view.wall_z)
        counts = (steps, steps, yaw_steps or steps)
        grid = [np.linspace(-1, 1, n) * span[k] for k, n in enumerate(counts)]
        dx, dy, dt = (g.ravel() for g in np.meshgrid(*grid, indexing="ij"))
        cands = best + np.stack([dx, dy, dt], 1)
        score = agreement(cands, sample).astype(float)
        # tie-break: stay near the prediction (a hair, far below one pixel's worth)
        off = cands - np.array(pose)
        score -= 1e-3 * (np.hypot(off[:, 0], off[:, 1]) / xy + np.abs(off[:, 2]) / span[2])
        best = cands[int(np.argmax(score))]
        span = span * 2 / (np.array(counts) - 1)
    share = float(agreement(best[None], view)[0]) / len(view)
    return (float(best[0]), float(best[1]), float(best[2])), share


def fit_shares(pose, view: FloorView) -> tuple[float, float]:
    """How well ``pose`` explains the frame: the share of floor pixels with the right colour,
    and the share of wall base points on a grid line (within WALL_TOL). NaN where the frame
    has too few of either to say."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    colour = float("nan")
    if len(view) >= 50:
        wx = x + view.z * c + view.x * s
        wy = y + view.z * s - view.x * c
        odd = (np.floor(wx / SQUARE) + np.floor(wy / SQUARE)) % 2 == 1
        colour = float((odd == view.blue).mean())
    lines = float("nan")
    if len(view.wall_x) >= 20:
        bx = x + view.wall_z * c + view.wall_x * s
        by = y + view.wall_z * s - view.wall_x * c
        rx, ry = (bx - EDGE) / CELL_M, (by - EDGE) / CELL_M
        off = np.minimum(np.abs(rx - np.round(rx)), np.abs(ry - np.round(ry))) * CELL_M
        lines = float((off < WALL_TOL).mean())
    return colour, lines
