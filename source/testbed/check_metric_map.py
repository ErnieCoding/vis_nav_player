"""
Testbed: how good is a metric map (nav/metric_map.py)? Against a practice maze's truth.

    uv run source/testbed/check_metric_map.py --data data/tick-21-3 [--build]

Prints the photos' pose error (cm, deg), free/wall cells against the true grid (phantom
free cells are the dangerous kind), and the goal pose error; draws cache/<name>/metric_map.png.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # source/

import numpy as np
from nav.data import load_answer_key
from nav.metric_map import MetricMap, build_metric_map, draw, metric_map_file

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--build", action="store_true", help="(re)build the map first")
    args = p.parse_args()
    data_dir = Path(args.data)
    path = metric_map_file(data_dir)
    if args.build or not path.exists():
        t = time.time()
        m = build_metric_map(data_dir)
        m.save(path)
        print(f"built in {time.time() - t:.0f} s")
    m = MetricMap.load(path)
    truth = json.loads((data_dir / "truth.json").read_text())
    answer = load_answer_key(data_dir)
    true = np.array([answer[k] for k in m.keys])
    err = np.hypot(m.poses[:, 0] - true[:, 0], m.poses[:, 1] - true[:, 1])
    yerr = np.degrees(np.abs((m.poses[:, 2] - true[:, 2] + np.pi) % (2 * np.pi) - np.pi))
    print(
        f"pose error: median {100 * np.median(err):.1f} cm, 99% {100 * np.percentile(err, 99):.1f} cm, "
        f"max {100 * err.max():.1f} cm; heading median {np.median(yerr):.2f}, max {yerr.max():.1f} deg"
    )
    for r in sorted(set(m.routes.tolist())):
        sel = m.routes == r
        bad = np.flatnonzero(sel & (err > 0.05))
        print(
            f"  drive {r}: {sel.sum()} photos, max {100 * err[sel].max():.1f} cm"
            + (f", first > 5 cm at photo {bad[0] - np.flatnonzero(sel)[0]}" if len(bad) else "")
        )
    grid = truth["grid"]

    def is_free(c):
        i, j = c
        return 0 <= j < len(grid) and 0 <= i < len(grid[0]) and grid[j][i] != "#"

    phantom = sorted(c for c in m.free if not is_free(c))
    wrong_walls = sorted(c for c in m.walls if is_free(c))
    print(f"free cells: {len(m.free)}, phantom (truly wall): {len(phantom)} {phantom[:10]}")
    print(f"wall cells: {len(m.walls)}, truly free: {len(wrong_walls)} {wrong_walls[:10]}")
    # the oracle route's cells: all in the map?
    route = [tuple(c) for c in json.loads(json.dumps(truth.get("route_cells", [])))]
    tx, ty, tyaw = truth["target"]
    gx, gy, gyaw = m.goal
    dyaw = abs((math.degrees(gyaw - tyaw) + 180) % 360 - 180)
    print(
        f"goal: map ({gx:.2f}, {gy:.2f}, {math.degrees(gyaw):.1f}) truth ({tx:.2f}, {ty:.2f}, "
        f"{math.degrees(tyaw):.1f}): {100 * math.hypot(gx - tx, gy - ty):.1f} cm, {dyaw:.1f} deg"
    )
    sx, sy = truth["spawn"][:2]
    draw(m, path.with_suffix(".png"), truth_grid=grid)
    print(f"drew {path.with_suffix('.png')}")
