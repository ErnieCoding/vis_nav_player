"""
Build the metric map (nav/metric_map.py) of an exploration data folder, before the attempt.

    uv run source/build_metric_map.py --data data/<id>        # or --challenge <id>
    uv run source/build_metric_map.py --data data/<id> --force

Writes cache/<folder>/metric_map.pkl and a picture of it, metric_map.png.
"""

from __future__ import annotations

import time

import cli
from nav.metric_map import build_metric_map, draw, metric_map_file

if __name__ == "__main__":
    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data folder")
    parser.add_argument("--force", action="store_true", help="rebuild even if it exists")
    args = parser.parse_args()
    data_dir = cli.exploration_data(args, args.data)
    path = metric_map_file(data_dir)
    if path.exists() and not args.force:
        raise SystemExit(f"{path} already exists (--force to rebuild)")
    t0 = time.time()
    m = build_metric_map(data_dir)
    m.save(path)
    draw(m, path.with_suffix(".png"))
    print(f"saved {path} ({time.time() - t0:.0f} s): {len(m.free)} free cells, goal {m.goal}")
