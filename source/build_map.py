"""
Build the map BEFORE the attempt. Ready to use; the steps it calls are in nav/place_map.py.

    photos -> fingerprints -> graph (route + shortcut edges) -> goal photos
    saved to cache/<data folder>/place_map.pkl, which nav_agent.py loads

    uv run source/build_map.py --local 7                 # local maze 7 (data/local-7)
    uv run source/build_map.py --data data/eval-21-3     # a testbed recording
    uv run source/build_map.py                           # the challenge in .env (downloads it)
    uv run source/build_map.py --local 7 --recognizer dino   # DINOv2 fingerprints instead
    uv run source/build_map.py --data data/<id> --prune      # re-check an existing map's
                                                             # shortcuts (keeps a .bak copy)

No clock runs and nothing is spent, so it can take as long as it needs. --force rebuilds.
"""

from __future__ import annotations

import shutil

import cli
from nav.matching import Matcher
from nav.place_map import PlaceMap, build_place_map, map_file, prune_shortcuts
from nav.place_recognition import RECOGNIZERS, make_recognizer
from nav.spots import load_or_build_spots

if __name__ == "__main__":
    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data folder")
    parser.add_argument("--every", type=int, default=1, help="keep one photo in this many")
    parser.add_argument("--force", action="store_true", help="rebuild even if a map exists")
    parser.add_argument(
        "--prune", action="store_true", help="drop look-alike shortcuts from an existing map"
    )
    parser.add_argument("--recognizer", choices=RECOGNIZERS, default="vlad", help="fingerprints")
    args = parser.parse_args()

    data_dir = cli.exploration_data(args, args.data)
    path = map_file(data_dir, args.recognizer)
    if args.prune:
        # Maps built before prune_shortcuts existed: re-check their shortcuts without
        # rebuilding, then the spots (cached by edge count) so the agent starts quickly.
        place_map = PlaceMap.load(path)
        if not path.with_suffix(".pkl.bak").exists():  # keep the original on a second run
            shutil.copy(path, path.with_suffix(".pkl.bak"))
        matcher = Matcher()
        prune_shortcuts(place_map.graph, place_map.photos, matcher)
        place_map.save(path)
        load_or_build_spots(path, place_map.photos, place_map.graph, matcher)
        raise SystemExit(f"saved {path} (the old map: {path.with_suffix('.pkl.bak')})")
    if path.exists() and not args.force:
        raise SystemExit(f"{path} already exists (--force to rebuild)")

    recognizer = make_recognizer(args.recognizer, path.parent)
    place_map = build_place_map(data_dir, recognizer, Matcher(), args.every)
    place_map.save(path)
    print(f"saved {path}")
