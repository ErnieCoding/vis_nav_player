# ruff: noqa -- a quick offline measurement script, kept as it was used
"""Offline check on a practice map with ground truth (run from the repo root): uv run source/testbed/eval_goal_photos.py <map name, e.g. eval-31-7>"""

"""Distance of a map's goal photos from the true goal (testbed mazes)."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nav.data import load_answer_key
from nav.place_map import PlaceMap

for name in sys.argv[1:]:
    m = PlaceMap.load(Path("cache") / name / "place_map.pkl")
    truth = json.loads((Path("data") / name / "truth.json").read_text())
    ans = load_answer_key(Path("data") / name)
    tx, ty = truth["target"][:2]
    d = [
        math.hypot(ans[m.photos[n].key][0] - tx, ans[m.photos[n].key][1] - ty) for n in m.goal_nodes
    ]
    print(
        f"{name}: goal photos {[m.photos[n].key for n in m.goal_nodes]} at {[round(x, 2) for x in d]} m from the goal"
    )
