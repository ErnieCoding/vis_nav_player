# ruff: noqa -- a quick offline measurement script, kept as it was used
"""Offline check on a practice map with ground truth (run from the repo root): uv run source/testbed/eval_vpr.py <map name, e.g. eval-31-7>"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nav.data import load_answer_key
from nav.place_map import PlaceMap
from nav.place_recognition import make_recognizer

name = sys.argv[1]
m = PlaceMap.load(Path("cache") / name / "place_map.pkl")
ans = load_answer_key(Path("data") / name)
P = np.array([ans[p.key] for p in m.photos])
R = np.array([p.route for p in m.photos])
fps = {
    "vlad": m.fingerprints,
    "megaloc": make_recognizer("megaloc", Path("cache") / name).fit(m.photos),
}
rng = np.random.default_rng(0)
q = rng.choice(len(m.photos), 600, replace=False)
for label, F in fps.items():
    r1 = r5 = far = n = 0
    for i in q:
        other = R[i] != R
        sims = F[other] @ F[i]
        idx = np.flatnonzero(other)[np.argsort(-sims)[:5]]
        d = np.hypot(P[idx, 0] - P[i, 0], P[idx, 1] - P[i, 1])
        t = np.degrees(np.abs((P[idx, 2] - P[i, 2] + np.pi) % (2 * np.pi) - np.pi))
        ok = (d < 0.4) & (t < 30)
        dall = np.hypot(P[other, 0] - P[i, 0], P[other, 1] - P[i, 1])
        tall = np.degrees(np.abs((P[other, 2] - P[i, 2] + np.pi) % (2 * np.pi) - np.pi))
        if not ((dall < 0.4) & (tall < 30)).any():
            continue  # no true partner in other drives
        n += 1
        r1 += ok[0]
        r5 += ok.any()
        far += d[0] > 2
    print(
        f"{name} {label:8s} recall@1 {r1 / n:.2f} recall@5 {r5 / n:.2f} top-1 > 2 m {far / n:.2f}  ({n} queries with a partner)"
    )
