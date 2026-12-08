# ruff: noqa -- a quick offline measurement script, kept as it was used
"""Offline check on a practice map with ground truth (run from the repo root): uv run source/testbed/eval_verification.py <map name, e.g. eval-31-7>"""

import math
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nav.data import load_answer_key
from nav.matching import Matcher
from nav.place_map import PlaceMap
from nav.place_recognition import most_similar

name = sys.argv[1]
m = PlaceMap.load(Path("cache") / name / "place_map.pkl")
ans = load_answer_key(Path("data") / name)
mt = Matcher()
rng = random.Random(0)
pairs = []
for i in rng.sample(range(len(m.photos)), 200):
    nodes, _ = most_similar(m.fingerprints, m.fingerprints[i], k=8)
    for j in [int(j) for j in nodes if m.photos[int(j)].route != m.photos[i].route][:5]:
        a, b = ans[m.photos[i].key], ans[m.photos[j].key]
        d = math.hypot(a[0] - b[0], a[1] - b[1])
        t = abs((math.degrees(a[2] - b[2]) + 180) % 360 - 180)
        pairs.append((i, j, d < 0.4 and t < 30))


def auc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    return np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])


labels = [p[2] for p in pairs]
for label, fn in [
    ("F-RANSAC", lambda a, b: mt.count_inliers(*mt.match(a, b))),
    ("mutual+planar", lambda a, b: mt.verify(a, b)[0]),
]:
    t = time.perf_counter()
    scores = [
        fn(mt.photo_features(m.photos[i]), mt.photo_features(m.photos[j])) for i, j, _ in pairs
    ]
    dt = (time.perf_counter() - t) / len(pairs) * 1000
    pos = sum(labels)
    recall = sum(1 for s, l in zip(scores, labels) if l and s >= 25) / max(pos, 1)
    fp = sum(1 for s, l in zip(scores, labels) if not l and s >= 25)
    print(
        f"{name} {label:14s} AUC {auc(scores, labels):.3f}  pairs {len(pairs)} true {pos}  >=25: recall {recall:.2f} false {fp}   {dt:.1f} ms/pair (incl. SIFT first time)"
    )
