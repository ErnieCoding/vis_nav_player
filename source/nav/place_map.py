"""The map: a graph of the recorded photos, built BEFORE the attempt (by build_map.py).

A *graph* is dots joined by lines:

  - a *node* (dot) is one recorded photo, which means one spot in the maze AND the direction
    the camera faced there. Node i is photos[i].
  - an *edge* (line) between two nodes means "you can drive from one to the other in a few
    ticks". There are two kinds:
      route edges     consecutive photos of one recorded drive: the explorer robot really
                      drove from one to the next (about 5 ticks apart)
      shortcut edges  photos from different drives (or far apart in one drive) that show the
                      same spot; they join the separate drives into one connected map
  - an edge's *weight* is the cost of travelling along it (roughly, in photos ~ 5 ticks).

The graph is a ``networkx.Graph``, a ready-made Python data structure (``graph.add_edge(i, j)``,
``graph.neighbors(i)``, ``nx.shortest_path(...)``). ``PlaceMap`` bundles it with everything
else the agent needs during the attempt, and saves it all to one file.
"""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import networkx as nx
import numpy as np

from nav.data import (
    REFERENCE_SPACING,
    Photo,
    capture_every,
    load_photos,
    per_photo,
    split_goal_photo,
    write_atomic,
)
from nav.geometry import MIN_MATCHES, planar_fit, rotation_fit
from nav.matching import MIN_INLIERS, Matcher
from nav.place_recognition import most_similar

ROUTE_WEIGHT = 1.0  # one route edge between photos REFERENCE_SPACING (5) ticks apart; scaled
SHORTCUT_WEIGHT = 1.5  # a shortcut joins two photos of the same spot seen from a bit apart
SECOND_WALL = 7  # a shortcut's matches cover two walls if this many fit a second one
TWIN_TICKS = 100  # shortcuts with both ends this close (ticks along each drive) are twins:
#                   they join the same two places
JOIN_SHARE = 0.2  # keep a join (a bunch of twins) if at least this share of them see two walls.
#                   Measured on mazes 31-3 and 31-20: removes all 3 wrong shortcuts, and 7 of
#                   340 right ones (one route to the goal grew 9%). A real join seen along a
#                   corridor has many one-wall views (one side only), so a majority is too strict


@dataclass
class PlaceMap:
    photos: list[Photo]  # photos[i] is node i
    fingerprints: np.ndarray  # (N, D): fingerprints[i] is photos[i]'s fingerprint
    graph: nx.Graph  # nodes 0..N-1; edges have "kind" ("route"/"shortcut") and "weight"
    goal_nodes: list[int]  # photos taken at or right next to the goal, best first
    every: int = 1  # build_map --every: one recorded photo in this many is a node (old maps: 1)

    @property
    def ticks_per_photo(self) -> int:
        """Ticks between neighbouring photos of a drive in this map."""
        return capture_every(self.photos[0].path.parent.parent) * self.every

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, pickle.dumps(self))

    @staticmethod
    def load(path: Path) -> PlaceMap:
        return pickle.loads(Path(path).read_bytes())


def map_file(data_dir: Path, recognizer: str = "vlad") -> Path:
    """Where the map of this data folder lives: ``cache/<folder name>/place_map.pkl``
    (``data/local-7`` -> ``cache/local-7/``, ``data/<challenge id>`` -> ``cache/<id>/``).
    A map's fingerprints only work with the recognizer that made them, so each recognizer
    has its own file: ``place_map.pkl`` for VLAD, ``place_map_dino.pkl`` for DINOv2."""
    name = "place_map.pkl" if recognizer == "vlad" else f"place_map_{recognizer}.pkl"
    return Path("cache") / Path(data_dir).name / name


def route_weight(ticks_per_photo: int) -> float:
    """A route edge's weight: ROUTE_WEIGHT per REFERENCE_SPACING ticks driven, so routes and
    shortcuts (SHORTCUT_WEIGHT, one place) compare the same on any photo spacing."""
    return ROUTE_WEIGHT * ticks_per_photo / REFERENCE_SPACING


def add_route_edges(graph: nx.Graph, photos: list[Photo], weight: float = ROUTE_WEIGHT) -> None:
    """Join each photo to the next photo of the same recorded drive."""
    for i in range(len(photos) - 1):
        if photos[i].route == photos[i + 1].route:
            graph.add_edge(i, i + 1, kind="route", weight=weight)


def add_shortcut_edges(
    graph: nx.Graph,
    photos: list[Photo],
    fingerprints: np.ndarray,
    matcher: Matcher,
    candidates: int = 5,
    min_gap: int = 30,
    min_inliers: int = MIN_INLIERS,
    step: int = 8,
    max_plane: float = 0.8,
) -> int:
    """Join photos of the same spot taken at different times. Returns how many were added."""
    similarity = fingerprints @ fingerprints.T

    def features(n: int):
        return matcher.photo_features(photos[n])

    def drives_agree(i: int, j: int) -> bool:
        """Check 1: do the photos `step` further along both drives also show the same spot?
        A poster is in view for only a few photos; a corridor both drives share keeps matching."""
        for a in (i - step, i + step):
            for b in (j - step, j + step):
                if not (0 <= a < len(photos) and 0 <= b < len(photos)):
                    continue  # off the end of the list
                if photos[a].route != photos[i].route or photos[b].route != photos[j].route:
                    continue  # ran into another drive
                if matcher.same_place(features(a), features(b), min_inliers):
                    return True
        return False

    def on_one_plane(i: int, j: int) -> bool:
        """Check 2: do (almost) all the RANSAC inliers lie on one flat surface? Then it is
        probably the same poster hanging in two places. True when it cannot tell."""
        points_i, points_j = matcher.match(features(i), features(j))
        if len(points_i) < 8:
            return True
        F, mask = cv2.findFundamentalMat(points_i, points_j, cv2.FM_RANSAC, 1.0, 0.99)
        if mask is None:
            return True
        inlier = mask.ravel() == 1
        points_i, points_j = points_i[inlier], points_j[inlier]  # the inliers only
        if len(points_i) < 8:
            return True
        H, on_plane = cv2.findHomography(points_i, points_j, cv2.RANSAC, 3.0)
        return on_plane is None or on_plane.mean() >= max_plane

    count_added = 0
    for i in range(len(photos)):
        sim_sorted = np.argsort(-similarity[i])

        checked = 0
        for k in range(len(sim_sorted)):
            j = int(sim_sorted[k])

            if (
                (j == i)
                or (photos[j].route == photos[i].route and abs(j - i) < min_gap)
                or graph.has_edge(i, j)
            ):
                continue

            if (
                matcher.same_place(features(i), features(j), min_inliers)
                and not on_one_plane(i, j)
                and drives_agree(i, j)
            ):
                graph.add_edge(i, j, kind="shortcut", weight=SHORTCUT_WEIGHT)
                count_added += 1

            checked += 1
            if checked == candidates:
                break

        if i % 100 == 0:
            print(f"Progress: photo {i}, new_edges {count_added}")

    return count_added


def second_wall(matcher: Matcher, a: Photo, b: Photo) -> bool:
    """Do the matches between photos a and b cover more than one wall?

    The maze reuses its wall pictures, and one picture seen in two places matches as well as
    a real revisit: on the challenge maze a hexagon wallpaper in two corridors made 11
    shortcuts, and the planner sent the robot through that wall. A place is the arrangement
    of several walls, so ask for matches on a second one. Fit the camera's floor-bound motion
    (planar_fit: few wrong matches agree with it by chance), then the best wall (a
    homography), then the best wall among the matches in other image columns: walls stand
    floor to top, so each column shows one wall, and a repeating wallpaper would otherwise
    match itself a pattern repeat over and pass for a second wall.

    Photos taken from the same spot differ by a turn alone, which moves every wall alike,
    so a turn that explains MIN_INLIERS matches counts as a yes."""
    points_a, points_b = matcher.match(matcher.photo_features(a), matcher.photo_features(b))
    if len(points_a) < MIN_MATCHES:
        return False
    if rotation_fit(points_a, points_b)[1] >= MIN_INLIERS:
        return True
    _, _, agree = planar_fit(points_a, points_b)
    points_a, points_b = points_a[agree], points_b[agree]
    for wall in range(2):
        if len(points_a) < 4:
            return False
        cv2.setRNGSeed(0)  # RANSAC: the same answer every time
        _, on = cv2.findHomography(points_a, points_b, cv2.RANSAC, 3.0, maxIters=2000)
        if on is None or not on.any():
            return False
        on = on.ravel() == 1
        if wall == 1:
            return int(on.sum()) >= SECOND_WALL
        apart = np.ones(len(points_a), bool)
        for points in (points_a, points_b):
            first, last = points[on, 0].min() - 4.0, points[on, 0].max() + 4.0
            apart &= (points[:, 0] < first) | (points[:, 0] > last)
        points_a, points_b = points_a[apart], points_b[apart]
    return False


def twin_groups(photos: list[Photo], shortcuts: list[tuple[int, int]]) -> list[int]:
    """Which join each shortcut belongs to: twins (both ends within TWIN_TICKS along the
    same drives), and twins of twins, share a group number."""
    parent = list(range(len(shortcuts)))

    def root(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def end(n: int) -> tuple[int, int]:
        return photos[n].route, photos[n].tick

    ends = [tuple(sorted((end(i), end(j)))) for i, j in shortcuts]
    buckets: dict[tuple[int, int, int, int], list[int]] = {}
    for k, ((r1, n1), (r2, n2)) in enumerate(ends):
        buckets.setdefault((r1, n1 // TWIN_TICKS, r2, n2 // TWIN_TICKS), []).append(k)

    def near(p: tuple[int, int], q: tuple[int, int]) -> bool:
        return p[0] == q[0] and abs(p[1] - q[1]) <= TWIN_TICKS

    for k, (p, q) in enumerate(ends):
        for dp in (-1, 0, 1):
            for dq in (-1, 0, 1):
                key = (p[0], p[1] // TWIN_TICKS + dp, q[0], q[1] // TWIN_TICKS + dq)
                for other in buckets.get(key, []):
                    p2, q2 = ends[other]
                    if (near(p, p2) and near(q, q2)) or (near(p, q2) and near(q, p2)):
                        parent[root(k)] = root(other)
    return [root(k) for k in range(len(shortcuts))]


def prune_shortcuts(graph: nx.Graph, photos: list[Photo], matcher: Matcher) -> int:
    """Remove the joins (bunches of twin shortcuts) whose matches cover a single wall, all or
    nearly all (see second_wall and JOIN_SHARE). Judged per join, because real joins have
    one-wall members too. Returns how many shortcuts were removed."""
    shortcuts = [(i, j) for i, j, kind in graph.edges(data="kind") if kind == "shortcut"]
    walls = []
    for k, (i, j) in enumerate(shortcuts):
        walls.append(second_wall(matcher, photos[i], photos[j]))
        if k % 500 == 0:
            print(f"prune: checked {k} of {len(shortcuts)} shortcuts")
    votes: dict[int, list[bool]] = {}
    groups = twin_groups(photos, shortcuts)
    for group, two_walls in zip(groups, walls, strict=True):
        votes.setdefault(group, []).append(two_walls)
    weak = {group for group, v in votes.items() if np.mean(v) < JOIN_SHARE}
    removed = [edge for edge, group in zip(shortcuts, groups, strict=True) if group in weak]
    graph.remove_edges_from(removed)
    print(f"prune: removed {len(weak)} of {len(votes)} joins ({len(removed)} shortcuts)")
    return len(removed)


def find_goal(
    goal_views: list[np.ndarray],
    photos: list[Photo],
    fingerprints: np.ndarray,
    recognizer,
    matcher: Matcher,
    graph: nx.Graph,
    keep: int = 3,
    ticks_per_photo: int = REFERENCE_SPACING,
) -> list[int]:
    """The node numbers of the photos taken at (or right next to) the goal, best first.
    ``goal_views`` are the four goal photos: front, left, back, right."""
    # TODO: find the goal.
    #   Simplest version (start here):
    #     1. f = recognizer.describe(goal_views[0])  -- the front view's fingerprint
    #     2. nav.place_recognition.most_similar(fingerprints, f, k=20) -> 20 candidate photos
    #     3. Re-rank those 20 by matcher.count_inliers(*matcher.match(
    #            matcher.features(goal_views[0]), matcher.photo_features(photos[j])))
    #     4. Return the `keep` best node numbers.
    #   Better version: do the same for all four views. They were all taken from ONE spot,
    #   so prefer candidates that are close in the graph (few edges apart) to good matches
    #   of the other views. This rules out a look-alike wall elsewhere.
    #   source/testbed/check_map.py prints how far your goal photos really are from the goal.
    candidate_set = set()
    for view in goal_views:
        nodes, _ = most_similar(fingerprints, recognizer.describe(view), k=20)
        candidate_set.update(int(j) for j in nodes)

    view_features = [matcher.features(view) for view in goal_views]
    score = {}
    for j in candidate_set:
        photo_features = matcher.photo_features(photos[j])
        counts = [matcher.count_inliers(*matcher.match(f, photo_features)) for f in view_features]
        score[j] = max(counts)

    # Graph check
    def has_support(j: int) -> bool:
        hops = per_photo(2, ticks_per_photo)
        near = nx.single_source_shortest_path_length(graph, j, cutoff=hops)
        return any(n != j and n in score for n in near)

    supported = [j for j in score if has_support(j)] or list(score)

    supported.sort(key=score.get, reverse=True)
    return consistent_goals(graph, supported, per_photo(12, ticks_per_photo))[:keep]


def consistent_goals(graph: nx.Graph, goal_nodes: list[int], max_hops: int = 12) -> list[int]:
    # max_hops: 12 at REFERENCE_SPACING; callers pass per_photo(12, map.ticks_per_photo)
    """The goal photos close (in the map) to the best-ranked one. All goal photos show one
    spot, so a well-matched photo far from the best is a look-alike elsewhere; keeping it
    would let the planner head for the wrong place when that one happens to be nearer."""
    if not goal_nodes:
        return []
    near = nx.single_source_shortest_path_length(graph, goal_nodes[0], cutoff=max_hops)
    return [g for g in goal_nodes if g in near]


def build_place_map(data_dir: Path, recognizer, matcher: Matcher, every: int = 1) -> PlaceMap:
    """Photos -> fingerprints -> graph -> goal. Runs before the attempt, so it can be slow."""
    t0 = time.perf_counter()
    photos = load_photos(data_dir, every)
    print(f"{len(photos)} photos from {len({p.route for p in photos})} routes in {data_dir}")

    fingerprints = recognizer.fit(photos)
    print(f"fingerprints: {fingerprints.shape} ({time.perf_counter() - t0:.0f} s)")

    graph = nx.Graph()
    graph.add_nodes_from(range(len(photos)))
    spacing = capture_every(data_dir) * every
    print(f"{spacing} tick(s) between neighbouring photos")
    add_route_edges(graph, photos, route_weight(spacing))
    print(f"route edges: {graph.number_of_edges()}")
    added = add_shortcut_edges(
        graph, photos, fingerprints, matcher,
        min_gap=per_photo(30, spacing), step=per_photo(8, spacing),
    )
    print(f"shortcut edges: {added} ({time.perf_counter() - t0:.0f} s)")
    prune_shortcuts(graph, photos, matcher)
    pieces = nx.number_connected_components(graph)
    print(f"the map is in {pieces} piece(s){'' if pieces == 1 else ': some routes never join'}")

    goal_nodes = find_goal(
        split_goal_photo(data_dir), photos, fingerprints, recognizer, matcher, graph,
        ticks_per_photo=spacing,
    )
    print(f"goal photos: {[photos[n].key for n in goal_nodes]}")
    print(f"built in {time.perf_counter() - t0:.0f} s")
    return PlaceMap(photos, fingerprints, graph, goal_nodes, every)
