"""The localizer: "where am I?"

The baseline trusts the single best-matching photo, so one look-alike wall makes it jump to
the other end of the maze. Instead, keep a *belief*: for every node of the map, the
probability that we are at that photo's spot, facing its way. The numbers add up to 1.
Every step does two things:

  predict  We just moved, so we may now be at a neighbouring node. Spread some belief from
           each node to its neighbours in the graph. More ticks moved = more spreading.
  update   We see a new camera frame. Nodes whose photos look like it become more likely,
           the others less likely: multiply by a *likelihood*, then rescale to add up to 1.

This is a discrete Bayes filter (also called an HMM filter: hidden Markov model). A look-alike
far away cannot win in one step, because the belief there was never built up by a sequence of
consistent views.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from scipy import sparse

from nav.data import REFERENCE_SPACING, per_photo

STAY = 0.35  # predict: fraction of a node's belief that stays put per photo-length of motion
TEMPERATURE = 0.02  # update: smaller = trust each single frame more.
# VLAD similarities are small (best matches ~0.05-0.15);
# DINOv2's are larger, so retune it after switching.


class Localizer:
    def __init__(
        self, graph: nx.Graph, fingerprints: np.ndarray, ticks_per_photo: int = REFERENCE_SPACING
    ) -> None:
        self.fingerprints = fingerprints
        self.n = len(fingerprints)
        self.ticks_per_photo = ticks_per_photo  # one round of spreading per this many ticks
        # estimate(): belief within this many hops of the best node counts as "there"
        # (one hop at REFERENCE_SPACING: the same distance driven on any spacing)
        self.near_hops = per_photo(1, ticks_per_photo)
        # neighbours[i]: the nodes joined to node i by an edge. Handy for predict().
        self.neighbours = [list(graph.neighbors(i)) for i in range(self.n)]
        # One round of predict() as a matrix: node j keeps STAY of its belief and shares the
        # rest equally among its neighbours (a node without neighbours keeps all of it).
        rows, cols, vals = [], [], []
        for j, nbrs in enumerate(self.neighbours):
            if not nbrs:
                rows.append(j), cols.append(j), vals.append(1.0)
                continue
            rows.append(j), cols.append(j), vals.append(STAY)
            share = (1 - STAY) / len(nbrs)
            for k in nbrs:
                rows.append(k), cols.append(j), vals.append(share)
        self.spread = sparse.csr_matrix((vals, (rows, cols)), shape=(self.n, self.n))
        self.belief = np.full(self.n, 1.0 / self.n)

    def reset(self, start_nodes: list[int] | None = None) -> None:
        """Start of a run. With ``start_nodes``, all belief on those nodes (shared equally);
        without, the same everywhere: "no idea"."""
        self.belief = np.zeros(self.n)
        if start_nodes:
            self.belief[start_nodes] = 1.0 / len(start_nodes)
        else:
            self.belief[:] = 1.0 / self.n

    def predict(self, ticks: int) -> None:
        """We moved for ``ticks`` ticks since the last frame: spread the belief."""
        # TODO: motion update.
        #   Version 3 (later): spread more in the direction the robot drove (FORWARD favours
        #   the next photo of a route that was driving forward there).
        if ticks <= 0:
            return

        num_rounds = max(1, round(ticks / self.ticks_per_photo))

        for _ in range(num_rounds):  # one round per photo-length driven
            self.belief = self.spread @ self.belief

    def update(self, fingerprint: np.ndarray) -> None:
        """We see a new frame (here, its fingerprint): reweight the belief."""
        # TODO: measurement update.
        #   1. similarity = self.fingerprints @ fingerprint   (one number per node)
        #   2. likelihood = np.exp((similarity - similarity.max()) / TEMPERATURE)
        #      (subtracting the max keeps exp() from overflowing; it does not change the result)
        #   3. belief = belief * likelihood, plus a tiny floor (say 1e-12) so no node ever
        #      reaches exactly 0 and can never recover, then divide by the sum.
        similarity = self.fingerprints @ fingerprint
        likelihood = np.exp((similarity - similarity.max()) / TEMPERATURE)

        self.belief = self.belief * likelihood + 1e-12
        self.belief = self.belief / self.belief.sum()

    def estimate(self) -> tuple[int, float]:
        """``(best node, confidence)``: where we most likely are, and how sure we are (0..1)."""
        # TODO: read the belief out.
        #   best node: the node with the highest belief (np.argmax).
        #   confidence: how much belief sits on or next to it, e.g. belief[best] plus the
        #   belief of its neighbours. Near 1 = sure. Small = the belief is spread over several
        #   places: we are lost, so do not hand over to the last metre.
        best_node = int(np.argmax(self.belief))  # photo with the highest belief

        near, frontier = {best_node}, [best_node]
        for _ in range(self.near_hops):
            frontier = [k for j in frontier for k in self.neighbours[j] if k not in near]
            near.update(frontier)
        confidence = float(self.belief[list(near)].sum())

        return best_node, confidence
