"""Line-item attributions for the TRACE pipeline.

A score difference between a firm and a peer passes through three steps:

1. exact single-baseline TreeSHAP for every ensemble member;
2. an Owen-value split of each residual's share into the reported, the expected and the
   dispersion component;
3. propagation through the expectation models and the ratio definitions to the raw items.

The attributions sum exactly to the score difference. Requires ``numba``.
"""

from __future__ import annotations

from itertools import pairwise
from math import factorial
from typing import TYPE_CHECKING

import numba as nb
import numpy as np

from ..panel import Panel
from .trace import (
    CONDITIONING,
    LAGGED,
    MAD_TO_SD,
    TARGET_COLUMNS,
    TARGETS,
    UNDEFINED,
    cross_section_seed,
    derived_quantities,
    midranks,
    primitives,
    residuals_of_year,
    standardise,
)

if TYPE_CHECKING:
    import lightgbm as lgb

    from .trace import TRACE

FACTORIAL = np.array([float(factorial(i)) for i in range(40)])
GUARD = 3.0

# Primitives behind each derived quantity; a trailing apostrophe marks the previous period.
TARGET_SOURCES = {
    "txt": ("txt", "at"),
    "txp": ("txp", "at"),
    "change_txp": ("txp", "txp'", "at", "at'"),
    "change_txt": ("txt", "txt'", "at", "at'"),
}
CONDITIONING_SOURCES = {
    "pretax/at": ("ib", "txt", "at"),
    "loss": ("ib", "txt"),
    "log_at": ("at",),
    "sales_growth": ("sale", "sale'"),
    "log_mv": ("csho", "prcc_f"),
    "change_pretax": ("ib", "txt", "ib'", "txt'", "at", "at'"),
    "txt/at_previous": ("txt'", "at'"),
    "txp/at_previous": ("txp'", "at'"),
}


class PropagatedExplainer:
    """Explains TRACE scores of one period against peers of the same period."""

    def __init__(
        self, detector: TRACE, members: list[lgb.Booster], panel: Panel, period: int, seed: int = 0
    ) -> None:
        self.raw = panel.schema.raw
        self.primitive_names = [*self.raw, *(f"{c}'" for c in LAGGED)]
        self.base = primitives(panel)[panel.time == period]
        self.ranks = midranks(self.base[:, : len(self.raw)])
        self.year = residuals_of_year(
            self.base,
            self.raw,
            cross_section_seed(seed, period),
            detector.n_folds,
            detector.floor,
        )
        dollar, rank = members[:2], members[2:]
        self.views = [flatten_trees(dollar), flatten_trees(rank)]
        self.n_members = len(members)
        self.medians = {k: flatten_trees([m]) for k, m in self.year.medians.items()}
        self.deviations = {k: flatten_trees([m]) for k, m in self.year.deviations.items()}
        position = {p: i for i, p in enumerate(self.primitive_names)}
        sources = [TARGET_SOURCES[t] for t in TARGETS]
        sources += [CONDITIONING_SOURCES.get(c, (c.split("/")[0], "at")) for c in CONDITIONING]
        self.sources = [np.array([position[p] for p in s]) for s in sources]

    @property
    def n_rows(self) -> int:
        return len(self.base)

    def score(self, row: int, expectation_fold: int | None = None) -> float:
        """TRACE score, optionally with the expectation models of another fold."""
        fold = self.year.folds[row] if expectation_fold is None else expectation_fold
        return self._score(self.base[row], self.ranks[row], fold)

    def explain(self, row: int, peers: np.ndarray) -> np.ndarray:
        """Attributions over the primitives, averaged over the peer baselines."""
        return np.mean([self._explain_pair(row, int(peer)) for peer in peers], axis=0)

    def _components(self, base: np.ndarray, fold: int) -> tuple[np.ndarray, ...]:
        targets, conditioning = derived_quantities(base[None], self.raw)
        c = conditioning[0]
        expected, spread = np.zeros(len(TARGETS)), np.zeros(len(TARGETS))
        for k, columns in enumerate(TARGET_COLUMNS):
            expected[k] = tree_value(self.medians[k, fold], c[columns])
            spread[k] = MAD_TO_SD * tree_value(self.deviations[k, fold], c[columns])
        return targets[0], expected, spread, c

    def _score(self, base: np.ndarray, ranks: np.ndarray, fold: int) -> float:
        y, expected, spread, _ = self._components(base, fold)
        z = standardise(y, expected, spread, self.year.floors)
        inputs = (np.r_[base[: len(self.raw)], z], np.r_[ranks, z])
        total = sum(tree_value(t, x) for t, x in zip(self.views, inputs, strict=True))
        return total / self.n_members

    def _explain_pair(self, row: int, peer: int) -> np.ndarray:
        fold = self.year.folds[row]
        n_raw = len(self.raw)
        ours = self._components(self.base[row], fold)
        theirs = self._components(self.base[peer], fold)
        z_ours = standardise(*ours[:3], self.year.floors)
        z_theirs = standardise(*theirs[:3], self.year.floors)
        pairs = [
            (np.r_[x[row, :n_raw], z_ours], np.r_[x[peer, :n_raw], z_theirs])
            for x in (self.base, self.ranks)
        ]

        def member_shapley(replace: tuple[int, float] | None = None) -> np.ndarray:
            phi = np.zeros(n_raw + len(TARGETS))
            for trees, (x, b) in zip(self.views, pairs, strict=True):
                if replace is not None:
                    x = x.copy()
                    x[n_raw + replace[0]] = replace[1]
                tree_shapley(trees, x, b, FACTORIAL, phi)
            return phi / self.n_members

        phi = member_shapley()
        out = np.zeros(len(self.primitive_names))
        out[:n_raw] = phi[:n_raw]
        weights = self._source_weights(self.base[row], self.base[peer])
        for k in range(len(TARGETS)):
            share = phi[n_raw + k]
            unchanged = z_ours[k] == z_theirs[k] or np.isnan([z_ours[k], z_theirs[k]]).all()
            if share == 0 and unchanged:
                continue
            worth = np.zeros(8)
            worth[7] = share
            for subset in range(1, 7):
                mixed = [(ours if subset >> c & 1 else theirs)[c][k] for c in range(3)]
                z = standardise(*mixed, self.year.floors[k])
                worth[subset] = member_shapley((k, z))[n_raw + k]
            reported, expected, spread = _shapley_of_game(worth)
            out += reported * weights[k]
            for amount, models in ((expected, self.medians), (spread, self.deviations)):
                if amount != 0:
                    columns = TARGET_COLUMNS[k]
                    local = np.zeros(len(columns))
                    x, b = ours[3][columns], theirs[3][columns]
                    tree_shapley(models[k, fold], x, b, FACTORIAL, local)
                    inner = _guarded(local, local.sum())
                    out += amount * (inner @ weights[len(TARGETS) + columns])
        return out

    def _source_weights(self, ours: np.ndarray, theirs: np.ndarray) -> np.ndarray:
        """Share of every derived quantity's change that is due to each primitive."""
        sizes = [1 << len(s) for s in self.sources]
        hybrids = np.tile(theirs, (sum(sizes), 1))
        offsets = np.cumsum([0, *sizes])
        for source, (start, stop) in zip(self.sources, pairwise(offsets), strict=True):
            for bit, column in enumerate(source):
                chosen = (np.arange(stop - start) >> bit & 1).astype(bool)
                hybrids[start:stop][chosen, column] = ours[column]
        targets, conditioning = derived_quantities(hybrids, self.raw)
        values = np.hstack([np.where(np.isfinite(targets), targets, UNDEFINED), conditioning])
        out = np.zeros((len(self.sources), len(self.primitive_names)))
        for q, (source, (start, stop)) in enumerate(
            zip(self.sources, pairwise(offsets), strict=True)
        ):
            worth = values[start:stop, q]
            out[q, source] = _guarded(_shapley_of_game(worth), worth[-1] - worth[0])
        return out


def flatten_trees(boosters: list[lgb.Booster]) -> tuple[np.ndarray, ...]:
    """Concatenate all trees into flat arrays; leaves are the complement of their index."""
    keys = ("split_feature", "threshold", "left_child", "right_child", "decision_type")
    nodes: dict[str, list[float]] = {k: [] for k in keys}
    leaves: list[float] = []
    roots: list[int] = []
    for booster in boosters:
        for block in booster.model_to_string().split("\nTree=")[1:]:
            tree = dict(line.split("=", 1) for line in block.split("\n") if "=" in line)
            first_node, first_leaf = len(nodes["threshold"]), len(leaves)
            leaves += map(float, tree["leaf_value"].split())
            if int(tree["num_leaves"]) == 1:
                roots.append(~first_leaf)
                continue
            roots.append(first_node)
            for key in keys:
                values = [float(v) for v in tree[key].split()]
                if key.endswith("child"):
                    values = [v + first_node if v >= 0 else ~(~int(v) + first_leaf) for v in values]
                nodes[key] += values
    arrays = [np.array(nodes[k], dtype=float if k == "threshold" else np.int64) for k in keys]
    return (*arrays, np.array(leaves), np.array(roots, dtype=np.int64))


@nb.njit(cache=True)
def _goes_left(value: float, threshold: float, decision: int) -> bool:
    missing_type = (decision >> 2) & 3
    if np.isnan(value):
        if missing_type == 2:
            return (decision & 2) > 0
        value = 0.0
    if missing_type == 1 and abs(value) <= 1e-35:
        return (decision & 2) > 0
    return value <= threshold


@nb.njit(cache=True)
def tree_value(trees: tuple, x: np.ndarray) -> float:
    """Sum of the leaf values reached by ``x``."""
    feature, threshold, left, right, decision, leaf, roots = trees
    total = 0.0
    for node in roots:
        while node >= 0:
            go_left = _goes_left(x[feature[node]], threshold[node], decision[node])
            node = left[node] if go_left else right[node]
        total += leaf[~node]
    return total


@nb.njit(cache=True)
def tree_shapley(
    trees: tuple, x: np.ndarray, b: np.ndarray, factorial_: np.ndarray, phi: np.ndarray
) -> None:
    """Add the exact Shapley values of ``S -> f(x on S, b elsewhere)`` to ``phi``.

    Walking down a tree, every feature on a path is either decided identically by ``x`` and ``b``,
    or it commits the path to ``x`` (state 1) or to ``b`` (state 2). A leaf that needs ``p``
    features from ``x`` and ``q`` from ``b`` is a unanimity-type game with closed-form values.
    """
    feature, threshold, left, right, decision, leaf, roots = trees
    state = np.zeros(len(x), np.int8)
    stack_node = np.empty(128, np.int64)
    stack_depth = np.empty(128, np.int64)
    stack_feature = np.empty(128, np.int64)
    path = np.empty(64, np.int64)
    for root in roots:
        stack_node[0], stack_depth[0], stack_feature[0] = root, 0, -1
        top, depth = 1, 0
        while top > 0:
            top -= 1
            node = stack_node[top]
            while depth > stack_depth[top]:
                depth -= 1
                state[path[depth]] = 0
            if stack_feature[top] >= 0:
                path[depth] = stack_feature[top]
                state[stack_feature[top]] = 2
                depth += 1
            while node >= 0:
                j = feature[node]
                for_x = (
                    left[node] if _goes_left(x[j], threshold[node], decision[node]) else right[node]
                )
                for_b = (
                    left[node] if _goes_left(b[j], threshold[node], decision[node]) else right[node]
                )
                if for_x == for_b or state[j] == 1:
                    node = for_x
                elif state[j] == 2:
                    node = for_b
                else:
                    stack_node[top], stack_depth[top], stack_feature[top] = for_b, depth, j
                    top += 1
                    path[depth] = j
                    state[j] = 1
                    depth += 1
                    node = for_x
            value = leaf[~node]
            p = 0
            for i in range(depth):
                p += state[path[i]] == 1
            q = depth - p
            for i in range(depth):
                if state[path[i]] == 1:
                    phi[path[i]] += value * factorial_[p - 1] * factorial_[q] / factorial_[p + q]
                else:
                    phi[path[i]] -= value * factorial_[p] * factorial_[q - 1] / factorial_[p + q]
        while depth > 0:
            depth -= 1
            state[path[depth]] = 0


def _shapley_of_game(worth: np.ndarray) -> np.ndarray:
    """Shapley values of a small game given by its worth for every subset bit mask."""
    n = int(np.log2(len(worth)))
    out = np.zeros(n)
    for player in range(n):
        for subset in range(len(worth)):
            if not subset >> player & 1:
                size = bin(subset).count("1")
                weight = FACTORIAL[size] * FACTORIAL[n - size - 1] / FACTORIAL[n]
                out[player] += weight * (worth[subset | 1 << player] - worth[subset])
    return out


def _guarded(parts: np.ndarray, total: float) -> np.ndarray:
    """Shares of ``total`` carried by ``parts``.

    Proportional shares explode when large parts of opposite sign nearly cancel. In that case the
    total is assigned to the parts that point in the direction of the net change.
    """
    size = np.abs(parts).sum()
    if size == 0:
        return np.zeros_like(parts)
    if size <= GUARD * abs(total):
        return parts / total
    aligned = np.maximum(parts * (np.sign(total) or 1.0), 0)
    return aligned / aligned.sum() if aligned.sum() > 0 else np.abs(parts) / size
