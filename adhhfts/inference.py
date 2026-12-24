"""Section 3.3: rule induction, exact neighborhood selection and local inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import softmax

from .gating import Forecast, reconstruct
from .representation import (
    EPS,
    Geometry,
    Labels,
    Pair,
    Panel,
    Parameters,
    decode,
    encode,
    linguistic_index,
)


@dataclass(frozen=True)
class RuleBase:
    """Unique left-hand sides and empirical consequent probabilities in group order."""

    groups: np.ndarray
    probabilities: np.ndarray
    target_scale: float


def fit_rules(panel: Panel, labels: Labels, geometry: Geometry) -> RuleBase:
    """Eqs. (16)-(17). Only complete antecedents with mature outcomes may vote."""
    fit = labels.ready <= geometry.cutoff
    origins = labels.origins[fit]
    usable = geometry.valid[origins]
    history = geometry.codes[origins[usable]]
    K = geometry.K
    if not len(history):
        return RuleBase(history, np.empty((0, 2 * K + 1)), 0.0)

    # Identify full ordered tuples and assign group IDs by first occurrence.
    # The ID is also the deterministic secondary key for equal distances.
    _, first, inverse = np.unique(history, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    groups = history[first[order]]
    ids = np.argsort(order)[inverse.ravel()]

    base = panel.base[origins[usable]]
    returns = (labels.actual[fit][usable] - base) / base
    centered = returns - returns.mean()
    scale = float(np.mean(np.abs(centered)))
    if scale <= EPS:
        scale = 1.0
    states = linguistic_index(centered, scale, K)
    counts = np.zeros((len(groups), 2 * K + 1), dtype=np.int64)
    np.add.at(counts, (ids, states + K), 1)
    return RuleBase(groups, counts / counts.sum(axis=1, keepdims=True), scale)


def _distances(differences: np.ndarray, z1: float, denominator: int) -> np.ndarray:
    """Eqs. (6) and (18). The primary-index penalty enters exactly once per lag."""
    order = differences.shape[-2]
    left, right, primary = np.square(differences).sum(axis=-2).T
    square = float(denominator**2)
    semantic = z1 * (left / square) / order + (1 - z1) * (right / square) / order
    return np.sqrt(semantic + primary / (square * order))


def neighborhood(
    queries: np.ndarray, groups: np.ndarray, z1: float, denominator: int, neighbors: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Find distinct rule groups and the median positive leave-one-out distance.

    A Euclidean embedding retrieves candidates. Expand ties across the kth
    boundary, then rank by the exact symbolic distance and group ID.
    """
    weights = np.array([np.sqrt(z1), np.sqrt(1 - z1), 1.0]) / denominator

    def coordinates(codes):
        return (codes * weights).reshape(len(codes), -1)

    tree = cKDTree(coordinates(groups))
    reference = np.nan
    if len(groups) > 1:
        _, peers = tree.query(tree.data, k=2)
        nearest = _distances(groups - groups[peers[:, 1]], z1, denominator)
        positive = nearest[nearest > EPS]
        if positive.size:
            reference = float(np.median(positive))

    k = min(neighbors, len(groups))
    points = coordinates(queries)
    ranks = list(range(1, min(k + 1, len(groups)) + 1))
    approx, indices = tree.query(points, k=ranks)
    candidates = list(indices[:, :k])
    if k < len(groups):
        tied = np.flatnonzero(approx[:, k] - approx[:, k - 1] <= EPS)
        if tied.size:
            extra = tree.query_ball_point(points[tied], approx[tied, k - 1] + EPS)
            for i, ids in zip(tied, extra):
                candidates[i] = np.asarray(ids, dtype=np.intp)

    sizes = np.fromiter(map(len, candidates), dtype=np.intp)
    row = np.repeat(np.arange(len(queries)), sizes)
    col = np.concatenate(candidates)
    exact = _distances(queries[row] - groups[col], z1, denominator)
    sorted_ids = np.lexsort((col, exact, row))
    start = np.cumsum(sizes) - sizes
    take = sorted_ids[start[:, None] + np.arange(k)]
    return col[take], exact[take], reference


def infer(
    panel: Panel,
    labels: Labels,
    geometry: Geometry,
    origins: np.ndarray,
    params: Parameters,
    cutoff: int,
    *,
    neighbors: int,
) -> Forecast:
    """Apply one frozen rule base to queries strictly after the fitting cutoff."""
    if geometry.cutoff != cutoff:
        raise ValueError("Encoding and rule induction require the same cutoff.")
    if not isinstance(neighbors, (int, np.integer)) or neighbors < 1:
        raise ValueError("The number of rule groups must be a positive integer.")
    origins = np.asarray(origins)
    if (
        origins.ndim != 1
        or not origins.size
        or origins.dtype.kind not in "iu"
        or np.any(origins <= cutoff)
        or np.any(origins >= len(panel.base))
    ):
        raise ValueError("Provide one or more integer origins after the cutoff on this panel.")

    rules = fit_rules(panel, labels, geometry)
    valid = geometry.valid[origins] & bool(len(rules.groups))
    distribution = np.empty((0, 2 * geometry.K + 1))
    mean_distance = np.empty(0)
    reference = np.nan
    used = 0
    if valid.any():
        selected, distances, reference = neighborhood(
            geometry.codes[origins[valid]],
            rules.groups,
            params.z1,
            geometry.K * geometry.q,
            neighbors,
        )
        used = selected.shape[1]
        # Eq. (19). Support is already accounted for within each group.
        if np.isfinite(reference) and reference > EPS:
            weights = softmax(-params.lambda_D * distances / reference, axis=1)
        else:
            tied = distances == distances.min(axis=1, keepdims=True)
            weights = tied / tied.sum(axis=1, keepdims=True)
        distribution = np.einsum("ijk,ij->ik", rules.probabilities[selected], weights)
        mean_distance = (weights * distances).sum(axis=1)

    return reconstruct(
        panel.base[origins],
        valid,
        distribution,
        mean_distance,
        reference,
        rules.target_scale,
        used,
        params,
    )


def forecast(
    panel: Panel,
    labels: Labels,
    pair: Pair,
    params: Parameters,
    cutoff: int,
    origins: np.ndarray,
    *,
    K: int,
    q: int,
    neighbors: int,
) -> Forecast:
    """Refit at a specified cutoff and predict one horizon at all supplied origins."""
    geometry = encode(panel, pair, params, cutoff, K=K, q=q)
    return infer(panel, labels, geometry, origins, params, cutoff, neighbors=neighbors)


def validation_objective(
    panel: Panel,
    labels: Labels,
    pair: Pair,
    cutoff: int,
    validation_end: int,
    *,
    K: int,
    q: int,
    neighbors: int,
    units_per_price: float,
) -> Callable[[np.ndarray], tuple[float, float, float]]:
    """Eq. (24). Bind validation losses and the fallback rate to an ordered pair.

    units_per_price is the number of input units per reported price unit.
    Only targets available by validation_end enter the objective.
    """
    if not np.isfinite(units_per_price) or units_per_price <= 0:
        raise ValueError("Supply a positive price-unit conversion factor.")
    if not cutoff < validation_end < len(panel.base):
        raise ValueError("Validation must end after fitting and within the panel.")
    use = (labels.origins > cutoff) & (labels.ready <= validation_end)
    if not use.any():
        raise ValueError("No mature validation targets.")
    origins, actual = labels.origins[use], labels.actual[use]

    def evaluate(position):
        params = decode(panel, pair, position)
        result = forecast(
            panel, labels, pair, params, cutoff, origins, K=K, q=q, neighbors=neighbors
        )
        error = actual - result.price
        mape = float(np.mean(np.abs(error / actual)) * 100)
        rmse = float(np.sqrt(np.mean(error * error))) / units_per_price
        return mape, rmse, float(result.fallback.mean())

    return evaluate
