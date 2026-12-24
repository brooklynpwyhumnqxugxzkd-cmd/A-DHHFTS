"""Section 3.2: projected screening based on rule utility (PSRU)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr

from .inference import infer
from .representation import EPS, Geometry, Labels, Pair, Panel, Parameters, encode

_Fold = tuple[int, np.ndarray]
_NONZERO_TOL = 1e-10


@dataclass(frozen=True)
class Candidate:
    """Forward scores for one ordered channel pair. MAPE is in percent."""

    pair: Pair
    mape: float
    directional_accuracy: float
    consistency: float
    redundancy: float
    support: float
    adjustment_rate: float
    amplitude_ratio: float
    n_origins: int

    @property
    def objectives(self) -> tuple[float, ...]:
        """The four minimization objectives of Eq. (11)."""
        return self.mape, 1 - self.directional_accuracy, 1 - self.consistency, self.redundancy

    @property
    def preference(self) -> tuple:
        """Eq. (15). Adjustment frequency is diagnostic only."""
        return (
            self.mape,
            -self.directional_accuracy,
            -self.consistency,
            -self.support,
            self.redundancy,
            abs(self.amplitude_ratio - 1),
            *self.pair,
        )


@dataclass(frozen=True)
class ScreeningResult:
    """All evaluated candidates and the nondominated set in preference order."""

    candidates: tuple[Candidate, ...]
    frontier: tuple[Candidate, ...]

    @property
    def pair(self) -> Pair:
        """Selected pair, preserving the channel order used in inference."""
        return self.frontier[0].pair


def _forward_folds(
    labels: Labels, cutoff: int, n_folds: int, initial_fraction: float
) -> Iterator[_Fold]:
    """Yield an inclusive fitting cutoff and the shared assessment rows per fold."""
    end = cutoff + 1
    if not 0 < initial_fraction < 1 or n_folds < 1:
        raise ValueError("Use a positive fold count and an initial fraction in (0, 1).")
    start = int(end * initial_fraction)
    if start < 1 or end - start < n_folds:
        raise ValueError("Insufficient history for the requested warm-up and folds.")
    bounds = np.linspace(start, end, n_folds + 1, dtype=int)
    for first, stop in zip(bounds[:-1], bounds[1:]):
        rows = np.flatnonzero(
            (labels.origins >= first) & (labels.origins < stop) & (labels.ready < stop)
        )
        if not len(rows):
            raise ValueError(f"No outcomes mature within the fold [{first}, {stop}).")
        yield int(first - 1), rows


def _rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 2 or np.ptp(x[keep]) == 0 or np.ptp(y[keep]) == 0:
        return np.nan
    return abs(float(spearmanr(x[keep], y[keep])[0]))


def _redundancy(geometry: Geometry, cutoff: int) -> float:
    """Measure redundancy at the origin of each valid fitting window."""
    rows = np.flatnonzero(geometry.valid[: cutoff + 1])
    rho = _rank_correlation(*(x[rows, -1] for x in geometry.projected))
    if not np.isfinite(rho):
        # A constant modifier can still come from a varying continuous signal.
        rho = _rank_correlation(*(x[: cutoff + 1] for x in geometry.signals))
    return rho if np.isfinite(rho) else 1.0


def _score_pair(
    panel: Panel,
    labels: Labels,
    pair: Pair,
    folds: tuple[_Fold, ...],
    params: Parameters,
    K: int,
    q: int,
    neighbors: int,
) -> Candidate:
    scores, redundancies, predicted, observed, sizes = [], [], [], [], []
    for cut, rows in folds:
        origins = labels.origins[rows]
        geometry = encode(panel, pair, params, cut, K=K, q=q)
        result = infer(panel, labels, geometry, origins, params, cut, neighbors=neighbors)
        base, actual = panel.base[origins], labels.actual[rows]
        adjustment = result.price - base
        change = actual - base
        # Eqs. (12)-(14) include fallback origins in the denominator.
        scores.append(
            (
                100 * np.mean(np.abs((actual - result.price) / actual)),
                np.mean(np.sign(adjustment) == np.sign(change)),
                result.consistency,
                result.support,
                np.mean(np.abs(adjustment) > _NONZERO_TOL),
            )
        )
        redundancies.append(_redundancy(geometry, cut))
        predicted.append(np.abs(adjustment).sum())
        observed.append(np.abs(change).sum())
        sizes.append(len(rows))

    # Each assessed origin has equal weight. Redundancy is averaged over folds.
    mape, accuracy, consistency, support, adjustment_rate = (
        float(np.average(values, weights=sizes)) for values in zip(*scores)
    )
    return Candidate(
        pair=pair,
        mape=mape,
        directional_accuracy=accuracy,
        consistency=consistency,
        redundancy=float(np.mean(redundancies)),
        support=support,
        adjustment_rate=adjustment_rate,
        amplitude_ratio=float(np.sum(predicted) / (np.sum(observed) + EPS)),
        n_origins=sum(sizes),
    )


def _select(candidates: tuple[Candidate, ...]) -> ScreeningResult:
    """Apply Pareto dominance to every pair before breaking ties."""
    objectives = np.asarray([c.objectives for c in candidates])
    diagnostics = [(c.support, c.amplitude_ratio) for c in candidates]
    if not np.isfinite(objectives).all() or not np.isfinite(diagnostics).all():
        raise ValueError("Channel screening requires finite scores.")
    a, b = objectives[:, None], objectives[None, :]
    dominates = np.all(a <= b + EPS, axis=-1) & np.any(a < b - EPS, axis=-1)
    front = [candidates[i] for i in np.flatnonzero(~dominates.any(axis=0))]
    if not front:
        raise ValueError("No nondominated channel pair was identified.")
    return ScreeningResult(candidates, tuple(sorted(front, key=lambda c: c.preference)))


def screen(
    panel: Panel,
    labels: Labels,
    cutoff: int,
    params: Parameters,
    *,
    K: int,
    q: int,
    neighbors: int,
    n_folds: int,
    initial_fraction: float,
) -> ScreeningResult:
    """Select two channels for one horizon using training observations through cutoff.

    Channel order follows the panel mapping. Supply fixed parameters covering
    all channel types. Each fold uses the same inference procedure as forecasting,
    with rules fitted only to labels available before that fold begins.
    """
    if not all(isinstance(v, (int, np.integer)) for v in (cutoff, n_folds)):
        raise TypeError("The cutoff and fold count must be integers.")
    if not 0 <= cutoff < len(panel.base):
        raise ValueError("The training cutoff must be a valid panel index.")
    if len(panel.channels) < 2:
        raise ValueError("PSRU requires at least two candidate channels.")
    folds = tuple(_forward_folds(labels, cutoff, n_folds, initial_fraction))
    candidates = tuple(
        _score_pair(panel, labels, pair, folds, params, K, q, neighbors)
        for pair in combinations(panel.channels, 2)
    )
    return _select(candidates)
