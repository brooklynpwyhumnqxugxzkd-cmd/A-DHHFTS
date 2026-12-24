"""Q-learning enhanced multi-objective APO (Section 3.5, Algorithm 1).

The evaluation callback fits a candidate and scores the validation sample.
The bounded archive guides the controller. The final compromise is selected
from the complete evaluation history, independently of archive truncation.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral

import numpy as np

_EPS = 1e-12
Evaluator = Callable[[np.ndarray], tuple[float, float, float]]


@dataclass(frozen=True)
class SearchSettings:
    """Search budget and Q-learning controls, supplied by the caller.

    Exploration gives the initial and final epsilon. Actions are ordered
    pairs of (ranked peer count, maximum dormancy/reproduction fraction).
    The reference point uses one coordinate on both normalized axes.
    Reward weights multiply hypervolume gain, ideal-point progress, archive
    renewal and the fallback penalty, in that order. Supply the penalty as
    a nonnegative magnitude.
    """

    population: int
    iterations: int
    archive_size: int
    learning_rate: float
    discount: float
    exploration: tuple[float, float]
    actions: tuple[tuple[int, float], ...]
    risk_threshold: float
    improvement_tol: float
    reference_point: float
    hv_gain_scale: float
    reward_weights: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        sizes = self.population, self.iterations, self.archive_size
        if any(not isinstance(n, Integral) or n < 1 for n in sizes):
            raise ValueError("Population, iterations and archive size must be positive integers.")
        if len(self.exploration) != 2 or len(self.reward_weights) != 4:
            raise ValueError("Specify two exploration endpoints and four reward weights.")
        rates = self.learning_rate, self.discount, self.risk_threshold, *self.exploration
        if not all(0 <= value <= 1 for value in rates):
            raise ValueError("Learning, discount, risk and exploration rates must lie in [0, 1].")
        scales = self.improvement_tol, self.hv_gain_scale, *self.reward_weights
        if not all(math.isfinite(v) and v >= 0 for v in scales):
            raise ValueError("Tolerances, gain scale and weights must be finite and nonnegative.")
        if not math.isfinite(self.reference_point) or self.reference_point <= 1:
            raise ValueError("The reference point must lie beyond the normalized unit square.")
        for peers, fraction in self.actions:
            if not isinstance(peers, Integral) or peers < 1 or not 0 <= fraction <= 1:
                raise ValueError(
                    "Each action needs a positive peer count and a fraction in [0, 1]."
                )
        if not any(2 * peers < self.population for peers, _ in self.actions):
            raise ValueError("No action is admissible for this population size.")


@dataclass(frozen=True)
class SearchResult:
    """Selected vector and final Pareto front, with zero-based evaluation indices."""

    position: np.ndarray
    objectives: np.ndarray
    index: int
    front_indices: np.ndarray
    front_positions: np.ndarray
    front_objectives: np.ndarray


def pareto_compromise(objectives: np.ndarray) -> tuple[np.ndarray, int]:
    """Return front indices and the selected index into the full N x 2 input.

    Rows must be in evaluation order, with both losses minimized. Equal
    objectives and equal distances to the ideal favor the earlier evaluation.
    """
    data = np.asarray(objectives, dtype=float)
    if data.ndim != 2 or data.shape[1] != 2 or len(data) == 0 or not np.isfinite(data).all():
        raise ValueError("Expected a nonempty finite matrix of paired objectives.")
    order = np.lexsort((np.arange(len(data)), data[:, 1], data[:, 0]))
    second = data[order, 1]
    front = order[second < np.r_[np.inf, np.minimum.accumulate(second[:-1])]]
    values = data[front]
    lo = values.min(axis=0)
    span = values.max(axis=0) - lo
    scaled = np.divide(values - lo, span, out=np.zeros_like(values), where=span > 0)
    distance = np.linalg.norm(scaled, axis=1)
    return front, int(front[np.lexsort((front, distance))[0]])


@dataclass
class _Member:
    index: int
    position: np.ndarray
    losses: np.ndarray
    fallback: float
    rank: int = 0
    crowding: float = 0.0
    ideal: float = 0.0

    def priority(self) -> tuple[int, float, float, int]:
        return self.rank, -self.crowding, self.ideal, self.index


def _crowding(front: list[_Member]) -> None:
    for item in front:
        item.crowding = math.inf if len(front) <= 2 else 0.0
    if len(front) <= 2:
        return
    for j in range(2):
        ordered = sorted(front, key=lambda m: (m.losses[j], m.index))
        span = ordered[-1].losses[j] - ordered[0].losses[j]
        if span <= _EPS:
            continue
        ordered[0].crowding = ordered[-1].crowding = math.inf
        for left, mid, right in zip(ordered, ordered[1:], ordered[2:]):
            mid.crowding += float((right.losses[j] - left.losses[j]) / span)


def _rank(members: list[_Member]) -> list[list[_Member]]:
    """Rank the current pool and measure crowding separately on each front."""
    data = np.stack([m.losses for m in members])
    left, right = data[:, None, :], data[None, :, :]
    dominates = np.all(left <= right + _EPS, axis=2) & np.any(left < right - _EPS, axis=2)
    counts = dominates.sum(axis=0)
    indices = np.flatnonzero(counts == 0).tolist()
    fronts = []
    while indices:
        front = [members[i] for i in indices]
        _crowding(front)
        following = []
        for i in indices:
            members[i].rank = len(fronts)
            affected = np.flatnonzero(dominates[i])
            counts[affected] -= 1
            following.extend(affected[counts[affected] == 0].tolist())
        fronts.append(front)
        indices = following
    lo = data.min(axis=0)
    span = data.max(axis=0) - lo
    scaled = np.where(span > _EPS, (data - lo) / (span + _EPS), 0.0)
    for member, row in zip(members, scaled):
        member.ideal = float(np.linalg.norm(row))
    return fronts


def _survivors(pool: list[_Member], size: int) -> list[_Member]:
    survivors = []
    for front in _rank(pool):
        room = size - len(survivors)
        if room < len(front):
            survivors.extend(sorted(front, key=_Member.priority)[:room])
            break
        survivors.extend(front)
    return survivors


def _unique(front: list[_Member]) -> list[_Member]:
    """Keep the first visit to a vector and break loss ties by vector order."""
    ordered = sorted(front, key=lambda m: m.index)
    x = np.stack([m.position for m in ordered])
    y = np.stack([m.losses for m in ordered])
    duplicate = np.all(np.abs(x[:, None] - x[None, :]) <= _EPS, axis=2)
    tied = np.all(np.abs(y[:, None] - y[None, :]) <= _EPS, axis=2)
    keep = []
    for i, m in enumerate(ordered):
        if any(duplicate[i, j] for j in keep):
            continue
        other = next((j for j in keep if tied[i, j]), None)
        if other is not None:
            if tuple(m.position) >= tuple(ordered[other].position):
                continue
            keep.remove(other)
        keep.append(i)
    return [ordered[i] for i in keep]


def _archive(pool: list[_Member], capacity: int) -> list[_Member]:
    front = _unique(_rank(pool)[0])
    if len(front) > capacity:
        _rank(front)
        endpoints = {
            min(front, key=lambda m: (sign * m.losses[j], m.index)).index
            for j in range(2)
            for sign in (-1, 1)
        }
        extreme = [m for m in front if m.index in endpoints]
        interior = [m for m in front if m.index not in endpoints]
        front = (extreme + sorted(interior, key=_Member.priority))[:capacity]
    _rank(front)
    return sorted(front, key=lambda m: m.index)


def _offspring(
    population: list[_Member],
    iteration: int,
    iterations: int,
    action: tuple[int, float],
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply the four APO behaviors to the population in fitness order."""
    ranked = sorted(population, key=_Member.priority)
    peers, fraction = action
    x = np.stack([m.position for m in ranked])
    n, dim = x.shape
    fitness = np.asarray([1.0 + m.rank + m.ideal for m in ranked])
    proportion = fraction * rng.random()
    cycle = 1 + math.cos(math.pi * iteration / iterations)
    special = set(rng.choice(n, size=math.ceil(n * proportion), replace=False).tolist())
    children = np.empty_like(x)
    for r in range(n):
        step = rng.random() * cycle
        rank_fraction = (r + 1) / n
        if r in special:
            dormancy = 0.5 * (1 + math.cos((1 - rank_fraction) * math.pi))
            if dormancy > rng.random():
                candidate = lower + rng.random(dim) * (upper - lower)
            else:
                # Reproduction perturbs a randomly selected coordinate subset.
                mask = np.zeros(dim)
                count = max(1, math.ceil(dim * rng.random()))
                mask[rng.choice(dim, size=count, replace=False)] = 1
                sign = -1 if rng.random() < 0.5 else 1
                step_size = sign * rng.random()
                candidate = x[r] + step_size * (lower + rng.random(dim) * (upper - lower)) * mask
        else:
            # Both feeding modes share a drift from ranked neighboring pairs.
            mask = np.zeros(dim)
            count = max(1, math.ceil(dim * (r + 1) / n))
            mask[rng.choice(dim, size=count, replace=False)] = 1
            drift = np.zeros(dim)
            for k in range(1, peers + 1):
                better, worse = max(0, r - k), min(n - 1, r + k)
                weight = math.exp(-abs(fitness[better] / (fitness[worse] + _EPS)))
                drift += weight * (x[better] - x[worse])
            drift /= peers
            if rng.random() < 0.5 * cycle:
                # Autotrophic foraging follows another population member.
                neighbor = x[rng.choice([j for j in range(n) if j != r])]
            else:
                # Heterotrophic foraging probes a shrinking local neighborhood.
                sign = np.where(rng.random(dim) < 0.5, -1.0, 1.0)
                neighbor = (1 + sign * rng.random(dim) * (1 - iteration / iterations)) * x[r]
            candidate = x[r] + step * (neighbor - x[r] + drift) * mask
        children[r] = np.clip(candidate, lower, upper)
    return children


def _hypervolume(points: np.ndarray, reference: float) -> float:
    """Sweep a two-dimensional minimization front from left to right."""
    area, best = 0.0, reference
    for x, y in points[np.argsort(points[:, 0], kind="stable")]:
        if y < best:
            area += max(0.0, reference - x) * max(0.0, best - y)
            best = y
    return float(area)


def _transition(
    before: list[_Member],
    after: list[_Member],
    offspring: list[_Member],
    settings: SearchSettings,
) -> tuple[int, float]:
    """Use a shared scale for both archives when measuring progress."""
    pool = np.stack([m.losses for m in before + offspring])
    lo, span = pool.min(axis=0), np.ptp(pool, axis=0)

    def indicators(archive: list[_Member]) -> tuple[float, float]:
        data = np.stack([m.losses for m in archive])
        scaled = np.where(span > _EPS, (data - lo) / (span + _EPS), 0.0)
        return _hypervolume(scaled, settings.reference_point), float(
            np.min(np.linalg.norm(scaled, axis=1))
        )

    old_hv, old_distance = indicators(before)
    new_hv, new_distance = indicators(after)
    gain = new_hv - old_hv
    progress = old_distance - new_distance
    fallback = float(np.mean([m.fallback for m in offspring]))
    improving = max(gain, progress) > settings.improvement_tol
    finite = [m.crowding for m in after if math.isfinite(m.crowding)]
    diverse = (
        len(after) >= 3
        and np.all(np.ptp([m.losses for m in after], axis=0) > _EPS)
        and len(finite) > 0
        and np.median(finite) > 0
    )
    state = 4 * (not improving) + 2 * (not diverse) + int(fallback > settings.risk_threshold)
    additions = len({m.index for m in after} - {m.index for m in before})
    hv_weight, ideal_weight, renewal_weight, penalty = settings.reward_weights
    reward = (
        hv_weight * np.clip(settings.hv_gain_scale * gain, -1, 1)
        + ideal_weight * np.clip(progress, -1, 1)
        + renewal_weight * min(1, additions / settings.population)
        - penalty * fallback
    )
    return state, float(reward)


def optimize(
    evaluate: Evaluator,
    bounds: np.ndarray,
    settings: SearchSettings,
    rng: np.random.Generator,
) -> SearchResult:
    """Minimize validation MAPE (%) and RMSE with QLE-MOAPO.

    Provide one (lower, upper) row per active parameter. For each candidate,
    evaluate(position) must return MAPE in percent, RMSE in consistent units
    and the fraction of validation predictions that used a fallback. This
    fraction affects Q-learning only. Every evaluation enters the final pool.
    """
    bounds = np.asarray(bounds, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2 or len(bounds) == 0:
        raise ValueError("Expected a nonempty matrix of lower and upper bounds.")
    lower, upper = bounds.T
    if not np.isfinite(bounds).all() or np.any(lower > upper):
        raise ValueError("Bounds must be finite and ordered.")
    history: list[_Member] = []

    def score(position: np.ndarray) -> _Member:
        mape, rmse, rate = evaluate(position.copy())
        losses = np.array([mape, rmse], dtype=float)
        if losses.shape != (2,) or not np.isfinite(losses).all() or np.any(losses < 0):
            raise ValueError("Validation losses must be finite nonnegative scalars.")
        if not 0 <= rate <= 1:
            raise ValueError("Fallback rate must be in [0, 1].")
        member = _Member(len(history), position, losses, float(rate))
        history.append(member)
        return member

    size, rounds = settings.population, settings.iterations
    initial = lower + rng.random((size, len(lower))) * (upper - lower)
    population = [score(row) for row in initial]
    archive = _archive(population, settings.archive_size)
    q = np.zeros((8, len(settings.actions)))
    actions = [i for i, (peers, _) in enumerate(settings.actions) if 2 * peers < size]
    state = 3  # Initial state in Algorithm 1.
    start, end = settings.exploration

    for iteration in range(1, rounds + 1):
        _rank(population)
        epsilon = start + (end - start) * (iteration - 1) / max(1, rounds - 1)
        if rng.random() < epsilon:
            action = int(rng.choice(actions))
        else:
            action = actions[int(np.argmax(q[state, actions]))]
        candidates = _offspring(
            population, iteration, rounds, settings.actions[action], lower, upper, rng
        )
        offspring = [score(row) for row in candidates]
        population = _survivors(population + offspring, size)
        before = archive
        archive = _archive(before + offspring, settings.archive_size)
        next_state, reward = _transition(before, archive, offspring, settings)
        target = reward + settings.discount * np.max(q[next_state, actions])
        q[state, action] += settings.learning_rate * (target - q[state, action])
        state = next_state

    losses = np.stack([m.losses for m in history])
    front, selected = pareto_compromise(losses)
    return SearchResult(
        position=history[selected].position.copy(),
        objectives=losses[selected].copy(),
        index=selected,
        front_indices=front,
        front_positions=np.stack([history[i].position for i in front]),
        front_objectives=losses[front],
    )
