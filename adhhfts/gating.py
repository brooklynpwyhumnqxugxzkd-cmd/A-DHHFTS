"""Section 3.4: reliability of a local rule prediction and price reconstruction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import xlogy

from .representation import EPS, Parameters


@dataclass(frozen=True)
class Forecast:
    """Query-level outputs, plus two aggregate quantities for PSRU."""

    price: np.ndarray
    gate: np.ndarray
    fallback: np.ndarray
    raw_return: np.ndarray
    distance: np.ndarray
    entropy: np.ndarray
    consistency: float
    support: float


def gate_values(
    distance: np.ndarray, entropy: np.ndarray, reference: float, params: Parameters
) -> np.ndarray:
    """Eqs. (20)-(22). Combine matching confidence with state consistency."""
    if np.isfinite(reference) and reference > EPS:
        matching = np.exp(-params.lambda_D * distance / reference)
    else:
        matching = (distance <= EPS).astype(float)
    consistency = np.clip(1 - entropy, 0, 1) ** params.lambda_E
    return params.g_min + (1 - params.g_min) * (matching * consistency)


def reconstruct(
    base: np.ndarray,
    valid: np.ndarray,
    distribution: np.ndarray,
    mean_distance: np.ndarray,
    reference: float,
    target_scale: float,
    group_count: int,
    params: Parameters,
) -> Forecast:
    """Eq. (23). Local quantities are supplied only for queries with valid rules."""
    price = base.copy()
    gate = np.zeros(len(base))
    raw = np.zeros(len(base))
    distance = np.full(len(base), np.nan)
    entropy = np.full(len(base), np.nan)
    consistency = 0.0
    if valid.any():
        states = distribution.shape[1]
        distance[valid] = mean_distance
        entropy[valid] = -xlogy(distribution, distribution).sum(axis=1) / np.log(states)
        gate[valid] = gate_values(mean_distance, entropy[valid], reference, params)
        centers = np.arange(states, dtype=float) - states // 2
        raw[valid] = (distribution @ centers) * target_scale
        price[valid] *= 1 + gate[valid] * raw[valid]
        # Missing queries contribute zero to the full forward-fold average.
        consistency = float(np.sum(1 - entropy[valid]) / len(base))

    fallback = ~valid | ~np.isfinite(price) | (price <= 0)
    price[fallback] = base[fallback]
    gate[fallback] = 0.0
    support = float(valid.mean()) if group_count >= 2 else 0.0
    return Forecast(price, gate, fallback, raw, distance, entropy, consistency, support)
