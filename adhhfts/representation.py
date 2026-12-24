"""Section 3.1: causal scales, temporal aggregation and ordered semantic pairs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

import numpy as np

EPS = 1e-12  # Numerical zero for scales and denominators.
Pair = tuple[str, str]


@dataclass(frozen=True)
class Channel:
    """An aligned signal, or a matrix of eligible releases from newest to oldest."""

    values: np.ndarray
    frequency: Literal["daily", "monthly", "weekly"]

    def __post_init__(self):
        if self.frequency not in ("daily", "monthly", "weekly"):
            raise ValueError("Unknown channel frequency.")
        x = np.asarray(self.values, dtype=float)
        ndim = 1 if self.frequency == "daily" else 2
        if x.ndim != ndim or not x.size or np.isinf(x).any():
            raise ValueError("Supply a daily vector or a lag matrix with NaN for missing values.")
        object.__setattr__(self, "values", x)


@dataclass(frozen=True)
class Panel:
    """Common origin axis for prices, point-in-time return windows and channels.

    Row t of relative contains the m one-step changes known at t, oldest first.
    When historical values can be revised, supply the as-of mean absolute scale
    for each origin separately. No future revision may enter an earlier row.
    """

    base: np.ndarray
    relative: np.ndarray
    channels: Mapping[str, Channel]
    price_scale: np.ndarray | None = None

    def __post_init__(self):
        base = np.asarray(self.base, dtype=float)
        windows = np.asarray(self.relative, dtype=float)
        if base.ndim != 1 or not base.size or not np.all(np.isfinite(base) & (base > 0)):
            raise ValueError("Origin prices must be finite and positive.")
        if (
            windows.ndim != 2
            or windows.shape[0] != base.size
            or not windows.shape[1]
            or np.isinf(windows).any()
        ):
            raise ValueError("Expected a T by m matrix of changes, with NaN for missing values.")
        if any(len(c.values) != base.size for c in self.channels.values()):
            raise ValueError("Channels and prices must have the same origin axis.")
        scale = (
            causal_scale(windows[:, -1])
            if self.price_scale is None
            else np.asarray(self.price_scale, dtype=float)
        )
        if scale.shape != base.shape or not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError("Supply one finite positive as-of scale per origin.")
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "relative", windows)
        object.__setattr__(self, "price_scale", scale)


@dataclass(frozen=True)
class Labels:
    """Available targets for one horizon, indexed by origin and maturity time."""

    origins: np.ndarray
    ready: np.ndarray
    actual: np.ndarray

    def __post_init__(self):
        origins, ready = np.asarray(self.origins), np.asarray(self.ready)
        actual = np.asarray(self.actual, dtype=float)
        if origins.ndim != 1 or ready.shape != origins.shape or actual.shape != origins.shape:
            raise ValueError("The three label vectors must have the same length.")
        if any(v.size and v.dtype.kind not in "iu" for v in (origins, ready)):
            raise TypeError("Origins and maturity times must be integer indices.")
        if np.any(origins < 0) or np.any(origins[1:] <= origins[:-1]) or np.any(ready <= origins):
            raise ValueError("Use unique increasing origins with strictly later label maturity.")
        if not np.all(np.isfinite(actual) & (actual > 0)):
            raise ValueError("Supply only observed, finite, positive targets.")
        object.__setattr__(self, "origins", origins.astype(np.intp, copy=False))
        object.__setattr__(self, "ready", ready.astype(np.intp, copy=False))
        object.__setattr__(self, "actual", actual)


@dataclass(frozen=True)
class Parameters:
    """Parameters for a single ordered pair. Each frequency shares one shape pair."""

    z1: float
    lambda_D: float
    lambda_E: float
    g_min: float
    monthly: tuple[float, float] | None = None
    weekly: tuple[float, float] | None = None

    def __post_init__(self):
        if not (0 <= self.z1 <= 1 and 0 <= self.g_min <= 1):
            raise ValueError("The channel weight and gate floor must lie in [0, 1].")
        for rate in (self.lambda_D, self.lambda_E):
            if not np.isfinite(rate) or rate < 0:
                raise ValueError("Confidence rates must be finite and nonnegative.")


def parameter_names(panel: Panel, pair: Pair) -> tuple[str, ...]:
    """Coordinates used by the optimizer, in the order associated with the pair."""
    if len(pair) != 2 or pair[0] == pair[1]:
        raise ValueError("Select two distinct channel identifiers, in order.")
    active = {panel.channels[name].frequency for name in pair}
    names = ["z1"]
    for kind in ("monthly", "weekly"):
        if kind in active:
            names.extend((kind + "_a", kind + "_b"))
    return (*names, "lambda_D", "lambda_E", "g_min")


def decode(panel: Panel, pair: Pair, position: np.ndarray) -> Parameters:
    """Map an active search vector to the corresponding model parameters."""
    names = parameter_names(panel, pair)
    if np.shape(position) != (len(names),):
        raise ValueError(f"Expected coordinates {names}.")
    p = dict(zip(names, map(float, position)))
    shapes = {f: (p[f + "_a"], p[f + "_b"]) for f in ("monthly", "weekly") if f + "_a" in p}
    return Parameters(p["z1"], p["lambda_D"], p["lambda_E"], p["g_min"], **shapes)


def beta_weights(length: int, a: float, b: float) -> np.ndarray:
    """Eq. (7). Evaluate the beta kernel at bin midpoints in log space."""
    if length < 1 or not (np.isfinite([a, b]).all() and a > 0 and b > 0):
        raise ValueError("A beta kernel requires a positive length and positive shapes.")
    x = (np.arange(1, length + 1) - 0.5) / length
    log_w = (a - 1) * np.log(x) + (b - 1) * np.log(1 - x)
    w = np.exp(log_w - log_w.max())
    return w / w.sum()


def aggregate(channel: Channel, params: Parameters) -> np.ndarray:
    """Keep missing release windows missing so they can trigger the fallback."""
    if channel.frequency == "daily":
        return channel.values
    shape = getattr(params, channel.frequency)
    if shape is None:
        raise ValueError(f"Missing beta shapes for the {channel.frequency} channel.")
    return channel.values @ beta_weights(channel.values.shape[1], *shape)


def causal_scale(values: np.ndarray) -> np.ndarray:
    """Expanding mean absolute value of observed entries, with a unit safeguard."""
    x = np.asarray(values, dtype=float)
    observed = np.isfinite(x)
    sums = np.cumsum(np.where(observed, np.abs(x), 0.0))
    scale = sums / np.maximum(1, np.cumsum(observed))
    return np.where(scale > EPS, scale, 1.0)


def linguistic_index(values: np.ndarray, scale: np.ndarray | float, radius: int) -> np.ndarray:
    """Eq. (8). Equality at a half-step stays in the class closer to zero."""
    magnitude = np.zeros_like(values, dtype=np.int64)
    for level in range(1, radius + 1):
        magnitude += np.abs(values) > (level - 0.5) * np.maximum(scale, EPS)
    return np.where(values < 0, -magnitude, magnitude)


@dataclass(frozen=True)
class Geometry:
    """Ordered semantic numerators, primary indices and auxiliary projections."""

    codes: np.ndarray
    valid: np.ndarray
    projected: tuple[np.ndarray, np.ndarray]
    signals: tuple[np.ndarray, np.ndarray]
    cutoff: int
    K: int
    q: int


def encode(
    panel: Panel, pair: Pair, params: Parameters, cutoff: int, *, K: int, q: int
) -> Geometry:
    """Eqs. (8)-(10). Re-encode every lag using the scale at its query origin."""
    parameter_names(panel, pair)
    n, order = panel.relative.shape
    if not all(isinstance(v, (int, np.integer)) for v in (K, q, cutoff)):
        raise TypeError("Granularities and cutoff must be integers.")
    if K < 1 or q < 1 or not 0 <= cutoff < n:
        raise ValueError("Use positive granularities and a cutoff on the panel.")
    origins = np.arange(n)
    lag = origins[:, None] - np.arange(order - 1, -1, -1)
    valid = (lag[:, 0] >= 0) & np.isfinite(panel.relative).all(axis=1)
    lag = np.maximum(lag, 0)
    asof = np.minimum(origins, cutoff)
    alpha = linguistic_index(panel.relative, panel.price_scale[asof, None], K)

    signals = tuple(aggregate(panel.channels[name], params) for name in pair)
    modifiers = []
    for signal in signals:
        x = signal[lag]
        valid &= np.isfinite(x).all(axis=1)
        beta = linguistic_index(x, causal_scale(signal)[asof, None], q)
        # Only inward or neutral modifiers are admissible at an extreme term.
        beta = np.clip(beta, np.where(alpha == -K, 0, -q), np.where(alpha == K, 0, q))
        modifiers.append(beta)

    # Keep alpha even if two distinct terms have the same semantic value.
    left, right = modifiers
    codes = np.stack((q * alpha + left, q * alpha + right, alpha), axis=-1)
    return Geometry(codes, valid, (left, right), signals, cutoff, K, q)
