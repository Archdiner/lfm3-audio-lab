"""Cluster bootstrap CIs for rates and paired deltas (n=1000, seed=42 by default)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class RateCI:
    rate: float
    ci_low: float
    ci_high: float
    n_items: int
    n_groups: int


@dataclass(frozen=True, slots=True)
class PairedDelta:
    """Rate of system B minus rate of system A on the same items."""

    rate_a: float
    rate_b: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    n_items: int
    n_groups: int


def _group_sums(values: Sequence[float], groups: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    keys = sorted(set(groups))
    index = {k: i for i, k in enumerate(keys)}
    sums = np.zeros(len(keys))
    counts = np.zeros(len(keys))
    for value, group in zip(values, groups, strict=True):
        sums[index[group]] += value
        counts[index[group]] += 1
    return sums, counts


def rate_ci(
    values: Sequence[float], groups: Sequence[str], *, n_resamples: int = 1000, seed: int = 42
) -> RateCI:
    if not values:
        raise ValueError("rate_ci needs at least one item")
    sums, counts = _group_sums(values, groups)
    picks = np.random.default_rng(seed).integers(0, len(sums), size=(n_resamples, len(sums)))
    draws = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return RateCI(
        rate=float(sums.sum() / counts.sum()),
        ci_low=float(low),
        ci_high=float(high),
        n_items=len(values),
        n_groups=len(sums),
    )


def paired_delta(
    values_a: Sequence[float],
    values_b: Sequence[float],
    groups: Sequence[str],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> PairedDelta:
    """Two-sided p-value: twice the bootstrap mass on the far side of zero, capped at 1."""
    if len(values_a) != len(values_b) or not values_a:
        raise ValueError("paired_delta needs two equal-length, non-empty value lists")
    sums_a, counts = _group_sums(values_a, groups)
    sums_b, _ = _group_sums(values_b, groups)
    picks = np.random.default_rng(seed).integers(0, len(counts), size=(n_resamples, len(counts)))
    deltas = (sums_b[picks].sum(axis=1) - sums_a[picks].sum(axis=1)) / counts[picks].sum(axis=1)
    low, high = np.percentile(deltas, [2.5, 97.5])
    delta = float((sums_b.sum() - sums_a.sum()) / counts.sum())
    tail = np.mean(deltas <= 0.0) if delta > 0 else np.mean(deltas >= 0.0)
    return PairedDelta(
        rate_a=float(sums_a.sum() / counts.sum()),
        rate_b=float(sums_b.sum() / counts.sum()),
        delta=delta,
        ci_low=float(low),
        ci_high=float(high),
        p_value=float(min(1.0, 2.0 * tail)),
        n_items=len(values_a),
        n_groups=len(counts),
    )
