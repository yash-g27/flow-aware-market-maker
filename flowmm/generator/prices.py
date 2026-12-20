"""Fair price paths.

Bases are geometric random walks. A formula product is its formula over the bases plus a small
mean-reverting AR(1) gap, so it trades around, but not exactly at, its settlement value. Price events
are permanent jumps on single bases that reach every formula product built on them.
"""
from __future__ import annotations

import math
import random

import numpy as np

from ..universe import TICKS_PER_INTERVAL, Universe

GAP_PHI = 2.0 ** -0.1
EVENT_SIZE_SIGMA = 0.5


def base_paths(universe: Universe, rows: int, rng: np.random.Generator) -> np.ndarray:
    """[rows x bases] geometric walks with each base's per-interval volatility."""
    bases = universe.base_ids
    start = np.array([universe.start_prices[b] for b in bases])
    sd = np.array([universe.vols[b] for b in bases]) / math.sqrt(TICKS_PER_INTERVAL)
    steps = sd * rng.standard_normal((rows - 1, len(bases))) - sd ** 2 / 2
    log_path = np.vstack([np.zeros(len(bases)), np.cumsum(steps, axis=0)])
    return start * np.exp(log_path)


def formula_gaps(start_values: np.ndarray, rows: int, gap_bps: float, rng: np.random.Generator) -> np.ndarray:
    """[rows x formulas] AR(1) gaps, zero at row 0, stationary sd gap_bps of the start value."""
    innovation = gap_bps * 1e-4 * start_values * math.sqrt(1 - GAP_PHI ** 2)
    noise = rng.standard_normal((rows, len(start_values))) * innovation
    gaps = np.zeros((rows, len(start_values)))
    for r in range(1, rows):
        gaps[r] = GAP_PHI * gaps[r - 1] + noise[r]
    return gaps


def draw_events(universe: Universe, count: int, window: int, mean_pct: list[float], intervals: int,
                rng: random.Random) -> list[dict]:
    """Announced windows plus the hidden landing interval and signed size of each event."""
    events = []
    latest = max(intervals, 3)
    window = max(1, min(window, latest - 2))
    for _ in range(count):
        product = rng.choice(universe.base_ids)
        first = rng.randint(3, latest - window + 1)
        mean = round(rng.uniform(*mean_pct), 2)
        size = mean * math.exp(EVENT_SIZE_SIGMA * rng.gauss(0, 1) - EVENT_SIZE_SIGMA ** 2 / 2)
        events.append({
            "product_id": product,
            "first_interval": first,
            "last_interval": first + window - 1,
            "mean_abs_pct": mean,
            "interval": rng.randint(first, first + window - 1),
            "pct": round(size if rng.random() < 0.5 else -size, 4),
        })
    events.sort(key=lambda e: (e["first_interval"], e["product_id"]))
    return events


def event_factors(universe: Universe, rows: int, events: list[dict]) -> np.ndarray:
    """[rows x bases] multiplicative factors: each event applies from the first row of its interval on."""
    col = {b: k for k, b in enumerate(universe.base_ids)}
    factor = np.ones((rows, len(col)))
    for e in events:
        factor[TICKS_PER_INTERVAL * (e["interval"] - 1):, col[e["product_id"]]] *= 1 + e["pct"] / 100
    return factor
