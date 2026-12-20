"""Exchange liquidity: walking the book, capped impact and its decay.

An order of n lots at price P fills lot i at P e^(+-i/k) and moves the price to P e^(+-n/k). The
outstanding log impact of a product is capped; lots beyond the cap fill at the capped price. Each
trade's impact decays with its own random half-life whose mean is the product's impact_half_life.
"""
from __future__ import annotations

import math

import numpy as np

HALF_LIFE_BUCKET = 1.1
TINY = 1e-12


def walk_the_book(unimpacted: float, x0: float, cap: float | None, side: str, lots: float,
                  liquidity: float) -> tuple[float, float]:
    """Average fill price and the new outstanding log impact of one exchange order."""
    s = 1.0 if side == "BUY" else -1.0
    n = lots
    within = n if cap is None else max(0, min(n, math.floor((cap - s * x0) * liquidity + 1e-9)))
    start = unimpacted * math.exp(x0)
    total = 0.0
    if within:
        step = math.exp(s / liquidity)
        total = start * step * (step ** within - 1) / (step - 1)
    if within < n:
        total += (n - within) * unimpacted * math.exp(s * cap)
        x_after = s * cap
    else:
        x_after = x0 + s * n / liquidity
    return total / n, x_after


def impact_caps(liquidity: np.ndarray, cap_range: list[float]) -> np.ndarray:
    """Per-product caps, interpolated on log liquidity: the most liquid product gets the smallest cap."""
    low, high = cap_range
    logk = np.log(liquidity)
    span = logk.max() - logk.min()
    t = np.zeros_like(logk) if span == 0 else (logk - logk.min()) / span
    return high * (low / high) ** t


class ImpactBook:
    """Outstanding log impact per product, as a few decaying components each."""

    def __init__(self, n: int, caps: np.ndarray):
        self.entries: list[list[list[float]]] = [[] for _ in range(n)]
        self.caps = caps
        self.active: set[int] = set()
        self.x = np.zeros(n)

    def outstanding(self) -> np.ndarray:
        return self.x

    def _refresh(self, j: int) -> None:
        total = sum(a for a, _ in self.entries[j])
        self.x[j] = max(-self.caps[j], min(self.caps[j], total))

    def add(self, j: int, amount: float, half_life: float) -> None:
        entries = self.entries[j]
        raw = sum(a for a, _ in entries)
        if abs(raw) > self.caps[j]:
            scale = self.caps[j] / abs(raw)
            for e in entries:
                e[0] *= scale
        bucket = round(math.log(half_life) / math.log(HALF_LIFE_BUCKET))
        for e in entries:
            if round(math.log(e[1]) / math.log(HALF_LIFE_BUCKET)) == bucket:
                e[0] += amount
                break
        else:
            entries.append([amount, half_life])
        self.entries[j] = [e for e in entries if abs(e[0]) > TINY]
        self.active.add(j)
        self._refresh(j)

    def decay(self, dt: float) -> None:
        for j in list(self.active):
            kept = [[a * 0.5 ** (dt / h), h] for a, h in self.entries[j]]
            kept = [e for e in kept if abs(e[0]) > TINY]
            self.entries[j] = kept
            self._refresh(j)
            if not kept:
                self.active.discard(j)
