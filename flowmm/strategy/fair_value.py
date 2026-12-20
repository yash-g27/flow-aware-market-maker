"""Fair value from a noisy, impacted screen.

The screen price of product j is modelled as  settle_j * exp(impact_j + gap_j), where settle = E @ base
is the formula value over the base prices, impact is decaying dealer impact and gap is the formula
product's mean-reverting premium. Every update the base estimate is corrected by a weighted
least-squares projection of the screen error, and what is left over is split between impact and gap.
"""
from __future__ import annotations

import math

import numpy as np

from ..universe import SECONDS_PER_TICK

GAP_DECAY = 2.0 ** -0.1
GAP_GAIN = 0.05
MAX_ERROR = 0.04


class FairValue:
    def __init__(self, E: np.ndarray, prices: np.ndarray, is_base: np.ndarray, half_life: np.ndarray,
                 impact_gain: float):
        self.E = E
        self.is_formula = ~is_base
        self.impact_gain = impact_gain
        self.impact_decay = np.exp(-math.log(2.0) * SECONDS_PER_TICK / np.maximum(half_life, 0.01))
        self.p = prices.copy()
        self.base = prices[is_base].copy()
        self.settle = E @ self.base
        self.impact = np.zeros(len(prices))
        self.gap = np.zeros(len(prices))
        self.gap[self.is_formula] = np.clip(np.log(prices / self.settle)[self.is_formula], -0.001, 0.001)
        weight = 1.0 / self.settle
        A = E * weight[:, None]
        self.projection = np.linalg.solve(A.T @ A + np.eye(E.shape[1]) * 1e-12, A.T) * weight[None, :]

    def step(self, prices: np.ndarray, steps: int) -> None:
        """Advance the decays by `steps` updates and absorb the new screen."""
        if steps:
            self.impact *= self.impact_decay ** steps
            self.gap *= GAP_DECAY ** steps
        observed = prices * np.exp(-self.impact - self.gap)
        error = np.clip(observed - self.settle, -MAX_ERROR * self.settle, MAX_ERROR * self.settle)
        self.base = np.maximum(self.base + self.projection @ error, 1e-9)
        self.settle = self.E @ self.base
        residual = np.log(prices / self.settle) - self.impact - self.gap
        self.impact += self.impact_gain * residual
        self.gap[self.is_formula] += GAP_GAIN * residual[self.is_formula]
        self.p = prices
