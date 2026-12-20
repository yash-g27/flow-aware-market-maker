"""What the strategy learns offline from historical sessions.

    sigma      per-update log volatility of each independent product
    accuracy   how often each customer's side agrees with the coming fair move; estimates within
               three standard errors of 0.5 are treated as exactly 0.5 (noise traders get no vote)
    horizon    the look-ahead (in intervals) at which customer flow is most informative
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..universe import TICKS_PER_INTERVAL, Universe


@dataclass
class Calibration:
    ids: list[str]
    formulas: dict[str, list[tuple[str, float]]]
    sigma: dict[str, float]
    accuracy: dict[str, float]
    horizon: int
    samples: dict[str, int]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        d = json.loads(Path(path).read_text())
        d["formulas"] = {p: [(a, float(w)) for a, w in t] for p, t in d["formulas"].items()}
        return cls(**d)

    def exposures(self) -> np.ndarray:
        bases = [p for p in self.ids if p not in self.formulas]
        col = {b: k for k, b in enumerate(bases)}
        rows: dict[str, np.ndarray] = {}
        for p in self.ids:
            if p in self.formulas:
                rows[p] = sum(w * rows[a] for a, w in self.formulas[p])
            else:
                rows[p] = np.eye(len(bases))[col[p]]
        return np.array([rows[p] for p in self.ids])


def _agreement(values: np.ndarray, rfqs, horizon: int):
    """Per customer: [agreeing, total] RFQs against the move over `horizon` intervals."""
    rows = len(values)
    counts = defaultdict(lambda: [0, 0])
    ahead = TICKS_PER_INTERVAL * horizon
    for k, _, customer, j, side in rfqs:
        r0 = TICKS_PER_INTERVAL * (k - 1)
        if r0 + ahead >= rows:
            continue
        move = values[r0 + ahead, j] - values[r0, j]
        if move == 0:
            continue
        counts[customer][0] += int((move > 0) == (side == "BUY"))
        counts[customer][1] += 1
    return counts


def _information(counts) -> float:
    """Total log-likelihood gain of the customers' accuracies over a coin flip."""
    total = 0.0
    for agree, n in counts.values():
        x = min(max(agree / n, 1e-6), 1 - 1e-6)
        total += agree * math.log(2 * x) + (n - agree) * math.log(2 * (1 - x))
    return total


SIGNIFICANCE = 3.0


def _accuracy(agree: int, n: int) -> float:
    x = agree / n
    return 0.5 if abs(x - 0.5) < SIGNIFICANCE * 0.5 / math.sqrt(n) else round(x, 4)


def calibrate(universe: Universe, sessions, horizons=range(1, 13)) -> Calibration:
    """Estimate the strategy's inputs from training sessions (generator.session.Session objects)."""
    E = universe.exposures()
    col = {p: i for i, p in enumerate(universe.ids)}
    base_idx = [col[b] for b in universe.base_ids]
    returns, values, flows = [], [], []
    for s in sessions:
        bases = s.prices[:, base_idx]
        returns.append(np.diff(np.log(bases), axis=0))
        values.append(bases @ E.T)
        flows.append([(k, oid, c, col[p], side) for k, oid, c, p, side, _ in s.rfqs])
    r = np.vstack(returns)
    sigma = np.sqrt(np.mean(r ** 2, axis=0))

    def counts_at(h):
        total = defaultdict(lambda: [0, 0])
        for v, f in zip(values, flows):
            for c, (a, n) in _agreement(v, f, h).items():
                total[c][0] += a
                total[c][1] += n
        return total
    scored = {h: counts_at(h) for h in horizons}
    horizon = max(scored, key=lambda h: _information(scored[h]))
    best = scored[horizon]
    return Calibration(
        ids=universe.ids,
        formulas=universe.formulas,
        sigma={b: float(v) for b, v in zip(universe.base_ids, sigma)},
        accuracy={c: _accuracy(a, n) for c, (a, n) in sorted(best.items())},
        horizon=horizon,
        samples={c: int(n) for c, (_, n) in sorted(best.items())},
    )
