"""A price forecast from customer order flow.

Each RFQ is a vote on the direction of its product over the next `horizon` intervals, worth the
log-odds of its customer's accuracy (contrarians vote the other way, neutral customers not at all).
Products whose values are multiples of each other share one vote count. The votes of each interval
are kept for `horizon` intervals in a ring of slots.

For one slot with net vote odds o and a move so far of z standard deviations, the expected remaining
move under a two-outcome model is

    E = c * tanh(o/2) * exp(-z^2/2) / (1 + tanh(o/2) * tanh(c z)),   c = sqrt(2/pi)

scaled by the time the vote still has to run. The slot forecasts are summed, mapped back from vote
classes onto the bases, and from the bases onto every product.

A trust filter scores each class's votes once their horizon has passed and fades a class out if it
stops being right as often as calibrated.
"""
from __future__ import annotations

import math

import numpy as np

from ..universe import TICKS_PER_INTERVAL

C = math.sqrt(2.0 / math.pi)


def vote_classes(E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each product its class, and one representative product per class."""
    keys, classes, reps = {}, [], []
    for i, row in enumerate(E):
        nz = np.flatnonzero(row)
        key = tuple((int(j), round(float(row[j] / row[nz[0]]), 9)) for j in nz)
        if key not in keys:
            keys[key] = len(keys)
            reps.append(i)
        classes.append(keys[key])
    return np.array(classes), np.array(reps)


class FlowSignal:
    def __init__(self, E: np.ndarray, base: np.ndarray, sigma: np.ndarray, accuracy: dict[str, float],
                 horizon: int, intervals: int, scale: float, informed_above: float, contrarian_below: float,
                 trust_prior: float, trust_cap: float):
        self.horizon = horizon
        self.span = TICKS_PER_INTERVAL * horizon
        self.last_row = TICKS_PER_INTERVAL * (intervals + 1) + 3
        self.scale = scale
        settle = E @ base
        self.shares = E * base / settle[:, None]
        var = self.shares ** 2 @ sigma ** 2
        loading = self.shares * sigma ** 2 / np.sqrt(var)[:, None]
        self.classes, self.reps = vote_classes(E)
        self.var_reps = var[self.reps]
        self.loading_reps = loading[self.reps]
        nc = len(self.reps)
        self.odds = np.zeros((horizon, nc))
        self.birth = np.zeros((horizon, nc))
        self.birth_row = np.full(horizon, -1e6)
        self.votes: list = [None] * horizon

        self.log_odds = {c: math.log(x / (1 - x)) for c, x in accuracy.items()}
        self.kind = {c: 1 if x > informed_above else -1 if x < contrarian_below else 0 for c, x in accuracy.items()}
        self.lik = {c: (math.log(x / 0.5), math.log((1 - x) / 0.5)) for c, x in accuracy.items()}
        self.evidence = {1: 0.0, -1: 0.0}
        self.trust_prior, self.trust_cap = trust_prior, trust_cap
        self.weights = dict(self.log_odds)
        self.class_of = None

    def bind(self, ids: list[str]) -> None:
        self.class_of = dict(zip(ids, self.classes.tolist()))

    def customer_kind(self, customer: str) -> int:
        return self.kind.get(customer, 0)

    def _score(self, slot: int, interval: int, settle: np.ndarray) -> None:
        old = self.votes[slot]
        if old is None or interval - old[0] != self.horizon or not old[1]:
            return
        now = np.log(settle[self.reps])
        birth = old[2]
        for customer, cls, side in old[1]:
            kind = self.kind.get(customer, 0)
            move = now[cls] - birth[cls]
            if not kind or move == 0.0 or not math.isfinite(move):
                continue
            right, wrong = self.lik[customer]
            self.evidence[kind] += right if (move > 0) == (side > 0) else wrong
        trust = {}
        for kind in (1, -1):
            v = min(max(self.evidence[kind], -self.trust_cap), self.trust_cap)
            self.evidence[kind] = v
            z = v + self.trust_prior
            trust[kind] = 1.0 / (1.0 + math.exp(-z)) if z > -50 else 0.0
        self.weights = {c: w * trust.get(self.kind[c], 1.0) for c, w in self.log_odds.items()}

    def new_interval(self, interval: int, row: int, orders: list[dict], settle: np.ndarray) -> None:
        slot = interval % self.horizon
        self._score(slot, interval, settle)
        odds = np.zeros(len(self.reps))
        votes = []
        for o in orders:
            w = self.weights.get(o.get("customer_id"), 0.0)
            cls = self.class_of.get(o["product_id"])
            if w and cls is not None:
                side = 1.0 if o["side"] == "BUY" else -1.0
                odds[cls] += w * side
                votes.append((o["customer_id"], cls, side))
        self.birth[slot] = np.log(settle[self.reps])
        self.birth_row[slot] = row
        self.odds[slot] = odds
        self.votes[slot] = (interval, votes, self.birth[slot].copy())

    def forecast(self, row: int, settle: np.ndarray) -> np.ndarray:
        """Expected log move of every product."""
        active = np.flatnonzero(self.odds.any(axis=0))
        coefficients = np.zeros(len(self.reps))
        if active.size:
            t = np.tanh(0.5 * self.odds[:, active])
            remaining = np.maximum(self.span - (row - self.birth_row), 1.0)
            sd = np.sqrt(remaining[:, None] * self.var_reps[active])
            z = (np.log(settle[self.reps[active]])[None, :] - self.birth[:, active]) / sd
            e = C * t * np.exp(-0.5 * z * z) / np.maximum(1.0 + t * np.tanh(C * z), 0.01)
            left = max(1.0, self.last_row - row)
            e *= (np.minimum(remaining, left) / np.sqrt(remaining))[:, None]
            coefficients[active] = e.sum(axis=0)
        return self.scale * (self.shares @ (coefficients @ self.loading_reps))
