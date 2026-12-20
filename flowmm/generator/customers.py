"""Customer RFQ flow.

Each customer has a hidden accuracy x: with probability x its side agrees with the direction of the
product's fair value over the next HORIZON intervals (a BUY before a rise). x = 0.5 is noise; above
0.5 the customer is informed, below 0.5 it is reliably wrong (contrarian). Customers only know about
price events that have already happened.
"""
from __future__ import annotations

import random

import numpy as np

from ..universe import TICKS_PER_INTERVAL

HORIZON = 6
SIZES = (2, 4, 10)
ROSTER = {
    "C01": 0.557, "C02": 0.451, "C03": 0.546, "C04": 0.5, "C05": 0.5, "C06": 0.5,
    "C07": 0.441, "C08": 0.443, "C09": 0.5, "C10": 0.556, "C11": 0.5, "C12": 0.5,
}


def generate_rfqs(ids: list[str], intervals: int, rfq_max: int, fair_at, rng: random.Random,
                  roster: dict[str, float] = ROSTER, horizon: int = HORIZON) -> list[tuple]:
    """RFQ rows (interval, order_id, customer, product, side, quantity).

    fair_at(k) returns the [rows x products] value path customers look at in interval k.
    """
    customers = list(roster)
    lookahead = TICKS_PER_INTERVAL * horizon
    rfqs = []
    for k in range(1, intervals + 1):
        r0 = TICKS_PER_INTERVAL * (k - 1)
        fair = fair_at(k)
        rising = fair[r0 + lookahead] > fair[r0]
        for i in range(1, rng.randint(0, rfq_max) + 1):
            customer = customers[rng.randrange(len(customers))]
            j = rng.randrange(len(ids))
            quantity = rng.choice(SIZES)
            correct = rng.random() < roster[customer]
            side = "BUY" if bool(rising[j]) == correct else "SELL"
            rfqs.append((k, f"r{k}-{i}", customer, ids[j], side, quantity))
    return rfqs


def informed_value_path(gap_free: np.ndarray, bases: np.ndarray, exposures: np.ndarray, factor_of):
    """A cached fair_at(k) for generate_rfqs: the gap-free path with the events landed by k."""
    cache: dict[tuple, np.ndarray] = {}

    def fair_at(k: int) -> np.ndarray:
        factor, key = factor_of(k)
        if factor is None:
            return gap_free
        if key not in cache:
            cache[key] = gap_free + (bases * (factor - 1.0)) @ exposures.T
        return cache[key]
    return fair_at
