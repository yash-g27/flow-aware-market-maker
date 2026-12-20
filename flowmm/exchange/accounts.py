"""Dealer accounts: cash, positions, fees, and the three tiers of position limits.

    interval   interval_max_long/short and group interval_limit, checked after every match
    session    max_long/short and group limit, checked at settlement
    max risk   max_risk per product and group, checked after every fill; each fill that leaves a
               product or group beyond it is a breach, and too many breaches halt the dealer
"""
from __future__ import annotations

import numpy as np

from ..universe import Universe


class RiskLimits:
    def __init__(self, universe: Universe):
        specs = [universe.specs[p] for p in universe.ids]
        col = {p: i for i, p in enumerate(universe.ids)}

        def arr(key):
            return np.array([float(s[key]) for s in specs])
        self.interval_long, self.interval_short = arr("interval_max_long"), arr("interval_max_short")
        self.session_long, self.session_short = arr("max_long"), arr("max_short")
        self.max_risk, self.max_risk_penalty = arr("max_risk"), arr("max_risk_penalty_per_unit")
        self.penalty = arr("breach_penalty_per_unit")
        self.groups = universe.groups
        self.G = np.zeros((len(self.groups), len(universe.ids)))
        for g, group in enumerate(self.groups):
            for p, w in group["weights"].items():
                self.G[g, col[p]] = w
        self.members = [np.flatnonzero(self.G[g]) for g in range(len(self.groups))]
        self.group_of = [np.flatnonzero(self.G[:, j]) for j in range(len(universe.ids))]

    def checkpoint_charge(self, q: np.ndarray, tier: str) -> float:
        long, short = ((self.interval_long, self.interval_short) if tier == "interval"
                       else (self.session_long, self.session_short))
        excess = np.maximum(q - long, 0.0) + np.maximum(-q - short, 0.0)
        charge = float(excess @ self.penalty)
        for g, group in enumerate(self.groups):
            limit = group["interval_limit"] if tier == "interval" else group["limit"]
            value = abs(float(self.G[g] @ q))
            if value > limit:
                charge += (value - limit) * group["breach_penalty_per_unit"]
        return charge

    def max_risk_breaches(self, q: np.ndarray, j: int) -> tuple[int, float]:
        """Breaches and their charge after a fill in product j."""
        count, charge = 0, 0.0
        if abs(q[j]) > self.max_risk[j] + 1e-9:
            count += 1
            charge += (abs(q[j]) - self.max_risk[j]) * self.max_risk_penalty[j]
        for g in self.group_of[j]:
            group = self.groups[g]
            value = abs(float(self.G[g] @ q))
            if value > group["max_risk"] + 1e-9:
                count += 1
                charge += (value - group["max_risk"]) * group["max_risk_penalty_per_unit"]
        return count, charge


class Account:
    def __init__(self, name: str, n: int):
        self.name = name
        self.cash = 0.0
        self.q = np.zeros(n)
        self.customer_trades = self.exchange_trades = 0
        self.customer_notional = self.exchange_notional = 0.0
        self.fees = self.penalties = 0.0
        self.breaches = 0
        self.halted = False

    def fill(self, j: int, side: str, quantity: float, price: float, fee: float = 0.0, customer: bool = False):
        signed = quantity if side == "BUY" else -quantity
        self.q[j] += signed
        self.cash -= signed * price + fee
        self.fees += fee
        if customer:
            self.customer_trades += 1
            self.customer_notional += quantity * price
        else:
            self.exchange_trades += 1
            self.exchange_notional += quantity * price

    def charge(self, amount: float) -> None:
        self.cash -= amount
        self.penalties += amount
