"""Exchange orders.

First, any product or group beyond its limit is repaired. Otherwise the strategy trades toward its
forecast: where the forecast value differs from the screen by more than fees plus a margin, it buys
or sells the size that maximises the expected gain net of walking the book,

    lots = floor(k * (|log(value / price)| - fee - margin))

capped by the position limits, every group's room and max_risk, best opportunities first. Each order
carries a limit price at the forecast value, less fees and an execution buffer, so a screen that has
already moved past the value is never chased.

The interval-start batch is special: fresh customer votes have just arrived and every dealer reacts
at once, so it trades larger and gives position-reducing orders extra room.
"""
from __future__ import annotations

import math

import numpy as np

from .params import StrategyParams
from .risk import RiskBook


class Executor:
    def __init__(self, params: StrategyParams, ids: list[str], products: dict, risk: RiskBook):
        bp = StrategyParams.bp
        self.ids = ids
        specs = [products[p] for p in ids]
        self.k = np.maximum([float(s.get("liquidity") or 1e12) for s in specs], 1.0)
        self.fee = np.array([float(s.get("fee_rate") or 0.0) for s in specs])
        self.fee_unit = np.array([float(s.get("fee_per_unit") or 0.0) for s in specs])
        self.lot = risk.lot
        self.risk = risk
        self.start_cost = self.fee + bp(params.start_margin)
        self.later_cost = self.fee + bp(params.later_margin)
        self.reduce_bonus = bp(params.reduce_bonus)
        self.buy_den = 1.0 + self.fee + bp(params.execution_buffer)
        self.sell_den = 1.0 - self.fee - bp(params.execution_buffer)
        self.start_size = params.start_size
        self.start_items, self.hedge_items = params.start_items, params.hedge_items
        self.max_lots = params.max_lots

    def repairs(self, q: np.ndarray, d: np.ndarray, high: np.ndarray, low: np.ndarray) -> tuple[list, np.ndarray]:
        """Orders for a repair d, each trimmed so no group goes past its max_risk on the way."""
        trades, done = [], np.zeros(len(q))
        remaining = d.copy()
        gh, gl = (x.tolist() for x in self.risk.group_bounds(high, low))
        gmax = self.risk.group_max
        for _ in range(4):
            for i in np.flatnonzero(remaining):
                if len(trades) >= 400:
                    break
                sign = 1.0 if remaining[i] > 0 else -1.0
                qty = abs(float(remaining[i]))
                for g, w in self.risk.groups_of[i]:
                    ch = w * sign
                    if ch > 0:
                        qty = min(qty, max(0.0, (gmax[g] - gh[g]) / ch))
                    elif ch < 0:
                        qty = min(qty, max(0.0, (-gmax[g] - gl[g]) / ch))
                qty = math.floor(qty / self.lot[i] + 1e-10) * self.lot[i]
                if qty <= 0:
                    continue
                signed = sign * qty
                trades.append((self.ids[i], "BUY" if signed > 0 else "SELL", float(qty)))
                done[i] += signed
                remaining[i] -= signed
                for g, w in self.risk.groups_of[i]:
                    ch = w * signed
                    if ch > 0:
                        gh[g] += ch
                    else:
                        gl[g] += ch
            if not remaining.any() or len(trades) >= 400:
                break
        return trades, done

    def alpha(self, q, value, price, high, low, long, short, group, start: bool, full_margin: bool,
              tight_groups: bool) -> tuple[list, np.ndarray]:
        """Orders toward the forecast, and the position change they add.

        start: the interval-start batch. full_margin: require the start margin (interval start and
        closing). tight_groups: keep every group inside its limit, not just inside max_risk.
        """
        d = np.zeros(len(q))
        edge = np.log(value / price)
        cost = (self.start_cost if full_margin else self.later_cost) + self.fee_unit / price
        excess = np.abs(edge) - cost
        reducing = None
        if start and self.reduce_bonus > 0:
            reducing = edge * q < 0.0
            if not reducing.any():
                reducing = None
        excess = np.maximum(excess, 0.0)
        if not excess.any() and reducing is None:
            return [], d

        size = self.start_size if start else 1.0
        raw = self.k * excess
        lots = np.floor(raw)
        if size != 1.0:
            lots = np.maximum(np.floor(raw * size), np.minimum(lots, 1.0))
        if reducing is not None:
            extra = np.floor(self.k * np.where(reducing, np.maximum(np.abs(edge) - cost + self.reduce_bonus, 0.0), 0.0) * size)
            lots = np.maximum(lots, np.minimum(extra, np.floor(np.abs(q) / self.lot + 1e-9)))
        lots = np.minimum(lots, self.max_lots)
        room = np.where(edge > 0, long - high, short + low)
        lots = np.minimum(lots, np.floor(np.maximum(room, 0.0) / self.lot + 1e-10))
        candidates = np.flatnonzero(lots > 0)
        if not candidates.size:
            return [], d

        gh, gl = self.risk.group_bounds(high, low)
        profit = price * lots * self.lot * (np.abs(edge) - self.fee - self.fee_unit / price - (lots + 1.0) / (2 * self.k))
        order = candidates[np.argsort(-profit[candidates])].tolist()
        subset_cap = group if tight_groups else self.risk.group_max
        sub_high, sub_low = gh.copy(), gl.copy()
        hi, lo = high.tolist(), low.tolist()
        limit_cap = self.start_items if start else self.hedge_items
        trades = []
        for i in order:
            if len(trades) >= limit_cap:
                break
            sign = 1.0 if edge[i] > 0 else -1.0
            room = long[i] - hi[i] if sign > 0 else short[i] + lo[i]
            qty = min(max(room, 0.0), lots[i] * self.lot[i])
            for g, w in self.risk.groups_of[i]:
                ch = w * sign
                if ch > 0:
                    r = min(group[g] - gh[g], subset_cap[g] - sub_high[g])
                    qty = min(qty, max(r / ch, 0.0))
                elif ch < 0:
                    r = max(-group[g] - gl[g], -subset_cap[g] - sub_low[g])
                    qty = min(qty, max(r / ch, 0.0))
            qty = math.floor(qty / self.lot[i] + 1e-10) * self.lot[i]
            if qty < self.lot[i]:
                continue
            if sign > 0:
                limit = (value[i] - self.fee_unit[i]) / self.buy_den[i]
            else:
                limit = (value[i] + self.fee_unit[i]) / self.sell_den[i]
            if reducing is not None and reducing[i]:
                limit *= (1.0 + self.reduce_bonus) if sign > 0 else (1.0 - self.reduce_bonus)
            if not (limit > 0 and math.isfinite(limit)):
                continue
            trades.append((self.ids[i], "BUY" if sign > 0 else "SELL", float(qty), float(limit)))
            delta = sign * qty
            d[i] = delta
            if delta > 0:
                hi[i] += delta
            else:
                lo[i] += delta
            for g, w in self.risk.groups_of[i]:
                ch = w * delta
                gh[g] += ch
                gl[g] += ch
                if ch > 0:
                    sub_high[g] += ch
                else:
                    sub_low[g] += ch
        return trades, d
