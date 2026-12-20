"""Position limits as the strategy sees them, and the checks every quote and order goes through.

Positions are tracked as an envelope [low, high]: the current position widened by everything that
could still fill (open customer quotes, orders in flight). A quote or an exchange order is only sent
if the whole envelope stays inside the product's limit and every group's limit.
"""
from __future__ import annotations

import math

import numpy as np


class RiskBook:
    def __init__(self, ids: list[str], products: dict, groups: list[dict], risk_fraction: float, max_risk_buffer: float):
        n = len(ids)
        col = {p: i for i, p in enumerate(ids)}
        specs = [products[p] for p in ids]

        def arr(key, default):
            return np.array([float(default if s.get(key) is None else s[key]) for s in specs])
        self.lot = arr("lot_size", 1.0)
        self.max_risk = arr("max_risk", 1e18)
        cap = self.max_risk * risk_fraction
        self.session_long = np.minimum(arr("max_long", 50.0), cap)
        self.session_short = np.minimum(arr("max_short", 50.0), cap)
        self.interval_long = np.minimum(arr("interval_max_long", 100.0), cap)
        self.interval_short = np.minimum(arr("interval_max_short", 100.0), cap)

        self.G = np.zeros((len(groups), n))
        self.members: list[list[tuple[int, float]]] = []
        self.groups_of: list[list[tuple[int, float]]] = [[] for _ in ids]
        for g, group in enumerate(groups):
            members = []
            for p, w in group["weights"].items():
                if p in col:
                    self.G[g, col[p]] = float(w)
                    members.append((col[p], float(w)))
                    self.groups_of[col[p]].append((g, float(w)))
            self.members.append(members)
        group_cap = np.array([float(g.get("max_risk", 1e9)) * risk_fraction for g in groups])
        self.group_interval = np.minimum([float(g.get("interval_limit", 1e9)) for g in groups], group_cap)
        self.group_session = np.minimum([float(g.get("limit", 1e9)) for g in groups], group_cap)
        self.group_max = np.array([float(g.get("max_risk", 1e9)) - 1e-6 for g in groups])
        self.rounding_room = 0.5 * (np.abs(self.G) @ self.lot)

        buffer = 1.0 - max_risk_buffer
        self.safe_risk = (self.max_risk * buffer).tolist()
        self.safe_group_risk = (self.group_max * buffer).tolist()

    def limits(self, end_phase: bool):
        """(long, short, group) limits in force: the session tier near the end, else the interval tier."""
        if end_phase:
            return self.session_long, self.session_short, self.group_session
        return self.interval_long, self.interval_short, self.group_interval

    def group_bounds(self, high: np.ndarray, low: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.G @ high, self.G @ low

    def repair(self, q: np.ndarray, long: np.ndarray, short: np.ndarray, group: np.ndarray) -> np.ndarray:
        """The position change that brings every product and group back inside its limit."""
        after = np.minimum(np.maximum(q, -short), long)
        totals = self.G @ after
        if not (np.abs(totals) > group + 1e-8).any():
            return after - q
        for _ in range(4):
            for g, total in enumerate(totals):
                excess = abs(total) - group[g]
                if excess <= 1e-8:
                    continue
                sign = 1.0 if total > 0 else -1.0
                for i, w in self.members[g]:
                    if sign * w * after[i] > 0 and w:
                        qty = min(abs(after[i]), math.ceil(excess / abs(w) / self.lot[i]) * self.lot[i])
                        change = -math.copysign(qty, after[i])
                        after[i] += change
                        totals += self.G[:, i] * change
                        excess -= qty * abs(w)
                        if excess <= 1e-8:
                            break
            if not (np.abs(totals) > group + 1e-8).any():
                break
        if (np.abs(totals) > group + 1e-8).any():
            room = np.maximum(group - self.rounding_room, 0.0)
            scale = min(1.0, float(np.min(room / np.maximum(np.abs(totals), 1e-12))))
            after = np.rint(after * scale / self.lot) * self.lot
        return after - q

    def cap_to_max_risk(self, trades: list, high: np.ndarray, low: np.ndarray, index: dict) -> list:
        """Trim exchange orders so the worst case stays inside max_risk (and group max_risk), less a buffer."""
        gh, gl = (x.tolist() for x in self.group_bounds(high, low))
        hi, lo = high.tolist(), low.tolist()
        out = []
        for t in trades:
            product, side, qty = t[0], t[1], float(t[2])
            i = index[product]
            sign = 1.0 if side == "BUY" else -1.0
            room = self.safe_risk[i] - hi[i] if sign > 0 else self.safe_risk[i] + lo[i]
            for g, w in self.groups_of[i]:
                ch = w * sign
                if ch > 0:
                    room = min(room, (self.safe_group_risk[g] - gh[g]) / ch)
                elif ch < 0:
                    room = min(room, (-self.safe_group_risk[g] - gl[g]) / ch)
            allowed = math.floor(max(room, 0.0) / self.lot[i] + 1e-9) * self.lot[i]
            if allowed <= 0.0:
                continue
            if allowed < qty - 1e-9:
                qty = float(allowed)
                t = (t[0], t[1], qty) + tuple(t[3:])
            if sign > 0:
                hi[i] += qty
            else:
                lo[i] -= qty
            for g, w in self.groups_of[i]:
                ch = w * sign * qty
                if ch > 0:
                    gh[g] += ch
                else:
                    gl[g] += ch
            out.append(t)
        return out
