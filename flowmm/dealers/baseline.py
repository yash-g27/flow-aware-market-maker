"""A plain competitor: quotes the screen price plus a fixed markup and works its inventory off."""
from __future__ import annotations

import math


def round_quote(price: float, tick: float, customer_side: str) -> float:
    """Onto the tick, never worse for the dealer: asks round up, bids down."""
    ratio = price / tick
    steps = math.ceil(ratio - 1e-9) if customer_side == "BUY" else math.floor(ratio + 1e-9)
    return round(steps * tick, 10)


class BaselineDealer:
    def __init__(self, edge_bps: float = 5.0, unwind_fraction: float = 0.25, max_fraction: float = 0.8):
        self.edge = edge_bps * 1e-4
        self.unwind = unwind_fraction
        self.max_fraction = max_fraction

    def quote(self, orders, market, portfolio):
        prices, products, positions = market["prices"], market["products"], portfolio["positions"]
        out = {}
        for o in orders:
            p = o["product_id"]
            spec = products[p]
            after = positions[p] + (-o["quantity"] if o["side"] == "BUY" else o["quantity"])
            if abs(after) > self.max_fraction * spec["interval_max_long"]:
                out[o["order_id"]] = None
                continue
            raw = prices[p] * (1 + self.edge if o["side"] == "BUY" else 1 - self.edge)
            out[o["order_id"]] = round_quote(raw, spec["tick_size"], o["side"])
        return out

    def hedge(self, market, portfolio):
        trades = []
        for p, q in portfolio["positions"].items():
            if q:
                lots = max(1, math.ceil(abs(q) * self.unwind))
                trades.append((p, "SELL" if q > 0 else "BUY", float(min(lots, abs(q)))))
        return trades
