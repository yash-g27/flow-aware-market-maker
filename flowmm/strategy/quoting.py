"""Customer quotes.

Every RFQ is priced off the forecast value (fair value plus the flow forecast), never off the screen:

    price = value * (1 + edge)  for a customer BUY (we sell),  value * (1 - edge) for a customer SELL

The edge depends on the customer's class and on whether the fill would reduce or add to our position;
a small fixed dollar concession per ticket buys order count where it is cheapest. RFQs whose fill
could push the position envelope past a product or group limit are not quoted.
"""
from __future__ import annotations

import math

import numpy as np

from .params import StrategyParams

KINDS = (1, 0, -1)


def round_to_tick(price: float, tick: float, buy: bool) -> float:
    """Asks round up and bids down, so rounding never makes a quote worse for us."""
    ratio = price / tick
    steps = math.ceil(ratio - 1e-7) if buy else math.floor(ratio + 1e-7)
    return round(steps * tick, 10)


class Quoter:
    def __init__(self, params: StrategyParams, ids: list[str], tick: np.ndarray, groups_of):
        bp = StrategyParams.bp
        self.edges = {
            1: (bp(params.edge_red_informed), bp(params.edge_inc_informed)),
            0: (bp(params.edge_red_neutral), bp(params.edge_inc_neutral)),
            -1: (bp(params.edge_red_contrarian), bp(params.edge_inc_contrarian)),
        }
        self.concession = params.order_concession_usd
        self.concession_cap = bp(params.order_concession_cap)
        self.floor = bp(params.edge_floor)
        self.index = {p: i for i, p in enumerate(ids)}
        self.tick = tick.tolist()
        self.groups_of = groups_of

    def quote(self, orders, kind_of, values, q, high, low, gh, gl, long, short, group):
        """Quotes {order_id: price | None} and the extra long (up) / short (dn) exposure they add."""
        n = len(q)
        up, dn = [0.0] * n, [0.0] * n
        used_up, used_dn = [0.0] * n, [0.0] * n
        out = {}
        for o in orders:
            oid = o["order_id"]
            i = self.index.get(o["product_id"])
            qty = float(o["quantity"])
            if i is None or qty <= 0:
                out[oid] = None
                continue
            buy = o["side"] == "BUY"
            dq = -qty if buy else qty
            ok = low[i] - dn[i] + dq >= -short[i] if buy else high[i] + up[i] + dq <= long[i]
            if ok:
                for g, w in self.groups_of[i]:
                    ch = w * dq
                    if (ch > 0 and (gh[g] + ch > group[g] or gl[g] < -group[g])) or \
                            (ch <= 0 and (gh[g] > group[g] or gl[g] + ch < -group[g])):
                        ok = False
                        break
            if not ok:
                out[oid] = None
                continue

            value = values[i]
            e_red, e_inc = self.edges[kind_of(o.get("customer_id"))]
            if buy:
                reducing = min(qty, max(q[i] - used_dn[i], 0.0))
                used_dn[i] += reducing
            else:
                reducing = min(qty, max(-q[i] - used_up[i], 0.0))
                used_up[i] += reducing
            edge = e_inc if reducing <= 0 else (reducing * e_red + (qty - reducing) * e_inc) / qty
            if self.concession and value > 0:
                edge = max(edge - min(self.concession / (qty * value), self.concession_cap), self.floor)

            price = round_to_tick(value * (1.0 + edge if buy else 1.0 - edge), self.tick[i], buy)
            if not 0.0 < price < 1e100:
                out[oid] = None
                continue
            out[oid] = price
            if buy:
                dn[i] += qty
            else:
                up[i] += qty
            for g, w in self.groups_of[i]:
                ch = w * dq
                if ch > 0:
                    gh[g] += ch
                elif ch < 0:
                    gl[g] += ch
        return out, np.array(up), np.array(dn)
