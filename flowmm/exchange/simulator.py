"""Runs one session: dealers quote customer RFQs and trade on the exchange, update by update.

Timeline of interval k (10 updates):
    start    the new market goes out: on_market(), then quote() on the new RFQs; the fills of the
             previous match are then booked and hedge() runs once with them
    updates  prices move 9 more times; quote() and hedge() run on each
    match    every RFQ goes to the best quote within its customer's limit; the interval limits are
             checked; prices move once more, opening interval k + 1
After the last match comes a short closing window where only hedge() runs, then settlement on the
fair prices one interval later.

A dealer implements quote(orders, market, portfolio) -> {order_id: price | None} and
hedge(market, portfolio) -> [(product, side, quantity[, limit_price]) | dict]. on_market() (same
return type as hedge) and on_customer_result(result) are optional.
"""
from __future__ import annotations

import time
from collections import defaultdict

from ..generator.session import CLOSING_UPDATES, SETTLE_DELAY_INTERVALS, Session
from ..universe import TICKS_PER_INTERVAL, Universe
from .market import MAX_BREACHES, Exchange, Rejected


def _as_trade(item) -> tuple:
    if isinstance(item, dict):
        return item["product_id"], item["side"], float(item["quantity"]), item.get("limit_price")
    return item[0], item[1], float(item[2]), (item[3] if len(item) > 3 else None)


class SessionRunner:
    def __init__(self, universe: Universe, session: Session, dealers: dict, seed: int = 0):
        self.universe, self.session = universe, session
        self.exchange = Exchange(universe, session, seed)
        self.dealers = dealers
        self.accounts = {name: self.exchange.open_account(name) for name in dealers}
        self.products = {p: {"product_id": p, **universe.specs[p]} for p in universe.ids}
        self.round_info = {"NUM_INTERVALS": session.intervals, "MAX_BREACHES": MAX_BREACHES,
                           "SETTLE_DELAY_INTERVALS": SETTLE_DELAY_INTERVALS}
        self.announced = [{k: e[k] for k in ("product_id", "first_interval", "last_interval", "mean_abs_pct")}
                          for e in session.events]
        self.rfqs = defaultdict(list)
        for k, oid, customer, product, side, quantity in session.rfqs:
            self.rfqs[k].append({"order_id": oid, "customer_id": customer, "product_id": product,
                                 "side": side, "quantity": quantity, "expires_interval": k})
        self.version = 0
        self.timing = defaultdict(float)
        self.rejections = defaultdict(int)

    # ---- messages -----------------------------------------------------------------------------
    def market(self, interval: int, orders: list[dict], closing: bool = False) -> dict:
        self.version += 1
        prices = self.exchange.published()
        return {"interval_id": interval, "update": self.exchange.row, "price_version": self.version,
                "prices": dict(zip(self.universe.ids, prices.tolist())), "closing": closing,
                "active_orders": orders, "products": self.products, "groups": self.universe.groups,
                "round": self.round_info, "events": self.announced}

    def portfolio(self, name: str) -> dict:
        a = self.accounts[name]
        return {"positions": dict(zip(self.universe.ids, a.q.tolist())), "cash": a.cash,
                "customer_trades": a.customer_trades, "exchange_trades": a.exchange_trades,
                "customer_notional": a.customer_notional, "fees_paid": a.fees,
                "penalties_paid": a.penalties, "breach_count": a.breaches}

    def _call(self, name: str, method: str, *args):
        fn = getattr(self.dealers[name], method, None)
        if fn is None:
            return None
        start = time.perf_counter()
        try:
            return fn(*args)
        finally:
            self.timing[name] += time.perf_counter() - start

    def _execute(self, name: str, trades) -> None:
        for item in trades or ():
            if self.accounts[name].halted:
                return
            try:
                product, side, quantity, limit = _as_trade(item)
                self.exchange.trade(self.accounts[name], product, side, quantity, limit)
            except Rejected as exc:
                self.rejections[str(exc)] += 1
            except (KeyError, TypeError, ValueError, IndexError):
                self.rejections["INVALID"] += 1

    def _active(self):
        return [n for n in self.dealers if not self.accounts[n].halted]

    # ---- the session --------------------------------------------------------------------------
    def run(self) -> dict[str, dict]:
        n_intervals = self.session.intervals
        snapshots = {name: self.portfolio(name) for name in self.dealers}
        results: list[dict] = []
        for k in range(1, n_intervals + 1):
            orders = [dict(o, limit=None) for o in self.rfqs.get(k, [])]
            public = [{key: v for key, v in o.items() if key != "limit"} for o in orders]
            quotes = {name: {} for name in self.dealers}
            for update in range(TICKS_PER_INTERVAL):
                market = self.market(k, public)
                for name in self._active():
                    if update == 0:
                        self._execute(name, self._call(name, "on_market", market, snapshots[name]))
                        portfolio = snapshots[name]
                    else:
                        portfolio = self.portfolio(name)
                    if public:
                        quotes[name].update(self._call(name, "quote", public, market, portfolio) or {})
                    if update == 0:
                        for r in results:
                            self._call(name, "on_customer_result", dict(r, traded=r["winner"] == name))
                    self._execute(name, self._call(name, "hedge", market, self.portfolio(name)))
                if update < TICKS_PER_INTERVAL - 1:
                    self.exchange.advance()
            for o in orders:
                o["interval_id"] = k
                o["limit"] = self.exchange.customer_limit(o["product_id"])
            snapshots = {name: self.portfolio(name) for name in self.dealers}
            results = self.exchange.match(orders, quotes)
            self.exchange.advance()
        for update in range(CLOSING_UPDATES + 1):
            market = self.market(n_intervals, [], closing=True)
            for name in self._active():
                self._execute(name, self._call(name, "hedge", market, self.portfolio(name)))
            if update < CLOSING_UPDATES:
                self.exchange.advance()
        out = self.exchange.settle(SETTLE_DELAY_INTERVALS * TICKS_PER_INTERVAL)
        for name, row in out.items():
            row["seconds"] = round(self.timing[name], 2)
        return out
