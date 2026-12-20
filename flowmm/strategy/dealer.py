"""FlowDealer: a market maker that prices RFQs off a customer-flow forecast and trades it on the exchange.

Each update:
    1. FairValue turns the impacted screen into an estimate of settlement value.
    2. FlowSignal turns the customer votes of the last few intervals into an expected move.
    3. Quoter prices the open RFQs around value x (1 + forecast).
    4. Executor repairs limit breaches, or trades the forecast where it beats costs.
RiskBook keeps every quote and order inside product, group and max-risk limits, counting quotes that
might still fill as exposure.
"""
from __future__ import annotations

import numpy as np

from ..universe import TICKS_PER_INTERVAL
from .calibration import Calibration
from .execution import Executor
from .fair_value import FairValue
from .flow_signal import FlowSignal
from .params import StrategyParams
from .quoting import Quoter
from .risk import RiskBook


class FlowDealer:
    def __init__(self, calibration: Calibration, params: StrategyParams | None = None):
        self.cal = calibration
        self.params = params or StrategyParams()
        self.ready = False

    # ---- setup and state ----------------------------------------------------------------------
    def _setup(self, market: dict) -> None:
        cal, prm = self.cal, self.params
        self.ids = list(cal.ids)
        self.index = {p: i for i, p in enumerate(self.ids)}
        self.n = len(self.ids)
        products = market["products"]
        E = cal.exposures()
        is_base = np.array([p not in cal.formulas for p in self.ids])
        prices = self._prices(market)
        half_life = np.array([float(products[p].get("impact_half_life") or 1e9) for p in self.ids])
        sigma = np.array([cal.sigma[p] for p in self.ids if p not in cal.formulas])
        self.total = int(market.get("round", {}).get("NUM_INTERVALS", 400))

        self.fair = FairValue(E, prices, is_base, half_life, prm.impact_gain)
        self.signal = FlowSignal(E, self.fair.base, sigma, cal.accuracy, cal.horizon, self.total, prm.signal_scale,
                                 prm.informed_above, prm.contrarian_below, prm.trust_prior, prm.trust_cap)
        self.signal.bind(self.ids)
        self.risk = RiskBook(self.ids, products, market.get("groups") or [], prm.risk_fraction, prm.max_risk_buffer)
        tick = np.array([float(products[p].get("tick_size", 0.01)) for p in self.ids])
        self.quoter = Quoter(prm, self.ids, tick, self.risk.groups_of)
        self.executor = Executor(prm, self.ids, products, self.risk)

        self.row, self.interval, self.version = -1, None, None
        self.quote_interval, self.start_interval = None, None
        self.value = self.value_quote = prices
        zeros = np.zeros(self.n)
        self.pending, self.env_up, self.env_dn, self.prev_up, self.prev_dn = (zeros.copy() for _ in range(5))
        self.quote_key = self.order_key = None
        self.ready = True

    def _prices(self, market: dict) -> np.ndarray:
        prices = market["prices"]
        return np.array([prices[p] for p in self.cal.ids], dtype=float)

    def _positions(self, portfolio: dict) -> np.ndarray:
        pos = portfolio.get("positions") or {}
        return np.array([pos.get(p, 0.0) for p in self.ids], dtype=float)

    def _end_phase(self, market: dict) -> bool:
        return bool(market.get("closing")) or self.total - int(market["interval_id"]) < 2

    def _update(self, market: dict) -> None:
        if self.ready and market.get("price_version") == self.version:
            return
        if not self.ready:
            self._setup(market)
        row, interval = int(market["update"]), int(market["interval_id"])
        steps = max(0, row - self.row) if self.row >= 0 else 0
        new_interval = interval != self.interval
        moved = steps > 0 or new_interval or self.row < 0
        if moved:
            self.fair.step(self._prices(market), steps)
            self.row = max(self.row, row)
        if new_interval:
            self.signal.new_interval(interval, self.row, market.get("active_orders") or [], self.fair.settle)
            self.interval = interval
        if moved:
            forecast = self.signal.forecast(self.row, self.fair.settle)
            self.value = self.fair.settle * np.exp(forecast)
            self.value_quote = self.value * np.exp(self.fair.gap)
        self.version = market.get("price_version")

    # ---- dealer interface ---------------------------------------------------------------------
    def on_market(self, market: dict, portfolio: dict) -> list:
        """The interval-start batch, sent before quoting the new RFQs."""
        self._update(market)
        if market.get("closing") or self.start_interval == self.interval:
            return []
        self.start_interval = self.interval
        q = self._positions(portfolio)
        high = q + self.env_up + self.prev_up
        low = q - self.env_dn - self.prev_dn
        long, short, group = self.risk.limits(self._end_phase(market))
        trades, self.pending = self.executor.alpha(q, self.value, self.fair.p, high, low, long, short, group,
                                                   start=True, full_margin=True, tight_groups=False)
        return self.risk.cap_to_max_risk(trades, high, low, self.index)

    def quote(self, orders: list[dict], market: dict, portfolio: dict) -> dict:
        self._update(market)
        if self.quote_interval != self.interval:
            self.prev_up, self.prev_dn = self.env_up.copy(), self.env_dn.copy()
            self.quote_interval = self.interval
            self.quote_key = None
        order_key = (len(orders), orders[0]["order_id"] if orders else None, orders[-1]["order_id"] if orders else None)
        key = (self.row, portfolio.get("customer_trades"), portfolio.get("exchange_trades"), order_key)
        if key == self.quote_key:
            return {}
        if (self.params.lazy_quotes and self.quote_key is not None and order_key == self.order_key
                and 1 <= self.row % TICKS_PER_INTERVAL <= 6):
            return {}
        self.quote_key, self.order_key = key, order_key

        q = self._positions(portfolio)
        long, short, group = self.risk.limits(self._end_phase(market))
        high = q + np.maximum(self.pending, 0.0) + self.prev_up
        low = q + np.minimum(self.pending, 0.0) - self.prev_dn
        gh, gl = self.risk.group_bounds(high, low)
        quotes, self.env_up, self.env_dn = self.quoter.quote(
            orders, self.signal.customer_kind, self.value_quote.tolist(), q.tolist(), high.tolist(), low.tolist(),
            gh.tolist(), gl.tolist(), long.tolist(), short.tolist(), group.tolist())
        return quotes

    def hedge(self, market: dict, portfolio: dict) -> list:
        self._update(market)
        self.pending = np.zeros(self.n)
        self.prev_up, self.prev_dn = np.zeros(self.n), np.zeros(self.n)
        if self.quote_interval != self.interval:
            self.env_up, self.env_dn = np.zeros(self.n), np.zeros(self.n)
            self.quote_interval = self.interval
        closing = bool(market.get("closing"))
        q = self._positions(portfolio)
        long, short, group = self.risk.limits(self._end_phase(market))
        up = np.zeros(self.n) if closing else self.env_up
        dn = np.zeros(self.n) if closing else self.env_dn
        high, low = q + up, q - dn

        repair = self.risk.repair(q, long, short, group)
        if repair.any():
            trades, self.pending = self.executor.repairs(q, repair, high, low)
        else:
            phase = self.row % TICKS_PER_INTERVAL
            trades, self.pending = self.executor.alpha(
                q, self.value, self.fair.p, high, low, long, short, group, start=False,
                full_margin=closing or phase == 0, tight_groups=closing or phase >= 7)
        return self.risk.cap_to_max_risk(trades, q + self.env_up, q - self.env_dn, self.index)
