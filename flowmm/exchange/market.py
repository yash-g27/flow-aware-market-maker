"""The exchange: screen prices, exchange trades, RFQ matching and settlement.

The fair path comes from the session file. Dealers trade against the screen, which is the fair price
moved by every dealer's outstanding impact. An independent product passes only a damped share of its
impact on to the formula products built on it. Customers judge quotes against the fair price, so
pushing the screen does not widen what they accept.
"""
from __future__ import annotations

import math
import random

import numpy as np

from ..generator.session import Session
from ..universe import SECONDS_PER_TICK, TICKS_PER_INTERVAL, Universe
from .accounts import Account, RiskLimits
from .impact import ImpactBook, impact_caps, walk_the_book

MAX_BREACHES = 10


class Rejected(Exception):
    pass


class Exchange:
    def __init__(self, universe: Universe, session: Session, seed: int = 0):
        self.universe, self.session = universe, session
        self.ids = universe.ids
        self.col = {p: i for i, p in enumerate(self.ids)}
        self.n = len(self.ids)
        self.E = universe.exposures()
        self.base_idx = np.array([self.col[b] for b in universe.base_ids])
        self.is_base = np.zeros(self.n, bool)
        self.is_base[self.base_idx] = True
        specs = [universe.specs[p] for p in self.ids]
        self.k = np.array([s["liquidity"] for s in specs], float)
        self.half_life = np.array([s["impact_half_life"] for s in specs], float)
        self.fee_rate = np.array([s["fee_rate"] for s in specs], float)
        self.fee_unit = np.array([s["fee_per_unit"] for s in specs], float)
        self.lot = np.array([s["lot_size"] for s in specs], float)
        self.tick = np.array([s["tick_size"] for s in specs], float)
        scenario = session.scenario
        self.damping = scenario["damping"]
        self.hl_sigma = scenario["half_life_sigma"]
        self.limit_bps = scenario["limit_bps"]
        self.impact = ImpactBook(self.n, impact_caps(self.k, scenario["impact_cap"]))
        self.limits = RiskLimits(universe)
        self.rng = random.Random(seed)
        self.row = 0
        self.accounts: dict[str, Account] = {}

    # ---- prices -------------------------------------------------------------------------------
    def fair(self) -> np.ndarray:
        return self.session.prices[self.row]

    def unimpacted(self, x: np.ndarray) -> np.ndarray:
        fair = self.fair()
        out = fair.copy()
        xb = x[self.base_idx]
        if self.damping and xb.any():
            passed = fair[self.base_idx] * (np.exp(self.damping * xb) - 1.0)
            out[~self.is_base] += (self.E[~self.is_base] * passed).sum(axis=1)
        return out

    def _unimpacted_one(self, j: int, x: np.ndarray) -> float:
        fair = self.fair()
        if self.is_base[j] or not self.damping:
            return float(fair[j])
        xb = x[self.base_idx]
        return float(fair[j] + self.E[j] @ (fair[self.base_idx] * (np.exp(self.damping * xb) - 1.0)))

    def screen(self) -> np.ndarray:
        x = self.impact.outstanding()
        return self.unimpacted(x) * np.exp(x)

    def published(self) -> np.ndarray:
        return np.round(self.screen() / self.tick) * self.tick

    def advance(self) -> None:
        self.row = min(self.row + 1, len(self.session.prices) - 1)
        self.impact.decay(SECONDS_PER_TICK)

    # ---- trading ------------------------------------------------------------------------------
    def open_account(self, name: str) -> Account:
        self.accounts[name] = Account(name, self.n)
        return self.accounts[name]

    def trade(self, account: Account, product: str, side: str, quantity: float, limit: float | None = None) -> dict:
        if account.halted:
            raise Rejected("TRADING_HALTED")
        j = self.col.get(product)
        if j is None or side not in ("BUY", "SELL") or not quantity > 0:
            raise Rejected("INVALID")
        lots = quantity / self.lot[j]
        if abs(lots - round(lots)) > 1e-9:
            raise Rejected("BAD_LOT")
        x = self.impact.outstanding()
        x0 = x[j]
        base = self._unimpacted_one(j, x)
        price, x_after = walk_the_book(base, x0, self.impact.caps[j], side, round(lots), self.k[j])
        if limit is not None and (price > limit if side == "BUY" else price < limit):
            raise Rejected("LIMIT")
        half_life = self.half_life[j] * math.exp(self.hl_sigma * self.rng.gauss(0, 1) - self.hl_sigma ** 2 / 2)
        self.impact.add(j, x_after - x0, half_life)
        fee = quantity * price * self.fee_rate[j] + quantity * self.fee_unit[j]
        account.fill(j, side, quantity, price, fee)
        self._max_risk(account, j)
        return {"product_id": product, "side": side, "quantity": quantity, "price": price, "fee": fee}

    def _max_risk(self, account: Account, j: int) -> None:
        count, charge = self.limits.max_risk_breaches(account.q, j)
        if count:
            account.breaches += count
            account.charge(charge)
            if account.breaches > MAX_BREACHES:
                account.halted = True

    # ---- customers ----------------------------------------------------------------------------
    def customer_limit(self, product: str) -> float:
        """A fresh hidden limit, as a price distance from the fair price."""
        return self.fair()[self.col[product]] * self.rng.uniform(*self.limit_bps) / 1e4

    def match(self, orders: list[dict], quotes: dict[str, dict[str, float]]) -> list[dict]:
        """Each RFQ goes to the best quote within the customer's limit; ties are broken at random."""
        fair = self.fair()
        results = []
        for o in orders:
            j = self.col[o["product_id"]]
            buy = o["side"] == "BUY"
            bound = fair[j] + o["limit"] if buy else fair[j] - o["limit"]
            eligible = {}
            for name, book in quotes.items():
                price = book.get(o["order_id"])
                if price is None or self.accounts[name].halted:
                    continue
                if price <= bound if buy else price >= bound:
                    eligible[name] = price
            winner, best = None, None
            if eligible:
                best = (min if buy else max)(eligible.values())
                winner = self.rng.choice(sorted(n for n, p in eligible.items() if p == best))
                account = self.accounts[winner]
                account.fill(j, "SELL" if buy else "BUY", o["quantity"], best, customer=True)
                self._max_risk(account, j)
            results.append({"order_id": o["order_id"], "interval_id": o["interval_id"],
                            "product_id": o["product_id"], "customer_id": o["customer_id"],
                            "quantity": o["quantity"], "status": "filled" if winner else "expired",
                            "winner": winner, "price": best})
        for account in self.accounts.values():
            account.charge(self.limits.checkpoint_charge(account.q, "interval"))
        return results

    # ---- settlement ---------------------------------------------------------------------------
    def settlement_prices(self, delay_rows: int) -> np.ndarray:
        row = min(self.row + delay_rows, len(self.session.prices) - 1)
        bases = self.session.prices[row, self.base_idx]
        return self.E @ bases

    def settle(self, delay_rows: int) -> dict[str, dict]:
        settle = self.settlement_prices(delay_rows)
        out = {}
        for name, a in self.accounts.items():
            a.charge(self.limits.checkpoint_charge(a.q, "session"))
            out[name] = {
                "pnl": a.cash + float(a.q @ settle),
                "customer_trades": a.customer_trades,
                "customer_notional": a.customer_notional,
                "exchange_trades": a.exchange_trades,
                "fees": a.fees,
                "penalties": a.penalties,
                "breaches": a.breaches,
                "halted": a.halted,
            }
        return out

    @staticmethod
    def interval_of(row: int) -> int:
        return 1 + row // TICKS_PER_INTERVAL
