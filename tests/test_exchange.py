import math

import numpy as np

from flowmm.exchange.impact import ImpactBook, walk_the_book
from flowmm.exchange.simulator import SessionRunner
from flowmm.generator.session import generate_session
from flowmm.universe import generate_universe


def test_walk_the_book_matches_lot_by_lot_sum():
    price, k, n = 104.66, 6310.0, 10
    avg, x = walk_the_book(price, 0.0, None, "BUY", n, k)
    expected = sum(price * math.exp(i / k) for i in range(1, n + 1)) / n
    assert abs(avg - expected) < 1e-9
    assert abs(x - n / k) < 1e-12


def test_splitting_an_order_costs_the_same():
    price, k = 100.0, 5000.0
    avg10, _ = walk_the_book(price, 0.0, None, "BUY", 10, k)
    avg4, x4 = walk_the_book(price, 0.0, None, "BUY", 4, k)
    avg6, _ = walk_the_book(price, x4, None, "BUY", 6, k)
    assert abs(10 * avg10 - (4 * avg4 + 6 * avg6)) < 1e-9


def test_impact_is_capped_and_decays():
    book = ImpactBook(1, np.array([0.002]))
    book.add(0, 0.01, 10.0)
    assert book.outstanding()[0] == 0.002
    book.entries[0] = [[0.001, 10.0]]
    book._refresh(0)
    book.decay(10.0)
    assert abs(book.outstanding()[0] - 0.0005) < 1e-12


class Quiet:
    def quote(self, orders, market, portfolio):
        return {}

    def hedge(self, market, portfolio):
        return []


class Taker:
    """Buys one lot of the first product every update, quotes nothing."""
    def quote(self, orders, market, portfolio):
        return {}

    def hedge(self, market, portfolio):
        return [(next(iter(market["prices"])), "BUY", 1.0)]


def test_session_runs_and_settles():
    universe = generate_universe(1, n_bases=5, n_formulas=10, n_groups=2)
    session = generate_session(universe, 5, seed=3)
    out = SessionRunner(universe, session, {"quiet": Quiet(), "taker": Taker()}).run()
    assert out["quiet"]["pnl"] == 0.0
    assert out["taker"]["exchange_trades"] > 0
    assert out["taker"]["fees"] > 0


def test_tight_quotes_win_rfqs():
    universe = generate_universe(2, n_bases=5, n_formulas=10, n_groups=2)
    session = generate_session(universe, 4, seed=5)

    class AtFair(Quiet):
        def quote(self, orders, market, portfolio):
            return {o["order_id"]: market["prices"][o["product_id"]] for o in orders}

    out = SessionRunner(universe, session, {"tight": AtFair(), "quiet": Quiet()}).run()
    assert out["tight"]["customer_trades"] > 0
    assert out["quiet"]["customer_trades"] == 0


def test_generator_is_reproducible():
    universe = generate_universe(3, n_bases=5, n_formulas=10, n_groups=2)
    a = generate_session(universe, 6, seed=9)
    b = generate_session(universe, 6, seed=9)
    assert np.array_equal(a.prices, b.prices) and a.rfqs == b.rfqs and a.events == b.events
