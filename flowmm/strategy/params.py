"""Strategy settings. All edges and margins are in basis points of price."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StrategyParams:
    # forecast
    signal_scale: float = 0.8          # shrink on the customer-flow forecast
    impact_gain: float = 0.3           # how fast unexplained screen moves are read as dealer impact
    informed_above: float = 0.53       # accuracy above which a customer counts as informed
    contrarian_below: float = 0.47     # accuracy below which a customer counts as contrarian
    trust_prior: float = 4.0           # prior log-odds that each customer class still behaves as calibrated
    trust_cap: float = 30.0            # bound on the accumulated evidence

    # customer quotes: edge on the forecast value, by customer class and by whether the fill
    # reduces (red) or increases (inc) our position
    edge_red_informed: float = -3.0
    edge_inc_informed: float = 0.0
    edge_red_neutral: float = -3.0
    edge_inc_neutral: float = 0.0
    edge_red_contrarian: float = -7.0
    edge_inc_contrarian: float = -4.0
    order_concession_usd: float = 3.0  # per-ticket price improvement, to win order count cheaply
    order_concession_cap: float = 25.0
    edge_floor: float = -30.0

    # exchange trading
    start_margin: float = 5.0          # required edge after fees on the interval-start batch
    later_margin: float = 4.0          # ... on later updates
    reduce_bonus: float = 5.0          # extra room for position-reducing trades in the start batch
    execution_buffer: float = 1.5      # limit-price slack beyond the forecast value
    start_size: float = 1.5            # size multiplier on the start batch
    start_items: int = 150             # most exchange orders in the start batch
    hedge_items: int = 200             # ... on later updates
    max_lots: int = 1000

    # risk
    max_risk_buffer: float = 0.06      # keep worst-case positions this far inside max_risk
    risk_fraction: float = 0.95        # interval and session limits are also kept inside this share of max_risk
    lazy_quotes: bool = True           # re-quote mid-interval only when something changed materially

    @staticmethod
    def bp(x: float) -> float:
        return x * 1e-4
