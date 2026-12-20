"""One synthetic trading session, and datasets of many.

A session folder holds:
    prices.csv.gz   fair prices per update (events included, no dealer impact)
    rfqs.csv.gz     customer RFQs
    events.csv      announced event windows plus where and how far each event landed
    scenario.json   the hidden settings drawn for the session
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..universe import TICKS_PER_INTERVAL, Universe
from .customers import HORIZON, ROSTER, generate_rfqs, informed_value_path
from .prices import base_paths, draw_events, event_factors, formula_gaps
from .scenario import draw_scenario, event_count

SETTLE_DELAY_INTERVALS = 1
CLOSING_UPDATES = 3


@dataclass
class Session:
    intervals: int
    prices: np.ndarray
    rfqs: list[tuple]
    events: list[dict]
    scenario: dict


def session_rows(intervals: int) -> int:
    """Updates the exchange replays: the intervals, the closing window and the settlement delay."""
    return TICKS_PER_INTERVAL * (intervals + SETTLE_DELAY_INTERVALS) + CLOSING_UPDATES + 1


def derive_seed(master: int, index: int, stream: str) -> int:
    digest = hashlib.sha256(f"{master}:{index}:{stream}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def generate_session(universe: Universe, intervals: int, seed: int, preset: str | dict = "base") -> Session:
    scenario = draw_scenario(preset, random.Random(derive_seed(seed, 0, "scenario")))
    np_rng = np.random.default_rng(derive_seed(seed, 0, "prices"))
    rows = max(session_rows(intervals), TICKS_PER_INTERVAL * (intervals - 1 + HORIZON) + 1)

    exposures = universe.exposures()
    formula_idx = np.array([universe.ids.index(p) for p in universe.formula_ids])
    bases = base_paths(universe, rows, np_rng)
    gap_free = bases @ exposures.T
    prices = gap_free.copy()
    if scenario["gap_bps"] > 0:
        prices[:, formula_idx] += formula_gaps(gap_free[0, formula_idx], rows, scenario["gap_bps"], np_rng)

    rule = scenario.get("events")
    events = []
    if rule:
        events = draw_events(universe, event_count(rule, intervals), rule["window"], rule["mean_pct"], intervals,
                             random.Random(derive_seed(seed, 0, "events")))
    if events:
        prices = prices + (bases * (event_factors(universe, rows, events) - 1.0)) @ exposures.T

    def landed(k):
        if not events or not scenario["customers_see_events"]:
            return None, None
        done = tuple(i for i, e in enumerate(events) if e["interval"] <= k)
        if not done:
            return None, None
        return event_factors(universe, rows, [events[i] for i in done]), done

    fair_at = informed_value_path(gap_free, bases, exposures, landed)
    rfqs = generate_rfqs(universe.ids, intervals, scenario["rfq_max"], fair_at,
                         random.Random(derive_seed(seed, 0, "rfqs")))
    if prices.min() <= 0:
        raise RuntimeError("generated a non-positive price")
    return Session(intervals, prices[:session_rows(intervals)], rfqs, events, scenario)


def write_session(session: Session, universe: Universe, folder: str | Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(folder / "prices.csv.gz", "wt", newline="", compresslevel=9) as f:
        w = csv.writer(f)
        w.writerow(["update", "interval"] + universe.ids)
        for r, row in enumerate(session.prices):
            w.writerow([r, 1 + r // TICKS_PER_INTERVAL] + [f"{v:.4f}" for v in row])
    with gzip.open(folder / "rfqs.csv.gz", "wt", newline="", compresslevel=9) as f:
        w = csv.writer(f)
        w.writerow(["interval", "order_id", "customer_id", "product_id", "side", "quantity"])
        w.writerows(session.rfqs)
    with open(folder / "events.csv", "w", newline="") as f:
        w = csv.writer(f)
        cols = ["product_id", "first_interval", "last_interval", "mean_abs_pct", "interval", "pct"]
        w.writerow(cols)
        for e in session.events:
            w.writerow([e[c] for c in cols])
    meta = {"intervals": session.intervals, "scenario": session.scenario, "rfqs": len(session.rfqs),
            "events": len(session.events)}
    (folder / "scenario.json").write_text(json.dumps(meta, indent=2))


def read_session(folder: str | Path) -> Session:
    folder = Path(folder)
    with gzip.open(folder / "prices.csv.gz", "rt", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        prices = np.array([[float(x) for x in row[2:]] for row in reader])
    with gzip.open(folder / "rfqs.csv.gz", "rt", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        rfqs = [(int(k), oid, c, p, side, int(q)) for k, oid, c, p, side, q in reader]
    with open(folder / "events.csv", newline="") as f:
        events = [{"product_id": r["product_id"], "first_interval": int(r["first_interval"]),
                   "last_interval": int(r["last_interval"]), "mean_abs_pct": float(r["mean_abs_pct"]),
                   "interval": int(r["interval"]), "pct": float(r["pct"])} for r in csv.DictReader(f)]
    meta = json.loads((folder / "scenario.json").read_text())
    return Session(meta["intervals"], prices, rfqs, events, meta["scenario"])


def build_dataset(universe: Universe, out: str | Path, sessions: int, intervals: int, master_seed: int,
                  preset: str = "base") -> list[Path]:
    out = Path(out)
    folders = []
    for i in range(1, sessions + 1):
        folder = out / f"session_{i:03d}"
        write_session(generate_session(universe, intervals, derive_seed(master_seed, i, "session"), preset),
                      universe, folder)
        folders.append(folder)
    manifest = {"sessions": sessions, "intervals": intervals, "master_seed": master_seed, "preset": preset,
                "customers": list(ROSTER), "horizon_intervals": HORIZON,
                "settle_delay_intervals": SETTLE_DELAY_INTERVALS}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return folders
