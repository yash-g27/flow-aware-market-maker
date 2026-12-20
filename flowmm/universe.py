"""The traded universe: independent products, formula products built on them, and risk groups.

Independent ("base") products follow their own price paths. A formula product is a weighted sum of
earlier products, so its fair value is a fixed linear combination of the bases (its exposures).
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TICKS_PER_INTERVAL = 10
SECONDS_PER_TICK = 0.5
WEIGHT_STEPS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


@dataclass
class Universe:
    ids: list[str]
    formulas: dict[str, list[tuple[str, float]]]
    start_prices: dict[str, float]
    vols: dict[str, float]
    specs: dict[str, dict]
    groups: list[dict] = field(default_factory=list)

    @property
    def base_ids(self) -> list[str]:
        return [p for p in self.ids if p not in self.formulas]

    @property
    def formula_ids(self) -> list[str]:
        return [p for p in self.ids if p in self.formulas]

    def exposures(self) -> np.ndarray:
        """[products x bases] weights of every product on the bases."""
        bases = self.base_ids
        col = {b: k for k, b in enumerate(bases)}
        rows: dict[str, np.ndarray] = {}
        for p in self.ids:
            if p in self.formulas:
                rows[p] = sum(w * rows[parent] for parent, w in self.formulas[p])
            else:
                e = np.zeros(len(bases))
                e[col[p]] = 1.0
                rows[p] = e
        return np.array([rows[p] for p in self.ids])

    def to_json(self) -> dict:
        return {
            "ids": self.ids,
            "formulas": {p: [[a, w] for a, w in terms] for p, terms in self.formulas.items()},
            "start_prices": self.start_prices,
            "vols": self.vols,
            "specs": self.specs,
            "groups": self.groups,
        }

    @classmethod
    def from_json(cls, data: dict) -> "Universe":
        return cls(
            ids=list(data["ids"]),
            formulas={p: [(a, float(w)) for a, w in terms] for p, terms in data["formulas"].items()},
            start_prices={k: float(v) for k, v in data["start_prices"].items()},
            vols={k: float(v) for k, v in data["vols"].items()},
            specs=data["specs"],
            groups=data.get("groups", []),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Universe":
        return cls.from_json(json.loads(Path(path).read_text()))


def _position_limit(price: float) -> int:
    if price < 200:
        return 25
    if price < 500:
        return 15
    if price < 1000:
        return 10
    return 5


def _spec(price: float, rng: random.Random, base: bool) -> dict:
    limit = 50 if base else _position_limit(price)
    penalty = round(0.01 * price, 2)
    return {
        "tick_size": 0.01,
        "lot_size": 1,
        "max_long": limit,
        "max_short": limit,
        "interval_max_long": 2 * limit,
        "interval_max_short": 2 * limit,
        "max_risk": 3 * limit,
        "breach_penalty_per_unit": penalty,
        "max_risk_penalty_per_unit": round(5 * penalty, 2),
        "fee_rate": 0.00025,
        "fee_per_unit": 0.0,
        "liquidity": round(math.exp(rng.uniform(math.log(2800), math.log(21000))), -1),
        "impact_half_life": round(rng.uniform(8.0, 34.0), 1),
    }



def generate_universe(seed: int = 7, n_bases: int = 50, n_formulas: int = 250, n_groups: int = 50) -> Universe:
    """A random universe with the structure the strategy is built for."""
    rng = random.Random(seed)
    ids = [f"P{i:03d}" for i in range(1, n_bases + n_formulas + 1)]
    bases, formula_ids = ids[:n_bases], ids[n_bases:]
    start = {b: round(rng.uniform(50.0, 200.0), 2) for b in bases}
    vols = {b: round(rng.uniform(0.006, 0.015), 4) for b in bases}

    formulas: dict[str, list[tuple[str, float]]] = {}
    value = dict(start)
    for k, p in enumerate(formula_ids):
        earlier = formula_ids[:k]
        n_terms = rng.choices((1, 2, 3, 4, 5), weights=(34, 18, 19, 16, 13))[0]
        terms: dict[str, float] = {}
        for _ in range(n_terms):
            pool = earlier if earlier and rng.random() < 0.35 else bases
            parent = rng.choice(pool)
            terms[parent] = terms.get(parent, 0.0) + rng.choice(WEIGHT_STEPS)
        formulas[p] = list(terms.items())
        value[p] = sum(w * value[a] for a, w in formulas[p])

    specs = {p: _spec(value[p], rng, p in start) for p in ids}

    groups = []
    for g in range(1, n_groups + 1):
        members = rng.sample(formula_ids, 3)
        weights = {m: rng.choice((1.0, 1.5, 2.0, 3.0)) for m in members}
        penalty = round(rng.uniform(0.5, 2.0), 2)
        groups.append({
            "group_id": f"G{g:02d}",
            "weights": weights,
            "measure": "net",
            "interval_limit": 100,
            "limit": 50,
            "max_risk": 150,
            "breach_penalty_per_unit": penalty,
            "max_risk_penalty_per_unit": round(5 * penalty, 2),
        })
    return Universe(ids, formulas, start, vols, specs, groups)
