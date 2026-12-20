"""Per-session scenarios: the hidden market settings a dealer has to cope with.

A preset maps each setting to a value or to a distribution. Every session draws its own scenario, so
a strategy is tested across a spread of conditions rather than tuned to one.

Distribution leaves: {"uniform": [lo, hi]}, {"randint": [lo, hi]}, {"choice": [...]}.
"""
from __future__ import annotations

import random

EVENTS_PER_INTERVALS = 43

BASE = {
    "rfq_max": 320,
    "gap_bps": 2.0,
    "customers_see_events": True,
    "limit_bps": [{"uniform": [1.0, 6.0]}, {"uniform": [8.0, 40.0]}],
    "impact_cap": [{"uniform": [0.001, 0.006]}, {"uniform": [0.008, 0.03]}],
    "damping": {"uniform": [0.0, 0.05]},
    "half_life_sigma": {"uniform": [0.1, 0.8]},
    "events": {"per_intervals": EVENTS_PER_INTERVALS, "window": 10, "mean_pct": [0.5, 2.0]},
}
WIDE = {**BASE, "customers_see_events": {"choice": [True, False]}, "gap_bps": {"uniform": [1.0, 4.0]}}
CALM = {**BASE, "events": None}
PRESETS = {"base": BASE, "wide": WIDE, "calm": CALM}


def resolve(spec, rng: random.Random):
    """Draw every distribution leaf of spec; lists and dicts are walked."""
    if isinstance(spec, dict) and len(spec) == 1:
        (kind, arg), = spec.items()
        if kind == "uniform":
            return rng.uniform(*arg)
        if kind == "randint":
            return rng.randint(*arg)
        if kind == "choice":
            return resolve(arg[rng.randrange(len(arg))], rng)
    if isinstance(spec, list):
        return [resolve(v, rng) for v in spec]
    if isinstance(spec, dict):
        return {k: resolve(v, rng) for k, v in spec.items()}
    return spec


def draw_scenario(preset: str | dict, rng: random.Random) -> dict:
    spec = PRESETS[preset] if isinstance(preset, str) else preset
    s = resolve(spec, rng)
    for key in ("limit_bps", "impact_cap"):
        s[key] = sorted(s[key])
    return s


def event_count(events: dict | None, intervals: int) -> int:
    if not events:
        return 0
    return int(intervals / events["per_intervals"] + 0.5)
