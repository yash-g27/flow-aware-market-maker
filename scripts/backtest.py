"""Run the strategy against baseline competitors on held-out sessions.

    python scripts/backtest.py --test 7-20
    python scripts/backtest.py --test 7-20 --set signal_scale=0 --label no_forecast
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flowmm.dealers.baseline import BaselineDealer
from flowmm.exchange.simulator import SessionRunner
from flowmm.generator.session import read_session
from flowmm.strategy.calibration import Calibration
from flowmm.strategy.dealer import FlowDealer
from flowmm.strategy.params import StrategyParams
from flowmm.universe import Universe

COMPETITORS = {"baseline_3bp": 3.0, "baseline_6bp": 6.0, "baseline_12bp": 12.0}


def session_range(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def parse_overrides(items: list[str]) -> dict:
    out = {}
    for item in items:
        key, _, value = item.partition("=")
        out[key] = json.loads(value) if value not in ("True", "False") else value == "True"
    return out


def run_one(job):
    data, index, overrides, seed = job
    data = Path(data)
    universe = Universe.load(data / "universe.json")
    calibration = Calibration.load(data / "calibration.json")
    session = read_session(data / "sessions" / f"session_{index:03d}")
    dealers = {"flow": FlowDealer(calibration, StrategyParams(**overrides))}
    dealers.update({name: BaselineDealer(edge) for name, edge in COMPETITORS.items()})
    results = SessionRunner(universe, session, dealers, seed=seed + index).run()
    return index, results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--test", default="7-20")
    ap.add_argument("--set", nargs="*", default=[], help="strategy overrides, e.g. signal_scale=0")
    ap.add_argument("--label", default="full")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    overrides = parse_overrides(args.set)
    jobs = [(args.data, i, overrides, args.seed) for i in session_range(args.test)]
    with ProcessPoolExecutor(args.jobs) as pool:
        runs = sorted(pool.map(run_one, jobs))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fields = ["session", "dealer", "pnl", "customer_trades", "customer_notional", "exchange_trades", "fees",
              "penalties", "breaches", "halted", "seconds"]
    with open(out / f"backtest_{args.label}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for index, results in runs:
            for dealer, r in results.items():
                w.writerow({"session": index, "dealer": dealer, **{k: (round(float(v), 2) if isinstance(v, float) else v)
                                                                    for k, v in r.items()}})
    flow = [r["flow"]["pnl"] for _, r in runs]
    mean = sum(flow) / len(flow)
    sd = (sum((x - mean) ** 2 for x in flow) / max(len(flow) - 1, 1)) ** 0.5
    print(f"{args.label}: {len(flow)} sessions, mean PnL {mean:,.0f}, sd {sd:,.0f}, "
          f"positive {sum(x > 0 for x in flow)}/{len(flow)}")


if __name__ == "__main__":
    main()
