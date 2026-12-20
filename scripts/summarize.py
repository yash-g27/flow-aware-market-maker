"""Turn backtest CSVs into the markdown tables in results/summary.md.

    python scripts/summarize.py
"""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
VARIANTS = {
    "full": "Full strategy",
    "no_flow_forecast": "No flow forecast (signal_scale = 0)",
    "no_trust_filter": "No trust filter",
    "flat_quote_edges": "Flat quote edges (no class / inventory skew)",
    "no_ticket_concession": "No per-ticket concession",
    "no_start_batch": "No interval-start batch",
}


def load(label):
    rows = defaultdict(list)
    with open(RESULTS / f"backtest_{label}.csv") as f:
        for r in csv.DictReader(f):
            rows[r["dealer"]].append(r)
    return rows


def stats(rows):
    pnl = [float(r["pnl"]) for r in rows]
    mean = statistics.mean(pnl)
    sd = statistics.stdev(pnl) if len(pnl) > 1 else 0.0

    def avg(key):
        return statistics.mean(float(r[key]) for r in rows)
    return {
        "sessions": len(pnl), "mean": mean, "sd": sd, "sharpe": mean / sd if sd else float("nan"),
        "positive": sum(p > 0 for p in pnl), "orders": avg("customer_trades"), "notional": avg("customer_notional"),
        "exchange": avg("exchange_trades"), "fees": avg("fees"), "penalties": avg("penalties"),
        "breaches": sum(int(r["breaches"]) for r in rows),
    }


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def main():
    lines = ["# Backtest results", ""]
    full = load("full")
    lines += ["## Against the competitors (full strategy, held-out sessions)", ""]
    rows = []
    for dealer, data in sorted(full.items(), key=lambda kv: -stats(kv[1])["mean"]):
        s = stats(data)
        rows.append([dealer, f"{s['mean']:,.0f}", f"{s['sd']:,.0f}", f"{s['positive']}/{s['sessions']}",
                     f"{s['orders']:,.0f}", f"{s['notional'] / 1e6:,.1f}M", f"{s['fees']:,.0f}", f"{s['penalties']:,.0f}"])
    lines += [table(["dealer", "mean PnL", "sd", "positive", "customer fills", "customer notional", "fees",
                     "penalties"], rows), ""]

    lines += ["## Ablations (the flow dealer only)", ""]
    rows = []
    for label, name in VARIANTS.items():
        if not (RESULTS / f"backtest_{label}.csv").exists():
            continue
        s = stats(load(label)["flow"])
        rows.append([name, f"{s['mean']:,.0f}", f"{s['sd']:,.0f}", f"{s['sharpe']:.2f}", f"{s['positive']}/{s['sessions']}",
                     f"{s['orders']:,.0f}", f"{s['notional'] / 1e6:,.1f}M", f"{s['exchange']:,.0f}", f"{s['breaches']}"])
    lines += [table(["variant", "mean PnL", "sd", "mean/sd", "positive", "customer fills", "customer notional",
                     "exchange orders", "max-risk breaches"], rows), ""]
    text = "\n".join(lines)
    (RESULTS / "summary.md").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
