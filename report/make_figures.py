"""Figures for the report, from the dataset and the backtest results.

    python report/make_figures.py
"""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for _font in Path("/usr/share/texmf/fonts/opentype/public/tex-gyre").glob("texgyretermes-*.otf"):
    font_manager.fontManager.addfont(str(_font))

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flowmm.dealers.baseline import BaselineDealer
from flowmm.exchange.impact import ImpactBook, walk_the_book
from flowmm.exchange.simulator import SessionRunner
from flowmm.generator.session import read_session
from flowmm.strategy import calibration as calib
from flowmm.strategy.calibration import Calibration
from flowmm.strategy.dealer import FlowDealer
from flowmm.universe import TICKS_PER_INTERVAL, Universe

OUT = ROOT / "report" / "figures"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SHOWCASE = 7

BLUE, ORANGE, AQUA, GRAY = "#3b6a9a", "#c47a5a", "#6f9a7e", "#b8bcc2"
INK, INK2, GRID = "#1a1a1a", "#555555", "#e8e8e8"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
})


def end_labels(ax, items, min_gap):
    """Direct labels at line ends, nudged apart so they never overlap."""
    items = sorted(items, key=lambda it: it[1])
    placed = []
    for x, y, text in items:
        if placed and y - placed[-1][1] < min_gap:
            y = placed[-1][1] + min_gap
        placed.append((x, y, text))
    for x, y, text in placed:
        ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7.5,
                    color=INK, annotation_clip=False)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"Creator": None, "Producer": None})
    plt.close(fig)


def load_results(label):
    rows = defaultdict(list)
    with open(RESULTS / f"backtest_{label}.csv") as f:
        for r in csv.DictReader(f):
            rows[r["dealer"]].append(r)
    return rows


# ---- the market -------------------------------------------------------------------------------
def price_paths(universe, session):
    ids = universe.ids
    t = np.arange(len(session.prices)) / TICKS_PER_INTERVAL
    fig, ax = plt.subplots(figsize=(7.0, 2.2))
    event = max(session.events, key=lambda e: abs(e["pct"])) if session.events else None
    shown = [event["product_id"]] if event else []
    shown += [p for p in universe.base_ids if p not in shown][:2]
    formula = next(p for p in universe.formula_ids if any(a in shown for a, _ in universe.formulas[p]))
    labels = []
    for p, color, ls in zip(shown + [formula], (BLUE, AQUA, GRAY, ORANGE), ("-", "-", "-", (0, (4, 1.5)))):
        series = 100 * session.prices[:, ids.index(p)] / session.prices[0, ids.index(p)]
        ax.plot(t, series, color=color, lw=1.0, ls=ls)
        kind = "formula" if p in universe.formulas else "independent"
        labels.append((t[-1], series[-1], f"{p} ({kind})"))
    end_labels(ax, labels, min_gap=3.2)
    if event:
        x = event["interval"] - 1
        ax.axvline(x, color=INK2, lw=0.6, ls=(0, (3, 3)))
        ax.text(x + 1.5, ax.get_ylim()[1], f"event on {event['product_id']}: {event['pct']:+.2f}%",
                va="top", fontsize=7.5, color=INK2)
    ax.set_xlabel("interval")
    ax.set_ylabel("price, start = 100")
    ax.set_xlim(0, t[-1])
    save(fig, "price_paths")


def customer_accuracy(cal):
    customers = list(cal.accuracy)
    acc = [cal.accuracy[c] for c in customers]
    colors = [BLUE if a > 0.53 else ORANGE if a < 0.47 else GRAY for a in acc]
    fig, ax = plt.subplots(figsize=(3.35, 2.3))
    ax.barh(customers, [a - 0.5 for a in acc], left=0.5, color=colors, height=0.6)
    ax.axvline(0.5, color=INK2, lw=0.8)
    ax.set_xlim(0.42, 0.58)
    ax.set_ylim(len(customers) - 0.5, -1.6)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("estimated accuracy")
    ax.text(0.505, -1.0, "informed", color=BLUE, fontsize=7.5, va="center")
    ax.text(0.495, -1.0, "contrarian", color=ORANGE, fontsize=7.5, va="center", ha="right")
    ax.tick_params(axis="y", labelsize=7)
    save(fig, "customer_accuracy")


def horizon_information(universe, sessions):
    E = universe.exposures()
    col = {p: i for i, p in enumerate(universe.ids)}
    base_idx = [col[b] for b in universe.base_ids]
    gains = []
    horizons = list(range(1, 13))
    for h in horizons:
        total = defaultdict(lambda: [0, 0])
        for s in sessions:
            values = s.prices[:, base_idx] @ E.T
            flow = [(k, o, c, col[p], side) for k, o, c, p, side, _ in s.rfqs]
            for c, (a, n) in calib._agreement(values, flow, h).items():
                total[c][0] += a
                total[c][1] += n
        gains.append(calib._information(total))
    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    ax.plot(horizons, gains, color=BLUE, lw=1.6, marker="o", ms=4)
    best = horizons[int(np.argmax(gains))]
    ax.annotate(f"peak at {best} intervals", (best, max(gains)), xytext=(8, -14), textcoords="offset points",
                fontsize=7.5, color=INK)
    ax.set_xlabel("look-ahead horizon (intervals)")
    ax.set_ylabel("log-likelihood gain (nats)")
    ax.set_xticks(horizons[::2])
    save(fig, "horizon_information")


def impact_profile(universe):
    p = universe.base_ids[0]
    spec = universe.specs[p]
    k, half_life, price = spec["liquidity"], spec["impact_half_life"], 100.0
    cap = 0.012
    steps = 120
    t = np.arange(steps) * 0.5

    def path(schedule):
        book = ImpactBook(1, np.array([cap]))
        out, cost = [], 0.0
        for r in range(steps):
            lots = schedule.get(r, 0)
            if lots:
                x0 = book.outstanding()[0]
                avg, x1 = walk_the_book(price, x0, cap, "BUY", lots, k)
                cost += lots * (avg - price)
                book.add(0, x1 - x0, half_life)
            out.append(price * np.exp(book.outstanding()[0]))
            book.decay(0.5)
        return np.array(out), cost

    one, c1 = path({0: 40})
    sliced, c2 = path({0: 10, 10: 10, 20: 10, 30: 10})
    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    ax.plot(t, one, color=BLUE, lw=1.4, label=f"40 lots at once (cost {c1:.2f})")
    ax.plot(t, sliced, color=ORANGE, lw=1.4, ls=(0, (4, 1.5)), label=f"4 x 10 lots, 5 s apart (cost {c2:.2f})")
    ax.axhline(price, color=INK2, lw=0.6, ls=(0, (3, 3)))
    ax.set_xlabel("seconds")
    ax.set_ylabel("screen price")
    ax.legend(fontsize=7, loc="upper right")
    save(fig, "impact_profile")


# ---- the strategy in a session ----------------------------------------------------------------
class Recorder(SessionRunner):
    """Records mark-to-value equity per interval and the flow dealer's forecasts."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.equity = defaultdict(list)
        self.forecasts = []
        match = self.exchange.match

        def recorded(orders, quotes):
            results = match(orders, quotes)
            ex = self.exchange
            value = ex.E @ ex.fair()[ex.base_idx]
            for name, a in self.accounts.items():
                self.equity[name].append(a.cash + float(a.q @ value))
            flow = self.dealers["flow"]
            if flow.ready and ex.row % TICKS_PER_INTERVAL == TICKS_PER_INTERVAL - 1:
                self.forecasts.append((ex.row, np.log(flow.value / flow.fair.settle)))
            return results
        self.exchange.match = recorded


def run_showcase(universe, cal, session):
    dealers = {"flow": FlowDealer(cal), "baseline_3bp": BaselineDealer(3.0), "baseline_6bp": BaselineDealer(6.0),
               "baseline_12bp": BaselineDealer(12.0)}
    rec = Recorder(universe, session, dealers, seed=SHOWCASE)
    rec.run()
    return rec


def equity_curve(rec):
    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    labels = []
    for name, color, label, ls in (("flow", BLUE, "flow-aware dealer", "-"), ("baseline_3bp", ORANGE, "baseline 3 bp", (0, (4, 1.5))),
                                   ("baseline_6bp", GRAY, "baseline 6 bp", ":")):
        y = np.array(rec.equity[name]) / 1e3
        ax.plot(np.arange(1, len(y) + 1), y, color=color, lw=1.1, ls=ls)
        ax.plot([], [], color=color, lw=1.3, ls=ls, label=label)
    ax.legend(fontsize=7, loc="upper left")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlabel("interval")
    ax.set_ylabel("PnL marked to fair value (thousands)")
    save(fig, "equity_curve")


def forecast_calibration(universe, session, rec):
    E = universe.exposures()
    col = {p: i for i, p in enumerate(universe.ids)}
    values = session.prices[:, [col[b] for b in universe.base_ids]] @ E.T
    horizon = 30
    xs, ys = [], []
    for row, f in rec.forecasts:
        if row + horizon < len(values):
            xs.append(f)
            ys.append(np.log(values[row + horizon] / values[row]))
    x, y = np.concatenate(xs) * 1e4, np.concatenate(ys) * 1e4
    keep = np.abs(x) > 0.5
    x, y = x[keep], y[keep]
    edges = np.quantile(x, np.linspace(0, 1, 13))
    mids, means, errs = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x <= hi)
        mids.append(x[m].mean())
        means.append(y[m].mean())
        errs.append(y[m].std() / np.sqrt(m.sum()))
    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    lim = max(abs(m) for m in mids) * 1.35
    ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.6, ls=(0, (3, 3)))
    ax.errorbar(mids, means, yerr=errs, fmt="o", color=BLUE, ms=4.5, lw=1, capsize=0, mec="white", mew=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("forecast move (bp)")
    ax.set_ylabel("realised move, next 3 intervals (bp)")
    ax.text(0.04, 0.92, "dashed: forecast = outcome", transform=ax.transAxes, fontsize=7, color=INK2)
    save(fig, "forecast_calibration")


# ---- backtest results ----------------------------------------------------------------------------
def session_pnl():
    rows = load_results("full")
    sessions = [int(r["session"]) for r in rows["flow"]]
    flow = [float(r["pnl"]) / 1e3 for r in rows["flow"]]
    base = [float(r["pnl"]) / 1e3 for r in rows["baseline_3bp"]]
    x = np.arange(len(sessions))
    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    ax.bar(x - 0.2, flow, 0.38, color=BLUE, label="flow-aware dealer")
    ax.bar(x + 0.2, base, 0.38, color=ORANGE, label="baseline 3 bp")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(x, [str(s) for s in sessions], fontsize=7)
    ax.set_xlabel("held-out session")
    ax.set_ylabel("PnL (thousands)")
    ax.legend(fontsize=7, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.13))
    save(fig, "session_pnl")


VARIANTS = [("full", "Full strategy"), ("no_ticket_concession", "No ticket concession"),
            ("flat_quote_edges", "Flat quote edges"), ("no_trust_filter", "No trust filter"),
            ("no_start_batch", "No start batch"), ("no_flow_forecast", "No flow forecast")]


def ablations():
    stats = []
    for label, name in VARIANTS:
        rows = load_results(label)["flow"]
        pnl = [float(r["pnl"]) / 1e3 for r in rows]
        fills = statistics.mean(float(r["customer_trades"]) for r in rows)
        stats.append((name, statistics.mean(pnl), statistics.stdev(pnl) / np.sqrt(len(pnl)), fills, label))

    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    names = [s[0] for s in stats]
    colors = [BLUE if s[4] == "full" else (ORANGE if s[1] < 0 else GRAY) for s in stats]
    ax.barh(names, [s[1] for s in stats], xerr=[s[2] for s in stats], color=colors, height=0.6,
            error_kw={"lw": 0.8, "ecolor": INK2})
    ax.axvline(0, color=INK2, lw=0.6)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("mean PnL per session (thousands)")
    ax.tick_params(axis="y", labelsize=7.5)
    save(fig, "ablation_pnl")

    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    ax.barh(names, [s[3] / 1e3 for s in stats], color=[BLUE if s[4] == "full" else GRAY for s in stats], height=0.6)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("customer fills per session (thousands)")
    ax.tick_params(axis="y", labelsize=7.5)
    save(fig, "ablation_fills")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    universe = Universe.load(DATA / "universe.json")
    cal = Calibration.load(DATA / "calibration.json")
    session = read_session(DATA / "sessions" / f"session_{SHOWCASE:03d}")
    train = [read_session(DATA / "sessions" / f"session_{i:03d}") for i in range(1, 7)]
    price_paths(universe, session)
    customer_accuracy(cal)
    horizon_information(universe, train)
    impact_profile(universe)
    session_pnl()
    ablations()
    rec = run_showcase(universe, cal, session)
    equity_curve(rec)
    forecast_calibration(universe, session, rec)
    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()
