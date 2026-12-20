# Flow-Aware Market Maker

A dealer that quotes customer RFQs across a 300-product market and makes its money by reading the
customers' order flow: some customers know where prices are going, some are reliably wrong, and most
are noise. The project has three parts:

1. **A synthetic market generator**: price paths, formula-linked products, informed and contrarian
   customers, and price events, with hidden settings drawn fresh for every session.
2. **An exchange simulator**: RFQ auctions between several dealers, an order book with liquidity
   impact that decays, three tiers of position limits, and delayed settlement.
3. **The strategy**: a fair-value filter, a Bayesian flow forecast, inventory-aware quoting and
   cost-aware execution, all kept inside the risk limits.

**Full write-up: [`report/report.pdf`](report/report.pdf)** (market model, strategy derivation, calibration, results and ablations).

On 14 held-out sessions the strategy earns a **mean of 285k per session (positive in 14 of 14, mean/sd 2.36)**
against three baseline dealers, with no risk-limit breaches. Without the flow forecast the same
machinery loses 76k per session.

## The market

**Products.** 50 independent products follow geometric random walks (per-interval volatility
0.6–1.5 %). 250 formula products are weighted sums of earlier products, so each is a fixed linear
combination of the independent ones. A formula product trades around its formula value with a small
mean-reverting AR(1) premium, and settles exactly on its formula.

**Sessions.** A session is a sequence of 5-second intervals with 10 price updates each. Every interval
brings 0–320 RFQs (size 2, 4 or 10, all-or-nothing). Dealers quote; at the end of the interval each RFQ
goes to the best quote within the customer's hidden limit, measured against the impact-free fair price.

**Customers.** Twelve customers, each with a hidden accuracy x: the probability that their side agrees
with the product's fair move over the next six intervals. Three are informed (x ≈ 0.55), three are
contrarian (x ≈ 0.44), six are noise (x = 0.5). Customers only know about price events that have
already happened.

**Price events.** Permanent jumps of about 0.5–2 % on single independent products. Their windows are
announced; their timing, direction and size are not.

**Exchange trading.** An order of n lots walks the book: lot i fills at P·e^(±i/k), and the price moves
to P·e^(±n/k). The impact is capped per product and decays with a random half-life. Trading an
independent product moves the formula products built on it only by a small damped share. Fees are
2.5 bp of notional.

**Limits.** Each product and each of 50 product groups has three tiers: an interval limit checked
after every match, a session limit checked at settlement, and a max-risk limit checked after every
fill. Max-risk breaches are charged per unit and counted; more than ten halt the dealer.

**Settlement.** Fair value one interval after the close, without any dealer's impact, so nothing
settles at a price a dealer saw or pushed.

**Hidden per session.** Customer limit range, impact caps, damping, half-life spread and the event
rule are drawn for each session (`flowmm/generator/scenario.py`), so a strategy is tested across
conditions rather than fitted to one.

## The strategy

`flowmm/strategy/` is split by responsibility:

| Module | What it does |
|---|---|
| `fair_value.py` | Explains the screen as settle × e^(impact + premium). Each update it corrects the independent-product estimates by a weighted least-squares projection of the screen error, then splits the residual between decaying dealer impact and the formula premium. |
| `flow_signal.py` | Every RFQ is a vote worth the log-odds of its customer's accuracy (contrarians count against their side). Proportional products share a vote count. For net vote odds o and a move so far of z standard deviations, the expected remaining move is `c·tanh(o/2)·e^(−z²/2) / (1 + tanh(o/2)·tanh(c·z))` with c = √(2/π), scaled by the time left on the vote. A trust filter scores each customer class once its horizon has passed and fades it out if it stops performing. |
| `quoting.py` | Quotes around value × (1 + forecast), with edges that depend on the customer's class and on whether the fill reduces or adds to inventory, plus a small per-ticket concession. RFQs whose fill could break a limit are not quoted. |
| `execution.py` | Repairs limit breaches first. Otherwise it trades the forecast where it beats fees plus a margin, sized at `k·(edge − cost)` lots (the impact-optimal size), best opportunities first, with limit prices at the forecast value. The interval-start batch trades larger and favours position-reducing orders. |
| `risk.py` | Tracks the position envelope (positions plus every quote that might still fill) against product, group and max-risk limits. |
| `calibration.py` | Learns per-update volatilities, customer accuracies and the flow horizon from training sessions. The horizon is chosen by maximum likelihood gain over a coin flip; accuracies not significantly different from 0.5 are set to 0.5. |
| `dealer.py` | `FlowDealer` wires the pieces together. |

Every setting is in `StrategyParams` (`params.py`).

## Results

Data: 20 sessions of 200 intervals. Sessions 1–6 are used only for calibration, and sessions 7–20 only
for testing. Competitors are baseline dealers quoting the screen ±3, 6 and 12 bp.

| dealer | mean PnL | sd | positive | customer fills | customer notional |
|---|---|---|---|---|---|
| **flow** | **285,163** | 120,975 | 14/14 | 11,462 | 31.9M |
| baseline 3 bp | −19,582 | 3,910 | 0/14 | 11,641 | 43.4M |
| baseline 6 bp | −1 | 3 | 5/14 | 55 | 0.0M |
| baseline 12 bp | 0 | 0 | 0/14 | 0 | 0.0M |

### Ablations

| variant | mean PnL | mean/sd | customer fills | customer notional |
|---|---|---|---|---|
| Full strategy | 285,163 | 2.36 | 11,462 | 31.9M |
| No flow forecast | −75,989 | −3.66 | 27,482 | 102.4M |
| No trust filter | 286,441 | 2.35 | 11,459 | 31.8M |
| Flat quote edges | 292,278 | 2.42 | 10,811 | 28.3M |
| No per-ticket concession | 303,396 | 2.50 | 7,010 | 26.0M |
| No interval-start batch | 262,226 | 2.23 | 12,804 | 40.4M |

What this shows:

- **The flow forecast is the edge.** Without it the dealer still wins plenty of RFQs, but it is picked
  off by the informed customers and loses money every session.
- **The quote skews and the per-ticket concession buy order count.** They give up about 6 % of PnL for
  64 % more fills. They are there for objectives that reward volume as well as PnL. For pure PnL, set
  `order_concession_usd=0`.
- **The interval-start batch adds about 9 % of PnL** by trading fresh votes before the price moves.
- **The trust filter is insurance.** Customers in this dataset never change behaviour, so it makes no
  difference here. It matters when a customer class stops behaving as calibrated.

Full tables: [`results/summary.md`](results/summary.md). Per-session rows: `results/backtest_*.csv`.

## Dataset

`data/` holds everything needed to reproduce the results:

```
data/
  universe.json            products, formulas, start prices, volatilities, specs, groups
  calibration.json         what the strategy learned from sessions 1-6
  sessions/manifest.json   generator settings and seed
  sessions/session_NNN/
    prices.csv.gz          fair price per update (events included, no dealer impact)
    rfqs.csv.gz            interval, order_id, customer_id, product_id, side, quantity
    events.csv             announced windows, plus where and how far each event landed
    scenario.json          the hidden settings drawn for the session
```

`prices.csv.gz` has one row per update: `update, interval, P001 ... P300`.

## Quick start

```bash
pip install -r requirements.txt

python scripts/generate_dataset.py --sessions 20 --intervals 200 --seed 2026   # rebuilds data/
python scripts/calibrate.py --train 1-6
python scripts/backtest.py --test 7-20                                          # full strategy
python scripts/backtest.py --test 7-20 --set signal_scale=0 --label no_flow_forecast
python scripts/summarize.py

python -m pytest
```

To write your own dealer, implement `quote(orders, market, portfolio) -> {order_id: price | None}` and
`hedge(market, portfolio) -> [(product, side, quantity[, limit_price])]`, optionally
`on_market(market, portfolio)` (same return type as `hedge`), and pass it to
`flowmm.exchange.simulator.SessionRunner`. `flowmm/dealers/baseline.py` is a minimal example.

## Layout

```
flowmm/
  universe.py          product universe: generation, formulas, exposures
  generator/           scenario draws, price paths and events, customer flow, session files
  exchange/            impact model, accounts and limits, exchange core, session runner
  strategy/            the flow-aware dealer
  dealers/baseline.py  competitor dealer
scripts/               dataset, calibration, backtest, summary
tests/                 exchange mechanics, generator, strategy
results/               backtest outputs
report/                LaTeX report, its figures and make_figures.py
data/                  universe, calibration and the 20 sessions
```
