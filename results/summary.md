# Backtest results

## Against the competitors (full strategy, held-out sessions)

| dealer | mean PnL | sd | positive | customer fills | customer notional | fees | penalties |
|---|---|---|---|---|---|---|---|
| flow | 285,163 | 120,975 | 14/14 | 11,462 | 31.9M | 65,624 | 0 |
| baseline_12bp | 0 | 0 | 0/14 | 0 | 0.0M | 0 | 0 |
| baseline_6bp | -1 | 3 | 5/14 | 55 | 0.0M | 1 | 0 |
| baseline_3bp | -19,582 | 3,910 | 0/14 | 11,641 | 43.4M | 9,849 | 531 |

## Ablations (the flow dealer only)

| variant | mean PnL | sd | mean/sd | positive | customer fills | customer notional | exchange orders | max-risk breaches |
|---|---|---|---|---|---|---|---|---|
| Full strategy | 285,163 | 120,975 | 2.36 | 14/14 | 11,462 | 31.9M | 92,951 | 0 |
| No flow forecast (signal_scale = 0) | -75,989 | 20,776 | -3.66 | 0/14 | 27,482 | 102.4M | 5,146 | 0 |
| No trust filter | 286,441 | 121,903 | 2.35 | 14/14 | 11,459 | 31.8M | 93,216 | 0 |
| Flat quote edges (no class / inventory skew) | 292,278 | 120,759 | 2.42 | 14/14 | 10,811 | 28.3M | 92,684 | 0 |
| No per-ticket concession | 303,396 | 121,334 | 2.50 | 14/14 | 7,010 | 26.0M | 91,843 | 0 |
| No interval-start batch | 262,226 | 117,574 | 2.23 | 14/14 | 12,804 | 40.4M | 101,009 | 0 |
