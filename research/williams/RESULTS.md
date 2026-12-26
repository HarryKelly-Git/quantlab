# Williams rules on SPY: results

Net of costs (3 bps a side + 3 bps on stop fills). Splits: TRAIN 1993-2009, OOS 2010-2024. Long only.
Gross = no costs. Optimistic = a stop touched on the entry day is assumed to come before the entry.

| rule | split | CAGR | max fall | Sharpe | trades | win rate | avg trade | t | avg trade gross | CAGR optimistic |
|---|---|---|---|---|---|---|---|---|---|---|
| SPY buy and hold | TRAIN | +7.6% | -55% | 0.47 | | | | | | |
| vb_close | TRAIN | -9.0% | -81% | -1.01 | 1755 | 44% | -8.7 bp | -4.1 | +0.3 bp | -9.0% |
| vb_filtered | TRAIN | -2.7% | -38% | -0.85 | 330 | 41% | -13.7 bp | -3.5 | -4.7 bp | -2.7% |
| vb_bailout | TRAIN | -10.5% | -85% | -0.94 | 1274 | 54% | -14.1 bp | -4.2 | -4.1 bp | +0.6% |
| oops | TRAIN | -4.2% | -54% | -0.64 | 398 | 44% | -17.5 bp | -2.6 | -8.5 bp | -4.2% |
| smash | TRAIN | -3.5% | -54% | -0.56 | 274 | 51% | -20.8 bp | -2.3 | -10.5 bp | -0.9% |
| SPY buy and hold | OOS | +13.8% | -34% | 0.84 | | | | | | |
| vb_close | OOS | -12.5% | -87% | -1.85 | 1606 | 43% | -12.3 bp | -7.2 | -3.3 bp | -12.5% |
| vb_filtered | OOS | -1.9% | -27% | -0.79 | 299 | 42% | -9.3 bp | -3.1 | -0.4 bp | -1.9% |
| vb_bailout | OOS | -15.4% | -92% | -1.71 | 1144 | 53% | -21.3 bp | -7.0 | -10.7 bp | -5.6% |
| oops | OOS | -6.6% | -64% | -1.25 | 426 | 43% | -23.4 bp | -5.0 | -14.4 bp | -6.6% |
| smash | OOS | -2.9% | -43% | -0.53 | 276 | 59% | -15.4 bp | -2.1 | -6.6 bp | -1.2% |

**Verdict: all five FAIL.** No rule beats holding SPY, and in OOS every rule loses money on average even with zero costs.
The high win rates of the bailout rules (53-67%) come from many small wins and a few large stop-outs.
A standalone run that also included 2025-01..2026-12-24 SPY data gave the same picture (not recorded here: equity holdout sealed).
