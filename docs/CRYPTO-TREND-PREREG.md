# Crypto trend + YouTube rules: pre-registration (2026-12-26)

PAPER research. Written and committed before any strategy result was computed. Harry's request: test what the
top YouTube strategy videos teach, on any market, over several periods and bar sizes, and find something
profitable that the Alpaca paper bot can trade.

## Why crypto

QuantLab has already failed about 45 US-equity ideas (`research/alpha/scoreboard.json`). It listed crypto as out of scope.
Alpaca offers spot crypto on the same paper API. Trend following in crypto has published, fully
specified evidence: Zarattini, Pagani and Barbon (2025), "Catching Crypto Trends".

## Data

| Market | Source | Bars | Development data |
|---|---|---|---|
| BTC, ETH | FMP daily | 1D, 1W (resampled) | 2014 / 2015-08 to 2024-12-31 |
| BTC, ETH | Binance public klines (USDT pairs) | 4h | 2017-08 to 2024-12-31 |
| LTC, XRP, BCH, LINK, DOGE, SOL | FMP daily | 1D | robustness only |
| SPY, gold futures, EUR/USD | FMP daily | 1D, 1W | 2007/08 to 2024-12-31 |

**Coins are today's survivors.** BTC and ETH are the two largest coins in hindsight. That flatters every long rule,
and buy-and-hold most of all.

**Splits:** TRAIN = start..2019, VAL = 2020-21, OOS = 2022-24.

**Holdout:** 2025-01-01 onwards, crypto only, sealed in `research/crypto/HOLDOUT_LOCK.json`, one use. The equity
holdout is separate and stays sealed: SPY is only tested to 2024.

**The holdout is not perfectly blind.** While checking the file format, the author saw the December 2026 prices
(BTC about 49k, ETH about 1.6k), so knows that both fell from their end-2024 level. The author also has general
knowledge of 2025 crypto prices. The primary rule's parameters are copied from the paper, not chosen here, but the
decision to test trend following was made knowing this.

## Execution and costs

- Signal at a bar's close, fill at the next bar's open. Long only, no leverage: Alpaca crypto has no shorting or margin.
- Crypto cost per side: 0.25% Alpaca taker fee + 0.05% slippage = 0.30%. SPY 0.02%, gold 0.03%, EUR/USD 0.02%.
- Idle cash earns nothing (conservative).
- Stops and targets fill inside the bar. If both are touched, the stop fills first. A gap fills at the open.

## Part A. Candidate rules (BTC and ETH, half of equity each)

| ID | Rule | Origin |
|---|---|---|
| **C1 (primary)** | Donchian ensemble. Lookbacks 5, 10, 20, 30, 60, 90, 150, 250, 360 days. Each goes long when the close is the highest close of its lookback. Each exits when the close is below a trailing stop, the higher of yesterday's stop and the midpoint of the lookback's highest and lowest close. Sleeve weight = share of lookbacks that are long x min(1, 25% / 90-day annualised volatility). | Zarattini et al. 2025; leverage cap cut from 2x to 1x |
| C2 | Long while the close is above its 200-day average, else cash. No volatility sizing. | Faber 2007 |
| C3 | Long while the trailing 28-day return is positive, else cash. No volatility sizing. | Liu and Tsyvinski 2021 |

**Rebalancing:** trade a sleeve only when its target goes to zero, or differs from the current weight by at least 5% of
total equity.

**Verdicts**

| Verdict | Condition, all after costs |
|---|---|
| **PROFITABLE** | CAGR above T-bills (about 1.4% / 0.2% / 4.0%) in TRAIN, VAL and OOS, AND the timing test has Holm-adjusted p < 0.05 over the three rules, AND deflated-Sharpe probability above 0.95, counting every configuration run in Parts A and B |
| **BETTER THAN HOLDING** | Also a higher Sharpe and a smaller worst fall than holding the same 50/50 BTC and ETH, in all three splits |
| **PROMISING** | CAGR above T-bills in all three splits, but a statistical test misses |
| **FAILS** | Otherwise |

**Timing test:** shuffle the days (BTC and ETH together) 1,000 times, which keeps the drift and volatility but destroys
trends, and rerun the rule. The p-value is the share of shuffles whose full-period Sharpe is at least as high.

**Robustness for C1, reported and not used to choose:** fills one day late; double costs; 4h and weekly bars with the
same calendar lookbacks; each single lookback; volatility target 15% and 40%; the six other coins; the 1% and 5% best days removed.

## Part B. YouTube rules (descriptive leaderboard)

Fourteen rules, coded from the transcripts of high-view videos, run long-only and long/short on every market and bar size
above. Each uses the video's own stop and target. Where the video leaves something to the eye ("nearest
swing low"), the code uses one fixed reading (lowest low of 10 bars), written next to the rule.

A rule is **profitable** only if its net return is positive in TRAIN, VAL and OOS on that market. With hundreds of
combinations some will pass by luck, so the family is also judged by Hansen's SPA test, and no YouTube rule can be promoted from Part B alone.

## Coding choices fixed before the first result (same day)

- **Part A window.** Both coins must exist, so data starts 2015-08-07 and scoring starts 360 days later (2016-08-01), once every
  lookback is full. All rules, the benchmark and the shuffles use this window. TRAIN is therefore 2016-08..2019.
- **Benchmark.** 50/50 BTC and ETH through the same engine, costs and 5% rebalance rule.
- **Part B window.** Each market starts at its first bar; the first 250 bars are warm-up and are not scored.
- **Counting.** Every Part A, robustness and Part B run is one configuration. Trial Sharpes are measured on daily returns.
- **Part B readings** are listed per rule in `src/quantlab/crypto/youtube.py` (`RULES`), one per rule, none tuned.
- **T-bills** are the fixed averages above, not a daily series.
- **SPA family:** Part B rules on one market and bar size share a calendar, so the test runs on daily returns over the days
  common to all of them, with buy-and-hold not included.

## HOLDOUT EVALUATION

Only the best-verdict rule from Part A (C1 wins ties) is evaluated, once, on 2025-01-01..2026-12-24. It is reported
whatever it shows:

| Holdout result | Condition |
|---|---|
| CONFIRMED | Net return above zero, and a higher Sharpe and smaller worst fall than holding |
| PARTLY CONFIRMED | Net return below zero, but a higher Sharpe and smaller worst fall than holding |
| NOT CONFIRMED | Otherwise |

Even CONFIRMED only earns a place in the paper bot. It is not a real-money recommendation.
