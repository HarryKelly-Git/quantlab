# GitHub strategies and allocation rules: pre-registration (2026-12-26)

Written and committed before any result. Harry asked for every trading repo and skill, tested harder. The aim is an
answer that survives being one of thousands of tries.

## Collection (done, no results seen)

- 40 GitHub searches returned 5,450 different trading repositories; the 1,491 most relevant were downloaded.
  Selected: 100+ stars, or a skill repo with 2+, or a strategy repo with 10+; under 120 MB.
- They hold 5,198 different skill files and 1,437 different Freqtrade strategy files (duplicates removed by content).
- Nothing is installed. Strategy code runs only in a sandbox with no network, no credentials and an unprivileged user.

## Part D. Every Freqtrade strategy, on Bitcoin

**Data:** Bitstamp BTC/USD 1-minute prices (ff137/bitstamp-btcusd-minute-data), resampled to each strategy's own bar size.
Data before 2018 is warm-up. Scoring is 2018-01-01 to 2024-12-31. TRAIN 2018-19, VAL 2020-21, OOS 2022-24.
Its 4-hour closes match the Binance data used earlier (median gap 0.07%).

**Execution:** long only, all equity in one position. Signal at the close, fill at the next open. The strategy's own
stop, trailing stop and profit table fill inside the bar, stop first. Cost 0.30% a side (Alpaca taker fee plus
slippage), and 0.10% a side for information only.

**Known gaps, reported per strategy:** Python callbacks that need a live trade (custom stops, custom exits, position
top-ups, entry confirmation) are not run; short signals are ignored. A strategy that needs other pairs gets Bitcoin prices
for them only if it asks for a longer bar size of the same pair; otherwise it counts as could-not-run.

**Look-ahead check:** signals are recomputed on data cut off at an earlier date. Any strategy whose past signals
change is labelled LOOK-AHEAD and cannot pass.

**Gates, in order**
1. Ran, at least 30 trades, no look-ahead.
2. Net profit in TRAIN, VAL and OOS.
3. Higher Sharpe than holding Bitcoin in all three.
4. Hansen SPA test against holding, over every strategy that ran: p below 0.05.
5. Deflated-Sharpe probability above 0.95, counting every strategy run here plus the 360 earlier set-ups.

PROFITABLE needs gates 1, 2, 4 and 5. Gate 3 alone, or 1 and 2 alone, is PROMISING at most.

**Published before the test period:** strategies whose repo was last changed before 2022 could not have been tuned on
2022-24. Their OOS results are reported separately, as the fairest view of whether published strategies keep working.

**Final check:** at most three survivors of gates 1 to 3, highest worst-period Sharpe first, are run once on 2025-01-01 to
2026-12-24, with a lock file. If none survives, that data is not opened. This is a second look at a period in which Bitcoin
is already known to have fallen (docs/CRYPTO-TREND-PREREG.md), so it can reject a rule but cannot prove one.

## Part E. Published allocation rules on ETFs

These recur across the downloaded repos (for example TuringTrader's book strategies and 151 Trading Strategies) and suit
Alpaca. QuantLab had tested single-market timing and stock picking, but not cross-asset allocation.

**Data:** Yahoo daily prices with dividends, 31 ETFs, ending 2024-12-31. The sealed 2025+ stock period is not touched.
Scoring starts 2008-07 (12 months after the newest core fund) and TRAIN is to 2013, VAL 2014-18, OOS 2019-24.
**Execution:** decided at a close, filled at the next close, 0.05% a side. Idle cash earns the T-bill fund.

Rules with their published settings, none tuned here:

| ID | Rule |
|---|---|
| E01-E03 | Fixed mixes, monthly: 60/40 (SPY/IEF); Permanent (25% each SPY, TLT, GLD, BIL); All Weather (30 SPY, 40 TLT, 15 IEF, 7.5 GLD, 7.5 DBC) |
| E04 | Faber GTAA-5: SPY, EFA, IEF, VNQ, DBC, each held only above its 10-month average |
| E05 | Faber sector momentum: top 3 of 9 sectors by mean 1,3,6,9,12-month return |
| E06 | Global Equity Momentum: 12-month SPY vs EFA, AGG when SPY trails T-bills |
| E07 | Accelerating Dual Momentum: mean 1,3,6-month, SPY vs EFA, TLT when both negative |
| E08 | VAA-G4: SPY, EFA, EEM, AGG; safe LQD, IEF, SHY; 13612W momentum |
| E09 | PAA (protection 2), 12 assets, top 6, safe IEF |
| E10 | DAA-G12: canary EEM and AGG |
| E11 | HAA: canary TIP, 8 assets, top 4 |
| E12 | FAA: momentum, volatility and correlation ranks, top 3 of 7 |
| E13 | Multi-asset time-series momentum: 12-month sign, inverse volatility, 10% volatility target, no leverage |
| E14 | Inverse-volatility risk parity over SPY, TLT, GLD, DBC, IEF |
| E15 | SPY volatility target 12%, no leverage |
| E16 | Donchian ensemble (rule C1) over SPY, EFA, EEM, TLT, GLD, DBC, VNQ |
| E17-E18 | SSO, and UPRO, held only when SPY is above its 200-day average |
| E19 | TQQQ held only when QQQ is above its 200-day average |
| E20 | 55% UPRO, 45% TMF, quarterly |
| E21 | Universal Investment Strategy: SPY/TLT mix with the best 72-day modified Sharpe |
| E22 | RSI(2) on SPY and QQQ: buy below 10 above the 200-day average, sell above the 5-day average |
| E23 | Internal bar strength on SPY and QQQ: buy below 0.2, sell above 0.8 |
| E24 | Equal blend of E04, E08, E11 and E13 |

Leveraged funds start in 2009-10 and are scored from their own first usable day.

**Verdicts**
- **PROFITABLE:** beats T-bills in TRAIN, VAL and OOS, and deflated-Sharpe probability above 0.95 on returns above T-bills,
  counting all of Part E including robustness runs.
- **BETTER THAN HOLDING:** also a higher Sharpe and a smaller worst fall than both SPY and 60/40 in all three periods.
- **PROMISING:** beats T-bills in all three only. **FAILS:** otherwise.

Most of these earn money because stocks, bonds and gold rose. PROFITABLE therefore means "made money reliably", not
"skill". Only BETTER THAN HOLDING, with a block-bootstrap p below 0.05 (Holm-adjusted) for the Sharpe gain over 60/40, would be evidence of skill.

**Robustness, reported and not used to choose:** one day later; costs times 4; momentum look-backs times 0.75 and 1.25; four
different trading days in the month; and the worst rolling three years.

**What reaches the bot:** the best verdict, then the highest worst-period Sharpe. If nothing passes, nothing changes.
