# GitHub strategies and allocation rules: results (2026-12-26)

Plan fixed first: [GITHUB-STRATEGIES-PREREG.md](GITHUB-STRATEGIES-PREREG.md). **Nothing passed, so the paper bot is unchanged.**

## Ready-made bots on Bitcoin, 2018-2024, 0.30% a side

| Step | Left |
|---|---|
| Different Freqtrade strategies | 1,437 |
| Ran (271 broken or missing files, 120 too slow) | 1,046 |
| Traded at least 30 times | 750 |
| Not caught using future prices | 722 |
| Made money in all three periods | 37 |
| Also beat holding Bitcoin on Sharpe in all three | 2 |
| Passed the luck tests | 0 |

- The median strategy lost 89%. At 0.10% a side it still lost 35%.
- Luck tests: SPA against holding p = 0.77, against cash p = 0.21. Best deflated-Sharpe probability 0.42; the bar was 0.95.
- 50 of the 722 come from repos last changed before 2022. Seven of those made money in 2018-21; five still did in 2022-24 and
  one beat holding.
- On Ether, 11 of the 4-hour winners were rerun: four had a positive Sharpe in every period and two beat holding.

**Final check, 2025-01-01 to 2026-12-24, run once after `research/github/FINAL_CHECK_LOCK.json` was committed**

| | Total | Worst fall |
|---|---|---|
| AlligatorStrategy | -32% | -41% |
| VolatilitySystem (its position top-ups and shorts not simulated) | -16% | -44% |
| Holding Bitcoin | -48% | -66% |

Both lost money. Neither goes into the bot.

## ETF allocation, July 2008 to 2024

23 of 24 rules beat T-bills in all three periods. None passed the luck bar (best 0.80, needed 0.95), and none beat both the S&P 500 and
60/40 on Sharpe and worst fall in every period. Best Sharpe gain over 60/40: p = 1.00 after Holm. 166 runs counted.
The S&P 500 held with a 12% volatility limit made 10.0% a year with a worst fall of 20%, against 11.8% and 47% for holding.

## Departures from the plan

- The look-ahead check ran on the 189 strategies that made money over the full period, not on all of them. A losing strategy cannot pass.
- Its first version tested one fixed window and missed two obvious cheats that rarely trade. It was replaced by a check at each
  strategy's own signal bars, which caught 28. Tightening it could only remove strategies.
- Time limit of 60 CPU seconds per strategy. Old library versions (pandas 2.2, numpy 1.26) were used because the strategies were written for them.
- Stops and profit targets were filled on 1-minute bars, more precise than the plan's native bars. A trailing stop raised by a
  bar's high is only filled in that bar if the bar closes through it.
- Monthly fund rules decide on the first trading day of the month instead of the last day of the previous one.
- The deflated Sharpe uses the no-skill sampling variance, the lenient choice. Nothing passed even so.

## Limits

One coin, one exchange's prices, long only. "Approximate" strategies have live-trade code that was not run. The 1,437 are Freqtrade files
only: 763 different TradingView scripts and the Jesse, Backtrader and QuantConnect strategies were downloaded and counted, but not run.

## Files

`research/github/strategies.csv` lists every strategy with its result. Code: `scripts/research/github/` (`box.sh` is the sandbox; paths are
those of the research machine) and `src/quantlab/allocation/`. No third-party strategy code is stored in this repository.
