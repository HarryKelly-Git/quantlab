# Larry Williams short-term rules on SPY (LW_williams), 2026-12-26

PAPER research. Harry asked to copy and test the strategy of the TikTok account `@thegodfatheroftrading`.

## What the account actually shows

Checked 2026-12-26: `@thegodfatheroftrading` has 1 follower, 0 videos and 0 likes. Its bio only advertises
"FREE Trading Signals" through a Telegram channel. It publishes no strategy, so there is nothing of its own to copy.
The Telegram channel was not opened: paid or "free" signal channels are not a testable rule set.

"The Godfather of Trading" clips that circulate on TikTok come from Larry Williams' October 2025 interview
("The Godfather Of Trading: My Final Warning To The Next Generation!"). His short-term rules are published
(Long-Term Secrets to Short-Term Trading, 1999) and fully specified, so those are tested here instead.

**Not pre-registered in the strict sense.** The rules below were fixed from his published versions before any result,
but the same session first ran them in a standalone script (on SPY to 2026-12-24) and then wrote this file.
No rule or parameter was changed after seeing results, except one bug fix: the first `vb_bailout` version put
its stop exactly at the open, which every day's low touches, so every trade stopped out. The stop is now
open - 0.5 x prior range. The standalone run also saw 2025-26 SPY data; this study's recorded runs stop at 2024-12-31,
so QuantLab's sealed equity holdout stays unused.

## Rules (long only, SPY, daily dividend-adjusted bars)

| id | entry | exit |
|---|---|---|
| vb_close | buy stop at open + 0.5 x prior day's range | same day's close |
| vb_filtered | as vb_close, only in the last 3 / first 3 sessions of a month and when the prior close > 20-day average | same day's close |
| vb_bailout | as vb_close | stop at open - 0.5 x prior range; first profitable open; else close of the 10th session |
| oops | open below prior low, buy stop at the prior low | same day's close |
| smash | prior day closed below the low of the day before; buy stop at the smash day's high | stop at its low; first profitable open; else 5th session's close |

Not tested: his market selection with COT positioning, open interest and seasonal cycles across futures markets.
That needs futures and COT data QuantLab does not have, and he says himself it is a filter, not a timing tool.

## Costs and fills

3 bps per side on every fill, plus 3 bps slippage on stop-order fills. A stress run doubles both, a gross run sets both
to zero. Daily bars hide the order of the high and the low, so a stop touched on the entry day is assumed to hit after
the entry; `base_optimistic_fills` assumes the opposite. Idle cash earns nothing. Sharpe uses rf = 0.

## Splits and data

TRAIN 1993-01-29..2009-12-31, OOS 2010-01-01..2024-12-31. SPY from FMP (`historical-price-eod-dividend-adjusted`),
not committed. Benchmark: SPY buy and hold over the same split.

## Pass condition (fixed before the recorded run)

A rule passes only if, net of base costs, OOS CAGR beats SPY buy and hold OR its OOS Sharpe beats buy and hold's with
a positive mean trade at t >= 2. Otherwise it FAILS.

## Result

See `research/williams/results.json` and the LW_williams rows in `research/alpha/ledger.jsonl`.
**All five rules FAIL.** None has a positive mean trade even before costs in the OOS split; see the table in
`research/williams/RESULTS.md`.
