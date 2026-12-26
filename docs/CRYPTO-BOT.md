# Crypto trend paper bot

Once a day the bot decides how much Bitcoin and Ether to hold, from finished daily prices, and trades the difference on
an Alpaca **paper** account. There is no live mode.

**What to expect.** The rule earned 26.5% a year in 2016-24 with a worst fall of 17%, then ended the sealed 2025-26 test
at -1.5% while holding both coins ended at -48%. It is not proven to make money. This paper run is the remaining clean
test, because every past price has now been used.

## Set up

1. At [Alpaca](https://app.alpaca.markets) open a **new paper account**, separate from the stock bot's, and create its keys.
2. Put them in `.env` as `ALPACA_CRYPTO_PAPER_KEY_ID` and `ALPACA_CRYPTO_PAPER_SECRET_KEY`.
3. Run `scripts\crypto_bot_daily.cmd` once and read the last line it prints.
4. Turn on the daily run: `powershell -ExecutionPolicy Bypass -File scripts\crypto_bot_schedule.ps1`

Results are on the dashboard's **crypto bot** page (`scripts\dashboard.cmd`, then http://127.0.0.1:8765/crypto).
Without keys the bot records its daily signal and places no orders.

## The rule

- For nine look-back lengths from 5 to 360 days: go in when the close is the highest of that window, go out when it falls
  below a trailing midpoint. The position is the share of the nine that are in.
- Sizes shrink when a coin is volatile (25% a year target) and no coin can exceed half the account.
- It trades only when the target is zero or differs from the holding by at least 5% of the account.

## When it refuses to trade

It records the reason and places no order if prices are missing, old or far from the last close, if an order is still
open, if the account is blocked, if it holds anything except BTC and ETH, or if it was given the stock bot's keys.

If the account falls 25% from its peak it sells everything and waits. After reviewing, run
`.venv\Scripts\python -m quantlab.cli crypto-bot resume --reason "..."`. `pause` and `status` work the same way.
`pause` stops new trades but does not sell what the bot holds.

## How to judge it

Compare it with holding both coins from the same start date. The rule traded about 37 times a year, so a few weeks say
nothing. Changing the rule restarts the test.
