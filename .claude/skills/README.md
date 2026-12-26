# Project skills

Third-party Claude Code skills, copied unmodified (their own test folders left out) after reading every file.
Their scripts use only the standard library or numpy and make no network calls.

| Skill | Source | Commit | Licence |
|---|---|---|---|
| backtest-expert | github.com/tradermonty/claude-trading-skills | b84f5e4 | MIT |
| risk-management | github.com/agiprolabs/claude-trading-skills | 981e1d7 | MIT |
| backtest-overfitting | github.com/ml4t/skills | 649077d | Apache-2.0 |

QuantLab's own rules (CLAUDE.md, ARCHITECTURE.md) win wherever a skill differs. A skill's score, such as
"DEPLOY", never authorises a trade.

Read and not added: `slippage-modeling` (Solana exchanges only), `walk-forward-validation` (its deflated Sharpe
mixes yearly and daily units), `trading-strategy-auditor` (duplicates QuantLab's validation code).

The 2026-12-26 sweep downloaded 5,198 different skill files and shortlisted 133 by name for backtesting, sizing and Alpaca work. Only
`backtest-overfitting` was added: hundreds of overlapping skills would slow every session, and QuantLab's own broker and
validation code already cover the rest. The packages it mentions (`ml4t-diagnostic`) are not installed.
