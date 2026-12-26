# Project skills

Third-party Claude Code skills, copied unmodified (their own test folders left out) after reading every file.
Their scripts use only the standard library or numpy and make no network calls.

| Skill | Source | Commit | Licence |
|---|---|---|---|
| backtest-expert | github.com/tradermonty/claude-trading-skills | b84f5e4 | MIT |
| risk-management | github.com/agiprolabs/claude-trading-skills | 981e1d7 | MIT |

QuantLab's own rules (CLAUDE.md, ARCHITECTURE.md) win wherever a skill differs. A skill's score, such as
"DEPLOY", never authorises a trade.

Read and not added: `slippage-modeling` (Solana exchanges only), `walk-forward-validation` (its deflated Sharpe
mixes yearly and daily units), `trading-strategy-auditor` (duplicates QuantLab's validation code).
