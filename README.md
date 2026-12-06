# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Gendon1/undervisited-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Gendon1/undervisited-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

A single-file Python program (`main.py`, stdlib only) that reads a Roblox
snapshot from `/input/<id>.in` and writes its ranking to `/output/<id>.out`.

## How it works

One logistic-regression model scores every eligible game (`visits < 25,000`)
from 17 features and returns the top 10 games with probability ≥ 0.30,
most confident first. The features:

- log-slopes of daily visits over 14 / 7 / 5 / 3 days (exponential growth,
  not linear), plus recent level (mean of the last 3 days, last day)
- acceleration (short-window slope minus 14-day slope)
- fresh high (last day vs the previous max)
- staying power: favorites-ratio × average session, and each factor alone
- launch flag (released ≤ 5 days ago) and launch × level
- headroom to 100,000 visits and a need ratio (extrapolated 30-day visits
  divided by the gap to 100,000)
- growth consistency (share of day-to-day rises in the last 7 days)

A week-level gate abstains with an empty list when the platform looks
dead: the median 14-day log-slope of established games (≥ 25,000 visits)
is below −0.016 **and** fewer than 55% of eligible games are growing.
Only an empty list passes a week with no breakout.

## Validation (honest numbers, practice snapshots in the kit)

- Fit on the 9 breakout practice weeks (68 breakouts vs 1,657
  non-breakouts). Leave-one-week-out mean DCG score **0.433** at
  threshold 0.30, top 10.
- The gate abstains on all 3 no-breakout practice weeks (p10–p12) and on
  none of the 9 breakout weeks.
- Known limits: some breakouts are flat games that explode with nothing
  in the snapshot pointing at them — no model can catch those, so even a
  good model only passes part of the weeks. The p01 quiet week scores 0
  in validation; its two breakouts rank 11th and 18th.

## Run

```sh
python3 main.py            # processes every /input/*.in -> /output/*.out
python3 main.py in.json out.json   # single case
```

Deterministic: two runs produce byte-identical output. Runs in ~0.07 s
per case, far under the 2 s cap. No network, no randomness.
