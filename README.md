[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Gendon1/undervisited-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Gendon1/undervisited-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Rank the Next Roblox Breakout

`main.py` (Python 3.13, stdlib only) reads a snapshot (`/input/<id>.in`,
240–340 games) and writes the ≤10 eligible games (`visits` < 25,000) most
likely to pass 100,000 visits within 30 days (`/output/<id>.out`).

## Method

Logistic regression on 17 per-game features, fitted on the 12 public
practice snapshots: log-slopes of daily visits over 14/7/5/3 days, recent
level, acceleration, fresh highs, staying power (favorites ratio × session
length), launch newness, and headroom to the 100k threshold. A week-level
gate abstains with an empty list when the platform drifts down hard
(median log-slope of established games < −0.016 and <50% of eligible games
growing) — that is the only way to pass the two no-breakout weeks.

## Validation (honest, leave-one-week-out)

On the 9 breakout practice weeks, holding one week out at a time, with
the official DCG scorer: **mean score 0.549, 4/9 weeks ≥ the 0.6 bar,
7/9 ≥ 0.4, 8/9 ≥ 0.2**. All 3 no-breakout weeks abstain correctly
(score 1.0 each). On the public dev set (official checker) the entry
scores **92/100 points** — ex1 4/4, 8 of 9 breakout weeks pass, all 3
no-breakout weeks pass; only quiet week p01 fails (0.23).

Known ceiling: a few breakouts are flat at the snapshot and ignite only
afterwards, which nothing in the snapshot shows. The model does not claim
to catch those.

## Run

```sh
python3 main.py /input /output   # or: python3 main.py (defaults /input /output)
```

Deterministic: no randomness, no clock, no network. Runs in ~0.1 s per case.

[Undervisited Radar bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
