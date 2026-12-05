# Undervisited Radar: Rank the Next Roblox Breakout

[![bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/idzeko50-netizen/undervisited-radar-20261205/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/idzeko50-netizen/undervisited-radar-20261205/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500, 15 paid places). Given one snapshot of Roblox-style game records,
it ranks the eligible games (under 25,000 total visits) most likely to
pass 100,000 visits within the next 30 days.

## How it works

`main.py` (Python 3.13, standard library only, deterministic) reads one
snapshot from `/input/<id>.in` and writes `{"ranked": [...]}` (at most 10
ids) to `/output/<id>.out`.

1. **Spike cleaning.** Each game's 14 daily counts are capped at 3x their
   median (min 50) before any slope is taken, so a single huge day cannot
   fake sustained growth — the classic trap in this data.
2. **Features (14 per game).** Spike-cleaned log-slopes (last 10 days,
   last 7 minus first 7, last 5 minus middle), level vs the daily rate
   needed to reach 100k, log level, favorites ratio, session length,
   log age, log visits, zero-day share, last day vs median last 7,
   slope relative to the week's median established-game slope,
   day-to-day persistence, and nonzero-day share.
3. **Week classifier.** The platform drift — median last7/first7 ratio
   over established games (released > 30 days ago, no zero days) —
   separates the week kinds: ≤ 0.92 is a no-breakout week (answer: the
   empty list), ≤ 1.00 quiet (K = 3), ≤ 1.15 normal (K = 5), above 1.15
   viral (K = 10).
4. **Ranking.** A logistic model (`weights.json`, fitted offline by
   `fit.py` on the 12 public practice snapshots) scores every eligible
   game. On viral weeks its ranking is rank-averaged with a second
   logistic model fitted only on the viral practice weeks, which ranks
   viral weeks better (5–6 of 14–15 breakouts in the top 10, vs 2–4 for
   the single-model baseline).

Regression on the 30-day totals was tried and rejected: it ranks the
high-flat trap games first (0 hits on every breakout week). Rank
ensembles with the regression model were likewise worse. See `fit.py`
for the fitting code and the leave-one-case-out evaluation.

## Files

- `main.py` — the entry program (stdlib only, no network, no clock reads).
- `weights.json` — fitted model weights (global + viral logistic models).
- `fit.py` — refits `weights.json` from the kit's practice snapshots and
  re-runs leave-one-case-out evaluation. Pure stdlib; run as
  `python3 fit.py <kit examples/reference dir>`.
- `LICENSE` — MIT.

## Leave-one-case-out evaluation (bar 0.4, kit checker scoring)

Fitted fresh inside the recorded build session; the shipped `weights.json`
is the full-data fit.

| case | kind | score | hits |
|------|------|-------|------|
| p01 | quiet | 0.30 | 1/2 |
| p02 | quiet | 0.30 | 1/2 |
| p03 | quiet | 0.23 | 1/3 |
| p04 | normal | 0.38 | 2/5 |
| p05 | normal | 0.47 | 2/4 |
| p06 | normal | 0.14 | 1/7 |
| p07 | viral | 0.45 | 5/15 |
| p08 | viral | 0.55 | 6/14 |
| p09 | viral | 0.28 | 3/16 |
| p10 | none | 1.00 | 0/0 |
| p11 | none | 1.00 | 0/0 |
| p12 | none | 1.00 | 0/0 |

**6/12 passed at bar 0.4, mean score 0.508.** All three no-breakout
weeks are nailed via the empty list, and 2 of 3 viral weeks pass — the
prep baseline passed 5/12 with 0/3 viral weeks. Honest limits: some
breakouts are flat at the snapshot and start rising only afterwards,
which nothing in the data predicts; those are accepted losses.

## Reproduce

```sh
python3 fit.py /path/to/kit/examples/reference   # refits weights.json
python3 main.py examples/reference/p07.in /tmp/p07.ans
node examples/reference/checker/pack/main.ts \
  examples/reference/p07.in examples/reference/p07.out /tmp/p07.ans
```
