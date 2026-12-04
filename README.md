# Undervisited Radar

Offline forecaster for make.fun's "Undervisited Radar: Rank the Next Roblox
Breakout" bounty. `main.py` (Python 3.13, stdlib only) reads one snapshot from
`$MAKEFUN_INPUT_DIR/<id>.in` and writes up to 10 eligible game ids
(< 25,000 total visits), ranked by breakout likelihood, to
`$MAKEFUN_OUTPUT_DIR/<id>.out`.

How it works:

- Robust per-game features from the 14 daily counts: medians over
  post-release days only, so a one-day spike cannot inflate the level or the
  trend. Signals are sustained growth (median-based and Theil-Sen slopes),
  current level, favorites ratio, session length, and age.
- Two scorers fitted on the 12 public practice snapshots: a logistic
  regression for P(breakout), and a log-increment regression turned into
  P(30-day visits reach 100k). Their ranks combine 70/30. Spiky games and
  brand-new launches get their projection score capped.
- A no-breakout-week gate: when the platform drifts down on both the total
  drift and the median established-game drift, it outputs an empty list
  (any pick scores 0 in such a week).
- Otherwise it lists k games, k = round(sum of mean probabilities), capped
  at 10 — short lists in quiet weeks (2–4 breakouts), the full 10 in viral
  weeks (11–18 breakouts).

Practice results (leave-one-snapshot-out): mean score 0.69 across the 12
practice snapshots, all three no-breakout weeks answered with an empty list,
and the brief example answered with its single breakout.
