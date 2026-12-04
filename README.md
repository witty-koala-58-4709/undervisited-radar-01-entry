# Undervisited Radar

A deterministic program that ranks the Roblox games most likely to pass
100,000 visits within 30 days, from a snapshot of games under 25,000 visits.

## Model

A logistic regression (L2 lam=4) fitted on the 12 public practice
snapshots. It scores each eligible game by its breakout probability from:

- **recent level vs need** — the robust recent daily level against the
  visits still needed to reach 100k, and a 30-day projection of that level
  under capped exponential growth;
- **sustained growth** — a Theil–Sen slope of log daily visits over the
  recent window, so a steady climb scores and a one-day spike that fades
  does not;
- **staying power** — favorites share and average session length
  (winsorized);
- **spike / fade signals** — spike days removed from the level estimate,
  fade from the recent peak, and days since the recent peak;
- **week context** — the whole snapshot's median slope, growth share and
  median level, so viral weeks drift up and dead weeks drift down.

## Picks

The top-k games by probability, k = round(sum of probabilities), at most
10, each with probability >= 0.05. When the best probability is below
0.20 the week looks like a no-breakout week, so the answer is the empty
list (the only passing answer then).

## Practice results (official checker)

Dev score **76/100** — 10 of 13 cases pass the 0.4 bar: ex1 1.000,
p03 0.765, p05 0.637, p06 0.417, p07 0.628, p08 0.934, p09 0.760,
p10/p11/p12 1.000 (empty lists). p01 0.000 (empty list on a quiet week),
p02 0.246, p04 0.339. Leave-one-case-out estimate of the hidden score:
~53/100. Two runs byte-identical; ~50 ms per case.

## Run

`python3 main.py` reads `MAKEFUN_INPUT_DIR` (default `/input`) and writes
`MAKEFUN_OUTPUT_DIR` (default `/output`), one `{"ranked": [...]}` file per
`.in` snapshot. Python 3.13 stdlib only, no network, no clock, no randomness.

Entry for the make.fun bounty
[u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
