#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

For each snapshot of games under 25,000 visits, score every game by its
probability of passing 100,000 visits within 30 days, then output the
top-ranked game ids.

The scorer is a logistic regression fitted on the 12 public practice
snapshots (L2 lam=4). Per game it looks at:
  - level vs need: the robust recent daily level against the visits still
    needed to reach 100k, plus a 30-day projection of that level under
    capped exponential growth (log_level, log_proj);
  - sustained growth: a Theil-Sen slope of log daily visits over the
    recent window, with spike days removed by a robust level estimate;
  - staying power: favorites share and average session length, both
    winsorized;
  - spike and fade signals: a spike flag, fade from the recent peak, and
    days since the recent peak;
  - week context: the snapshot's median slope, share of growing games,
    median level, and count of strong games (viral weeks drift up,
    dead weeks drift down).
Picks: the top-k games by probability, k = round(sum of probabilities),
at most 10, each with probability >= 0.05. When the best probability is
below 0.20 the week looks like a no-breakout week, so the answer is the
empty list (an empty list is the only passing answer then).

Deterministic: pure arithmetic only. No clock, no randomness, no network,
no model calls at runtime; ties break by game id. Reads
MAKEFUN_INPUT_DIR, writes MAKEFUN_OUTPUT_DIR.
"""
import json
import math
import os

# Fitted weights (logistic regression, L2 lam=4) on the 12 practice cases.
# Feature order: intercept, log_level, log_proj, slope, fav*10,
# log(sess), log(age), spike, growth, fade, peak_lag/6, med_slope*5,
# frac_grow, med_ll, log(n_strong). Standardization uses MU / SD below.
W = [-6.265047, 1.000404, 0.782167, 0.089987, 0.414076, 0.492538,
     -0.283446, -0.578895, 0.436145, -0.494244, -0.172839, 0.330341,
     0.451569, 0.254637, 0.237762]
MU = [-3.423105, -2.245066, 0.006589, 0.523256, 2.458389, 3.572775,
      0.097634, 0.085371, 0.196312, 0.483943, 0.012492, 0.19828,
      -3.278375, 1.117309]
SD = [1.55637, 1.489157, 0.070281, 0.293156, 0.61718, 1.581743,
      0.29682, 0.486154, 0.206132, 0.370547, 0.076413, 0.098815,
      0.11417, 0.492774]

TAU_EMPTY = 0.20   # below this best probability: no-breakout week
TAU_PICK = 0.05    # minimum probability for a game to be picked


def median(vals):
    """Plain median; 0.0 for an empty list."""
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return float(s[n // 2])
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def theil_sen(vals):
    """Median pairwise slope of log(v + 1); a one-day spike barely moves it."""
    n = len(vals)
    if n < 2:
        return 0.0
    ys = [math.log(max(v, 0) + 1.0) for v in vals]
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            slopes.append((ys[j] - ys[i]) / (j - i))
    return median(slopes)


def robust_level(vals):
    """Mean of the window after dropping isolated spike days: a value over
    3x the median of the rest, at most 3 drops. Returns (level, dropped)."""
    v = list(vals)
    dropped = 0
    while len(v) > 2 and dropped < 3:
        m = median(v)
        mx = max(v)
        if mx > 3 * max(m, 1.0):
            v.remove(mx)
            dropped += 1
        else:
            break
    return sum(v) / len(v), dropped


def game_features(g):
    """Per-game features from one game's history and totals."""
    d = list(g["daily_visits"])
    nz_idx = [i for i, x in enumerate(d) if x > 0]
    nz = len(nz_idx)
    # Only the stretch since the first non-zero day carries signal.
    win = d[nz_idx[0]:] if nz_idx else d
    level, dropped = robust_level(win[-7:])
    spike = 1.0 if dropped > 0 else 0.0
    # Slope over the last 10 days, shrunk when the history is short.
    slope = theil_sen(win[-10:])
    slope_s = slope * nz / (nz + 3.0)
    prev = win[-14:-7] if len(win) >= 14 else win[:-7]
    prev_level, _ = robust_level(prev) if prev else (level, 0)
    visits = g["visits"]
    need = (100000.0 - visits) / 30.0
    fav = min(g["favorites"] / max(visits, 1), 0.15)
    sess = min(g["avg_session_min"], 35.0)
    age = g["days_since_release"]
    # Fade: how far the last day sits below the recent 4-day peak.
    last4 = win[-4:]
    mx4 = max(last4) if last4 else 1
    fade = 1.0 - (win[-1] / mx4 if mx4 else 1.0)
    # Peak lag: days since the max within the last 7 days.
    rec7 = win[-7:]
    peak_lag = (len(rec7) - 1 - rec7.index(max(rec7))) if rec7 else 0
    # 30-day projection: exponential extrapolation, rate capped to
    # [-0.05, 0.20] per day; the multiplier is the mean growth factor.
    r = max(-0.05, min(slope_s, 0.20))
    mult = (math.exp(30 * r) - 1) / (30 * r) if abs(r) > 1e-9 else 1.0
    proj = (visits + 30.0 * level * mult) / 100000.0
    return {
        "id": g["id"],
        "log_level": math.log(max(level, 1.0) / max(need, 1.0)),
        "log_proj": math.log(max(proj, 1e-3)),
        "slope": slope_s,
        "fav": fav,
        "sess": sess,
        "age": age,
        "spike": spike,
        "growth": math.log(max(level, 1.0) / max(prev_level, 1.0)),
        "fade": fade,
        "peak_lag": peak_lag,
    }


def week_features(rows):
    """Snapshot-level context shared by every game in the week."""
    slopes = [r["slope"] for r in rows]
    lls = [r["log_level"] for r in rows]
    n_strong = sum(1 for r in rows
                   if r["log_level"] > -1.5 and r["slope"] > 0.08)
    return {
        "med_slope": median(slopes),
        "frac_grow": (sum(1 for s in slopes if s > 0.05)
                      / max(len(slopes), 1)),
        "med_ll": median(lls),
        "n_strong": n_strong,
    }


def design(rows, wf):
    """Raw (unstandardized) feature vectors, intercept first."""
    out = []
    for f in rows:
        out.append([
            1.0,
            f["log_level"],
            f["log_proj"],
            f["slope"],
            f["fav"] * 10.0,
            math.log(max(f["sess"], 0.5)),
            math.log(max(f["age"], 1)),
            f["spike"],
            f["growth"],
            f["fade"],
            f["peak_lag"] / 6.0,
            wf["med_slope"] * 5.0,
            wf["frac_grow"],
            wf["med_ll"],
            math.log(max(wf["n_strong"], 1)),
        ])
    return out


def predict(rows, wf):
    """Breakout probabilities from the fitted logistic regression."""
    probs = []
    for x in design(rows, wf):
        z = W[0]
        for j in range(14):
            z += W[j + 1] * (x[j + 1] - MU[j]) / SD[j]
        z = max(-30.0, min(30.0, z))
        probs.append(1.0 / (1.0 + math.exp(-z)))
    return probs


def rank_snapshot(snapshot):
    """Ranked game ids for one snapshot, or [] for a no-breakout week."""
    rows = []
    for g in snapshot.get("games", []):
        if g["visits"] < 25000:
            rows.append(game_features(g))
    if not rows:
        return []
    wf = week_features(rows)
    probs = predict(rows, wf)
    scored = sorted(zip(probs, [r["id"] for r in rows]),
                    key=lambda t: (-t[0], t[1]))
    if not scored or scored[0][0] < TAU_EMPTY:
        return []
    k = max(1, min(10, int(round(sum(probs)))))
    return [gid for p, gid in scored if p >= TAU_PICK][:k]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = rank_snapshot(snapshot)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
