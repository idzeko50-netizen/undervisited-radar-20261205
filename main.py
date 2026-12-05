#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot from /input/<id>.in and writes a ranked list of at most
10 eligible game ids (visits < 25,000) to /output/<id>.out.

Method (fitted offline by fit.py on the 12 public practice snapshots;
weights ship in weights.json next to this file):
  * Spike-cleaned log-slope features per game (one-day spikes are capped
    before any slope is taken, so a single huge day cannot fake growth).
  * A logistic model scores every eligible game; on viral weeks (platform
    drift > 1.15) its ranking is averaged with a second logistic model
    fitted only on viral practice weeks, which ranks viral weeks better.
  * The week's platform drift (median last7/first7 ratio over established
    games) sets the list length: drift <= 0.92 means a no-breakout week,
    so the answer is the empty list; otherwise K = 3 / 5 / 10.

Standard library only, deterministic (no clock reads, no randomness).
"""

import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_VISITS = 100000
HORIZON_DAYS = 30

# Week-drift cut points (fitted on the practice weeks; see README).
DRIFT_NONE = 0.92    # at or below: no-breakout week -> empty list
DRIFT_QUIET = 1.00   # at or below: quiet week -> K = 3
DRIFT_NORMAL = 1.15  # at or below: normal week -> K = 5; above: viral -> K = 10

FEATURE_NAMES = [
    "logslope_last10",
    "logslope_last7_minus_first7",
    "logslope_last5_minus_mid",
    "log_level_over_need",
    "log_level",
    "fav_ratio",
    "avg_session_min",
    "log_age",
    "log_visits",
    "zero_day_frac",
    "last_day_over_median_last7",
    "logslope_minus_week_median",
    "persistence",
    "nonzero_day_frac",
]


def _median(values):
    return statistics.median(values) if values else 0.0


def _clean(daily):
    """Cap one-day spikes at 3x the median (min 50) so a single huge day
    cannot fake sustained growth."""
    med = sorted(daily)[len(daily) // 2]
    cap = max(3 * med, 50)
    return [min(v, cap) for v in daily]


def _logslope(values):
    """Slope of log(1 + v) against day index (ordinary least squares)."""
    n = len(values)
    if n < 2:
        return 0.0
    ys = [math.log(v + 1) for v in values]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(n))
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(range(n), ys)) / den


def week_stats(games):
    """Platform drift and median established-game slope for one snapshot.

    Established games: released > 30 days ago with no zero day in the
    14-day window. Drift is the median of last7/first7 daily-visit ratios.
    """
    established = [g for g in games
                   if g["days_since_release"] > 30
                   and all(v > 0 for v in g["daily_visits"])]
    if not established:
        return 1.0, 0.0
    ratios = [sum(g["daily_visits"][-7:]) / max(1, sum(g["daily_visits"][:7]))
              for g in established]
    slopes = [_logslope(_clean(g["daily_visits"])) for g in established]
    return _median(ratios), _median(slopes)


def features(game, week_median_slope):
    """14 spike-cleaned features for one eligible game."""
    raw = game["daily_visits"]
    n = len(raw)
    d = _clean(raw)
    level = sorted(d[-3:])[1] if n >= 3 else (d[-1] if d else 0)
    need = (BREAKOUT_VISITS - game["visits"]) / float(HORIZON_DAYS)
    s10 = _logslope(d[-10:])
    last7_med = sorted(d[-7:])[3] if n >= 7 else sorted(d)[len(d) // 2]
    lo = max(0, n - 7)
    persist_diffs = [1 if d[i + 1] > d[i] else 0 for i in range(lo, n - 1)]
    persist = (sum(persist_diffs) / len(persist_diffs)) if persist_diffs else 0.0
    return [
        s10,
        _logslope(d[-7:]) - _logslope(d[:7]),
        _logslope(d[-5:]) - _logslope(d[4:9]),
        math.log1p(level / max(1.0, need)),
        math.log1p(level),
        game["favorites"] / max(1, game["visits"]),
        game["avg_session_min"],
        math.log(game["days_since_release"]),
        math.log1p(game["visits"]),
        sum(1 for v in raw if v == 0) / float(n),
        d[-1] / max(1, last7_med),
        s10 - week_median_slope,
        persist,
        sum(1 for v in raw if v > 0) / float(n),
    ]


def _load_weights():
    with open(os.path.join(HERE, "weights.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def _model_prob(model, feats):
    """Logistic probability for one feature vector."""
    w = model["w"]
    mu = model["mu"]
    sd = model["sd"]
    z = model["b"]
    for f, wi, m, s in zip(feats, w, mu, sd):
        z += ((f - m) / s) * wi
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _rank_average(score_lists):
    """Borda rank average over score lists (higher score = better).
    Returns a combined score where higher is better."""
    n = len(score_lists[0])
    total = [0.0] * n
    for scores in score_lists:
        order = sorted(range(n), key=lambda i: (-scores[i], i))
        for rank, idx in enumerate(order):
            total[idx] += rank / max(1, n - 1)
    return [-t / len(score_lists) for t in total]


def rank_snapshot(snapshot, weights):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot["games"]
    drift, week_median_slope = week_stats(games)
    if drift <= DRIFT_NONE:
        return []
    if drift <= DRIFT_QUIET:
        k = 3
    elif drift <= DRIFT_NORMAL:
        k = 5
    else:
        k = 10

    eligible = [g for g in games if g["visits"] < ELIGIBLE_MAX_VISITS]
    if not eligible:
        return []
    feats = [features(g, week_median_slope) for g in eligible]
    global_scores = [_model_prob(weights["global"], f) for f in feats]
    if drift > DRIFT_NORMAL:
        viral_scores = [_model_prob(weights["viral"], f) for f in feats]
        combined = _rank_average([global_scores, viral_scores])
    else:
        combined = global_scores
    order = sorted(range(len(eligible)),
                   key=lambda i: (-combined[i], eligible[i]["id"]))
    return [eligible[i]["id"] for i in order[:k]]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        # The grader mounts the case at /input and collects /output; on
        # the process driver those mounts stand in the environment as
        # MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR (in a container the
        # variables name the mounts themselves, /input and /output).
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
        if not names:
            return 1
        in_path = os.path.join(in_dir, names[0])
        out_path = os.path.join(
            out_dir, os.path.splitext(names[0])[0] + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    weights = _load_weights()
    ranked = rank_snapshot(snapshot, weights)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
