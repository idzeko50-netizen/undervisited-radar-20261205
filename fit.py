#!/usr/bin/env python3
"""Fit the Undervisited Radar models on the kit's 12 practice snapshots and
write weights.json next to this file.

Pure standard library (no numpy): logistic regression by iteratively
reweighted least squares (Newton's method), which converges to the
regularised optimum in a handful of steps — unlike plain gradient descent,
whose result would depend on an arbitrary iteration count.

Usage:
    python3 fit.py <kit examples/reference dir> [--lovo-only]

The fit trains two models:
  * "global": every eligible game in all 12 practice cases.
  * "viral": only the practice cases whose platform drift exceeds 1.15
    (the viral weeks); used by main.py only on viral weeks, rank-averaged
    with the global model.

After fitting, the script re-runs leave-one-case-out evaluation with the
exact scoring code main.py ships (same features, same K rule) and prints
the per-case DCG scores. Scores use the formula from RULES.txt:
sum over correct picks of 1/log2(rank+1), divided by the same sum over
max(#picks, min(#breakouts, 10)) ranks; an empty list scores 1 iff nothing broke
out, else 0.
"""

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main as radar

ITERS = 25
L2 = 0.001
VIRAL_DRIFT = 1.15


def _solve(a, b):
    """Solve a small dense linear system by Gaussian elimination with
    partial pivoting. a is a list of rows (modified in place)."""
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            m[piv][col] = 1e-12
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / m[r][r]
    return x


def fit_logreg(rows, labels, iters=ITERS, l2=L2):
    """Logistic regression by iteratively reweighted least squares
    (Newton's method) on standardised features, L2-penalised weights
    (bias unpenalised). Returns a model dict {w, b, mu, sd}."""
    n = len(rows)
    m = len(rows[0])
    mu = [sum(r[j] for r in rows) / n for j in range(m)]
    sd = []
    for j in range(m):
        var = sum((r[j] - mu[j]) ** 2 for r in rows) / n
        sd.append(math.sqrt(var) + 1e-9)
    xs = [[(r[j] - mu[j]) / sd[j] for j in range(m)] for r in rows]
    w = [0.0] * m
    b = 0.0
    for _ in range(iters):
        gw = [0.0] * m
        gb = 0.0
        # Hessian blocks: Hww (m x m), Hwb (m), Hbb (scalar).
        hww = [[0.0] * m for _ in range(m)]
        hwb = [0.0] * m
        hbb = 0.0
        for xi, yi in zip(xs, labels):
            z = b
            for a, wi in zip(xi, w):
                z += a * wi
            if z >= 0:
                p = 1.0 / (1.0 + math.exp(-z))
            else:
                ez = math.exp(z)
                p = ez / (1.0 + ez)
            e = p - yi
            ww = p * (1.0 - p) + 1e-9
            gb += e
            for j in range(m):
                gw[j] += e * xi[j]
                hwb[j] += ww * xi[j]
                xij = xi[j]
                for k in range(j, m):
                    hww[j][k] += ww * xij * xi[k]
            hbb += ww
        inv_n = 1.0 / n
        for j in range(m):
            gw[j] = gw[j] * inv_n + l2 * w[j]
            hwb[j] *= inv_n
            for k in range(j, m):
                hww[j][k] = hww[j][k] * inv_n + (l2 if j == k else 0.0)
                hww[k][j] = hww[j][k]
        gb *= inv_n
        hbb *= inv_n
        # Solve H * delta = g for the (m+1)-vector (w, b).
        h = [hww[j] + [hwb[j]] for j in range(m)] + [hwb[:] + [hbb]]
        delta = _solve(h, gw + [gb])
        step = max(abs(v) for v in delta)
        for j in range(m):
            w[j] -= delta[j]
        b -= delta[m]
        if step < 1e-10:
            break
    return {"w": w, "b": b, "mu": mu, "sd": sd}


def load_cases(ref_dir):
    """Load the 12 practice cases: (case_id, snapshot, breakouts, drift)."""
    cases = []
    for i in range(1, 13):
        cid = "p%02d" % i
        with open(os.path.join(ref_dir, cid + ".in"), encoding="utf-8") as fh:
            snap = json.load(fh)
        with open(os.path.join(ref_dir, cid + ".out"), encoding="utf-8") as fh:
            ref = json.load(fh)
        drift, _ = radar.week_stats(snap["games"])
        cases.append((cid, snap, set(ref["breakouts"]), drift))
    return cases


def case_rows(snap):
    """Feature matrix + labels + ids for the eligible games of one case."""
    _, med_slope = radar.week_stats(snap["games"])
    rows, labels, ids = [], [], []
    for g in snap["games"]:
        if g["visits"] >= radar.ELIGIBLE_MAX_VISITS:
            continue
        rows.append(radar.features(g, med_slope))
        ids.append(g["id"])
    return rows, ids


def dcg_score(picks, breakouts):
    """RULES.txt score: DCG of correct picks over max(#picks, #breakouts)."""
    if not breakouts:
        return 1.0 if not picks else 0.0
    if not picks:
        return 0.0
    denom = 0.0
    for i in range(1, max(len(picks), min(len(breakouts), 10)) + 1):
        denom += 1.0 / math.log2(i + 1)
    numer = 0.0
    for i, gid in enumerate(picks, start=1):
        if gid in breakouts:
            numer += 1.0 / math.log2(i + 1)
    return numer / denom


def rank_with_weights(snap, weights):
    return radar.rank_snapshot(snap, weights)


def loco(cases):
    """Leave-one-case-out: refit both models on 11 cases, rank the held-out
    case, score it. Returns {case_id: (score, passed, hits, n_breakouts)}."""
    results = {}
    for cid, snap, br, drift in cases:
        train = [(c, s, b, d) for (c, s, b, d) in cases if c != cid]
        rows, labels = [], []
        vrows, vlabels = [], []
        for _, s, b, d in train:
            r, ids = case_rows(s)
            y = [1 if gid in b else 0 for gid in ids]
            rows.extend(r)
            labels.extend(y)
            if d > VIRAL_DRIFT:
                vrows.extend(r)
                vlabels.extend(y)
        weights = {
            "global": fit_logreg(rows, labels),
            "viral": fit_logreg(vrows, vlabels),
        }
        picks = rank_with_weights(snap, weights)
        score = dcg_score(picks, br)
        hits = sum(1 for gid in picks if gid in br)
        results[cid] = (score, score >= 0.4, hits, len(br))
    return results


def main(argv):
    if len(argv) < 2:
        print("usage: python3 fit.py <kit examples/reference dir>")
        return 2
    ref_dir = argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    cases = load_cases(ref_dir)

    rows, labels = [], []
    vrows, vlabels = [], []
    for _, snap, br, drift in cases:
        r, ids = case_rows(snap)
        y = [1 if gid in br else 0 for gid in ids]
        rows.extend(r)
        labels.extend(y)
        if drift > VIRAL_DRIFT:
            vrows.extend(r)
            vlabels.extend(y)
    print("training rows: global=%d (positives=%d)  viral=%d (positives=%d)"
          % (len(rows), sum(labels), len(vrows), sum(vlabels)))
    weights = {
        "features": radar.FEATURE_NAMES,
        "global": fit_logreg(rows, labels),
        "viral": fit_logreg(vrows, vlabels),
        "drift_thresholds": {
            "none": radar.DRIFT_NONE,
            "quiet": radar.DRIFT_QUIET,
            "normal": radar.DRIFT_NORMAL,
        },
        "fit": {
            "cases": [c for c, _, _, _ in cases],
            "iters": ITERS, "l2": L2,
            "method": "logistic regression, iteratively reweighted least "
                      "squares (Newton), pure stdlib",
        },
    }
    out_path = os.path.join(here, "weights.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(weights, fh, indent=1, sort_keys=True)
    print("wrote", out_path)

    print("--- leave-one-case-out (bar 0.4) ---")
    results = loco(cases)
    passed = 0
    for cid, (score, ok, hits, nbr) in sorted(results.items()):
        passed += ok
        print("%s: score=%.2f %s hits=%d/%d"
              % (cid, score, "PASS" if ok else "fail", hits, nbr))
    mean_score = sum(v[0] for v in results.values()) / len(results)
    print("LOCO passed: %d/12  mean score: %.3f" % (passed, mean_score))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
