"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot from $MAKEFUN_INPUT_DIR/<id>.in (default /input) and writes
{"ranked": [...]} to $MAKEFUN_OUTPUT_DIR/<id>.out (default /output).

Method (fitted on the 12 public practice snapshots):
  * Robust per-game features from the 14 daily counts, using post-release days
    only and medians, so a one-day spike cannot inflate the level or the trend.
  * Two scorers: a logistic regression for P(breakout), and a log-increment
    regression that turns into P(30-day visits reach 100k). Their ranks are
    combined 70/30. Spiky games and brand-new launches get their projection
    score capped, because both models extrapolate badly there.
  * A no-breakout-week gate: when the whole platform drifts down (both the
    total-drift and the median established-game drift say so), output [].
  * Otherwise list k games, k = round(sum of mean probabilities), capped at 10
    (short lists score far better in quiet weeks, where only 2-4 games break
    out; viral weeks list the full 10).
Deterministic, stdlib only, well inside the 2 s cap.
"""

import json
import math
import os
import sys

# --- fitted coefficients (logistic regression, trained on the 12 practice snapshots) ---
LR_KEYS = ["log_med3", "g_med", "g_clean", "ts", "spike_hi", "fav", "sess",
           "log_age", "new", "log_need", "vis_frac", "npost", "cons"]
LR_W = [0.852276, 0.015132, 0.437943, 0.53792, -0.366104, 0.319041, 0.165651,
        -0.198314, -0.048076, -0.046926, 0.067737, 0.077116, 0.042193]
LR_B = -4.349654
LR_MU = {"log_med3": 4.669435, "g_med": 0.042663, "g_clean": 0.009848,
         "ts": 0.008961, "spike_hi": 0.103181, "fav": 0.052476,
         "sess": 13.89669, "log_age": 3.572307, "new": 0.157352,
         "log_need": 11.446973, "vis_frac": 0.246043, "npost": 0.852107,
         "cons": 0.950831}
LR_SD = {"log_med3": 1.575426, "g_med": 0.396009, "g_clean": 0.262839,
         "ts": 0.084545, "spike_hi": 0.304196, "fav": 0.029843,
         "sess": 7.747082, "log_age": 1.581564, "new": 0.364132,
         "log_need": 0.071463, "vis_frac": 0.255154, "npost": 0.287728,
         "cons": 0.141531}

# --- fitted coefficients (log 30-day increment regression, clean games only) ---
PR_KEYS = ["log_med3", "g_clean", "ts", "fav", "sess", "log_age"]
PR_COEF = [0.862418, -0.061675, 0.705926, 0.063486, 0.063491, 0.007132, 8.800767]
PR_MU = {"log_med3": 5.288262, "g_clean": 0.03143, "ts": 0.008844,
         "fav": 0.053043, "sess": 14.167575, "log_age": 3.464987}
PR_SD = {"log_med3": 0.901951, "g_clean": 0.316829, "ts": 0.082118,
         "fav": 0.029609, "sess": 7.820354, "log_age": 0.981997}
PR_SIGMA = 0.601157


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return float(s[n // 2])
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def sigmoid(x):
    if x > 30:
        return 1.0
    if x < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def post_release_days(game):
    """Daily counts after release; leading zeros before release are not data."""
    d = game.get("daily_visits") or []
    age = game.get("days_since_release") or 0
    if len(d) == 14 and age < 14:
        return d[14 - age:]
    return list(d)


def features(game):
    post = post_release_days(game)
    visits = game.get("visits") or 0
    age = game.get("days_since_release") or 0
    if len(post) >= 6:
        med3 = median(post[-3:])
        med_prev = median(post[-7:-3])
        g_med = math.log(max(1.0, med3) / max(1.0, med_prev))
        med7 = median(post[-7:])
        spike = max(post[-7:]) / max(1.0, med7)
    elif len(post) >= 3:
        med3 = median(post[-3:])
        med_prev = median(post[:max(1, len(post) - 3)])
        g_med = math.log(max(1.0, med3) / max(1.0, med_prev))
        med7 = median(post)
        spike = max(post) / max(1.0, med7)
    elif post:
        med3 = median(post)
        g_med = 0.0
        med7 = median(post)
        spike = max(post) / max(1.0, med7)
    else:
        med3 = 0.0
        g_med = 0.0
        med7 = 0.0
        spike = 1.0
    # Theil-Sen slope of log daily visits over post-release days.
    pts = [(i, math.log(max(1, v))) for i, v in enumerate(post)]
    slopes = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            slopes.append((pts[j][1] - pts[i][1]) / (pts[j][0] - pts[i][0]))
    ts = median(slopes) if slopes else 0.0
    # Consistency: share of the last 7 days within [0.5x, 2x] of their median.
    if med7 > 0 and post:
        window = post[-7:]
        cons = sum(1 for v in window if 0.5 * med7 <= v <= 2.0 * med7) / len(window)
    else:
        cons = 0.0
    g = max(-0.5, min(1.5, g_med))
    return {
        "id": game.get("id"),
        "visits": visits,
        "age": age,
        "med3": med3,
        "g_med": g_med,
        "spike": spike,
        "ts": ts,
        "cons": cons,
        "fav": (game.get("favorites") or 0) / max(1, visits),
        "sess": game.get("avg_session_min") or 0.0,
        "log_age": math.log(max(1, age)),
        "new": 1.0 if age < 7 else 0.0,
        "log_need": math.log(max(1, 100000 - visits)),
        "vis_frac": visits / 25000.0,
        "npost": len(post) / 14.0,
        "log_med3": math.log(max(1.0, med3)),
        "g_clean": g if spike < 2.5 else 0.0,
        "spike_hi": 1.0 if spike >= 2.5 else 0.0,
        "ts_c": max(-0.2, min(0.3, ts)),
    }


def p_logreg(f):
    x = {
        "log_med3": f["log_med3"],
        "g_med": max(-0.5, min(1.5, f["g_med"])),
        "g_clean": f["g_clean"],
        "ts": f["ts_c"],
        "spike_hi": f["spike_hi"],
        "fav": f["fav"],
        "sess": f["sess"],
        "log_age": f["log_age"],
        "new": f["new"],
        "log_need": f["log_need"],
        "vis_frac": f["vis_frac"],
        "npost": f["npost"],
        "cons": f["cons"],
    }
    z = sum(w * (x[k] - LR_MU[k]) / LR_SD[k] for w, k in zip(LR_W, LR_KEYS))
    return sigmoid(z + LR_B)


def p_projection(f):
    x = {
        "log_med3": f["log_med3"],
        "g_clean": f["g_clean"],
        "ts": f["ts_c"],
        "fav": f["fav"],
        "sess": f["sess"],
        "log_age": f["log_age"],
    }
    m = sum(c * (x[k] - PR_MU[k]) / PR_SD[k] for c, k in zip(PR_COEF, PR_KEYS))
    m += PR_COEF[-1]
    zsc = (math.log(max(1, 100000 - f["visits"])) - m) / max(0.2, PR_SIGMA)
    p = 0.5 * (1.0 - math.erf(zsc / math.sqrt(2.0)))
    if f["spike"] >= 2.5:
        p = min(p, 0.05)
    if f["age"] < 7:
        p = min(p, 0.10)
    return p


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if os.path.isfile(in_dir):
        in_path = in_dir
    else:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if not names:
            return 0
        in_path = os.path.join(in_dir, names[0])
    case_id = os.path.splitext(os.path.basename(in_path))[0]
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    games = snap.get("games") or []

    # Platform drift: total daily visits, last 7 days vs first 7.
    first7 = sum(sum((g.get("daily_visits") or [0])[:7]) for g in games)
    last7 = sum(sum((g.get("daily_visits") or [0])[-7:]) for g in games)
    drift_all = last7 / max(1, first7)
    # Median established-game drift (games already at 25k+ visits).
    ratios = []
    for g in games:
        if (g.get("visits") or 0) >= 25000:
            d = g.get("daily_visits") or []
            f7 = sum(d[:7])
            l7 = sum(d[-7:])
            if f7 > 0:
                ratios.append(l7 / f7)
    med_ratio_est = median(ratios) if ratios else 1.0

    scored = []
    for g in games:
        if (g.get("visits") or 0) >= 25000:
            continue
        f = features(g)
        p1 = p_logreg(f)
        p2 = p_projection(f)
        scored.append((g.get("id"), p1, p2, (p1 + p2) / 2.0))

    ranked = []
    if scored:
        r1 = {t[0]: i for i, t in enumerate(sorted(scored, key=lambda t: (-t[1], t[0])))}
        r2 = {t[0]: i for i, t in enumerate(sorted(scored, key=lambda t: (-t[2], t[0])))}
        ranked = sorted(scored, key=lambda t: (0.7 * r1[t[0]] + 0.3 * r2[t[0]], t[0]))

    if len(games) >= 50 and drift_all < 1.07 and med_ratio_est < 0.89:
        picks = []
    else:
        exp_n = sum(t[3] for t in ranked)
        k = max(0, min(10, int(round(exp_n))))
        if k == 0 and ranked and ranked[0][3] >= 0.05:
            k = 1
        picks = [t[0] for t in ranked[:k]]

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, case_id + ".out")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
