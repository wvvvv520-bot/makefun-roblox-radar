"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot from $MAKEFUN_INPUT_DIR/<id>.in (default /input) and
writes {"ranked": [...]} to $MAKEFUN_OUTPUT_DIR/<id>.out (default /output).
Python 3.13, standard library only, deterministic, no network.

Method (fitted on the 12 public practice snapshots):
- Per-game features use post-release days only and medians throughout, so a
  one-day spike cannot inflate the level or the trend. Signals: sustained
  growth (median growth ratio, log-linear trend slope, Theil-Sen slope),
  current level, favorites share, session length, age, and the week's
  platform drift.
- Two scorers: a logistic regression for P(breakout), and a log-increment
  regression for log(30-day visits) turned into P(visits reach 100k).
  Their ranks combine 50/50.
- No-breakout-week gate: when the platform drifts down on both the total
  drift and the median established-game drift, output an empty list.
- Adaptive list length: k = round(1.5 * sum of mean probabilities), capped
  at 10 -- short lists in quiet weeks, full 10 in viral weeks.
"""
import json
import math
import os
import statistics

# Feature order (must match the fitted weights below).
FEATURES = (
    "log_med", "log_last", "log_rec3", "log_visits", "growth", "lslope",
    "ts_norm", "spike", "fav", "sess", "log_age", "recent",
    "log_drift_all", "log_drift_est", "log_drop_spike",
)

# Logistic regression for P(breakout), fitted by IRLS on the practice set.
# Trend features are shrunk by (n-1)/(n+2) for short histories, so these
# weights go with the shrunk features.
LR_MU = [4.5762, 4.7275, 4.6993, 8.0603, 0.0768, 0.013, 0.0084, 3.5028,
         0.0525, 13.8987, 3.5728, 0.3517, 0.1983, -0.0037, 0.4131]
LR_SD = [1.4691, 1.571, 1.5311, 1.315, 0.4138, 0.0649, 0.0961, 6.5748,
         0.0298, 7.7481, 1.5817, 0.2664, 0.1625, 0.1335, 0.4424]
LR_W = [-1.9283, 5.4015, -1.1916, 0.1287, 1.0692, 0.2359, 0.0995, -5.522,
        0.471, 0.3664, -0.0177, 0.4484, -0.2846, 1.0976, 1.0174]
LR_B = -7.6086

# Log-increment regression for log(30-day new visits + 1).
LI_MU = LR_MU
LI_SD = LR_SD
LI_W = [1.1712, 0.6991, -0.3097, -0.073, 0.1598, 0.6559, -0.1037, -0.3328,
        0.0622, 0.0655, -0.0044, -0.0662, -0.0218, 0.1356, -0.0775]
LI_B = 8.0095
LI_SIGMA = 0.6376

K_MULT = 1.5
W_LOG = 0.5


def post_daily(game):
    """Daily counts for days since release only (leading zeros are pre-release)."""
    d = game["daily_visits"]
    n = min(len(d), max(1, game["days_since_release"]))
    return d[-n:] if n > 0 else [0]


def drop_spike(game):
    """How far the peak day falls afterwards: ~1 for a steady rise (the peak
    is the last day), large for a one-day spike that fades within days."""
    d = post_daily(game)
    pk = max(range(len(d)), key=lambda i: d[i])
    after = d[pk + 1:]
    if not after:
        return 1.0
    return d[pk] / statistics.median(after)


def week_drifts(games):
    """Platform drift: total daily visits, second half vs first half, and the
    median drift of established games (old, already over 25k visits).
    Handles snapshots with fewer than 14 daily counts (the brief example
    has 7)."""
    n = min(len(g["daily_visits"]) for g in games)
    h = n // 2
    if h == 0:
        return 1.0, 1.0
    d_all = [sum(g["daily_visits"][i] for g in games) for i in range(n)]
    drift_all = sum(d_all[h:]) / max(1, sum(d_all[:h]))
    ratios = []
    for g in games:
        if g["days_since_release"] >= 14 and g["visits"] >= 25000:
            a = sum(g["daily_visits"][:h])
            b = sum(g["daily_visits"][h:])
            if a > 0:
                ratios.append(b / a)
    drift_est = statistics.median(ratios) if ratios else 1.0
    return drift_all, drift_est


def features(game, drift_all, drift_est):
    d = post_daily(game)
    med = statistics.median(d)
    last = d[-1]
    n = len(d)
    h = max(1, n // 2)
    if h >= n:
        h = n - 1 if n > 1 else 0
    first = statistics.median(d[:h]) if h else float(d[0])
    second = statistics.median(d[h:]) if d[h:] else float(d[-1])
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            slopes.append((d[j] - d[i]) / (j - i))
    ts = statistics.median(slopes) if slopes else 0.0
    # A trend measured over few days is one noisy jump, not evidence: shrink
    # trend features toward zero for short post-release histories.
    shrink = (n - 1) / (n + 2) if n > 1 else 0.0
    xs = [i for i, v in enumerate(d) if v > 0]
    ys = [math.log(d[i]) for i in xs]
    if len(xs) >= 2:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        lslope = (sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
                  if den else 0.0) * shrink
    else:
        lslope = 0.0
    spike = (max(d) / med) if med > 0 else 0.0
    fav = game["favorites"] / game["visits"] if game["visits"] > 0 else 0.0
    rec3 = statistics.median(d[-3:])
    return [
        math.log(med + 1.0),
        math.log(last + 1.0),
        math.log(rec3 + 1.0),
        math.log(game["visits"] + 1.0),
        math.log((second + 1.0) / (first + 1.0)) * shrink,
        lslope,
        ts / (med + 1.0),
        spike,
        fav,
        game["avg_session_min"],
        math.log(game["days_since_release"]),
        sum(d[-3:]) / max(1, sum(d)),
        math.log(drift_all),
        math.log(drift_est),
        math.log(drop_spike(game)),
    ]


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-min(z, 30.0)))
    e = math.exp(max(z, -30.0))
    return e / (1.0 + e)


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def predict(games):
    """Return (order, mean_probs): games ranked likeliest-first with their
    mean breakout probability, or ([], []) for a no-breakout week."""
    if not games:
        return [], []
    drift_all, drift_est = week_drifts(games)
    if drift_all < 1.07 and drift_est < 0.89:
        return [], []
    cands = [g for g in games if g["visits"] < 25000]
    if not cands:
        return [], []
    rows = [features(g, drift_all, drift_est) for g in cands]
    p_log = []
    p_proj = []
    for g, x in zip(cands, rows):
        z = LR_B + sum(
            w * (v - mu) / sd
            for w, v, mu, sd in zip(LR_W, x, LR_MU, LR_SD))
        p_log.append(sigmoid(z))
        log_inc = LI_B + sum(
            w * (v - mu) / sd
            for w, v, mu, sd in zip(LI_W, x, LI_MU, LI_SD))
        need = 100000 - g["visits"]
        p_proj.append(1.0 - norm_cdf(
            (math.log(need + 1.0) - log_inc) / LI_SIGMA))

    def ranks(p):
        order = sorted(range(len(p)), key=lambda i: (-p[i], cands[i]["id"]))
        r = [0.0] * len(p)
        for pos, i in enumerate(order):
            r[i] = pos
        return r

    rl = ranks(p_log)
    rp = ranks(p_proj)
    comb = [W_LOG * a + (1.0 - W_LOG) * b for a, b in zip(rl, rp)]
    order = sorted(range(len(cands)),
                   key=lambda i: (comb[i], cands[i]["id"]))
    p_mean = [0.5 * (a + b) for a, b in zip(p_log, p_proj)]
    k = int(round(K_MULT * sum(p_mean)))
    k = max(0, min(10, k))
    if len(cands) <= 10 and p_mean[order[0]] >= 0.05:
        k = max(k, 1)
    picks = [cands[i]["id"] for i in order[:k]]
    return picks, p_mean


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out, exist_ok=True)
    for name in sorted(os.listdir(inp)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(inp, name), "r", encoding="utf-8") as f:
            snap = json.load(f)
        picks, _ = predict(snap.get("games", []))
        with open(os.path.join(out, name[:-3] + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps({"ranked": picks}))


if __name__ == "__main__":
    main()
