#!/usr/bin/env python3
"""Undervisited Radar: rank the games likely to break out next.

Reads one snapshot (the single ``*.in`` file in the input directory) and
writes ``<id>.out`` containing ``{"ranked": [game ids...]}``.

The model is the validated v3 pipeline:

  * 19 per-game features + a snapshot-level week ratio ``wr`` and ``nstrong``.
  * A logistic head estimates P(breakout) and a ridge head estimates the
    next-30-day visit growth; their rank percentiles are blended 50/50 to
    rank the games.
  * A snapshot-level least-squares head estimates how many games break out
    (T_hat); a quiet week (``wr < 0.90``) or a tiny T_hat yields an empty
    list, otherwise we emit the top ``k`` games with ``k = round(T_hat)``.

All weights below are literal constants produced offline by
``dev/fit_model.py`` (which wrote ``dev/weights.json``) and fit on all 12
practice snapshots.  This file imports only the Python standard library and
reads no file other than the snapshot in the input directory.
"""
import json
import math
import os
import statistics

# ---------------------------------------------------------------------------
# Fitted constants (copied from dev/weights.json)
# ---------------------------------------------------------------------------
# 19 features, in order:
#   0 log1p(last3)            10 log((last3+1)/(prev3+1))
#   1 log1p(last7)            11 log1p(max_dv) - log1p(last3)
#   2 slope                   12 nonzero_days / n
#   3 slope_shrunk            13 1 if age <= 3 else 0
#   4 slope7                  14 log1p(30*last3)
#   5 log1p(visits)           15 log1p(proj2(last3, g_clip, 30))
#   6 favorite_rate           16 log1p(proj2(last3, g_clip, 12))
#   7 session_tenth           17 log(req / max(1, last3))
#   8 log1p(age)              18 log(max(0.2, wr))
#   9 1 if age > 60 else 0

LOGISTIC_MU = [
    4.712228743890272, 4.624822707388195, 0.015251570187278414,
    0.01587342924732463, 0.014552141787320444, 8.06029058782559,
    0.052467210006016916, 1.3879956989247302, 3.6516849955654798,
    0.37333333333333335, 0.601462396010138, 0.5312693476869466,
    0.8522580645161282, 0.09548387096774194, 8.08405415259662,
    8.684894700788458, 8.413880515423887, 3.3640129388109345,
    0.01227276738487381,
]
LOGISTIC_SD = [
    1.5461124289882395, 1.5022400161672886, 0.08694059007768588,
    0.07605874644008968, 0.14307307988585435, 1.3149902108839395,
    0.02984697592663667, 0.7675151537226812, 1.480906496544965,
    0.4836895249257903, 1.7139246766892149, 0.5162100865527134,
    0.2876971391497669, 0.29388212252623386, 1.5875800471502342,
    2.1821531157104777, 1.8503705275403568, 1.6219018908674157,
    0.13465929724268552,
]
LOGISTIC_W = [
    0.2676183207217225, -0.10998782983590813, 0.4629430031444596,
    0.48758591241363924, -0.5864364496704609, 0.36799360253962266,
    0.4258444099017378, 0.3294323838198913, -0.17464232065468885,
    -0.9505563127066073, -0.055651002027549246, -0.6392144344582948,
    -0.11271544717913094, 0.37316179008240624, 0.2558093998764986,
    0.22266826697778938, 0.23092073301111063, -0.23918672567021382,
    0.8397523278474738,
]
LOGISTIC_B = -4.8476958414113245

RIDGE_MU = [
    4.712228743890272, 4.624822707388195, 0.015251570187278414,
    0.01587342924732463, 0.014552141787320444, 8.06029058782559,
    0.052467210006016916, 1.3879956989247302, 3.6516849955654798,
    0.37333333333333335, 0.601462396010138, 0.5312693476869466,
    0.8522580645161282, 0.09548387096774194, 8.08405415259662,
    8.684894700788458, 8.413880515423887, 3.3640129388109345,
    0.01227276738487381,
]
RIDGE_SD = [
    1.5461124289882395, 1.5022400161672886, 0.08694059007768588,
    0.07605874644008968, 0.14307307988585435, 1.3149902108839395,
    0.02984697592663667, 0.7675151537226812, 1.480906496544965,
    0.4836895249257903, 1.7139246766892149, 0.5162100865527134,
    0.2876971391497669, 0.29388212252623386, 1.5875800471502342,
    2.1821531157104777, 1.8503705275403568, 1.6219018908674157,
    0.13465929724268552,
]
RIDGE_W = [
    0.4435762261714458, -0.40078476206434127, 0.5406332571402708,
    -0.03437408145443608, -0.4176727582315139, 0.1356684188185192,
    0.06607091905578041, 0.06723746247191838, -0.2216908376198752,
    -0.14375425281889595, -0.3027958037740232, -0.3887323460916228,
    0.12157339472306547, 0.42630145266242414, 0.5834258433713925,
    -0.10646273401177864, 0.18525839260889548, -0.5638223260688218,
    0.12404056623362444,
]
RIDGE_YM = 8.00946972607484

# T ~ [1, wr, nstrong], least squares on all 12 practice snapshots.
T_COEF = [-30.099035830120926, 33.14494031545253, 0.09460447095489144]
T_SHRINK = 0.3      # T_hat = 0.7 * T_ls + 0.3 * prior(wr)
BLEND = 0.5         # 0.5 * rankpct(P) + 0.5 * rankpct(pred_end)
WR_FLOOR = 0.90
THAT_FLOOR = 0.6
K_MIN = 0
K_MAX = 10


# ---------------------------------------------------------------------------
# Week features
# ---------------------------------------------------------------------------
def week_ratio(games):
    """Median of sum(last 7)/sum(first 7) over old-enough 14-day games."""
    ratios = []
    for g in games:
        dv = g["daily_visits"]
        if len(dv) >= 14 and g["days_since_release"] >= 14:
            first7 = sum(dv[:7])
            if first7 > 0:
                ratios.append(sum(dv[-7:]) / first7)
    if not ratios:
        return 1.0
    return float(statistics.median(ratios))


# ---------------------------------------------------------------------------
# The 19 per-game features (mirrors dev/fit_model.py / proto_fit3.feats)
# ---------------------------------------------------------------------------
def game_features(g, wr):
    dv = [float(x) for x in g["daily_visits"]]
    n = len(dv)
    last3 = sum(dv[-3:]) / 3
    last7 = sum(dv[-7:]) / min(7, n)
    prev3 = sum(dv[-6:-3]) / 3 if n >= 6 else last3

    # OLS slope of (day, ln(visits)) over days with positive visits.
    pts = [(i, math.log(x)) for i, x in enumerate(dv) if x > 0]
    slope = 0.0
    if len(pts) >= 3:
        mi = sum(p[0] for p in pts) / len(pts)
        ml = sum(p[1] for p in pts) / len(pts)
        den = sum((p[0] - mi) ** 2 for p in pts)
        slope = sum((p[0] - mi) * (p[1] - ml) for p in pts) / den if den else 0.0

    # Same OLS slope over the last 7 entries only.
    pts7 = [(i, math.log(x)) for i, x in enumerate(dv[-7:], start=n - 7)
            if x > 0]
    slope7 = 0.0
    if len(pts7) >= 3:
        mi = sum(p[0] for p in pts7) / len(pts7)
        ml = sum(p[1] for p in pts7) / len(pts7)
        den = sum((p[0] - mi) ** 2 for p in pts7)
        slope7 = sum((p[0] - mi) * (p[1] - ml) for p in pts7) / den if den else 0.0

    nz = sum(1 for x in dv if x > 0)
    slope_shrunk = slope * min(1.0, nz / 10.0)
    mx = max(dv) if dv else 0.0
    age = g["days_since_release"]
    visits = g["visits"]

    def proj2(level, growth, grow_days):
        """Sum of daily visits over 30 days, growing for the first grow_days."""
        tot, cur = 0.0, level
        for t in range(30):
            if t > 0 and t <= grow_days:
                cur *= (1 + growth)
            tot += cur
        return tot

    g_clip = max(0.0, min(0.25, slope_shrunk))
    req = max(1.0, (100000 - visits) / 30)

    return [
        math.log1p(last3),
        math.log1p(last7),
        slope,
        slope_shrunk,
        slope7,
        math.log1p(visits),
        min(0.25, g["favorites"] / max(1, visits)),
        min(40.0, g["avg_session_min"]) / 10.0,
        math.log1p(age),
        1.0 if age > 60 else 0.0,
        math.log((last3 + 1) / (prev3 + 1)),
        math.log1p(mx) - math.log1p(last3),
        nz / n,
        1.0 if age <= 3 else 0.0,
        math.log1p(30 * last3),
        math.log1p(proj2(last3, g_clip, 30)),
        math.log1p(proj2(last3, g_clip, 12)),
        math.log(req / max(1.0, last3)),
        math.log(max(0.2, wr)),
    ]


# ---------------------------------------------------------------------------
# Heads
# ---------------------------------------------------------------------------
def logistic_prob(x):
    z = LOGISTIC_B
    for i in range(len(x)):
        z += ((x[i] - LOGISTIC_MU[i]) / LOGISTIC_SD[i]) * LOGISTIC_W[i]
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def ridge_log_next30(x):
    z = RIDGE_YM
    for i in range(len(x)):
        z += ((x[i] - RIDGE_MU[i]) / RIDGE_SD[i]) * RIDGE_W[i]
    return z


def prior_t(wr):
    if wr < 0.90:
        return 0.0
    if wr < 1.0:
        return 3.0
    if wr < 1.15:
        return 5.5
    return 15.0


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------
def rank_percentiles(values, ids):
    """Ascending 0-based rank / (count-1); ties broken by id; count==1 -> 1."""
    count = len(values)
    if count == 1:
        return [1.0]
    order = sorted(range(count), key=lambda i: (values[i], ids[i]))
    pct = [0.0] * count
    for rank_pos, idx in enumerate(order):
        pct[idx] = rank_pos / (count - 1)
    return pct


def build_answer(snapshot):
    games = snapshot.get("games", [])
    wr = week_ratio(games)
    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []

    ids = [g["id"] for g in eligible]
    feats = [game_features(g, wr) for g in eligible]

    probs = [logistic_prob(x) for x in feats]
    pred_end = [g["visits"] + math.expm1(ridge_log_next30(x))
                for g, x in zip(eligible, feats)]

    rp_prob = rank_percentiles(probs, ids)
    rp_end = rank_percentiles(pred_end, ids)
    blend = [BLEND * rp_prob[i] + (1.0 - BLEND) * rp_end[i]
             for i in range(len(eligible))]

    # nstrong: eligible games with strong recent growth and real traffic.
    nstrong = 0
    for g, x in zip(eligible, feats):
        # Feature 3 is slope_shrunk, feature 0 is log1p(last3).
        if x[3] >= 0.10 and math.expm1(x[0]) >= 200:
            nstrong += 1

    t_ls = T_COEF[0] + T_COEF[1] * wr + T_COEF[2] * nstrong
    t_hat = (1.0 - T_SHRINK) * t_ls + T_SHRINK * prior_t(wr)

    if wr < WR_FLOOR or t_hat < THAT_FLOOR:
        return []

    k = int(round(t_hat))
    k = max(K_MIN, min(K_MAX, k))
    order = sorted(range(len(eligible)), key=lambda i: (-blend[i], ids[i]))
    return [ids[i] for i in order[:k]]


# ---------------------------------------------------------------------------
# Contract: read one *.in, write <id>.out
# ---------------------------------------------------------------------------
def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(input_dir) if f.endswith(".in"))
    if not names:
        return
    name = names[0]
    case_id = name[:-3]
    with open(os.path.join(input_dir, name), "r", encoding="utf-8") as f:
        snapshot = json.load(f)
    answer = {"ranked": build_answer(snapshot)}
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, case_id + ".out"), "w",
              encoding="utf-8") as f:
        json.dump(answer, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
