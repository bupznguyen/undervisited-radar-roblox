#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads every snapshot mounted at /input/<id>.in and writes a ranked list
of at most ten eligible games (lifetime visits under 25,000) judged most
likely to reach 100,000 total visits within 30 days, to /output/<id>.out.

Model, fitted on the kit's twelve practice snapshots (2,325 eligible
games, 68 breakouts):
  * 22 trajectory features per game (see FEATURES below),
  * a ridge regression projecting each game's next-30-day gains,
  * a logistic regression and a 200-tree gradient-boosted ensemble
    estimating P(breakout), blended 0.35 / 0.65,
  * a week-kind gate: when the established games' median drift is at
    or below 0.89 and no candidate is strong, the week looks like one
    where nothing breaks out, so the answer is the empty list,
  * the list length maximises the expected competition score under the
    estimated probabilities (Poisson breakout-count approximation).

Standard library only. Deterministic: no randomness anywhere, ties in
the ranking break by game id.
"""

import json
import math
import os
import statistics

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"
ELIGIBLE_MAX = 25000          # eligible: lifetime visits below this
TARGET = 100000               # breakout: reach this within 30 days
SPIKE_CAP = 2.7               # day-over-day cap used when despiking
DRIFT_GATE = 0.89             # established-game drift bound for the gate
TOP_GATE = 0.45               # "weak top candidate" bound for the gate
W_LOGI = 0.35
W_GBM = 0.65

# Feature order produced by game_features():
#   0 slope_full      8 age_log        16 vol
#   1 slope_recent    9 visits_log     17 active_frac
#   2 slope_early    10 headroom_log   18 slope_last3
#   3 level_recent   11 slope_x_level  19 level_mid
#   4 level_last     12 level_mean     20 fav_x_slope
#   5 growth         13 accel          21 visits_per_day
#   6 fav_share      14 ratio_3_7
#   7 session_min    15 spike_share
MEAN = (
    0.12003, 0.17844, 0.08709, 4.52728, 4.68920, 1.47545,
    0.05247, 13.89871, 3.65168, 8.06029, 11.44698, 0.95911,
    3.74517, 0.09135, 0.08741, 0.20590, 0.82930, 0.85226,
    0.17186, 3.64148, 0.00938, 4.52726,
)
STD = (
    0.20401, 0.40655, 0.28825, 1.52228, 1.51897, 2.42192,
    0.02985, 7.74814, 1.48091, 1.31499, 0.07148, 2.37622,
    1.63879, 0.52778, 0.39965, 0.18320, 0.95530, 0.28770,
    0.70296, 2.00384, 0.02481, 1.59876,
)
RIDGE_W = (
    0.68918, 0.01856, 0.14865, 0.33974, 1.28306, -0.04007,
    0.03812, 0.06112, -0.08797, -0.06515, 0.08347, -0.12710,
    0.02046, -0.06689, 0.03957, -0.07377, -1.15610, -0.30340,
    0.08732, -0.06321, 0.12308, 0.08428,
)
RIDGE_B = 8.00947
LOGI_W = (
    1.27534, 0.36320, 0.41279, -0.17521, 3.05860, 0.29100,
    0.31848, 0.27638, -0.28529, -0.58690, 0.61113, -0.47228,
    0.25839, 0.05433, 0.32240, -0.14815, -2.18592, 0.31582,
    -0.18739, -0.27215, 0.15680, 0.12734,
)
LOGI_B = -5.84409

# Rank weights of the scoring rule and their prefix sums.
W_RANK = tuple(1.0 / math.log2(i + 1) for i in range(1, 11))
W_CUM = [0.0]
for _w in W_RANK:
    W_CUM.append(W_CUM[-1] + _w)


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _despiked(daily):
    """Daily counts with one-day spikes clipped: a day may not exceed
    SPIKE_CAP times the previous (already clipped) positive day."""
    out = []
    prev = None
    for v in daily:
        v = float(v)
        if prev is not None and prev > 0.0 and v > prev * SPIKE_CAP:
            v = prev * SPIKE_CAP
        out.append(v)
        if v > 0.0:
            prev = v
    return out


def _slope(xs):
    """Least-squares slope of xs against 0..len(xs)-1."""
    n = len(xs)
    if n < 2:
        return 0.0
    mid = (n - 1) / 2.0
    avg = sum(xs) / n
    num = 0.0
    den = 0.0
    for i, x in enumerate(xs):
        num += (i - mid) * (x - avg)
        den += (i - mid) ** 2
    return num / den if den else 0.0


def game_features(g):
    """The 22 features of one game record, in the documented order."""
    daily = [float(v) for v in g["daily_visits"]]
    if not daily:
        # No recorded days: treat as a single silent day so every
        # feature below stays defined instead of failing the case.
        daily = [0.0]
    n = len(daily)
    visits = float(g["visits"])
    fav_share = float(g["favorites"]) / max(visits, 1.0)
    sess = float(g["avg_session_min"])
    age = float(g["days_since_release"])

    smooth = _despiked(daily)
    x = [math.log1p(v) for v in smooth]

    slope_full = _slope(x)
    slope_recent = _slope(x[-7:])
    slope_early = _slope(x[:7])
    level_recent = sum(x[-3:]) / len(x[-3:])
    first3 = sum(daily[:3]) / len(daily[:3])
    last3 = sum(daily[-3:]) / len(daily[-3:])
    last7 = sum(daily[-7:]) / len(daily[-7:])
    mid = x[max(0, n // 2 - 2): n // 2 + 2]
    total = sum(daily)

    return [
        slope_full,
        slope_recent,
        slope_early,
        level_recent,
        x[-1],
        math.log((last3 + 1.0) / (first3 + 1.0)),
        fav_share,
        sess,
        math.log1p(age),
        math.log1p(visits),
        math.log(max(TARGET - visits, 1.0)),
        slope_recent * level_recent,
        sum(x) / n,
        slope_recent - slope_early,
        math.log((last3 + 1.0) / (last7 + 1.0)),
        (max(daily) / total) if total > 0 else 0.0,
        statistics.pstdev(x) if n > 1 else 0.0,
        sum(1.0 for v in daily if v > 0) / n,
        _slope(x[-3:]),
        sum(mid) / len(mid),
        fav_share * slope_recent,
        math.log1p(visits / max(age, 1.0)),
    ]


def _load_trees():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "trees.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _tree_value(node, feats):
    while "v" not in node:
        node = node["l"] if feats[node["f"]] <= node["t"] else node["r"]
    return node["v"]


def estimate(games, ensemble):
    """Ranked (id, blended P(breakout)) for eligible games, plus the
    ridge stage's soft count of games projected across the line."""
    scored = []
    soft_cross = 0.0
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX:
            continue
        feats = game_features(g)
        xs = [(feats[i] - MEAN[i]) / STD[i] for i in range(len(feats))]

        z = LOGI_B + sum(a * b for a, b in zip(LOGI_W, xs))
        p_logi = _sigmoid(z)

        raw = ensemble["init"]
        for tree in ensemble["trees"]:
            raw += ensemble["lr"] * _tree_value(tree, feats)
        p_gbm = _sigmoid(raw)

        scored.append((g["id"], W_LOGI * p_logi + W_GBM * p_gbm))

        zr = RIDGE_B + sum(a * b for a, b in zip(RIDGE_W, xs))
        proj_total = g["visits"] + math.expm1(max(min(zr, 20.0), -5.0))
        soft_cross += _sigmoid((proj_total - TARGET) / 20000.0)

    scored.sort(key=lambda kv: (-kv[1], kv[0]))
    return scored, soft_cross


def platform_drift(games):
    """Median recent/early daily-visits ratio of established games."""
    ratios = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX:
            d = [float(v) for v in g["daily_visits"]]
            first = sum(d[:3]) / len(d[:3])
            last = sum(d[-3:]) / len(d[-3:])
            ratios.append((last + 1.0) / (first + 1.0))
    return statistics.median(ratios) if ratios else 1.0


def choose_length(probs, soft_cross):
    """List length 0..10 maximising the expected competition score.

    The breakout count B is approximated as Poisson with mean halfway
    between the blended probabilities' sum and the ridge soft count.
    An empty list scores P(B = 0) = prod(1 - p); a list of length k
    earns its expected discounted hits over the score denominator,
    which grows with max(k, min(B, 10)).
    """
    if not probs:
        return 0
    mu = 0.5 * sum(probs) + 0.5 * soft_cross
    pmf = [math.exp(-mu)]
    for b in range(1, 61):
        pmf.append(pmf[-1] * mu / b)
    p_none = 1.0
    for p in probs:
        p_none *= (1.0 - p)
    best_k, best_e = 0, p_none
    num = 0.0
    for k in range(1, min(10, len(probs)) + 1):
        num += probs[k - 1] * W_RANK[k - 1]
        factor = 0.0
        for b in range(1, 61):
            factor += pmf[b] / W_CUM[max(k, min(b, 10))]
        if num * factor > best_e:
            best_k, best_e = k, num * factor
    return best_k


def rank_snapshot(snapshot, ensemble):
    games = snapshot["games"]
    scored, soft_cross = estimate(games, ensemble)
    probs = [p for _, p in scored]
    if platform_drift(games) <= DRIFT_GATE and (not probs
                                                or probs[0] < TOP_GATE):
        return []
    k = choose_length(probs, soft_cross)
    return [gid for gid, _ in scored[:k]]


def main():
    ensemble = _load_trees()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name in sorted(os.listdir(INPUT_DIR)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(INPUT_DIR, name), "r",
                  encoding="utf-8") as f:
            snapshot = json.load(f)
        picks = rank_snapshot(snapshot, ensemble)
        out_path = os.path.join(OUTPUT_DIR, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": picks}) + "\n")
        os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
