"""Undervisited Radar: rank the next Roblox breakout.

Reads a snapshot (/input/<id>.in) and writes {"ranked": [...]} to
/output/<id>.out. One logistic-regression model, fitted offline on the 12
practice snapshots in the kit (68 breakouts vs 1657 non-breakouts across
the 9 breakout weeks), scores every eligible game (visits < 25000) from
17 features; the top 10 games with probability >= 0.30 are returned,
most confident first. A week-level gate abstains (empty list) when the
platform looks dead: median 14-day log-slope of established games below
-0.016 AND fewer than 55% of eligible games growing. Pure stdlib,
deterministic, no network, no randomness.
"""

import glob
import json
import math
import os
import sys

# Logistic regression, fitted on practice weeks p01..p09 (see README).
# Feature order:
#   0 s14, 1 s7, 2 s5, 3 s3 (log-slopes of daily visits),
#   4 lvl3 (log mean last-3 daily), 5 lvl1 (log last daily),
#   6 s3-s14, 7 s7-s14 (acceleration),
#   8 fresh (log last / max previous),
#   9 quality log(fav-ratio * session), 10 log fav-ratio, 11 log session,
#   12 launch (days_since_release <= 5), 13 launch * lvl3,
#   14 headroom log((100000-visits)/100000),
#   15 need log(predicted 30-day visits / gap to 100000),
#   16 grow (share of day-to-day rises in the last 7 days).
W = [-0.6288, -0.9035, 0.2056, -0.2265, 1.0134, 0.7763, -0.0586, -0.754,
     0.2037, 0.3649, 0.4251, 0.2424, 0.8374, 0.854, 0.542, 0.7318, 0.9928]
B = -5.2178
MU = [0.1298, 0.183, 0.2091, 0.1854, 4.7042, 4.729, 0.0556, 0.0532,
      -0.252, -0.6702, -3.1253, 2.4559, 0.1391, 0.7731, -0.0646, -2.2738, 0.45]
SD = [0.1987, 0.4037, 0.5392, 0.7442, 1.5584, 1.5911, 0.7435, 0.318,
      1.2344, 1.1641, 0.6507, 0.6152, 0.3461, 1.9693, 0.0701, 3.0274, 0.1927]

THRESH = 0.30
TOPK = 10
GATE_MED = -0.016
# 0.55, not 0.50: in practice the no-breakout weeks grow at 0.51 / 0.47 /
# 0.42, so a 0.50 cutoff would miss p10 entirely; every breakout week is
# safe anyway because its established-game median slope is above -0.016.
GATE_GROW = 0.55


def _slope(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def _logslope(daily, k):
    d = daily[-k:] if len(daily) >= k else list(daily)
    if len(d) < 2:
        return 0.0
    ys = [math.log(v + 1.0) for v in d]
    return _slope(list(range(len(d))), ys)


def _features(g):
    d = list(g.get("daily_visits") or [0])
    visits = g.get("visits", 0)
    favr = g.get("favorites", 0) / max(visits, 1)
    sess = g.get("avg_session_min", 0.0)
    dsr = max(g.get("days_since_release", 1), 1)
    last3 = d[-3:] if len(d) >= 3 else d
    mean3 = sum(last3) / len(last3)
    lvl3 = math.log(mean3 + 1.0)
    lvl1 = math.log(d[-1] + 1.0)
    s14 = _logslope(d, 14)
    s7 = _logslope(d, 7)
    s5 = _logslope(d, 5)
    s3 = _logslope(d, 3)
    prev = d[:-1]
    fresh = math.log((d[-1] + 1.0) / (max(prev) + 1.0)) if prev else 0.0
    launch = 1.0 if dsr <= 5 else 0.0
    head = math.log(max(100000 - visits, 1) / 100000.0)
    pred30 = mean3 * 30.0 * math.exp(max(-0.2, min(0.3, s7)) * 15.0)
    need = math.log(max(pred30, 1.0) / max(100000 - visits, 1))
    need = max(-6.0, min(6.0, need))
    seg = d[-7:]
    grow = 0.0
    if len(seg) >= 2:
        grow = sum(1 for a, b in zip(seg, seg[1:]) if b > a) / (len(seg) - 1)
    return [s14, s7, s5, s3, lvl3, lvl1, s3 - s14, s7 - s14, fresh,
            math.log(max(favr * sess, 1e-6)), math.log(max(favr, 1e-6)),
            math.log(max(sess, 0.1)), launch, launch * lvl3, head, need, grow]


def _prob(x):
    z = B
    for wj, xj, mj, sj in zip(W, x, MU, SD):
        z += wj * (xj - mj) / sj
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snap):
    games = snap.get("games") or []
    est = [g for g in games if g.get("visits", 0) >= 25000]
    elig = [g for g in games if g.get("visits", 0) < 25000]
    if est:
        slopes = sorted(_logslope(g.get("daily_visits") or [0], 14) for g in est)
        med = slopes[len(slopes) // 2]
    else:
        med = 0.0
    if elig:
        grow = (sum(1 for g in elig
                    if _logslope(g.get("daily_visits") or [0], 7) > 0)
                / len(elig))
    else:
        grow = 0.0
    if med < GATE_MED and grow < GATE_GROW:
        return []
    scored = []
    for g in elig:
        p = _prob(_features(g))
        if p >= THRESH:
            scored.append((-p, str(g["id"])))
    scored.sort()
    return [gid for _, gid in scored[:TOPK]]


def run_one(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        snap = json.load(f)
    ranked = rank_snapshot(snap)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    if len(argv) >= 3:
        run_one(argv[1], argv[2])
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(argv) >= 2:
        in_dir = argv[1]
    if len(argv) >= 3:
        out_dir = argv[2]
    for in_path in sorted(glob.glob(os.path.join(in_dir, "*.in"))):
        case = os.path.splitext(os.path.basename(in_path))[0]
        run_one(in_path, os.path.join(out_dir, case + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
