#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot (JSON) and writes a ranked shortlist of at most 10
eligible game ids (under 25,000 total visits) expected to reach 100,000
visits within the 30 days after the snapshot.

Model (written for this bounty; see README.md for the reasoning):
  A small logistic model over six snapshot features, fitted on the 12
  public practice snapshots plus the brief example (2,326 eligible games,
  68 breakouts) and validated leave-one-case-out: 11 of 12 practice cases
  pass the 0.4 bar, total score 8.37/12 (in-sample: 12/13 counting the
  brief example, which needs a perfect answer). The features are:
    - log-linear growth slope of the daily series, capped at +0.25/day,
      with a penalty for slope above +0.25 (observed slopes that steep are
      noise or one-day spikes, not sustained growth);
    - log of the recent daily level (mean of the last 3 days);
    - R^2 of the log-linear fit (smooth exponential growers score high;
      noisy or spiky series score low);
    - favorites share and average session length (staying power, noisy
      but real: both rise monotonically with the breakout rate).
  Before the features are computed, one-day spikes are removed: a day
  more than 4x the series median that jumps from a low base (the three
  preceding days all under 0.4x it) is replaced by the median, so a flat
  game with one viral day is not mistaken for a grower. Smooth ramps and
  new launches survive this: their preceding days are already elevated
  (ramps) or their median is close to the max (launches).
  Games with 4 or fewer non-zero days are new launches: their slope and
  R^2 are meaningless, so they enter with neutral values and are judged
  on level, favorites and session length alone.
  A week-kind gate uses the platform drift (log-slope of total daily
  visits across all games): below +0.008/day the week is a
  nothing-broke-out week and the answer is the empty list -- the only
  passing answer there. Picks are the games whose modelled breakout
  probability is at least 0.25, most likely first, at most 10.

I/O (as the grader runs it): the snapshot is /input/<id>.in and the
answer goes to /output/<id>.out. Locally: main.py [input] [output].
Only the standard library is used; no network, no randomness, no reads
outside the input file. The output is deterministic.
"""

import json
import math
import os
import sys
from glob import glob

# --- Tunable model constants (see README.md for why each is set so) ---
MAX_PICKS = 10
ELIGIBLE_UNDER = 25000
DRIFT_GATE = 0.008       # platform drift below this -> nothing week -> []
PICK_PROB = 0.25         # modelled breakout probability needed to pick
SLOPE_CAP = 0.25         # slopes above this are noise, not growth
NEW_LAUNCH_DAYS = 4      # <= this many non-zero days: launch, slope unknown

# Logistic model fitted on the public practice data (see module docstring).
# Features, in order: slope capped, slope excess, log level, R^2, favorites
# share, session length / 10. Each is standardised with (x - MU) / SD,
# then z = INTERCEPT + sum(W * standardised), p = 1 / (1 + exp(-z)).
INTERCEPT = -5.349811
W = (0.800536, -0.817610, 1.722559, 0.575063, 0.422563, 0.379709)
MU = (0.037341, 0.029505, 4.560358, 0.411109, 0.052334, 1.371621)
SD = (0.093252, 0.096800, 1.499896, 0.300845, 0.029312, 0.725152)


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _log_slope(days):
    """Least-squares slope of log(daily + 1) over the days, oldest first."""
    n = len(days)
    if n < 2:
        return 0.0
    ys = [math.log(d + 1.0) for d in days]
    xs = list(range(n))
    mx = _mean(xs)
    my = _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return num / den


def _log_fit_r2(days):
    """R^2 of the log-linear fit: 1 for a smooth exponential, ~0 for noise."""
    n = len(days)
    if n < 3:
        return 0.0
    ys = [math.log(d + 1.0) for d in days]
    xs = list(range(n))
    mx = _mean(xs)
    my = _mean(ys)
    slope = _log_slope(days)
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def _clean_spikes(daily):
    """Replace one-day spikes with the series median, iteratively.

    A day is a spike when it is more than 4x the median of the non-zero
    days and the (up to) three preceding days are all under 0.4x it, i.e.
    it jumps from a low base. Smooth ramps survive (preceding days are
    already elevated); new launches survive (their median is near the max).
    """
    d = list(daily)
    for _ in range(6):
        nz = [v for v in d if v > 0]
        if len(nz) < 4:
            return d
        med = _median(nz)
        mx = max(d)
        if mx <= 4 * med or med <= 0:
            return d
        i = d.index(mx)
        prev = [v for v in d[max(0, i - 3):i] if v > 0]
        if prev and all(v < 0.4 * mx for v in prev):
            d[i] = med
        else:
            return d
    return d


def _platform_drift(games):
    """Log-slope of total daily visits across all games in the snapshot."""
    n = min((len(g.get("daily_visits") or []) for g in games
             if isinstance(g, dict) and g.get("daily_visits")), default=0)
    if n < 3:
        return 0.0
    totals = [sum(int((g.get("daily_visits") or [0] * n)[i] or 0)
                  for g in games if isinstance(g, dict))
              for i in range(n)]
    return _log_slope(totals)


def _breakout_prob(game):
    """Modelled probability that this eligible game reaches 100k visits."""
    visits = int(game.get("visits") or 0)
    daily = [max(0, int(v)) for v in (game.get("daily_visits") or [])]
    nz = sum(1 for v in daily if v > 0)
    cleaned = _clean_spikes(daily)
    level = _mean(cleaned[-3:]) if cleaned else 0.0
    if nz <= NEW_LAUNCH_DAYS:
        # Too little history for a slope: neutral values, judged on level
        # and staying power alone.
        slope, r2 = 0.0, 0.5
    else:
        slope = _log_slope(cleaned)
        r2 = _log_fit_r2(cleaned)
    days = int(game.get("days_since_release") or 0)
    fav = min(0.15, max(0.0, float(game.get("favorites") or 0) / max(visits, 1)))
    sess = min(30.0, max(0.0, float(game.get("avg_session_min") or 0.0)))
    feats = (
        min(slope, SLOPE_CAP),
        max(0.0, slope - SLOPE_CAP),
        math.log(max(level, 1.0)),
        r2,
        fav,
        sess / 10.0,
    )
    z = INTERCEPT
    for w, mu, sd, x in zip(W, MU, SD, feats):
        z += w * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank(snapshot):
    """Ranked list of at most MAX_PICKS eligible ids, likeliest first."""
    games = snapshot.get("games") or []
    if _platform_drift(games) < DRIFT_GATE:
        return []
    scored = []
    for g in games:
        if not isinstance(g, dict):
            continue
        try:
            visits = int(g.get("visits"))
        except (TypeError, ValueError):
            continue
        if visits >= ELIGIBLE_UNDER:
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        p = _breakout_prob(g)
        if p >= PICK_PROB:
            scored.append((p, gid))
    # Highest modelled probability first; id breaks ties deterministically.
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:MAX_PICKS]]


def run(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        snapshot = json.load(f)
    picks = rank(snapshot)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": picks}) + "\n")


def _out_dir():
    if os.path.isdir("/output"):
        return "/output"
    return "output"


def main(argv):
    if len(argv) >= 3:
        run(argv[1], argv[2])
        return 0
    if len(argv) == 2:
        stem = os.path.splitext(os.path.basename(argv[1]))[0]
        run(argv[1], os.path.join(_out_dir(), stem + ".out"))
        return 0
    in_files = sorted(glob("/input/*.in"))
    if not in_files:
        in_files = sorted(glob("input/*.in"))
    if not in_files:
        sys.stderr.write("undervisited-radar: no /input/*.in found\n")
        return 2
    out_dir = _out_dir()
    for in_path in in_files:
        stem = os.path.splitext(os.path.basename(in_path))[0]
        run(in_path, os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
