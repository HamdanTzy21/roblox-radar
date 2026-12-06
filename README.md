# Undervisited Radar

A program that reads one snapshot of Roblox game records and ranks the
games under 25,000 total visits most likely to pass 100,000 visits within
the 30 days after the snapshot. Built for the make.fun bounty
"Undervisited Radar: Rank the Next Roblox Breakout" ($500).

## How to run

The grader runs the entry once per test case, file-based (not stdin/stdout):

- input: `/input/<id>.in` (one JSON snapshot)
- output: `/output/<id>.out` (JSON `{"ranked": [...]}`)

```sh
python3 main.py            # discovers /input/*.in, writes /output/*.out
python3 main.py in.json out.json   # explicit paths, for local testing
```

Python 3.13, standard library only. No network, no randomness, no reads
outside the input file. Same input always produces the same output bytes.
Runs in milliseconds on a 340-game snapshot (cap is 2 s per case).

## How it ranks

For each eligible game (< 25,000 visits) it computes a modelled breakout
probability from a small logistic model fitted on the 12 public practice
snapshots plus the brief example (2,326 eligible games, 68 breakouts),
validated leave-one-case-out: 11 of 12 practice cases pass the 0.4 bar
(total score 8.37/12). The six features:

1. **Growth slope** — least-squares slope of `log(daily + 1)` over the
   whole 14-day series, capped at +0.25/day. Observed slopes above that
   are noise or one-day spikes, not sustained growth, so the model also
   carries a separate penalty term for the excess above +0.25.
2. **Recent level** — log of the mean daily visits over the last 3 days.
   Among growers, level is the strongest single signal: growers at
   700–1,200 visits/day broke out 61% of the time in the practice data,
   against ~2% below 200/day.
3. **Fit consistency** — R² of the log-linear fit. Smooth exponential
   growers score high (R² ≥ 0.85 broke out 33% of the time); noisy or
   spiky series score low (R² < 0.5: 0%).
4. **Favorites share** (`favorites / visits`, clipped at 0.15) and
5. **average session length** (clipped at 30 min) — staying power. Both
   rise monotonically with the breakout rate in the practice data.
6. A week-kind term is not a per-game feature: see the gate below.

Before the features are computed, **one-day spikes are removed**: a day
more than 4× the series median that jumps from a low base (the three
preceding days all under 0.4× it) is replaced by the median. A flat game
with one viral day is not mistaken for a grower. Smooth ramps survive
(their preceding days are already elevated) and new launches survive
(their median is close to the max).

Games with 4 or fewer non-zero days are **new launches**: their slope and
R² are meaningless, so they enter with neutral values and are judged on
level, favorites and session length alone.

**Week-kind gate.** The platform drift (log-slope of total daily visits
across all games) tells the kind of week: viral weeks drift up, quiet
weeks drift less, and weeks where nothing breaks out are flat (~0). When
the drift is below +0.008/day the answer is the **empty list** — the only
passing answer on a nothing-broke-out week.

Picks are the games whose modelled probability is at least **0.25**,
most likely first, at most 10. The threshold keeps lists short on quiet
weeks (where only 2–3 games break out and every extra pick dilutes the
score) and lets them run to 10 on viral weeks (where 14–16 break out).

## What it cannot do

A few games are flat at the snapshot and start rising only within the 30
days after it, which nothing in the snapshot shows; those are
unpredictable by construction and this program does not chase them.
Names, creators, ids and snapshot dates carry no signal and are ignored.

## Tuning knobs

All constants live at the top of `main.py`: the drift gate
(`DRIFT_GATE`), the pick threshold (`PICK_PROB`), the slope cap
(`SLOPE_CAP`), and the fitted logistic coefficients (`INTERCEPT`, `W`,
`MU`, `SD`). The coefficients were fitted on the public practice data
only; the hidden snapshots are different weeks, so the honest estimate
of performance is the leave-one-case-out result (11/12 at the 0.4 bar),
not the in-sample score.
