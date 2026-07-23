# winprob — Bayesian in-game win probability for soccer

Python implementation of

> Pieter Robberechts, Jan Van Haaren, Jesse Davis.
> **A Bayesian Approach to In-Game Win Probability in Soccer.**
> KDD '21. https://doi.org/10.1145/3447548.3467194

with a demo on the 2026 FIFA World Cup semi-final, **England 1–2 Argentina**
(July 15, 2026, Mercedes-Benz Stadium, Atlanta), and a CLI that produces the
same chart for **any 2026 World Cup game**.

![win probability chart](output/winprob_20260715_England_Argentina.png)

## The method (paper §3)

- Every game is split into **T = 100 time frames**, each 1% of the game's
  *real* duration including stoppage time, so halftime is always frame 50.
- The number of goals a team scores after frame t is modelled as
  `y_{>t} ~ Poisson((T − t) · θ_t)`, independently per team.
- Scoring intensities come from the game state `x_t` (ten features per team):
  `θ_home = invlogit(a_t · x_home + β + Ha)`, `θ_away = invlogit(a_t · x_away + β)`,
  where the coefficient vector **a_t follows a Gaussian random walk** over the
  100 frames (`a_0 ~ N(0,2)`, `a_t ~ N(a_{t−1}, 2)`) and `β, Ha ~ N(0,2)` —
  the paper's "Bayesian temporal stochastic process".
- Features (§3.2): game time, score differential, Elo rating differential,
  team goals, red-card differential, opponent yellow cards, goal-scoring
  opportunities per frame, attacking passes (10-frame rolling mean), expected
  threat xT (12-frame rolling mean), duel strength (10-frame rolling win %).
- **Training** (§3.3 / App. A): PyMC3 ADVI; **prediction** averages the
  win/draw/loss probabilities over 2,000 posterior samples. Given sampled
  intensities, the win/draw/loss split of `current score + future goals` is
  evaluated exactly with the Skellam distribution (same expectation as the
  paper's posterior-predictive goal sampling, less Monte-Carlo noise).
- Two trained variants:
  - `models/full.npz` — all ten features (needs detailed event data);
  - `models/live.npz` — the paper's own **real-time simplification** (§4.4)
    without the four event-stream features (attacking passes, xT,
    opportunities, duel strength), which the paper reports costs ≈0.004 RPS.
    The 2026 demo uses this variant, because no open detailed event stream
    exists for 2026 World Cup matches.

## Data sources (and substitutions where the paper's are gone)

| Paper used | This repo uses | Why |
|---|---|---|
| whoscored.com event streams, 12,758 club games (top-5 leagues 2011–18) | **StatsBomb open data**: the big-5 leagues' 2015/16 season (1,551 club games with published events) plus World Cup 2018 & 2022, Euro 2020 & 2024, Copa América 2024 (262 internationals) — 1,813 matches, `scripts/fetch_training_data.py` | whoscored.com now sits behind bot protection (HTTP 403); this is the closest open analog of the paper's corpus, and the internationals match the demo's domain |
| clubelo.com Elo ratings | **eloratings.net** per-team World Elo histories for national teams; **clubelo.com** for clubs when reachable (it intermittently blackholes requests), otherwise club Elo is replayed from football-data.co.uk league results (1994→2016); international fallback replays the martj42 results dataset | the demo teams are national teams; clubelo covers clubs only and was unreachable during parts of this build |
| — (real-time variant proposed in §4.4) | **ESPN public JSON** (scoreboard + match summary): goals, cards, and the real half durations from the HT/FT clocks | only open source with per-minute key events for games played yesterday |
| xT reference [37] | Karun Singh's published 12×8 xT grid | the exact grid the paper's reference publishes |

## Setup

```bash
uv sync                                        # Python 3.9 venv, PyMC3 3.11.5 stack
.venv/bin/python scripts/fetch_training_data.py   # ~5 GB StatsBomb events (1,813 games)
.venv/bin/python scripts/train.py                 # holdout eval + final full/live models
```

Training defaults: 15% match holdout evaluated with RPS (paper eq. 3) and ECE
(eq. 2) at 80k ADVI iterations, then final models on all matches at 200k
iterations (the paper's count) with 2,000 posterior samples kept. Like the
paper, ADVI runs on mini-batches (65,536 of the 358,974 team-frame rows,
likelihood rescaled by `total_size`).

## The demo

```bash
.venv/bin/python scripts/demo.py                # England–Argentina semi-final
.venv/bin/python scripts/demo.py Spain France --date 2026-07-14
.venv/bin/python scripts/demo.py --list --date 2026-07-11   # what played that day
```

Useful flags: `--elo-home/--elo-away` (override ratings), `--home-advantage`
(apply the learned Ha term — off by default at neutral World Cup venues),
`--model` (e.g. `models/full.npz`), `--samples`, `--out`, `--league`
(any ESPN soccer slug, so other tournaments work too).

Each run writes the chart (PNG) plus a per-frame probability table (CSV) next
to it, prints the pre-match Elo ratings it used and their source, and a
"key moments" table of the probability swings at every goal/red card.

## Results

_(filled in by the training/eval run below)_

## Fidelity notes

- PyMC3 3.11.5 (paper used 3.8; same ADVI / `GaussianRandomWalk` API) on
  Python 3.9, pinned via `pyproject.toml` + `uv`.
- Outcomes are at the end of regulation (paper footnote 1): extra time and
  penalties are excluded from training targets and from the demo chart.
- The live pipeline reads each half's true length from the feed's HT/FT
  clocks. The paper's §A.1 instead *predicts* stoppage time with a random
  forest — needed for genuinely real-time use, not for post-hoc charts.
- Goal-scoring "opportunities" are proxied on StatsBomb data as shots on
  target/blocked/off the post plus any shot with xG ≥ 0.15 (whoscored's
  annotated "good position" labels do not exist there).
- 1,813 training games is ~14% of the paper's corpus (the open-data ceiling);
  expect somewhat noisier weights and rougher calibration than the paper's
  Table 1.
- The corpus mixes club and international football; the single home-advantage
  term Ha averages real club home advantage with the mostly-neutral
  "listed home" of tournament games. Demo predictions default to neutral
  (Ha off), which is correct for World Cup venues.
