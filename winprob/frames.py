"""Game-state representation (paper section 3.2).

Each game is split into T=100 time frames, each covering 1% of the game's
real duration including stoppage time, so halftime always falls at frame 50.
For every frame and each team, a feature vector describes the game state;
the prediction target is the number of goals the team scores after that
frame until the end of regulation time.
"""
import math

import numpy as np

from . import FULL_FEATURES, T_FRAMES

HALF = T_FRAMES // 2

# Raw per-frame event tallies collected from an event stream. Arrays are
# (T_FRAMES + 1,) and 1-indexed by frame so tally[k][t] is frame t's count.
TALLY_KEYS = [
    "goals", "yellows", "reds", "opps", "att_passes", "xt",
    "duels_won", "duels_total",
]


def empty_tallies():
    return {k: np.zeros(T_FRAMES + 1) for k in TALLY_KEYS}


def frame_of(period, seconds, dur1, dur2):
    """Frame (1..100) of an event `seconds` into `period`, given the real
    duration in seconds of each half (stoppage time included)."""
    if period == 1:
        return int(min(HALF, max(1, math.ceil(HALF * seconds / max(dur1, 1.0)))))
    return HALF + int(min(HALF, max(1, math.ceil(HALF * seconds / max(dur2, 1.0)))))


def _rolling_mean(csum, t, window):
    lo = np.maximum(t - window, 0)
    return (csum[t] - csum[lo]) / np.minimum(t, window)


def team_features(own, opp, rating_diff):
    """The paper's ten game-state features from one team's perspective.

    Returns a (T_FRAMES, 10) matrix whose row t-1 describes the state after
    the events of frame t, ordered as FULL_FEATURES.
    """
    t = np.arange(1, T_FRAMES + 1)
    cs = {k: np.cumsum(v) for k, v in own.items()}
    co = {k: np.cumsum(v) for k, v in opp.items()}
    duels_won = cs["duels_won"][t] - cs["duels_won"][np.maximum(t - 10, 0)]
    duels_tot = cs["duels_total"][t] - cs["duels_total"][np.maximum(t - 10, 0)]
    cols = {
        "game_time": t / T_FRAMES,
        "score_diff": cs["goals"][t] - co["goals"][t],
        "rating_diff": np.full(T_FRAMES, float(rating_diff)),
        "team_goals": cs["goals"][t],
        "reds": cs["reds"][t] - co["reds"][t],
        "yellows": co["yellows"][t],
        "opportunities": cs["opps"][t] / t,
        "attacking_passes": _rolling_mean(cs["att_passes"], t, 10),
        "xt": _rolling_mean(cs["xt"], t, 12),
        "duel_strength": np.divide(
            duels_won, duels_tot,
            out=np.full(T_FRAMES, 0.5), where=duels_tot > 0,
        ),
    }
    return np.column_stack([cols[f] for f in FULL_FEATURES])


def select_features(X_full, features):
    return X_full[:, [FULL_FEATURES.index(f) for f in features]]


def match_design(home, away, elo_home, elo_away, features=FULL_FEATURES):
    """Per-frame design matrices for prediction on a single match."""
    Xh = select_features(team_features(home, away, elo_home - elo_away), features)
    Xa = select_features(team_features(away, home, elo_away - elo_home), features)
    return Xh, Xa


def training_rows(home, away, elo_home, elo_away, features=FULL_FEATURES):
    """Stacked training rows for one match: both teams, frames t=1..99.

    Returns (X, y, t, is_home) where y[i] is the number of goals the row's
    team scored after frame t[i] (the Poisson target of section 3.1).
    """
    xs, ys, ts, hs = [], [], [], []
    for own, opp, rd, is_home in (
        (home, away, elo_home - elo_away, 1.0),
        (away, home, elo_away - elo_home, 0.0),
    ):
        X = select_features(team_features(own, opp, rd), features)
        goals_cum = np.cumsum(own["goals"])[1:]
        y = goals_cum[-1] - goals_cum
        t = np.arange(1, T_FRAMES + 1)
        keep = t < T_FRAMES  # frame 100 has no remaining time
        xs.append(X[keep])
        ys.append(y[keep])
        ts.append(t[keep])
        hs.append(np.full(int(keep.sum()), is_home))
    return (np.concatenate(xs), np.concatenate(ys),
            np.concatenate(ts), np.concatenate(hs))
