"""Bayesian in-game win probability for soccer.

Implementation of:
    Pieter Robberechts, Jan Van Haaren, and Jesse Davis. 2021.
    A Bayesian Approach to In-Game Win Probability in Soccer. KDD '21.
    https://doi.org/10.1145/3447548.3467194
"""

T_FRAMES = 100  # each game is split into T=100 time frames (1% of the game each)
HALFTIME_FRAME = 50  # halftime always corresponds to t=50 (paper section 3.2)

FULL_FEATURES = [
    "game_time",
    "score_diff",
    "rating_diff",
    "team_goals",
    "reds",
    "yellows",
    "opportunities",
    "attacking_passes",
    "xt",
    "duel_strength",
]

# The paper (section 4.4) proposes a simplified model for real-time use that
# drops the four features requiring detailed event streams (attacking passes,
# xT, goal-scoring opportunities, duel strength).
LIVE_FEATURES = [
    "game_time",
    "score_diff",
    "rating_diff",
    "team_goals",
    "reds",
    "yellows",
]
