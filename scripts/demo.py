"""In-game win/draw/loss probability chart for a 2026 World Cup match.

Defaults reproduce the July 15, 2026 semi-final (England 1-2 Argentina).
Any other finished game works by naming the teams and the date:

    .venv/bin/python scripts/demo.py                            # the semi-final
    .venv/bin/python scripts/demo.py Spain France --date 2026-07-14
    .venv/bin/python scripts/demo.py --list --date 2026-07-11   # fixtures that day

Uses the 'live' model variant (paper section 4.4) because detailed event
streams are not openly available for 2026 World Cup matches; goals, cards
and half durations come from ESPN's public feed.
"""
import argparse
import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np

from winprob import elo, live
from winprob.frames import match_design
from winprob.model import WinProbModel
from winprob.plotting import plot_win_probability

ROOT = Path(__file__).resolve().parents[1]


def frame_minute(frame, dur):
    if frame <= 50:
        return frame / 50.0 * dur[1]
    return 45.0 + (frame - 50) / 50.0 * dur[2]


def print_swings(probs, annotations, home, away):
    print("\nkey moments (win% home / draw% / win% away):")
    for ann in sorted(annotations, key=lambda a: a["frame"]):
        f = ann["frame"]
        before = probs[f - 2] if f >= 2 else np.array([np.nan] * 3)
        after = probs[f - 1]
        what = "GOAL" if ann["kind"] == "goal" else "RED CARD"
        print(f"  {ann['clock']:>7} {what:8} {ann['player']} ({ann['team']})  "
              f"{before[0]:5.1%} / {before[1]:5.1%} / {before[2]:5.1%}  ->  "
              f"{after[0]:5.1%} / {after[1]:5.1%} / {after[2]:5.1%}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("teams", nargs="*", default=["Argentina", "England"],
                    help="the two team names (default: Argentina England)")
    ap.add_argument("--date", default="2026-07-15", help="match date, YYYY-MM-DD")
    ap.add_argument("--league", default="fifa.world",
                    help="ESPN league slug (default: fifa.world)")
    ap.add_argument("--model", default=str(ROOT / "models" / "live.npz"))
    ap.add_argument("--home-advantage", action="store_true",
                    help="apply the learned home-advantage term (off by "
                         "default: World Cup venues are neutral)")
    ap.add_argument("--elo-home", type=float, help="override home Elo rating")
    ap.add_argument("--elo-away", type=float, help="override away Elo rating")
    ap.add_argument("--samples", type=int, default=2000,
                    help="posterior samples used for prediction")
    ap.add_argument("--out", help="output PNG path")
    ap.add_argument("--list", action="store_true",
                    help="list that date's fixtures and exit")
    args = ap.parse_args()

    data_dir = ROOT / "data"
    date_compact = args.date.replace("-", "")

    if args.list:
        sb_path = data_dir / "espn" / f"scoreboard_{args.league}_{date_compact}.json"
        live._get_json(live.SCOREBOARD.format(league=args.league, date=date_compact),
                       sb_path)
        for ev in json.loads(sb_path.read_text()).get("events", []):
            print(" ", ev.get("name", "?"), "-",
                  ev["competitions"][0]["status"]["type"]["detail"])
        return

    if len(args.teams) != 2:
        ap.error("exactly two team names are required")
    team_a, team_b = args.teams

    match = live.find_match(date_compact, team_a, team_b,
                            league=args.league, data_dir=data_dir)
    home, away = match["home"], match["away"]
    tal_home, tal_away, dur, annotations, reg_score = live.load_match_events(
        match, league=args.league, data_dir=data_dir)

    date = dt.date.fromisoformat(args.date)
    elo_home = args.elo_home or elo.elo_before(home, date, data_dir)
    elo_away = args.elo_away or elo.elo_before(away, date, data_dir)

    print(f"{home} {match['home_score']}-{match['away_score']} {away}"
          f"  ({match['status']}, {match['venue']})")
    print(f"pre-match Elo: {home} {elo_home:.0f} "
          f"({elo.elo_source(home) or 'override'}), {away} {elo_away:.0f} "
          f"({elo.elo_source(away) or 'override'})")
    print(f"half durations: {dur[1]:.0f}' and {dur[2]:.0f}' "
          f"| goals/cards mapped to {len(annotations)} annotations")

    model = WinProbModel.load(args.model)
    if args.samples < len(model.beta):
        model.a, model.beta, model.ha = (model.a[:args.samples],
                                         model.beta[:args.samples],
                                         model.ha[:args.samples])
    Xh, Xa = match_design(tal_home, tal_away, elo_home, elo_away,
                          features=model.features)
    probs = model.predict_match(Xh, Xa, neutral=not args.home_advantage)
    print_swings(probs, annotations, home, away)

    went_et = (match["home_score"], match["away_score"]) != reg_score
    stem = f"winprob_{date_compact}_{home}_{away}".replace(" ", "_")
    out_png = Path(args.out) if args.out else ROOT / "output" / f"{stem}.png"
    out_png.parent.mkdir(exist_ok=True)

    out_csv = out_png.with_suffix(".csv")
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "minute", f"p_{home}_win", "p_draw", f"p_{away}_win"])
        for i in range(len(probs)):
            w.writerow([i + 1, round(frame_minute(i + 1, dur), 1),
                        *np.round(probs[i], 4)])

    title = (f"2026 FIFA World Cup — {home} {reg_score[0]}–"
             f"{reg_score[1]} {away}")
    subtitle = (f"{date:%b %d, %Y} · {match['venue']} · in-game win probability, "
                f"Bayesian model (Robberechts et al. 2021), "
                f"Elo {elo_home:.0f} vs {elo_away:.0f}"
                + (" · regulation only (went to extra time)" if went_et else ""))
    plot_win_probability(probs, home, away, dur, annotations, out_png,
                         title=title, subtitle=subtitle)
    print(f"\nchart -> {out_png}\ntable -> {out_csv}")


if __name__ == "__main__":
    main()
