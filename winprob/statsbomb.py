"""Turn StatsBomb open event streams into per-frame game-state tallies.

Stands in for the whoscored.com event data the paper trained on (section
4.1), which is no longer scrapable (HTTP 403 bot protection). Only
regulation time (periods 1 and 2) is used: the paper models the outcome at
the end of regulation (footnote 1).
"""
import datetime as dt
import json
from pathlib import Path

from .frames import empty_tallies, frame_of

ON_TARGET = {"Goal", "Saved", "Saved To Post"}
OPPORTUNITY_OUTCOMES = ON_TARGET | {"Blocked", "Post"}
GOOD_POSITION_XG = 0.15
INTERNATIONAL_COMPETITIONS = {"FIFA World Cup", "UEFA Euro", "Copa America"}


def _seconds(timestamp):
    h, m, s = timestamp.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def iter_match_meta(sb_dir):
    for mf in sorted(Path(sb_dir, "matches").glob("*.json")):
        for m in json.loads(mf.read_text()):
            yield {
                "match_id": m["match_id"],
                "date": dt.date.fromisoformat(m["match_date"]),
                "home": m["home_team"]["home_team_name"],
                "away": m["away_team"]["away_team_name"],
                "competition": m["competition"]["competition_name"],
                "season": m["season"]["season_name"],
                "country": m["competition"].get("country_name", ""),
                "national": (m["competition"]["competition_name"]
                             in INTERNATIONAL_COMPETITIONS),
            }


def _duel_won(outcome_name):
    return outcome_name.startswith(("Won", "Success"))


def match_tallies(sb_dir, meta, xt_grid):
    """Per-frame tallies for both teams of one match -> (home, away, durations)."""
    from .xt import cell_value

    events = json.loads(Path(sb_dir, "events", f"{meta['match_id']}.json").read_text())
    events = [e for e in events if e.get("period") in (1, 2)]
    dur = {p: max((_seconds(e["timestamp"]) for e in events if e["period"] == p),
                  default=45 * 60.0)
           for p in (1, 2)}
    tallies = {meta["home"]: empty_tallies(), meta["away"]: empty_tallies()}

    for e in events:
        team = (e.get("team") or {}).get("name")
        if team not in tallies:
            continue
        tl = tallies[team]
        f = frame_of(e["period"], _seconds(e["timestamp"]), dur[1], dur[2])
        etype = e["type"]["name"]

        # aerial duels: the winner's action carries an aerial_won flag,
        # the loser gets a Duel event of type 'Aerial Lost'
        for nested in ("pass", "shot", "clearance", "miscontrol"):
            if (e.get(nested) or {}).get("aerial_won"):
                tl["duels_won"][f] += 1
                tl["duels_total"][f] += 1

        if etype == "Shot":
            shot = e.get("shot", {})
            outcome = (shot.get("outcome") or {}).get("name", "")
            if outcome == "Goal":
                tl["goals"][f] += 1
            if outcome in OPPORTUNITY_OUTCOMES or shot.get("statsbomb_xg", 0) >= GOOD_POSITION_XG:
                tl["opps"][f] += 1
        elif etype == "Own Goal For":
            tl["goals"][f] += 1
        elif etype in ("Foul Committed", "Bad Behaviour"):
            card = ((e.get("foul_committed") or e.get("bad_behaviour") or {})
                    .get("card") or {}).get("name", "")
            if card == "Yellow Card":
                tl["yellows"][f] += 1
            elif card in ("Second Yellow", "Red Card"):
                tl["reds"][f] += 1
        elif etype == "Pass":
            p = e.get("pass", {})
            if "outcome" not in p:  # completed pass
                x0, y0 = e.get("location", (None, None))[:2]
                x1, y1 = p.get("end_location", (None, None))[:2]
                if x0 is not None and x1 is not None:
                    if x1 >= 80 and x1 > x0:
                        tl["att_passes"][f] += 1
                    gain = cell_value(xt_grid, x1, y1) - cell_value(xt_grid, x0, y0)
                    if gain > 0:
                        tl["xt"][f] += gain
        elif etype == "Carry":
            x0, y0 = e.get("location", (None, None))[:2]
            x1, y1 = e["carry"]["end_location"][:2]
            if x0 is not None:
                gain = cell_value(xt_grid, x1, y1) - cell_value(xt_grid, x0, y0)
                if gain > 0:
                    tl["xt"][f] += gain
        elif etype == "Duel":
            outcome = ((e.get("duel") or {}).get("outcome") or {}).get("name", "")
            tl["duels_total"][f] += 1
            if _duel_won(outcome):
                tl["duels_won"][f] += 1
        elif etype == "50/50":
            outcome = ((e.get("50_50") or {}).get("outcome") or {}).get("name", "")
            tl["duels_total"][f] += 1
            if _duel_won(outcome):
                tl["duels_won"][f] += 1

    return tallies[meta["home"]], tallies[meta["away"]], dur
