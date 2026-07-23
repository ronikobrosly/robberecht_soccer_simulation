"""Key-event feeds for recent matches (2026 World Cup demo).

Detailed event streams for brand-new matches are not openly available, so
this uses ESPN's public scoreboard/summary JSON for goals, cards and half
durations. That supports exactly the paper's proposed real-time model
(section 4.4): the simplified feature set without the four detailed
event-stream features.
"""
import json
import re
import urllib.request
from pathlib import Path

from .frames import empty_tallies, frame_of

SCOREBOARD = ("https://site.api.espn.com/apis/site/v2/sports/soccer/"
              "{league}/scoreboard?dates={date}")
SUMMARY = ("https://site.api.espn.com/apis/site/v2/sports/soccer/"
           "{league}/summary?event={event_id}")

_CLOCK = re.compile(r"(\d+)'(?:\s*\+\s*(\d+)')?")


def _get_json(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (dest.exists() and dest.stat().st_size > 0):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            dest.write_bytes(r.read())
    return json.loads(dest.read_text())


def _norm(s):
    return re.sub(r"[^a-z]", "", s.lower())


def _team_matches(query, competitor):
    names = {competitor["team"].get(k, "") for k in
             ("displayName", "shortDisplayName", "name", "abbreviation")}
    q = _norm(query)
    return any(q and (q in _norm(n) or _norm(n) in q) for n in names if n)


def find_match(date, team_a, team_b, league="fifa.world", data_dir="data"):
    """Locate a fixture on ESPN's scoreboard for `date` (YYYYMMDD string)."""
    sb = _get_json(SCOREBOARD.format(league=league, date=date),
                   Path(data_dir) / "espn" / f"scoreboard_{league}_{date}.json")
    for ev in sb.get("events", []):
        comp = ev["competitions"][0]
        home = next(c for c in comp["competitors"] if c["homeAway"] == "home")
        away = next(c for c in comp["competitors"] if c["homeAway"] == "away")
        ok = ((_team_matches(team_a, home) and _team_matches(team_b, away)) or
              (_team_matches(team_b, home) and _team_matches(team_a, away)))
        if ok:
            return {
                "event_id": ev["id"],
                "home": home["team"]["displayName"],
                "away": away["team"]["displayName"],
                "home_score": int(home.get("score", 0)),
                "away_score": int(away.get("score", 0)),
                "status": comp["status"]["type"]["detail"],
                "venue": (comp.get("venue") or {}).get("fullName", ""),
                "date": ev.get("date", ""),
            }
    raise LookupError(f"no {team_a} vs {team_b} fixture on {date} ({league})")


def _clock_minutes(event):
    m = _CLOCK.match(event.get("clock", {}).get("displayValue", "") or "")
    if not m:
        return None
    base, extra = int(m.group(1)), int(m.group(2) or 0)
    return base + extra


def load_match_events(match, league="fifa.world", data_dir="data"):
    """Per-frame tallies + goal/card annotations from ESPN key events.

    Only regulation time is modelled (paper footnote 1); extra-time events
    are ignored and the win/draw/loss outcome refers to the 90-minute score.
    """
    summ = _get_json(SUMMARY.format(league=league, event_id=match["event_id"]),
                     Path(data_dir) / "espn" / f"{match['event_id']}_summary.json")

    dur = {1: 47.0, 2: 50.0}  # fallback: average halves per paper section 4.4
    for e in summ.get("keyEvents", []):
        minutes = _clock_minutes(e)
        typ = e.get("type", {}).get("text", "")
        if minutes is None:
            continue
        if typ == "Halftime":
            dur[1] = float(minutes)
        elif typ == "End Regular Time":
            dur[2] = float(minutes - 45)

    tallies = {match["home"]: empty_tallies(), match["away"]: empty_tallies()}
    annotations = []
    for e in summ.get("keyEvents", []):
        period = e.get("period", {}).get("number")
        minutes = _clock_minutes(e)
        typ = e.get("type", {}).get("text", "")
        team = (e.get("team") or {}).get("displayName", "")
        if period not in (1, 2) or minutes is None or team not in tallies:
            continue
        elapsed_min = minutes if period == 1 else minutes - 45
        f = frame_of(period, elapsed_min * 60.0, dur[1] * 60.0, dur[2] * 60.0)
        low = typ.lower()
        is_goal = low.startswith("goal") or low == "penalty - scored" or "own goal" in low
        players = e.get("participants") or []
        player = (players[0].get("athlete", {}) or {}).get("displayName", "") if players else ""
        clock = e.get("clock", {}).get("displayValue", f"{minutes}'")
        if is_goal:
            scoring = team
            if "own goal" in low:
                scoring = next(n for n in tallies if n != team)
            tallies[scoring]["goals"][f] += 1
            annotations.append({"frame": f, "clock": clock, "team": scoring,
                                "player": player + (" (og)" if "own goal" in low else ""),
                                "kind": "goal"})
        elif low == "yellow card":
            tallies[team]["yellows"][f] += 1
        elif "red card" in low:  # includes second yellows, per the paper
            tallies[team]["reds"][f] += 1
            annotations.append({"frame": f, "clock": clock, "team": team,
                                "player": player, "kind": "red"})

    reg_score = (int(tallies[match["home"]]["goals"].sum()),
                 int(tallies[match["away"]]["goals"].sum()))
    return tallies[match["home"]], tallies[match["away"]], dur, annotations, reg_score
