"""Download StatsBomb open event data for international tournaments.

The paper trained on event streams scraped from whoscored.com, which now sits
behind aggressive bot protection (HTTP 403). StatsBomb's open data provides
the same kind of event streams for international tournaments, which matches
the national-team demo. Uses only the stdlib so it runs under any Python.
"""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "statsbomb"

# (competition_name, season_name) pairs to train on: men's internationals
# plus the big-5 club leagues' 2015/16 season (the closest open analog of the
# paper's top-5-league corpus)
TOURNAMENTS = [
    ("FIFA World Cup", "2018"),
    ("FIFA World Cup", "2022"),
    ("UEFA Euro", "2020"),
    ("UEFA Euro", "2024"),
    ("Copa America", "2024"),
    ("Premier League", "2015/2016"),
    ("La Liga", "2015/2016"),
    ("1. Bundesliga", "2015/2016"),
    ("Serie A", "2015/2016"),
    ("Ligue 1", "2015/2016"),
]


def fetch(url, dest, retries=4):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return False
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                dest.write_bytes(r.read())
            return True
        except Exception as e:
            if attempt == retries - 1:
                raise RuntimeError(f"failed to fetch {url}: {e}")
            time.sleep(2 * (attempt + 1))


def main():
    fetch(f"{BASE}/competitions.json", DATA_DIR / "competitions.json")
    comps = json.loads((DATA_DIR / "competitions.json").read_text())

    match_files = []
    for comp_name, season_name in TOURNAMENTS:
        rows = [
            c for c in comps
            if c["competition_name"] == comp_name
            and c["season_name"] == season_name
            and c["competition_gender"] == "male"
        ]
        if not rows:
            print(f"!! not in open data: {comp_name} {season_name}", file=sys.stderr)
            continue
        c = rows[0]
        cid, sid = c["competition_id"], c["season_id"]
        dest = DATA_DIR / "matches" / f"{cid}_{sid}.json"
        fetch(f"{BASE}/matches/{cid}/{sid}.json", dest)
        match_files.append(dest)
        print(f"{comp_name} {season_name}: competition_id={cid} season_id={sid}")

    match_ids = []
    for mf in match_files:
        for m in json.loads(mf.read_text()):
            match_ids.append(m["match_id"])
    print(f"{len(match_ids)} matches to download")

    done = [0]

    def grab(mid):
        new = fetch(f"{BASE}/events/{mid}.json", DATA_DIR / "events" / f"{mid}.json")
        done[0] += 1
        if done[0] % 25 == 0:
            print(f"  events: {done[0]}/{len(match_ids)}", flush=True)
        return new

    with ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(grab, match_ids))
    print(f"done: {len(match_ids)} event files in {DATA_DIR / 'events'}")


if __name__ == "__main__":
    main()
