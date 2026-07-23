"""Pre-game team strength: Elo ratings (paper section 3.2, 'Rating Differential').

The paper scraped club Elo ratings from clubelo.com. For national teams the
equivalent source is eloratings.net (the World Football Elo Ratings), which
serves per-team rating histories as TSV files; those are used here for both
the international training matches and the World Cup demo. A clubelo.com
client is included for club matches. If eloratings.net is unreachable for a
team, its rating is recomputed by replaying the full history of
international results (martj42/international_results) with the World
Football Elo update rules.
"""
import csv
import datetime as dt
import difflib
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

ELORATINGS_URL = "https://www.eloratings.net/{name}.tsv"
CLUBELO_URL = "http://api.clubelo.com/{name}"
CLUBELO_DAY_URL = "http://api.clubelo.com/{date}"
RESULTS_URL = ("https://raw.githubusercontent.com/martj42/"
               "international_results/master/results.csv")

# StatsBomb / ESPN team names -> eloratings.net page-name candidates
# (spaces become underscores automatically).
ALIASES = {
    "Czech Republic": ["Czechia", "Czech Republic"],
    "Republic of Ireland": ["Ireland"],
    "Turkey": ["Turkey", "Turkiye"],
    "Korea Republic": ["South Korea"],
    "IR Iran": ["Iran"],
    "USA": ["United States"],
    "Côte d'Ivoire": ["Ivory Coast"],
    "Türkiye": ["Turkey", "Türkiye"],
}

# StatsBomb club names whose clubelo.com name fuzzy matching cannot find
CLUB_OVERRIDES = {
    "Paris Saint-Germain": "Paris SG",
    "Borussia Mönchengladbach": "Gladbach",
    "Bayern Munich": "Bayern",
    "AC Milan": "Milan",
    "Inter Milan": "Inter",
    "Athletic Club": "Bilbao",
    "Atlético Madrid": "Atletico",
    "Deportivo La Coruña": "La Coruna",
    "AFC Bournemouth": "Bournemouth",
}

COUNTRY_CODES = {"England": "ENG", "Spain": "ESP", "Germany": "GER",
                 "Italy": "ITA", "France": "FRA"}

# football-data.co.uk fallback (league results used to replay club Elo when
# clubelo.com is unreachable, which it intermittently is)
FOOTBALLDATA_URL = "https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"
FD_DIVISIONS = {"England": "E0", "Spain": "SP1", "Germany": "D1",
                "Italy": "I1", "France": "F1"}
FD_OVERRIDES = {
    "Athletic Club": "Ath Bilbao",
    "Atlético Madrid": "Ath Madrid",
    "Borussia Mönchengladbach": "M'gladbach",
    "Inter Milan": "Inter",
    "Gazélec Ajaccio": "Ajaccio GFCO",
    "Paris Saint-Germain": "Paris SG",
}

_clubelo_down = [False]  # circuit breaker: stop retrying after first failure

# Clubs in their first top-flight season have no replayed rating yet
# (e.g. Frosinone/Carpi/Bournemouth/Ingolstadt in 2015/16); start such
# newcomers slightly below the 1500 pool average.
FD_PROMOTED_INIT = 1450.0

_UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) winprob-research"}
_history_cache = {}


def _fetch(url, dest, timeout=30):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest.read_text()
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        text = r.read().decode("utf-8", "replace")
    if text.lstrip().startswith("<"):
        raise IOError(f"non-TSV response from {url}")
    dest.write_text(text)
    time.sleep(0.2)  # be polite when fetching many team files
    return text


def _parse_eloratings_tsv(text):
    """Rows: y m d code1 code2 g1 g2 tourn host delta1 r1_after r2_after ...

    Returns the file's team code and a chronological [(date, rating_after)].
    """
    rows = []
    for line in text.strip().splitlines():
        f = line.split("\t")
        if len(f) < 12:
            continue
        try:
            date = dt.date(int(f[0]), int(f[1]), int(f[2]))
            rows.append((date, f[3], f[4], float(f[10]), float(f[11])))
        except ValueError:
            continue
    if not rows:
        raise ValueError("empty eloratings TSV")
    codes = set([rows[0][1], rows[0][2]])
    for _, c1, c2, _, _ in rows[1:]:
        codes &= {c1, c2}
        if len(codes) == 1:
            break
    own = codes.pop()
    return [(d, r1 if c1 == own else r2) for d, c1, c2, r1, r2 in rows]


def eloratings_history(team, data_dir):
    """Rating timeline for a national team from eloratings.net (cached)."""
    for cand in ALIASES.get(team, []) + [team]:
        name = urllib.parse.quote(cand.replace(" ", "_"))
        dest = Path(data_dir) / "elo" / f"{cand.replace(' ', '_')}.tsv"
        try:
            return _parse_eloratings_tsv(_fetch(ELORATINGS_URL.format(name=name), dest))
        except Exception:
            continue
    raise IOError(f"eloratings.net history not found for {team}")


def _norm_name(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _best_match(name, candidates):
    """Fuzzy-map a StatsBomb team name onto a candidate universe."""
    target = _norm_name(name)
    scored = []
    for cand in candidates:
        n = _norm_name(cand)
        score = difflib.SequenceMatcher(None, target, n).ratio()
        if n and (n in target or target in n):
            score += 0.3
        scored.append((score, cand))
    scored.sort(reverse=True)
    if scored and scored[0][0] >= 0.62 and (
            len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.05):
        return scored[0][1]
    return None


def _clubelo_universe(data_dir, snapshot="2015-08-01"):
    """All clubs known to clubelo.com on a snapshot date -> [(name, country)]."""
    dest = Path(data_dir) / "elo" / f"clubelo_day_{snapshot}.csv"
    text = _fetch(CLUBELO_DAY_URL.format(date=snapshot), dest, timeout=20)
    return [(r["Club"], r["Country"]) for r in csv.DictReader(text.splitlines())]


def resolve_club(sb_name, country, data_dir):
    """Map a StatsBomb club name to its clubelo.com name (cached on disk)."""
    map_path = Path(data_dir) / "elo" / "club_name_map.json"
    mapping = json.loads(map_path.read_text()) if map_path.exists() else {}
    if sb_name in mapping:
        return mapping[sb_name]
    choice = CLUB_OVERRIDES.get(sb_name)
    if choice is None:
        code = COUNTRY_CODES.get(country)
        cands = [c for c, cc in _clubelo_universe(data_dir)
                 if code is None or cc == code]
        choice = _best_match(sb_name, cands)
    if choice is not None:
        mapping[sb_name] = choice
        map_path.parent.mkdir(parents=True, exist_ok=True)
        map_path.write_text(json.dumps(mapping, indent=1, ensure_ascii=False))
    return choice


def club_resolvable(team, country, data_dir):
    """True if some club-Elo source (clubelo.com or the football-data
    replay) can supply a rating history for this team."""
    if not _clubelo_down[0]:
        try:
            if resolve_club(team, country, data_dir) is not None:
                return True
        except Exception:
            _clubelo_down[0] = True
    try:
        _fd_history(team, country, data_dir)
        return True
    except Exception:
        return False


def clubelo_history(club, data_dir):
    """Rating timeline for a club from api.clubelo.com (paper's Elo source)."""
    name = urllib.parse.quote(club.replace(" ", ""))
    dest = Path(data_dir) / "elo" / f"club_{club.replace(' ', '')}.csv"
    text = _fetch(CLUBELO_URL.format(name=name), dest, timeout=20)
    out = []
    for row in csv.DictReader(text.splitlines()):
        out.append((dt.date.fromisoformat(row["From"]), float(row["Elo"])))
    return out


def _fd_replay(country, data_dir):
    """Replay league results from football-data.co.uk into club Elo
    timelines for one country (1994/95 through 2015/16, cached)."""
    div = FD_DIVISIONS[country]
    cache = Path(data_dir) / "elo" / f"fd_replay_{div}.json"
    if cache.exists():
        return json.loads(cache.read_text())

    games = []
    for start in range(1994, 2016):
        season = f"{start % 100:02d}{(start + 1) % 100:02d}"
        dest = Path(data_dir) / "elo" / "fd" / f"{season}_{div}.csv"
        text = _fetch(FOOTBALLDATA_URL.format(season=season, div=div), dest,
                      timeout=60)
        for row in csv.DictReader(text.splitlines()):
            try:
                date = None
                for fmt in ("%d/%m/%y", "%d/%m/%Y"):
                    try:
                        date = dt.datetime.strptime(row["Date"], fmt).date()
                        break
                    except ValueError:
                        pass
                if date is None:
                    continue
                games.append((date, row["HomeTeam"], row["AwayTeam"],
                              int(row["FTHG"]), int(row["FTAG"])))
            except (KeyError, ValueError, TypeError):
                continue

    games.sort(key=lambda g: g[0])
    ratings, timelines = {}, {}
    for date, h, a, gh, ga in games:
        rh, ra = ratings.get(h, 1500.0), ratings.get(a, 1500.0)
        we = 1.0 / (10.0 ** (-(rh + 80.0 - ra) / 400.0) + 1.0)
        w = 1.0 if gh > ga else (0.5 if gh == ga else 0.0)
        margin = abs(gh - ga)
        g = 1.0 if margin <= 1 else (1.5 if margin == 2 else (11.0 + margin) / 8.0)
        delta = 20.0 * g * (w - we)
        ratings[h], ratings[a] = rh + delta, ra - delta
        for team, r in ((h, ratings[h]), (a, ratings[a])):
            timelines.setdefault(team, []).append((date.isoformat(), round(r, 1)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(timelines))
    return timelines


def _fd_history(team, country, data_dir):
    table = _fd_replay(country, data_dir)
    name = FD_OVERRIDES.get(team) or _best_match(team, table.keys())
    if name is None or name not in table:
        raise LookupError(f"cannot map '{team}' to a football-data.co.uk "
                          f"club; add it to elo.FD_OVERRIDES")
    return [(dt.date.fromisoformat(d), r) for d, r in table[name]]


def elo_before(team, date, data_dir, national=True, country=None):
    """Elo rating immediately before `date` (a datetime.date)."""
    key = (team, national)
    if key not in _history_cache:
        if national:
            try:
                hist, src = eloratings_history(team, data_dir), "eloratings.net"
            except Exception:
                hist, src = _replayed_history(team, data_dir), "replayed"
        else:
            hist = None
            if not _clubelo_down[0]:
                try:
                    name = resolve_club(team, country, data_dir)
                    if name is not None:
                        hist, src = clubelo_history(name, data_dir), "clubelo.com"
                except Exception:
                    _clubelo_down[0] = True  # stop waiting on it for this run
            if hist is None:
                hist, src = _fd_history(team, country, data_dir), "fd-replay"
        _history_cache[key] = (hist, src)
    hist, _ = _history_cache[key]
    rating = None
    for d, r in hist:
        if d >= date:
            break
        rating = r
    if rating is None:
        if national:
            raise ValueError(f"no Elo rating for {team} before {date}")
        rating = FD_PROMOTED_INIT
    return rating


def elo_source(team, national=True):
    entry = _history_cache.get((team, national))
    return entry[1] if entry else None


# --- Fallback: replay international results with World Football Elo rules ---

def _k_factor(tournament):
    s = tournament.lower()
    if "friendly" in s:
        return 20.0
    if "qualification" in s:
        return 40.0
    if "fifa world cup" in s:
        return 60.0
    continental = ("uefa euro", "copa américa", "copa america",
                   "african cup", "africa cup", "afc asian cup", "gold cup",
                   "concacaf championship", "confederations cup")
    if any(c in s for c in continental):
        return 50.0
    return 40.0


def _replayed_history(team, data_dir):
    cache = Path(data_dir) / "elo" / "replayed_elo.json"
    if not cache.exists():
        _replay_all(data_dir, cache)
    table = json.loads(cache.read_text())
    if team not in table:
        raise ValueError(f"no international results for {team}")
    return [(dt.date.fromisoformat(d), r) for d, r in table[team]]


def _replay_all(data_dir, cache):
    results = Path(data_dir) / "international_results.csv"
    if not results.exists():
        _fetch(RESULTS_URL, results, timeout=120)
    ratings, timelines = {}, {}
    with open(results) as fh:
        for row in csv.DictReader(fh):
            if row["home_score"] in ("", "NA"):
                continue
            h, a = row["home_team"], row["away_team"]
            gh, ga = int(row["home_score"]), int(row["away_score"])
            rh, ra = ratings.get(h, 1500.0), ratings.get(a, 1500.0)
            adv = 0.0 if row["neutral"] == "TRUE" else 100.0
            we = 1.0 / (10.0 ** (-(rh + adv - ra) / 400.0) + 1.0)
            w = 1.0 if gh > ga else (0.5 if gh == ga else 0.0)
            margin = abs(gh - ga)
            g = 1.0 if margin <= 1 else (1.5 if margin == 2 else (11.0 + margin) / 8.0)
            k = _k_factor(row["tournament"])
            delta = k * g * (w - we)
            ratings[h], ratings[a] = rh + delta, ra - delta
            for team, r in ((h, ratings[h]), (a, ratings[a])):
                timelines.setdefault(team, []).append((row["date"], round(r, 1)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(timelines))
