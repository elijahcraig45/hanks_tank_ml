"""College football ingestion from ESPN's public API.

Chosen over CollegeFootballData because it needs no API key, and over per-date
scoreboard calls because the week-indexed endpoint returns a whole slate at once:
roughly 16 calls per season per division rather than ~150.

FBS (groups=80) and FCS (groups=81) are fetched separately and tagged with a
`division` column. They land in the same table with the same schema — the split that
matters is at model training, not storage.
"""

from __future__ import annotations

import json
import logging
import subprocess
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode

import pandas as pd
import requests

from cfb_config import CTX, DIVISION_GROUPS, ESPN_BASE, FIRST_SEASON, RAW_CACHE

logger = logging.getLogger(__name__)

# v2: adds the `cross_division` column. The v1 cache stored one row per game, which
# discards the both-feeds signal that flag is derived from, so it cannot be upgraded
# in place — a missing v2 file simply triggers a refetch.
GAMES_CACHE = RAW_CACHE / "cfb_games_v2.parquet"

REGULAR_SEASON, POSTSEASON = 2, 3

# How old the cache may be before the season in progress is refetched.
CACHE_MAX_AGE_HOURS = 3.0
MAX_REGULAR_WEEK = 16
MAX_POST_WEEK = 5


# Transport selection.
#
# Python's requests fails on this machine: it sits behind a Netskope / Home Depot
# TLS-inspecting proxy whose root ("The Home Depot Low Assurance Root PR CAv2")
# predates the Authority Key Identifier requirement, so OpenSSL 3 rejects it even when
# explicitly trusted. curl validates the same chain fine against the macOS trust store.
#
# Both paths verify certificates — this is a trust-store difference, not a bypass. The
# probe runs once and the result is cached, because paying a 30s TLS timeout on every
# one of ~400 requests turns a 2-minute backfill into a 45-minute one. In Cloud
# Functions there is no interception, so the probe passes and requests is used.
_USE_CURL: bool | None = None


def _probe_transport() -> bool:
    global _USE_CURL
    if _USE_CURL is None:
        try:
            requests.get(f"{ESPN_BASE}/scoreboard", params={"limit": 1}, timeout=15)
            _USE_CURL = False
        except requests.exceptions.SSLError:
            logger.info("TLS interception detected — using curl transport")
            _USE_CURL = True
        except Exception:
            _USE_CURL = False
    return _USE_CURL


def _get_json(url: str, params: dict) -> dict:
    """Fetch JSON, verifying TLS via whichever transport trusts this network."""
    if not _probe_transport():
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        return r.json()

    out = subprocess.run(
        ["curl", "-sS", "--fail", "--max-time", "30", f"{url}?{urlencode(params)}"],
        capture_output=True, text=True, check=True,
    )
    return json.loads(out.stdout)


def _fetch_week(season: int, week: int, group: int, seasontype: int) -> list[dict]:
    params = {
        "dates": season, "seasontype": seasontype, "week": week,
        "groups": group, "limit": 400,
    }
    return _get_json(f"{ESPN_BASE}/scoreboard", params).get("events", [])


def tag_cross_division(df: pd.DataFrame) -> pd.DataFrame:
    """Flag FBS-vs-FCS games, then reduce to one row per game.

    A game's `division` is the feed it was fetched from, not a property of either
    team. ESPN lists a cross-division game in BOTH the FBS and FCS feeds and only
    ever lists a same-division game in one, so "appears under two divisions" is an
    exact test for cross-division — and it costs no extra requests.

    Must run before de-duplication: dropping the second sighting is what destroys
    the signal.
    """
    if df.empty:
        return df
    feeds = df.groupby("game_id")["division"].nunique()
    cross = set(feeds[feeds > 1].index)
    # Rows that come back from the parquet cache were already reduced to one sighting,
    # so the both-feeds test can no longer see them; keep the flag they were stored
    # with instead of recomputing it to 0 every time new games are appended.
    if "cross_division" in df.columns:
        known = pd.to_numeric(df["cross_division"], errors="coerce").fillna(0)
        cross |= set(df.loc[known > 0, "game_id"])
    out = df.drop_duplicates(subset=["game_id"], keep="first").copy()
    out["cross_division"] = out["game_id"].isin(cross).astype(int)
    return out


def resolve_team_divisions(games: pd.DataFrame) -> dict[str, str]:
    """Map each team to its OWN division.

    Naively reading `division` off a team's games is wrong: in a cross-division game
    both sides carry the feed's tag, so an FCS team that only ever played up gets
    recorded as FBS. (That is how Mississippi Valley State ended up tagged FBS for
    2026.)

    Only same-division games identify a team directly, so seed from those. Anyone left
    is a team whose entire schedule was cross-division; each of those games has exactly
    one FBS side and one FCS side, so a known opponent settles it. Iterate because one
    such team can be another's only evidence.
    """
    if games.empty:
        return {}

    OPPOSITE = {"fbs": "fcs", "fcs": "fbs"}
    div: dict[str, str] = {}

    same = games[games.get("cross_division", 0) == 0]
    for r in same.itertuples(index=False):
        div[r.home_team] = r.division
        div[r.away_team] = r.division

    crossed = games[games.get("cross_division", 0) == 1]
    for _ in range(3):
        settled = 0
        for r in crossed.itertuples(index=False):
            home, away = div.get(r.home_team), div.get(r.away_team)
            if home and not away:
                div[r.away_team] = OPPOSITE[home]
                settled += 1
            elif away and not home:
                div[r.home_team] = OPPOSITE[away]
                settled += 1
        if not settled:
            break

    return div


def _parse_event(ev: dict, season: int, week: int, division: str,
                 seasontype: int, require_completed: bool = True) -> dict | None:
    """Parse one ESPN event.

    With require_completed=False, scheduled-but-unplayed games are returned with null
    scores and home_won — that is what the weekly prediction path consumes.
    """
    try:
        comp = ev["competitions"][0]
        teams = comp["competitors"]
        home = next(t for t in teams if t["homeAway"] == "home")
        away = next(t for t in teams if t["homeAway"] == "away")

        # ESPN puts status on the event; some payloads repeat it on the competition.
        status = ev.get("status") or comp.get("status") or {}
        completed = bool(status.get("type", {}).get("completed"))

        if require_completed and not completed:
            return None

        if completed:
            hs, as_ = int(home.get("score")), int(away.get("score"))
            if hs == as_:
                return None  # overtime makes ties vanishingly rare, but guard anyway
            home_won = int(hs > as_)
            result = hs - as_
        else:
            hs = as_ = home_won = result = None

        return {
            "game_id": str(ev["id"]),
            "season": season,
            "week": week,
            "division": division,
            "is_postseason": int(seasontype == POSTSEASON),
            "game_date": pd.to_datetime(ev["date"]).tz_localize(None),
            "home_team": home["team"].get("abbreviation") or home["team"]["id"],
            "away_team": away["team"].get("abbreviation") or away["team"]["id"],
            "home_team_name": home["team"].get("displayName"),
            "away_team_name": away["team"].get("displayName"),
            "home_score": hs,
            "away_score": as_,
            "home_won": home_won,
            "result": result,
            "neutral_site": int(bool(comp.get("neutralSite"))),
            "conference_game": int(bool(comp.get("conferenceCompetition"))),
            "home_conference_id": (home["team"].get("conferenceId")),
            "away_conference_id": (away["team"].get("conferenceId")),
            "venue": comp.get("venue", {}).get("fullName"),
        }
    except Exception:
        return None


def fetch_history(first_season: int = FIRST_SEASON, last_season: int = 2025,
                  divisions: tuple[str, ...] = ("fbs", "fcs"),
                  refresh: bool = False, workers: int = 12) -> pd.DataFrame:
    """Fetch completed games for the given seasons and divisions, with a disk cache.

    Week fetches are independent, so they run concurrently — serially this is ~2s per
    call across ~400 calls, which is 15 minutes for no reason.
    """
    RAW_CACHE.mkdir(parents=True, exist_ok=True)

    cached = pd.read_parquet(GAMES_CACHE) if GAMES_CACHE.exists() and not refresh \
        else pd.DataFrame()

    # Build the work list, skipping season/division pairs already cached — except the
    # season in progress, whose cache goes stale as games are played. Skipping it on
    # "more than 100 rows" meant a warm cache never picked up another week. It is
    # refetched unless the cache file itself is fresh (so the ingest and the rankings
    # refresh in one invocation fetch it once, not twice).
    import time
    cache_fresh = GAMES_CACHE.exists() and (
        time.time() - GAMES_CACHE.stat().st_mtime < CACHE_MAX_AGE_HOURS * 3600
    )
    jobs = []
    for division in divisions:
        group = DIVISION_GROUPS[division]
        for season in range(first_season, last_season + 1):
            if not cached.empty:
                have = cached[(cached["season"] == season)
                              & (cached["division"] == division)]
                in_progress = season >= CTX.season
                if len(have) > 100 and (not in_progress or cache_fresh):
                    continue
            for seasontype, max_week in ((REGULAR_SEASON, MAX_REGULAR_WEEK),
                                         (POSTSEASON, MAX_POST_WEEK)):
                for week in range(1, max_week + 1):
                    jobs.append((season, week, group, seasontype, division))

    if not jobs:
        logger.info("cfb cache already covers %d-%d", first_season, last_season)
        return cached

    logger.info("fetching %d week-slates with %d workers", len(jobs), workers)
    _probe_transport()  # resolve transport once, before the pool fans out

    rows: list[dict] = []

    def _one(job):
        season, week, group, seasontype, division = job
        try:
            events = _fetch_week(season, week, group, seasontype)
        except Exception as exc:
            logger.warning("%s %d wk%d (type %d) failed: %s",
                           division, season, week, seasontype, exc)
            return []
        wk = week if seasontype == REGULAR_SEASON else MAX_REGULAR_WEEK + week
        out = [_parse_event(ev, season, wk, division, seasontype) for ev in events]
        return [o for o in out if o]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for got in pool.map(_one, jobs):
            rows.extend(got)

    fresh = pd.DataFrame(rows)
    if not cached.empty and not fresh.empty:
        # A refetched (season, division) replaces its cached rows outright, so a game
        # whose score was corrected upstream is not shadowed by the stale copy. Pairs
        # whose refetch came back empty (a failed request) keep what they had.
        refetched = set(zip(fresh["season"], fresh["division"]))
        stale = [
            (s, d) in refetched for s, d in zip(cached["season"], cached["division"])
        ]
        cached = cached[~pd.Series(stale, index=cached.index)]
    combined = pd.concat([cached, fresh], ignore_index=True) if not cached.empty else fresh
    if combined.empty:
        return combined

    # FBS-vs-FCS games appear in BOTH group feeds. Tag them from that fact before
    # de-duplicating, then keep the fbs-first sighting so the stored `division` is
    # stable.
    combined = tag_cross_division(combined)
    combined = combined.sort_values(["season", "week", "game_date"]).reset_index(drop=True)
    combined.to_parquet(GAMES_CACHE, index=False)
    logger.info("cfb games cached: %d rows, %d seasons",
                len(combined), combined["season"].nunique())
    return combined


def load_games() -> pd.DataFrame:
    if GAMES_CACHE.exists():
        return pd.read_parquet(GAMES_CACHE)
    return fetch_history()


def fetch_scheduled(season: int, week: int,
                    divisions: tuple[str, ...] = ("fbs", "fcs")) -> pd.DataFrame:
    """Scheduled games for one week, played or not.

    The prediction path needs the slate before it happens; fetch_history only keeps
    completed games because it feeds the training set.
    """
    rows = []
    for division in divisions:
        group = DIVISION_GROUPS[division]
        for seasontype, offset in ((REGULAR_SEASON, 0), (POSTSEASON, MAX_REGULAR_WEEK)):
            wk = week - offset
            if wk < 1 or (seasontype == REGULAR_SEASON and week > MAX_REGULAR_WEEK):
                continue
            try:
                events = _fetch_week(season, wk, group, seasontype)
            except Exception as exc:
                logger.warning("%s %d wk%d failed: %s", division, season, week, exc)
                continue
            for ev in events:
                parsed = _parse_event(ev, season, week, division, seasontype,
                                      require_completed=False)
                if parsed:
                    rows.append(parsed)

    df = pd.DataFrame(rows)
    if not df.empty:
        # A playoff game whose teams are not set yet: ESPN lists the side as "TBD".
        # Every consumer would treat it as a real game (the predict path published
        # "Georgia 94% over TBD" for the 2026 quarterfinals); the next weekly run picks
        # it up once both teams are known.
        tbd = pd.Series(False, index=df.index)
        for side in ("home", "away"):
            tbd |= df[f"{side}_team"].astype(str).eq("TBD")
            tbd |= df[f"{side}_team_name"].astype(str).str.contains("TBD", na=False)
        df = df[~tbd].reset_index(drop=True)
    if not df.empty:
        # See fetch_history: both feeds carry a cross-division game, which is what
        # identifies it.
        df = tag_cross_division(df)
    logger.info("scheduled %d %d wk%d: %d games", season, season, week, len(df))
    return df
