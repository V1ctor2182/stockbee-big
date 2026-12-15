"""NBA player stats from stats.nba.com (via nba_api), saved as one gzipped CSV per season.

  <out>/gamelogs/<season>_<type>.csv.gz   every player's box score in every game
  <out>/per_game/<season>_<type>.csv.gz   each player's season averages
  <out>/totals/<season>_<type>.csv.gz     each player's season totals (sum them for career totals)

Past seasons never change, so a file that exists is skipped. The current season is fetched
again on every run. stats.nba.com throttles hard, so calls are spaced out and retried.
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import date
from pathlib import Path
from typing import Callable

import pandas as pd

logger = logging.getLogger(__name__)

SEASON_TYPES = ("Regular Season", "Playoffs")
KINDS = ("gamelogs", "per_game", "totals")
FIRST_DASH_SEASON = 1996  # season averages and totals start in 1996-97
PAUSE_S = 2.0

Fetcher = Callable[[str, str, str], pd.DataFrame]


def season_str(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def current_season_start(today: date | None = None) -> int:
    today = today or date.today()
    return today.year if today.month >= 10 else today.year - 1


def fetch_nba(kind: str, season: str, season_type: str) -> pd.DataFrame:
    from nba_api.stats.endpoints import leaguedashplayerstats, leaguegamelog

    if kind == "gamelogs":
        ep = leaguegamelog.LeagueGameLog(
            season=season, season_type_all_star=season_type,
            player_or_team_abbreviation="P", timeout=60)
    else:
        ep = leaguedashplayerstats.LeagueDashPlayerStats(
            season=season, season_type_all_star=season_type,
            per_mode_detailed="PerGame" if kind == "per_game" else "Totals", timeout=60)
    return ep.get_data_frames()[0]


def _fetch_with_retry(fetch: Fetcher, kind: str, season: str, season_type: str,
                      tries: int = 4) -> pd.DataFrame:
    for attempt in range(1, tries + 1):
        try:
            return fetch(kind, season, season_type)
        except Exception as exc:  # nba_api raises plain requests/JSON errors
            if attempt == tries:
                raise
            wait = PAUSE_S * 5 * attempt
            logger.warning("%s %s %s failed (%s), retry in %ss", kind, season, season_type, exc, wait)
            time.sleep(wait)
    raise AssertionError("unreachable")


def backfill(out: Path, since: int, kinds: tuple[str, ...] = KINDS,
             fetch: Fetcher = fetch_nba, today: date | None = None,
             pause_s: float = PAUSE_S) -> dict[str, int]:
    current = current_season_start(today)
    counts = {"fetched": 0, "skipped": 0, "empty": 0, "rows": 0}
    for year in range(since, current + 1):
        season = season_str(year)
        for kind in kinds:
            if kind != "gamelogs" and year < FIRST_DASH_SEASON:
                continue
            for season_type in SEASON_TYPES:
                path = out / kind / f"{season}_{season_type.split()[0].lower()}.csv.gz"
                if path.exists() and year < current:
                    counts["skipped"] += 1
                    continue
                df = _fetch_with_retry(fetch, kind, season, season_type)
                time.sleep(pause_s)
                if df.empty:
                    counts["empty"] += 1
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                df.to_csv(tmp, index=False, compression="gzip")
                tmp.replace(path)
                counts["fetched"] += 1
                counts["rows"] += len(df)
                logger.info("%s %s %s: %d rows", kind, season, season_type, len(df))
    return counts


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--since", type=int, default=FIRST_DASH_SEASON,
                   help="first season's start year; game logs go back to 1946")
    p.add_argument("--current-only", action="store_true", help="only refresh the current season")
    p.add_argument("--out", type=Path, default=Path("data/raw/nba_stats"))
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    since = current_season_start() if a.current_only else a.since
    print(backfill(a.out, since))


if __name__ == "__main__":
    main()
