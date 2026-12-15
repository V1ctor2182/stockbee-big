from datetime import date

import pandas as pd

from stockbee.sports import nba_stats


def test_season_str():
    assert nba_stats.season_str(1999) == "1999-00"
    assert nba_stats.season_str(2025) == "2025-26"


def test_current_season_turns_over_in_october():
    assert nba_stats.current_season_start(date(2026, 9, 30)) == 2025
    assert nba_stats.current_season_start(date(2026, 10, 1)) == 2026


def test_backfill_skips_finished_seasons_and_refreshes_current(tmp_path):
    calls = []

    def fake(kind, season, season_type):
        calls.append((kind, season, season_type))
        return pd.DataFrame({"PLAYER_ID": [1], "PTS": [30]})

    today = date(2026, 12, 15)
    first = nba_stats.backfill(tmp_path, 2024, fetch=fake, today=today, pause_s=0)
    assert first["fetched"] == 2 * 3 * 3  # seasons 2024-25..2026-27 x kinds x types
    calls.clear()
    second = nba_stats.backfill(tmp_path, 2024, fetch=fake, today=today, pause_s=0)
    assert second["skipped"] == 2 * 3 * 2
    assert {c[1] for c in calls} == {"2026-27"}
    assert pd.read_csv(tmp_path / "totals" / "2025-26_regular.csv.gz")["PTS"].tolist() == [30]


def test_dash_kinds_start_in_1996(tmp_path):
    seen = []
    nba_stats.backfill(tmp_path, 1995, fetch=lambda k, s, t: seen.append((k, s)) or pd.DataFrame(),
                       today=date(1997, 1, 1), pause_s=0)
    assert ("per_game", "1995-96") not in seen
    assert ("gamelogs", "1995-96") in seen
    assert ("per_game", "1996-97") in seen
