from datetime import datetime, timezone
from unittest.mock import patch

from stockbee.prediction_markets import polymarket_api as api
from stockbee.prediction_markets import polymarket_collect as collect


def _ts(y, m, d):
    return datetime(y, m, d, tzinfo=timezone.utc)


def _raw_market(cid, closed):
    return {
        "conditionId": cid, "question": cid, "slug": cid, "closed": closed,
        "clobTokenIds": f'["{cid}-yes", "{cid}-no"]', "outcomes": '["Yes", "No"]',
        "startDate": "2026-11-01T00:00:00Z", "closedTime": "2026-11-02 00:00:00+00",
        "outcomePrices": '["1", "0"]',
    }


def test_gamma_timestamps_in_both_formats_parse_to_utc():
    assert api._parse_gamma_ts("2024-11-06 15:17:41+00") == datetime(2024, 11, 6, 15, 17, 41, tzinfo=timezone.utc)
    assert api._parse_gamma_ts("2025-07-31T19:47:24.365335Z").tzinfo is not None


def test_price_history_stays_under_the_15_day_window_cap():
    spans = []

    def fake_get(url, params):
        spans.append(params["endTs"] - params["startTs"])
        return {"history": [{"t": params["startTs"], "p": 0.5}]}

    with patch.object(api, "get", side_effect=fake_get):
        points = api.price_history("tok", _ts(2026, 9, 1), _ts(2026, 11, 1), 1)

    assert max(spans) <= 15 * 86400
    assert sum(spans) == (_ts(2026, 11, 1) - _ts(2026, 9, 1)).total_seconds()
    assert [p["t"] for p in points] == sorted(p["t"] for p in points)


def test_trades_repeat_the_condition_on_every_page_and_come_back_oldest_first():
    pages = iter([
        {"data": [{"timestamp": 3, "bio": "x"}, {"timestamp": 2}], "pagination": {"next_cursor": "c1"}},
        {"data": [{"timestamp": 1}], "pagination": {"next_cursor": None}},
    ])
    sent = []

    def fake_get(url, params):
        sent.append(params)
        return next(pages)

    with patch.object(api, "get", side_effect=fake_get):
        rows = api.trades("0xabc")

    assert all(p["condition"] == "0xabc" for p in sent)
    assert sent[1]["cursor"] == "c1"
    assert [r["timestamp"] for r in rows] == [1, 2, 3]
    assert "bio" not in rows[0]


def test_backfill_skips_closed_markets_on_disk_and_refetches_open_ones(tmp_path):
    event = {"slug": "ev", "markets": [_raw_market("DONE", True), _raw_market("OPEN", False)]}
    for cid in ("DONE", "OPEN"):
        (tmp_path / "ev" / "trades").mkdir(parents=True, exist_ok=True)
        (tmp_path / "ev" / "trades" / f"{cid}.jsonl").write_text("")
        (tmp_path / "ev" / "prices").mkdir(parents=True, exist_ok=True)
        for side in ("yes", "no"):
            (tmp_path / "ev" / "prices" / f"{cid}-{side}.jsonl").write_text("")
    fetched = []

    with (
        patch.object(api, "price_history", return_value=[{"t": 1, "p": 0.5}]),
        patch.object(api, "trades", side_effect=lambda cid: fetched.append(cid) or []),
    ):
        counts = collect.backfill_event(event, tmp_path, now=_ts(2026, 12, 1))

    assert fetched == ["OPEN"]
    assert counts["skipped"] == 1
    assert (tmp_path / "ev" / "prices" / "OPEN-yes.jsonl").read_text().strip() == '{"t":1,"p":0.5}'
