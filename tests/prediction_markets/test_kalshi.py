from datetime import datetime, timezone
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from stockbee.prediction_markets import kalshi_api as api
from stockbee.prediction_markets import kalshi_collect as collect

CUT = api.Cutoff(
    markets_settled=datetime(2026, 10, 6, tzinfo=timezone.utc),
    trades_created=datetime(2026, 10, 6, tzinfo=timezone.utc),
)


def _ts(y, m, d):
    return datetime(y, m, d, tzinfo=timezone.utc)


def test_live_and_archived_candles_share_field_names():
    live = {"end_period_ts": 1, "volume_fp": "3.00", "yes_bid": {"close_dollars": "0.4000"}}
    archived = {"end_period_ts": 1, "volume": "3.00", "yes_bid": {"close": "0.4000"}}

    assert api.normalize(live) == api.normalize(archived)


def test_trades_spanning_the_cutoff_read_both_sources_once_each():
    calls = []

    def fake_get(path, params):
        calls.append((path, params["min_ts"], params["max_ts"]))
        dup = {"trade_id": "t-edge", "created_time": "2026-10-06T00:00:00Z", "count_fp": "1.00"}
        own = {"trade_id": path, "created_time": "2026-10-01T00:00:00Z", "count_fp": "2.00"}
        return {"trades": [own, dup], "cursor": ""}

    with patch.object(api, "get", side_effect=fake_get):
        fills = api.trades("T", _ts(2026, 10, 1), _ts(2026, 10, 10), CUT)

    cut = int(CUT.trades_created.timestamp())
    assert [c[0] for c in calls] == ["/historical/trades", "/markets/trades"]
    assert calls[0][2] == cut and calls[1][1] == cut
    assert sorted(f["trade_id"] for f in fills) == ["/historical/trades", "/markets/trades", "t-edge"]
    assert all("count" in f for f in fills)


def test_one_minute_candles_split_into_requests_of_5000_bars():
    spans = []

    def fake_get(path, params):
        spans.append((params["end_ts"] - params["start_ts"]) // 60)
        return {"candlesticks": []}

    with patch.object(api, "get", side_effect=fake_get):
        api.candlesticks("S", "T", _ts(2026, 10, 1), _ts(2026, 10, 15), 1, archived=False)

    assert max(spans) <= api.MAX_CANDLES_PER_REQUEST
    assert sum(spans) == 14 * 24 * 60


def test_orderbook_tickers_go_as_repeated_params_100_at_a_time():
    urls = []

    def fake_urlopen(req, timeout):
        urls.append(req.full_url)
        raise TimeoutError

    tickers = [f"T{i}" for i in range(150)]
    with patch.object(api, "urlopen", side_effect=fake_urlopen), patch.object(api, "_RETRY_DELAYS_S", ()):
        try:
            api.orderbooks(tickers)
        except TimeoutError:
            pass

    assert parse_qs(urlparse(urls[0]).query)["tickers"] == tickers[:100]


def test_backfill_skips_settled_markets_on_disk_and_refetches_open_ones(tmp_path):
    markets = [
        {"ticker": "DONE", "status": "finalized", "source": "live",
         "open_time": "2026-11-01T00:00:00Z", "close_time": "2026-11-02T00:00:00Z"},
        {"ticker": "OPEN", "status": "active", "source": "live",
         "open_time": "2026-11-01T00:00:00Z", "close_time": "2026-11-02T00:00:00Z"},
    ]
    for kind in ("candles", "trades"):
        for t in ("DONE", "OPEN"):
            (tmp_path / "S" / kind).mkdir(parents=True, exist_ok=True)
            (tmp_path / "S" / kind / f"{t}.jsonl").write_text("")
    fetched = []

    with (
        patch.object(api, "get_cutoff", return_value=CUT),
        patch.object(api, "series_markets", return_value=markets),
        patch.object(api, "candlesticks", side_effect=lambda s, t, *a: fetched.append(t) or [{"end_period_ts": 1}]),
        patch.object(api, "trades", return_value=[]),
    ):
        counts = collect.backfill_series("S", _ts(2026, 11, 1), tmp_path, now=_ts(2026, 12, 1))

    assert fetched == ["OPEN"]
    assert counts["skipped"] == 1
    assert (tmp_path / "S" / "candles" / "OPEN.jsonl").read_text().strip() == '{"end_period_ts":1}'
