import json
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from stockbee.prediction_markets.binary_arb import (
    NO_FEES,
    BookLevel,
    BookSnapshot,
    FeeModel,
    PairSnapshot,
    analyze_pair,
    find_episodes,
)
from stockbee.prediction_markets.collect import _append, load_results, poll_records
from stockbee.prediction_markets.polymarket_api import BinaryMarket, parse_book

T0 = datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc)


def _book(token: str, asks: list[tuple[float, float]], min_size: float = 5) -> BookSnapshot:
    return BookSnapshot(
        token_id=token,
        asks=tuple(BookLevel(p, s) for p, s in asks),
        tick_size=0.01,
        min_order_size=min_size,
        server_ts_ms=0,
    )


def _pair(yes, no, fee=NO_FEES, at=T0, market="m1") -> PairSnapshot:
    return PairSnapshot(market, "slug", at, _book("y", yes), _book("n", no), fee)


def test_ladder_walk_stops_where_matched_levels_cost_a_dollar():
    pair = _pair(yes=[(0.40, 100), (0.45, 200)], no=[(0.55, 50), (0.58, 300)])

    r = analyze_pair(pair)

    assert r.best_ask_sum == pytest.approx(0.95)
    assert r.gross_shares == pytest.approx(100)
    assert r.gross_edge_usd == pytest.approx(50 * 0.05 + 50 * 0.02)


def test_taker_fee_turns_a_99_cent_pair_into_no_trade():
    yes, no = [(0.50, 1000)], [(0.49, 1000)]

    without_fees = analyze_pair(_pair(yes, no))
    with_fees = analyze_pair(_pair(yes, no, fee=FeeModel(rate=0.05)))

    assert without_fees.net_edge_usd == pytest.approx(10.0)
    assert with_fees.gross_edge_usd == pytest.approx(10.0)
    assert with_fees.net_shares == 0
    assert with_fees.net_edge_usd == 0


def test_episodes_split_on_a_flat_poll_and_on_a_missed_poll():
    arb = ([(0.45, 100)], [(0.50, 100)])
    flat = ([(0.50, 100)], [(0.50, 100)])
    polls = [(0, arb), (1, arb), (2, flat), (3, arb), (10, arb)]
    results = [analyze_pair(_pair(*books, at=T0 + timedelta(seconds=s))) for s, books in polls]

    episodes = find_episodes(results, max_gap_s=5)

    assert [(e.start - T0).total_seconds() for e in episodes] == [0, 3, 10]
    assert [e.duration_s for e in episodes] == [1, 0, 0]


@pytest.mark.parametrize("bad", [
    {"asset_id": "1", "asks": [{"price": "0.5", "size": "10"}], "min_order_size": "5", "timestamp": "1"},
    {"asset_id": "1", "asks": [{"price": "abc", "size": "10"}], "tick_size": "0.01",
     "min_order_size": "5", "timestamp": "1"},
    {"asset_id": "1", "asks": [{"price": "1.5", "size": "10"}], "tick_size": "0.01",
     "min_order_size": "5", "timestamp": "1"},
])
def test_parser_rejects_malformed_book(bad):
    with pytest.raises(ValueError):
        parse_book(bad)


def _raw_book(token: str, asks_worst_first: list[tuple[str, str]]) -> dict:
    return {
        "market": "0xc", "asset_id": token, "timestamp": "1796111512850", "hash": "h",
        "bids": [{"price": "0.01", "size": "1"}],
        "asks": [{"price": p, "size": s} for p, s in asks_worst_first],
        "min_order_size": "5", "tick_size": "0.01", "neg_risk": False, "last_trade_price": "0.5",
    }


def test_collected_lines_round_trip_through_the_report(tmp_path):
    market = BinaryMarket("0xc", "btc-updown-5m-1", "q", "2026-12-01T08:05:00Z",
                          ("Up", "Down"), ("tok-up", "tok-down"), FeeModel(rate=0.0), 0.0)
    response = [
        _raw_book("tok-down", [("0.90", "10"), ("0.60", "10"), ("0.50", "10")]),
        _raw_book("tok-up", [("0.80", "10"), ("0.45", "10")]),
    ]
    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps(response).encode()
    mock_resp.__enter__ = lambda s: s
    mock_resp.__exit__ = MagicMock(return_value=False)

    with patch("stockbee.prediction_markets.polymarket_api.urlopen", return_value=mock_resp):
        records = poll_records([market], levels=2)
    _append(tmp_path, records)
    _append(tmp_path, records)
    with next(tmp_path.glob("*.jsonl")).open("a") as f:
        f.write('{"polled_at": "2026-12-01T08:00')

    results, skipped = load_results(tmp_path.glob("*.jsonl"))

    assert skipped == 1
    assert len(results) == 1
    assert results[0].best_ask_sum == pytest.approx(0.95)
    assert results[0].gross_edge_usd == pytest.approx(10 * 0.05)


def _gamma_event(augmented=False, placeholder_active=True):
    def market(i, active=True):
        return {
            "conditionId": f"c{i}", "slug": f"o{i}", "groupItemTitle": f"o{i}", "active": active,
            "closed": False, "archived": False, "negRisk": True, "enableOrderBook": True,
            "acceptingOrders": True, "outcomes": '["Yes", "No"]', "clobTokenIds": f'["y{i}", "n{i}"]',
        }
    return {
        "id": "e1", "slug": "s", "negRisk": True, "enableNegRisk": True, "negRiskAugmented": augmented,
        "markets": [market(0), market(1), market(2), market(3, active=placeholder_active)],
    }


def test_only_a_complete_tradeable_non_augmented_neg_risk_event_counts_as_exhaustive():
    from stockbee.prediction_markets.polymarket_api import parse_event

    assert parse_event(_gamma_event()).exhaustive
    augmented = parse_event(_gamma_event(augmented=True))
    with_placeholder = parse_event(_gamma_event(placeholder_active=False))

    assert not augmented.exhaustive and len(augmented.markets) == 4
    assert not with_placeholder.exhaustive and len(with_placeholder.markets) == 3
