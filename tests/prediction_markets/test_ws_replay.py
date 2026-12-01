import gzip
import json

from stockbee.prediction_markets.ws_replay import Replay, iter_records

YES, NO = "tok-yes", "tok-no"
MARKETS = {"t": 0.0, "kind": "markets", "markets": [{
    "market_id": "m1", "slug": "btc-updown-5m-1", "question": "q", "end_date": "",
    "outcomes": ["Up", "Down"], "token_ids": [YES, NO],
    "fee_rate": 0.0, "fee_exponent": 1.0, "volume_24h": 0.0,
}]}


def _book(token, ts, asks):
    msg = {"event_type": "book", "market": "m1", "asset_id": token, "timestamp": str(ts),
           "bids": [], "asks": [{"price": str(p), "size": str(s)} for p, s in asks]}
    return {"t": ts / 1000, "kind": "ws", "msg": msg}


def _change(ts, *items):
    return {"t": ts / 1000, "kind": "ws", "msg": {
        "event_type": "price_change", "market": "m1", "timestamp": str(ts),
        "price_changes": [{"asset_id": t, "price": str(p), "size": str(s), "side": "SELL", "hash": "h"}
                          for t, p, s in items],
    }}


def _run(*records):
    r = Replay()
    for rec in (MARKETS, *records):
        r.feed(rec)
    return r.finish()


def test_size_zero_removes_a_level_and_a_book_replaces_the_ladder():
    r = Replay()
    for rec in (MARKETS, _book(YES, 1000, [(0.45, 10), (0.40, 10)]), _change(1100, (YES, 0.40, 0))):
        r.feed(rec)
    assert r.books[YES].best == 0.45

    r.feed(_book(YES, 1200, [(0.60, 7)]))

    assert r.books[YES].levels == {0.60: 7.0}


def test_episode_lasts_from_first_edge_event_to_first_no_edge_event():
    pairs = _run(
        _book(YES, 1000, [(0.40, 100)]),
        _book(NO, 1000, [(0.50, 100)]),
        _change(1100, (YES, 0.39, 50)),
        _change(1500, (NO, 0.50, 0), (NO, 0.65, 100)),
        _change(1600, (YES, 0.30, 0)),
    )

    net = [e for e in pairs[0].episodes if e.kind == "net"]
    assert [(e.start_ms, e.end_ms, e.censored) for e in net] == [(1000, 1500, False)]


def test_two_book_lines_sharing_a_timestamp_are_one_state_not_a_phantom_arb():
    pairs = _run(
        _book(YES, 500, [(0.50, 100)]),
        _book(NO, 500, [(0.52, 100)]),
        _book(YES, 1000, [(0.40, 100)]),
        _book(NO, 1000, [(0.62, 100)]),
        _change(1200, (YES, 0.45, 5)),
    )

    assert pairs[0].episodes == []


def test_truncated_final_gzip_member_ends_that_file_and_later_files_still_read(tmp_path):
    lines = b"".join(json.dumps({"kind": "x", "i": i}).encode() + b"\n" for i in range(2000))
    whole = gzip.compress(lines)
    (tmp_path / "a.jsonl.gz").write_bytes(whole[: len(whole) // 2])
    (tmp_path / "b.jsonl.gz").write_bytes(gzip.compress(b'{"kind": "after"}\n'))

    records = list(iter_records(sorted(tmp_path.glob("*.jsonl.gz"))))

    assert records[-1] == {"kind": "after"}
    assert [r["i"] for r in records[:-1]] == list(range(len(records) - 1))
