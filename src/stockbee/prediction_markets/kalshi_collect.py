"""Kalshi read-only collector: history backfill and live order book snapshots.

Backfill writes, per series, under ``<out>/<series>/``:
  markets.jsonl            every market closing on or after --since
  candles/<ticker>.jsonl   1, 60 or 1440 minute bars
  trades/<ticker>.jsonl    every fill
A settled market whose files exist is skipped, so a cut-off run resumes where
it stopped. Open markets are fetched again each run.

Kalshi keeps no order book history. ``books`` records it from now on.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from stockbee.prediction_markets import kalshi_api as api

logger = logging.getLogger(__name__)

SETTLED_STATUSES = frozenset({"settled", "finalized", "determined"})
MIN_BOOK_INTERVAL_S = 1.0


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    tmp.replace(path)


def backfill_series(
    series: str,
    since: datetime,
    out_dir: Path,
    interval_min: int = 60,
    now: datetime | None = None,
) -> dict[str, int]:
    now = now or datetime.now(timezone.utc)
    cutoff = api.get_cutoff()
    markets = api.series_markets(series, min_close=since)
    root = out_dir / series
    _write_jsonl(root / "markets.jsonl", markets)
    counts = {"markets": len(markets), "skipped": 0, "candles": 0, "trades": 0}
    for i, m in enumerate(markets, 1):
        ticker = m["ticker"]
        candle_path = root / "candles" / f"{ticker}.jsonl"
        trade_path = root / "trades" / f"{ticker}.jsonl"
        settled = m.get("status") in SETTLED_STATUSES
        if settled and candle_path.exists() and trade_path.exists():
            counts["skipped"] += 1
            continue
        start = api.parse_ts(m["open_time"])
        end = min(api.parse_ts(m["close_time"]) + timedelta(hours=1), now)
        if end <= start:
            continue
        archived = m["source"] == "historical"
        candles = api.candlesticks(series, ticker, start, end, interval_min, archived)
        fills = api.trades(ticker, start, end, cutoff)
        _write_jsonl(candle_path, candles)
        _write_jsonl(trade_path, fills)
        counts["candles"] += len(candles)
        counts["trades"] += len(fills)
        if i % 25 == 0:
            logger.info("%s: %d/%d markets", series, i, len(markets))
    return counts


def poll_books(tickers: list[str], levels: int) -> list[dict[str, Any]]:
    started = time.monotonic()
    books = api.orderbooks(tickers)
    latency_ms = round((time.monotonic() - started) * 1000)
    polled_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    records = []
    for b in books:
        book = b.get("orderbook") or {}
        records.append({
            "polled_at": polled_at,
            "latency_ms": latency_ms,
            "ticker": b.get("ticker"),
            "yes": (book.get("yes") or [])[-levels:],
            "no": (book.get("no") or [])[-levels:],
        })
    return records


def collect_books(
    series: list[str],
    interval_s: float,
    duration_min: float,
    out_dir: Path,
    refresh_s: float = 300.0,
    levels: int = 25,
) -> int:
    interval_s = max(interval_s, MIN_BOOK_INTERVAL_S)
    out_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + duration_min * 60
    tickers: list[str] = []
    next_refresh = 0.0
    written = 0
    while (tick := time.monotonic()) < deadline:
        try:
            if tick >= next_refresh:
                tickers = [m["ticker"] for s in series for m in api.open_markets(s)]
                next_refresh = tick + refresh_s
                logger.info("tracking %d open markets in %s", len(tickers), ",".join(series))
            records = poll_books(tickers, levels)
            if records:
                path = out_dir / f"{records[0]['polled_at'][:10]}.jsonl"
                with path.open("a", encoding="utf-8") as f:
                    f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
                written += len(records)
        except (OSError, ValueError) as exc:
            logger.warning("poll failed: %s: %s", type(exc).__name__, exc)
        time.sleep(max(0.0, interval_s - (time.monotonic() - tick)))
    logger.info("wrote %d book records to %s", written, out_dir)
    return written


def _date(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(prog="kalshi_collect", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("backfill", help="markets, candles and trades for whole series")
    b.add_argument("--series", nargs="+", required=True, help="series tickers, e.g. KXHIGHNY KXFED")
    b.add_argument("--since", type=_date, required=True, help="UTC date, markets closing on or after it")
    b.add_argument("--interval", type=int, default=60, choices=api.CANDLE_INTERVALS_MIN, help="candle minutes")
    b.add_argument("--out", type=Path, default=Path("data/raw/kalshi"))

    k = sub.add_parser("books", help="poll current order books of open markets")
    k.add_argument("--series", nargs="+", required=True)
    k.add_argument("--interval", type=float, default=5.0, help=f"seconds, at least {MIN_BOOK_INTERVAL_S}")
    k.add_argument("--duration", type=float, default=20.0, help="minutes")
    k.add_argument("--refresh", type=float, default=300.0, help="seconds between market re-listing")
    k.add_argument("--levels", type=int, default=25, help="best levels kept per side")
    k.add_argument("--out", type=Path, default=Path("data/raw/kalshi_books"))

    args = p.parse_args(argv)
    if args.cmd == "backfill":
        for s in args.series:
            logger.info("%s: %s", s, backfill_series(s, args.since, args.out, args.interval))
    else:
        collect_books(args.series, args.interval, args.duration, args.out, args.refresh, args.levels)


if __name__ == "__main__":
    main()
