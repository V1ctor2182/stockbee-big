"""Read-only Kalshi HTTP boundary. Public market data only: no keys, no orders.

Endpoints used, all unauthenticated (checked live 2026-12-06):

- ``GET /markets`` and ``GET /historical/markets``: market metadata.
- ``GET /markets/orderbooks?tickers=a&tickers=b``: current books, at most 100
  tickers, each its own parameter (a comma list fails past ~2 tickers).
  Books hold bids only, ``yes_dollars`` and ``no_dollars``, best price last.
  A YES ask at p is a NO bid at 1 - p.
- ``GET /markets/trades`` and ``GET /historical/trades``: fills, cursor paged.
- ``GET /series/{s}/markets/{t}/candlesticks`` and
  ``GET /historical/markets/{t}/candlesticks``: 1, 60 or 1440 minute bars,
  at most 5,000 bars per request.
- ``GET /historical/cutoff``: data older than these timestamps leaves the
  live endpoints, see https://docs.kalshi.com/getting_started/historical_data.md.

Live responses suffix prices with ``_dollars`` and counts with ``_fp``;
historical candles carry the same fields without suffixes. ``normalize``
strips both so the two sources share one shape. Unauthenticated limits are
not published (https://docs.kalshi.com/getting_started/rate_limits.md says to
back off on 429), so requests here are spaced ``MIN_REQUEST_GAP_S`` apart.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

API_BASE = "https://api.elections.kalshi.com/trade-api/v2"
MIN_REQUEST_GAP_S = 0.1
PAGE_LIMIT = 1000
BOOKS_BATCH = 100
MAX_CANDLES_PER_REQUEST = 5000
CANDLE_INTERVALS_MIN = (1, 60, 1440)
_HEADERS = {"Accept": "application/json", "User-Agent": "StockBEE/1.0"}
_RETRY_DELAYS_S = (0.5, 1.0, 2.0, 4.0, 8.0)
_last_request_at = 0.0


def get(path: str, params: dict[str, Any] | None = None) -> Any:
    global _last_request_at
    query = urlencode({k: v for k, v in (params or {}).items() if v is not None}, doseq=True)
    req = Request(f"{API_BASE}{path}" + (f"?{query}" if query else ""), headers=_HEADERS)
    for attempt, delay in enumerate((*_RETRY_DELAYS_S, None)):
        time.sleep(max(0.0, _last_request_at + MIN_REQUEST_GAP_S - time.monotonic()))
        _last_request_at = time.monotonic()
        try:
            with urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode())
        except HTTPError as exc:
            if not (exc.code == 429 or exc.code >= 500) or delay is None:
                raise
        except (URLError, TimeoutError, json.JSONDecodeError):
            if delay is None:
                raise
        logger.warning("Kalshi retry %d on %s", attempt + 1, path)
        time.sleep(delay)


def paginate(path: str, key: str, params: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
    params = {"limit": PAGE_LIMIT, **(params or {})}
    while True:
        page = get(path, params)
        yield from page.get(key) or []
        cursor = page.get("cursor")
        if not cursor:
            return
        params = {**params, "cursor": cursor}


def normalize(value: Any) -> Any:
    if isinstance(value, dict):
        return {_bare(k): normalize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize(v) for v in value]
    return value


def _bare(key: str) -> str:
    for suffix in ("_dollars", "_fp"):
        if key.endswith(suffix):
            return key[: -len(suffix)]
    return key


@dataclass(frozen=True)
class Cutoff:
    markets_settled: datetime
    trades_created: datetime


def get_cutoff() -> Cutoff:
    raw = get("/historical/cutoff")
    return Cutoff(
        markets_settled=parse_ts(raw["market_settled_ts"]),
        trades_created=parse_ts(raw["trades_created_ts"]),
    )


def parse_ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def series_markets(series: str, min_close: datetime | None = None) -> list[dict[str, Any]]:
    """Every market of a series, live and archived, newest data wins on overlap."""
    since = int(min_close.timestamp()) if min_close else None
    found: dict[str, dict[str, Any]] = {}
    for m in paginate("/historical/markets", "markets", {"series_ticker": series}):
        if since is None or parse_ts(m["close_time"]).timestamp() >= since:
            found[m["ticker"]] = normalize(m) | {"source": "historical"}
    for m in paginate("/markets", "markets", {"series_ticker": series, "min_close_ts": since}):
        found[m["ticker"]] = normalize(m) | {"source": "live"}
    return sorted(found.values(), key=lambda m: (m["close_time"], m["ticker"]))


def open_markets(series: str) -> list[dict[str, Any]]:
    return [normalize(m) for m in paginate("/markets", "markets", {"series_ticker": series, "status": "open"})]


def orderbooks(tickers: list[str]) -> list[dict[str, Any]]:
    books = []
    for i in range(0, len(tickers), BOOKS_BATCH):
        page = get("/markets/orderbooks", {"tickers": tickers[i : i + BOOKS_BATCH]})
        books.extend(normalize(b) for b in page.get("orderbooks") or [])
    return books


def trades(ticker: str, start: datetime, end: datetime, cutoff: Cutoff) -> list[dict[str, Any]]:
    """Fills in [start, end], read from the archive before the cutoff and live after it."""
    lo, hi, cut = int(start.timestamp()), int(end.timestamp()), int(cutoff.trades_created.timestamp())
    sources = []
    if lo < cut:
        sources.append(("/historical/trades", lo, min(hi, cut)))
    if hi >= cut:
        sources.append(("/markets/trades", max(lo, cut), hi))
    found: dict[str, dict[str, Any]] = {}
    for path, a, b in sources:
        for t in paginate(path, "trades", {"ticker": ticker, "min_ts": a, "max_ts": b}):
            found[t["trade_id"]] = normalize(t)
    return sorted(found.values(), key=lambda t: (t["created_time"], t["trade_id"]))


def candlesticks(
    series: str,
    ticker: str,
    start: datetime,
    end: datetime,
    interval_min: int,
    archived: bool,
) -> list[dict[str, Any]]:
    if interval_min not in CANDLE_INTERVALS_MIN:
        raise ValueError(f"interval must be one of {CANDLE_INTERVALS_MIN}, got {interval_min}")
    path = (
        f"/historical/markets/{ticker}/candlesticks"
        if archived
        else f"/series/{series}/markets/{ticker}/candlesticks"
    )
    step = interval_min * 60 * MAX_CANDLES_PER_REQUEST
    lo, hi = int(start.timestamp()), int(end.timestamp())
    found: dict[int, dict[str, Any]] = {}
    while lo < hi:
        b = min(lo + step, hi)
        page = get(path, {"start_ts": lo, "end_ts": b, "period_interval": interval_min})
        for c in page.get("candlesticks") or []:
            found[c["end_period_ts"]] = normalize(c)
        lo = b
    return [found[k] for k in sorted(found)]
