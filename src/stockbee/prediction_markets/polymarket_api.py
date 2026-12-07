"""Read-only Polymarket HTTP boundary. Public endpoints, no keys, no orders.

- Markets: GET https://gamma-api.polymarket.com/markets
- Books: POST https://clob.polymarket.com/books, see
  https://docs.polymarket.com/api-reference/market-data/get-order-books-request-body.md.
  Books carry ``tick_size`` and ``min_order_size``. Live responses on
  2026-12-01 listed asks worst first and dropped unknown token ids.
- Limits, https://docs.polymarket.com/api-reference/rate-limits.md: CLOB
  ``/books`` 500 req / 10 s, Gamma ``/markets`` 300 req / 10 s.
- Events: GET https://gamma-api.polymarket.com/events. Pages above 50 are
  served gzip-only (live 2026-12-01), so pages here stay at 50. Offsets past
  ~5,000 return 422, so deep listings use ``/events/keyset`` and its
  ``next_cursor``.

History, all public and read-only (checked live 2026-12-07):

- Prices: GET https://clob.polymarket.com/prices-history with ``market`` (a
  token id), ``startTs``/``endTs`` at most 15 days apart and ``fidelity`` in
  minutes. It served 1-minute points for January 2023 and January 2024, while
  the Data API v2 copy documents 1-minute data for only 7 days back.
  ``interval=max`` returns nothing below 1-day fidelity.
- Trades: GET https://data-api.polymarket.com/v2/trades with ``condition``,
  cursor paged, newest first, each fill once on its taker side. Every page
  must repeat ``condition``: a bare ``cursor`` answers an empty page. Data API v1
  (``/trades`` with ``offset``) answers 410 since 2026-11-02. Per the v2
  OpenAPI spec a market's feed covers a fixed three-year window, so fills
  before about December 2023 come back empty: a May 2023 market returned none.
- Limits: CLOB ``/prices-history`` 1,000 req / 10 s, Data API ``/v2/trades``
  300 req / 10 s.
- Region: https://polymarket.com/api/geoblock answers ``blocked: true`` from
  a US address. That gates trading only: every read above worked from New York.

Multi-outcome events (read 2026-12-01):
https://docs.polymarket.com/concepts/markets-events.md says a negative-risk
group has exactly one market resolve Yes. https://docs.polymarket.com/concepts/negative-risk.md
says standard neg risk needs the complete outcome set at creation, while
augmented neg risk adds placeholder outcomes later and an "Other" whose
definition changes, so a bundle over its named markets can miss the winner.
Field names are from https://docs.polymarket.com/api-spec/gamma-openapi.yaml
(``negRisk``, ``enableNegRisk``, ``negRiskOther``) plus ``negRiskAugmented``,
which the spec omits but live events carry. An event counts as exhaustive only
when it is neg risk, not augmented, under the 128-market page Gamma returned
for the largest events, and every market is either tradeable or already
resolved No.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from stockbee.prediction_markets.binary_arb import (
    DEFAULT_FEE_MODEL,
    NO_FEES,
    BookLevel,
    BookSnapshot,
    FeeModel,
    PairSnapshot,
)

logger = logging.getLogger(__name__)

GAMMA_API_BASE = "https://gamma-api.polymarket.com"
CLOB_API_BASE = "https://clob.polymarket.com"
DATA_API_BASE = "https://data-api.polymarket.com"
BOOKS_BATCH = 100
PRICE_WINDOW_S = 14 * 86400
PRICE_FIDELITIES_MIN = (1, 60, 1440)
TRADES_PAGE = 1000
MIN_REQUEST_GAP_S = 0.05
_HEADERS = {"Accept": "application/json", "User-Agent": "StockBEE/1.0"}
_RETRY_DELAYS_S = (0.5, 1.0, 2.0, 4.0)


@dataclass(frozen=True)
class BinaryMarket:
    market_id: str
    slug: str
    question: str
    end_date: str
    outcomes: tuple[str, str]
    token_ids: tuple[str, str]
    fee_model: FeeModel
    volume_24h: float

    def to_json(self) -> dict[str, Any]:
        return {
            "market_id": self.market_id,
            "slug": self.slug,
            "question": self.question,
            "end_date": self.end_date,
            "outcomes": list(self.outcomes),
            "token_ids": list(self.token_ids),
            "fee_rate": self.fee_model.rate,
            "fee_exponent": self.fee_model.exponent,
            "volume_24h": self.volume_24h,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> BinaryMarket:
        return cls(
            market_id=d["market_id"],
            slug=d["slug"],
            question=d["question"],
            end_date=d["end_date"],
            outcomes=tuple(d["outcomes"]),
            token_ids=tuple(d["token_ids"]),
            fee_model=FeeModel(rate=float(d["fee_rate"]), exponent=float(d["fee_exponent"])),
            volume_24h=float(d["volume_24h"]),
        )


@dataclass(frozen=True)
class OutcomeEvent:
    event_id: str
    slug: str
    end_date: str
    volume_24h: float
    exhaustive: bool
    reason: str
    markets: tuple[BinaryMarket, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "slug": self.slug,
            "end_date": self.end_date,
            "volume_24h": self.volume_24h,
            "exhaustive": self.exhaustive,
            "reason": self.reason,
            "markets": [m.to_json() for m in self.markets],
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> OutcomeEvent:
        return cls(
            event_id=d["event_id"],
            slug=d["slug"],
            end_date=d["end_date"],
            volume_24h=float(d["volume_24h"]),
            exhaustive=bool(d["exhaustive"]),
            reason=d["reason"],
            markets=tuple(BinaryMarket.from_json(m) for m in d["markets"]),
        )


GAMMA_MAX_EVENT_MARKETS = 128


def parse_event(raw: dict[str, Any]) -> OutcomeEvent | None:
    if not raw.get("negRisk"):
        return None
    markets: list[BinaryMarket] = []
    blockers: list[str] = []
    for rm in raw.get("markets") or []:
        title = str(rm.get("groupItemTitle") or rm.get("slug") or "?")
        if rm.get("closed"):
            try:
                prices = [float(x) for x in _json_list(rm.get("outcomePrices"))]
            except (TypeError, ValueError):
                prices = []
            if prices[:1] == [1.0]:
                return None
            if prices[:1] != [0.0] or rm.get("umaResolutionStatus") != "resolved":
                blockers.append(f"closed unresolved: {title}")
            continue
        m = parse_market(rm) if rm.get("active") and not rm.get("archived") else None
        if m is None or not rm.get("negRisk"):
            blockers.append(f"not tradeable: {title}")
        else:
            markets.append(m)
    if raw.get("negRiskAugmented"):
        reason = "augmented neg risk"
    elif not raw.get("enableNegRisk"):
        reason = "enableNegRisk false"
    elif len(raw.get("markets") or []) >= GAMMA_MAX_EVENT_MARKETS:
        reason = "market list may be truncated"
    elif blockers:
        reason = "; ".join(blockers[:3])
    else:
        reason = ""
    return OutcomeEvent(
        event_id=str(raw.get("id", "")),
        slug=str(raw.get("slug", "")),
        end_date=str(raw.get("endDate", "")),
        volume_24h=float(raw.get("volume24hr") or 0.0),
        exhaustive=not reason,
        reason=reason,
        markets=tuple(markets),
    )


def parse_market(raw: dict[str, Any]) -> BinaryMarket | None:
    if not (raw.get("enableOrderBook") and raw.get("acceptingOrders")):
        return None
    try:
        outcomes = _json_list(raw["outcomes"])
        token_ids = _json_list(raw["clobTokenIds"])
        market_id = str(raw["conditionId"])
    except (KeyError, TypeError, ValueError):
        return None
    if len(outcomes) != 2 or len(token_ids) != 2:
        return None
    return BinaryMarket(
        market_id=market_id,
        slug=str(raw.get("slug", "")),
        question=str(raw.get("question", "")),
        end_date=str(raw.get("endDate", "")),
        outcomes=(str(outcomes[0]), str(outcomes[1])),
        token_ids=(str(token_ids[0]), str(token_ids[1])),
        fee_model=_parse_fee_model(raw),
        volume_24h=float(raw.get("volume24hr") or 0.0),
    )


def _parse_fee_model(raw: dict[str, Any]) -> FeeModel:
    if raw.get("feesEnabled") is False:
        return NO_FEES
    schedule = raw.get("feeSchedule")
    if not isinstance(schedule, dict) or "rate" not in schedule:
        return DEFAULT_FEE_MODEL
    return FeeModel(rate=float(schedule["rate"]), exponent=float(schedule.get("exponent", 1)))


def _json_list(value: Any) -> list:
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, list):
        raise ValueError("expected a list")
    return parsed


def parse_book(raw: Any) -> BookSnapshot:
    try:
        asks = tuple(
            sorted(
                (BookLevel(price=float(a["price"]), size=float(a["size"])) for a in raw["asks"]),
                key=lambda lvl: lvl.price,
            )
        )
        book = BookSnapshot(
            token_id=str(raw["asset_id"]),
            asks=asks,
            tick_size=float(raw["tick_size"]),
            min_order_size=float(raw["min_order_size"]),
            server_ts_ms=int(raw["timestamp"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"malformed book: {exc!r}") from exc
    if any(not (0.0 < lvl.price < 1.0) or lvl.size <= 0 for lvl in asks):
        raise ValueError("malformed book: ask outside (0, 1) or non-positive size")
    return book


def pair_from_record(record: dict[str, Any]) -> PairSnapshot:
    market = BinaryMarket.from_json(record["market"])
    books = {b.token_id: b for b in (parse_book(raw) for raw in record["books"])}
    return PairSnapshot(
        market_id=market.market_id,
        slug=market.slug,
        polled_at=datetime.fromisoformat(record["polled_at"]),
        yes=books[market.token_ids[0]],
        no=books[market.token_ids[1]],
        fee_model=market.fee_model,
    )


def _request_json(req: Request) -> Any:
    for attempt, delay in enumerate((*_RETRY_DELAYS_S, None)):
        try:
            with urlopen(req, timeout=10) as resp:
                return json.loads(resp.read().decode())
        except HTTPError as exc:
            retryable = exc.code == 429 or exc.code >= 500
            if not retryable or delay is None:
                raise
        except (URLError, TimeoutError, json.JSONDecodeError):
            if delay is None:
                raise
        logger.warning("Polymarket request retry %d on %s", attempt + 1, req.full_url.split("?")[0])
        time.sleep(delay)


_last_request_at = 0.0


def get(url: str, params: dict[str, Any]) -> Any:
    global _last_request_at
    time.sleep(max(0.0, _last_request_at + MIN_REQUEST_GAP_S - time.monotonic()))
    _last_request_at = time.monotonic()
    query = urlencode({k: v for k, v in params.items() if v is not None})
    return _request_json(Request(f"{url}?{query}", headers=_HEADERS))


def events_since(
    since: datetime, slugs: list[str] | None = None, tag: str | None = None
) -> list[dict[str, Any]]:
    """Events, open and closed, ending on or after ``since``, with their markets."""
    params: dict[str, Any] = {
        "limit": 50, "tag_slug": tag, "end_date_min": since.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if slugs:
        return [e for s in slugs for e in get(f"{GAMMA_API_BASE}/events", {"slug": s})]
    found: list[dict[str, Any]] = []
    while True:
        page = get(f"{GAMMA_API_BASE}/events/keyset", params)
        found.extend(page.get("events") or [])
        if not page.get("next_cursor") or not page.get("events"):
            return found
        params = {**params, "after_cursor": page["next_cursor"]}


@dataclass(frozen=True)
class HistoryMarket:
    condition_id: str
    question: str
    slug: str
    event_slug: str
    outcomes: tuple[str, ...]
    token_ids: tuple[str, ...]
    start: datetime
    end: datetime
    closed: bool
    outcome_prices: tuple[str, ...]
    volume: float
    neg_risk: bool
    version: str

    def to_json(self) -> dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "question": self.question,
            "slug": self.slug,
            "event_slug": self.event_slug,
            "outcomes": list(self.outcomes),
            "token_ids": list(self.token_ids),
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "closed": self.closed,
            "outcome_prices": list(self.outcome_prices),
            "volume": self.volume,
            "neg_risk": self.neg_risk,
            "version": self.version,
        }


def history_market(raw: dict[str, Any], event_slug: str) -> HistoryMarket | None:
    """A Gamma market as backfill needs it; None when it never traded on the CLOB."""
    try:
        token_ids = tuple(str(t) for t in _json_list(raw["clobTokenIds"]))
        outcomes = tuple(str(o) for o in _json_list(raw["outcomes"]))
        start = _parse_gamma_ts(raw.get("startDate") or raw["createdAt"])
        end = _parse_gamma_ts(raw.get("closedTime") or raw["endDate"])
    except (KeyError, TypeError, ValueError):
        return None
    if not token_ids or len(token_ids) != len(outcomes):
        return None
    try:
        prices = tuple(str(p) for p in _json_list(raw.get("outcomePrices") or "[]"))
    except ValueError:
        prices = ()
    return HistoryMarket(
        condition_id=str(raw["conditionId"]),
        question=str(raw.get("question", "")),
        slug=str(raw.get("slug", "")),
        event_slug=event_slug,
        outcomes=outcomes,
        token_ids=token_ids,
        start=start,
        end=end,
        closed=bool(raw.get("closed")),
        outcome_prices=prices,
        volume=float(raw.get("volumeNum") or raw.get("volume") or 0.0),
        neg_risk=bool(raw.get("negRisk")),
        version=str(raw.get("version") or "v1"),
    )


def _parse_gamma_ts(s: str) -> datetime:
    """Gamma mixes ``2024-11-05T12:00:00Z`` with ``2024-11-06 15:17:41+00``."""
    s = s.strip().replace(" ", "T").replace("Z", "+00:00")
    if s[-3] in "+-":
        s += ":00"
    ts = datetime.fromisoformat(s)
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


def price_history(
    token_id: str, start: datetime, end: datetime, fidelity_min: int
) -> list[dict[str, Any]]:
    """``{t, p}`` points in [start, end], fetched in 14-day windows, deduplicated on ``t``."""
    if fidelity_min not in PRICE_FIDELITIES_MIN:
        raise ValueError(f"fidelity must be one of {PRICE_FIDELITIES_MIN}, got {fidelity_min}")
    lo, hi = int(start.timestamp()), int(end.timestamp())
    found: dict[int, dict[str, Any]] = {}
    while lo < hi:
        b = min(lo + PRICE_WINDOW_S, hi)
        page = get(f"{CLOB_API_BASE}/prices-history", {
            "market": token_id, "startTs": lo, "endTs": b, "fidelity": fidelity_min,
        })
        for point in page.get("history") or []:
            found[int(point["t"])] = point
        lo = b
    return [found[t] for t in sorted(found)]


_TRADE_FIELDS = (
    "timestamp", "token_id", "outcome", "outcome_index", "side", "price", "size",
    "proxy_wallet", "transaction_hash",
)


def trades(condition_id: str) -> list[dict[str, Any]]:
    """Every fill the Data API serves for a market, oldest first, profile fields dropped."""
    params: dict[str, Any] = {"condition": condition_id, "limit": TRADES_PAGE}
    rows: list[dict[str, Any]] = []
    while True:
        page = get(f"{DATA_API_BASE}/v2/trades", params)
        rows.extend({k: r.get(k) for k in _TRADE_FIELDS} for r in page.get("data") or [])
        cursor = (page.get("pagination") or {}).get("next_cursor")
        if not cursor:
            break
        params = {"condition": condition_id, "cursor": cursor}
    rows.reverse()
    return rows


def _gamma_markets(params: dict[str, Any]) -> list[dict[str, Any]]:
    req = Request(f"{GAMMA_API_BASE}/markets?{urlencode(params)}", headers=_HEADERS)
    data = _request_json(req)
    return data if isinstance(data, list) else []


def select_markets(n: int, now: datetime | None = None) -> list[BinaryMarket]:
    now = now or datetime.now(timezone.utc)
    window_end = now + timedelta(minutes=30)
    short: list[BinaryMarket] = []
    for offset in (0, 100):
        for raw in _gamma_markets({
            "limit": 100, "offset": offset, "active": "true", "closed": "false",
            "end_date_min": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end_date_max": window_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }):
            m = parse_market(raw)
            if m and "updown" in m.slug:
                short.append(m)
    short.sort(key=lambda m: (m.end_date, -m.volume_24h))

    by_volume = [
        m for m in (parse_market(raw) for raw in _gamma_markets({
            "limit": 100, "active": "true", "closed": "false",
            "order": "volume24hr", "ascending": "false",
        }))
        if m is not None
    ]

    chosen: dict[str, BinaryMarket] = {}
    for m in short[: n // 2] + by_volume + short[n // 2:]:
        if len(chosen) >= n:
            break
        chosen.setdefault(m.market_id, m)
    return list(chosen.values())


def _gamma_events(params: dict[str, Any]) -> list[dict[str, Any]]:
    req = Request(f"{GAMMA_API_BASE}/events?{urlencode(params)}", headers=_HEADERS)
    data = _request_json(req)
    return data if isinstance(data, list) else []


def select_events(
    n_events: int, max_markets: int, min_outcomes: int = 3, now: datetime | None = None
) -> list[OutcomeEvent]:
    now = now or datetime.now(timezone.utc)
    base = {"limit": 50, "active": "true", "closed": "false"}
    by_volume = [
        raw for offset in range(0, 300, 50)
        for raw in _gamma_events({**base, "offset": offset, "order": "volume24hr", "ascending": "false"})
    ]
    short = [
        raw for offset in (0, 50, 100)
        for raw in _gamma_events({
            **base, "offset": offset, "order": "volume24hr", "ascending": "false",
            "end_date_min": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end_date_max": (now + timedelta(hours=36)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        })
    ]
    candidates = [
        e for e in (parse_event(raw) for raw in short[:50] + by_volume + short[50:])
        if e is not None and len(e.markets) >= min_outcomes
    ]
    chosen: dict[str, OutcomeEvent] = {}
    n_markets = 0
    for e in candidates:
        if len(chosen) >= n_events:
            break
        if e.event_id in chosen or n_markets + len(e.markets) > max_markets:
            continue
        chosen[e.event_id] = e
        n_markets += len(e.markets)
    return list(chosen.values())


def fetch_books(token_ids: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i in range(0, len(token_ids), BOOKS_BATCH):
        body = json.dumps([{"token_id": t} for t in token_ids[i:i + BOOKS_BATCH]]).encode()
        req = Request(
            f"{CLOB_API_BASE}/books",
            data=body,
            headers={**_HEADERS, "Content-Type": "application/json"},
            method="POST",
        )
        data = _request_json(req)
        if isinstance(data, list):
            out.extend(data)
    return out
