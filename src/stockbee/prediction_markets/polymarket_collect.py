"""Polymarket read-only history backfill: markets, price history and trades.

Backfill writes, per event, under ``<out>/<event slug>/``:
  markets.jsonl                  every market of the event
  prices/<token id>.jsonl        ``{t, p}`` midpoint history, 1, 60 or 1440 minute fidelity
  trades/<condition id>.jsonl    every fill the Data API serves, oldest first
A closed market whose files exist is skipped, so a cut-off run resumes where
it stopped. Open markets are fetched again each run.

Polymarket keeps no order book history either. Record books from now on with
``collect`` (REST polling) or ``ws_record`` (the public market WebSocket).
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from stockbee.prediction_markets import polymarket_api as api

logger = logging.getLogger(__name__)


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    tmp.replace(path)


def backfill_event(
    event: dict[str, Any],
    out_dir: Path,
    fidelity_min: int = 60,
    now: datetime | None = None,
) -> dict[str, int]:
    now = now or datetime.now(timezone.utc)
    slug = str(event["slug"])
    markets = [m for m in (api.history_market(r, slug) for r in event.get("markets") or []) if m]
    root = out_dir / slug
    _write_jsonl(root / "markets.jsonl", (m.to_json() for m in markets))
    counts = {"markets": len(markets), "skipped": 0, "prices": 0, "trades": 0}
    for m in markets:
        price_paths = [root / "prices" / f"{t}.jsonl" for t in m.token_ids]
        trade_path = root / "trades" / f"{m.condition_id}.jsonl"
        if m.closed and trade_path.exists() and all(p.exists() for p in price_paths):
            counts["skipped"] += 1
            continue
        end = min(m.end + timedelta(hours=1), now)
        if end <= m.start:
            continue
        for token_id, path in zip(m.token_ids, price_paths):
            points = api.price_history(token_id, m.start, end, fidelity_min)
            _write_jsonl(path, points)
            counts["prices"] += len(points)
        fills = api.trades(m.condition_id)
        _write_jsonl(trade_path, fills)
        counts["trades"] += len(fills)
    return counts


def _date(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(prog="polymarket_collect", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backfill", help="markets, price history and trades for whole events")
    pick = b.add_mutually_exclusive_group(required=True)
    pick.add_argument("--event", nargs="+", help="event slugs, e.g. fed-decision-in-december")
    pick.add_argument("--tag", help="tag slug, e.g. fed; every event ending on or after --since")
    b.add_argument("--since", type=_date, required=True, help="UTC date, events ending on or after it")
    b.add_argument("--fidelity", type=int, default=60, choices=api.PRICE_FIDELITIES_MIN, help="minutes")
    b.add_argument("--out", type=Path, default=Path("data/raw/polymarket"))
    args = p.parse_args(argv)

    events = api.events_since(args.since, slugs=args.event, tag=args.tag)
    logger.info("%d events", len(events))
    for e in events:
        logger.info("%s: %s", e["slug"], backfill_event(e, args.out, args.fidelity))


if __name__ == "__main__":
    main()
