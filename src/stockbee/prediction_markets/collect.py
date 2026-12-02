from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from stockbee.prediction_markets.binary_arb import (
    ArbResult,
    Summary,
    analyze_pair,
    find_episodes,
    summarize,
)
from stockbee.prediction_markets.polymarket_api import (
    BinaryMarket,
    fetch_books,
    pair_from_record,
    select_markets,
)

logger = logging.getLogger(__name__)

MIN_INTERVAL_S = 1.0


def _trim_book(raw: dict[str, Any], levels: int) -> dict[str, Any]:
    asks = sorted(raw.get("asks") or [], key=lambda a: float(a["price"]))[:levels]
    return {k: v for k, v in raw.items() if k not in ("asks", "bids")} | {"asks": asks}


def poll_records(markets: list[BinaryMarket], levels: int) -> list[dict[str, Any]]:
    started = time.monotonic()
    raw_books = fetch_books([t for m in markets for t in m.token_ids])
    latency_ms = round((time.monotonic() - started) * 1000)
    polled_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    by_token = {b.get("asset_id"): b for b in raw_books if isinstance(b, dict)}
    records = []
    for m in markets:
        books = [by_token.get(t) for t in m.token_ids]
        if None in books:
            continue
        records.append({
            "polled_at": polled_at,
            "latency_ms": latency_ms,
            "market": m.to_json(),
            "books": [_trim_book(b, levels) for b in books],
        })
    return records


def _append(out_dir: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path = out_dir / f"{records[0]['polled_at'][:10]}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in records)


def collect(
    n_markets: int,
    interval_s: float,
    duration_min: float,
    out_dir: Path,
    refresh_s: float = 60.0,
    levels: int = 25,
) -> int:
    interval_s = max(interval_s, MIN_INTERVAL_S)
    out_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + duration_min * 60
    markets: list[BinaryMarket] = []
    next_refresh = 0.0
    written = 0
    while (tick := time.monotonic()) < deadline:
        try:
            if tick >= next_refresh:
                markets = select_markets(n_markets)
                next_refresh = tick + refresh_s
                logger.info("tracking %d markets", len(markets))
            records = poll_records(markets, levels)
            _append(out_dir, records)
            written += len(records)
        except (OSError, ValueError) as exc:
            logger.warning("poll failed: %s: %s", type(exc).__name__, exc)
        time.sleep(max(0.0, interval_s - (time.monotonic() - tick)))
    logger.info("wrote %d records to %s", written, out_dir)
    return written


def load_results(paths: Iterable[Path]) -> tuple[list[ArbResult], int]:
    seen: set[tuple[str, str]] = set()
    results: list[ArbResult] = []
    skipped = 0
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                pair = pair_from_record(json.loads(line))
            except (ValueError, KeyError, TypeError):
                skipped += 1
                continue
            key = (pair.market_id, pair.polled_at.isoformat())
            if key in seen:
                continue
            seen.add(key)
            results.append(analyze_pair(pair))
    return results, skipped


def _format_summary(title: str, s: Summary) -> str:
    def pct(k: int) -> str:
        return f"{k} ({k / s.polls:.2%})" if s.polls else "0"

    def secs(v: float | None) -> str:
        return "n/a" if v is None else f"{v:.1f}s"

    def dist(q: dict[str, float], fmt: str) -> str:
        return ", ".join(f"{k}={v:{fmt}}" for k, v in q.items()) if q else "n/a"

    return "\n".join([
        f"== {title} ==",
        f"polls (market x poll):         {s.polls}",
        f"markets:                       {s.markets}",
        f"best-ask sum distribution:     {dist(s.best_ask_sum_quantiles, '.3f')}",
        f"best-ask sum < 1:              {pct(s.polls_sum_below_1)}",
        f"net edge > 0 after fees:       {pct(s.polls_net_positive)}",
        f"episodes:                      {s.episodes}",
        f"episode duration median / max: {secs(s.median_duration_s)} / {secs(s.max_duration_s)}",
        f"FOK depth, shares (net>0):     {dist(s.net_shares_quantiles, ',.1f')}",
        f"net $ if first every episode:  ${s.capturable_net_usd_upper_bound:,.2f}  (UPPER BOUND)",
    ])


def report(in_dir: Path, max_gap_s: float = 5.0) -> str:
    results, skipped = load_results(sorted(in_dir.glob("*.jsonl")))
    if not results:
        return f"no records in {in_dir} (skipped {skipped} malformed lines)"
    episodes = find_episodes(results, max_gap_s=max_gap_s)
    first = min(r.polled_at for r in results)
    last = max(r.polled_at for r in results)
    lines = [
        f"window (UTC): {first:%Y-%m-%d %H:%M:%S} -> {last:%Y-%m-%d %H:%M:%S}; "
        f"skipped {skipped} malformed lines; episode gap limit {max_gap_s}s",
        _format_summary("all markets", summarize(results, episodes)),
    ]
    updown = [r for r in results if "updown" in r.slug]
    if updown:
        lines.append(_format_summary(
            "crypto up/down only",
            summarize(updown, [e for e in episodes if "updown" in e.slug]),
        ))
    top = sorted(episodes, key=lambda e: e.max_net_edge_usd, reverse=True)[:10]
    if top:
        lines.append("== top episodes by net $ ==")
        lines.extend(
            f"{e.start:%H:%M:%S} {e.duration_s:6.1f}s {e.polls:4d} polls "
            f"{e.max_net_shares:10,.1f} sh ${e.max_net_edge_usd:8,.2f}  {e.slug}"
            for e in top
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    import sys

    argv = sys.argv[1:] if argv is None else argv
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if argv[:1] == ["report"]:
        p = argparse.ArgumentParser(prog="collect report")
        p.add_argument("--in", dest="in_dir", type=Path, default=Path("data/raw/polymarket_books"))
        p.add_argument("--max-gap", type=float, default=5.0, help="seconds; a longer gap ends an episode")
        args = p.parse_args(argv[1:])
        print(report(args.in_dir, args.max_gap))
        return
    p = argparse.ArgumentParser(
        prog="collect",
        description="Poll Polymarket books read-only and append raw lines to <out>/<UTC date>.jsonl.",
        epilog="Report: python -m stockbee.prediction_markets.collect report --in <dir>",
    )
    p.add_argument("--markets", type=int, default=30)
    p.add_argument("--interval", type=float, default=1.0, help=f"seconds, at least {MIN_INTERVAL_S}")
    p.add_argument("--duration", type=float, default=20.0, help="minutes")
    p.add_argument("--out", type=Path, default=Path("data/raw/polymarket_books"))
    p.add_argument("--refresh", type=float, default=60.0, help="seconds between market re-selection")
    p.add_argument("--levels", type=int, default=25, help="ask levels kept per book")
    args = p.parse_args(argv)
    collect(args.markets, args.interval, args.duration, args.out, args.refresh, args.levels)


if __name__ == "__main__":
    main()
