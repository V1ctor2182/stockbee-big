"""Protocol: https://docs.polymarket.com/api-reference/wss/market.md

The docs leave ``price_change`` ``side`` undefined; their example pairs a BUY at
0.5 with best_bid 0.5, so SELL is read as the ask side. The server sends a
``book`` for each token after a trade, so events sharing a timestamp must be
applied together before the pair is evaluated.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import zlib
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Literal

from stockbee.prediction_markets.binary_arb import (
    ArbResult,
    BookLevel,
    BookSnapshot,
    PairSnapshot,
    analyze_pair,
)
from stockbee.prediction_markets.polymarket_api import BinaryMarket

MIN_ORDER_SIZE = 5.0
BREAK_EVEN_SUM = 0.975

Kind = Literal["gross", "net", "sub975"]
KINDS: tuple[Kind, ...] = ("gross", "net", "sub975")


def iter_records(paths: Iterable[Path]) -> Iterator[dict[str, Any]]:
    for path in paths:
        try:
            with gzip.open(path, "rb") as f:
                for line in f:
                    if not line.endswith(b"\n"):
                        break
                    yield json.loads(line)
        except (EOFError, gzip.BadGzipFile, zlib.error):
            continue


class AskLadder:
    __slots__ = ("levels", "best")

    def __init__(self, levels: dict[float, float]) -> None:
        self.levels = levels
        self.best = min(levels) if levels else None

    def set(self, price: float, size: float) -> None:
        if size > 0:
            self.levels[price] = size
            if self.best is None or price < self.best:
                self.best = price
        elif self.levels.pop(price, None) is not None and price == self.best:
            self.best = min(self.levels) if self.levels else None

    def drop_below(self, price: float) -> None:
        self.levels = {p: s for p, s in self.levels.items() if p >= price}
        self.best = min(self.levels) if self.levels else None

    def snapshot(self, token_id: str, ts_ms: int) -> BookSnapshot:
        return BookSnapshot(
            token_id=token_id,
            asks=tuple(BookLevel(p, self.levels[p]) for p in sorted(self.levels)),
            tick_size=0.0,
            min_order_size=MIN_ORDER_SIZE,
            server_ts_ms=ts_ms,
        )


@dataclass(frozen=True)
class WsEpisode:
    kind: Kind
    market_id: str
    slug: str
    start_ms: int
    end_ms: int
    evaluations: int
    max_shares: float
    max_edge_usd: float
    min_sum: float
    censored: bool

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


class _Run:
    __slots__ = ("start_ms", "evaluations", "max_shares", "max_edge", "min_sum")

    def __init__(self, start_ms: int) -> None:
        self.start_ms = start_ms
        self.evaluations = 0
        self.max_shares = self.max_edge = 0.0
        self.min_sum = 1.0


@dataclass(eq=False, slots=True)
class PairState:
    market: BinaryMarket
    clock_ms: int = 0
    batch_ts_ms: int | None = None
    first_eval_ms: int | None = None
    last_eval_ms: int | None = None
    evaluations: int = 0
    sums: Counter = field(default_factory=Counter)
    runs: dict[Kind, _Run] = field(default_factory=dict)
    episodes: list[WsEpisode] = field(default_factory=list)

    def step(self, ts_ms: int, sum_: float | None, result: ArbResult | None) -> None:
        if sum_ is not None:
            self.evaluations += 1
            self.sums[round(sum_, 4)] += 1
            if self.first_eval_ms is None:
                self.first_eval_ms = ts_ms
            self.last_eval_ms = ts_ms
        for kind in KINDS:
            shares, edge = _measure(kind, sum_, result)
            run = self.runs.get(kind)
            if shares > 0:
                if run is None:
                    run = self.runs[kind] = _Run(ts_ms)
                run.evaluations += 1
                run.max_shares = max(run.max_shares, shares)
                run.max_edge = max(run.max_edge, edge)
                run.min_sum = min(run.min_sum, sum_)
            elif run is not None:
                self._close(kind, ts_ms, censored=False)

    def close_all(self, censored: bool) -> None:
        for kind in list(self.runs):
            self._close(kind, self.clock_ms, censored)

    def _close(self, kind: Kind, end_ms: int, censored: bool) -> None:
        run = self.runs.pop(kind)
        self.episodes.append(WsEpisode(
            kind=kind, market_id=self.market.market_id, slug=self.market.slug,
            start_ms=run.start_ms, end_ms=end_ms, evaluations=run.evaluations,
            max_shares=run.max_shares, max_edge_usd=run.max_edge,
            min_sum=run.min_sum, censored=censored,
        ))


def _measure(kind: Kind, sum_: float | None, r: ArbResult | None) -> tuple[float, float]:
    if r is None:
        return 0.0, 0.0
    if kind == "net":
        return r.net_shares, r.net_edge_usd
    if kind == "sub975" and sum_ >= BREAK_EVEN_SUM:
        return 0.0, 0.0
    return r.gross_shares, r.gross_edge_usd


class Replay:
    def __init__(self) -> None:
        self.books: dict[str, AskLadder] = {}
        self.pairs: dict[str, PairState] = {}
        self.pair_of: dict[str, PairState] = {}
        self.lines = self.events = self.errors = 0
        self.cross_checked = self.cross_mismatch = self.stale_pruned = 0
        self.first_ms: int | None = None
        self.last_ms = 0

    def feed(self, rec: dict[str, Any]) -> None:
        self.lines += 1
        kind = rec.get("kind")
        if kind == "ws":
            msg = rec["msg"]
            recv_ms = int(rec["t"] * 1000)
            for ev in msg if isinstance(msg, list) else (msg,):
                if isinstance(ev, dict):
                    self._event(ev, recv_ms)
        elif kind == "markets":
            for raw in rec["markets"]:
                m = BinaryMarket.from_json(raw)
                pair = self.pairs.get(m.market_id)
                if pair is None:
                    pair = self.pairs[m.market_id] = PairState(m)
                    for t in m.token_ids:
                        self.pair_of[t] = pair
                else:
                    pair.market = m
        elif kind == "error":
            self.errors += 1
            self.cut()

    def cut(self) -> None:
        for pair in self.pairs.values():
            self._evaluate_batch(pair)
            pair.close_all(censored=True)
        self.books.clear()

    def finish(self) -> list[PairState]:
        self.cut()
        return list(self.pairs.values())

    def _event(self, ev: dict[str, Any], recv_ms: int) -> None:
        et = ev.get("event_type")
        if et == "book":
            tokens = (ev["asset_id"],)
        elif et == "price_change":
            tokens = tuple({c["asset_id"] for c in ev["price_changes"]})
        else:
            return
        self.events += 1
        ts = int(ev.get("timestamp") or recv_ms)
        if self.first_ms is None:
            self.first_ms = ts
        self.last_ms = max(self.last_ms, ts)

        touched = {self.pair_of[t] for t in tokens if t in self.pair_of}
        for pair in touched:
            clock = max(ts, pair.clock_ms)
            if pair.batch_ts_ms is not None and pair.batch_ts_ms != clock:
                self._evaluate_batch(pair)

        if et == "book":
            self.books[ev["asset_id"]] = AskLadder({float(a["price"]): float(a["size"]) for a in ev["asks"]})
        else:
            for c in ev["price_changes"]:
                ladder = self.books.get(c["asset_id"])
                if ladder is None:
                    continue
                if c["side"] == "SELL":
                    ladder.set(float(c["price"]), float(c["size"]))
                if c.get("best_ask") is not None:
                    self._reconcile_with_server_best_ask(ladder, float(c["best_ask"]))

        for pair in touched:
            pair.clock_ms = max(ts, pair.clock_ms)
            pair.batch_ts_ms = pair.clock_ms

    def _reconcile_with_server_best_ask(self, ladder: AskLadder, server_best: float) -> None:
        theirs = server_best if 0.0 < server_best < 1.0 else None
        self.cross_checked += 1
        if ladder.best == theirs:
            return
        self.cross_mismatch += 1
        trade_took_asks_without_a_size_zero_change = (
            theirs is not None and ladder.best is not None and ladder.best < theirs
        )
        if trade_took_asks_without_a_size_zero_change:
            ladder.drop_below(theirs)
            self.stale_pruned += 1

    def _evaluate_batch(self, pair: PairState) -> None:
        ts = pair.batch_ts_ms
        if ts is None:
            return
        pair.batch_ts_ms = None
        yes_t, no_t = pair.market.token_ids
        yes, no = self.books.get(yes_t), self.books.get(no_t)
        if yes is None or no is None or yes.best is None or no.best is None:
            pair.step(ts, None, None)
            return
        sum_ = yes.best + no.best
        result = None
        if sum_ < 1.0:
            result = analyze_pair(PairSnapshot(
                market_id=pair.market.market_id,
                slug=pair.market.slug,
                polled_at=datetime.fromtimestamp(ts / 1000, timezone.utc),
                yes=yes.snapshot(yes_t, ts),
                no=no.snapshot(no_t, ts),
                fee_model=pair.market.fee_model,
            ))
        pair.step(ts, sum_, result)


def _first_t(path: Path) -> float:
    return next((rec["t"] for rec in iter_records([path])), float("inf"))


def replay(paths: Iterable[Path]) -> tuple[Replay, list[PairState]]:
    r = Replay()
    for path in sorted(paths, key=_first_t):
        for rec in iter_records([path]):
            r.feed(rec)
        r.cut()
    return r, r.finish()


def _utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _sum_quantiles(sums: Counter) -> str:
    n = sum(sums.values())
    if not n:
        return "n/a"
    ordered = sorted(sums.items())
    out = []
    for label, q in (("min", 0.0), ("p1", 0.01), ("p10", 0.1), ("p50", 0.5)):
        rank, seen = min(n - 1, int(q * n)), 0
        for value, count in ordered:
            seen += count
            if seen > rank:
                out.append(f"{label}={value:.3f}")
                break
    return ", ".join(out)


def _episode_block(label: str, eps: list[WsEpisode], hours: float, usd_label: str) -> list[str]:
    if not eps:
        return [f"{label} episodes: 0"]
    durs = sorted(e.duration_ms for e in eps)
    depths = [e.max_shares for e in eps]
    return [
        f"{label} episodes: {len(eps)} ({len(eps) / hours:.1f}/h; {sum(e.censored for e in eps)} cut off by reconnect or file end)",
        f"  duration ms median / p90 / max: {median(durs):.0f} / {durs[min(len(durs) - 1, int(0.9 * len(durs)))]} / {durs[-1]}",
        f"  FOK depth shares median / max:  {median(depths):,.1f} / {max(depths):,.1f}",
        f"  {usd_label}: ${sum(e.max_edge_usd for e in eps):,.2f}",
    ]


def _scope(title: str, pairs: list[PairState], hours: float) -> list[str]:
    sums: Counter = Counter()
    for p in pairs:
        sums.update(p.sums)
    evals = sum(sums.values())
    below_1 = sum(c for s, c in sums.items() if s < 1.0)
    below_975 = sum(c for s, c in sums.items() if s < BREAK_EVEN_SUM)
    observed = sum(p.last_eval_ms - p.first_eval_ms for p in pairs if p.first_eval_ms is not None)
    eps = {k: [e for p in pairs for e in p.episodes if e.kind == k] for k in KINDS}

    def share(k: Kind) -> str:
        return f"{sum(e.duration_ms for e in eps[k]) / observed:.4%}" if observed else "n/a"

    def pct(k: int) -> str:
        return f"{k} ({k / evals:.4%})" if evals else "0"

    return [
        f"== {title} ==",
        f"pair evaluations: {evals}",
        f"markets:          {sum(1 for p in pairs if p.evaluations)}",
        f"best-ask sum:     {_sum_quantiles(sums)}",
        f"sum < 1.000:      {pct(below_1)} of evaluations, {share('gross')} of pair-time",
        f"sum < {BREAK_EVEN_SUM}:      {pct(below_975)} of evaluations, {share('sub975')} of pair-time, {len(eps['sub975'])} episodes",
        *_episode_block("gross (sum < 1)", eps["gross"], hours, "gross $ if first every episode (UPPER BOUND)"),
        *_episode_block("net after fees", eps["net"], hours, "net $ if first every episode (UPPER BOUND)"),
    ]


def report(r: Replay, pairs: list[PairState], elapsed_s: float) -> str:
    if r.first_ms is None:
        return f"no book events in {r.lines} lines"
    hours = max((r.last_ms - r.first_ms) / 3_600_000, 1e-9)
    is_updown: Callable[[PairState], bool] = lambda p: "updown" in p.market.slug
    lines = [
        f"window (UTC, server time): {_utc(r.first_ms)} -> {_utc(r.last_ms)} ({hours:.2f} h)",
        f"lines: {r.lines}; book events: {r.events}; reconnect errors: {r.errors}; "
        f"replay {elapsed_s:.1f}s ({elapsed_s / max(r.lines, 1) * 1e6:.1f}s per million lines)",
        f"best_ask cross-check: {r.cross_mismatch} / {r.cross_checked} mismatched "
        f"({r.cross_mismatch / max(r.cross_checked, 1):.4%}); {r.stale_pruned} times the rebuilt ladder held asks "
        f"below the server best_ask and they were dropped",
        *_scope("all markets", pairs, hours),
        *_scope("crypto up/down only", [p for p in pairs if is_updown(p)], hours),
    ]
    top = sorted((e for p in pairs for e in p.episodes if e.kind == "net"), key=lambda e: e.max_edge_usd, reverse=True)[:10]
    if top:
        lines.append("== top 10 net episodes by $ ==")
        lines.extend(
            f"{_utc(e.start_ms)} {e.duration_ms:7d} ms {e.max_shares:10,.1f} sh sum={e.min_sum:.3f} "
            f"${e.max_edge_usd:8,.2f}  {e.slug}"
            for e in top
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(prog="ws_replay")
    sub = p.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("report", help="binary-arb stats from recorded WebSocket files")
    rp.add_argument("--in", dest="in_dir", type=Path, default=Path("data/raw/polymarket_ws"))
    args = p.parse_args(argv)
    started = time.monotonic()
    r, pairs = replay(args.in_dir.glob("*.jsonl.gz"))
    print(report(r, pairs, time.monotonic() - started))


if __name__ == "__main__":
    main()
