"""Protocol: https://docs.polymarket.com/api-reference/wss/market.md

The docs leave ``price_change`` ``side`` undefined; their example pairs a BUY at
0.5 with best_bid 0.5, so SELL is read as the ask side. The server sends a
``book`` for each token after a trade, so events sharing a timestamp must be
applied together before the pair is evaluated.

A neg-risk event is evaluated as one group over all its outcome books. Buying
YES on every outcome pays $1 and buying NO on every outcome pays N - 1 when
exactly one outcome wins. The sum of YES bids is read as N minus the sum of NO
asks, since a market's YES and NO tokens share one book. Converting NO on one
outcome into YES on all the others is not modelled.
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
    walk_bundle,
)
from stockbee.prediction_markets.polymarket_api import BinaryMarket, OutcomeEvent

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
    kind: str
    market_id: str
    slug: str
    start_ms: int
    end_ms: int
    evaluations: int
    max_shares: float
    max_edge_usd: float
    max_edge_per_share: float
    min_sum: float
    censored: bool

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


class _Run:
    __slots__ = ("start_ms", "evaluations", "max_shares", "max_edge", "max_unit", "min_sum")

    def __init__(self, start_ms: int) -> None:
        self.start_ms = start_ms
        self.evaluations = 0
        self.max_shares = self.max_edge = self.max_unit = 0.0
        self.min_sum = float("inf")


class GroupState:
    def __init__(self, key: str) -> None:
        self.key = key
        self.clock_ms = 0
        self.batch_ts_ms: int | None = None
        self.first_eval_ms: int | None = None
        self.last_eval_ms: int | None = None
        self.evaluations = 0
        self.runs: dict[str, _Run] = {}
        self.episodes: list[WsEpisode] = []

    @property
    def slug(self) -> str:
        raise NotImplementedError

    @property
    def tokens(self) -> tuple[str, ...]:
        raise NotImplementedError

    def evaluate(self, books: dict[str, AskLadder], ts_ms: int) -> None:
        raise NotImplementedError

    def _seen(self, ts_ms: int) -> None:
        self.evaluations += 1
        if self.first_eval_ms is None:
            self.first_eval_ms = ts_ms
        self.last_eval_ms = ts_ms

    def _track(self, kind: str, ts_ms: int, shares: float, edge: float, sum_: float | None) -> None:
        run = self.runs.get(kind)
        if shares > 0:
            if run is None:
                run = self.runs[kind] = _Run(ts_ms)
            run.evaluations += 1
            run.max_shares = max(run.max_shares, shares)
            run.max_edge = max(run.max_edge, edge)
            run.max_unit = max(run.max_unit, edge / shares)
            run.min_sum = min(run.min_sum, sum_)
        elif run is not None:
            self._close(kind, ts_ms, censored=False)

    def close_all(self, censored: bool) -> None:
        for kind in list(self.runs):
            self._close(kind, self.clock_ms, censored)

    def _close(self, kind: str, end_ms: int, censored: bool) -> None:
        run = self.runs.pop(kind)
        self.episodes.append(WsEpisode(
            kind=kind, market_id=self.key, slug=self.slug,
            start_ms=run.start_ms, end_ms=end_ms, evaluations=run.evaluations,
            max_shares=run.max_shares, max_edge_usd=run.max_edge, max_edge_per_share=run.max_unit,
            min_sum=run.min_sum, censored=censored,
        ))


class PairState(GroupState):
    def __init__(self, market: BinaryMarket) -> None:
        super().__init__(market.market_id)
        self.market = market
        self.sums: Counter = Counter()

    @property
    def slug(self) -> str:
        return self.market.slug

    @property
    def tokens(self) -> tuple[str, ...]:
        return self.market.token_ids

    def step(self, ts_ms: int, sum_: float | None, result: ArbResult | None) -> None:
        if sum_ is not None:
            self._seen(ts_ms)
            self.sums[round(sum_, 4)] += 1
        for kind in KINDS:
            self._track(kind, ts_ms, *_measure(kind, sum_, result), sum_)

    def evaluate(self, books: dict[str, AskLadder], ts_ms: int) -> None:
        yes_t, no_t = self.market.token_ids
        yes, no = books.get(yes_t), books.get(no_t)
        if yes is None or no is None or yes.best is None or no.best is None:
            self.step(ts_ms, None, None)
            return
        sum_ = yes.best + no.best
        result = None
        if sum_ < 1.0:
            result = analyze_pair(PairSnapshot(
                market_id=self.market.market_id,
                slug=self.market.slug,
                polled_at=datetime.fromtimestamp(ts_ms / 1000, timezone.utc),
                yes=yes.snapshot(yes_t, ts_ms),
                no=no.snapshot(no_t, ts_ms),
                fee_model=self.market.fee_model,
            ))
        self.step(ts_ms, sum_, result)


def _measure(kind: Kind, sum_: float | None, r: ArbResult | None) -> tuple[float, float]:
    if r is None:
        return 0.0, 0.0
    if kind == "net":
        return r.net_shares, r.net_edge_usd
    if kind == "sub975" and sum_ >= BREAK_EVEN_SUM:
        return 0.0, 0.0
    return r.gross_shares, r.gross_edge_usd


EVENT_KINDS = ("yes_gross", "yes_net", "no_gross", "no_net")


class EventState(GroupState):
    def __init__(self, event: OutcomeEvent) -> None:
        super().__init__(event.event_id)
        self.event = event
        self.sums: dict[str, Counter] = {"yes": Counter(), "no": Counter()}
        self.incomplete: Counter = Counter()

    @property
    def slug(self) -> str:
        return self.event.slug

    @property
    def tokens(self) -> tuple[str, ...]:
        return tuple(t for m in self.event.markets for t in m.token_ids)

    def evaluate(self, books: dict[str, AskLadder], ts_ms: int) -> None:
        markets = self.event.markets
        n = len(markets)
        fees = [m.fee_model for m in markets]
        seen = False
        for leg, side, payout in ((0, "yes", 1.0), (1, "no", n - 1.0)):
            legs = [books.get(m.token_ids[leg]) for m in markets]
            if any(lad is None or lad.best is None for lad in legs):
                self.incomplete[side] += 1
                self._track(f"{side}_gross", ts_ms, 0.0, 0.0, None)
                self._track(f"{side}_net", ts_ms, 0.0, 0.0, None)
                continue
            seen = True
            cost = sum(lad.best for lad in legs)
            self.sums[side][round(cost if side == "yes" else n - cost, 4)] += 1
            gross = net = (0.0, 0.0)
            if cost < payout:
                levels = [tuple(BookLevel(p, lad.levels[p]) for p in sorted(lad.levels)) for lad in legs]
                gross = walk_bundle(levels, lambda px: payout - sum(px))
                net = walk_bundle(
                    levels, lambda px: payout - sum(px) - sum(f.fee(x, 1.0) for f, x in zip(fees, px))
                )
                if net[0] < MIN_ORDER_SIZE:
                    net = (0.0, 0.0)
            self._track(f"{side}_gross", ts_ms, *gross, cost)
            self._track(f"{side}_net", ts_ms, *net, cost)
        if seen:
            self._seen(ts_ms)


class Replay:
    def __init__(self) -> None:
        self.books: dict[str, AskLadder] = {}
        self.groups: dict[str, GroupState] = {}
        self.group_of: dict[str, GroupState] = {}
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
                self._upsert(m.market_id, lambda: PairState(m), "market", m)
        elif kind == "events":
            for raw in rec["events"]:
                e = OutcomeEvent.from_json(raw)
                self._upsert(e.event_id, lambda: EventState(e), "event", e)
        elif kind == "error":
            self.errors += 1
            self.cut()

    def _upsert(self, key: str, make: Callable[[], GroupState], attr: str, value: Any) -> None:
        group = self.groups.get(key)
        if group is None:
            group = self.groups[key] = make()
        else:
            setattr(group, attr, value)
        for t in group.tokens:
            self.group_of[t] = group

    def cut(self) -> None:
        for group in self.groups.values():
            self._evaluate_batch(group)
            group.close_all(censored=True)
        self.books.clear()

    def finish(self) -> list[GroupState]:
        self.cut()
        return list(self.groups.values())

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

        touched = {self.group_of[t] for t in tokens if t in self.group_of}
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

    def _evaluate_batch(self, group: GroupState) -> None:
        ts = group.batch_ts_ms
        if ts is None:
            return
        group.batch_ts_ms = None
        group.evaluate(self.books, ts)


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


def _sum_quantiles(sums: Counter, descending: bool = False) -> str:
    n = sum(sums.values())
    if not n:
        return "n/a"
    ordered = sorted(sums.items(), reverse=descending)
    labels = ("max", "p99", "p90", "p50") if descending else ("min", "p1", "p10", "p50")
    out = []
    for label, q in zip(labels, (0.0, 0.01, 0.1, 0.5)):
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


def _header(r: Replay, elapsed_s: float) -> tuple[float, list[str]]:
    hours = max((r.last_ms - r.first_ms) / 3_600_000, 1e-9)
    return hours, [
        f"window (UTC, server time): {_utc(r.first_ms)} -> {_utc(r.last_ms)} ({hours:.2f} h)",
        f"lines: {r.lines}; book events: {r.events}; reconnect errors: {r.errors}; "
        f"replay {elapsed_s:.1f}s ({elapsed_s / max(r.lines, 1) * 1e6:.1f}s per million lines)",
        f"best_ask cross-check: {r.cross_mismatch} / {r.cross_checked} mismatched "
        f"({r.cross_mismatch / max(r.cross_checked, 1):.4%}); {r.stale_pruned} times the rebuilt ladder held asks "
        f"below the server best_ask and they were dropped",
    ]


def _event_scope(title: str, events: list[EventState], hours: float) -> list[str]:
    sums = {side: Counter() for side in ("yes", "no")}
    skipped: Counter = Counter()
    for e in events:
        for side in sums:
            sums[side].update(e.sums[side])
        skipped.update(e.incomplete)
    observed = sum(e.last_eval_ms - e.first_eval_ms for e in events if e.first_eval_ms is not None)
    eps = {k: [x for e in events for x in e.episodes if x.kind == k] for k in EVENT_KINDS}
    sizes = sorted(len(e.event.markets) for e in events if e.evaluations)

    def line(label: str, kind: str) -> str:
        n = sum(x.evaluations for x in eps[kind])
        evals = sum(sums[kind.split("_")[0]].values())
        share = f"{sum(x.duration_ms for x in eps[kind]) / observed:.4%}" if observed else "n/a"
        return f"{label}: {n} evaluations ({n / max(evals, 1):.4%}), {share} of event-time, {len(eps[kind])} episodes"

    return [
        f"== {title} ==",
        f"events evaluated: {len(sizes)} (outcomes per event min/median/max: "
        + (f"{sizes[0]}/{median(sizes):.0f}/{sizes[-1]})" if sizes else "n/a)"),
        f"evaluations YES side: {sum(sums['yes'].values())} (skipped, a leg had no ask: {skipped['yes']}); "
        f"NO side: {sum(sums['no'].values())} (skipped: {skipped['no']})",
        f"sum YES asks: {_sum_quantiles(sums['yes'])}",
        f"sum YES bids: {_sum_quantiles(sums['no'], descending=True)}  (= N - sum NO asks)",
        line("buy-all-YES gross (sum YES asks < 1)", "yes_gross"),
        line("buy-all-YES net > 0 after fees     ", "yes_net"),
        line("buy-all-NO gross (sum YES bids > 1)", "no_gross"),
        line("buy-all-NO net > 0 after fees      ", "no_net"),
        *_episode_block("buy-all-YES gross", eps["yes_gross"], hours, "gross $ if first every episode (UPPER BOUND)"),
        *_episode_block("buy-all-NO gross", eps["no_gross"], hours, "gross $ if first every episode (UPPER BOUND)"),
        *_episode_block("buy-all-YES net", eps["yes_net"], hours, "net $ if first every episode (UPPER BOUND)"),
        *_episode_block("buy-all-NO net", eps["no_net"], hours, "net $ if first every episode (UPPER BOUND)"),
    ]


def report_multi(r: Replay, groups: list[GroupState], elapsed_s: float) -> str:
    events = [g for g in groups if isinstance(g, EventState)]
    if r.first_ms is None or not events:
        return f"no event book data in {r.lines} lines"
    hours, lines = _header(r, elapsed_s)
    exhaustive = [e for e in events if e.event.exhaustive]
    other = [e for e in events if not e.event.exhaustive]
    reasons = Counter(e.event.reason.split(":")[0] for e in other if e.evaluations)
    if not reasons:
        reasons["none recorded"] = 0
    lines += [
        *_event_scope("exhaustive events (sure arb if net > 0)", exhaustive, hours),
        *_event_scope("NOT guaranteed: " + ", ".join(f"{k} x{v}" for k, v in reasons.items()), other, hours),
    ]
    n_of = {e.event.event_id: len(e.event.markets) for e in events}
    for suffix in ("_net", "_gross"):
        top = sorted(
            (x for e in exhaustive for x in e.episodes if x.kind.endswith(suffix)),
            key=lambda x: x.max_edge_usd, reverse=True,
        )[:10]
        lines.append(f"== top 10 {suffix[1:]} episodes, exhaustive events, by $ ==" + ("" if top else " (none)"))
        lines.extend(
            f"{_utc(x.start_ms)} {x.kind.split('_')[0]:>3} N={n_of[x.market_id]:<3} {x.duration_ms:8d} ms "
            f"{x.max_shares:9,.1f} sets cost={x.min_sum:.3f} ${x.max_edge_per_share:.4f}/set "
            f"${x.max_edge_usd:8,.2f}  {x.slug}"
            for x in top
        )
    return "\n".join(lines)


def report(r: Replay, groups: list[GroupState], elapsed_s: float) -> str:
    pairs = [g for g in groups if isinstance(g, PairState)]
    if r.first_ms is None:
        return f"no book events in {r.lines} lines"
    hours, lines = _header(r, elapsed_s)
    is_updown: Callable[[PairState], bool] = lambda p: "updown" in p.market.slug
    lines += [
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
    mp = sub.add_parser("report-multi", help="multi-outcome (neg-risk event) bundle-arb stats")
    mp.add_argument("--in", dest="in_dir", type=Path, default=Path("data/raw/polymarket_ws_multi"))
    args = p.parse_args(argv)
    started = time.monotonic()
    r, groups = replay(args.in_dir.glob("*.jsonl.gz"))
    render = report_multi if args.cmd == "report-multi" else report
    print(render(r, groups, time.monotonic() - started))


if __name__ == "__main__":
    main()
