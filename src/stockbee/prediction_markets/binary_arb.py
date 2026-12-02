"""Binary arbitrage: buy both outcomes of a two-outcome market for under $1.

Taker fee per fill, from https://docs.polymarket.com/trading/fees.md
(read 2026-12-01): ``fee = C * rate * (p * (1 - p)) ** exponent``, where each
market publishes ``rate``/``exponent`` as ``feeSchedule`` on Gamma
(https://docs.polymarket.com/market-data/market-details.md#trading-fees).
Rates: 0.05 for BTC 5m/15m up/down, sports, finance, tech, elections and
Other/General (the fallback here); 0.01 for other crypto, economics, culture,
politics; 0 for geopolitics. Makers pay nothing. 5-decimal rounding ignored.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from statistics import median


@dataclass(frozen=True)
class BookLevel:
    price: float
    size: float


@dataclass(frozen=True)
class BookSnapshot:
    token_id: str
    asks: tuple[BookLevel, ...]
    tick_size: float
    min_order_size: float
    server_ts_ms: int


@dataclass(frozen=True)
class FeeModel:
    rate: float
    exponent: float = 1.0

    def fee(self, price: float, shares: float) -> float:
        return shares * self.rate * (price * (1.0 - price)) ** self.exponent


NO_FEES = FeeModel(rate=0.0)
DEFAULT_FEE_MODEL = FeeModel(rate=0.05)


@dataclass(frozen=True)
class PairSnapshot:
    market_id: str
    slug: str
    polled_at: datetime
    yes: BookSnapshot
    no: BookSnapshot
    fee_model: FeeModel


@dataclass(frozen=True)
class ArbResult:
    market_id: str
    slug: str
    polled_at: datetime
    best_ask_sum: float | None
    gross_shares: float
    gross_edge_usd: float
    net_shares: float
    net_edge_usd: float

    @property
    def gross_edge_per_share(self) -> float:
        return self.gross_edge_usd / self.gross_shares if self.gross_shares else 0.0

    @property
    def net_edge_per_share(self) -> float:
        return self.net_edge_usd / self.net_shares if self.net_shares else 0.0


def _walk(
    yes: tuple[BookLevel, ...],
    no: tuple[BookLevel, ...],
    unit_edge: Callable[[float, float], float],
) -> tuple[float, float]:
    i = j = 0
    left_yes = yes[0].size if yes else 0.0
    left_no = no[0].size if no else 0.0
    shares = edge = 0.0
    while i < len(yes) and j < len(no):
        per_pair = unit_edge(yes[i].price, no[j].price)
        if per_pair <= 0:
            break
        q = min(left_yes, left_no)
        shares += q
        edge += q * per_pair
        left_yes -= q
        left_no -= q
        if left_yes <= 0:
            i += 1
            left_yes = yes[i].size if i < len(yes) else 0.0
        if left_no <= 0:
            j += 1
            left_no = no[j].size if j < len(no) else 0.0
    return shares, edge


def analyze_pair(pair: PairSnapshot, fee_model: FeeModel | None = None) -> ArbResult:
    fees = fee_model or pair.fee_model
    yes, no = pair.yes.asks, pair.no.asks
    best_sum = yes[0].price + no[0].price if yes and no else None

    gross_shares, gross_edge = _walk(yes, no, lambda py, pn: 1.0 - py - pn)
    net_shares, net_edge = _walk(
        yes, no, lambda py, pn: 1.0 - py - pn - fees.fee(py, 1.0) - fees.fee(pn, 1.0)
    )
    if net_shares < max(pair.yes.min_order_size, pair.no.min_order_size):
        net_shares, net_edge = 0.0, 0.0

    return ArbResult(
        market_id=pair.market_id,
        slug=pair.slug,
        polled_at=pair.polled_at,
        best_ask_sum=best_sum,
        gross_shares=gross_shares,
        gross_edge_usd=gross_edge,
        net_shares=net_shares,
        net_edge_usd=net_edge,
    )


@dataclass(frozen=True)
class Episode:
    market_id: str
    slug: str
    start: datetime
    end: datetime
    polls: int
    max_net_shares: float
    max_net_edge_usd: float

    @property
    def duration_s(self) -> float:
        return (self.end - self.start).total_seconds()


def find_episodes(results: list[ArbResult], max_gap_s: float) -> list[Episode]:
    by_market: dict[str, list[ArbResult]] = {}
    for r in results:
        by_market.setdefault(r.market_id, []).append(r)

    episodes: list[Episode] = []
    for series in by_market.values():
        series.sort(key=lambda r: r.polled_at)
        run: list[ArbResult] = []
        prev: ArbResult | None = None
        for r in series:
            gap_broken = prev is not None and (r.polled_at - prev.polled_at).total_seconds() > max_gap_s
            if run and (r.net_edge_usd <= 0 or gap_broken):
                episodes.append(_episode(run))
                run = []
            if r.net_edge_usd > 0:
                run.append(r)
            prev = r
        if run:
            episodes.append(_episode(run))
    return sorted(episodes, key=lambda e: e.start)


def _episode(run: list[ArbResult]) -> Episode:
    return Episode(
        market_id=run[0].market_id,
        slug=run[0].slug,
        start=run[0].polled_at,
        end=run[-1].polled_at,
        polls=len(run),
        max_net_shares=max(r.net_shares for r in run),
        max_net_edge_usd=max(r.net_edge_usd for r in run),
    )


@dataclass(frozen=True)
class Summary:
    polls: int
    markets: int
    polls_sum_below_1: int
    best_ask_sum_quantiles: dict[str, float]
    polls_net_positive: int
    episodes: int
    median_duration_s: float | None
    max_duration_s: float | None
    net_shares_quantiles: dict[str, float]
    capturable_net_usd_upper_bound: float


def summarize(results: list[ArbResult], episodes: list[Episode]) -> Summary:
    depths = sorted(r.net_shares for r in results if r.net_edge_usd > 0)
    durations = [e.duration_s for e in episodes]
    return Summary(
        polls=len(results),
        markets=len({r.market_id for r in results}),
        polls_sum_below_1=sum(1 for r in results if r.best_ask_sum is not None and r.best_ask_sum < 1),
        best_ask_sum_quantiles=_quantiles(sorted(r.best_ask_sum for r in results if r.best_ask_sum is not None)),
        polls_net_positive=len(depths),
        episodes=len(episodes),
        median_duration_s=median(durations) if durations else None,
        max_duration_s=max(durations) if durations else None,
        net_shares_quantiles=_quantiles(depths),
        capturable_net_usd_upper_bound=sum(e.max_net_edge_usd for e in episodes),
    )


def _quantiles(sorted_values: list[float]) -> dict[str, float]:
    if not sorted_values:
        return {}
    n = len(sorted_values)
    return {
        label: sorted_values[min(n - 1, int(q * n))]
        for label, q in (("min", 0.0), ("p10", 0.1), ("p50", 0.5), ("p90", 0.9), ("max", 1.0))
    }
