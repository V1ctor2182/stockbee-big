"""硬性风控层。只能由负责人修改（见 CLAUDE.md 红线）。

回测、纸面交易和实盘都必须经过这里，保证三者用同一套限制。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class RiskLimits:
    max_gross_leverage: float = 2.0        # 所有腿 |权重| 之和上限（相对资金）
    max_position_weight: float = 1.0       # 单一品种 |权重| 上限
    max_order_notional_usd: float = 1_000  # 实盘单笔名义金额上限
    daily_loss_halt_pct: float = 2.0       # 当日亏损达到资金的该百分比即停机


DEFAULT_LIMITS = RiskLimits()


class RiskViolation(Exception):
    pass


def clip_weights(weights: pd.DataFrame, limits: RiskLimits = DEFAULT_LIMITS) -> pd.DataFrame:
    """回测用：把目标权重压回限制以内（先单品种，再按比例压总杠杆）。"""
    w = weights.clip(-limits.max_position_weight, limits.max_position_weight)
    gross = w.abs().sum(axis=1)
    scale = (limits.max_gross_leverage / gross).where(gross > limits.max_gross_leverage, 1.0)
    return w.mul(scale, axis=0)


@dataclass
class RiskGuard:
    """纸面交易 / 实盘用：每笔订单下单前调用 check_order，每次结算调用 record_pnl。"""

    capital_usd: float
    limits: RiskLimits = DEFAULT_LIMITS
    _day: str | None = field(default=None, init=False)
    _day_pnl: float = field(default=0.0, init=False)
    halted: bool = field(default=False, init=False)

    def record_pnl(self, ts: pd.Timestamp, pnl_usd: float) -> None:
        day = pd.Timestamp(ts).strftime("%Y-%m-%d")
        if day != self._day:
            self._day, self._day_pnl, self.halted = day, 0.0, False
        self._day_pnl += pnl_usd
        if self._day_pnl <= -self.capital_usd * self.limits.daily_loss_halt_pct / 100:
            self.halted = True

    def check_order(self, notional_usd: float, gross_after_usd: float) -> None:
        if self.halted:
            raise RiskViolation("当日亏损已触发停机")
        if abs(notional_usd) > self.limits.max_order_notional_usd:
            raise RiskViolation(f"单笔名义金额 {notional_usd:.0f} 超过上限 {self.limits.max_order_notional_usd:.0f}")
        if gross_after_usd > self.capital_usd * self.limits.max_gross_leverage:
            raise RiskViolation("下单后总杠杆超限")
