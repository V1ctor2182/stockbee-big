"""统一回测引擎（向量化、按 bar 结算）。

约定（防止未来函数）：
- weights 在 t 时刻的值，表示“用 t 及以前的信息决定、在 t 收盘后持有”的目标权重；
  它从 t 到 t+1 产生收益。引擎内部做 shift(1)，策略代码不要自己再 shift。
- 权重相对资金占用：0.5 表示用一半资金做多，-0.5 表示做空等值名义金额。
- carry：每个品种每根 bar 上“持有 1 单位多头权重”获得的额外收益率（如资金费率）。
  永续合约的资金费率为正时多头付费，所以传入 carry = -funding_rate。
- 成本：每次换手按 |Δ权重| ×（手续费 + 滑点）扣除。
- periods_per_year：年化用的每年交易日数，美股传 252，加密和预测市场用默认 365。
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .metrics import CRYPTO_PERIODS_PER_YEAR, summarize
from .risk import DEFAULT_LIMITS, RiskLimits, clip_weights


@dataclass
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    weights: pd.DataFrame
    turnover: pd.Series
    stats: dict
    periods_per_year: int = CRYPTO_PERIODS_PER_YEAR

    def split(self, cutoff: str) -> tuple[dict, dict]:
        t = pd.Timestamp(cutoff, tz=self.equity.index.tz)
        ins = self.equity[self.equity.index < t]
        oos = self.equity[self.equity.index >= t]
        n = self.periods_per_year
        return summarize(ins / ins.iloc[0], n), summarize(oos / oos.iloc[0], n)


def run_backtest(
    prices: pd.DataFrame,
    weights: pd.DataFrame,
    *,
    fee_bps: float = 5.0,
    slippage_bps: float = 2.0,
    carry: pd.DataFrame | None = None,
    limits: RiskLimits = DEFAULT_LIMITS,
    periods_per_year: int = CRYPTO_PERIODS_PER_YEAR,
) -> BacktestResult:
    if fee_bps <= 0 or slippage_bps <= 0:
        raise ValueError("手续费和滑点必须为正：零成本回测无效")
    cols = list(weights.columns)
    prices = prices[cols].sort_index()
    weights = clip_weights(weights.reindex(prices.index).ffill().fillna(0.0), limits)

    held = weights.shift(1).fillna(0.0)
    asset_ret = prices.pct_change().fillna(0.0)
    pnl = (held * asset_ret).sum(axis=1)
    if carry is not None:
        pnl += (held * carry.reindex(prices.index)[cols].fillna(0.0)).sum(axis=1)

    turnover = weights.diff().abs().sum(axis=1)
    turnover.iloc[0] = weights.iloc[0].abs().sum()
    cost = turnover * (fee_bps + slippage_bps) / 1e4
    rets = pnl - cost
    equity = (1 + rets).cumprod()
    return BacktestResult(
        equity, rets, weights, turnover, summarize(equity, periods_per_year), periods_per_year
    )
