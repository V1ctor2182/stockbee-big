"""统一绩效指标。

periods_per_year 是一年的交易日数，只用来把日收益的波动和夏普年化：
加密市场和预测市场 365，美股 252。年化收益按日历天数 / 365 复利，与市场无关。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CRYPTO_PERIODS_PER_YEAR = 365
US_EQUITY_PERIODS_PER_YEAR = 252


def summarize(equity: pd.Series, periods_per_year: int = CRYPTO_PERIODS_PER_YEAR) -> dict:
    """equity：以资金占用为基数的资金曲线（起点 1.0），索引为时间戳。

    先按日历日取每日收盘值，没有 bar 的日子（周末、休市）被丢掉，
    所以日线美股得到的是逐交易日收益，配 periods_per_year=252。
    """
    daily = equity.resample("1D").last().dropna()
    rets = daily.pct_change().dropna()
    days = max((equity.index[-1] - equity.index[0]).total_seconds() / 86400, 1e-9)
    total = equity.iloc[-1] / equity.iloc[0] - 1
    ann = (1 + total) ** (365 / days) - 1 if total > -1 else -1.0
    root = np.sqrt(periods_per_year)
    vol = rets.std() * root if len(rets) > 1 else np.nan
    sharpe = rets.mean() / rets.std() * root if len(rets) > 1 and rets.std() > 0 else np.nan
    dd = equity / equity.cummax() - 1
    losing = (rets < 0).astype(int)
    streak = losing.groupby((losing != losing.shift()).cumsum()).cumsum().max() if len(rets) else 0
    out = {
        "天数": round(days, 1),
        "总收益%": round(total * 100, 2),
        "年化%": round(ann * 100, 2),
        "年化波动%": round(vol * 100, 2) if pd.notna(vol) else None,
        "夏普": round(sharpe, 2) if pd.notna(sharpe) else None,
        "最大回撤%": round(dd.min() * 100, 2),
        "最差单日%": round(rets.min() * 100, 2) if len(rets) else None,
        "盈利日占比%": round((rets > 0).mean() * 100, 1) if len(rets) else None,
        "最长连亏天数": int(streak),
    }
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) and k != "最长连亏天数" else v) for k, v in out.items()}
