from __future__ import annotations

import numpy as np
import pandas as pd

from stockbee.research.backtest import run_backtest

OOS_START = "2026-07-01"
PARAMS = {"lookback_hours": 72, "entry_rate": 0.0001, "leg_weight": 0.5}
N_TRIALS = 1


def load_data(seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """合成一年的小时级数据：现货随机游走，永续 = 现货 × (1 + 小幅基差)，资金费率在正负区间切换。"""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=365 * 24, freq="1h", tz="UTC")
    spot = 60_000 * np.exp(np.cumsum(rng.normal(0, 0.006, len(idx))))
    basis = rng.normal(0, 0.0003, len(idx))
    perp = spot * (1 + basis)
    regime = np.repeat(rng.choice([0.0002, 0.00005, -0.0001], size=len(idx) // (24 * 14) + 1, p=[0.5, 0.3, 0.2]), 24 * 14)[: len(idx)]
    funding = pd.Series(0.0, index=idx)
    is_funding_hour = idx.hour % 8 == 0
    funding[is_funding_hour] = regime[is_funding_hour] + rng.normal(0, 0.00003, is_funding_hour.sum())
    prices = pd.DataFrame({"spot": spot, "perp": perp}, index=idx)
    carry = pd.DataFrame({"spot": 0.0, "perp": -funding})
    return prices, carry


def signal(prices: pd.DataFrame, carry: pd.DataFrame, lookback_hours: int, entry_rate: float, leg_weight: float) -> pd.DataFrame:
    funding = -carry["perp"]
    paid = funding[funding != 0]
    avg = paid.rolling(f"{lookback_hours}h").mean().reindex(prices.index).ffill().fillna(0.0)
    on = (avg > entry_rate).astype(float)
    return pd.DataFrame({"spot": on * leg_weight, "perp": -on * leg_weight}, index=prices.index)


def main() -> None:
    prices, carry = load_data()
    w = signal(prices, carry, **PARAMS)
    res = run_backtest(prices, w, carry=carry, fee_bps=5, slippage_bps=2)
    ins, oos = res.split(OOS_START)
    print("全样本", res.stats)
    print("样本内", ins)
    print("样本外", oos)
    print(f"换手次数 {int((res.turnover > 0).sum())}，参数试验次数 {N_TRIALS}")


if __name__ == "__main__":
    main()
