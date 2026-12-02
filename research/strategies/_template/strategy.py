from __future__ import annotations

import pandas as pd

from stockbee.research.backtest import run_backtest
from stockbee.research.metrics import CRYPTO_PERIODS_PER_YEAR

OOS_START = "2026-01-01"
PARAMS = {}
N_TRIALS = 0
PERIODS_PER_YEAR = CRYPTO_PERIODS_PER_YEAR


def load_data() -> tuple[pd.DataFrame, pd.DataFrame | None]:
    raise NotImplementedError


def signal(prices: pd.DataFrame, carry: pd.DataFrame | None, **params) -> pd.DataFrame:
    """返回目标权重，只能使用每个时刻及以前的数据。"""
    raise NotImplementedError


def main() -> None:
    prices, carry = load_data()
    w = signal(prices, carry, **PARAMS)
    res = run_backtest(prices, w, carry=carry, periods_per_year=PERIODS_PER_YEAR)
    ins, oos = res.split(OOS_START)
    print("全样本", res.stats)
    print("样本内", ins)
    print("样本外", oos)


if __name__ == "__main__":
    main()
