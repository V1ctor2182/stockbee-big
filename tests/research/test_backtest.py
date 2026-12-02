import numpy as np
import pandas as pd
import pytest

from stockbee.research.backtest import run_backtest

IDX = pd.date_range("2026-01-01", periods=48, freq="1h", tz="UTC")


def test_no_lookahead():
    p = pd.DataFrame({"a": np.where(np.arange(48) >= 10, 110.0, 100.0)}, index=IDX)
    w = pd.DataFrame({"a": np.where(np.arange(48) >= 10, 1.0, 0.0)}, index=IDX)
    res = run_backtest(p, w)
    assert res.equity.iloc[-1] == pytest.approx(1 - 0.0007)


def test_costs_charged_on_turnover():
    p = pd.DataFrame({"a": 100.0}, index=IDX)
    w = pd.DataFrame({"a": 1.0}, index=IDX)
    res = run_backtest(p, w, fee_bps=5, slippage_bps=5)
    assert res.equity.iloc[-1] == pytest.approx(1 - 0.001)


def test_carry_short_perp_earns_positive_funding():
    p = pd.DataFrame({"perp": 100.0}, index=IDX)
    w = pd.DataFrame({"perp": -1.0}, index=IDX)
    funding = pd.DataFrame({"perp": 0.0001}, index=IDX)
    res = run_backtest(p, w, carry=-funding)
    assert res.equity.iloc[-1] > 1.0


def test_zero_cost_rejected():
    p = pd.DataFrame({"a": 100.0}, index=IDX)
    with pytest.raises(ValueError):
        run_backtest(p, p * 0, fee_bps=0)


def test_periods_per_year_reaches_every_summary():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2025-01-01", periods=300)
    p = pd.DataFrame({"spy": 100 * np.cumprod(1 + rng.normal(0, 0.01, len(idx)))}, index=idx)
    w = pd.DataFrame({"spy": 1.0}, index=idx)
    crypto = run_backtest(p, w)
    equity = run_backtest(p, w, periods_per_year=252)
    shrink = np.sqrt(252 / 365)
    assert equity.stats["年化波动%"] == pytest.approx(crypto.stats["年化波动%"] * shrink, abs=0.02)
    assert equity.stats["年化%"] == crypto.stats["年化%"]
    oos_crypto, oos_equity = crypto.split("2025-09-01")[1], equity.split("2025-09-01")[1]
    assert oos_equity["年化波动%"] == pytest.approx(oos_crypto["年化波动%"] * shrink, abs=0.02)
