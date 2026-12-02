import pandas as pd
import pytest

from stockbee.research.risk import RiskGuard, RiskLimits, RiskViolation, clip_weights


def test_clip_gross_leverage():
    w = pd.DataFrame({"a": [1.0], "b": [-1.0], "c": [1.0]})
    out = clip_weights(w, RiskLimits(max_gross_leverage=2.0))
    assert out.abs().sum(axis=1).iloc[0] == pytest.approx(2.0)


def test_order_size_limit():
    g = RiskGuard(capital_usd=10_000, limits=RiskLimits(max_order_notional_usd=500))
    with pytest.raises(RiskViolation):
        g.check_order(600, 600)


def test_daily_loss_halt_and_reset():
    g = RiskGuard(capital_usd=10_000, limits=RiskLimits(daily_loss_halt_pct=2.0))
    g.record_pnl(pd.Timestamp("2026-01-01 10:00"), -250)
    with pytest.raises(RiskViolation):
        g.check_order(10, 10)
    g.record_pnl(pd.Timestamp("2026-01-02 00:00"), 0)
    g.check_order(10, 10)
