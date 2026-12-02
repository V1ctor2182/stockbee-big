# 回测引擎 (01-backtest-engine)

## Intent

**统一回测引擎 + 绩效指标**

src/stockbee/research/backtest.py 和 metrics.py：向量化、按 bar 结算的回测引擎。
引擎内部 shift(1) 防未来函数；手续费和滑点必须为正；periods_per_year 年化（美股 252，加密和预测市场 365）。
测试：tests/research/test_backtest.py。

来源：issue #36

## Decisions

_暂无决策记录_

## Contracts

_暂无接口约定_

---
_所有 spec 状态: active_
_spec.md 由 room-init 自动生成，specs/*.yaml 为源数据_
