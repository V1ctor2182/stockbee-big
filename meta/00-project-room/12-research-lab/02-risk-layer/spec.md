# 风控层 (02-risk-layer)

## Intent

**硬性风控层，只能由负责人修改**

src/stockbee/research/risk.py：RiskLimits、clip_weights（回测）、RiskGuard（纸面交易和实盘）。
回测、纸面交易和实盘用同一套限制。Agent 不能编辑它（.claude/settings.json deny 规则）。
测试：tests/research/test_risk.py。

来源：issue #36

## Decisions

_暂无决策记录_

## Contracts

_暂无接口约定_

---
_所有 spec 状态: active_
_spec.md 由 room-init 自动生成，specs/*.yaml 为源数据_
