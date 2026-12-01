# 研究实验室 (12-research-lab)

## Intent

**研究实验室：回测引擎 + 风控层 + Agent 研究循环**

quant-lab 多 Agent 量化研究框架并入 stockbee，复用 stockbee 数据层。
统一回测引擎 + 硬性风控层 + Claude Code Agent 循环（调度、研究、数据、审核），
把策略从想法推进到纸面交易。第一个策略是 Polymarket 二元套利（YES+NO 最优卖价之和 < $1）。
任何代码不下单、不接触私钥或资金。

来源：issue #36

## Decisions

_暂无决策记录_

## Contracts

_暂无接口约定_

---
_所有 spec 状态: draft（需要 review 后升为 active）_
_spec.md 由 room-init 自动生成，specs/*.yaml 为源数据_
