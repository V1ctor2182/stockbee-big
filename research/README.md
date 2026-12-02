# Research lab：多 Agent 量化研究工坊

一个人 + 一群 Agent 的量化研究工坊，用 stockbee 的数据层。目标：一个想法从“逻辑成立”到“纸面交易”不超过 6 小时，每一轮都留下可复用的数据和结论。

## 角色

| 角色 | 由谁担任 | 职责 | 定义文件 |
| --- | --- | --- | --- |
| 最后解释人 | 你 | 批准上线、批准资金、审风控参数 | — |
| 调度 Agent | 主会话（Claude Code） | 维护看板、拆任务、派子 Agent、每天汇总 | `research/CLAUDE.md` |
| 研究 Agent | 子 Agent `researcher` | 写假设、跑回测、写报告，一个策略一个 | `.claude/agents/researcher.md` |
| 数据 Agent | 子 Agent `data-engineer` | 写采集器、清洗数据、维护数据字典 | `.claude/agents/data-engineer.md` |
| 审核 Agent | 子 Agent `reviewer` | 挑刺：未来函数、过拟合、成本假设 | `.claude/agents/reviewer.md` |

## 目录

```
research/CLAUDE.md                 调度 Agent 的规则（所有 Agent 都会读）
research/glossary.md               共用字典：特殊名词的唯一定义
research/board/BOARD.md            策略看板：每个策略的阶段和结论
research/journal/                  每次迭代一条记录（YYYY-MM-DD-<策略>-<序号>.md）
research/SCHEMA.md                 data/clean/ 下每张表的字段
research/strategies/_template/     新策略模板（hypothesis.md、strategy.py、report.md）
research/strategies/<name>/        每个策略一个目录
research/checklists/review.md      审核清单：不过不许进纸面交易
src/stockbee/research/backtest.py  统一回测引擎（含手续费、滑点、资金占用）
src/stockbee/research/metrics.py   统一绩效指标
src/stockbee/research/risk.py      硬性风控层：只能由你修改
src/stockbee/<来源>/               采集器，和 stockbee 其他数据模块一样带测试
data/raw/  data/clean/             原始数据 / 清洗后数据（不进 git）
tests/research/                    引擎和风控的测试
```

## 一个策略的生命周期

1. **idea**：在看板登记，写一句话逻辑（为什么有人会把钱留在桌上）。
2. **research**：研究 Agent 复制模板，写 `hypothesis.md`，先写清“什么结果会推翻假设”。
3. **backtest**：用 `stockbee.research.backtest` 跑，报告写进 `report.md`，含样本外结果。
4. **review**：审核 Agent 按 `research/checklists/review.md` 过一遍，结论写进报告。
5. **paper**：用实时数据跑、不下单，至少 7 天，对比回测。
6. **live-small**：你批准后小资金实盘，受 `src/stockbee/research/risk.py` 硬限制。
7. **killed / scaled**：任何一级失败就记录原因并归档，失败也是数据。

## 快速开始

```bash
./setup.sh                                                              # 建 .venv、装依赖
PYTHONPATH=src .venv/bin/python -m pytest -q tests/research             # 引擎与风控自测
PYTHONPATH=src .venv/bin/python research/strategies/example_funding_carry/strategy.py   # 跑示例策略（合成数据）
```

在 Claude Code 里：`/new-strategy <名字> <一句话逻辑>` 建新策略；`/daily-loop` 让调度 Agent 按看板派活。

## 红线

- Agent 不接触私钥、不持有提币权限的 Key，不修改风控层。`.claude/settings.json` 用权限规则直接禁止 Agent 编辑 `src/stockbee/research/risk.py`、`tests/research/test_risk.py` 和读取 `.env`。
- 没有你的明确批准，任何代码不得连接真实下单接口。
- 回测必须含手续费、滑点和样本外区间，否则报告无效。
