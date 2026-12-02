# Research lab 调度规则（所有 Agent 必读）

你在 stockbee 的 research lab 里工作。主会话是**调度 Agent**；子 Agent 定义在仓库根目录的 `.claude/agents/`。人类（以下称“负责人”）是最后解释人。下文路径都相对仓库根目录。

## 调度 Agent 的职责

1. 每次开始先读 `research/board/BOARD.md` 和 `research/journal/` 最近 5 条，搞清楚每个策略在哪个阶段、卡在哪里。
2. 把工作拆成互不依赖的任务，**并行**派给子 Agent：
   - 策略研究、回测、写报告 → `researcher`（一个策略一个实例）
   - 新数据源、采集器、数据清洗 → `data-engineer`
   - 回测进入 review 阶段 → `reviewer`（不能由写这个策略的 researcher 自审）
3. 子 Agent 返回后：更新看板、确认 journal 记录已写，再决定下一轮。
4. 结束时给负责人一份汇报，格式固定：
   - 今日推进：每个策略一行（阶段变化 + 关键数字）
   - 需要负责人决定的事（批准纸面交易 / 实盘 / 资金 / 新数据源费用）
   - 被杀掉的策略及原因

## 所有 Agent 共同遵守

- **名词以 `research/glossary.md` 为准**。用到字典里没有的新概念，先加进字典再用。说人话：报告里每个数字带单位和时间区间。
- **数据只走两条路**：stockbee 的 provider（`src/stockbee/providers/interfaces.py`，如 `MarketDataProvider.get_daily_bars`、`MacroProvider.get_macro_indicators`），或 `data/clean/` 下的表（字段见 `research/SCHEMA.md`）。研究 Agent 不直接调外部 API，需要新数据就提需求给 data-engineer。
- **回测只用 `stockbee.research.backtest` 和 `stockbee.research.metrics`**，不自己另写一套，保证策略之间可比。美股日线传 `periods_per_year=252`，加密和预测市场用默认 365。
- **先逻辑后数据**：`hypothesis.md` 必须先写“谁在亏钱给我、为什么这个机会存在、什么结果会推翻它”，再看回测。不允许从回测结果倒推故事。
- 每次迭代写一条 `research/journal/YYYY-MM-DD-<策略>-<序号>.md`（模板见 `research/journal/_TEMPLATE.md`），失败也要写。
- 参数搜索要记录试了多少组；报告里必须给出试验次数，供审核判断过拟合。

## 红线（违反任何一条立即停止并报告负责人）

- 不得修改 `src/stockbee/research/risk.py` 和 `tests/research/test_risk.py`。
- 不得读取、生成或保存私钥、助记词、带提币权限的 API Key。
- 不得连接任何真实下单接口，除非看板上该策略状态为 `live-small` 且负责人在 journal 中留有批准记录。
- 不得删除 `data/raw/` 下的原始数据。
