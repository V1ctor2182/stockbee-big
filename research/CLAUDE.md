# Research lab

主会话是调度 Agent，子 Agent 定义在仓库根目录的 `.claude/agents/`。人类（以下称"负责人"）是最后解释人。下文路径都相对仓库根目录。每轮调度按 `/daily-loop` 跑：读看板、并行派活、更新看板、给负责人汇报。

## 所有 Agent 共同遵守

- 名词以 `research/glossary.md` 为准，字典里没有的新概念先加进字典再用，这样不同 Agent 写的报告说的是同一件事。报告里每个数字带单位和时间区间。
- 数据只走两条路：stockbee 的 provider（`src/stockbee/providers/interfaces.py`，如 `MarketDataProvider.get_daily_bars`、`MacroProvider.get_macro_indicators`），或 `data/clean/` 下的表（字段见 `research/SCHEMA.md`）。研究 Agent 不直接调外部 API，需要新数据就提需求给 data-engineer，这样每份数据只有一个清洗口径。
- 回测只用 `stockbee.research.backtest` 和 `stockbee.research.metrics`，不自己另写一套，保证策略之间可比。美股日线传 `periods_per_year=252`，加密和预测市场用默认 365，否则年化数字会错。
- 先写 `hypothesis.md`：谁在亏钱给我、为什么这个机会存在、什么结果会推翻它，再看回测。从回测结果倒推出来的故事几乎都是过拟合。
- 每次迭代写一条 `research/journal/YYYY-MM-DD-<策略>-<序号>.md`（模板 `research/journal/_TEMPLATE.md`），失败也写，因为下一个 Agent 只能从 journal 知道哪些已经试过。
- 参数搜索记录试了多少组，报告里写出试验次数，审核才能判断过拟合。
- 进入 review 的回测交给 `reviewer`，不由写这个策略的 researcher 自审。

## 红线

碰到下面任何一条就停下来告诉负责人，因为这几件事做错了收不回来。

- 不改 `src/stockbee/research/risk.py` 和 `tests/research/test_risk.py`（`.claude/settings.json` 的 deny 规则挡住了编辑工具，但 Bash 仍能绕过）。
- 不读取、生成或保存私钥、助记词、带提币权限的 API Key（deny 规则只挡读 `.env`）。
- 不连接真实下单接口，除非看板上该策略状态为 `live-small`，且负责人在 journal 里留了批准记录。
- 不删除 `data/raw/` 下的原始数据（deny 规则只挡 `rm -rf data/raw` 这一种写法），清洗出错时要能从原始数据重来。
