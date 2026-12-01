# 策略看板

阶段：idea → research → backtest → review → paper → live-small → scaled / killed

| 策略 | 阶段 | 一句话逻辑 | 最新关键数字 | 负责 Agent | 下一步 | 更新日期 |
| --- | --- | --- | --- | --- | --- | --- |
| example_funding_carry | backtest | 现货多 + 永续空，吃正资金费率 | 合成数据示例，仅用于验证框架 | researcher | 换成真实资金费率数据 | 2026-12-01 |
| polymarket_binary_arb | research | YES+NO 卖价和 < 1 美元时两边 FOK 买入 | 20 分钟 43,056 个时刻，卖价和 < 1 共 0 次 | data-engineer | 改用 WebSocket，美股交易时段采 2 小时以上 | 2026-12-01 |
