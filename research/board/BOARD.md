# 策略看板

阶段：idea → research → backtest → review → paper → live-small → scaled / killed

| 策略 | 阶段 | 一句话逻辑 | 最新关键数字 | 负责 Agent | 下一步 | 更新日期 |
| --- | --- | --- | --- | --- | --- | --- |
| example_funding_carry | backtest | 现货多 + 永续空，吃正资金费率 | 合成数据示例，仅用于验证框架 | researcher | 换成真实资金费率数据 | 2026-12-01 |
| polymarket_binary_arb | killed | YES+NO 卖价和 < 1 美元时两边 FOK 买入 | 2.29 小时 570 万次评估，卖价和最小 1.001；YES 卖价 = 1 − NO 买价，结构上不可能 | — | 归档 | 2026-12-01 |
| polymarket_multi_outcome_arb | research | 多选项事件各选项 YES 卖价和 < 1（或买价和 > 1）时全买 | 1.97 小时 60 个扣费后机会段，持续中位数 88–490 ms，净收益上限 $79 | data-engineer | 加 ≥250 ms 过滤，再采两个窗口 | 2026-12-01 |
