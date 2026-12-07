# 数据字典

每张 `data/clean/` 下的表一节（相对仓库根目录）。data-engineer 负责维护。走 stockbee provider 的数据不在这里登记，以 `src/stockbee/providers/interfaces.py` 为准。

## 表模板

- 表名：
- 来源：
- 频率：
- 时间范围：
- 字段：`ts`（UTC）、...（每个字段写单位）
- 已知缺口：
- 采集器：`src/stockbee/<来源>/...`
- 部署方式：

## kalshi（原始层，`data/raw/kalshi/<series>/`）

- 来源：Kalshi 公开 REST API `https://api.elections.kalshi.com/trade-api/v2`，不需要账号和 key。
- 采集器：`src/stockbee/prediction_markets/kalshi_collect.py backfill --series <S> --since <YYYY-MM-DD>`
- 部署方式：手动运行；中断后重跑会跳过已落盘的已结算市场。
- `markets.jsonl`：一行一个市场。`ticker`、`event_ticker`、`status`、`result`、`open_time` / `close_time` / `settlement_ts`（UTC ISO）、`volume`（合约张数）、`source`（`live` 或 `historical`）。
- `candles/<ticker>.jsonl`：`end_period_ts`（UTC 秒）、`yes_bid` / `yes_ask` / `price` 各含 `open/high/low/close`（美元，0–1）、`price.mean`、`volume`、`open_interest`（张）。周期 1、60 或 1440 分钟，默认 60。
- `trades/<ticker>.jsonl`：`trade_id`、`created_time`（UTC ISO，微秒）、`yes_price` / `no_price`（美元）、`count`（张，可带小数）、`taker_outcome_side`、`is_block_trade`。
- 时间范围：成交记录最早到 2021-06-30（2026-12-06 实测 `/historical/trades`）。老合约的系列代码可能不同，比如 2021 年芝加哥气温是 `HIGHCHI`，现在是 `KXHIGHCHI`，回补老数据要用老代码。`GET /historical/cutoff` 之前的数据走 `/historical/*`，之后走实时接口，采集器自动切换并按 `trade_id` / `end_period_ts` 去重。
- 已知缺口：**没有历史订单簿**，只能从现在开始录（见下一节）；没有逐笔报价，只有 1 分钟K线里的 bid/ask OHLC；拿不到别人的挂单和撤单。

## kalshi_books（原始层，`data/raw/kalshi_books/<UTC 日期>.jsonl`）

- 来源：`GET /markets/orderbooks`，每次最多 100 个市场。
- 采集器：`kalshi_collect.py books --series <S...> --interval 5 --duration <分钟>`
- 字段：`polled_at`（UTC）、`latency_ms`、`ticker`、`yes` / `no`：买单档位 `[价格美元, 张数]`，最优价在最后。YES 卖价 = 1 − NO 买价。
- 已知缺口：轮询有间隔，两次之间的变化看不到。WebSocket 推送需要 Kalshi API key，没接。

## polymarket（原始层，`data/raw/polymarket/<event slug>/`）

- 来源：Polymarket 公开接口，不需要账号和 key。市场列表走 Gamma `https://gamma-api.polymarket.com/events`（深翻页用 `/events/keyset`），价格历史走 CLOB `https://clob.polymarket.com/prices-history`，成交走 Data API v2 `https://data-api.polymarket.com/v2/trades`。
- 采集器：`src/stockbee/prediction_markets/polymarket_collect.py backfill --event <slug...> | --tag <slug> --since <YYYY-MM-DD> [--fidelity 1|60|1440]`
- 部署方式：手动运行；中断后重跑会跳过已落盘的已关闭市场。
- `markets.jsonl`：一行一个市场。`condition_id`、`question`、`slug`、`event_slug`、`outcomes`、`token_ids`（与 outcomes 一一对应）、`start` / `end`（UTC ISO，end 取实际关闭时间）、`closed`、`outcome_prices`（结算后 `["1","0"]` 这类）、`volume`（美元）、`neg_risk`、`version`（`v1` 为 CTF，`v2` 为 Protocol V2）。
- `prices/<token_id>.jsonl`：`t`（UTC 秒）、`p`（美元，0–1，Polymarket 图表用的价格）。默认 60 分钟一点。
- `trades/<condition_id>.jsonl`：`timestamp`（UTC 秒）、`token_id`、`outcome`、`outcome_index`、`side`（吃单方向）、`price`（美元）、`size`（份数）、`proxy_wallet`、`transaction_hash`。每笔成交只出现一次（吃单方那一行）。
- 时间范围：价格历史 1 分钟粒度实测能拿到 2023 年 1 月（2026-12-07 实测），按 15 天一段拉；`interval=max` 只给日线。成交只覆盖最近三年（Data API v2 文档写明；2023 年 5 月结束的市场实测返回空），更早的成交只能自己扫 Polygon 链上 `OrderFilled` 事件，旧的 Goldsky 公开 subgraph 已停用。
- 地区：`https://polymarket.com/api/geoblock` 对美国 IP 返回 `blocked: true`，只限制下单；以上读取接口在纽约实测都能用。
- 已知缺口：**没有历史订单簿**，只能从现在开始录（`collect.py` 轮询或 `ws_record.py` 公开 WebSocket，不需要 key）。价格历史不是逐笔报价，大市场的成交文件很大（2025 年 12 月议息会议一个事件 4 个市场，成交文件约 100 MB）。
