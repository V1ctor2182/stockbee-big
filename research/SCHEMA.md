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

## nba_stats (raw layer, `data/raw/nba_stats/`, S3 `research/nba_stats/`)

- Source: stats.nba.com through `nba_api`. No account or key. It times out from the EC2 box (checked 2026-12-15), so the daily job runs on Victor's Mac.
- Collector: `src/stockbee/sports/nba_stats.py` (`--current-only` refreshes only the current season)
- Deployment: `BUCKET=<bucket> bash deploy/mac/install.sh` installs a LaunchAgent that runs at 06:00 local time. Log: `~/Library/Logs/quant-nba-stats.log`. A line with `FAILED AWS_LOGIN_EXPIRED` means `aws login` is needed.
- `gamelogs/<season>_<regular|playoffs>.csv.gz`: one row per player per game.
- `per_game/` and `totals/`: one row per player per season, from 1996-97 on.
- Each run overwrites the current season's files. Finished seasons are not touched.
