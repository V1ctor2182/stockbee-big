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
