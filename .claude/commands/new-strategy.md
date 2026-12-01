---
description: 新建一个策略目录并登记到看板
argument-hint: <策略名 snake_case> <一句话逻辑>
---

新建策略：$ARGUMENTS（先读 `research/CLAUDE.md`）

1. 第一个参数是策略名，其余是一句话逻辑。
2. 复制 `research/strategies/_template/` 到 `research/strategies/<策略名>/`。
3. 在 `research/board/BOARD.md` 加一行，阶段 `idea`，更新日期为今天。
4. 派一个 `researcher` 子 Agent 写 `hypothesis.md`（只写假设，不跑回测），完成后把阶段改为 `research` 并向我汇报假设和证伪条件。
