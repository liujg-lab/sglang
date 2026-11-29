# ClearTree 续层比率对照

## 事先

- `2026-11-29-b` 在独立目录对照续层决策的增益比。运行时锁定 `f5390c6a71ef2b7a764feb771c9131fb47aa6d48`，另加未提交的 `SGLANG_CLEAR_GAIN_RATIO=1` 开关；该开关和本场工具一起冻结哈希，不另建 commit。场次脚本从 [2026-11-29-a](../2026-11-29-a/run.md) 复制后只从本场入口执行。一格一次，不是 ABAB 或同条件重复。
- RTX 3090 卡 0 Draft：2B W8A8 INT8、TP1、page 1、`triton`/`triton_attn`、静态内存 0.6、容量 64；910c 卡 2/3 Target：32B、TP2、page 128、`ascend`/`ascend_attn`、静态内存 0.8、容量 65。最大请求数 4、捕图 batch 1/2/4、W/深度/steps 为 8，ClearTree τ=0.5，默认 W/K 候选；账本、bonus、KV reuse 开，Draft 独开 lookahead，接受比半衰期 1000。两端都是 Greedy。
- 旧的 `clear_tree_fit.json`、`clear_tree_fit.rpd.json` 及 bak 在同步前移到本场 `raw/sync/prior-fits/`。两块都重新预拟合，块内不重启。公式块结束后把新拟合移到 `raw/formula/parked-fits/`，固定块再预拟合一次。不设置 `SGLANG_CLEAR_AUTO_PREFIT=0`。固定块只在 Draft 导出 `SGLANG_CLEAR_GAIN_RATIO=1`。每块先启动 Draft，再启动 Target；`no fit file`、一次写盘、`prefit driver finished state=ready`、捕图和 90 个非解码验证图预热完成才放行。
- 只跑 RSTeller，沿用上场原序 100 条，温度 0、预算 1024、速率 `inf`、超时 600 秒、`--skip-metrics`。每轮客户端预热首条并 flush，二者不计正式用时。每格一次，不把吞吐差写成稳定收益。

| 轮次 | 数据集 | 验证 | 续层比率 | 并发 | 第几次 | 阶段 |
|---|---|---|---|---:|---:|---|
| 01 | RSTeller | Greedy | min(1, (A+3)/(P+3)) | 1 | 1 | 正式 |
| 02 | RSTeller | Greedy | min(1, (A+3)/(P+3)) | 4 | 1 | 正式 |
| 03 | RSTeller | Greedy | 固定 1.0 | 1 | 1 | 正式 |
| 04 | RSTeller | Greedy | 固定 1.0 | 4 | 1 | 正式 |

## 结果

**通过。** 4/4 轮、400/400 请求成功，无 fallback。每轮客户端预热后，flush 均为双 rank 与 HTTP 200。每格一次。

| 轮次 | 续层比率 | 并发 | 成功 | 输出 token | 正式 wall (s) | 吞吐 (tok/s) | 接受 token / Draft token | 相对同并发公式块 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 01 | min(1, (A+3)/(P+3)) | 1 | 100/100 | 45,724 | 780.085 | 58.614 | 35,020 / 86,920 = 40.29% | — |
| 02 | min(1, (A+3)/(P+3)) | 4 | 100/100 | 46,226 | 288.191 | 160.401 | 33,292 / 104,592 = 31.83% | — |
| 03 | 固定 1.0 | 1 | 100/100 | 45,078 | 767.416 | 58.740 | 34,909 / 82,512 = 42.31% | +0.21% |
| 04 | 固定 1.0 | 4 | 100/100 | 46,069 | 290.188 | 158.756 | 33,827 / 99,000 = 34.17% | −1.03% |

- **预热与捕图：** 两块都是 `baked=0 tree=90`，预热 11.111 秒和 12.196 秒。Draft/Target 捕图 38/21，batch 1/2/4；Draft 不捕获 `(4,65)`。
- **拟合：** 两块都是一次写 `clear_tree_fit.json`、FIT `ready/prefit`、schema 5、fingerprint `babb423d`、H 90、层 18。公式块 `939667376b51614c2209b5c376739ccdbec457f84b4d35acb30e9b75856880e8`，固定块 `3ee6c80e7769b0f8db3c071f179e7e35043a4cbb0772b38ea2873e6b4395a23c`。两份哈希不同。同步前 Draft 的旧 `clear_tree_fit.json` 与 `.rpd.json` 在 `raw/sync/prior-fits/draft/`；Target 侧这些文件均为 `ABSENT`，bak 两端都是 `ABSENT`。
- **续层比率与树深：** 固定块只打了一次 pin，写盘后的非 prefit `d_round.gain_ratio` 共 13,681 条，全部是 1.0。公式块没有 pin，14,416 条里最小 0.705、最大 1.0，有小于 1 的值。树深 1 到 7 的次数，公式块是 70、538、2,398、2,568、4,007、2,322、2,513，均值 4.87；固定块是 17、272、987、1,885、4,172、2,827、3,521，均值 5.37。这组次数含每轮客户端预热，不计入正式 wall。
- **清理：** 两块结束时本场 session 已停，端口和设备空闲，两条既有 `ssh -N` 的身份未变。归档检查的 `clear_tree_fit*` 会命中源码 `clear_tree_fit.py`；同步期间两端容器临时把这个查找收窄到拟合 json，同步结束后已删除，冻结字节没有改。
- **边界：** 并发 1 的固定块吞吐比公式块高 0.21%，并发 4 低 1.03%。每格一次，不把这个差写成稳定收益。本场不覆盖 RPD、质量分数或重复试验。

从仓库根目录使用本场工具，依次执行 `execute.py setup`、`sync`、`formula`、`fixed`、`restore`。`review.py`（4/4）和 `accept.py`（两块均通过）返回 0，[117 个原始产物](raw/SHA256SUMS)已封存。详见 [验收](checks.json) 与 [汇总](summary.json)。
