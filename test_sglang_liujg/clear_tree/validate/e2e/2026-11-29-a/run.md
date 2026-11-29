# ClearTree 预热门禁修正后的实机复跑

## 事先

- `2026-11-29-a` 在独立目录复跑。运行时锁定 `00ea5c44c4d6ba00c05d64fd0aea13771a0da8b6`，不纳入未提交的单测或运行时修改。场次脚本及历史辅助脚本复制后只从本场入口执行，旧日志只用于门禁回放。沿用 [2026-11-28-d](../2026-11-28-d/run.md) 的数据、顺序和两份拟合，一格一次，不是 ABAB 或同条件重复。
- RTX 3090 卡 0 Draft：2B W8A8 INT8、TP1、page 1、`triton`/`triton_attn`、静态内存 0.6、容量 64；910c 卡 2/3 Target：32B、TP2、page 128、`ascend`/`ascend_attn`、静态内存 0.8、容量 65。最大请求数 4、捕图 batch 1/2/4、W/深度/steps 为 8，ClearTree τ=0.5，默认 W/K 候选；账本、bonus、KV reuse 开，Draft 独开 lookahead，接受比半衰期 1000。
- 双端预检；按提交窄同步 ClearTree 源码及 Target 两份共享 Python 文件，结束后恢复共享文件。两份 schema 5 拟合原位复用，`SGLANG_CLEAR_AUTO_PREFIT=0`，不得写盘或重拟合。每块先启动 Draft，再启动 Target；双端 HTTP、捕图、同会话 FIT `ready/ready` 和启动 verify 图预热完成才放行。Target tree FIA / overlap / warmup 开，baked KV 关。每块须预热 90 个非解码验证图键，独立于 21 条捕图形状。仅在 Greedy 和 RPD 间重启双端一次；RPD τ=0.4 只在 Target 开启。
- 每轮沿用上场原序 100 条，温度 0、预算 1024、速率 `inf`、超时 600 秒、`--skip-metrics`。每轮客户端预热首条并 flush，二者不计正式用时。对比启动预热、早期验证及正式吞吐，单轮结果不推断可重复收益。

| 轮次 | 数据集 | 验证 | 并发 | 第几次 | 阶段 |
|---|---|---|---:|---:|---|
| 01 | RSTeller | Greedy | 1 | 1 | 正式 |
| 02 | RSTeller | Greedy | 4 | 1 | 正式 |
| 03 | WaterCaption | Greedy | 1 | 1 | 正式 |
| 04 | WaterCaption | Greedy | 4 | 1 | 正式 |
| 05 | RSTeller | RPD τ=0.4 | 1 | 1 | 正式 |
| 06 | RSTeller | RPD τ=0.4 | 4 | 1 | 正式 |
| 07 | WaterCaption | RPD τ=0.4 | 1 | 1 | 正式 |
| 08 | WaterCaption | RPD τ=0.4 | 4 | 1 | 正式 |

> 归档说明：门禁回放所用的原始 Target 日志已随旧场次删除，仅保留本场已封存的[回放结果](raw/warmup-gate-replay.txt)。

## 结果

**通过。** 8/8 轮、800/800 请求成功，响应 ID 全部唯一，无 fallback。每轮的客户端预热后均收到双 rank flush 确认与 HTTP 200。

| 轮次 | 负载 | 验证 | 并发 | 成功 | 输出 token | 正式 wall (s) | 吞吐 (tok/s) | 接受 token / Draft token | 吞吐较 28-d | 1.5× 限幅样本 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 | RSTeller | Greedy | 1 | 100/100 | 46,538 | 787.295 | 59.111 | 35,764 / 87,456 = 40.89% | +0.07% | 389 |
| 02 | RSTeller | Greedy | 4 | 100/100 | 46,300 | 289.898 | 159.711 | 33,322 / 104,864 = 31.78% | −0.31% | 142 |
| 03 | WaterCaption | Greedy | 1 | 100/100 | 29,290 | 582.728 | 50.264 | 23,011 / 51,472 = 44.71% | −1.19% | 266 |
| 04 | WaterCaption | Greedy | 4 | 100/100 | 29,629 | 261.359 | 113.365 | 21,800 / 63,656 = 34.25% | +1.45% | 113 |
| 05 | RSTeller | RPD τ=0.4 | 1 | 100/100 | 44,331 | 689.790 | 64.267 | 34,966 / 76,024 = 45.99% | +0.86% | 317 |
| 06 | RSTeller | RPD τ=0.4 | 4 | 100/100 | 44,341 | 258.720 | 171.386 | 33,226 / 89,984 = 36.92% | +0.93% | 185 |
| 07 | WaterCaption | RPD τ=0.4 | 1 | 100/100 | 28,838 | 532.577 | 54.148 | 23,314 / 45,432 = 51.32% | −0.64% | 406 |
| 08 | WaterCaption | RPD τ=0.4 | 4 | 100/100 | 28,783 | 243.334 | 118.286 | 21,965 / 55,648 = 39.47% | +0.12% | 148 |

- **预热门禁：** 完整旧 Target 日志经实际 `awk` 筛选后正确返回 90 键，忽略了 `server_args`；在线门禁与离线验收均拒绝 9 个故障样例。实机 [Greedy](raw/greedy/target-warmup.json) 和 [RPD](raw/rpd/target-warmup.json) 均通过门禁，`baked=0 tree=90`，预热分别为 11.059 和 12.201 秒。每块两 rank 的 bucket 一致，Draft/Target 捕图分别为 38/21 个形状，batch 1/2/4；Draft 不捕获超容量的 `(4,65)`。
- **拟合与正式日志：** 两份原位 schema 5 拟合的哈希始终匹配封存值，没有重拟合或写回。同会话 TP0/TP1 的 FIT 均为 `ready/ready`、`run=null`。正式日志按 Target 本地 flush 边界归属，42,674 条 `t_verify` 都走 graph；RPD 为 `npu_sr_host_v1`，4 轮均有有效晚到掩码。124,802 个可比较的 Draft 层样本中，1,966 个记录 1.5× 限幅（Greedy 910、RPD 1,056）；没有超阈值却未记录限幅的可比较样本。
- **切换与清理：** Greedy 清理后，第一次 RPD 命令发现三份辅助脚本在冻结后改动，在启动进程或发流量前中止。恢复为 Greedy 所用的原始字节后，26 项哈希全部通过，原清单未改写；随后只启动一次 RPD，未重复正式轮。见 [拦截记录](raw/sync/rpd-prelaunch-hash-drift.txt) 与 [恢复记录](raw/sync/rpd-prelaunch-recovery.txt)。两块结束均无本场存活进程，端口与设备释放，原隧道身份未变；[两份 Target 共享文件](raw/sync/shared-target-restored.json) 的内容和元数据与备份一致。三场历史原始清单复核通过。
- **对比与边界：** 同数据、同顺序配对，吞吐较 [28-d](../2026-11-28-d/run.md) 变化 −1.19% 至 +1.45%；每格仅一次，不宣称稳定性能收益。启动耗时和正式阶段早期样本见 [汇总](summary.json)，不与正式 wall 混算。本场不覆盖重拟合、质量等价、BLEU/ROUGE 或重复性。

从仓库根目录使用本场工具，预热回放与实机阶段依次执行 `replay_warmup.py`、冻结并校验 `raw/sync/execution-script-hashes.txt`，然后 `execute.py setup`、`sync`、`greedy`、`rpd`、`restore`。双端服务参数见 [`server.sh`](tools/server.sh)，客户端参数见 [`run-client.sh`](tools/run-client.sh)。`review.py`（8/8）、`accept.py`（两块均通过）及 `seal.py` 均返回 0；26 项执行输入和 [151 个原始产物](raw/SHA256SUMS) 全部通过 SHA-256 校验。详见 [验收](checks.json)、[回放证据](raw/warmup-gate-replay.txt) 与 [汇总](summary.json)。
