# ClearTree 在线停层与验证预算

## 事先

- `2026-12-01-e` 在 `cc5c83482cd4b48354401182ac65fa2192497baa` 上先做一次贪心预拟合，再跑消融 1 的五格在线配置。每格一次，不是 ABAB，也不是同条件重复。不改 ClearTree 实现，不改论文稿。脚本只从本场 `tools/` 执行。
- Draft 是 RTX 3090 卡 0 上的 Qwen3-VL-2B-Instruct-W8A8-INT8，TP 1、page 1、`triton`/`triton_attn`、静态内存 0.6、容量 64。Target 是 NPU 卡 2 和 3 上的 Qwen3-VL-32B-Instruct，TP 2、page 128、`ascend`/`ascend_attn`、静态内存 0.8、容量 65。`--max-running-requests 4`，捕图 batch 1、2、4，`--clear-tree-width 8`。两端都是 `--clear-tree-tau 0.5`、`--clear-tree-max-depth 8`、`--speculative-num-steps 8`。不传 `--clear-tree-widths` 和 `--clear-tree-ks`。贪心，传 `--speculative-verify-mode greedy`，不传 RPD。
- 两端打开账本、KV reuse、bonus。Draft 另开 lookahead、`SGLANG_CLEAR_TARGET_BACKEND=npu`、接受比半衰期 1000、`SGLANG_CLEAR_FREEZE_W=1`。Target 打开 FIA、update overlap 和图预热，`BAKED_KV=0`，lookahead 关闭。不设置 `LOCK_K`、`INIT_W`、`PRICE_SCALE`、接受率分档、`ACCEPT_PER_REQUEST`、`GAIN_RATIO`、`WPAIR`、`H_CURVE`、`LAYER_*`、`DEFER_CLOSE`、`FORK`。
- 00 不设 `SGLANG_CLEAR_AUTO_PREFIT`。同步前把两端包目录里的 `clear_tree_fit*.json` 和 `.tmp` 挪到本场 `raw/sync/prior-fits/`，记下 sha256，不删除。放行条件是贪心路径打过 `no fit file`，Target 一次 `prefit driver finished state=ready`，Draft 只写一次 `clear_tree_fit.json`，捕图 batch 1、2、4 都出现，验证图预热完成。不发正式客户端。写完后停掉这对进程。
- 01–05 的 Target 设 `SGLANG_CLEAR_AUTO_PREFIT=0`，装入 00 写下的那份文件。放行要看到参与 rank 的 `fit_state` 为 ready，且没有 `prefit started`、没有 `wrote fit file`。五格结束时 sha256 必须与 00 写完后相同。Draft 每格重启，Target 保持这一次启动。`spec_shape_mismatch` 停止，不把该格并进结果。`exclude_reason` 含 `target_fallback` 也停这一格。`k_mode == "fallback"` 只计数，不停；Draft 回退计划写入的字面量 `fallback` 也不停格。
- 三组都带 `FREEZE_W=1`。解耦在线另设 `SGLANG_CLEAR_STOP_PRESET_K=1`，日志是 `stop=preset_k`。联合在线（整批同进同停）另设 `SGLANG_CLEAR_GROW_WHOLE_BATCH=1`，日志是 `group=whole_batch`，只跑并发 4。联合在线不设这两项，日志是 `stop=joint group=select`。完整开关行还含 `frozen=True init=flat rho=1.0`。
- 客户端在 NPU 容器里打 Target 的 HTTP，用 RSTeller 正式集 `test_RSTeller_ar_qwen3-vl-32B.json`。温度 0，速率 `inf`，超时 600 秒，预算 1024，100 条，`--flush-cache`，`--skip-metrics`。客户端内部预热和 flush 不计正式吞吐。flush 要看到 TP0 和 TP1 的 `Cache flushed successfully`，以及一次 HTTP 200。
- 01–05 不用「最后一次 `wrote fit file` 之后」切正式轮。这些日志里没有这条记录。正式请求的 id 是服务端 `meta_info.id`，jsonl 里在 `response_meta_info.id`。一条 `d_round` 只有在 `rids` 非空、且每一个都属于该格正式 id 时才计入。并发 4 若同一轮混有预热请求和正式请求，整轮丢弃。不用时间戳对齐。归属切完后，指标只使用未排除、且 `prefit` 不为真的轮。排除轮即使 rid 都属于正式请求，也不进速率和均值，`k_mode` 为 null 不记失败。
- 平均树深用 `e_rid.depth` 按请求取均值，每个计入轮的每条 `e_rid` 是一个样本。不用 `d_round.tree_depth`。平均 K、建树（`layer_wall_ms`）、H（`hold_ms`）、Q（`q_ms`）是这些轮的均值。
- 末层未入窗按「请求 × 轮」统计。每一条有非空 `mass_d` 的 `e_rid` 看 `mass_d[-1] == 0`。`mass_d` 的长度等于该请求的树深，所以 `[-1]` 是末层。`mass_d` 缺失或为空的行单独计数，不记成未入窗。
- 主指标：并发 1 用客户端 Decode tok/s，并发 4 用 Output tok/s (wall)。解码轮速率是上述轮的 `price_tokens` 之和除以 `price_ms` 之和，再换算成 token/s。接受量是这些轮 `d_round.accepted` 的均值，已经是整批之和。`accepted` 不含额外 token，也不算下一包里已经离开的请求；`price_tokens` 含额外 token。
- 未排除正式轮记录 `k_mode` 为 `value`、`probe`、`tau`、`fallback` 的条数。12 个 K 探测轮应留在预热里。正式轮里若仍有 `probe` 或 `tau`，照实记，不改记成失败。宽度按平表核对：`b=1` 为 8，`b>=2` 为 4。树深不超过该请求的 `depth_cap`，不要求等于某个固定 D。
- 只停本场 session。清理后端口释放、卡 0 与卡 2/3 空闲、原隧道身份未变。

| 轮次 | 阶段 | 配置 | 并发 | 条数 | 预算 | 第几次 |
|---|---|---|---:|---:|---:|---:|
| 00 | 预拟合 | 联合在线 | 不发正式请求 | 0 | — | 1 |
| 01 | 正式 | 解耦在线 | 1 | 100 | 1024 | 1 |
| 02 | 正式 | 联合在线 | 1 | 100 | 1024 | 1 |
| 03 | 正式 | 解耦在线 | 4 | 100 | 1024 | 1 |
| 04 | 正式 | 联合在线（整批同进同停） | 4 | 100 | 1024 | 1 |
| 05 | 正式 | 联合在线 | 4 | 100 | 1024 | 1 |

## 结果

**通过。** 五格都是正式 100 条各一次。正式轮只计 rid 全部属于客户端 `response_meta_info.id` 的未排除 `d_round`；混有预热请求的轮整轮不计。
接受量是 `d_round.accepted` 的轮均值，不含额外 token，也不算下一包里已经离开的请求。解码轮速率的分子是 `price_tokens`，含额外 token。

| 轮次 | 并发 | 配置 | 主指标（token/s） | 解码轮速率（token/s） | 接受量（token/轮） | 平均树深 | 平均 K | 末层未入窗占比 | 建树（ms/轮） | H（ms/轮） | Q（ms/轮） |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 | 1 | 解耦在线 | 60.27 | 60.47 | 3.06 | 4.34 | 25.81 | 0.009% | 17.17 | 43.20 | 3.56 |
| 02 | 1 | 联合在线 | 60.21 | 60.38 | 3.29 | 5.06 | 29.09 | 0.000% | 20.45 | 43.84 | 3.53 |
| 03 | 4 | 解耦在线 | 161.04 | 168.48 | 9.32 | 3.85 | 11.20 | 4.016% | 17.96 | 47.83 | 5.97 |
| 04 | 4 | 联合在线（整批同进同停） | 160.82 | 168.33 | 10.22 | 4.70 | 13.65 | 8.070% | 21.04 | 50.04 | 5.74 |
| 05 | 4 | 联合在线 | 159.05 | 165.96 | 10.00 | 4.55 | 13.40 | 4.109% | 21.29 | 49.85 | 5.62 |

- 01：测得轮 11100，混轮丢弃 0，`k_mode` {"value": 11100}，末层样本 11100，`mass_d` 缺失 0。
- 02：测得轮 10595，混轮丢弃 0，`k_mode` {"value": 10595}，末层样本 10595，`mass_d` 缺失 0。
- 03：测得轮 3334，混轮丢弃 0，`k_mode` {"probe": 16, "tau": 3, "value": 3315}，末层样本 12949，`mass_d` 缺失 0。
- 04：测得轮 3114，混轮丢弃 0，`k_mode` {"probe": 16, "tau": 3, "value": 3095}，末层样本 12044，`mass_d` 缺失 0。
- 05：测得轮 3154，混轮丢弃 0，`k_mode` {"probe": 16, "tau": 3, "value": 3135}，末层样本 12217，`mass_d` 缺失 0。
