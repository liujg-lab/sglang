# ClearTree 消融 4：并发 4 从关闭开始交替

## 事先

- `2026-12-10-e` 在 `3db8a2db8a0cf3d5587a63effb10afd638331d68` 上只跑并发 4。ClearTree 包相对该提交是干净的，与 `2026-12-10-d` 相同。那场并发 4 的顺序是开启、关闭、关闭、开启。这场改成关闭、开启、关闭、开启，关闭和开启各两次。不改论文，不创建 commit。脚本只从本场 `tools/` 执行。Target 整场启动一次。每一格都重新启动 Draft，冒烟通过后也停掉那个 Draft，01 不沿用它。
- Draft 是 RTX 3090 卡 0 上的 Qwen3-VL-2B-Instruct-W8A8-INT8，TP 1、page 1、`triton`/`triton_attn`、静态内存 0.6、容量 64。Target 是 NPU 卡 2 和 3 上的 Qwen3-VL-32B-Instruct，TP 2、page 128、`ascend`/`ascend_attn`、静态内存 0.8、容量 65。`--max-running-requests 4`，捕图 batch 1、2、4，`--clear-tree-width 8`。不传 `--clear-tree-widths` 和 `--clear-tree-ks`。两端都是 `--clear-tree-tau 0.5`、`--clear-tree-max-depth 8`、`--speculative-num-steps 8`。贪心，传 `--speculative-verify-mode greedy`。
- 两端打开账本、KV reuse，并设置 `SGLANG_CLEAR_AUTO_PREFIT=0`。Draft 另开 lookahead、`SGLANG_CLEAR_TARGET_BACKEND=npu`、接受比半衰期 1000、`SGLANG_CLEAR_FREEZE_W=1`、`SGLANG_CLEAR_FIXED_DEPTH=5`、`SGLANG_CLEAR_LOCK_K=16`、`SGLANG_CLEAR_BONUS_PREDICTION` 为该格的 0 或 1，并在清掉 `SGLANG_CLEAR_*` 之后导出 `SGLANG_CLEAR_DRAFT_PHASE_TIMING=1`。Target 不设阶段计时，打开 FIA、update overlap 和图预热，`BAKED_KV=0`，lookahead 关闭，不设 bonus 和 `FIXED_DEPTH`。不设置 `INIT_W`、`STOP_PRESET_K`、`GROUP_SELECT`、`PRICE_SCALE`、`WPAIR`、`PROBE_LAYER_WAIT`、`SMART`，也不开 RPD。固定深度在停层分组之前返回。开关行必须是 `frozen=True init=flat stop=joint group=whole_batch rho=1.0 depth=5`。
- 不装入拟合。同步前把两端包目录里的 `clear_tree_fit*.json` 和 `.tmp` 挪到本场 `raw/sync/prior-fits/`，记下 sha256，不删除。解包后包目录里不得再有这些文件。放行是 Target 参与 rank 的 `fit_state` 为 `failed`、`reason=auto_prefit_off`，Draft 打出一次 `no fit file`，加上捕图、图预热和 HTTP 200。全程不得出现 `prefit started`、`wrote fit file` 或 `stashed fit file`。服务停掉之后按收据把拟合放回原处，并核对 sha256。
- FIA、update overlap 和图预热的实现不在 ClearTree 包里。同步包之后，另把本提交的 `npu_graph_runner.py` 和 `sr_target_tree_fia.py` 装到 Target。`scheduler.py` 和 `spec_info.py` 只允许多出 `prepare_scheduler_process` 这一处，差集超出就停。结束时按备份恢复。
- 客户端在 NPU 容器里打 Target 的 HTTP。温度 0，速率 `inf`，超时 600 秒，`--flush-cache`，`--skip-metrics`。冒烟是调参集第 1 条、预算 128、并发 4、关闭预计算。正式集是 `test_RSTeller_ar_qwen3-vl-32B.json` 的 100 条、预算 1024、并发 4。图片根目录是 `/mnt/user/liujg/Downloads/test_RSTeller`。预热流结束后请求 `POST /flush_cache?timeout=30`。flush 未返回 HTTP 200 时，客户端在正式流量前退出。放行要看到 TP0 和 TP1 各一条 `Cache flushed successfully`、一次带 `timeout=30` 的 HTTP 200，以及 flush 之后第一条预填充的 `#cached-token` 为 0。
- 冒烟没有 `spec_shape_mismatch`、接受 token 大于 0、未排除轮的 `k_mode` 为 `locked`、`k=16`、`b=1` 时 `w=8`、`b>=2` 时 `w=4`、树深按下面的规则是 5，建树层 `lookahead` 为真，才继续。出现 `group lookahead fell back` 或 `batch tree expand failed` 就停。`depth_cap < 5` 的请求轮单独列出，不记成停层失败。通过后停掉这个 Draft。
- 正式轮只计 `rids` 全部属于该格客户端 `response_meta_info.id`、未排除、且 `prefit` 不为真的 `d_round`。这些轮的 `k` 等于 16，`k_mode` 为 `locked`；`b=1` 时 `w=8`，`b>=2` 时 `w=4`。`depth_cap == 5` 的请求轮必须 `depth == 5`。关闭组每轮 `bonus_ready_rids` 必须为空；`bonus_hit_rids` 若非空，只允许是该请求的首个 STEP。开启组至少有一轮 `bonus_ready_rids` 非空。Draft rank 0 已刷出窗口里的 `opt_bonus_final_topk_failed` 必须为 0；键没出现记 0 次失败。每个未排除轮还要有一条 rank 0 的 `[CLEAR ledger d_timing]`，`session_id` 和 `rpc_seq` 与该轮相同，并且 `reply_sent` 为真。缺一条就停。样本里的微秒和 `null` 只写入结果，不设通过阈值。`exclude_reason` 含 `target_fallback`，或日志出现 `spec_shape_mismatch`，就停这一格并停后续格。
- 主指标是 Output tok/s (wall)。发包后草稿端工作取 `(t_post - t_send)` 的均值。未就绪是 `draft_floor` 为真的比例。首次前向只用最早一条非 `post_reply` 层的 `wall_us`。命中率是 `|bonus_hit_rids ∩ bonus_ready_rids| / |bonus_ready_rids|`。跳过率是整批请求都落在这个交集里的轮次比例。整轮耗时是 `price_ms` 的均值。两组吞吐差大于同组两次之差的较大值，记为「分得开」，否则记「分不开」。`2026-12-09-c` 并发 4 开启均值 159.11 只作参照。`2026-12-10-d` 并发 4 开启 164.03、关闭 164.45、记为分不开，也只作上一场记录。两者都不是通过条件。

| 轮次 | 阶段 | 并发 | 配置 | K | 条数 | 预算 | 第几次 |
|---|---|---:|---|---:|---:|---:|---:|
| 00 | 冒烟 | 4 | 关闭预计算 | 16 | 1 | 128 | 1 |
| 01 | 正式 | 4 | 关闭预计算 | 16 | 100 | 1024 | 1 |
| 02 | 正式 | 4 | 开启预计算 | 16 | 100 | 1024 | 1 |
| 03 | 正式 | 4 | 关闭预计算 | 16 | 100 | 1024 | 2 |
| 04 | 正式 | 4 | 开启预计算 | 16 | 100 | 1024 | 2 |

只停本场 session。清理后端口释放、卡 0 与卡 2/3 空闲、原隧道身份未变、挪走的拟合 sha256 未变。

## 结果

**通过。** 冒烟接受 token 大于 0。正式 4 格都是 100 条，每格冷启动 Draft。正式轮的 `k_mode` 为 `locked`，宽度按平表，`depth_cap == 5` 的请求轮深度是 5，建树层 `lookahead` 为真。
主指标是 Output tok/s (wall)。发包后草稿端工作是 `(t_post - t_send)` 的均值。首次前向只用 `wall_us`。顺序是关闭、开启、关闭、开启。

| 轮次 | 并发 | 配置 | 主指标 | 发包后工作 ms | 未就绪 | 首次前向 ms | 覆盖 | 命中时中位 | 未命中时中位 | 命中率 | 跳过率 | price_ms | 行容量限深 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 01 | 4 | 关闭预计算 第1次 | 164.13 | 4.64 | 5.5% | 4.63 | 100.0% | — | — | 不适用 | 不适用 | 85.44 | 无 |
| 02 | 4 | 开启预计算 第1次 | 164.83 | 18.90 | 0.5% | 4.58 | 100.0% | 3.08 | 4.38 | 42.5% | 4.4% | 84.23 | 无 |
| 03 | 4 | 关闭预计算 第2次 | 165.33 | 4.76 | 6.5% | 4.62 | 100.0% | — | — | 不适用 | 不适用 | 84.89 | 无 |
| 04 | 4 | 开启预计算 第2次 | 165.51 | 19.30 | 0.3% | 4.54 | 100.0% | 2.97 | 4.34 | 42.1% | 3.8% | 84.40 | 无 |

两次的均值：

| 并发 | 配置 | 发包后工作 ms | 未就绪 | 首次前向 ms | 命中率 | 跳过率 | price_ms | 主指标 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 关闭预计算 | 4.70 | 6.0% | 4.63 | 不适用 | 不适用 | 85.17 | 164.73 |
| 4 | 开启预计算 | 19.10 | 0.4% | 4.56 | 42.3% | 4.1% | 84.32 | 165.17 |

- 并发 4 的 Output tok/s (wall) 差是 0.44，同组两次之差的较大值是 1.20，记为「分不开」。
- 并发 4 的开启预计算组主指标 165.17，09-c 参照是 159.11，相对差 3.8%。每条请求接受 343.67 个 token，参照是 342.86。这只是参照，不是通过条件。
- 10-d 并发 4 记录：开启 164.03、关闭 164.45，记为分不开。这只是上一场记录，不是通过条件。
- 01 rank 0 窗口 102 条，full 102，idle 0，tail=missing，forwards=0，requests=0，graph=0，eager=missing。未排除轮 2992 条都有 rank 0 的 `d_timing`，`reply_sent` 为真。
- 02 rank 0 窗口 104 条，full 104，idle 0，tail=missing，forwards=3328，requests=12503，graph=3328，eager=missing。未排除轮 3045 条都有 rank 0 的 `d_timing`，`reply_sent` 为真。
- 03 rank 0 窗口 102 条，full 102，idle 0，tail=missing，forwards=0，requests=0，graph=0，eager=missing。未排除轮 2992 条都有 rank 0 的 `d_timing`，`reply_sent` 为真。
- 04 rank 0 窗口 103 条，full 103，idle 0，tail=missing，forwards=3296，requests=12415，graph=3296，eager=missing。未排除轮 3005 条都有 rank 0 的 `d_timing`，`reply_sent` 为真。

并发 4 关闭预计算 的阶段计时，两次合计：

| 阶段计时 | post_reply | 均值 us | 条数 | null |
|---|---|---:|---:|---:|
| draft_device_sync_host_us | True | 30.2 | 11968 | 0 |
| final_layer_wait_host_us | True | 690.9 | 23472 | 0 |
| graph_prepare_host_us | False | 374.3 | 29920 | 0 |
| graph_replay_event_us | False | 4009.7 | 29920 | 0 |
| graph_replay_host_us | False | 19.7 | 29920 | 0 |
| tree_ids_wait_host_us | False | 1030.0 | 29920 | 0 |

并发 4 开启预计算 的阶段计时，两次合计：

| 阶段计时 | post_reply | 均值 us | 条数 | null |
|---|---|---:|---:|---:|
| bonus_ids_d2h_event_us | True | 3.9 | 23597 | 0 |
| bonus_ids_wait_host_us | True | 700.3 | 23597 | 0 |
| bonus_slots_sync_host_us | True | 7379.1 | 6050 | 0 |
| bonus_topk_event_us | True | 249.4 | 6050 | 0 |
| draft_device_sync_host_us | True | 29.7 | 12100 | 0 |
| graph_prepare_host_us | False | 323.6 | 30250 | 0 |
| graph_prepare_host_us | True | 259.1 | 6050 | 0 |
| graph_replay_event_us | False | 4083.8 | 30250 | 0 |
| graph_replay_event_us | True | 7523.1 | 6050 | 0 |
| graph_replay_host_us | False | 18.2 | 30250 | 0 |
| graph_replay_host_us | True | 15.1 | 6050 | 0 |
| tree_ids_wait_host_us | False | 1342.8 | 30250 | 0 |
