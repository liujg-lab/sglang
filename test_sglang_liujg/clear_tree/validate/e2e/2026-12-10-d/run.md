# ClearTree 消融 4

## 事先

- `2026-12-10-d` 在 `3db8a2db8a0cf3d5587a63effb10afd638331d68` 上重跑消融 4。ClearTree 包相对该提交是干净的。相对 `2026-12-10-a` 的 `9d6eaebc2`，中间有三个提交：`d6e4afa71` 把 CUDA 前缀长度改成钉住内存再非阻塞拷贝，并带上 `d_timing`；`4398ba04b` 在主机列表上切验证窗；`3db8a2db8` 拒绝畸形验证窗。不改论文，不创建 commit。脚本只从本场 `tools/` 执行。Target 整场启动一次。每一格都重新启动 Draft，冒烟通过后也停掉那个 Draft，01 不沿用它。
- Draft 是 RTX 3090 卡 0 上的 Qwen3-VL-2B-Instruct-W8A8-INT8，TP 1、page 1、`triton`/`triton_attn`、静态内存 0.6、容量 64。Target 是 NPU 卡 2 和 3 上的 Qwen3-VL-32B-Instruct，TP 2、page 128、`ascend`/`ascend_attn`、静态内存 0.8、容量 65。`--max-running-requests 4`，捕图 batch 1、2、4，`--clear-tree-width 8`。不传 `--clear-tree-widths` 和 `--clear-tree-ks`。两端都是 `--clear-tree-tau 0.5`、`--clear-tree-max-depth 8`、`--speculative-num-steps 8`。贪心，传 `--speculative-verify-mode greedy`。
- 两端打开账本、KV reuse，并设置 `SGLANG_CLEAR_AUTO_PREFIT=0`。Draft 另开 lookahead、`SGLANG_CLEAR_TARGET_BACKEND=npu`、接受比半衰期 1000、`SGLANG_CLEAR_FREEZE_W=1`、`SGLANG_CLEAR_FIXED_DEPTH=5`、`SGLANG_CLEAR_LOCK_K` 为本格 K、`SGLANG_CLEAR_BONUS_PREDICTION` 为该格的 0 或 1，并在清掉 `SGLANG_CLEAR_*` 之后导出 `SGLANG_CLEAR_DRAFT_PHASE_TIMING=1`。并发 1 锁定 K=32，并发 4 锁定 K=16。Target 不设阶段计时，打开 FIA、update overlap 和图预热，`BAKED_KV=0`，lookahead 关闭，不设 bonus 和 `FIXED_DEPTH`。不设置 `INIT_W`、`STOP_PRESET_K`、`GROUP_SELECT`、`PRICE_SCALE`、`WPAIR`、`PROBE_LAYER_WAIT`、`SMART`，也不开 RPD。固定深度在停层分组之前返回。开关行必须是 `frozen=True init=flat stop=joint group=whole_batch rho=1.0 depth=5`。
- 不装入拟合。同步前把两端包目录里的 `clear_tree_fit*.json` 和 `.tmp` 挪到本场 `raw/sync/prior-fits/`，记下 sha256，不删除。解包后包目录里不得再有这些文件。放行是 Target 参与 rank 的 `fit_state` 为 `failed`、`reason=auto_prefit_off`，Draft 打出一次 `no fit file`，加上捕图、图预热和 HTTP 200。全程不得出现 `prefit started`、`wrote fit file` 或 `stashed fit file`。服务停掉之后按收据把拟合放回原处，并核对 sha256。
- FIA、update overlap 和图预热的实现不在 ClearTree 包里。同步包之后，另把本提交的 `npu_graph_runner.py` 和 `sr_target_tree_fia.py` 装到 Target。`scheduler.py` 和 `spec_info.py` 只允许多出 `prepare_scheduler_process` 这一处，差集超出就停。结束时按备份恢复。
- 客户端在 NPU 容器里打 Target 的 HTTP。温度 0，速率 `inf`，超时 600 秒，`--flush-cache`，`--skip-metrics`。冒烟是调参集 `test_RSTeller_tune_101_150.json` 的第 1 条、预算 128。正式集是 `test_RSTeller_ar_qwen3-vl-32B.json` 的 100 条、预算 1024。图片根目录是 `/mnt/user/liujg/Downloads/test_RSTeller`。预热流结束后请求 `POST /flush_cache?timeout=30`，由服务端等到空闲再清缓存。flush 未返回 HTTP 200 时，客户端在正式流量前退出。放行要看到 TP0 和 TP1 各一条 `Cache flushed successfully`、一次带 `timeout=30` 的 HTTP 200，以及 flush 之后第一条预填充的 `#cached-token` 为 0。
- 冒烟没有 `spec_shape_mismatch`、接受 token 大于 0、未排除轮的 `k_mode` 为 `locked`、`k=32`、`b=1` 时 `w=8`、树深按下面的规则是 5，建树层 `lookahead` 为真，才继续。出现 `group lookahead fell back` 或 `batch tree expand failed` 就停，不发正式流量。`depth_cap < 5` 的请求轮单独列出，不记成停层失败。通过后停掉这个 Draft。正式按「开启预计算、关闭预计算、关闭预计算、开启预计算」先跑并发 1，再跑并发 4。
- 正式轮只计 `rids` 全部属于该格客户端 `response_meta_info.id`、未排除、且 `prefit` 不为真的 `d_round`。这些轮的 `k` 等于锁定值，`k_mode` 为 `locked`；`b=1` 时 `w=8`，`b>=2` 时 `w=4`。树深用 `e_rid.depth`：`depth_cap == 5` 的请求轮必须 `depth == 5`。关闭组每轮 `bonus_ready_rids` 必须为空；`bonus_hit_rids` 若非空，只允许是该请求的首个 STEP。开启组至少有一轮 `bonus_ready_rids` 非空。Draft rank 0 已刷出窗口里的 `opt_bonus_final_topk_failed` 必须为 0；键没出现记 0 次失败，非 0 就停这一格并停后续格。每个未排除轮还要有一条 rank 0 的 `[CLEAR ledger d_timing]`，`session_id` 和 `rpc_seq` 与该轮相同，并且 `reply_sent` 为真。缺一条就停。样本里的微秒和 `null` 只写入结果，不设通过阈值。`exclude_reason` 含 `target_fallback`，或日志出现 `spec_shape_mismatch`，同样停这一格并停后续格。
- 主指标：并发 1 是 Decode tok/s，并发 4 是 Output tok/s (wall)。发包后草稿端工作取 `(t_post - t_send)` 的均值。未就绪是 `draft_floor` 为真的比例。首次前向只用最早一条非 `post_reply` 层的 `wall_us`。命中率是 `|bonus_hit_rids ∩ bonus_ready_rids| / |bonus_ready_rids|`。跳过率是整批请求都落在这个交集里的轮次比例。整轮耗时是 `price_ms` 的均值。缺 `wall_us` 的轮不代入均值或中位数，轮数写进覆盖率。两组吞吐差大于同组两次之差的较大值，记为「分得开」，否则记「分不开」。`2026-12-09-c` 的均值只作参照，不是通过条件：并发 1 开启 59.42、关闭 57.66；并发 4 开启 159.11、关闭 160.39。`2026-12-10-a` 的同矩阵记录也只作参照：并发 1 开启 59.25、关闭 57.78；并发 4 开启 160.75、关闭 160.96。

| 轮次 | 阶段 | 并发 | 配置 | K | 条数 | 预算 | 第几次 |
|---|---|---:|---|---:|---:|---:|---:|
| 00 | 冒烟 | 1 | 开启预计算 | 32 | 1 | 128 | 1 |
| 01 | 正式 | 1 | 开启预计算 | 32 | 100 | 1024 | 1 |
| 02 | 正式 | 1 | 关闭预计算 | 32 | 100 | 1024 | 1 |
| 03 | 正式 | 1 | 关闭预计算 | 32 | 100 | 1024 | 2 |
| 04 | 正式 | 1 | 开启预计算 | 32 | 100 | 1024 | 2 |
| 05 | 正式 | 4 | 开启预计算 | 16 | 100 | 1024 | 1 |
| 06 | 正式 | 4 | 关闭预计算 | 16 | 100 | 1024 | 1 |
| 07 | 正式 | 4 | 关闭预计算 | 16 | 100 | 1024 | 2 |
| 08 | 正式 | 4 | 开启预计算 | 16 | 100 | 1024 | 2 |

只停本场 session。清理后端口释放、卡 0 与卡 2/3 空闲、原隧道身份未变、挪走的拟合 sha256 未变。

## 结果

**通过。** 冒烟接受 token 大于 0。正式 8 格都是 100 条，每格冷启动 Draft。正式轮的 `k_mode` 为 `locked`，宽度按平表，`depth_cap == 5` 的请求轮深度是 5，建树层 `lookahead` 为真。
主指标：并发 1 是 Decode tok/s，并发 4 是 Output tok/s (wall)。发包后草稿端工作是 `(t_post - t_send)` 的均值。首次前向只用 `wall_us`。

| 轮次 | 并发 | 配置 | 主指标 | 发包后工作 ms | 未就绪 | 首次前向 ms | 覆盖 | 命中时中位 | 未命中时中位 | 命中率 | 跳过率 | price_ms | 行容量限深 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 01 | 1 | 开启预计算 第1次 | 60.18 | 13.90 | 0.2% | 3.42 | 100.0% | 2.34 | 3.97 | 45.7% | 45.3% | 70.16 | 无 |
| 02 | 1 | 关闭预计算 第1次 | 58.49 | 4.42 | 0.0% | 4.05 | 100.0% | — | — | 不适用 | 不适用 | 72.17 | 无 |
| 03 | 1 | 关闭预计算 第2次 | 58.31 | 4.43 | 0.0% | 4.04 | 100.0% | — | — | 不适用 | 不适用 | 72.40 | 无 |
| 04 | 1 | 开启预计算 第2次 | 59.88 | 14.11 | 0.3% | 3.40 | 100.0% | 2.21 | 3.98 | 45.7% | 45.3% | 70.52 | 无 |
| 05 | 4 | 开启预计算 第1次 | 163.72 | 19.85 | 0.9% | 4.66 | 100.0% | 3.03 | 4.38 | 42.1% | 3.8% | 85.19 | 无 |
| 06 | 4 | 关闭预计算 第1次 | 164.54 | 4.74 | 4.5% | 4.63 | 100.0% | — | — | 不适用 | 不适用 | 85.25 | 无 |
| 07 | 4 | 关闭预计算 第2次 | 164.36 | 4.80 | 5.6% | 4.63 | 100.0% | — | — | 不适用 | 不适用 | 85.20 | 无 |
| 08 | 4 | 开启预计算 第2次 | 164.34 | 19.52 | 1.0% | 4.70 | 100.0% | 3.48 | 4.40 | 42.1% | 3.8% | 85.00 | 无 |

两次的均值：

| 并发 | 配置 | 发包后工作 ms | 未就绪 | 首次前向 ms | 命中率 | 跳过率 | price_ms | 主指标 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 关闭预计算 | 4.43 | 0.0% | 4.04 | 不适用 | 不适用 | 72.28 | 58.40 |
| 1 | 开启预计算 | 14.01 | 0.2% | 3.41 | 45.7% | 45.3% | 70.34 | 60.03 |
| 4 | 关闭预计算 | 4.77 | 5.1% | 4.63 | 不适用 | 不适用 | 85.23 | 164.45 |
| 4 | 开启预计算 | 19.68 | 0.9% | 4.68 | 42.1% | 3.8% | 85.09 | 164.03 |

- 并发 1 的 Decode tok/s 差是 1.63，同组两次之差的较大值是 0.30，记为「分得开」。
- 并发 1 的开启预计算组主指标 60.03，09-c 参照是 59.42，相对差 1.0%。每条请求接受 359.02 个 token，参照是 359.02。这只是参照，不是通过条件。
- 并发 4 的 Output tok/s (wall) 差是 0.42，同组两次之差的较大值是 0.62，记为「分不开」。
- 并发 4 的开启预计算组主指标 164.03，09-c 参照是 159.11，相对差 3.1%。每条请求接受 342.86 个 token，参照是 342.86。这只是参照，不是通过条件。
- 10-a 同矩阵记录：并发 1 开启 59.25、关闭 57.78；并发 4 开启 160.75、关闭 160.96。这只是上一场记录，不是通过条件。
- 01 rank 0 窗口 348 条，full 348，idle 0，tail=missing，forwards=11136，requests=11136，graph=11136，eager=missing。未排除轮 10966 条都有 rank 0 的 `d_timing`，`reply_sent` 为真。
- 02 rank 0 窗口 344 条，full 344，idle 0，tail=missing，forwards=0，requests=0，graph=0，eager=missing。未排除轮 10814 条都有 rank 0 的 `d_timing`，`reply_sent` 为真。
- 03 rank 0 窗口 344 条，full 344，idle 0，tail=missing，forwards=0，requests=0，graph=0，eager=missing。未排除轮 10814 条都有 rank 0 的 `d_timing`，`reply_sent` 为真。
- 04 rank 0 窗口 348 条，full 348，idle 0，tail=missing，forwards=11136，requests=11136，graph=11136，eager=missing。未排除轮 10966 条都有 rank 0 的 `d_timing`，`reply_sent` 为真。
- 05 rank 0 窗口 103 条，full 103，idle 0，tail=missing，forwards=3296，requests=12415，graph=3296，eager=missing。未排除轮 3005 条都有 rank 0 的 `d_timing`，`reply_sent` 为真。
- 06 rank 0 窗口 102 条，full 102，idle 0，tail=missing，forwards=0，requests=0，graph=0，eager=missing。未排除轮 2992 条都有 rank 0 的 `d_timing`，`reply_sent` 为真。
- 07 rank 0 窗口 102 条，full 102，idle 0，tail=missing，forwards=0，requests=0，graph=0，eager=missing。未排除轮 2998 条都有 rank 0 的 `d_timing`，`reply_sent` 为真。
- 08 rank 0 窗口 103 条，full 103，idle 0，tail=missing，forwards=3296，requests=12415，graph=3296，eager=missing。未排除轮 3005 条都有 rank 0 的 `d_timing`，`reply_sent` 为真。

并发 1 关闭预计算 的阶段计时，两次合计：

| 阶段计时 | post_reply | 均值 us | 条数 | null |
|---|---|---:|---:|---:|
| draft_device_sync_host_us | True | 33.1 | 43256 | 0 |
| final_layer_wait_host_us | True | 3084.0 | 21628 | 0 |
| graph_prepare_host_us | False | 448.5 | 108140 | 0 |
| graph_replay_event_us | False | 3717.4 | 108140 | 0 |
| graph_replay_host_us | False | 21.8 | 108140 | 0 |
| tree_ids_wait_host_us | False | 1310.0 | 108140 | 0 |

并发 1 开启预计算 的阶段计时，两次合计：

| 阶段计时 | post_reply | 均值 us | 条数 | null |
|---|---|---:|---:|---:|
| bonus_ids_d2h_event_us | True | 6.9 | 21932 | 0 |
| bonus_ids_wait_host_us | True | 3176.9 | 21932 | 0 |
| bonus_slots_sync_host_us | True | 5401.4 | 21932 | 0 |
| bonus_topk_event_us | True | 168.1 | 21932 | 0 |
| draft_device_sync_host_us | True | 29.5 | 43864 | 0 |
| graph_prepare_host_us | False | 392.3 | 109660 | 0 |
| graph_prepare_host_us | True | 272.5 | 21932 | 0 |
| graph_replay_event_us | False | 3818.1 | 109660 | 0 |
| graph_replay_event_us | True | 5551.5 | 21932 | 0 |
| graph_replay_host_us | False | 20.0 | 109660 | 0 |
| graph_replay_host_us | True | 15.5 | 21932 | 0 |
| tree_ids_wait_host_us | False | 1513.1 | 109660 | 0 |

并发 4 关闭预计算 的阶段计时，两次合计：

| 阶段计时 | post_reply | 均值 us | 条数 | null |
|---|---|---:|---:|---:|
| draft_device_sync_host_us | True | 29.7 | 11980 | 0 |
| final_layer_wait_host_us | True | 687.4 | 23473 | 0 |
| graph_prepare_host_us | False | 358.7 | 29950 | 0 |
| graph_replay_event_us | False | 4009.8 | 29950 | 0 |
| graph_replay_host_us | False | 19.5 | 29950 | 0 |
| tree_ids_wait_host_us | False | 1054.6 | 29950 | 0 |

并发 4 开启预计算 的阶段计时，两次合计：

| 阶段计时 | post_reply | 均值 us | 条数 | null |
|---|---|---:|---:|---:|
| bonus_ids_d2h_event_us | True | 4.0 | 23498 | 0 |
| bonus_ids_wait_host_us | True | 763.6 | 23498 | 0 |
| bonus_slots_sync_host_us | True | 7928.6 | 6010 | 0 |
| bonus_topk_event_us | True | 260.2 | 6010 | 0 |
| draft_device_sync_host_us | True | 29.0 | 12020 | 0 |
| graph_prepare_host_us | False | 315.8 | 30050 | 0 |
| graph_prepare_host_us | True | 253.7 | 6010 | 0 |
| graph_replay_event_us | False | 4208.4 | 30050 | 0 |
| graph_replay_event_us | True | 8066.9 | 6010 | 0 |
| graph_replay_host_us | False | 17.7 | 30050 | 0 |
| graph_replay_host_us | True | 14.7 | 6010 | 0 |
| tree_ids_wait_host_us | False | 1516.4 | 30050 | 0 |
