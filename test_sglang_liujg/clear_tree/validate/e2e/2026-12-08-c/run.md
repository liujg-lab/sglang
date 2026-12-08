# 重跑从 W=16 起步的两格

## 事先

- `2026-12-08-c` 在 `3b8441a742d3d5894277fdcea09dd2e044eb3ff6` 上重跑 `2026-12-07-b` 的轮次 07 和 18。深度上限仍是 10，宽度候选 2 4 8 16，不传 `--clear-tree-ks`。不重新预拟合。脚本只从本场 `tools/` 执行。
- 服务参数与 `2026-12-07-b` 的事先一致。Draft 是 RTX 3090 卡 0 上的 Qwen3-VL-2B-Instruct-W8A8-INT8，TP 1、page 1、`triton`/`triton_attn`、静态内存 0.6、容量 16。Target 是 NPU 卡 2 和 3 上的 Qwen3-VL-32B-Instruct，TP 2、page 128、`ascend`/`ascend_attn`、静态内存 0.8、容量 65。`--max-running-requests 4`，捕图 batch 1、2、4，`--clear-tree-width 8`。两端都传 `--clear-tree-widths 2 4 8 16`。两端都是 `--clear-tree-tau 0.5`、`--clear-tree-max-depth 10`、`--speculative-num-steps 10`。贪心，传 `--speculative-verify-mode greedy`。
- 两端打开账本、KV reuse、bonus。Draft 另开 lookahead、`SGLANG_CLEAR_TARGET_BACKEND=npu`、接受比半衰期 1000。Target 打开 FIA、update overlap 和图预热，`BAKED_KV=0`，lookahead 关闭，`SGLANG_CLEAR_AUTO_PREFIT=0`。不设置 `LOCK_K`、`FIXED_DEPTH`、`STOP_PRESET_K`、`GROUP_SELECT`、`PRICE_SCALE`、`WPAIR_RULE`、`WPAIR_METRIC`、`SMART`。不设置 `SGLANG_CLEAR_GROUP_SELECT`，停层是整批同进同停。放行开关行是 `stop=joint group=whole_batch rho=1.0 depth=online`。
- 两端代码版本一致。ClearTree 包之外，Target 也装上本场的 `scheduler.py` 和 `spec_info.py`，因为调度进程要执行 `prepare_scheduler_process`。覆盖前先 diff。差集如果超出这一处钩子，就停，不启动。Target 的 K 列表仍是默认值。
- 同步前把两端包目录里已有的 `clear_tree_fit*.json` 和 `.tmp` 挪到本场 `raw/sync/prior-fits/`，记下 sha256，不删除。然后把 `2026-12-07-b/raw/00/clear_tree_fit.json` 放回 Draft 包目录，并另存本场 `raw/sync/clear_tree_fit.json`。sha256 必须是 `80f84c73cf22dfbfbcdd048545ee75c4d76ca9c32c062f4344cecb412b515243`。NPU 上不另放一份。放行要看到参与 rank 的 `fit_state` 为 ready，Draft 打出 stash 这一个文件，没有 `prefit started`，没有 `wrote fit file`，sha256 全程不变。
- Draft 的 `ntpb_options` 必须是 `[65, 33, 17, 16, 9, 8, 5, 4, 3, 2, 1]`。65 和 33 是默认 K 的 bonus 图。64 和 32 不能出现。
- Target 只启动一次，每格只重启 Draft。在线格不设 `FREEZE_W`，`INIT_W=16`。固定格 `FREEZE_W=1`，`INIT_W` 为该宽度。在线格的 `w` 只能是 2、4、8、16，不能有 `w=32`，不能有 `[OPT] group lookahead fell back` 和 `[OPT] batch tree expand failed`。`d_wpair` 里 `w=16` 的 `n_up` 为 0。在线格要有 `probe_w` 或 `superset`，且 `d_wpair` 的 `rule=simple`、`metric=ratio`。固定格的 `w_kind` 全是 `ordinary`，没有 `d_wpair`，`w` 全等于该格宽度。`spec_shape_mismatch` 或 `exclude_reason` 含 `target_fallback` 就停这一格。
- 客户端在 NPU 容器里打 Target 的 HTTP，用 RSTeller 正式集。温度 0，速率 `inf`，超时 600 秒，预算 1024，100 条，`--flush-cache`，`--skip-metrics`。先跑完并发 1，再跑并发 4。flush 要看到 TP0 和 TP1 的 `Cache flushed successfully`，以及一次 HTTP 200。共用的 Target 日志按字节偏移切。
- 表 8 的 T 是分格解码轮速率，`price_tokens` 之和除以 `price_ms` 之和。在线运行只提供每个格子在 `d_wpair` 里最后一个非空 `target`。没有 `target` 记「—」。合用判断按格、按宽度：重复差是 `|T_1/T_2-1|`，本场相对原场合并速率的变化小于这道差才算通过。计入轮不足 100，或原场两次里任一次不足 100，记「样本不足」，不算通过，相应损失记「无法用同场数据算出」。主指标和 1.12%、1.40% 只作参考。
- 只停本场 session。清理后端口释放、卡 0 与卡 2/3 空闲、原隧道身份未变。

| 轮次 | 阶段 | 并发 | 组 | INIT_W | 条数 | 预算 | 第几次 |
|---|---|---:|---|---:|---:|---:|---:|
| 01 | 正式 | 1 | 在线，从 W=16 起步 | 16 | 100 | 1024 | 1 |
| 02 | 正式 | 1 | 固定 | 8 | 100 | 1024 | 1 |
| 03 | 正式 | 1 | 固定 | 16 | 100 | 1024 | 1 |
| 04 | 正式 | 4 | 在线，从 W=16 起步 | 16 | 100 | 1024 | 1 |
| 05 | 正式 | 4 | 固定 | 4 | 100 | 1024 | 1 |
| 06 | 正式 | 4 | 固定 | 8 | 100 | 1024 | 1 |
| 07 | 正式 | 4 | 固定 | 16 | 100 | 1024 | 1 |

## 结果

七格都跑完。主指标只作参考，不参与合用判断。损失是 `1 - T_所选 / T_最优`。

| 轮次 | 并发 | 组 | INIT_W | Decode tok/s | Output tok/s (wall) | 计入轮 |
|---|---:|---|---:|---:|---:|---:|
| 01 | 1 | 在线，从 W=16 起步 | 16 | 59.83 | 58.89 | 10135 |
| 02 | 1 | 固定 W=8 | 8 | 60.19 | 59.25 | 10401 |
| 03 | 1 | 固定 W=16 | 16 | 59.19 | 58.30 | 10089 |
| 04 | 4 | 在线，从 W=16 起步 | 16 | 41.85 | 161.03 | 3032 |
| 05 | 4 | 固定 W=4 | 4 | 41.59 | 160.36 | 3067 |
| 06 | 4 | 固定 W=8 | 8 | 41.56 | 160.69 | 2966 |
| 07 | 4 | 固定 W=16 | 16 | 39.31 | 152.29 | 3108 |

| 并发 | 批档 | KV 档 | 收敛 | 最优 | 来源 | 损失 |
|---:|---:|---:|---|---|---|---|
| 1 | 1 | 256 | 8 | 8 | 原场合并 | 0.00% |
| 1 | 1 | 512 | 16 | 8 | 原场合并 | 0.89% |
| 1 | 1 | 1024 | 16 | 8 | 本场 | 1.84% |
| 4 | 1 | 512 | — | 16 | — | — |
| 4 | 1 | 1024 | — | 16 | — | — |
| 4 | 2 | 256 | — | 16 | — | — |
| 4 | 2 | 512 | 8 | 8 | 本场 | 0.00% |
| 4 | 2 | 1024 | 4 | 4 | 原场合并 | 0.00% |
