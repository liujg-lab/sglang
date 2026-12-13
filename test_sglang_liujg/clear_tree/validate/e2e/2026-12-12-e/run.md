# ClearTree 默认 γ 与 top-1 EMA

## 事先

- `2026-12-12-e` 在 `dd6d6eafd7df3f141c87b0187c95a36d46ed67a4` 上对照默认在线 γ 和 `SGLANG_CLEAR_TOP1_EMA_P_INIT=1`。脚本从 `2026-12-12-c` 复制后只从本场 `tools/` 执行。不拼接前面几场的日志。ClearTree 包按工作区字节同步，含未提交改动。不重新预拟合。四个块，块内 A、B 各两次，块序是 ABBA、BAAB、ABBA、BAAB。不是同一条件只跑一次。
- Draft 是 RTX 3090 卡 0 上的 Qwen3-VL-2B-Instruct-W8A8-INT8，TP 1、page 1、`triton`/`triton_attn`、静态内存 0.6、容量 16。Target 是 NPU 卡 2 和 3 上的 Qwen3-VL-32B-Instruct，TP 2、page 128、`ascend`/`ascend_attn`、静态内存 0.8、容量 65。`--max-running-requests 4`，捕图 batch 1、2、4，`--clear-tree-width 8`。两端都传 `--clear-tree-widths 2 4 8 16`，不传 `--clear-tree-ks`。两端都是 `--clear-tree-tau 0.5`、`--clear-tree-max-depth 10`、`--speculative-num-steps 10`。贪心，传 `--speculative-verify-mode greedy`。
- 两端打开账本、KV reuse、bonus。Draft 另开 lookahead、`SGLANG_CLEAR_TARGET_BACKEND=npu`、接受比半衰期 1000。Target 打开 FIA、update overlap 和图预热，`BAKED_KV=0`，lookahead 关闭。不设置 `INIT_W`、`LOCK_K`、`FIXED_DEPTH`、`STOP_PRESET_K`、`GROUP_SELECT`、`PRICE_SCALE`、`DRAFT_PHASE_TIMING`、`WPAIR_RULE`、`WPAIR_METRIC`、`SMART`、`SGLANG_CLEAR_GAIN_RATIO`。正式格都设 `SGLANG_CLEAR_FREEZE_W=1`。A 不设 `SGLANG_CLEAR_TOP1_EMA_P_INIT`，也不设轨迹预算。B 只在 Draft 设 `SGLANG_CLEAR_TOP1_EMA_P_INIT=1` 和 `SGLANG_CLEAR_TOP1_EMA_TRACE_ROUNDS=2`，不测独立前缀。放行开关行是 `frozen=True init=flat stop=joint group=whole_batch rho=1.0 depth=online`。
- 不跑预拟合。装入 `2026-12-11-a` 的 `raw/00/clear_tree_fit.json`，sha256 必须是 `26373abbd5b8c1b4dc843d696805d431b806b294c513eacfbd174025d3b99a62`。同步前把两端包目录里已有的 `clear_tree_fit*.json` 和 `.tmp` 挪到本场 `raw/sync/prior-fits/`，记下 sha256，不删除。缺文件记 `ABSENT`。指纹或头对不上就停，不改走预拟合。`eagle_info.py` 不在这个包里。预检记下工作区与 NPU 容器的 sha256，不一致就停，不改这份共享文件。
- `01–16` 使用装入的那一份文件。Target 设 `SGLANG_CLEAR_AUTO_PREFIT=0`，只启动一次。每格只重启 Draft，所以每个 B 格都重新从 1 开始，再按衰减 `999/1001` 在线更新。放行要看到参与 rank 的 `fit_state` 为 ready，且没有 `prefit started`、没有 `wrote fit file`、没有 `need_prefit`。拟合 sha256 全程不变。B 的启动日志 `top1 EMA p_init` 必须是 1，且恰好一行。A 没有这一行。`spec_shape_mismatch` 停止。`exclude_reason` 含 `target_fallback` 也停这一格。
- Draft 的 `ntpb_options` 必须是 `[65, 33, 17, 16, 9, 8, 5, 4, 3, 2, 1]`。
- 客户端在 NPU 容器里打 Target 的 HTTP。温度 0，速率 `inf`，超时 600 秒，预算 1024，100 条，`--flush-cache`。warmup 之后发 `POST /flush_cache?timeout=30`，等到空闲再清。RSTeller 用 `test_RSTeller_ar_qwen3-vl-32B.json` 和 `/mnt/user/liujg/Downloads/test_RSTeller`，加 `--skip-metrics`。flush 要看到 TP0 和 TP1 的 `Cache flushed successfully`，以及一次 HTTP 200。
- 正式轮只计 `rids` 全部属于该格客户端 id、未排除、且 `prefit` 不为真的 `d_round`。混有预热请求的轮整轮不计。停层估计器看 `policy_estimator`，不看 `k_mode`。A 的 `policy_estimator=gamma` 轮 `gain_ratio` 有限，并且出现小于 1 的值，没有 `top1_ema_p`。B 里 `policy_estimator` 为 `top1_ema` 或 `mixed` 的轮 `gain_ratio` 为 null。未排除的 `top1_ema` 轮必须 `top1_ema_committed=true`，`top1_ema_p` 在 `(0, 1]`，这些轮的 `top1_ema_samples` 不下降，且末轮大于首轮。`policy_estimator=none` 且没有 EMA 字段的轮仍记有限的 `gain_ratio`。每个 B 格的完整 Draft 日志里恰好 2 条带 `top1_ema_trace` 的轮，并用 `accept_logs.py --check-ema trace` 核对递推。A 格轨迹为 0。长出窗口的正式轮：`w_kind` 为 `ordinary`，b=1 时 `w=8`，b≥2 时 `w=4`，没有 `d_wpair`。`k_mode` 以 `value` 为主。
- 并发 1 用 Decode tok/s，并发 4 用 Output tok/s (wall)。每块用两次 B 的均值相对两次 A 的均值。同一并发的两个块方向是否一致写进结果。方向不一致不算运行失败。每个 B 格记下首个和末个正式轮的 `top1_ema_p` 与 `top1_ema_samples`。
- 只停本场 session。清理后端口释放、卡 0 与卡 2/3 空闲、原隧道身份未变。

## 结果

| 轮次 | 数据集 | 块 | 并发 | 组 | Decode tok/s | Output tok/s (wall) | gain 最小 | p 首 | p 末 | 样本首 | 样本末 | 计入轮 |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 | rsteller | 1 | 1 | 默认校正 | 61.42 | 60.40 | 0.743 | — | — | — | — | 10462 |
| 02 | rsteller | 1 | 1 | top-1 EMA | 61.19 | 60.19 | — | 0.692 | 0.659 | 2648 | 321552 | 10950 |
| 03 | rsteller | 1 | 1 | top-1 EMA | 61.34 | 60.35 | — | 0.675 | 0.654 | 2600 | 321936 | 11053 |
| 04 | rsteller | 1 | 1 | 默认校正 | 61.30 | 60.29 | 0.740 | — | — | — | — | 10421 |
| 05 | rsteller | 2 | 4 | top-1 EMA | 43.31 | 167.35 | — | 0.682 | 0.687 | 2472 | 156264 | 3299 |
| 06 | rsteller | 2 | 4 | 默认校正 | 43.21 | 167.73 | 0.698 | — | — | — | — | 3063 |
| 07 | rsteller | 2 | 4 | 默认校正 | 42.88 | 165.50 | 0.706 | — | — | — | — | 3169 |
| 08 | rsteller | 2 | 4 | top-1 EMA | 43.37 | 166.49 | — | 0.665 | 0.661 | 2512 | 156312 | 3295 |
| 09 | rsteller | 3 | 4 | 默认校正 | 42.86 | 165.23 | 0.707 | — | — | — | — | 3097 |
| 10 | rsteller | 3 | 4 | top-1 EMA | 43.70 | 168.88 | — | 0.695 | 0.698 | 2624 | 156824 | 3227 |
| 11 | rsteller | 3 | 4 | top-1 EMA | 43.52 | 168.08 | — | 0.688 | 0.677 | 2624 | 154144 | 3194 |
| 12 | rsteller | 3 | 4 | 默认校正 | 42.96 | 166.23 | 0.701 | — | — | — | — | 3115 |
| 13 | rsteller | 4 | 1 | top-1 EMA | 61.21 | 60.23 | — | 0.670 | 0.660 | 2432 | 324792 | 11051 |
| 14 | rsteller | 4 | 1 | 默认校正 | 60.48 | 59.50 | 0.735 | — | — | — | — | 10472 |
| 15 | rsteller | 4 | 1 | 默认校正 | 60.85 | 59.88 | 0.736 | — | — | — | — | 10581 |
| 16 | rsteller | 4 | 1 | top-1 EMA | 61.62 | 60.63 | — | 0.696 | 0.657 | 2632 | 328312 | 11142 |

| 块 | 数据集 | 并发 | 指标 | 两次 A 均值 | 两次 B 均值 | B 相对 A |
|---:|---|---:|---|---:|---:|---:|
| 1 | rsteller | 1 | Decode tok/s | 61.36 | 61.27 | -0.15% |
| 2 | rsteller | 4 | Output tok/s (wall) | 166.62 | 166.92 | +0.18% |
| 3 | rsteller | 4 | Output tok/s (wall) | 165.73 | 168.48 | +1.66% |
| 4 | rsteller | 1 | Decode tok/s | 60.66 | 61.41 | +1.24% |

同一数据集、同一并发的两个块：
- rsteller 并发 1 两块方向不一致。
- rsteller 并发 4 两块同向，top-1 EMA 更高。
