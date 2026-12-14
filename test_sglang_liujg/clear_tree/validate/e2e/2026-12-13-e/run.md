# ClearTree 默认 γ 与宽度配对校正

## 事先

- `2026-12-13-e` 在 `e196a22fee188ae2dbb1135ac6345083dbf87c3b` 上对照默认在线 γ 和 Draft 的 `SGLANG_CLEAR_W_PGC=1`。脚本从 `2026-12-13-d` 复制后只从本场 `tools/` 执行。`2026-12-13-d` 的 01 到 05 已有正式流量，本场不拼接它们。ClearTree 包按工作区字节同步，含未提交改动。不重新预拟合。四个块，块内 A、B 各两次，块序是 ABBA、BAAB、ABBA、BAAB。不是同一条件只跑一次。
- Draft 是 RTX 3090 卡 0 上的 Qwen3-VL-2B-Instruct-W8A8-INT8，TP 1、page 1、`triton`/`triton_attn`、静态内存 0.6、容量 16。Target 是 NPU 卡 2 和 3 上的 Qwen3-VL-32B-Instruct，TP 2、page 128、`ascend`/`ascend_attn`、静态内存 0.8、容量 65。`--max-running-requests 4`，捕图 batch 1、2、4，`--clear-tree-width 8`。两端都传 `--clear-tree-widths 2 4 8 16`，不传 `--clear-tree-ks`。两端都是 `--clear-tree-tau 0.5`、`--clear-tree-max-depth 10`、`--speculative-num-steps 10`。贪心，传 `--speculative-verify-mode greedy`。
- 两端打开账本、KV reuse、bonus。Draft 另开 lookahead、`SGLANG_CLEAR_TARGET_BACKEND=npu`、接受比半衰期 1000。Target 打开 FIA、update overlap 和图预热，`BAKED_KV=0`，lookahead 关闭。不设置 `INIT_W`、`LOCK_K`、`FIXED_DEPTH`、`STOP_PRESET_K`、`GROUP_SELECT`、`PRICE_SCALE`、`DRAFT_PHASE_TIMING`、`WPAIR_RULE`、`WPAIR_METRIC`、`SMART`、`SGLANG_CLEAR_GAIN_RATIO`、`SGLANG_CLEAR_TOP1_EMA_P_INIT`、`SGLANG_CLEAR_TOP1_EMA_TRACE_ROUNDS`。正式格都设 `SGLANG_CLEAR_FREEZE_W=1`。A 不设 `SGLANG_CLEAR_W_PGC`。B 只在 Draft 设 `SGLANG_CLEAR_W_PGC=1`。放行开关行是 `frozen=True init=flat stop=joint group=whole_batch rho=1.0 depth=online`。
- 不跑预拟合。装入 `2026-12-11-a` 的 `raw/00/clear_tree_fit.json`，sha256 必须是 `26373abbd5b8c1b4dc843d696805d431b806b294c513eacfbd174025d3b99a62`。同步前把两端包目录里已有的 `clear_tree_fit*.json` 和 `.tmp` 挪到本场 `raw/sync/prior-fits/`，记下 sha256，不删除。缺文件记 `ABSENT`。指纹或头对不上就停，不改走预拟合。`eagle_info.py` 不在这个包里。预检记下工作区与 NPU 容器的 sha256，不一致就停，不改这份共享文件。
- `01–16` 使用装入的那一份文件。Target 设 `SGLANG_CLEAR_AUTO_PREFIT=0`，只启动一次。每格只重启 Draft，所以每个 B 格的宽度校正都从空状态重新开始，γ_W 从 1 起。放行要看到参与 rank 的 `fit_state` 为 ready，且没有 `prefit started`、没有 `wrote fit file`、没有 `need_prefit`。拟合 sha256 全程不变。B 在 Draft 就绪时恰好一行 `[CLEAR] width-wise paired gain calibration (winning K)`；这一行还没出现时继续等，出现第二行才停。A 没有这一行。A 和 B 都没有 `top1 EMA p_init`。`spec_shape_mismatch` 停止。`exclude_reason` 含 `target_fallback` 也停这一格。
- Draft 的 `ntpb_options` 必须是 `[65, 33, 17, 16, 9, 8, 5, 4, 3, 2, 1]`。
- 客户端在 NPU 容器里打 Target 的 HTTP。温度 0，速率 `inf`，超时 600 秒，预算 1024，100 条，`--flush-cache`。warmup 之后发 `POST /flush_cache?timeout=30`，等到空闲再清。RSTeller 用 `test_RSTeller_ar_qwen3-vl-32B.json` 和 `/mnt/user/liujg/Downloads/test_RSTeller`，加 `--skip-metrics`。flush 要看到 TP0 和 TP1 的 `Cache flushed successfully`，以及一次 HTTP 200。
- 正式轮只计 `rids` 全部属于该格客户端 id、未排除、且 `prefit` 不为真的 `d_round`。混有预热请求的轮整轮不计。停层估计器看 `policy_estimator`，不看 `k_mode`。A 的 `policy_estimator=gamma` 轮 `gain_ratio` 有限，并且出现小于 1 的值，没有 `w_pgc`、`w_pgc_committed` 或 `top1_ema_p`。B 里 `policy_estimator` 为 `w_pgc` 或 `mixed` 的轮 `gain_ratio` 为 null。`tree_depth` 为 1、`w_pgc_committed` 为 false、且没有 `w_pgc` 体的种子轮可以不提交。其余未排除的 `w_pgc` 轮必须 `w_pgc_committed=true`，`w_pgc.width` 等于该轮平表宽度，`before` / `after` 是 `[A_W, P_W, 样本数]`，`observations` 每行是 `[rid, 新层深度, 获胜 K, U, ΔM, 决策 γ_W]`，决策 γ_W 在 `(0, 1]`。已提交轮按宽度分别看 `after` 样本数：同一宽度内不下降，且该宽度至少有两轮、末轮大于首轮。不同宽度各自计数，不串成一条比较。`policy_estimator=none` 且没有 `w_pgc` 的轮仍记有限的 `gain_ratio`。每个 B 格记下首个和末个已提交轮的样本数，以及 `min(1, (A_W+3)/(P_W+3))`。长出窗口的正式轮：`w_kind` 为 `ordinary`，b=1 时 `w=8`，b≥2 时 `w=4`，没有 `d_wpair`。`k_mode` 以 `value` 为主。
- 并发 1 用 Decode tok/s，并发 4 用 Output tok/s (wall)。每块用两次 B 的均值相对两次 A 的均值。同一并发的两个块方向是否一致写进结果。方向不一致不算运行失败。
- 只停本场 session。清理后端口释放、卡 0 与卡 2/3 空闲、原隧道身份未变。

## 结果

| 轮次 | 数据集 | 块 | 并发 | 组 | Decode tok/s | Output tok/s (wall) | gain 最小 | γ 首 | γ 末 | 样本首 | 样本末 | 计入轮 |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 | rsteller | 1 | 1 | 默认校正 | 61.36 | 60.38 | 0.737 | — | — | — | — | 10488 |
| 02 | rsteller | 1 | 1 | 宽度配对校正 | 61.31 | 60.33 | — | 0.737 | 0.746 | 8:382 | 8:43261 | 10552 |
| 03 | rsteller | 1 | 1 | 宽度配对校正 | 61.27 | 60.30 | — | 0.748 | 0.744 | 8:368 | 8:43404 | 10633 |
| 04 | rsteller | 1 | 1 | 默认校正 | 61.03 | 60.08 | 0.742 | — | — | — | — | 10588 |
| 05 | rsteller | 2 | 4 | 宽度配对校正 | 43.14 | 166.41 | — | 0.841 | 0.733 | 4:20 8:365 | 4:43382 8:580 | 3194 |
| 06 | rsteller | 2 | 4 | 默认校正 | 43.13 | 165.38 | 0.711 | — | — | — | — | 3131 |
| 07 | rsteller | 2 | 4 | 默认校正 | 43.55 | 167.79 | 0.706 | — | — | — | — | 3110 |
| 08 | rsteller | 2 | 4 | 宽度配对校正 | 43.26 | 166.17 | — | 0.841 | 0.731 | 4:20 8:381 | 4:42892 8:702 | 3154 |
| 09 | rsteller | 3 | 4 | 默认校正 | 42.97 | 165.59 | 0.704 | — | — | — | — | 3120 |
| 10 | rsteller | 3 | 4 | 宽度配对校正 | 42.98 | 166.01 | — | 0.841 | 0.730 | 4:20 8:372 | 4:42818 8:611 | 3120 |
| 11 | rsteller | 3 | 4 | 宽度配对校正 | 43.15 | 166.10 | — | 0.841 | 0.725 | 4:20 8:387 | 4:42647 8:620 | 3126 |
| 12 | rsteller | 3 | 4 | 默认校正 | 43.21 | 167.55 | 0.708 | — | — | — | — | 3127 |
| 13 | rsteller | 4 | 1 | 宽度配对校正 | 61.00 | 60.03 | — | 0.754 | 0.747 | 8:346 | 8:43367 | 10573 |
| 14 | rsteller | 4 | 1 | 默认校正 | 61.22 | 60.24 | 0.748 | — | — | — | — | 10309 |
| 15 | rsteller | 4 | 1 | 默认校正 | 61.04 | 60.09 | 0.742 | — | — | — | — | 10443 |
| 16 | rsteller | 4 | 1 | 宽度配对校正 | 61.48 | 60.52 | — | 0.737 | 0.747 | 8:337 | 8:43600 | 10671 |

| 块 | 数据集 | 并发 | 指标 | 两次 A 均值 | 两次 B 均值 | B 相对 A |
|---:|---|---:|---|---:|---:|---:|
| 1 | rsteller | 1 | Decode tok/s | 61.20 | 61.29 | +0.16% |
| 2 | rsteller | 4 | Output tok/s (wall) | 166.58 | 166.29 | -0.18% |
| 3 | rsteller | 4 | Output tok/s (wall) | 166.57 | 166.06 | -0.31% |
| 4 | rsteller | 1 | Decode tok/s | 61.13 | 61.24 | +0.18% |

同一数据集、同一并发的两个块：
- rsteller 并发 1 两块同向，宽度配对校正 更高。
- rsteller 并发 4 两块同向，宽度配对校正 更低。
