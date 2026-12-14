# ClearTree 默认 γ 与后继分数配对

## 事先

- `2026-12-14-d` 在 `8607ab870bd5de8e2629acb5d2242ad2fa5a3b84` 上对照默认在线 γ 和 Draft 的 `SGLANG_CLEAR_W_CPG=1`。脚本从 `2026-12-14-c` 复制后只从本场 `tools/` 执行。`2026-12-14-a`、`2026-12-14-b` 和 `2026-12-14-c` 已有正式流量，本场不拼接它们。ClearTree 包按该提交的工作区字节同步。不重新预拟合。四个块，块内 A、B 各两次，块序是 ABBA、BAAB、ABBA、BAAB。不是同一条件只跑一次。
- Draft 是 RTX 3090 卡 0 上的 Qwen3-VL-2B-Instruct-W8A8-INT8，TP 1、page 1、`triton`/`triton_attn`、静态内存 0.6、容量 16。Target 是 NPU 卡 2 和 3 上的 Qwen3-VL-32B-Instruct，TP 2、page 128、`ascend`/`ascend_attn`、静态内存 0.8、容量 65。`--max-running-requests 4`，捕图 batch 1、2、4，`--clear-tree-width 8`。两端都传 `--clear-tree-widths 2 4 8 16`，不传 `--clear-tree-ks`。两端都是 `--clear-tree-tau 0.5`、`--clear-tree-max-depth 10`、`--speculative-num-steps 10`。贪心，传 `--speculative-verify-mode greedy`。
- 两端打开账本、KV reuse、bonus。Draft 另开 lookahead、`SGLANG_CLEAR_TARGET_BACKEND=npu`、接受比半衰期 1000。Target 打开 FIA、update overlap 和图预热，`BAKED_KV=0`，lookahead 关闭。不设置 `INIT_W`、`LOCK_K`、`FIXED_DEPTH`、`STOP_PRESET_K`、`GROUP_SELECT`、`PRICE_SCALE`、`DRAFT_PHASE_TIMING`、`WPAIR_RULE`、`WPAIR_METRIC`、`SMART`、`SGLANG_CLEAR_GAIN_RATIO`、`SGLANG_CLEAR_W_PGC`、`SGLANG_CLEAR_TOP1_EMA_P_INIT`、`SGLANG_CLEAR_TOP1_EMA_TRACE_ROUNDS`、`SGLANG_CLEAR_W_CPG_TRACE_ROUNDS`。正式格都设 `SGLANG_CLEAR_FREEZE_W=1`。A 不设 `SGLANG_CLEAR_W_CPG`。B 只在 Draft 设 `SGLANG_CLEAR_W_CPG=1`。放行开关行是 `frozen=True init=flat stop=joint group=whole_batch rho=1.0 depth=online`。
- 不跑预拟合。装入 `2026-12-11-a` 的 `raw/00/clear_tree_fit.json`，sha256 必须是 `26373abbd5b8c1b4dc843d696805d431b806b294c513eacfbd174025d3b99a62`。同步前把两端包目录里已有的 `clear_tree_fit*.json` 和 `.tmp` 挪到本场 `raw/sync/prior-fits/`，记下 sha256，不删除。缺文件记 `ABSENT`。指纹或头对不上就停，不改走预拟合。`eagle_info.py` 不在这个包里。预检记下工作区与 NPU 容器的 sha256，不一致就停，不改这份共享文件。
- `01–16` 使用装入的那一份文件。Target 设 `SGLANG_CLEAR_AUTO_PREFIT=0`，只启动一次。每格只重启 Draft，所以每个 B 格的宽度校正都从空状态重新开始，γ_W 从 1 起。放行要看到参与 rank 的 `fit_state` 为 ready，且没有 `prefit started`、没有 `wrote fit file`、没有 `need_prefit`。拟合 sha256 全程不变。B 在 Draft 就绪时恰好一行 `[CLEAR] width-wise child-scored paired gain (winning K)`；这一行还没出现时继续等，出现第二行才停。A 没有这一行。A 和 B 都没有 W-PGC 的就绪行，也没有 `top1 EMA p_init`。`spec_shape_mismatch` 停止。`exclude_reason` 含 `target_fallback` 也停这一格。
- Draft 的 `ntpb_options` 必须是 `[65, 33, 17, 16, 9, 8, 5, 4, 3, 2, 1]`。
- 客户端在 NPU 容器里打 Target 的 HTTP。温度 0，速率 `inf`，超时 600 秒，预算 1024，100 条，`--flush-cache`。warmup 之后发 `POST /flush_cache?timeout=30`，等到空闲再清。RSTeller 用 `test_RSTeller_ar_qwen3-vl-32B.json` 和 `/mnt/user/liujg/Downloads/test_RSTeller`，加 `--skip-metrics`。flush 要看到 TP0 和 TP1 的 `Cache flushed successfully`，以及一次 HTTP 200。
- 正式轮只计 `rids` 全部属于该格客户端 id、未排除、且 `prefit` 不为真的 `d_round`。混有预热请求的轮整轮不计。停层估计器看 `policy_estimator`，不看 `k_mode`。A 的 `policy_estimator=gamma` 轮 `gain_ratio` 有限，并且出现小于 1 的值，没有 `w_cpg`、`w_cpg_committed`、`w_pgc`、`w_pgc_committed` 或 `top1_ema_p`。B 里 `policy_estimator` 为 `w_cpg` 或 `mixed` 的轮 `gain_ratio` 为 null。`tree_depth` 为 1、`w_cpg_committed` 为 false、且没有 `w_cpg` 体的种子轮可以不提交。其余未排除的 `w_cpg` 轮必须 `w_cpg_committed=true`。`w_cpg.width` 等于该轮平表宽度，`before` / `after` 是 `[γ_W, A_W, U_W, 样本数]`，`observations` 每行是 `[rid, 新层深度, 获胜 K, U, 预测增益, ΔM, 决策 γ_W, 配对数]`。决策 γ_W 等于该轮 `before` 的 γ_W，都在 `(0, 1]`。`after` 的样本数等于 `before` 的样本数加上观测行数。不带 `pairs`。不把 γ 重算成 `(A+3)/(U+3)`。该格 Draft 切片按日志顺序，每个宽度第一条已提交轮（含客户端预热，不要求它属于正式请求）的 `before` 是 γ_W=1、样本数 0。正式轮不要求自己的第一条仍是 1。已提交轮按宽度分别看 `after` 样本数：同一宽度内不下降，且该宽度至少有两轮、末轮大于首轮。不同宽度各自计数，不串成一条比较。`solve_failed` 只允许为 true，且此时 `after` 的 γ_W 等于 `before` 的 γ_W；次数写入结果，单次不单独判失败。`policy_estimator=none` 且没有学习体的轮仍记有限的 `gain_ratio`。每个 B 格记下首个和末个已提交轮的 γ_W，以及各宽度的首末样本数。长出窗口的正式轮：`w_kind` 为 `ordinary`，b=1 时 `w=8`，b≥2 时 `w=4`，没有 `d_wpair`。`k_mode` 以 `value` 为主。
- 并发 1 用 Decode tok/s，并发 4 用 Output tok/s (wall)。每块用两次 B 的均值相对两次 A 的均值。同一并发的两个块方向是否一致写进结果。方向不一致不算运行失败。
- 只停本场 session。清理后端口释放、卡 0 与卡 2/3 空闲、原隧道身份未变。

## 结果

| 轮次 | 数据集 | 块 | 并发 | 组 | Decode tok/s | Output tok/s (wall) | gain 最小 | γ 首 | γ 末 | 样本首 | 样本末 | 计入轮 |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 | rsteller | 1 | 1 | 默认 γ | 61.18 | 60.15 | 0.736 | — | — | — | — | 10523 |
| 02 | rsteller | 1 | 1 | 后继分数配对 | 61.47 | 60.43 | — | 0.762 | 0.759 | 8:351 | 8:42647 | 10654 |
| 03 | rsteller | 1 | 1 | 后继分数配对 | 60.94 | 59.94 | — | 0.759 | 0.763 | 8:354 | 8:43389 | 10859 |
| 04 | rsteller | 1 | 1 | 默认 γ | 61.09 | 60.05 | 0.741 | — | — | — | — | 10373 |
| 05 | rsteller | 2 | 4 | 后继分数配对 | 43.35 | 167.50 | — | 0.851 | 0.745 | 4:20 8:316 | 4:42003 8:524 | 3111 |
| 06 | rsteller | 2 | 4 | 默认 γ | 43.18 | 166.36 | 0.710 | — | — | — | — | 3171 |
| 07 | rsteller | 2 | 4 | 默认 γ | 42.90 | 164.64 | 0.713 | — | — | — | — | 3115 |
| 08 | rsteller | 2 | 4 | 后继分数配对 | 43.13 | 164.84 | — | 0.877 | 0.736 | 4:16 8:355 | 4:42477 8:752 | 3211 |
| 09 | rsteller | 3 | 4 | 默认 γ | 43.03 | 165.59 | 0.705 | — | — | — | — | 3156 |
| 10 | rsteller | 3 | 4 | 后继分数配对 | 43.03 | 165.76 | — | 0.851 | 0.748 | 4:20 8:353 | 4:42835 8:613 | 3189 |
| 11 | rsteller | 3 | 4 | 后继分数配对 | 42.96 | 166.00 | — | 0.851 | 0.758 | 4:20 8:356 | 4:42108 8:585 | 3168 |
| 12 | rsteller | 3 | 4 | 默认 γ | 43.00 | 166.78 | 0.704 | — | — | — | — | 3138 |
| 13 | rsteller | 4 | 1 | 后继分数配对 | 60.74 | 59.73 | — | 0.764 | 0.758 | 8:356 | 8:42963 | 10735 |
| 14 | rsteller | 4 | 1 | 默认 γ | 61.01 | 59.97 | 0.740 | — | — | — | — | 10383 |
| 15 | rsteller | 4 | 1 | 默认 γ | 61.27 | 60.23 | 0.736 | — | — | — | — | 10502 |
| 16 | rsteller | 4 | 1 | 后继分数配对 | 61.11 | 60.07 | — | 0.761 | 0.761 | 8:379 | 8:42588 | 10687 |

| 块 | 数据集 | 并发 | 指标 | 两次 A 均值 | 两次 B 均值 | B 相对 A |
|---:|---|---:|---|---:|---:|---:|
| 1 | rsteller | 1 | Decode tok/s | 61.14 | 61.20 | +0.11% |
| 2 | rsteller | 4 | Output tok/s (wall) | 165.50 | 166.17 | +0.40% |
| 3 | rsteller | 4 | Output tok/s (wall) | 166.19 | 165.88 | -0.18% |
| 4 | rsteller | 1 | Decode tok/s | 61.14 | 60.92 | -0.35% |

同一数据集、同一并发的两个块：
- rsteller 并发 1 两块方向不一致。
- rsteller 并发 4 两块方向不一致。

solve_failed 次数：0
