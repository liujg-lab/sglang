# ClearTree 默认 γ 与固定 γ=1

## 事先

- `2026-12-11-a` 在 `70cee5fe7bfcd3611294c553326f6ac8aca8a54f` 上对照默认在线 γ 和固定 γ=1。脚本从 `2026-12-10-g` 复制后只从本场 `tools/` 执行。不改 ClearTree 实现。每个数据集四块，块内 A、B 各两次，块序是 ABBA、BAAB、ABBA、BAAB。不是同一条件只跑一次。
- Draft 是 RTX 3090 卡 0 上的 Qwen3-VL-2B-Instruct-W8A8-INT8，TP 1、page 1、`triton`/`triton_attn`、静态内存 0.6、容量 16。Target 是 NPU 卡 2 和 3 上的 Qwen3-VL-32B-Instruct，TP 2、page 128、`ascend`/`ascend_attn`、静态内存 0.8、容量 65。`--max-running-requests 4`，捕图 batch 1、2、4，`--clear-tree-width 8`。两端都传 `--clear-tree-widths 2 4 8 16`，不传 `--clear-tree-ks`。两端都是 `--clear-tree-tau 0.5`、`--clear-tree-max-depth 10`、`--speculative-num-steps 10`。贪心，传 `--speculative-verify-mode greedy`。
- 两端打开账本、KV reuse、bonus。Draft 另开 lookahead、`SGLANG_CLEAR_TARGET_BACKEND=npu`、接受比半衰期 1000。Target 打开 FIA、update overlap 和图预热，`BAKED_KV=0`，lookahead 关闭。不设置 `INIT_W`、`LOCK_K`、`FIXED_DEPTH`、`STOP_PRESET_K`、`GROUP_SELECT`、`PRICE_SCALE`、`DRAFT_PHASE_TIMING`、`WPAIR_RULE`、`WPAIR_METRIC`、`SMART`。正式格两组都设 `SGLANG_CLEAR_FREEZE_W=1`。A 不设 `SGLANG_CLEAR_GAIN_RATIO`。B 只在 Draft 设 `SGLANG_CLEAR_GAIN_RATIO=1`。放行开关行是 `frozen=True init=flat stop=joint group=whole_batch rho=1.0 depth=online`。预拟合那一对是 `frozen=False init=flat`，同一条停层尾巴。
- `00` 重新预拟合。同步前把两端包目录里已有的 `clear_tree_fit*.json` 和 `.tmp` 挪到本场 `raw/sync/prior-fits/`，记下 sha256，不删除。缺文件记 `ABSENT`。保留集不含这两份现行拟合。放行要看到贪心路径的 `no fit file`、Target 一次 `prefit started` 和 `prefit driver finished state=ready`、Draft 只写一次 `clear_tree_fit.json`。W=4 和 W=8 在捕到的 batch 1、2、4 上要有层样本。写完后停掉这一对进程。
- `01–32` 装入 `00` 写下的那一份文件。Target 设 `SGLANG_CLEAR_AUTO_PREFIT=0`，只启动一次。每格只重启 Draft。放行要看到参与 rank 的 `fit_state` 为 ready，且没有 `prefit started`、没有 `wrote fit file`、没有 `need_prefit`。拟合 sha256 全程与 `00` 相同。`spec_shape_mismatch` 停止。`exclude_reason` 含 `target_fallback` 也停这一格。
- Draft 的 `ntpb_options` 必须是 `[65, 33, 17, 16, 9, 8, 5, 4, 3, 2, 1]`。
- 客户端在 NPU 容器里打 Target 的 HTTP。温度 0，速率 `inf`，超时 600 秒，预算 1024，100 条，`--flush-cache`。RSTeller 用 `test_RSTeller_ar_qwen3-vl-32B.json` 和 `/mnt/user/liujg/Downloads/test_RSTeller`，加 `--skip-metrics`。Alpaca 用 `/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval/alpaca_data_transform.jsonl` 的前 100 条，`--dataset alpaca`，不加 `--skip-metrics`，也不用 `--dataset all`。先跑完 RSTeller 再跑 Alpaca。flush 要看到 TP0 和 TP1 的 `Cache flushed successfully`，以及一次 HTTP 200。
- 正式轮只计 `rids` 全部属于该格客户端 id、未排除、且 `prefit` 不为真的 `d_round`。混有预热请求的轮整轮不计。B 的这些轮 `gain_ratio` 都是 1，并且该进程的完整 Draft 日志里 pin 恰好一行。A 没有 pin，并且这些轮里出现小于 1 的值。长出窗口的正式轮：`w_kind` 为 `ordinary`，b=1 时 `w=8`，b≥2 时 `w=4`，没有 `d_wpair`。`k_mode` 以 `value` 为主。
- 分析按数据集分开。每块用两次 B 的均值相对两次 A 的均值。并发 1 用 Decode tok/s，并发 4 用 Output tok/s (wall)。同一数据集、同一并发的两个块方向是否一致写进结果。方向不一致不算运行失败。不把两个数据集的吞吐合在一起比。
- 只停本场 session。清理后端口释放、卡 0 与卡 2/3 空闲、原隧道身份未变。

| 轮次 | 阶段 | 块 | 组 | 数据集 | 并发 | 条数 | 预算 | 第几次 |
|---|---|---:|---|---|---:|---:|---:|---:|
| 00 | 预拟合 | — | 不设 γ、不冻结宽度 | — | — | 0 | — | 1 |
| 01 | 正式 | 1 | 默认校正 | RSTeller | 1 | 100 | 1024 | 1 |
| 02 | 正式 | 1 | 固定为 1 | RSTeller | 1 | 100 | 1024 | 1 |
| 03 | 正式 | 1 | 固定为 1 | RSTeller | 1 | 100 | 1024 | 2 |
| 04 | 正式 | 1 | 默认校正 | RSTeller | 1 | 100 | 1024 | 2 |
| 05 | 正式 | 2 | 固定为 1 | RSTeller | 4 | 100 | 1024 | 1 |
| 06 | 正式 | 2 | 默认校正 | RSTeller | 4 | 100 | 1024 | 1 |
| 07 | 正式 | 2 | 默认校正 | RSTeller | 4 | 100 | 1024 | 2 |
| 08 | 正式 | 2 | 固定为 1 | RSTeller | 4 | 100 | 1024 | 2 |
| 09 | 正式 | 3 | 默认校正 | RSTeller | 4 | 100 | 1024 | 3 |
| 10 | 正式 | 3 | 固定为 1 | RSTeller | 4 | 100 | 1024 | 3 |
| 11 | 正式 | 3 | 固定为 1 | RSTeller | 4 | 100 | 1024 | 4 |
| 12 | 正式 | 3 | 默认校正 | RSTeller | 4 | 100 | 1024 | 4 |
| 13 | 正式 | 4 | 固定为 1 | RSTeller | 1 | 100 | 1024 | 3 |
| 14 | 正式 | 4 | 默认校正 | RSTeller | 1 | 100 | 1024 | 3 |
| 15 | 正式 | 4 | 默认校正 | RSTeller | 1 | 100 | 1024 | 4 |
| 16 | 正式 | 4 | 固定为 1 | RSTeller | 1 | 100 | 1024 | 4 |
| 17 | 正式 | 5 | 默认校正 | Alpaca | 1 | 100 | 1024 | 1 |
| 18 | 正式 | 5 | 固定为 1 | Alpaca | 1 | 100 | 1024 | 1 |
| 19 | 正式 | 5 | 固定为 1 | Alpaca | 1 | 100 | 1024 | 2 |
| 20 | 正式 | 5 | 默认校正 | Alpaca | 1 | 100 | 1024 | 2 |
| 21 | 正式 | 6 | 固定为 1 | Alpaca | 4 | 100 | 1024 | 1 |
| 22 | 正式 | 6 | 默认校正 | Alpaca | 4 | 100 | 1024 | 1 |
| 23 | 正式 | 6 | 默认校正 | Alpaca | 4 | 100 | 1024 | 2 |
| 24 | 正式 | 6 | 固定为 1 | Alpaca | 4 | 100 | 1024 | 2 |
| 25 | 正式 | 7 | 默认校正 | Alpaca | 4 | 100 | 1024 | 3 |
| 26 | 正式 | 7 | 固定为 1 | Alpaca | 4 | 100 | 1024 | 3 |
| 27 | 正式 | 7 | 固定为 1 | Alpaca | 4 | 100 | 1024 | 4 |
| 28 | 正式 | 7 | 默认校正 | Alpaca | 4 | 100 | 1024 | 4 |
| 29 | 正式 | 8 | 固定为 1 | Alpaca | 1 | 100 | 1024 | 3 |
| 30 | 正式 | 8 | 默认校正 | Alpaca | 1 | 100 | 1024 | 3 |
| 31 | 正式 | 8 | 默认校正 | Alpaca | 1 | 100 | 1024 | 4 |
| 32 | 正式 | 8 | 固定为 1 | Alpaca | 1 | 100 | 1024 | 4 |

## 结果

| 轮次 | 数据集 | 块 | 并发 | 组 | Decode tok/s | Output tok/s (wall) | gain 最小 | 计入轮 |
|---|---|---:|---:|---|---:|---:|---:|---:|
| 01 | rsteller | 1 | 1 | 默认校正 | 61.37 | 60.36 | 0.734 | 10558 |
| 02 | rsteller | 1 | 1 | 固定为 1 | 60.33 | 59.37 | 1.000 | 10127 |
| 03 | rsteller | 1 | 1 | 固定为 1 | 59.98 | 59.02 | 1.000 | 10258 |
| 04 | rsteller | 1 | 1 | 默认校正 | 61.45 | 60.46 | 0.743 | 10582 |
| 05 | rsteller | 2 | 4 | 固定为 1 | 42.89 | 165.07 | 1.000 | 2979 |
| 06 | rsteller | 2 | 4 | 默认校正 | 43.23 | 166.50 | 0.703 | 3117 |
| 07 | rsteller | 2 | 4 | 默认校正 | 43.52 | 167.85 | 0.702 | 3090 |
| 08 | rsteller | 2 | 4 | 固定为 1 | 42.38 | 163.84 | 1.000 | 2950 |
| 09 | rsteller | 3 | 4 | 默认校正 | 43.33 | 167.06 | 0.705 | 3090 |
| 10 | rsteller | 3 | 4 | 固定为 1 | 42.78 | 165.40 | 1.000 | 2982 |
| 11 | rsteller | 3 | 4 | 固定为 1 | 42.72 | 164.87 | 1.000 | 2966 |
| 12 | rsteller | 3 | 4 | 默认校正 | 43.34 | 166.74 | 0.710 | 3127 |
| 13 | rsteller | 4 | 1 | 固定为 1 | 60.80 | 59.84 | 1.000 | 10133 |
| 14 | rsteller | 4 | 1 | 默认校正 | 61.11 | 60.14 | 0.737 | 10443 |
| 15 | rsteller | 4 | 1 | 默认校正 | 61.02 | 60.05 | 0.733 | 10503 |
| 16 | rsteller | 4 | 1 | 固定为 1 | 60.61 | 59.65 | 1.000 | 9975 |
| 17 | alpaca | 5 | 1 | 默认校正 | 70.28 | 69.49 | 0.762 | 6551 |
| 18 | alpaca | 5 | 1 | 固定为 1 | 69.52 | 68.76 | 1.000 | 6381 |
| 19 | alpaca | 5 | 1 | 固定为 1 | 69.38 | 68.62 | 1.000 | 6330 |
| 20 | alpaca | 5 | 1 | 默认校正 | 70.49 | 69.68 | 0.763 | 6329 |
| 21 | alpaca | 6 | 4 | 固定为 1 | 48.59 | 187.04 | 1.000 | 1772 |
| 22 | alpaca | 6 | 4 | 默认校正 | 49.10 | 189.36 | 0.737 | 1842 |
| 23 | alpaca | 6 | 4 | 默认校正 | 48.60 | 188.15 | 0.733 | 1794 |
| 24 | alpaca | 6 | 4 | 固定为 1 | 47.85 | 184.57 | 1.000 | 1809 |
| 25 | alpaca | 7 | 4 | 默认校正 | 48.78 | 187.61 | 0.734 | 1839 |
| 26 | alpaca | 7 | 4 | 固定为 1 | 48.36 | 186.88 | 1.000 | 1787 |
| 27 | alpaca | 7 | 4 | 固定为 1 | 47.47 | 183.00 | 1.000 | 1825 |
| 28 | alpaca | 7 | 4 | 默认校正 | 48.80 | 188.76 | 0.733 | 1849 |
| 29 | alpaca | 8 | 1 | 固定为 1 | 69.83 | 69.05 | 1.000 | 6229 |
| 30 | alpaca | 8 | 1 | 默认校正 | 70.35 | 69.55 | 0.769 | 6369 |
| 31 | alpaca | 8 | 1 | 默认校正 | 70.34 | 69.53 | 0.754 | 6284 |
| 32 | alpaca | 8 | 1 | 固定为 1 | 69.61 | 68.84 | 1.000 | 6256 |

| 块 | 数据集 | 并发 | 指标 | 两次 A 均值 | 两次 B 均值 | B 相对 A |
|---:|---|---:|---|---:|---:|---:|
| 1 | rsteller | 1 | Decode tok/s | 61.41 | 60.16 | -2.04% |
| 2 | rsteller | 4 | Output tok/s (wall) | 167.18 | 164.45 | -1.63% |
| 3 | rsteller | 4 | Output tok/s (wall) | 166.90 | 165.13 | -1.06% |
| 4 | rsteller | 1 | Decode tok/s | 61.06 | 60.70 | -0.59% |
| 5 | alpaca | 1 | Decode tok/s | 70.38 | 69.45 | -1.33% |
| 6 | alpaca | 4 | Output tok/s (wall) | 188.75 | 185.81 | -1.56% |
| 7 | alpaca | 4 | Output tok/s (wall) | 188.19 | 184.94 | -1.72% |
| 8 | alpaca | 1 | Decode tok/s | 70.34 | 69.72 | -0.89% |

同一数据集、同一并发的两个块：
- rsteller 并发 1 两块同向，固定 γ=1 更低。
- rsteller 并发 4 两块同向，固定 γ=1 更低。
- alpaca 并发 1 两块同向，固定 γ=1 更低。
- alpaca 并发 4 两块同向，固定 γ=1 更低。
