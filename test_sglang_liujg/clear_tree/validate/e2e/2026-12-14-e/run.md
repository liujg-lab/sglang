# ClearTree 后继分数配对，轨迹 200 轮

## 事先

- `2026-12-14-e` 在 `d0996810f84aa2f3d75a3534a09b9e8bdec05862` 上只跑一格。Draft 设 `SGLANG_CLEAR_W_CPG=1` 和 `SGLANG_CLEAR_W_CPG_TRACE_ROUNDS=200`。脚本从 `2026-12-14-d` 复制后只从本场 `tools/` 执行。不拼接其他场次的客户端输出。ClearTree 包按该提交的工作区字节同步。不重新预拟合。不是 ABAB，也不是同一条件的重复。
- Draft 是 RTX 3090 卡 0 上的 Qwen3-VL-2B-Instruct-W8A8-INT8，TP 1、page 1、`triton`/`triton_attn`、静态内存 0.6、容量 16。Target 是 NPU 卡 2 和 3 上的 Qwen3-VL-32B-Instruct，TP 2、page 128、`ascend`/`ascend_attn`、静态内存 0.8、容量 65。`--max-running-requests 4`，捕图 batch 1、2、4，`--clear-tree-width 8`。两端都传 `--clear-tree-widths 2 4 8 16`，不传 `--clear-tree-ks`。两端都是 `--clear-tree-tau 0.5`、`--clear-tree-max-depth 10`、`--speculative-num-steps 10`。贪心，传 `--speculative-verify-mode greedy`。
- 两端打开账本、KV reuse、bonus。Draft 另开 lookahead、`SGLANG_CLEAR_TARGET_BACKEND=npu`、接受比半衰期 1000。Target 打开 FIA、update overlap 和图预热，`BAKED_KV=0`，lookahead 关闭。不设置 `INIT_W`、`LOCK_K`、`FIXED_DEPTH`、`STOP_PRESET_K`、`GROUP_SELECT`、`PRICE_SCALE`、`DRAFT_PHASE_TIMING`、`WPAIR_RULE`、`WPAIR_METRIC`、`SMART`、`SGLANG_CLEAR_GAIN_RATIO`、`SGLANG_CLEAR_W_PGC`、`SGLANG_CLEAR_TOP1_EMA_P_INIT`、`SGLANG_CLEAR_TOP1_EMA_TRACE_ROUNDS`。本格设 `SGLANG_CLEAR_FREEZE_W=1`。`SGLANG_CLEAR_W_CPG` 和 `SGLANG_CLEAR_W_CPG_TRACE_ROUNDS=200` 只加在 Draft。放行开关行是 `frozen=True init=flat stop=joint group=whole_batch rho=1.0 depth=online`。
- 不跑预拟合。装入 `2026-12-11-a` 的 `raw/00/clear_tree_fit.json`，sha256 必须是 `26373abbd5b8c1b4dc843d696805d431b806b294c513eacfbd174025d3b99a62`。同步前把两端包目录里已有的 `clear_tree_fit*.json` 和 `.tmp` 挪到本场 `raw/sync/prior-fits/`，记下 sha256，不删除。缺文件记 `ABSENT`。指纹或头对不上就停，不改走预拟合。`eagle_info.py` 不在这个包里。预检记下工作区与 NPU 容器的 sha256，不一致就停，不改这份共享文件。
- `01` 使用装入的那一份文件。Target 设 `SGLANG_CLEAR_AUTO_PREFIT=0`，只启动一次。Draft 也只启动一次，宽度校正从空状态开始，γ_W 从 1 起。放行要看到参与 rank 的 `fit_state` 为 ready，且没有 `prefit started`、没有 `wrote fit file`、没有 `need_prefit`。拟合 sha256 全程不变。Draft 就绪时恰好一行 `[CLEAR] width-wise child-scored paired gain (winning K)`；这一行还没出现时继续等，出现第二行才停。没有 W-PGC 的就绪行，也没有 `top1 EMA p_init`。`spec_shape_mismatch` 停止。`exclude_reason` 含 `target_fallback` 也停这一格。
- Draft 的 `ntpb_options` 必须是 `[65, 33, 17, 16, 9, 8, 5, 4, 3, 2, 1]`。
- 客户端在 NPU 容器里打 Target 的 HTTP。温度 0，速率 `inf`，超时 600 秒，预算 1024，50 条，`--flush-cache`。warmup 之后发 `POST /flush_cache?timeout=30`，等到空闲再清。RSTeller 用 `test_RSTeller_ar_qwen3-vl-32B.json` 和 `/mnt/user/liujg/Downloads/test_RSTeller`，加 `--skip-metrics`。官方文件仍是 100 行，客户端按文件顺序取前 50 条。flush 要看到 TP0 和 TP1 的 `Cache flushed successfully`，以及一次 HTTP 200。
- 正式轮只计 `rids` 全部属于该格客户端 id、未排除、且 `prefit` 不为真的 `d_round`。混有预热请求的轮整轮不计。停层估计器看 `policy_estimator`，不看 `k_mode`。`policy_estimator` 为 `w_cpg` 或 `mixed` 的轮 `gain_ratio` 为 null。`tree_depth` 为 1、`w_cpg_committed` 为 false、且没有 `w_cpg` 体的种子轮可以不提交。其余未排除的 `w_cpg` 轮必须 `w_cpg_committed=true`。`w_cpg.width` 等于该轮平表宽度，`before` / `after` 是 `[γ_W, A_W, U_W, 样本数]`，`observations` 每行是 `[rid, 新层深度, 获胜 K, U, 预测增益, ΔM, 决策 γ_W, 配对数]`。决策 γ_W 等于该轮 `before` 的 γ_W，都在 `(0, 1]`。`after` 的样本数等于 `before` 的样本数加上观测行数。不把 γ 重算成 `(A+3)/(U+3)`。该格 Draft 切片按日志顺序，每个宽度第一条已提交轮（含客户端预热，不要求它属于正式请求）的 `before` 是 γ_W=1、样本数 0。正式轮不要求自己的第一条仍是 1。已提交轮按宽度分别看 `after` 样本数：同一宽度内不下降，且该宽度至少有两轮、末轮大于首轮。不同宽度各自计数，不串成一条比较。`solve_failed` 只允许为 true，且此时 `after` 的 γ_W 等于 `before` 的 γ_W；次数写入结果，单次不单独判失败。`policy_estimator=none` 且没有学习体的轮仍记有限的 `gain_ratio`。记下首个和末个已提交轮的 γ_W，以及各宽度的首末样本数。长出窗口的正式轮：`w_kind` 为 `ordinary`，b=1 时 `w=8`，b≥2 时 `w=4`，没有 `d_wpair`。`k_mode` 以 `value` 为主。
- 轨迹按同一段切片的日志顺序计数，含客户端预热。种子轮未提交，不占名额。第 1 到第 200 个已提交轮必须带 `pairs`，与 `observations` 等长，每行是 `[[a,b],...]` 且长度等于该观测的配对数。第 201 个起不得带 `pairs`。已提交轮必须多于 200，否则这一格失败。在线判定和离线判定用同一次顺序。结果记下带 `pairs` 的轮数和其后的轮数。
- 并发 1 的主指标是 Decode tok/s。没有对照，不写块方向。
- 只停本场 session。清理后端口释放、卡 0 与卡 2/3 空闲、原隧道身份未变。

## 结果

| 轮次 | 数据集 | 块 | 并发 | 组 | Decode tok/s | Output tok/s (wall) | gain 最小 | γ 首 | γ 末 | 样本首 | 样本末 | 计入轮 |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 | rsteller | 1 | 1 | 后继分数配对 | 61.67 | 60.62 | — | 0.756 | 0.766 | 8:387 | 8:21832 | 5322 |

带 pairs 的已提交轮：200
其后无 pairs 的已提交轮：5260

solve_failed 次数：0
