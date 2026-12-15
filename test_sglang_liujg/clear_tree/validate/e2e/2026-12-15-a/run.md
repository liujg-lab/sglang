# ClearTree W-CPG 重跑：主表 Qwen3-0.6B/32B 与 Qwen2.5-0.5B/14B

R1	15‑a	主表其余两对模型
R2	15‑b	消融 3
R3	16‑b	RPD
R4	16‑a	CUDA

## 事先

- 要回答的问题：论文主方法改为 W-CPG 以后，主表（表 1、表 2）其余两对模型的完整 ClearTree 是多少。Qwen3-VL 两行组由 `2026-12-14-f` 的 37–48 提供。
- 前提：`2026-12-14-f` 已跑完。O、G、M 的 W-CPG 宽度检查除两格外都通过：19 是消融 O 的 theta ratio，44 是主表 Alpaca 并发 4 的正式请求覆盖 99/100。本场用与 37–48 相同的 `group=main`，按这个复核结果开跑。四个单测已在容器 `liujg_sglang` 里通过（628 passed，1565 subtests passed）。本场不再跑 pytest，也不把单测写进端到端通过线。
- 代码与脚本：
  - 本场在 `d2446827701acce93caf51f2248178e17758b975` 上跑。相对 `2026-12-14-f` 的 `e05ade697a`，中间只有测试记录提交，`python/sglang/srt/speculative/clear_tree_remote` 没有差异。ClearTree 包按该提交的工作区字节同步到 Draft 机和 NPU 容器，预检记下两边的 sha256，不一致按 A 档全场停。
  - 启动、放行、清理脚本从 `2026-12-14-f/tools/` 复制，`check_wcpg_widths.py` 一并复制。客户端的数据路径和脚本照搬 `2026-12-05-b/tools/run-client.sh` 的四个文本集。只从本场 `tools/` 执行，不拼接其他场次的客户端输出。
  - 不改论文稿，不改 ClearTree 实现，不创建 commit。
- 分两段，每段一对模型、一次 Target 部署、一份拟合：

  | 段 | 目录 | Draft 模型 | Target 模型 | Target 卡 | TP |
  |---|---|---|---|---|---:|
  | q3 | `raw/q3/` | `/home_18T/liujg/Hugging_Face/Qwen/Qwen3/Qwen3-0.6B` | `/mnt/user/liujg/Downloads/Qwen3-32B` | 2、3 | 2 |
  | q25 | `raw/q25/` | `/home_18T/liujg/Hugging_Face/Qwen/Qwen2.5/Qwen2.5-0.5B-Instruct` | `/mnt/user/liujg/Downloads/Qwen2.5-14B-Instruct` | 2 | 1 |

  先跑 q3，再跑 q25。两段的模型、卡和 TP 都与 `2026-12-05-b` 的 `meta.json` 相同。
- 部署（两段相同，除上表外）：
  - Draft：RTX 3090 卡 0，TP 1、page 1、`triton`，不传 `--mm-attention-backend`，静态内存 0.6，容量 64。`--speculative-num-draft-tokens` 传 64；14-e 起的 `server.sh` 里写的是 16，复制后要改。
  - Target：page 128、`ascend`、`--mm-attention-backend ascend_attn`（与 12-05-b 相同），静态内存 0.8，容量 65。
  - 两端共同参数：`--max-running-requests 4`，捕图 batch 1、2、4，`--clear-tree-width 8`。两端都不传 `--clear-tree-widths` 和 `--clear-tree-ks`，用默认的 2 4 8 16 32 64。两端都是 `--clear-tree-tau 0.5`、`--clear-tree-max-depth 10`、`--speculative-num-steps 10`，`--speculative-verify-mode greedy`。
  - RPC 直接走 `localhost:30019`，不接时延代理。已有的 `ssh -N` 不新建、不杀掉。
- 开关：
  - 两端都打开账本、KV reuse、bonus（`SGLANG_CLEAR_BONUS_PREDICTION=1`）。
  - Draft 另开 lookahead、`SGLANG_CLEAR_TARGET_BACKEND=npu`、接受比半衰期 1000，设 `SGLANG_CLEAR_W_CPG=1`。在线选宽打开，不设 `FREEZE_W`。
  - Target 的 01–08 设 `SGLANG_CLEAR_AUTO_PREFIT=0`，打开 FIA、update overlap 和图预热，`BAKED_KV=0`，lookahead 关闭。
  - 两端都不设：`FREEZE_W`、`INIT_W`、`GROUP_SELECT`、`PRICE_SCALE`、`FIXED_DEPTH`、`LOCK_K`、`STOP_PRESET_K`、`DRAFT_PHASE_TIMING`、`WPAIR_RULE`、`WPAIR_METRIC`、`SMART`、`SGLANG_CLEAR_GAIN_RATIO`、`SGLANG_CLEAR_W_PGC`、`SGLANG_CLEAR_TOP1_EMA_P_INIT`、`SGLANG_CLEAR_TOP1_EMA_TRACE_ROUNDS`、`SGLANG_CLEAR_W_CPG_TRACE_ROUNDS`。
  - 放行开关行：`frozen=False init=flat stop=joint group=whole_batch rho=1.0 depth=online`。
- 拟合文件：每段在本提交上重新做一次贪心预拟合（段内 00），该段 01–08 都用这一份。`2026-12-05-b` 的 `raw/qwen3/`、`raw/qwen25/` 拟合只作参照，不装入。
  - 每段 00 之前：把 Draft 包目录和 NPU 包目录里已有的 `clear_tree_fit*.json` 和 `.tmp` 挪到本场 `raw/sync/prior-fits/<段>/`，记下 sha256，不删除；缺文件记 `ABSENT`。挪走以后包目录里不能再有拟合文件。q3 之前挪走的会包括 14-f 的拟合，之后 RPD 场的贪心段还要用它，所以只挪不删。
  - 00 两端都不设 `SGLANG_CLEAR_AUTO_PREFIT`，也不设 `W_CPG`；其余部署与开关同上。不发正式请求。
  - 00 放行：
    - 贪心路径打过 `no fit file`；
    - Target 有一次 `prefit driver finished state=ready`；
    - Draft 只写一次 `clear_tree_fit.json`；
    - W=2、4、8、16、32、64 在预拟合要求的每个（宽度, batch）上都有层样本，缺一档按 A 档停本段；因未捕图而跳过的组合单列，不算缺。
    - 写完后记下 sha256、指纹、`widths`（必须是 `[2, 4, 8, 16, 32, 64]`）、`ks`（必须是 `[2, 4, 8, 16, 32, 64]`）、`max_depth`（必须是 10），然后停掉这对进程。
  - 01–08：Target 重新启动一次并设 `SGLANG_CLEAR_AUTO_PREFIT=0`，Draft 装入本段 00 写下的文件。放行要看到参与 rank 的 `fit_state` 为 ready，且没有 `prefit started`、`wrote fit file`、`need_prefit`。拟合 sha256 全段与 00 写完时相同。指纹或头对不上按 A 档停本段，不改走预拟合。
  - 段末把本段拟合复制到 `raw/<段>/clear_tree_fit.json` 并记 sha256，再挪出包目录，下一段才能预拟合。
- 每段 01–08 的 Target 只启动一次，每格只重启 Draft，所以每格的 W-CPG 状态和在线选宽都从空开始，γ_W 从 1 起，与 14-f 的 37–48 相同。Draft 的 `ntpb_options` 必须是 `[65, 64, 33, 32, 17, 16, 9, 8, 5, 4, 3, 2, 1]`，Draft 启动日志里的宽度候选是 `[2, 4, 8, 16, 32, 64]`。
- 客户端：
  - 在 NPU 容器里打 Target 的 HTTP。温度 0，速率 `inf`，超时 600 秒，预算 1024，`--flush-cache`。
  - GSM8K：`eval_spectre_gsm8k_serving.py`，测试集前 100 题。`--data-file /mnt/user/liujg/Downloads/grade-school-math-master/grade_school_math/data/test.jsonl`，`--train-file` 为同目录 `train.jsonl`。
  - Alpaca、HumanEval、MT-bench：`eval_spectre_textbench_serving.py --dataset alpaca|humaneval|mtbench`。文本根目录是 `/mnt/user/liujg/Downloads/alpaca_and_MT_bench_and_humaneval`，文件分别是 `alpaca_data_transform.jsonl`、`HumanEval.jsonl`、`mt_bench/question.jsonl`。满 100 取文件顺序前 100，不足 100 则全测，所以 Alpaca 和 HumanEval 是 100，MT-bench 是 80。
  - 文本集不加 `--skip-metrics`。GSM8K 准确率留在 CSV，不作为通过条件。本机 `/home_18T/liujg/` 下的同名语料不给 NPU 客户端读。论文里 RSTeller 和 WaterCaption 只属于 Qwen3-VL，本场不测。
  - 每格客户端先预热第一条，然后发 `POST /flush_cache?timeout=30`，等到空闲再清。预热和 flush 不计入正式 wall。
  - flush 放行：q3（tp 2）要看到 TP0 和 TP1 的 `Cache flushed successfully`；q25（tp 1）是一行不带 TP 前缀的 `Cache flushed successfully`。两段都要有一次 HTTP 200。
- 正式轮的筛选：只计 `rids` 全部属于该格客户端 `response_meta_info.id`、未排除、且 `prefit` 不为真的 `d_round`。混有预热请求的轮整轮丢弃。`w_kind` 允许 `ordinary`、`probe_w`、`superset`，`w` 取 2–64 中的任一档，允许 `d_wpair`。
- 每格验收：
  - 没有 `spec_shape_mismatch`。`exclude_reason` 不含 `target_fallback`。开关行与上文一致。Draft rank 0 正式轮的 `opt_bonus_forwards` 合计大于 0。
  - 就绪行：Draft 就绪时恰好一行 `[CLEAR] width-wise child-scored paired gain (winning K)`。还没出现时继续等，出现第二行按 B 档处理。没有 W-PGC 的就绪行，也没有 `top1 EMA p_init`。
  - 逐轮检查：
    - `policy_estimator` 为 `w_cpg` 或 `mixed` 的轮，`gain_ratio` 为 null。
    - 未排除的正式轮都带 `w_cpg_eligibility`。`eligible` 的轮必须 `w_cpg_committed=true`；其余状态的轮不提交，也不带 `w_cpg` 体。凡是提交了的轮，状态都是 `eligible`。
    - `w_cpg.width` 等于该轮实际建树宽度 `w`，对 `ordinary`、`probe_w`、`superset` 三种轮型都成立。探测轮和超集轮学进自己的建树宽度。
    - 决策 γ_W（`observations` 第 7 列）都等于该轮 `before` 的 γ_W，且在 (0, 1] 内。`after` 的样本数等于 `before` 的样本数加观测行数。
    - 同一宽度上一个已提交轮的 `after` 逐项等于下一个已提交轮的 `before`；每个宽度第一个已提交轮的 `before` 是 `[1, 0, 0, 0]`。
    - 不带 `pairs`。`solve_failed` 只允许为 true，此时 `after` 的 γ_W 等于 `before` 的 γ_W，次数写入结果。`d_wpair` 行不带 `w_cpg` 体。
  - 逐宽度验收：每格采集后运行
    ```
    python3 -I -B tools/check_wcpg_widths.py --draft-log raw/<段>/NN/<Draft 日志> --client raw/<段>/NN/<正式客户端 JSONL>
    ```
    - Draft 日志用本格完整的那一份：从冷启动开始，含预热。
    - 输出存为 `raw/<段>/NN/check_wcpg_widths.json`，`passed` 必须为 true。
    - `eligible_widths` 只要求是 `[2, 4, 8, 16, 32, 64]` 的子集。只出现一档不算失败，在结果里写明。
- 出错处理：分三档。每次出错都记进结果的「出错与补跑记录」，保留现场日志，不删除也不覆盖。
  - A 档：
    - 全场停：两端包 sha256 不一致；`localhost:30019` 连续 10 分钟不通（只检查，不新建、不杀掉 `ssh -N`）。单测已在开跑前通过，本场不再跑。
    - 停本段，进入下一段：本段 00 预拟合不放行；本段拟合 sha256 或指纹中途变了，或某格放行时看到 prefit 相关行；本段 Target 重启后 10 分钟内仍不就绪，或本段 Target 已重启 2 次后又挂第 3 次；本段连续 3 格 B 档（补跑格也算）。
    - q3 停段后，q25 照常从挪走拟合、00 预拟合开始。q25 停段时全场结束。
  - B 档，本格作废，接着跑下一格：Draft 启动失败、就绪超时、中途崩溃，或就绪行重复、缺失；开关行、`ntpb_options` 或宽度候选不符；客户端报错、超时、返回条数不足，或 flush 放行不满足；出现 `spec_shape_mismatch`，或 `exclude_reason` 含 `target_fallback`；`opt_bonus_forwards` 合计为 0。
    1. 停掉本格的 Draft 和客户端（只停本场启动的进程），确认卡 0 空闲。
    2. 在逐格结果里填「作废：原因」，进入下一格。
    3. 如果 Target 也挂了，用本段同一份拟合、`AUTO_PREFIT=0` 重启 Target，核对拟合 sha256 和图预热后继续，并在后续格的验收列注明「Target 第 n 次启动」。
  - C 档，数据保留，标为验收不通过，接着跑：逐轮检查或 `check_wcpg_widths.py` 不通过；换宽事件的记录对不上。本格照常算全部指标，验收列写「C：失败项」，回填表照填，表下列出用到的 C 档格，是否采用待复核。
- 补跑：B 档作废的格在本段 08 跑完后、换 Target 之前按编号补跑一次，编号写成 `NNr`，配置与原格相同，Draft 照常冷启动。补跑也作废时原格填「未跑」，不再补第二次。C 档格不补跑。
- 指标：
  - 主指标：并发 1 用客户端 CSV 的 Decode tok/s，并发 4 用 Output tok/s (wall)，与 `2026-12-05-b` 口径相同。
  - 另报：解码轮速率（正式轮 `price_tokens` 之和除以 `price_ms` 之和）、接受量（`d_round.accepted` 的轮均值）、平均树深（`e_rid.depth`）、平均 K、各服务宽度的轮数占比、探测轮与超集轮占比、换宽次数、GSM8K 准确率。
  - W-CPG 学习：每格按「轮型 × 建树宽度」报轮数、`w_cpg` 轮数、`eligible` 轮数、已提交轮数、不学的轮按 `w_cpg_eligibility` 原因的计数，以及各宽度首末已提交轮的 γ_W 和样本数，取自 `check_wcpg_widths.json` 的 `by_width`。
  - 换宽事件：轮号、旧宽度、新宽度，以及换宽后新宽度第一条 `ordinary` 轮读到的 γ_W 和该宽度当时的样本数。
  - 相对 `2026-12-05-b`：同一格本场主指标除以 12-05-b 的主指标减 1。只报不判；差值里同时含 W-CPG、`a63616003` 以来的代码改动和每格重启 Draft，不能单独归于 W-CPG。
- 估计耗时约 4–4.5 小时：
  - q3：两次 Target 启动和 00 预拟合约 45 分钟；客户端按 12-05-b 约 92 分钟（并发 1 约 66 分钟、并发 4 约 25 分钟）；每格重启 Draft 约 25 分钟。合计约 2.7 小时。
  - q25：两次 Target 启动和 00 预拟合约 40 分钟；客户端约 24 分钟；每格重启 Draft 约 25 分钟。合计约 1.5 小时。
  - 补跑不计入估计。
- 与 `2026-12-05-b` 的差别：
  - 停层收益改为 W-CPG（`SGLANG_CLEAR_W_CPG=1`）；运行时提交从 `a63616003` 换成本场提交。
  - 本场每格都重启 Draft，原场同一模型的八格之间不重启。
  - 宽度和 K 的候选相同（默认 2–64），两场都在当场预拟合。
  - 写表时在表注里注明。
- 只停本场 session。清理后端口释放、卡 0 与卡 2/3 空闲、原隧道身份未变，包目录里没有 `clear_tree_fit*.json`。

| 段 | 轮次 | 负载 | 并发 | 条数 | 预算 |
|---|---|---|---:|---:|---:|
| q3 | 00 | 预拟合 | — | 0 | — |
| q3 | 01 | GSM8K | 1 | 97.59 | 96.13 | 97.95 | 6.14 | 7.87 | 30.29 | 5998 | 8:93.2% | 0.7% | 6.2% | 0 | 0 | 0.9700 | 通过 |
| q3 | 02 | Alpaca | 1 | 68.86 | 68.52 | 69.01 | 3.50 | 5.60 | 30.36 | 17535 | 8:93.7% | 0.7% | 5.6% | 0 | 0 | — | 通过 |
| q3 | 03 | MT-bench | 1 | 70.73 | 70.40 | 70.89 | 3.66 | 5.61 | 29.41 | 15350 | 8:93.7% | 0.7% | 5.7% | 0 | 0 | — | 通过 |
| q3 | 03r | MT-bench | 1 | 70.73 | 70.40 | 70.89 | 3.66 | 5.61 | 29.41 | 15350 | 8:93.7% | 0.7% | 5.7% | 0 | 0 | — | 通过 |
| q3 | 04 | HumanEval | 1 | 80.58 | 80.18 | 80.74 | 4.54 | 6.44 | 31.50 | 18118 | 8:93.7% | 0.7% | 5.7% | 0 | 0 | — | 通过 |
| q3 | 05 | GSM8K | 4 | 63.46 | 244.61 | 256.94 | 20.01 | 7.91 | 15.48 | 1733 | 4:89.4% 8:0.1% | 0.6% | 9.8% | 0 | 0 | 0.9600 | 通过 |
| q3 | 06 | Alpaca | 4 | 47.48 | 186.24 | 189.48 | 10.82 | 5.40 | 13.41 | 5170 | 4:90.6% 8:1.2% | 0.7% | 7.6% | 0 | 0 | — | 通过 |
| q3 | 07 | MT-bench | 4 | 49.26 | 191.65 | 194.67 | 11.42 | 5.45 | 12.99 | 4582 | 4:91.4% 8:0.4% | 0.7% | 7.5% | 0 | 0 | — | 通过 |
| q3 | 08 | HumanEval | 4 | 54.20 | 210.87 | 214.45 | 14.20 | 6.41 | 14.97 | 5421 | 4:89.9% 8:2.3% | 0.7% | 7.2% | 0 | 0 | — | 通过 |
| q25 | 00 | 预拟合 | — | 0 | — |
| q25 | 01 | GSM8K | 1 | 127.72 | 122.59 | 130.14 | 6.97 | 7.72 | 28.21 | 1845 | 8:92.4% | 0.7% | 6.9% | 0 | 0 | 0.8900 | 通过 |
| q25 | 02 | Alpaca | 1 | 88.65 | 87.82 | 90.62 | 3.83 | 5.09 | 29.66 | 4535 | 8:92.1% | 0.7% | 7.2% | 0 | 0 | — | 通过 |
| q25 | 03 | MT-bench | 1 | 97.56 | 96.73 | 98.84 | 4.36 | 5.49 | 27.53 | 5207 | 8:92.8% | 0.7% | 6.6% | 0 | 0 | — | 通过 |
| q25 | 04 | HumanEval | 1 | 133.05 | 131.36 | 134.59 | 7.02 | 7.76 | 28.88 | 4928 | 8:92.2% | 0.6% | 7.1% | 0 | 0 | — | 通过 |
| q25 | 05 | GSM8K | 4 | 79.84 | 291.12 | 336.93 | 22.92 | 8.26 | 16.03 | 443 | 4:82.2% 8:1.8% | 0.9% | 15.1% | 0 | 0 | 0.8800 | 通过 |
| q25 | 06 | Alpaca | 4 | 61.26 | 236.29 | 248.52 | 12.33 | 5.32 | 14.86 | 1228 | 4:84.9% 8:0.4% | 0.7% | 14.0% | 0 | 0 | — | 通过 |
| q25 | 07 | MT-bench | 4 | 67.52 | 253.64 | 262.90 | 13.92 | 5.78 | 14.98 | 1459 | 4:82.0% 8:4.7% | 0.5% | 12.8% | 0 | 0 | — | 通过 |
| q25 | 08 | HumanEval | 4 | 92.54 | 351.44 | 373.24 | 23.96 | 8.24 | 16.19 | 1321 | 4:84.2% 8:2.7% | 0.5% | 12.6% | 0 | 0 | — | 通过 |

## 结果

### 开跑前检查

| 项 | 结果 | 说明 |
|---|---|---|
| `2026-12-14-f` 复核通过 | 通过 | 19 为 theta ratio，44 为覆盖 99/100；其余 O/G/M 的 W-CPG 宽度检查通过 |
| 单测 test_clear_tree_ledger.py | 通过 | 容器 liujg_sglang，与下面三份一起 628 passed |
| 单测 test_clear_tree_fit.py | 通过 | 同上 |
| 单测 test_clear_tree_group_lookahead.py | 通过 | 同上 |
| 单测 test_clear_tree_smart.py | 通过 | 同上，1565 subtests passed |
| 工作区与 NPU 容器 ClearTree 包 sha256 一致（`d244682770`） | 通过 | `raw/sync/draft.manifest` 与 `npu.manifest` 相同 |
| `tools/check_wcpg_widths.py` 与 `_template/tools/` 的 sha256 一致 | 通过 | `1d4b01ade3050b04d74232603a3bb7263e1c4f63c9da03da47f3751696cb5752` |
| Draft `--speculative-num-draft-tokens 64`，两端不传宽度和 K 候选 | 通过 | `tools/server.sh`：Draft 64，Target 65，无 `--clear-tree-widths` / `--clear-tree-ks` |

### 各段预拟合

| 项 | q3 | q25 |
|---|---|---|
| 挪走的旧拟合（sha256 或 `ABSENT`） | draft: 6bfa7bd0f3ea59b9871cf7451562ce606d89b46b2e2e5d268bed12c7cb468a84  clear_tree_fit.json ABSENT  clear_tree_fit.rpd.json ABSENT  clear_tree_fit.bak.json ABSENT  clear_tree_fit.bak2.json ABSENT  clear_tree_fit.rpd.bak.json ABSENT  clear_tree_fit.rpd.bak2.json; target: ABSENT  clear_tree_fit.json ABSENT  clear_tree_fit.rpd.json ABSENT  clear_tree_fit.bak.json ABSENT  clear_tree_fit.bak2.json ABSENT  clear_tree_fit.rpd.bak.json ABSENT  clear_tree_fit.rpd.bak2.json | draft: ABSENT  clear_tree_fit.json ABSENT  clear_tree_fit.rpd.json ABSENT  clear_tree_fit.bak.json ABSENT  clear_tree_fit.bak2.json ABSENT  clear_tree_fit.rpd.bak.json ABSENT  clear_tree_fit.rpd.bak2.json; target: ABSENT  clear_tree_fit.json ABSENT  clear_tree_fit.rpd.json ABSENT  clear_tree_fit.bak.json ABSENT  clear_tree_fit.bak2.json ABSENT  clear_tree_fit.rpd.bak.json ABSENT  clear_tree_fit.rpd.bak2.json |
| `prefit driver finished state=ready`、Draft 只写一次拟合 | 见 `raw/q3/00/` | 见 `raw/q25/00/` |
| 拟合头：`widths`、`ks`、`max_depth`、指纹 | widths=[2, 4, 8, 16, 32, 64] ks=[2, 4, 8, 16, 32, 64] max_depth=10 fingerprint=86bbf641 | widths=[2, 4, 8, 16, 32, 64] ks=[2, 4, 8, 16, 32, 64] max_depth=10 fingerprint=86bbf641 |
| 拟合 sha256（段内每格前后不变） | c7bbd90600a913be7a5557e445ac13b52c4bef48eb6aaa3fc24777b3af7ad0db | d80a8910ede2e712c55ee45bb5982934f4801f7fb2519471634b55cbbb930d59 |
| W=2/4/8/16/32/64 在要求的 batch 上均有层样本；跳过的组合 |  |  |
| Target 捕图 batch 1/2/4 与图预热 |  |  |
| 01–08 `fit_state` ready，无 prefit / wrote fit file / need_prefit |  |  |
| Draft `ntpb_options` 与宽度候选 |  |  |

### 逐格结果

验收列填「通过」（包括 `check_wcpg_widths.py` 的 `passed=true`）；B 档填「作废：原因」，C 档填「C：失败项」，未跑的格填「未跑」。补跑格在本表末尾追加一行，轮次写 `NNr`。宽度占比写成 `W:百分比`。

| 段 | 轮次 | 负载 | 并发 | Decode tok/s | Output tok/s (wall) | 解码轮速率 | 接受量 | 平均树深 | 平均 K | 计入轮 | 宽度占比 | 探测轮占比 | 超集轮占比 | 换宽次数 | solve_failed | GSM8K 准确率 | 验收 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| q3 | 01 | GSM8K | 1 | 97.59 | 96.13 | 97.95 | 6.14 | 7.87 | 30.29 | 5998 | 8:93.2% | 0.7% | 6.2% | 0 | 0 | 0.9700 | 通过 |
| q3 | 02 | Alpaca | 1 | 68.86 | 68.52 | 69.01 | 3.50 | 5.60 | 30.36 | 17535 | 8:93.7% | 0.7% | 5.6% | 0 | 0 | — | 通过 |
| q3 | 03 | MT-bench | 1 | 70.73 | 70.40 | 70.89 | 3.66 | 5.61 | 29.41 | 15350 | 8:93.7% | 0.7% | 5.7% | 0 | 0 | — | 通过 |
| q3 | 04 | HumanEval | 1 | 80.58 | 80.18 | 80.74 | 4.54 | 6.44 | 31.50 | 18118 | 8:93.7% | 0.7% | 5.7% | 0 | 0 | — | 通过 |
| q3 | 05 | GSM8K | 4 | 63.46 | 244.61 | 256.94 | 20.01 | 7.91 | 15.48 | 1733 | 4:89.4% 8:0.1% | 0.6% | 9.8% | 0 | 0 | 0.9600 | 通过 |
| q3 | 06 | Alpaca | 4 | 47.48 | 186.24 | 189.48 | 10.82 | 5.40 | 13.41 | 5170 | 4:90.6% 8:1.2% | 0.7% | 7.6% | 0 | 0 | — | 通过 |
| q3 | 07 | MT-bench | 4 | 49.26 | 191.65 | 194.67 | 11.42 | 5.45 | 12.99 | 4582 | 4:91.4% 8:0.4% | 0.7% | 7.5% | 0 | 0 | — | 通过 |
| q3 | 08 | HumanEval | 4 | 54.20 | 210.87 | 214.45 | 14.20 | 6.41 | 14.97 | 5421 | 4:89.9% 8:2.3% | 0.7% | 7.2% | 0 | 0 | — | 通过 |
| q25 | 01 | GSM8K | 1 | 127.72 | 122.59 | 130.14 | 6.97 | 7.72 | 28.21 | 1845 | 8:92.4% | 0.7% | 6.9% | 0 | 0 | 0.8900 | 通过 |
| q25 | 02 | Alpaca | 1 | 88.65 | 87.82 | 90.62 | 3.83 | 5.09 | 29.66 | 4535 | 8:92.1% | 0.7% | 7.2% | 0 | 0 | — | 通过 |
| q25 | 03 | MT-bench | 1 | 97.56 | 96.73 | 98.84 | 4.36 | 5.49 | 27.53 | 5207 | 8:92.8% | 0.7% | 6.6% | 0 | 0 | — | 通过 |
| q25 | 04 | HumanEval | 1 | 133.05 | 131.36 | 134.59 | 7.02 | 7.76 | 28.88 | 4928 | 8:92.2% | 0.6% | 7.1% | 0 | 0 | — | 通过 |
| q25 | 05 | GSM8K | 4 | 79.84 | 291.12 | 336.93 | 22.92 | 8.26 | 16.03 | 443 | 4:82.2% 8:1.8% | 0.9% | 15.1% | 0 | 0 | 0.8800 | 通过 |
| q25 | 06 | Alpaca | 4 | 61.26 | 236.29 | 248.52 | 12.33 | 5.32 | 14.86 | 1228 | 4:84.9% 8:0.4% | 0.7% | 14.0% | 0 | 0 | — | 通过 |
| q25 | 07 | MT-bench | 4 | 67.52 | 253.64 | 262.90 | 13.92 | 5.78 | 14.98 | 1459 | 4:82.0% 8:4.7% | 0.5% | 12.8% | 0 | 0 | — | 通过 |
| q25 | 08 | HumanEval | 4 | 92.54 | 351.44 | 373.24 | 23.96 | 8.24 | 16.19 | 1321 | 4:84.2% 8:2.7% | 0.5% | 12.6% | 0 | 0 | — | 通过 |

### W-CPG 学习

每格按「轮型 × 建树宽度」各占一行，没有出现的组合不列。

| 段 | 轮次 | 轮型 | 建树宽度 | 轮数 | `w_cpg` 轮数 | `eligible` | 已提交 | 不学原因及次数（`w_cpg_eligibility`） | γ 首 | γ 末 | 样本首 | 样本末 |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|

| q3 | 01 | probe_w | 4 | 40 | 40 | 40 | 40 | — | 1.0000 | 0.9087 | 0 | 247 |
| q3 | 01 | ordinary | 8 | 5588 | 5588 | 5588 | 5588 | — | 0.9062 | 0.9135 | 238 | 39315 |
| q3 | 01 | superset | 16 | 370 | 370 | 370 | 370 | — | 0.9357 | 0.9206 | 55 | 2600 |
| q3 | 02 | probe_w | 4 | 116 | 116 | 116 | 116 | — | 1.0000 | 0.8179 | 0 | 549 |
| q3 | 02 | ordinary | 8 | 16439 | 16439 | 16358 | 16358 | seed_only:81 | 0.8398 | 0.8349 | 511 | 76590 |
| q3 | 02 | superset | 16 | 980 | 980 | 973 | 973 | seed_only:7 | 0.8343 | 0.8103 | 127 | 4685 |
| q3 | 03r | probe_w | 4 | 102 | 102 | 101 | 101 | seed_only:1 | 1.0000 | 0.8190 | 0 | 446 |
| q3 | 03r | ordinary | 8 | 14378 | 14378 | 14297 | 14297 | seed_only:81 | 0.7297 | 0.7815 | 844 | 67523 |
| q3 | 03r | superset | 16 | 870 | 870 | 867 | 867 | seed_only:3 | 0.7458 | 0.8213 | 203 | 4313 |
| q3 | 04 | probe_w | 4 | 119 | 119 | 119 | 119 | — | 1.0000 | 0.8492 | 0 | 603 |
| q3 | 04 | ordinary | 8 | 16975 | 16975 | 16960 | 16960 | seed_only:15 | 0.8599 | 0.8426 | 761 | 93684 |
| q3 | 04 | superset | 16 | 1024 | 1024 | 1023 | 1023 | seed_only:1 | 0.8583 | 0.8532 | 163 | 5757 |
| q3 | 05 | probe_w | 2 | 11 | 11 | 11 | 11 | — | 1.0000 | 0.9158 | 0 | 304 |
| q3 | 05 | ordinary | 4 | 1550 | 1550 | 1527 | 1527 | probe:20, tau:3 | 1.0000 | 0.9013 | 0 | 42636 |
| q3 | 05 | ordinary | 8 | 2 | 2 | 2 | 2 | — | 0.8978 | 0.9154 | 217 | 4289 |
| q3 | 05 | superset | 8 | 169 | 169 | 169 | 169 | — | 0.8978 | 0.9154 | 217 | 4289 |
| q3 | 05 | superset | 16 | 1 | 1 | 1 | 1 | — | 0.9238 | 0.9265 | 50 | 58 |
| q3 | 06 | probe_w | 2 | 36 | 36 | 36 | 36 | — | 1.0000 | 0.7969 | 0 | 576 |
| q3 | 06 | ordinary | 4 | 4682 | 4682 | 4679 | 4679 | seed_only:3 | 1.0000 | 0.8269 | 0 | 83132 |
| q3 | 06 | ordinary | 8 | 61 | 61 | 61 | 61 | seed_only:2 | 0.8418 | 0.8293 | 504 | 6662 |
| q3 | 06 | superset | 8 | 376 | 376 | 374 | 374 | seed_only:2 | 0.8418 | 0.8293 | 504 | 6662 |
| q3 | 06 | superset | 16 | 15 | 15 | 15 | 15 | — | 0.8139 | 0.8321 | 116 | 207 |
| q3 | 07 | probe_w | 2 | 32 | 32 | 32 | 32 | — | 1.0000 | 0.7816 | 0 | 478 |
| q3 | 07 | ordinary | 4 | 4187 | 4187 | 4148 | 4148 | probe:32, seed_only:1, tau:6 | 1.0000 | 0.7786 | 0 | 73762 |
| q3 | 07 | ordinary | 8 | 18 | 18 | 18 | 18 | — | 0.7610 | 0.8124 | 817 | 6066 |
| q3 | 07 | superset | 8 | 342 | 342 | 342 | 342 | — | 0.7610 | 0.8124 | 817 | 6066 |
| q3 | 07 | superset | 16 | 3 | 3 | 3 | 3 | — | 0.7928 | 0.7998 | 226 | 244 |
| q3 | 08 | probe_w | 2 | 37 | 37 | 37 | 37 | — | 1.0000 | 0.8309 | 0 | 714 |
| q3 | 08 | ordinary | 4 | 4871 | 4871 | 4842 | 4842 | probe:22, seed_only:1, tau:6 | 1.0000 | 0.8755 | 0 | 106071 |
| q3 | 08 | probe_w | 4 | 2 | 2 | 2 | 2 | probe:22, seed_only:1, tau:6 | 1.0000 | 0.8755 | 0 | 106071 |
| q3 | 08 | ordinary | 8 | 122 | 122 | 122 | 122 | seed_only:1 | 0.8336 | 0.8497 | 782 | 8200 |
| q3 | 08 | superset | 8 | 367 | 367 | 366 | 366 | seed_only:1 | 0.8336 | 0.8497 | 782 | 8200 |
| q3 | 08 | superset | 16 | 22 | 22 | 22 | 22 | — | 0.8364 | 0.8270 | 175 | 277 |
| q25 | 01 | probe_w | 4 | 12 | 12 | 12 | 12 | — | 1.0000 | 0.9110 | 0 | 75 |
| q25 | 01 | ordinary | 8 | 1705 | 1705 | 1703 | 1703 | seed_only:2 | 0.8722 | 0.9176 | 97 | 12152 |
| q25 | 01 | superset | 16 | 128 | 128 | 128 | 128 | — | 0.9265 | 0.9255 | 22 | 914 |
| q25 | 02 | probe_w | 4 | 30 | 30 | 29 | 29 | seed_only:1 | 1.0000 | 0.8012 | 0 | 107 |
| q25 | 02 | ordinary | 8 | 4177 | 4177 | 4138 | 4138 | seed_only:39 | 0.8495 | 0.8088 | 165 | 17731 |
| q25 | 02 | superset | 16 | 328 | 328 | 323 | 323 | seed_only:5 | 0.8288 | 0.7955 | 30 | 1478 |
| q25 | 03 | probe_w | 4 | 35 | 35 | 33 | 33 | seed_only:2 | 1.0000 | 0.8599 | 0 | 157 |
| q25 | 03 | ordinary | 8 | 4830 | 4830 | 4801 | 4801 | seed_only:29 | 0.6639 | 0.7463 | 468 | 22689 |
| q25 | 03 | superset | 16 | 342 | 342 | 339 | 339 | seed_only:3 | 0.7154 | 0.8208 | 119 | 1558 |
| q25 | 04 | probe_w | 4 | 32 | 32 | 32 | 32 | — | 1.0000 | 0.9356 | 0 | 207 |
| q25 | 04 | ordinary | 8 | 4545 | 4545 | 4537 | 4537 | seed_only:8 | 0.9104 | 0.9322 | 263 | 31607 |
| q25 | 04 | superset | 16 | 351 | 351 | 350 | 350 | seed_only:1 | 0.9518 | 0.9269 | 62 | 2392 |
| q25 | 05 | probe_w | 2 | 4 | 4 | 4 | 4 | — | 1.0000 | 0.8903 | 0 | 96 |
| q25 | 05 | ordinary | 4 | 364 | 364 | 361 | 361 | tau:3 | 1.0000 | 0.9203 | 0 | 10798 |
| q25 | 05 | ordinary | 8 | 8 | 8 | 8 | 8 | — | 0.8977 | 0.9212 | 78 | 1952 |
| q25 | 05 | superset | 8 | 65 | 65 | 65 | 65 | — | 0.8977 | 0.9212 | 78 | 1952 |
| q25 | 05 | superset | 16 | 2 | 2 | 2 | 2 | — | 0.9393 | 0.9535 | 17 | 33 |
| q25 | 06 | probe_w | 2 | 8 | 8 | 8 | 8 | — | 1.0000 | 0.8387 | 0 | 152 |
| q25 | 06 | ordinary | 4 | 1043 | 1043 | 1039 | 1039 | probe:1, tau:3 | 1.0000 | 0.7888 | 0 | 18154 |
| q25 | 06 | ordinary | 8 | 5 | 5 | 5 | 5 | — | 0.8523 | 0.8077 | 165 | 2956 |
| q25 | 06 | superset | 8 | 171 | 171 | 171 | 171 | — | 0.8523 | 0.8077 | 165 | 2956 |
| q25 | 06 | superset | 16 | 1 | 1 | 1 | 1 | — | 0.8255 | 0.8301 | 29 | 36 |
| q25 | 07 | probe_w | 2 | 8 | 8 | 8 | 8 | — | 1.0000 | 0.8810 | 0 | 144 |
| q25 | 07 | ordinary | 4 | 1196 | 1196 | 1173 | 1173 | probe:20, tau:3 | 1.0000 | 0.7448 | 0 | 23069 |
| q25 | 07 | ordinary | 8 | 68 | 68 | 67 | 67 | seed_only:1 | 0.6638 | 0.8095 | 434 | 3593 |
| q25 | 07 | superset | 8 | 170 | 170 | 170 | 170 | seed_only:1 | 0.6638 | 0.8095 | 434 | 3593 |
| q25 | 07 | superset | 16 | 17 | 17 | 17 | 17 | — | 0.7115 | 0.7407 | 120 | 185 |
| q25 | 08 | probe_w | 2 | 6 | 6 | 6 | 6 | — | 1.0000 | 0.8552 | 0 | 120 |
| q25 | 08 | ordinary | 4 | 1112 | 1112 | 1109 | 1109 | tau:3 | 1.0000 | 0.9307 | 0 | 32776 |
| q25 | 08 | ordinary | 8 | 36 | 36 | 36 | 36 | — | 0.9106 | 0.9249 | 263 | 4637 |
| q25 | 08 | superset | 8 | 158 | 158 | 158 | 158 | — | 0.9106 | 0.9249 | 263 | 4637 |
| q25 | 08 | superset | 16 | 9 | 9 | 9 | 9 | — | 0.9533 | 0.9477 | 70 | 128 |

### 换宽事件

| 段 | 轮次 | rpc_seq | 批档 | 旧宽度 | 新宽度 | 新宽度首条 ordinary 轮的 γ_W | 该宽度当时样本数 | 样本来源（probe_w / superset / ordinary） |
|---|---|---:|---|---:|---:|---:|---:|---|

|  |  |  |  |  |  |  |  |  |

### 出错与补跑记录

档位填 A、B 或 C。处理填停场、停段、作废并继续、保留并标注，以及是否重启了 Target。

| 段 | 轮次 | 档位 | 现象 | 日志位置 | 处理 | 补跑格 | 补跑结果 |
|---|---|---|---|---|---|---|---|

| q3 | 03 | B | 作废：trial 03: client fallback | `raw/q3/03/` | 作废并继续 | 03r | 通过 |

回填表用到的 C 档格及失败项：

### 论文回填：表 1、表 2 的完整 ClearTree 列

12-05-b 列是论文现有的值。相对变化是本场除以 12-05-b 减 1，只报不判。

| 模型（Draft/Target） | 负载 | 表 1 并发 1（Decode tok/s） | 12-05-b | 相对变化 | 表 2 并发 4（Output tok/s (wall)） | 12-05-b | 相对变化 |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B/32B | MT-Bench | 70.73 | 68.90 | +2.7% | 191.65 | 186.11 | +3.0% |
| Qwen3-0.6B/32B | Alpaca | 68.86 | 66.36 | +3.8% | 186.24 | 179.60 | +3.7% |
| Qwen3-0.6B/32B | GSM8K | 97.59 | 95.47 | +2.2% | 244.61 | 237.39 | +3.0% |
| Qwen3-0.6B/32B | HumanEval | 80.58 | 78.88 | +2.2% | 210.87 | 202.10 | +4.3% |
| Qwen2.5-0.5B/14B | MT-Bench | 97.56 | 94.52 | +3.2% | 253.64 | 242.65 | +4.5% |
| Qwen2.5-0.5B/14B | Alpaca | 88.65 | 88.04 | +0.7% | 236.29 | 225.28 | +4.9% |
| Qwen2.5-0.5B/14B | GSM8K | 127.72 | 124.11 | +2.9% | 291.12 | 280.43 | +3.8% |
| Qwen2.5-0.5B/14B | HumanEval | 133.05 | 130.54 | +1.9% | 351.44 | 334.71 | +5.0% |

### 结论

- Qwen3-0.6B/32B：MT-Bench 并发 1 70.73，并发 4 191.65；Alpaca 并发 1 68.86，并发 4 186.24；GSM8K 并发 1 97.59，并发 4 244.61；HumanEval 并发 1 80.58，并发 4 210.87
- Qwen2.5-0.5B/14B：MT-Bench 并发 1 97.56，并发 4 253.64；Alpaca 并发 1 88.65，并发 4 236.29；GSM8K 并发 1 127.72，并发 4 291.12；HumanEval 并发 1 133.05，并发 4 351.44
- 在线选宽下的 W-CPG（两段）：逐格 γ 与换宽见上面两张表。
- 未跑或停下的格及原因：无
