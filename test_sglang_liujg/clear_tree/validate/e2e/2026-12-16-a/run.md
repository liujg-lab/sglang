# ClearTree W-CPG 重跑：表 14 CUDA Target（Qwen3-0.6B/14B）

## 事先

- 要回答的问题：论文主方法改为 W-CPG 以后，CUDA Target 上 Qwen3-0.6B/14B 完整 ClearTree 在四个文本集上的并发 1 解码速率和并发 4 端到端输出吞吐，以及相对自回归的平台内加速比。
- 本场不覆盖：
  - 自回归不重跑，沿用 `2026-12-07-a` 的 01–08。加速比是本场 ClearTree 除以 12-07-a 自回归，两者不在同一场，表注写明。
  - 不和 NPU 数字比较，不测固定 ClearTree，不做深度或预算扫描，不测 RPD。
- 前提：`2026-12-14-f` 已复核。14-f 有两格是 C 档：
  - 19（O，RSTeller 并发 4）：只有批大小 3 的 θ 比值超出 0.5–2，W-CPG 检查没有失败项。
  - 44（M，Alpaca 并发 4）：`check_wcpg_widths.py` 报正式请求在 Draft 日志里只盖到 99/100，判断是验收误报。
    - 原因：Draft 只在收到 STEP 时记一轮，Target 在验证之后只给没结束的请求发 STEP。并发 4 时，中途加入、第一次验证就结束的请求没有 Draft 轮次。
    - 依据：`2026-12-05-b` 的 08（同模型、同数据、同并发）也是 99/100，缺的是 Alpaca 第 81 条，共 2 个 token，只验证 1 次。14-f 的原始日志还没有核对。
    - 开跑前确认：用本场 `tools/check_wcpg_widths.py` 重查 14-f 的 44。这份脚本从 `2026-12-16-c/tools/` 复制，与 `2026-12-15-b` 相同，带 `uncovered_short`。应当 `passed=true`，`uncovered_short` 里只有一条。不是这样就先查清，不开跑。重查的输出放本场 `raw/sync/`，不改 14-f 的文件。
  - 本场也跑 Alpaca（02、06），可能出现同样的短请求。新版脚本把它列进 `uncovered_short`，不再判为 C 档；缺的请求验证过 2 次以上，仍按 C 档记。
- 代码与脚本：
  - 本场冻结当前 HEAD `ec6df0e0ec`。`python/sglang/srt/speculative/clear_tree_remote` 相对 `e05ade697a`（`2026-12-14-f`）没有差异，表注写明包与 14-f 相同、仓库 HEAD 是后来的测试记录提交。ClearTree 包按这份工作区字节同步到 Draft 机和 162 上 Target 用的代码目录，预检记下两边的 sha256，不一致按 A 档全场停。`meta.json` 的 `commit` 等于 `git rev-parse HEAD`。
  - CUDA 两端的 `server.sh`、`parse_argv.py`（按 `--device` 判断 `on_npu`，本场两端都按 CUDA 检查 page 1）和客户端照搬 `2026-12-08-b/tools/`。放行、清理和逐格验收的写法照 `2026-12-14-f/tools/` 补上。`check_wcpg_widths.py` 从 `2026-12-16-c/tools/` 复制，与 `2026-12-15-b` 同一份。14-f 里的是旧版，会误报请求覆盖。只从本场 `tools/` 执行，不拼接其他场次的客户端输出。NPU 用的技能脚本把 Target 固定成 NPU、要求 page 128，不用于本场放行。
  - 不改论文稿，不改 ClearTree 实现，不创建 commit。
- 部署（同 `2026-12-08-b`）：
  - Draft：本机空闲的 RTX 3090 卡 0，`/home_18T/liujg/Hugging_Face/Qwen/Qwen3/Qwen3-0.6B`，TP 1、`triton`、page 1、静态内存 0.6，HTTP `127.0.0.1:30001`，容量 64。
  - Target：162 上两块空闲的 RTX 3090，`/home_16T/liujg/Hugging_Face/Qwen/Qwen3/Qwen3-14B`（bf16），`--tp 2`，`CUDA_VISIBLE_DEVICES=0,1`，`--mem-fraction-static 0.8`，`--attention-backend triton`，`--page-size 1`，HTTP `127.0.0.1:30000`，容量 65，`--speculative-verify-mode greedy`。
  - 两端共同参数：`--max-running-requests 4`，`--cuda-graph-bs 1 2 4`，`--clear-tree-width 8`，`--clear-tree-tau 0.5`。深度、steps、宽度和 K 候选、容量用默认：深度 10，候选 2 4 8 16 32 64。
  - RPC：地址由启动环境传入 Draft 主机的局域网地址，端口用空闲的 TCP `30029`。`127.0.0.1` 会变成 IPC，所以不用它。不新建、不杀掉任何 `ssh -N`。
- 开关：
  - 两端都打开账本、KV reuse、bonus（`SGLANG_CLEAR_BONUS_PREDICTION=1`），接受比半衰期 1000。只有 Draft 打开 lookahead。
  - Draft 设 `SGLANG_CLEAR_W_CPG=1`，在线停层、选 K 和选宽，不设 `FREEZE_W`。
  - 不设 `SGLANG_CLEAR_TARGET_BACKEND`，不设 NPU 图预热（`SGLANG_NPU_TREE_GRAPH_*`）。
  - Target 的 01–08 设 `SGLANG_CLEAR_AUTO_PREFIT=0`。
  - 两端都不设：`FREEZE_W`、`INIT_W`、`GROUP_SELECT`、`PRICE_SCALE`、`FIXED_DEPTH`、`LOCK_K`、`STOP_PRESET_K`、`DRAFT_PHASE_TIMING`、`WPAIR_RULE`、`WPAIR_METRIC`、`SMART`、`SGLANG_CLEAR_GAIN_RATIO`、`SGLANG_CLEAR_W_PGC`、`SGLANG_CLEAR_TOP1_EMA_P_INIT`、`SGLANG_CLEAR_TOP1_EMA_TRACE_ROUNDS`、`SGLANG_CLEAR_W_CPG_TRACE_ROUNDS`、`SGLANG_FORK_*`。
  - 放行开关行：`frozen=False init=flat stop=joint group=whole_batch rho=1.0 depth=online`。
- 拟合文件：本场在本提交上重新做一次贪心预拟合（00），01–08 都用这一份。`2026-12-07-a`、`2026-12-08-b` 的拟合只作参照，不装入。
  - 00 之前：把 Draft 包目录和 162 上 Target 包目录里已有的 `clear_tree_fit*.json` 和 `.tmp` 挪到本场 `raw/sync/prior-fits/`，记下 sha256，不删除；缺文件记 `ABSENT`。挪走后包目录里不能再有拟合文件。
  - 00 两端都不设 `SGLANG_CLEAR_AUTO_PREFIT`，也不设 `W_CPG`；其余部署与开关同上。Draft HTTP 200 之后才启动 Target。不发正式请求。
  - 00 放行：
    - Draft 对拟合路径打过 `no fit file`；
    - Target 一行 `prefit driver finished state=ready`；
    - Draft 只写一次 `clear_tree_fit.json`；
    - Draft 打出 `hold axis=mean_prefix`，图档含 1、2、4；出现 `largest_prefix` 按 A 档全场停；
    - W=2、4、8、16、32、64 在预拟合要求的每个（宽度, batch）上都有层样本，缺一档按 A 档全场停；因未捕图而跳过的组合单列，不算缺；
    - 写完后记下 sha256、指纹、`widths`（必须是 `[2, 4, 8, 16, 32, 64]`）、`ks`（必须是 `[2, 4, 8, 16, 32, 64]`）、`max_depth`（必须是 10），然后停掉这对进程。
  - 01–08：Target 重新启动一次并设 `SGLANG_CLEAR_AUTO_PREFIT=0`，Draft 装入 00 写下的文件。放行要看到参与 rank 的 `fit_state` 为 ready，且没有 `prefit started`、`wrote fit file`、`need_prefit`；Draft 每次启动都打出 `hold axis=mean_prefix` 且图档含 1、2、4。拟合 sha256 全程与 00 写完时相同。指纹或头对不上按 A 档全场停，不改走预拟合。
  - 场末把拟合复制到 `raw/00/clear_tree_fit.json` 并记 sha256，再挪出包目录。
- 01–08 的 Target 只启动一次，每格只重启 Draft，所以每格的 W-CPG 状态和在线选宽都从空开始。原场 `2026-12-08-b` 八格一次拉起、不重启。
- 捕图：两端 `Capturing: bs=` 含 1、2、4，Target 的 TP0、TP1 都在日志里。Draft 的 `bs=4` 可以没有 ntpb 65，那是容量不足，单独记录；容量不够而没出现的其他形状也单独记。记下 Draft 的 `ntpb_options` 和启动日志里的宽度候选（应为 `[2, 4, 8, 16, 32, 64]`）。
- 客户端：
  - 在 162 的 `liujg_sglang` 容器里发往 `127.0.0.1:30000`。温度 0，`max-new-tokens` 1024，速率 `inf`，超时 600 秒，`--max-items 100`（MT-bench 文件只有 80 条，测完全部，不补样本），`--flush-cache`。文本集不加 `--skip-metrics`。GSM8K 准确率留在 CSV，不作为通过条件。
  - 文本身份沿用 `2026-12-07-a` / `2026-12-08-b` 的五份 sha256。162 上文本根目录是 `/home_16T/liujg/alpaca_and_MT_bench_and_humaneval`，GSM8K 根目录是 `/home_16T/liujg/grade-school-math-master`。哈希对不上按 A 档全场停。
  - 每格客户端先预热第一条，然后发 `POST /flush_cache?timeout=30`，等到空闲再清。预热和 flush 不计入正式 wall。flush 要看到 TP0 和 TP1 的 `Cache flushed successfully`，以及一次 HTTP 200。
- 正式轮的筛选：只计 `rids` 全部属于该格客户端 `response_meta_info.id`、未排除、且 `prefit` 不为真的 `d_round`。混有预热请求的轮整轮丢弃。`w_kind` 允许 `ordinary`、`probe_w`、`superset`，`w` 取 2–64 中的任一档，允许 `d_wpair`。
- 每格验收：
  - 所有请求成功。没有 `spec_shape_mismatch`、NCCL 或 CUDA 非法访问、`current_seed`。`exclude_reason` 不含 `target_fallback`。`hold_invalid` 为 0。开关行与上文一致。Draft rank 0 正式轮的 `opt_bonus_forwards` 合计大于 0。
  - 就绪行：Draft 就绪时恰好一行 `[CLEAR] width-wise child-scored paired gain (winning K)`。还没出现时继续等，出现第二行按 B 档处理。没有 W-PGC 的就绪行，也没有 `top1 EMA p_init`。
  - 逐轮检查：
    - `policy_estimator` 为 `w_cpg` 或 `mixed` 的轮，`gain_ratio` 为 null。
    - 未排除的正式轮都带 `w_cpg_eligibility`。`eligible` 的轮必须 `w_cpg_committed=true`；其余状态的轮不提交，也不带 `w_cpg` 体。凡是提交了的轮，状态都是 `eligible`。
    - `w_cpg.width` 等于该轮实际建树宽度 `w`，对 `ordinary`、`probe_w`、`superset` 三种轮型都成立。
    - 决策 γ_W（`observations` 第 7 列）都等于该轮 `before` 的 γ_W，且在 (0, 1] 内。`after` 的样本数等于 `before` 的样本数加观测行数。
    - 同一宽度上一个已提交轮的 `after` 逐项等于下一个已提交轮的 `before`；每个宽度第一个已提交轮的 `before` 是 `[1, 0, 0, 0]`。
    - 不带 `pairs`。`solve_failed` 只允许为 true，此时 `after` 的 γ_W 等于 `before` 的 γ_W，次数写入结果。`d_wpair` 行不带 `w_cpg` 体。
  - 逐宽度验收：每格采集后运行
    ```
    python3 -I -B tools/check_wcpg_widths.py --draft-log raw/NN/<Draft 日志> --client raw/NN/<正式客户端 JSONL>
    ```
    输出存为 `raw/NN/check_wcpg_widths.json`，`passed` 必须为 true。`uncovered_short` 列出只验证过 1 次、没有 Draft 轮次的请求，不算失败，条数写进结果。Draft 日志用本格完整的那一份，从冷启动开始、含预热。`eligible_widths` 只要求是 `[2, 4, 8, 16, 32, 64]` 的子集。
  - 日志存放：本机根分区小，Draft 日志直接写到 `/home_18T` 下的本场临时目录，`raw/NN/` 里放指向它的链接和 sha256（`2026-12-08-b` 曾因根分区写满而这样处理）。
- 出错处理：分三档。每次出错都记进结果的「出错与补跑记录」，保留现场日志，不删除也不覆盖。
  - A 档，全场停，不开新格，也不补跑：
    - 两端包 sha256 不一致，或文本 sha256 对不上；
    - 00 预拟合不放行，包括缺宽度、拟合头不符、`largest_prefix`；
    - 拟合文件的 sha256 或指纹在中途变了，或某格放行时看到 prefit 相关行；
    - Target 重启后 10 分钟内仍不就绪；或者全场 Target 已经重启过 2 次，又挂了第 3 次；
    - RPC 端口 30029 连续 10 分钟连不上；
    - 连续 3 格都是 B 档，补跑格也算在内。
  - B 档，本格作废，接着跑下一格：Draft 启动失败、就绪超时、中途崩溃，或就绪行重复、缺失；开关行、`hold axis` 或宽度候选不符；客户端报错、超时、返回条数不足，或 flush 放行不满足；出现 `spec_shape_mismatch`、NCCL 或 CUDA 非法访问、`current_seed`，或 `exclude_reason` 含 `target_fallback`，或 `hold_invalid` 不为 0；`opt_bonus_forwards` 合计为 0。
    1. 停掉本格的 Draft 和客户端（只停本场启动的进程），确认本机卡 0 空闲。
    2. 在逐格结果里填「作废：原因」，进入下一格。
    3. 如果 Target 也挂了，用同一份拟合、`AUTO_PREFIT=0` 重启 Target，核对拟合 sha256 后继续，并在后续格的验收列注明「Target 第 n 次启动」。
  - C 档，数据保留，标为验收不通过，接着跑：W-CPG 逐轮检查或 `check_wcpg_widths.py` 不通过；换宽事件的记录对不上。本格照常算全部指标，验收列写「C：失败项」，回填表照填，表下列出用到的 C 档格，是否采用待复核。
- 补跑：B 档作废的格在 08 跑完后按编号补跑一次，编号写成 `NNr`，配置与原格相同，Draft 照常冷启动。补跑也作废时原格填「未跑」，不再补第二次。C 档格不补跑。
- 指标：
  - 主指标：并发 1 用客户端 CSV 的 Decode tok/s，并发 4 用 Output tok/s (wall)。
  - 加速比：本场主指标除以 `2026-12-07-a` 同一格的自回归主指标，按记录值计算。
  - 另报：解码轮速率（正式轮 `price_tokens` 之和除以 `price_ms` 之和）、接受量、平均树深、平均 K、各服务宽度的轮数占比、探测轮与超集轮占比、换宽次数、各宽度首末已提交轮的 γ_W 和样本数、`hold_invalid`、GSM8K 准确率。
  - 相对旧值：本场主指标除以 `2026-12-08-b` 同一格减 1，只报不判；差值里同时含 W-CPG、`74f05ed84` 以来的代码改动和每格重启 Draft。
- 估计耗时约 2.5–3 小时（按 12-08-b 的客户端 wall 推算，不是实测）：
  - 00 预拟合和两次 Target 启动约 40 分钟。
  - 客户端约 91 分钟：并发 1 约 64 分钟，并发 4 约 27 分钟。
  - 八次 Draft 重启约 20 分钟。
  - 补跑不计入估计。
- 与原场的差别：
  - 停层收益改为 W-CPG；运行时仓库 HEAD 是 `ec6df0e0ec`。ClearTree 包与 `e05ade697a` 相同，CUDA 驻留模型用这份实现，与 12-08-b 的 `74f05ed84` 不同，差别写进表注。
  - 每格都重启 Draft，原场八格一次拉起。
  - 自回归沿用 `2026-12-07-a`，加速比跨场计算。
  - 写表时在表注里注明。
- 只停本场 session。清理后 30000、30001、30029 释放，本机卡 0 与 162 两张卡空闲，本机原有隧道身份未变，162 上没有新增 `ssh -N`，两边包目录里没有 `clear_tree_fit*.json`。

| 轮次 | 负载 | 并发 | 条件 | 条数 | 预算 |
|---|---|---:|---|---:|---:|
| 00 | 预拟合 | — | 预拟合 | 0 | — |
| 01 | MT-bench | 1 | 完整 ClearTree | 80 | 1024 |
| 02 | Alpaca | 1 | 完整 ClearTree | 100 | 1024 |
| 03 | GSM8K | 1 | 完整 ClearTree | 100 | 1024 |
| 04 | HumanEval | 1 | 完整 ClearTree | 100 | 1024 |
| 05 | MT-bench | 4 | 完整 ClearTree | 80 | 1024 |
| 06 | Alpaca | 4 | 完整 ClearTree | 100 | 1024 |
| 07 | GSM8K | 4 | 完整 ClearTree | 100 | 1024 |
| 08 | HumanEval | 4 | 完整 ClearTree | 100 | 1024 |

## 结果

### 开跑前检查

| 项 | 结果 | 说明 |
|---|---|---|
| `2026-12-14-f` 复核通过；新版脚本重查 44 的 `passed` 和 `uncovered_short` | passed=True uncovered_short=1 |  |
| Draft 与 162 Target 的 ClearTree 包 sha256 一致（HEAD `ec6df0e0ec`，包与 `e05ade697a` 相同） | 一致 |  |
| `tools/check_wcpg_widths.py` 与 `2026-12-16-c/tools/` 的 sha256 一致 | 一致 |  |
| 文本五份 sha256 同 12-07-a | 一致 |  |
| 挪走的旧拟合（sha256 或 `ABSENT`） | ABSENT  clear_tree_fit.json |  |
| 00 预拟合：`no fit file`、`prefit driver finished state=ready`、Draft 只写一次拟合 | 通过 |  |
| 00 拟合头：`widths`、`ks`、`max_depth`、指纹 | 86bbf641 |  |
| 00 拟合 sha256（之后每格前后不变） | b7ded0d3aec7b706a9b6c16e028c8351a1e216163324cdd7ebb0c2c90f101e55 |  |
| W=2/4/8/16/32/64 在要求的 batch 上均有层样本；跳过的组合 | 无跳过 | 要求层 18 个，拟合层 18 个 |
| `hold axis=mean_prefix`，图档含 1、2、4 | mean_prefix |  |
| 两端捕图 batch 1/2/4；Draft bs=4 缺 ntpb 65 等容量不足的形状 | Target 预拟合和正式启动都捕了 batch 1、2、4，bs=4 含 ntpb 65。Draft 的 bs=1、2 含 ntpb 65，bs=4 没有 |  |
| `fit_state` ready，无 prefit / wrote fit file / need_prefit | ready |  |
| Draft `ntpb_options` 与宽度候选 | `ntpb_options=[65, 64, 33, 32, 17, 16, 9, 8, 5, 4, 3, 2, 1]`，宽度候选 `[2, 4, 8, 16, 32, 64]` |  |

### 逐格结果

验收列填「通过」（包括 `check_wcpg_widths.py` 的 `passed=true`）；B 档填「作废：原因」，C 档填「C：失败项」，未跑的格填「未跑」。补跑格在本表末尾追加一行，轮次写 `NNr`。宽度占比写成 `W:百分比`。

| 轮次 | 负载 | 并发 | 成功 | Decode tok/s | Output tok/s (wall) | 解码轮速率 | 接受量 | 平均树深 | 平均 K | 计入轮 | 宽度占比 | 探测轮占比 | 超集轮占比 | 换宽次数 | solve_failed | `hold_invalid` | GSM8K 准确率 | 验收 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| 01 | MT-bench | 1 | 80 | 75.880 | 75.230 | 76.022 | 3.411 | 4.887 | 15.839 | 15882 | 8:94% | 0.6% | 5.6% | 0 | 0 | 0 | — | 通过 |
| 02 | Alpaca | 1 | 100 | 72.190 | 71.570 | 72.309 | 3.166 | 4.796 | 16.234 | 17715 | 8:94% | 0.7% | 5.7% | 0 | 0 | 0 | — | 通过 |
| 03 | GSM8K | 1 | 100 | 93.070 | 91.450 | 93.378 | 5.153 | 6.593 | 16.203 | 8380 | 8:94% | 0.7% | 5.8% | 0 | 0 | 0 | 0.8900 | 通过 |
| 04 | HumanEval | 1 | 100 | 88.570 | 87.800 | 88.768 | 4.524 | 5.734 | 17.885 | 18243 | 8:94% | 0.7% | 5.6% | 0 | 0 | 0 | — | 通过 |
| 05 | MT-bench | 4 | 80 | 47.220 | 183.200 | 186.848 | 9.491 | 4.348 | 6.440 | 5150 | 4:91% 8:1% | 0.7% | 7.1% | 0 | 0 | 0 | — | 通过 |
| 06 | Alpaca | 4 | 100 | 45.830 | 179.780 | 183.754 | 8.839 | 4.137 | 6.225 | 5770 | 4:92% 8:0% | 0.7% | 7.1% | 0 | 0 | 0 | — | 通过 |
| 07 | GSM8K | 4 | 100 | 54.670 | 211.270 | 219.835 | 14.337 | 5.843 | 7.091 | 2652 | 4:91% 8:1% | 0.8% | 7.7% | 0 | 0 | 0 | 0.9000 | 通过 |
| 08 | HumanEval | 4 | 100 | 52.930 | 207.200 | 211.980 | 12.835 | 5.242 | 7.404 | 5872 | 4:91% 8:1% | 0.7% | 6.9% | 0 | 0 | 0 | — | 通过 |

八格 `uncovered_short` 都是 0。

### 论文回填：表 14

自回归沿用 `2026-12-07-a`。12-08-b 列是论文现有的「完整 ClearTree（CUDA 驻留模型）」值。

| 负载 | 并发 | 自回归 | 完整 ClearTree | 加速比 | 12-08-b | 相对 12-08-b |
|---|---:|---:|---:|---:|---:|---:|
| MT-Bench | 1 | 32.015 | 75.880 | 2.370 | 73.477 | +3.3% |
| Alpaca | 1 | 32.054 | 72.190 | 2.252 | 70.724 | +2.1% |
| GSM8K | 1 | 31.992 | 93.070 | 2.909 | 90.573 | +2.8% |
| HumanEval | 1 | 32.114 | 88.570 | 2.758 | 85.030 | +4.2% |
| MT-Bench | 4 | 120.171 | 183.200 | 1.524 | 175.354 | +4.5% |
| Alpaca | 4 | 124.087 | 179.780 | 1.449 | 172.726 | +4.1% |
| GSM8K | 4 | 115.570 | 211.270 | 1.828 | 203.840 | +3.6% |
| HumanEval | 4 | 118.933 | 207.200 | 1.742 | 203.523 | +1.8% |

### W-CPG 学习

每格按「轮型 × 建树宽度」各占一行，没有出现的组合不列。

| 轮次 | 轮型 | 建树宽度 | 轮数 | `w_cpg` 轮数 | `eligible` | 已提交 | 不学原因及次数（`w_cpg_eligibility`） | γ 首 | γ 末 | 样本首 | 样本末 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 01 | probe_w | 4 | 102 | 98 | 98 | 98 | {'seed_only': 4} | 1.000 | 0.808 | 0 | 332 |
| 01 | ordinary | 8 | 14886 | 14648 | 14648 | 14648 | {'seed_only': 238} | 1.000 | 0.752 | 0 | 59206 |
| 01 | superset | 16 | 894 | 878 | 878 | 878 | {'seed_only': 16} | 1.000 | 0.808 | 0 | 3443 |
| 02 | probe_w | 4 | 117 | 117 | 117 | 117 |  | 1.000 | 0.810 | 0 | 450 |
| 02 | ordinary | 8 | 16593 | 16331 | 16331 | 16331 | {'seed_only': 262} | 1.000 | 0.834 | 0 | 63780 |
| 02 | superset | 16 | 1005 | 986 | 986 | 986 | {'seed_only': 19} | 1.000 | 0.820 | 0 | 3928 |
| 03 | probe_w | 4 | 56 | 56 | 56 | 56 |  | 1.000 | 0.920 | 0 | 335 |
| 03 | ordinary | 8 | 7840 | 7831 | 7831 | 7831 | {'seed_only': 9} | 1.000 | 0.904 | 0 | 44720 |
| 03 | superset | 16 | 484 | 484 | 484 | 484 |  | 1.000 | 0.911 | 0 | 2713 |
| 04 | probe_w | 4 | 121 | 121 | 121 | 121 |  | 1.000 | 0.871 | 0 | 572 |
| 04 | ordinary | 8 | 17095 | 17053 | 17053 | 17053 | {'seed_only': 42} | 1.000 | 0.865 | 0 | 82254 |
| 04 | superset | 16 | 1027 | 1022 | 1022 | 1022 | {'seed_only': 5} | 1.000 | 0.861 | 0 | 4927 |
| 05 | probe_w | 2 | 36 | 36 | 36 | 36 |  | 1.000 | 0.789 | 0 | 440 |
| 05 | ordinary | 4 | 4680 | 4668 | 4668 | 4668 | {'seed_only': 12} | 1.000 | 0.727 | 0 | 64215 |
| 05 | ordinary | 8 | 68 | 59 | 59 | 59 | {'seed_only': 10} | 1.000 | 0.792 | 0 | 4914 |
| 05 | superset | 8 | 358 | 357 | 357 | 357 | {'seed_only': 10} | 1.000 | 0.792 | 0 | 4914 |
| 05 | superset | 16 | 8 | 8 | 8 | 8 |  | 1.000 | 0.744 | 0 | 178 |
| 06 | probe_w | 2 | 39 | 39 | 39 | 39 |  | 1.000 | 0.813 | 0 | 509 |
| 06 | ordinary | 4 | 5311 | 5305 | 5305 | 5305 | {'seed_only': 6} | 1.000 | 0.831 | 0 | 68677 |
| 06 | ordinary | 8 | 13 | 13 | 13 | 13 | {'seed_only': 3} | 1.000 | 0.797 | 0 | 4421 |
| 06 | superset | 8 | 404 | 401 | 401 | 401 | {'seed_only': 3} | 1.000 | 0.797 | 0 | 4421 |
| 06 | superset | 16 | 3 | 3 | 3 | 3 |  | 1.000 | 0.881 | 0 | 106 |
| 07 | probe_w | 2 | 20 | 20 | 20 | 20 |  | 1.000 | 0.877 | 0 | 332 |
| 07 | ordinary | 4 | 2409 | 2408 | 2408 | 2408 | {'seed_only': 1} | 1.000 | 0.874 | 0 | 49342 |
| 07 | ordinary | 8 | 20 | 20 | 20 | 20 | {'seed_only': 1} | 1.000 | 0.907 | 0 | 3664 |
| 07 | superset | 8 | 198 | 197 | 197 | 197 | {'seed_only': 1} | 1.000 | 0.907 | 0 | 3664 |
| 07 | superset | 16 | 5 | 5 | 5 | 5 |  | 1.000 | 0.913 | 0 | 74 |
| 08 | probe_w | 2 | 39 | 39 | 39 | 39 |  | 1.000 | 0.837 | 0 | 623 |
| 08 | ordinary | 4 | 5364 | 5364 | 5364 | 5364 |  | 1.000 | 0.861 | 0 | 93961 |
| 08 | ordinary | 8 | 64 | 64 | 64 | 64 |  | 1.000 | 0.851 | 0 | 6589 |
| 08 | superset | 8 | 391 | 391 | 391 | 391 |  | 1.000 | 0.851 | 0 | 6589 |
| 08 | superset | 16 | 14 | 14 | 14 | 14 |  | 1.000 | 0.854 | 0 | 230 |

### 换宽事件

| 轮次 | rpc_seq | 批档 | 旧宽度 | 新宽度 | 新宽度首条 ordinary 轮的 γ_W | 该宽度当时样本数 | 样本来源（probe_w / superset / ordinary） |
|---|---:|---|---:|---:|---:|---:|---|

八格都没有换宽。

### 出错与补跑记录

档位填 A、B 或 C。处理填停场、作废并继续、保留并标注，以及是否重启了 Target。

| 轮次 | 档位 | 现象 | 日志位置 | 处理 | 补跑格 | 补跑结果 |
|---|---|---|---|---|---|---|

没有 A/B/C 档，也没有补跑。

回填表用到的 C 档格及失败项： 无

### 结论

- 并发 1 加速比：2.252–2.909
- 并发 4 加速比：1.449–1.828
- 与 12-08-b 相比：+1.8% 到 +4.5%
- 在线选宽下的 W-CPG（CUDA Target）：并发 1 停在宽度 8，并发 4 停在宽度 4，八格都没有换宽。
- 未跑或停下的格及原因：无
