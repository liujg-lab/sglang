# ClearTree 价格缩放补测：并发 4，整批同进同停

## 事先

- 要回答的问题：并发 4、默认的整批同进同停下，决策价格取实测速率（$\rho=1$）是否已经接近各缩放系数中的最优。
- 为什么要测：
  - 论文的默认停层方式是整批同进同停，但表 5 和图 8(b) 的并发 4 数据（`2026-12-14-f` 的 11、12、15、20 和 29–36）用的是批内选组。
  - 查过全部场次：$\rho\neq1$ 的运行只在 `2026-12-02-a`、`2026-12-02-b`、`2026-12-05-c` 和 `2026-12-14-f` 里有，并发 4 的全部是批内选组。整批同进同停在并发 4 下只有 $\rho=1$ 的数据。
  - 并发 1 不用补：批大小恒为 1 时两种停层方式相同，`2026-12-14-f` 的 21–28 已经覆盖。
- 开跑前的预期，只作参考，不进入判定：批内选组下，$\rho=0.5$、0.75、1.5、2 相对 $\rho=1$ 为 −3.2%、−1.4%、−0.1%、−5.7%。`2026-12-14-f` 里两种停层方式在 $\rho=1$ 时只差 0.3%，所以本场的形状应当相近。
- 本场不覆盖：并发 1、批内选组、固定 $(D,K)$、在线选宽、RPD、时延代理，以及 RSTeller 以外的负载。
- 代码与脚本：
  - `python/` 必须与 `2026-12-14-f` 的 `e05ade697a` 相同，git tree 是 `4da8131b5e1d31142999144e16086df1d7e14ae8`。写这份计划时 HEAD 是 `62a053f47f`。调整事先时 HEAD 是 `e5cda9f69`，`git rev-parse HEAD:python` 仍是这个 tree，`python/` 工作区干净。冻结时把当时的 HEAD 写进 `meta.json` 的 `commit`，再查一次这个 tree。代码门禁是这份 tree，对不上按 A 档全场停，先查清改了什么。
  - Draft 代码在本仓库 `/home/liujg/workspace/sglang`，容器挂载该仓库。Target 代码在 NPU 容器 `/mnt/user/liujg/sglang`。只同步 ClearTree 包，按工作区字节同步到 Draft 机和 NPU 容器，预检记下两边的 sha256，不一致按 A 档全场停。
  - 脚本以 `2026-12-16-c/tools/` 为底，它已经支持 RSTeller、复用拟合和价格缩放（`CT_PRICE_SCALE`）。只从本场 `tools/` 执行，不拼接其他场次的客户端输出。
  - 复制后必须改的地方：
    - `execute.py` 与 `seal.py` 的 `SPILL` 都是 `/home_18T/liujg/tmp/ct-2026-12-17-c`。`supervisor_base.py` 的 `RUN_ID` 是 `2026-12-17-c`。
    - `data_identity.py` 和 `staging_reuse.py` 的 `data_check` 只保留 RSTeller 这一键，行数门槛是至少 100。产物目录是 `raw/01` 到 `raw/10`，不沿用 `raw/vl/NN`。
    - `meta.json`：轮次表换成本场的 01–10，全部是 `group=online`、`config=Oρ`、并发 4、RSTeller 100 条，`rho` 按下面的轮次表填。只留 `vl` 一段，拟合来源填 `2026-12-14-f` 的文件。
    - `run-client.sh`：轮次白名单换成 01–10，都是 `rsteller:4:100`。
    - 两端都以 `group=online`、`mode=reuse` 启动，RPC 是 `localhost:30019`。
    - `execute.py`：去掉 SMART 的预拟合和换拟合，直接装入复用的拟合。`official` 先跑完 01–10，再对 B 档格各补跑一次。
    - `trial_accept.py`：加上下面「整批同进同停的直接检查」。不相等时抛 B 档 `CellFault`，不放进 C 档的 `reasons`。θ 比值只记录，不判。`2026-12-14-f` 的 19 就是因为批大小为 3 的轮次只有 1 个，比值到了 2.9。
    - 汇总脚本按本场的表重写。
  - `tools/check_wcpg_widths.py` 从 `_template/tools/` 复制，核对 sha256。
  - 启动前用 `server.sh` 的 `parse` 模式核对启动参数。它不打印环境变量，开关要看脚本里的 `export`，启动后再用放行行确认。
  - 不改论文稿，不改 ClearTree 实现，不创建 commit。本场不跑单测，单测不进入通过线。
- 部署（与 `2026-12-14-f` 相同）：
  - Draft：RTX 3090 卡 0，模型 `/home_18T/liujg/Hugging_Face/mllmTeam/Qwen3-VL-2B-Instruct-W8A8-INT8`，TP 1、page 1、`triton`/`triton_attn`、静态内存 0.6、容量 64，`--speculative-num-draft-tokens 64`。
  - Target：NPU 卡 2 和 3，模型 `/mnt/user/liujg/Downloads/Qwen3-VL-32B-Instruct`，TP 2、page 128、`ascend`/`ascend_attn`、静态内存 0.8、容量 65，`--speculative-num-draft-tokens 65`，`--speculative-verify-mode greedy`。
  - 两端共同参数：`--max-running-requests 4`，捕图 batch 1、2、4，`--clear-tree-width 8`，`--clear-tree-tau 0.5`，`--clear-tree-max-depth 10`，`--speculative-num-steps 10`。两端都不传 `--clear-tree-widths` 和 `--clear-tree-ks`，用默认的 2 4 8 16 32 64。
  - `max_depth=10` 把根算作一层，树最深 9 层，日志里的 `depth_cap` 是 9。
  - RPC 直接走 `localhost:30019`，不接时延代理。已有的 `ssh -N` 不新建、不杀掉。
- 开关（省略前缀 `SGLANG_CLEAR_`）：
  - 两端：`LEDGER=1`、`TREE_KV_REUSE=1`、`BONUS_PREDICTION=1`。
  - Draft 另设：`DRAFT_LOOKAHEAD=1`、`TARGET_BACKEND=npu`、`ACCEPT_HALF_LIFE=1000`、`FREEZE_W=1`、`W_CPG=1`，以及本格的 `PRICE_SCALE`。$\rho=1$ 的格不设 `PRICE_SCALE`。
  - **不设 `GROUP_SELECT`**。这是本场与 `2026-12-14-f` 的 29–36 唯一的配置差别。
  - Target 另设：`AUTO_PREFIT=0`、`DRAFT_LOOKAHEAD=0`，打开 FIA、update overlap 和图预热，`BAKED_KV=0`。
  - 两端都不设：`INIT_W`、`FIXED_DEPTH`、`LOCK_K`、`STOP_PRESET_K`、`DRAFT_PHASE_TIMING`、`DEFER_CLOSE`、`WPAIR_RULE`、`WPAIR_METRIC`、`SMART`、`FIT_PATH`、`GAIN_RATIO`、`W_PGC`、`TOP1_EMA_P_INIT`、`TOP1_EMA_TRACE_ROUNDS`、`W_CPG_TRACE_ROUNDS`，以及 `SGLANG_FORK_*`。
  - 放行开关行，其中 `rho` 是本格的值，写成 0.5、0.75、1.0、1.5 或 2.0：

    ```
    frozen=True init=flat stop=joint group=whole_batch rho=<ρ> depth=online
    ```
  - 树宽按平表冻结：批大小为 1 时 $W=8$，不小于 2 时 $W=4$。
- 拟合文件：不做预拟合，全场用 `2026-12-14-f` 的 00 写下的那一份，与表 5 的并发 1 相同。
  - 来源：`2026-12-14-f/raw/00/clear_tree_fit.json`，源路径只读。sha256 必须是 `6bfa7bd0f3ea59b9871cf7451562ce606d89b46b2e2e5d268bed12c7cb468a84`，指纹 `86bbf641`，拟合头的 `widths`、`ks` 都是 `[2, 4, 8, 16, 32, 64]`，`max_depth` 是 10。找不到或对不上，按 A 档全场停，不改走预拟合。
  - 同步前：把 Draft 包目录和 NPU 包目录里已有的 `clear_tree_fit*.json` 和 `.tmp` 挪到本场 `raw/sync/prior-fits/`，记下 sha256，不删除；缺文件记 `ABSENT`。
  - 装入：先复制到本场 `raw/00/clear_tree_fit.json` 并写好 `.sha256`，再放进 Draft 包目录。NPU 上不另放一份。
  - 放行：参与 rank 的 `fit_state` 为 ready，且没有 `prefit started`、`wrote fit file`、`need_prefit`。每格前后拟合 sha256 不变。场末把包目录里的拟合挪出。
- 全场 Target 只启动一次，每格只重启 Draft，所以每格的在线校准都从空开始。Draft 的 `ntpb_options` 必须是 `[65, 64, 33, 32, 17, 16, 9, 8, 5, 4, 3, 2, 1]`，宽度候选是 `[2, 4, 8, 16, 32, 64]`。
- 负载：RSTeller 正式集 100 条，与表 4、表 5 相同，sha256 `f9a74112455c63c67e566e68d7b7c520769c67bcb27a7f960054ca6e1beabbbc`。客户端读 NPU 上的 `/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json`，图片根目录是 `/mnt/user/liujg/Downloads/test_RSTeller`。本机同名文件在 `/home_18T/liujg/Hugging_Face/model_and_data_of_project_1/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json`，调整事先时 sha256 已对上。NPU 上的正式集对不上，按 A 档全场停。
- 客户端：在 NPU 容器里打 Target 的 HTTP。`eval_spectre_rsteller_serving.py`，并发 4，温度 0，速率 `inf`，超时 600 秒，生成上限 1024，加 `--flush-cache` 和 `--skip-metrics`。每格先预热第一条，然后发 `POST /flush_cache?timeout=30`，等到空闲再清。预热和 flush 不计入正式 wall。flush 要看到 TP0 和 TP1 的 `Cache flushed successfully`，以及一次 HTTP 200。
- 顺序：01–05 按 $\rho=1$、0.5、0.75、1.5、2，06–10 完全反过来。每个 $\rho$ 的两次运行，平均位置都在正中，场内的线性漂移互相抵消。`2026-12-14-f` 的 $\rho=1$ 都跑在其他各档之前，没有做到这一点，所以本场的 $\rho=1$ 要重跑，不借用旧数据。
- 正式轮的筛选：只计 `rids` 全部属于该格客户端 `response_meta_info.id`、未排除、且 `prefit` 不为真的 `d_round`。混有预热请求的轮整轮丢弃。
- 指标（口径同表 5）：
  - 主指标：Output tok/s (wall)，取客户端 CSV。
  - 另报：平均树深（`e_rid.depth`）、平均 $K$、接受量（`d_round.accepted` 的轮均值，不含额外 token）、解码轮速率（正式轮 `price_tokens` 之和除以 `price_ms` 之和）、整轮耗时（`price_ms` 的轮均值）、触顶占比（`depth` 等于 `depth_cap` 的请求轮占比）。
  - θ 比值：`d_round.theta` 是决策价 $\rho\theta$，按批大小分开，取 `theta/ρ` 的中位数除以该批大小的 `price_tokens/price_ms`。只报不判。
- 判定规则，开跑前定下，看到数字后不改：
  - 每个 $\rho$ 取两次均值 $T_\rho$。相对差 $\Delta_\rho=T_\rho/T_1-1$。
  - $G$ 是五个 $\rho$ 中，组内两次之差与该组均值之比的最大值。
  - $|\Delta_\rho|>\max(G,1\%)$ 才记为与 $\rho=1$ 分得开。取 1% 是因为 `2026-12-14-f` 并发 4 的价格缩放各格，同一配置两次最多相差 1.0%。
- 怎样写结论，开跑前定下：
  - 没有任何 $\rho$ 比 $\rho=1$ 高且分得开：「直接以实测速率为价格已接近最优」在默认规则下成立。分不开的 $\rho$ 照实列出，不写成「$\rho=1$ 唯一最优」。
  - 有某个 $\rho$ 比 $\rho=1$ 高且分得开：原结论在并发 4 下不成立，照实写出是哪个 $\rho$、高多少。先不改论文，和你商量后再定。
  - 树深随 $\rho$ 的变化只报不判。
- 数据怎么用：
  - 表 5 的并发 4 五行和图 8(b) 整体换成本场数据，不与 `2026-12-14-f` 的批内选组数据混用或合并求平均。并发 1 五行和图 8(a) 不变，仍取 `2026-12-14-f`。
  - 换完后，并发 4 每个 $\rho$ 都是 2 次；并发 1 的 $\rho=1$ 是 4 次，其余 2 次。图题和表题要相应改。
  - 论文里要跟着改的地方：消融 2 的表 5、图 8、价格缩放的讨论和总结，网络敏感性一节里拿表 5 并发 4 的树深和 $K$ 作比较的一句。其中关于批内选组的说明可以删掉。
- 锚点，只报不判：本场 $\rho=1$ 的均值与表 4 并发 4 在线组（166.43 tok/s，四次为 165.82–166.94）比。配置完全相同，差别只来自跨场漂移。
- 每格验收：
  - 没有 `spec_shape_mismatch`，`exclude_reason` 不含 `target_fallback`，客户端 100 条全部成功，`spec_fallback_ct` 全为 0。开关行与上面一致，**尤其是 `group=whole_batch`** 和本格的 `rho`。
  - Draft rank 0 正式轮的 `opt_bonus_forwards` 合计大于 0。
  - 长出窗口的正式轮 `w_kind` 为 `ordinary`，b=1 时 `w=8`，b≥2 时 `w=4`，没有 `d_wpair`。没有 W-PGC 就绪行和 `top1 EMA p_init`。
  - 整批同进同停的直接检查：只看 `k_mode` 为 `value`、批大小不小于 2 的正式轮，同一轮里没有到 `depth_cap` 的请求，`depth` 必须相同。`2026-12-14-f` 整批同进同停的四格（10、13、16、19）共 12380 轮全部满足；批内选组的格有约 11%–43% 的多请求轮不满足，所以它能发现开关设错。`k_mode` 为 `tau`（还没有实测速率）或 `probe`（试探 $K$）的轮次不按净收益规则停层，深度可以不同，只记条数；`2026-12-14-f` 每格不超过 28 轮。行容量不足的请求 `depth_cap` 会小于 9，单列条数，不算失败。
  - Draft 就绪时恰好一行 `[CLEAR] width-wise child-scored paired gain (winning K)`。还没出现时继续等，出现第二行按 B 档处理。
  - 每格采集后运行下面的命令，输出存为 `raw/NN/check_wcpg_widths.json`，`passed` 必须为 true。`uncovered_short` 不算失败，条数写进结果。`eligible_widths` 应含 4，且不超出 `[4, 8]`。

    ```
    python3 -I -B tools/check_wcpg_widths.py --draft-log raw/NN/draft.log --client raw/NN/<正式客户端 JSONL>
    ```
- 出错处理：分三档。每次出错都记进结果的「出错与补跑记录」，保留 `raw/NN/` 的现场日志，不删除也不覆盖。
  - A 档，全场停：
    - `python/` 的 tree 不符，或两端包 sha256 不一致；
    - 拟合找不到、对不上或中途变了，或某格放行时看到 prefit 相关行；
    - 正式集的 sha256 对不上；
    - Target 启动后 60 分钟内仍不就绪，或已重启 2 次后又挂第 3 次；
    - `localhost:30019` 连续 10 分钟不通（只检查，不新建、不杀掉 `ssh -N`）；
    - 连续 3 格 B 档，补跑格也算。
  - B 档，本格作废，接着跑下一格：
    - Draft 启动失败、就绪超时、中途崩溃；
    - 开关行、W-CPG 就绪行、`ntpb_options` 或宽度候选不符；
    - 整批同进同停的检查不通过；
    - 客户端报错、超时、返回条数不足或有 fallback，或 flush 放行不满足；
    - 出现 `spec_shape_mismatch` 或 `target_fallback`，或 `opt_bonus_forwards` 合计为 0。

    处理步骤：
    1. 停掉本格的 Draft 和客户端（只停本场启动的进程），确认卡 0 空闲。
    2. 在逐格结果里填「作废：原因」，进入下一格。
    3. 如果 Target 也挂了，用同一份拟合、`AUTO_PREFIT=0` 重启 Target，核对拟合 sha256 和图预热后继续，并在后续格的验收列注明「Target 第 n 次启动」。
  - C 档，数据保留，标为验收不通过，接着跑：其余逐轮检查不通过，或 `check_wcpg_widths.py` 不通过。验收列写「C：失败项」，汇总表照填，表下列出用到的 C 档格，是否采用待复核。
- 补跑：B 档作废的格在 10 跑完后按编号各补跑一次，编号写成 `NNr`，配置与原格相同，Draft 照常冷启动。补跑格替代原格计入汇总，表注写明「NN 作废，由 NNr 补跑，不在原位置」。补跑也作废时原格填「未跑」，不再补第二次。C 档格不补跑。
- 估计耗时约 1.5–2 小时：`2026-12-14-f` 的 29–36 平均每格约 6 分钟（含重启 Draft），10 格约 1 小时；其余是同步、预检和 Target 的启动捕图。
- 若需要提前结束：01–05 跑完而 06–10 没跑完时，每个 $\rho$ 只有 1 次，没有重复波动，也没有抵消漂移，不更新论文，找时间整场重跑。
- 只停本场 session。清理后 30001、30019 的占用恢复到开跑前，卡 0 与卡 2/3 空闲，原隧道身份未变，包目录里没有 `clear_tree_fit*.json`。
- 传回本机的 `raw/` 要包括：每格的 `draft.log`、客户端 CSV、JSONL 和 `run.json`、`metrics.json`、`target-flush.txt`、`log-offsets.json`，以及 `SHA256SUMS`。不用传两份总日志和 `draft-slice.log`。图 8 的绘图脚本读 `metrics.json` 里的 `output_tok_s`、`depth_mean`、`rho` 和 `concurrency`，这几个键不要改名。

| 轮次 | 配置 | 停层方式 | $\rho$ | 负载 | 并发 | 条数 | 第几次 |
|---|---|---|---:|---|---:|---:|---:|
| 01 | Oρ | 整批同进同停 | 1 | RSTeller | 4 | 100 | 1 |
| 02 | Oρ | 整批同进同停 | 0.5 | RSTeller | 4 | 100 | 1 |
| 03 | Oρ | 整批同进同停 | 0.75 | RSTeller | 4 | 100 | 1 |
| 04 | Oρ | 整批同进同停 | 1.5 | RSTeller | 4 | 100 | 1 |
| 05 | Oρ | 整批同进同停 | 2 | RSTeller | 4 | 100 | 1 |
| 06 | Oρ | 整批同进同停 | 2 | RSTeller | 4 | 100 | 2 |
| 07 | Oρ | 整批同进同停 | 1.5 | RSTeller | 4 | 100 | 2 |
| 08 | Oρ | 整批同进同停 | 0.75 | RSTeller | 4 | 100 | 2 |
| 09 | Oρ | 整批同进同停 | 0.5 | RSTeller | 4 | 100 | 2 |
| 10 | Oρ | 整批同进同停 | 1 | RSTeller | 4 | 100 | 2 |

## 结果

### 开跑前检查

| 项 | 结果 | 说明 |
|---|---|---|
| HEAD 提交；`python/` 的 tree 等于 `4da8131b5e…` | 通过 | HEAD `e5cda9f69`，tree `4da8131b5e1d31142999144e16086df1d7e14ae8` |
| 工作区与 NPU 容器 ClearTree 包 sha256 一致 | 通过 | `execute.py sync` 的清单核对通过 |
| `tools/check_wcpg_widths.py` 与 `_template/tools/` 的 sha256 一致 | 通过 | `56641fc6159f34d7bd896ef216785b4e4e792f57e5371b06ce041f6ac462762c` |
| RSTeller 正式集的 sha256 | 通过 | NPU 文件 `f9a74112455c63c67e566e68d7b7c520769c67bcb27a7f960054ca6e1beabbbc`，100 条，前 100 张图都在 |
| 挪走的旧拟合（sha256 或 `ABSENT`） | 通过 | Draft 与 Target 的六份规范名都是 `ABSENT` |
| 拟合 sha256、指纹和拟合头 | 通过 | `6bfa7bd0f3ea59b9871cf7451562ce606d89b46b2e2e5d268bed12c7cb468a84`，指纹 `86bbf641`，宽度和 K 都是 2 4 8 16 32 64，`max_depth` 10。装入后没有 `prefit started`、`wrote fit file`、`need_prefit` |
| `server.sh` 的 `parse`；脚本没有给 `online` 组设 `GROUP_SELECT` | 通过 | Target `parse` 给出 role target、capacity 65。`GROUP_SELECT` 只在 `group==group` 时导出。十格放行行都是 `group=whole_batch`，ρ=1 的格是 `rho=1.0` |
| Target 捕图 batch 1/2/4 与图预热 | 通过 | batch 1、2、4 都有 `Capturing: bs=`，并有一行图预热完成 |
| Draft `ntpb_options` 与宽度候选 | 通过 | `[65, 64, 33, 32, 17, 16, 9, 8, 5, 4, 3, 2, 1]`，宽度候选 2 4 8 16 32 64 |
| 隧道身份（开跑前） | 通过 | Draft pid 2942535，uid 1008，boot `fce60926-19f1-4f77-809c-99f60f024b73`。NPU pid 813660，uid 10710，boot `2451730f-667f-413d-9fe7-099dea47ffe3`。GPU 0 利用率 0，NPU 逻辑卡 0 和 1 无计算进程 |

### 逐格结果

验收列填「通过」；B 档填「作废：原因」，C 档填「C：失败项」，未跑的格填「未跑」。补跑格在本表末尾追加一行，轮次写 `NNr`。

| 轮次 | $\rho$ | Output tok/s (wall) | Decode tok/s | 解码轮速率 | 整轮耗时（ms） | 接受量 | 平均树深 | 平均 K | 触顶占比 | θ 比值（b:值） | 计入轮 | 输出 token | 验收 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| 01 | 1 | 162.76 | 42.33 | 170.43 | 82.91 | 10.26 | 4.65 | 14.20 | 0.2% | 1:0.973 2:1.013 3:1.058 4:1.004 | 3069 | 45723 | 通过 |
| 02 | 0.5 | 155.45 | 40.31 | 161.95 | 93.43 | 11.26 | 6.02 | 17.64 | 7.3% | 1:0.994 2:1.077 3:1.124 4:1.008 | 2927 | 46744 | 通过 |
| 03 | 0.75 | 160.80 | 41.56 | 168.11 | 89.15 | 11.09 | 5.37 | 16.38 | 0.7% | 1:0.949 2:0.988 3:1.195 4:1.005 | 2956 | 46600 | 通过 |
| 04 | 1.5 | 161.39 | 41.85 | 168.74 | 71.22 | 8.13 | 3.23 | 8.09 | 0.0% | 1:1.063 2:1.001 3:1.057 4:1.001 | 3661 | 46319 | 通过 |
| 05 | 2 | 154.45 | 40.05 | 161.03 | 64.35 | 6.47 | 2.37 | 5.31 | 0.0% | 1:0.980 2:1.045 3:1.074 4:1.004 | 4237 | 46131 | 通过 |
| 06 | 2 | 155.99 | 40.29 | 162.75 | 64.28 | 6.56 | 2.39 | 5.49 | 0.0% | 1:0.999 2:0.982 3:1.110 4:1.003 | 4190 | 46104 | 通过 |
| 07 | 1.5 | 165.21 | 42.87 | 173.35 | 69.44 | 8.15 | 3.20 | 8.34 | 0.0% | 1:0.978 2:1.006 3:1.205 4:1.003 | 3567 | 45280 | 通过 |
| 08 | 0.75 | 162.21 | 41.98 | 169.83 | 86.85 | 10.86 | 5.30 | 16.11 | 0.5% | 1:0.975 2:0.975 3:1.141 4:1.004 | 2958 | 45938 | 通过 |
| 09 | 0.5 | 157.42 | 40.81 | 164.19 | 91.68 | 11.17 | 5.93 | 17.38 | 5.2% | 1:1.046 2:1.090 3:1.091 4:1.009 | 2893 | 45918 | 通过 |
| 10 | 1 | 164.38 | 42.87 | 172.11 | 81.07 | 10.10 | 4.57 | 13.93 | 0.1% | 1:0.963 2:1.069 3:1.128 4:1.005 | 3125 | 45917 | 通过 |

十格 `check_wcpg_widths.json` 的 `passed` 都为真，`eligible_widths` 都是 `[4, 8]`，`uncovered_short` 都是 0。

### 汇总：并发 4 的价格缩放（两次均值）

最后一列是 `2026-12-14-f` 批内选组的相对差，只供对照。

| $\rho$ | Output tok/s (wall) | 第 1 次 | 第 2 次 | 组内相对差 | $\Delta_\rho$ | 分得开 | 接受量 | 平均树深 | 平均 K | 触顶占比 | 批内选组的 $\Delta_\rho$ |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0.5 | 156.44 | 155.45 | 157.42 | 1.3% | -4.4% | 是 | 11.22 | 5.98 | 17.51 | 6.2% | −3.2% |
| 0.75 | 161.50 | 160.80 | 162.21 | 0.9% | -1.3% | 否 | 10.98 | 5.33 | 16.25 | 0.6% | −1.4% |
| 1 | 163.57 | 162.76 | 164.38 | 1.0% | — | — | 10.18 | 4.61 | 14.07 | 0.1% | — |
| 1.5 | 163.30 | 161.39 | 165.21 | 2.3% | -0.2% | 否 | 8.14 | 3.22 | 8.21 | 0.0% | −0.1% |
| 2 | 155.22 | 154.45 | 155.99 | 1.0% | -5.1% | 是 | 6.52 | 2.38 | 5.40 | 0.0% | −5.7% |

$G$：2.3%

### 锚点：$\rho=1$ 与表 4 在线组

| 来源 | Output tok/s (wall) | 平均树深 | 平均 K |
|---|---:|---:|---:|
| 本场 $\rho=1$（2 次） | 163.57 | 4.61 | 14.07 |
| `2026-12-14-f` 的 10、13、16、19（4 次） | 166.43 | 4.49 | 13.24 |


### 出错与补跑记录

档位填 A、B 或 C。处理填停场、作废并继续、保留并标注，以及是否重启了 Target。

| 轮次 | 档位 | 现象 | 日志位置 | 处理 | 补跑格 | 补跑结果 |
|---|---|---|---|---|---|---|
| 无 |  |  |  |  |  |  |

汇总表用到的 C 档格及失败项：无。整批同进同停的不一致轮次为 0。`tau` 最多 6 轮，`probe` 最多 23 轮，`depth_cap<9` 为 0，都只计数。

### 结论

- 按「怎样写结论」落在哪一条：没有任何 ρ 比 ρ=1 高且分得开。直接以实测速率为价格已接近最优，在默认的整批同进同停下成立。
- 与 $\rho=1$ 分不开的缩放系数：0.75、1.5
- 与批内选组的形状是否一致：相对差分别是 −4.4%、−1.3%、−0.2%、−5.1%，和批内选组的 −3.2%、−1.4%、−0.1%、−5.7% 同向。树深随 ρ 增大而下降，从 5.98 到 2.38。
- 跨场漂移：本场 ρ=1 相对表 4 的 166.43 为 −1.7%
- 未跑或停下的格及原因：无
