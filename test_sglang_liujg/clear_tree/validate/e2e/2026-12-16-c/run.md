# ClearTree W-CPG 补测：SMART 重跑，与固定 (D, K) 用错负载的对照

## 事先

- 要回答的问题：
  - A. SMART 换到与新 ClearTree 相同的代码以后，表 1、表 2 的 SMART 列是多少，ClearTree 还领先多少。
  - B. 在 RSTeller 上调出的固定 $(D_0,K_0)$，不重新调参就用到 GSM8K 和 HumanEval，比在线停层和选 $K$ 慢多少。
- 为什么要测：
  - A：`2026-12-14-f` 和 `2026-12-15-a` 的完整 ClearTree 比 `2026-12-05-b` 高 1–5%。这不能归于 W-CPG：`2026-12-11-a` 用旧停层规则时，RSTeller 和 Alpaca 并发 4 已经约为 167 和 188.5；`2026-12-14-d` 里 W-CPG 和旧规则也分不开。涨幅很可能来自 `9d6eaebc2f`、`d6e4afa714`、`4398ba04b9` 这几个提速提交，各自的贡献没有测过。SMART 的数据来自 12-04 的 `09accf6d4`，没有这些改动，而 `4398ba04b9` 改的截窗函数 `finish()` SMART 也会用。只更新 ClearTree 一列，表 2 里两者的差就混进了代码版本差。
  - B：论文写明 $(D,K)$ 用到另一个负载时吞吐下降多少"尚未测量"。14-f 的固定组只跑了 RSTeller，也就是参数调得正好的负载。14-f 里 GSM8K、HumanEval 并发 1 的在线平均树深是 8.27 和 7.82，每轮接受 6.85 和 6.72 个草稿 token，而固定 5 层每轮最多接受 5 个。
- 本场不覆盖：
  - 不重新选 SMART 的 $B_{\mathrm{verify}}$，沿用 `2026-12-04-b` 选出的值。当时的混合调参集和正式 MT-Bench 重合 10 条，这一点没有变。论文"补测前需替换这部分调参样本"那句要改成如实说明：没有替换，SMART 的预算可能因此更适合 MT-Bench。
  - 不重跑自回归、序列投机、EAGLE-2 和 OPT-Tree。
  - B 不测"针对 GSM8K、HumanEval 另行调出的固定参数"，也不测跨并发错配和宽度错配。宽度错配由 `2026-12-15-b` 的 23–34 测。
  - 不测 RPD，不接时延代理。
- 前提：`2026-12-14-f`、`2026-12-15-a` 已跑完，本场取它们的拟合文件和完整 ClearTree 主表数。14-f 的 44（Alpaca 并发 4）是 C 档，原因判断为验收误报，还没有用新版脚本复核；表 2 的 Qwen3-VL Alpaca 一行在复核之前要注明。
- 代码与脚本：
  - ClearTree 包字节与 `7de98c5c5e` 相同。`7de98c5c5e` 和 `2026-12-14-f` 的 `e05ade697a`、`2026-12-15-a` 的 `d244682770` 之间，`python/` 没有差异。冻结门禁认的是当前 HEAD `2193163a0caf90286464098b69e8cfcf4edb7a3d`，`meta.json` 的 `commit` 必须等于 `git rev-parse HEAD`。包按工作区字节同步到 Draft 机和 NPU 容器，预检记下两边的 sha256，不一致按 A 档全场停。
  - 启动、放行、清理脚本以 `2026-12-15-a/tools/` 为底（它按模型分段），`check_wcpg_widths.py` 从 `_template/tools/` 复制新版。SMART 的逐轮检查照 `2026-12-04-b/tools/drive.py` 的 `audit_draft_rounds`。只从本场 `tools/` 执行，不拼接其他场次的客户端输出。
  - 复制后必须改的地方，直接用会跑错或误判：
    - `server.sh`：加 `smart` 组。文件开头的 `BONUS_PREDICTION` 保持 `1`。只在 Draft 的 `smart` 组再导出 `BONUS_PREDICTION=0`，并设 `FREEZE_W=1`、`SMART=1`、`SMART_BUDGET=<该格预算>`，不设 `W_CPG`。Target 的环境不变。`fixed`、`online`、`main` 三组的写法正好是本场要的，不改。
    - `execute.py`：去掉各段 00 的预拟合，换成装入并核对已有拟合；加上 `vl` 段，它的 Draft 要传 `--mm-attention-backend triton_attn`；把每格的预算传给 `server.sh`；`smart` 组等的是 SMART 规则行，不是 W-CPG 就绪行。
    - `trial_accept.py`：开关行和逐轮检查加上 `smart` 组；`smart` 组不要求 `opt_bonus_forwards` 大于 0；θ 比值只记录，不判。
    - `run-client.sh`：轮次白名单换成本场的 01–47；RSTeller 和 WaterCaption 两个分支从 `2026-12-14-f/tools/run-client.sh` 搬。
    - `meta.json` 的轮次表、`report_tables.py` 的汇总按本场重写。
  - 启动前用 `server.sh` 的 `parse` 模式逐组核对启动参数。它不打印环境变量，开关要看脚本里各组的 `export`，启动后再用放行行确认。
  - 不改论文稿，不改 ClearTree 实现，不创建 commit。本场不跑 CPU、mock、unittest 或 pytest，单测不进入通过线。
- 分三段，每段一对模型、一次 Target 部署、一份拟合。轮次全场连续编号，目录是 `raw/<段>/NN/`：

  | 段 | 轮次 | Draft 模型 | Target 模型 | Target 卡 | TP |
  |---|---|---|---|---|---:|
  | vl | 01–29 | `/home_18T/liujg/Hugging_Face/mllmTeam/Qwen3-VL-2B-Instruct-W8A8-INT8` | `/mnt/user/liujg/Downloads/Qwen3-VL-32B-Instruct` | 2、3 | 2 |
  | q3 | 30–38 | `/home_18T/liujg/Hugging_Face/Qwen/Qwen3/Qwen3-0.6B` | `/mnt/user/liujg/Downloads/Qwen3-32B` | 2、3 | 2 |
  | q25 | 39–47 | `/home_18T/liujg/Hugging_Face/Qwen/Qwen2.5/Qwen2.5-0.5B-Instruct` | `/mnt/user/liujg/Downloads/Qwen2.5-14B-Instruct` | 2 | 1 |

- 部署（与 14-f、15-a 相同）：
  - Draft：RTX 3090 卡 0，TP 1、page 1、`triton`，静态内存 0.6，容量 64，`--speculative-num-draft-tokens 64`。vl 段另传 `--mm-attention-backend triton_attn`，另外两段不传。
  - Target：page 128、`ascend`、`--mm-attention-backend ascend_attn`，静态内存 0.8，容量 65。
  - 两端共同参数：`--max-running-requests 4`，捕图 batch 1、2、4，`--clear-tree-width 8`。两端都不传 `--clear-tree-widths` 和 `--clear-tree-ks`，用默认的 2 4 8 16 32 64。两端都是 `--clear-tree-tau 0.5`、`--clear-tree-max-depth 10`、`--speculative-num-steps 10`，`--speculative-verify-mode greedy`。
  - RPC 直接走 `localhost:30019`，不接时延代理。已有的 `ssh -N` 不新建、不杀掉。
- 共同开关：
  - 两端都打开账本和 KV reuse。Draft 另开 lookahead、`SGLANG_CLEAR_TARGET_BACKEND=npu`、接受比半衰期 1000。
  - Target 设 `SGLANG_CLEAR_AUTO_PREFIT=0`，打开 FIA、update overlap 和图预热，`BAKED_KV=0`，lookahead 关闭。四种配置共用同一个 Target。
  - 两端都不设：`INIT_W`、`GROUP_SELECT`、`PRICE_SCALE`、`STOP_PRESET_K`、`DRAFT_PHASE_TIMING`、`WPAIR_RULE`、`WPAIR_METRIC`、`SMART_ALPHA`（用默认 0.8）、`FIT_PATH`、`SGLANG_CLEAR_GAIN_RATIO`、`SGLANG_CLEAR_W_PGC`、`SGLANG_CLEAR_TOP1_EMA_P_INIT`、`SGLANG_CLEAR_TOP1_EMA_TRACE_ROUNDS`、`SGLANG_CLEAR_W_CPG_TRACE_ROUNDS`、`SGLANG_FORK_*`。
- 四种配置的 Draft 开关：

  | 代号 | 配置 | Draft 开关 | 放行开关行 |
  |---|---|---|---|
  | S | SMART | `FREEZE_W=1`、`SMART=1`、`SMART_BUDGET=<预算>`、`BONUS_PREDICTION=0`；不设 `W_CPG` | `frozen=True init=flat stop=smart group=per_tree rho=1.0 depth=online` |
  | F | 固定 $(D_0,K_0)$ | `FREEZE_W=1`、`FIXED_DEPTH=5`、`LOCK_K` 并发 1 为 32、并发 4 为 16、`BONUS_PREDICTION=1`；不设 `W_CPG` | `frozen=True init=flat stop=joint group=whole_batch rho=1.0 depth=5` |
  | O | 在线停层和选 $K$ | `FREEZE_W=1`、`W_CPG=1`、`BONUS_PREDICTION=1` | `frozen=True init=flat stop=joint group=whole_batch rho=1.0 depth=online` |
  | M | 完整 ClearTree，作锚点 | `W_CPG=1`、`BONUS_PREDICTION=1`；不设 `FREEZE_W` | `frozen=False init=flat stop=joint group=whole_batch rho=1.0 depth=online` |

  - 表里的开关都省略了前缀 `SGLANG_CLEAR_`。F、O、M 与 14-f 的同名配置完全一样。F 和 O 的树宽都按平表冻结，两组只差停层和选 $K$。
  - S 与 `2026-12-04-b` 的开关相同。SMART 关闭额外 token 预计算，是论文里写明的对照设定，不是漏开。
  - $B_{\mathrm{verify}}$：Qwen3-VL 并发 1 为 16、并发 4 为 32；Qwen3-0.6B/32B 为 16 和 32；Qwen2.5-0.5B/14B 为 32 和 64。
- 锚点：每段跑一格完整 ClearTree，负载是 HumanEval 并发 4。SMART 是本场的数，ClearTree 主表是 14-f 和 15-a 的数，锚点用来看两场之间有没有整体漂移。
- 拟合文件：SMART 每段先做一次预拟合，Draft 关闭 bonus，得到的文件只给 S。F、O、M 仍装入下面已有的贪心拟合。换文件时重启 Target，因为计划指纹不含测量值，活着的 Target 会留着第一次装入的成本。两场的 `python/`、模型、部署、宽度和 K 候选都相同。
  - 来源，源路径只读：

    | 段 | 来源 | sha256 |
    |---|---|---|
    | vl | `2026-12-14-f/raw/00/clear_tree_fit.json`；没有时取 `2026-12-15-a/raw/sync/prior-fits/q3/` 里挪走的那份 | 必须等于 14-f 的 `raw/00/fit-header.json` 里的 `sha256`。15-a 记下的挪走文件是 `6bfa7bd0f3ea…` |
    | q3 | `2026-12-15-a/raw/q3/00/clear_tree_fit.json` | `c7bbd90600a913be7a5557e445ac13b52c4bef48eb6aaa3fc24777b3af7ad0db` |
    | q25 | `2026-12-15-a/raw/q25/00/clear_tree_fit.json` | `d80a8910ede2e712c55ee45bb5982934f4801f7fb2519471634b55cbbb930d59` |

  - 每段开始前：把 Draft 包目录和 NPU 包目录里已有的 `clear_tree_fit*.json` 和 `.tmp` 挪到本场 `raw/sync/prior-fits/<段>/`，记下 sha256，不删除；缺文件记 `ABSENT`。
  - 装入：核对 sha256，拟合头的 `widths`、`ks` 都是 `[2, 4, 8, 16, 32, 64]`，`max_depth` 是 10。先复制到 `raw/<段>/00/clear_tree_fit.json` 并写好 `.sha256`，再放进 Draft 包目录。NPU 上不另放一份。找不到或对不上，按 A 档停本段，不改走预拟合。
  - 放行：参与 rank 的 `fit_state` 为 ready，且没有 `prefit started`、`wrote fit file`、`need_prefit`。拟合 sha256 全段不变。
  - 段末把包目录里的拟合挪出，核对 sha256 没变，再进下一段。
- 每格只重启 Draft。Target 在本段第一次复用时启动，之后只在 S 和 F/O/M 交换拟合时再启动。S 和它的预拟合，Draft 的 `ntpb_options` 是 `[64, 32, 16, 8, 4, 2, 1]`；F、O、M 是 `[65, 64, 33, 32, 17, 16, 9, 8, 5, 4, 3, 2, 1]`。宽度候选都是 `[2, 4, 8, 16, 32, 64]`。
- 客户端（与 14-f 的 37–48、15-a 相同）：
  - 在 NPU 容器里打 Target 的 HTTP。温度 0，速率 `inf`，超时 600 秒，预算 1024，`--flush-cache`。
  - GSM8K 测试集前 100 题，Alpaca 和 HumanEval 按文件顺序前 100 条，MT-Bench 第一轮 80 条；Qwen3-VL 另有 RSTeller、WaterCaption 各 100 条，这两个加 `--skip-metrics`。数据路径照搬 `2026-12-14-f/tools/run-client.sh`。GSM8K 准确率留在 CSV，不作为通过条件。
  - 每格客户端先预热第一条，然后发 `POST /flush_cache?timeout=30`，等到空闲再清。预热和 flush 不计入正式 wall。
  - flush 放行：vl 和 q3（TP 2）要看到 TP0 和 TP1 的 `Cache flushed successfully`；q25（TP 1）是一行不带 TP 前缀的。都要有一次 HTTP 200。
- 正式轮的筛选：只计 `rids` 全部属于该格客户端 `response_meta_info.id`、未排除、且 `prefit` 不为真的 `d_round`。混有预热请求的轮整轮丢弃。
- 每格验收：
  - 所有格：没有 `spec_shape_mismatch`，`exclude_reason` 不含 `target_fallback`，客户端的 `spec_fallback_ct` 全为 0，开关行与上表一致，没有 W-PGC 就绪行和 `top1 EMA p_init`。
  - S 格：
    - Draft 日志有 `[CLEAR] smart rule budget=<该格预算> alpha=0.8 costs=prefit_greedy q=excluded`，没有 W-CPG 就绪行。
    - 正式轮 `k_mode` 全是 `smart`，没有 `smart_wait`。出现等待的轮会退回 τ 停层，那不是 SMART，轮数和原因要写进结果。12-04-b 的 28 个正式格里没有这种轮。
    - 每棵树的 `e_rid.smart.kept` 不超过 $\max(\lfloor B_{\mathrm{verify}}/b\rfloor,1)$。
    - 长出窗口的轮 `w_kind` 为 `ordinary`，b=1 时 `w=8`，b≥2 时 `w=4`；没有 `d_wpair`，没有 `w_cpg` 相关字段。
  - F 格：`k_mode=locked`，`k` 等于本并发的 $K_0$；`depth_cap` 不小于 5 的请求轮 `depth` 为 5；宽度检查同 S 格；没有 `w_cpg` 相关字段和 W-CPG 就绪行。`opt_bonus_forwards` 合计大于 0。
  - O、M 格：
    - Draft 就绪时恰好一行 `[CLEAR] width-wise child-scored paired gain (winning K)`。`opt_bonus_forwards` 合计大于 0。
    - 每格采集后运行下面的命令，输出存为 `raw/<段>/NN/check_wcpg_widths.json`，`passed` 必须为 true。`uncovered_short` 不算失败，条数写进结果。
      ```
      python3 -I -B tools/check_wcpg_widths.py --draft-log raw/<段>/NN/<Draft 日志> --client raw/<段>/NN/<正式客户端 JSONL>
      ```
    - `eligible_widths`：O 在并发 1 为 `[8]`，在并发 4 含 4 且不超出 `[4, 8]`；M 只要求是六档候选的子集。
    - O 没有 `d_wpair`，宽度检查同 S 格。θ 比值按 14-f 的口径写进结果，不作为验收项。
- 出错处理：分三档。每次出错都记进结果的「出错与补跑记录」，保留现场日志，不删除也不覆盖。
  - A 档：
    - 全场停：两端包 sha256 不一致；`localhost:30019` 连续 10 分钟不通（只检查，不新建、不杀掉 `ssh -N`）。
    - 停本段，进入下一段：本段拟合找不到、对不上或中途变了；某格放行时看到 prefit 相关行；本段 Target 重启后 10 分钟内仍不就绪，或已重启 2 次后又挂第 3 次；本段连续 3 格 B 档，补跑格也算。
  - B 档，本格作废，接着跑下一格：Draft 启动失败、就绪超时、中途崩溃；开关行、SMART 规则行、W-CPG 就绪行、`ntpb_options` 或宽度候选不符；客户端报错、超时、返回条数不足或有 fallback；flush 放行不满足；出现 `spec_shape_mismatch` 或 `target_fallback`；F、O、M 格的 `opt_bonus_forwards` 合计为 0。
    1. 停掉本格的 Draft 和客户端（只停本场启动的进程），确认卡 0 空闲。
    2. 在逐格结果里填「作废：原因」，进入下一格。
    3. 如果 Target 也挂了，用本段同一份拟合、`AUTO_PREFIT=0` 重启 Target，核对拟合 sha256 和图预热后继续，并在后续格的验收列注明「Target 第 n 次启动」。
  - C 档，数据保留，标为验收不通过，接着跑：上面其余的逐轮检查不通过，或 `check_wcpg_widths.py` 不通过。验收列写「C：失败项」，汇总表照填，表下列出用到的 C 档格，是否采用待复核。
- 补跑：B 档作废的格各补跑一次，编号写成 `NNr`，配置与原格相同，Draft 照常冷启动。
  - 08–23 作废的格在 23 跑完后、24 开始前补跑；其余在本段最后一格之后、换 Target 之前补跑。
  - 补跑格替代原格计入汇总，表注写明「NN 作废，由 NNr 补跑，不在原位置」。补跑也作废时原格填「未跑」，不再补第二次。C 档格不补跑。
- 指标：
  - 主指标：并发 1 用客户端 CSV 的 Decode tok/s，并发 4 用 Output tok/s (wall)。
  - 另报：解码轮速率（正式轮 `price_tokens` 之和除以 `price_ms` 之和）、接受量（`d_round.accepted` 的轮均值）、平均树深（`e_rid.depth`）、平均 K、整轮耗时（`price_ms` 的轮均值）、计入轮数、正式请求的输出 token 总数、GSM8K 准确率。
- A 的统计（SMART）：
  - 相对变化是本场 SMART 除以 `2026-12-04-b` 减 1。旧场的接受量、平均树深和整轮耗时从它的 `raw/` 用本场脚本重算，一并列出。旧场 Draft 日志目录末尾的 `gNN` 不是轮次号，要用客户端 `response_meta_info.id` 和 `d_round.rids` 配对；28 个正式格都能配上。接受量和树深相近而整轮更短，说明涨幅来自执行变快；接受量或树深也变了，就不能只归于执行。只报不判。
  - ClearTree 相对最快对照：14-f 或 15-a 的完整 ClearTree，除以该组合里序列投机、EAGLE-2、OPT-Tree 和本场 SMART 中最高的一个，再减 1。最快对照不再是 SMART 时照实写。每格只有一次，差在 2% 以内的格子写「分不开」。
  - 锚点：相对变化是本场 M 除以 14-f 或 15-a 同一格减 1。绝对值不超过 2% 时，直接跨场相除。超过 2% 时，该段的领先幅度照算，但要注明有跨场漂移和它的大小；不用锚点去换算任何数。
- B 的统计（固定参数用错负载）：
  - 每个（负载, 并发）组合各 4 格，按「固定、在线、在线、固定」排，各组两次等权平均，记为 $T_F$ 和 $T_O$。
  - $G$ 是两组里组内两次之差除以该组均值的较大者。门槛：并发 1 为 1%，并发 4 为 2%，与表 9 相同。
  - 固定组的损失是 $1-T_F/T_O$。$|T_O-T_F|/((T_O+T_F)/2)>\max(G,\text{门槛})$ 才记分得开，否则记「分不开」。固定组更快时照实写。规则在开跑前定下，看到数字后不改。
  - 解码轮速率用同样的方法算一遍。两种口径方向不同时，结论写「分不开」，并写明两个方向。GSM8K 并发 4 每格正式部分只有约 1 分钟，预填充占比高，尤其要看这一列。
  - 机制：固定组报请求轮里接受数等于 5 的占比（窗口末层也被接受，深度成了上限）；在线组报接受数大于 5 的请求轮占比和触到深度上限的占比。接受数取 `e_rid.accepted`，不含额外 token。`depth_cap` 小于 5 的请求轮不计入固定组的这个占比，另报条数。
  - 参照：14-f 在 RSTeller 上同样的 F 和 O，各 4 次。并发 1 为 60.52 对 61.20，并发 4 为 164.69 对 166.43，在线都高 1.1%。这是参数对口时的差，不在同一场，只作参照。
  - 结论只能写成「在 RSTeller 上调出的固定参数直接用到该负载时慢多少」。不能写成在线优于针对该负载调出的固定参数，因为那一组没有测。
- 顺序：vl 段先跑 SMART 并发 4（01–06）和锚点（07），再跑错配对照（08–23），最后跑 SMART 并发 1（24–29）；q3、q25 段都是 SMART 并发 4、锚点、SMART 并发 1。
- 估计耗时约 8 小时，按以往各格的客户端时间加每格重启 Draft 约 3 分钟算：

  | 段 | Target 启动 | SMART 并发 4 | 锚点 | 错配对照 | SMART 并发 1 | 重启 Draft | 合计 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | vl | 15 分 | 22 分 | 3 分 | 70 分 | 59 分 | 87 分 | 约 4.3 时 |
  | q3 | 15 分 | 28 分 | 8 分 | — | 77 分 | 27 分 | 约 2.6 时 |
  | q25 | 15 分 | 7 分 | 2 分 | — | 20 分 | 27 分 | 约 1.2 时 |

  补跑不计入估计。
- 若时间不够：先放弃 SMART 并发 1 的 24–29、35–38、44–47，这样约 4.8 小时。SMART 并发 4、锚点和 08–23 必须跑完。放弃并发 1 时，表 1 的 SMART 列仍是旧代码的数，要在表注里写明；并发 1 最快的对照是 OPT-Tree，结论受影响较小。
- 与 `2026-12-04-b` 的差别：运行时提交从 `09accf6d4` 换成本场提交。S 仍关闭 bonus，并在本场按这个开关重新预拟合；F、O、M 复用 14-f、15-a 的文件。不重新选预算。其余部署、负载和 SMART 开关相同。
- 只停本场 session。清理后端口释放、卡 0 与卡 2/3 空闲、原隧道身份未变，包目录里没有 `clear_tree_fit*.json`。

| 轮次 | 段 | 用途 | 配置 | 负载 | 并发 | $B_{\mathrm{verify}}$ | 条数 | 预算 | 第几次 |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| 01 | vl | SMART | S | GSM8K | 4 | 32 | 100 | 1024 | 1 |
| 02 | vl | SMART | S | Alpaca | 4 | 32 | 100 | 1024 | 1 |
| 03 | vl | SMART | S | MT-Bench | 4 | 32 | 80 | 1024 | 1 |
| 04 | vl | SMART | S | HumanEval | 4 | 32 | 100 | 1024 | 1 |
| 05 | vl | SMART | S | RSTeller | 4 | 32 | 100 | 1024 | 1 |
| 06 | vl | SMART | S | WaterCaption | 4 | 32 | 100 | 1024 | 1 |
| 07 | vl | 锚点 | M | HumanEval | 4 | — | 100 | 1024 | 1 |
| 08 | vl | 错配 | F | HumanEval | 1 | — | 100 | 1024 | 1 |
| 09 | vl | 错配 | O | HumanEval | 1 | — | 100 | 1024 | 1 |
| 10 | vl | 错配 | O | HumanEval | 1 | — | 100 | 1024 | 2 |
| 11 | vl | 错配 | F | HumanEval | 1 | — | 100 | 1024 | 2 |
| 12 | vl | 错配 | F | GSM8K | 1 | — | 100 | 1024 | 1 |
| 13 | vl | 错配 | O | GSM8K | 1 | — | 100 | 1024 | 1 |
| 14 | vl | 错配 | O | GSM8K | 1 | — | 100 | 1024 | 2 |
| 15 | vl | 错配 | F | GSM8K | 1 | — | 100 | 1024 | 2 |
| 16 | vl | 错配 | F | HumanEval | 4 | — | 100 | 1024 | 1 |
| 17 | vl | 错配 | O | HumanEval | 4 | — | 100 | 1024 | 1 |
| 18 | vl | 错配 | O | HumanEval | 4 | — | 100 | 1024 | 2 |
| 19 | vl | 错配 | F | HumanEval | 4 | — | 100 | 1024 | 2 |
| 20 | vl | 错配 | F | GSM8K | 4 | — | 100 | 1024 | 1 |
| 21 | vl | 错配 | O | GSM8K | 4 | — | 100 | 1024 | 1 |
| 22 | vl | 错配 | O | GSM8K | 4 | — | 100 | 1024 | 2 |
| 23 | vl | 错配 | F | GSM8K | 4 | — | 100 | 1024 | 2 |
| 24 | vl | SMART | S | GSM8K | 1 | 16 | 100 | 1024 | 1 |
| 25 | vl | SMART | S | Alpaca | 1 | 16 | 100 | 1024 | 1 |
| 26 | vl | SMART | S | MT-Bench | 1 | 16 | 80 | 1024 | 1 |
| 27 | vl | SMART | S | HumanEval | 1 | 16 | 100 | 1024 | 1 |
| 28 | vl | SMART | S | RSTeller | 1 | 16 | 100 | 1024 | 1 |
| 29 | vl | SMART | S | WaterCaption | 1 | 16 | 100 | 1024 | 1 |
| 30 | q3 | SMART | S | GSM8K | 4 | 32 | 100 | 1024 | 1 |
| 31 | q3 | SMART | S | Alpaca | 4 | 32 | 100 | 1024 | 1 |
| 32 | q3 | SMART | S | MT-Bench | 4 | 32 | 80 | 1024 | 1 |
| 33 | q3 | SMART | S | HumanEval | 4 | 32 | 100 | 1024 | 1 |
| 34 | q3 | 锚点 | M | HumanEval | 4 | — | 100 | 1024 | 1 |
| 35 | q3 | SMART | S | GSM8K | 1 | 16 | 100 | 1024 | 1 |
| 36 | q3 | SMART | S | Alpaca | 1 | 16 | 100 | 1024 | 1 |
| 37 | q3 | SMART | S | MT-Bench | 1 | 16 | 80 | 1024 | 1 |
| 38 | q3 | SMART | S | HumanEval | 1 | 16 | 100 | 1024 | 1 |
| 39 | q25 | SMART | S | GSM8K | 4 | 64 | 100 | 1024 | 1 |
| 40 | q25 | SMART | S | Alpaca | 4 | 64 | 100 | 1024 | 1 |
| 41 | q25 | SMART | S | MT-Bench | 4 | 64 | 80 | 1024 | 1 |
| 42 | q25 | SMART | S | HumanEval | 4 | 64 | 100 | 1024 | 1 |
| 43 | q25 | 锚点 | M | HumanEval | 4 | — | 100 | 1024 | 1 |
| 44 | q25 | SMART | S | GSM8K | 1 | 32 | 100 | 1024 | 1 |
| 45 | q25 | SMART | S | Alpaca | 1 | 32 | 100 | 1024 | 1 |
| 46 | q25 | SMART | S | MT-Bench | 1 | 32 | 80 | 1024 | 1 |
| 47 | q25 | SMART | S | HumanEval | 1 | 32 | 100 | 1024 | 1 |

## 结果

### 开跑前检查

| 项 | 结果 | 说明 |
|---|---|---|
| 工作区与 NPU 容器 ClearTree 包 sha256 一致（包字节同 `7de98c5c5e`，门禁认 HEAD `2193163a0`） | 通过 | `raw/sync/draft.manifest` 与 `npu.manifest` 相同 |
| `tools/check_wcpg_widths.py` 与 `_template/tools/` 的 sha256 一致 | 通过 | 本场 tools 与模板 |
| 四组 `parse` 输出与「部署」一致，`server.sh` 各组的 `export` 与开关表一致 |  |  |

| 项 | vl | q3 | q25 |
|---|---|---|---|
| 挪走的旧拟合（sha256 或 `ABSENT`） | draft: ABSENT  clear_tree_fit.json ABSENT  clear_tree_fit.rpd.json ABSENT  clear_tree_fit.bak.json ABSENT  clear_tree_fit.bak2.json ABSENT  clear_tree_fit.rpd.bak.json ABSENT  clear_tree_fit.rpd.bak2.json; target: ABSENT  clear_tree_fit.json ABSENT  clear_tree_fit.rpd.json ABSENT  clear_tree_fit.bak.json ABSENT  clear_tree_fit.bak2.json ABSENT  clear_tree_fit.rpd.bak.json ABSENT  clear_tree_fit.rpd.bak2.json | draft: ABSENT  clear_tree_fit.json ABSENT  clear_tree_fit.rpd.json ABSENT  clear_tree_fit.bak.json ABSENT  clear_tree_fit.bak2.json ABSENT  clear_tree_fit.rpd.bak.json ABSENT  clear_tree_fit.rpd.bak2.json; target: ABSENT  clear_tree_fit.json ABSENT  clear_tree_fit.rpd.json ABSENT  clear_tree_fit.bak.json ABSENT  clear_tree_fit.bak2.json ABSENT  clear_tree_fit.rpd.bak.json ABSENT  clear_tree_fit.rpd.bak2.json | draft: ABSENT  clear_tree_fit.json ABSENT  clear_tree_fit.rpd.json ABSENT  clear_tree_fit.bak.json ABSENT  clear_tree_fit.bak2.json ABSENT  clear_tree_fit.rpd.bak.json ABSENT  clear_tree_fit.rpd.bak2.json; target: ABSENT  clear_tree_fit.json ABSENT  clear_tree_fit.rpd.json ABSENT  clear_tree_fit.bak.json ABSENT  clear_tree_fit.bak2.json ABSENT  clear_tree_fit.rpd.bak.json ABSENT  clear_tree_fit.rpd.bak2.json |
| 装入拟合的来源路径和 sha256 | `6bfa7bd0f3ea` | `c7bbd90600a9` | `d80a8910ede2` |
| 拟合头：`widths`、`ks`、`max_depth`、指纹 | 161551b063ee widths=[2, 4, 8, 16, 32, 64] ks=[2, 4, 8, 16, 32, 64] max_depth=10 fingerprint=86bbf641 | 602466c23c7e widths=[2, 4, 8, 16, 32, 64] ks=[2, 4, 8, 16, 32, 64] max_depth=10 fingerprint=86bbf641 | 275aa110ecc8 widths=[2, 4, 8, 16, 32, 64] ks=[2, 4, 8, 16, 32, 64] max_depth=10 fingerprint=86bbf641 |
| Target 捕图 batch 1/2/4 与图预热 | bs=[1, 2, 4] TP0:ready/ready TP1:ready/ready | bs=[1, 2, 4] TP0:ready/ready TP1:ready/ready | bs=[1, 2, 4] TP0:ready/ready |
| `fit_state` ready，无 prefit / wrote fit file / need_prefit | bs=[1, 2, 4] TP0:ready/ready TP1:ready/ready | bs=[1, 2, 4] TP0:ready/ready TP1:ready/ready | bs=[1, 2, 4] TP0:ready/ready |
| Draft `ntpb_options` 与宽度候选 |  |  |  |

### 逐格结果

验收列填「通过」；B 档填「作废：原因」，C 档填「C：失败项」，未跑的格填「未跑」。补跑格在本表末尾追加一行，轮次写 `NNr`。

| 轮次 | 段 | 配置 | 负载 | 并发 | Decode tok/s | Output tok/s (wall) | 解码轮速率 | 接受量 | 平均树深 | 平均 K | 整轮耗时（ms） | 计入轮 | 输出 token | GSM8K 准确率 | 验收 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 01 | vl | S | GSM8K | 4 | 52.79 | 193.98 | 220.31 | 14.22 | 4.25 | 8.28 | 81.92 | 574 | 13784 | 0.9900 | 通过 |
| 02 | vl | S | Alpaca | 4 | 42.80 | 165.34 | 172.35 | 9.26 | 3.31 | 8.33 | 76.38 | 2364 | 33582 |  | 通过 |
| 03 | vl | S | MT-Bench | 4 | 44.95 | 171.28 | 175.95 | 9.69 | 3.47 | 8.65 | 76.93 | 2781 | 39881 |  | 通过 |
| 04 | vl | S | HumanEval | 4 | 57.64 | 220.08 | 227.45 | 14.18 | 4.16 | 8.50 | 79.35 | 2763 | 53568 |  | 通过 |
| 05 | vl | S | RSTeller | 4 | 38.02 | 146.44 | 153.09 | 7.60 | 2.95 | 8.49 | 75.09 | 3767 | 45597 |  | 通过 |
| 06 | vl | S | WaterCaption | 4 | 28.76 | 107.38 | 138.71 | 8.34 | 3.17 | 8.14 | 88.48 | 2248 | 29982 |  | 通过 |
| 07 | vl | M | HumanEval | 4 | 69.07 | 262.46 | 274.86 | 23.03 | 8.37 | 15.21 | 97.64 | 1802 | 52337 |  | 通过 |
| 08 | vl | F | HumanEval | 1 | 81.59 | 80.85 | 82.03 | 4.60 | 5.00 | 32.00 | 68.23 | 9426 | 53199 |  | 通过 |
| 09 | vl | O | HumanEval | 1 | 96.76 | 95.73 | 97.65 | 6.72 | 7.84 | 23.78 | 79.10 | 6863 | 53500 |  | 通过 |
| 10 | vl | O | HumanEval | 1 | 97.04 | 96.00 | 97.94 | 6.74 | 7.84 | 24.09 | 79.00 | 6893 | 53823 |  | 通过 |
| 11 | vl | F | HumanEval | 1 | 81.65 | 80.92 | 82.08 | 4.60 | 5.00 | 32.00 | 68.18 | 9426 | 53199 |  | 通过 |
| 12 | vl | F | GSM8K | 1 | 81.17 | 78.15 | 82.58 | 4.71 | 5.00 | 32.00 | 69.14 | 2291 | 13541 | 0.9900 | 通过 |
| 13 | vl | O | GSM8K | 1 | 95.35 | 91.14 | 97.54 | 6.98 | 8.34 | 23.11 | 81.84 | 1618 | 13567 | 0.9900 | 通过 |
| 14 | vl | O | GSM8K | 1 | 94.96 | 90.70 | 97.03 | 7.05 | 8.40 | 23.20 | 82.96 | 1592 | 13468 | 0.9900 | 通过 |
| 15 | vl | F | GSM8K | 1 | 80.94 | 77.93 | 82.36 | 4.71 | 5.00 | 32.00 | 69.33 | 2291 | 13541 | 0.9900 | 通过 |
| 16 | vl | F | HumanEval | 4 | 62.07 | 237.16 | 245.93 | 16.63 | 5.00 | 16.00 | 83.17 | 2475 | 54170 |  | 通过 |
| 17 | vl | O | HumanEval | 4 | 68.92 | 261.96 | 275.04 | 22.94 | 8.25 | 14.71 | 97.24 | 1825 | 52788 |  | 通过 |
| 18 | vl | O | HumanEval | 4 | 68.96 | 261.92 | 274.30 | 22.64 | 8.17 | 14.61 | 96.41 | 1899 | 53989 |  | 通过 |
| 19 | vl | F | HumanEval | 4 | 62.10 | 237.29 | 245.93 | 16.63 | 5.00 | 16.00 | 83.17 | 2475 | 54170 |  | 通过 |
| 20 | vl | F | GSM8K | 4 | 56.54 | 209.34 | 241.44 | 17.10 | 5.00 | 16.00 | 86.60 | 493 | 13592 | 0.9800 | 通过 |
| 21 | vl | O | GSM8K | 4 | 60.05 | 218.91 | 260.26 | 23.39 | 8.56 | 15.11 | 104.27 | 386 | 14008 | 0.9800 | 通过 |
| 22 | vl | O | GSM8K | 4 | 61.87 | 224.08 | 262.71 | 24.54 | 8.75 | 15.67 | 107.57 | 352 | 13430 | 0.9900 | 通过 |
| 23 | vl | F | GSM8K | 4 | 56.70 | 209.96 | 242.49 | 17.10 | 5.00 | 16.00 | 86.23 | 493 | 13592 | 0.9800 | 通过 |
| 24 | vl | S | GSM8K | 1 | 84.92 | 81.60 | 86.52 | 5.44 | 6.50 | 16.00 | 74.46 | 2023 | 13630 | 0.9900 | 通过 |
| 25 | vl | S | Alpaca | 1 | 61.85 | 61.28 | 62.28 | 2.97 | 4.15 | 16.00 | 63.81 | 8406 | 33852 |  | 通过 |
| 26 | vl | S | MT-Bench | 1 | 64.02 | 63.59 | 64.33 | 3.22 | 4.32 | 16.00 | 65.54 | 9363 | 39832 |  | 通过 |
| 27 | vl | S | HumanEval | 1 | 85.85 | 85.05 | 86.38 | 5.32 | 6.19 | 16.00 | 73.12 | 8329 | 53068 |  | 通过 |
| 28 | vl | S | RSTeller | 1 | 53.03 | 52.31 | 53.19 | 2.34 | 3.47 | 16.00 | 62.83 | 13678 | 46067 |  | 通过 |
| 29 | vl | S | WaterCaption | 1 | 49.83 | 45.53 | 50.83 | 2.63 | 4.00 | 16.00 | 71.43 | 8020 | 29494 |  | 通过 |
| 30 | q3 | S | GSM8K | 4 | 53.88 | 208.99 | 216.72 | 11.95 | 3.65 | 8.26 | 73.22 | 2570 | 44307 | 0.9600 | 通过 |
| 31 | q3 | S | Alpaca | 4 | 43.37 | 170.49 | 173.35 | 8.20 | 3.08 | 8.19 | 70.11 | 6323 | 79201 |  | 通过 |
| 32 | q3 | S | MT-Bench | 4 | 44.54 | 173.14 | 175.67 | 8.48 | 3.15 | 8.47 | 70.50 | 5652 | 72080 |  | 通过 |
| 33 | q3 | S | HumanEval | 4 | 47.84 | 187.04 | 189.95 | 9.68 | 3.23 | 8.45 | 71.65 | 7209 | 100839 |  | 通过 |
| 34 | q3 | M | HumanEval | 4 | 53.90 | 210.91 | 214.44 | 14.13 | 6.37 | 14.81 | 84.16 | 5446 | 101075 |  | 通过 |
| 35 | q3 | S | GSM8K | 1 | 79.07 | 78.18 | 79.43 | 4.09 | 4.95 | 16.00 | 64.04 | 8672 | 44608 | 0.9800 | 通过 |
| 36 | q3 | S | Alpaca | 1 | 59.67 | 59.43 | 59.78 | 2.52 | 3.55 | 16.00 | 58.88 | 22524 | 79707 |  | 通过 |
| 37 | q3 | S | MT-Bench | 1 | 61.67 | 61.43 | 61.80 | 2.68 | 3.68 | 16.00 | 59.49 | 19531 | 72116 |  | 通过 |
| 38 | q3 | S | HumanEval | 1 | 67.41 | 67.15 | 67.50 | 3.09 | 3.94 | 16.00 | 60.57 | 24563 | 100856 |  | 通过 |
| 39 | q25 | S | GSM8K | 4 | 70.35 | 257.28 | 291.35 | 20.34 | 7.46 | 16.60 | 82.59 | 477 | 15205 | 0.8800 | 通过 |
| 40 | q25 | S | Alpaca | 4 | 52.19 | 202.83 | 209.70 | 11.14 | 5.28 | 15.82 | 71.85 | 1313 | 22580 |  | 通过 |
| 41 | q25 | S | MT-Bench | 4 | 56.68 | 217.21 | 222.33 | 12.55 | 5.63 | 15.99 | 73.72 | 1548 | 27950 |  | 通过 |
| 42 | q25 | S | HumanEval | 4 | 81.26 | 310.39 | 327.49 | 21.55 | 7.47 | 16.38 | 77.55 | 1428 | 40605 |  | 通过 |
| 43 | q25 | M | HumanEval | 4 | 92.01 | 350.05 | 373.74 | 23.75 | 8.20 | 15.92 | 73.75 | 1324 | 40456 |  | 通过 |
| 44 | q25 | S | GSM8K | 1 | 109.32 | 105.68 | 111.03 | 6.26 | 8.24 | 28.52 | 65.38 | 2008 | 15198 | 0.8800 | 通过 |
| 45 | q25 | S | Alpaca | 1 | 73.92 | 73.40 | 75.25 | 3.34 | 6.06 | 28.08 | 57.67 | 4939 | 21932 |  | 通过 |
| 46 | q25 | S | MT-Bench | 1 | 82.21 | 81.67 | 83.04 | 3.87 | 6.39 | 27.51 | 58.68 | 5732 | 28355 |  | 通过 |
| 47 | q25 | S | HumanEval | 1 | 114.82 | 113.63 | 116.01 | 6.29 | 8.27 | 28.49 | 62.85 | 5478 | 40455 |  | 通过 |

### 锚点：完整 ClearTree，HumanEval 并发 4（Output tok/s (wall)）

| 段 | 轮次 | 原场 | 原场的值 | 本场 | 相对变化 | 是否在 2% 以内 |
|---|---|---|---:|---:|---:|---|
| vl | 07 | `2026-12-14-f` 的 46 | 262.00 | 262.46 | +0.2% | 是 |
| q3 | 34 | `2026-12-15-a` q3 的 08 | 210.87 | 210.91 | +0.0% | 是 |
| q25 | 43 | `2026-12-15-a` q25 的 08 | 351.44 | 350.05 | -0.4% | 是 |

### 论文回填：表 2 的 SMART 列（并发 4，Output tok/s (wall)）

「SMART 12-04-b」是论文现有的值。

| 模型（Draft/Target） | 负载 | 轮次 | SMART 12-04-b | SMART 本场 | 相对变化 | ClearTree（14-f / 15-a） | 最快对照及其值 | ClearTree 相对最快对照 |
|---|---|---|---:|---:|---:|---:|---|---:|
| Qwen3-VL-2B/32B | MT-Bench | 03 | 171.76 | 171.28 | -0.3% | 192.82 | SMART 本场 171.28 | +12.6% |
| Qwen3-VL-2B/32B | Alpaca | 02 | 164.21 | 165.34 | +0.7% | 187.73 | SMART 本场 165.34 | +13.5% |
| Qwen3-VL-2B/32B | GSM8K | 01 | 196.28 | 193.98 | -1.2% | 224.37 | SMART 本场 193.98 | +15.7% |
| Qwen3-VL-2B/32B | HumanEval | 04 | 218.80 | 220.08 | +0.6% | 262.00 | SMART 本场 220.08 | +19.0% |
| Qwen3-VL-2B/32B | RSTeller | 05 | 147.52 | 146.44 | -0.7% | 166.34 | SMART 本场 146.44 | +13.6% |
| Qwen3-VL-2B/32B | WaterCaption | 06 | 106.99 | 107.38 | +0.4% | 117.40 | SMART 本场 107.38 | +9.3% |
| Qwen3-0.6B/32B | MT-Bench | 32 | 170.01 | 173.14 | +1.8% | 191.65 | SMART 本场 173.14 | +10.7% |
| Qwen3-0.6B/32B | Alpaca | 31 | 168.97 | 170.49 | +0.9% | 186.24 | SMART 本场 170.49 | +9.2% |
| Qwen3-0.6B/32B | GSM8K | 30 | 205.67 | 208.99 | +1.6% | 244.61 | SMART 本场 208.99 | +17.0% |
| Qwen3-0.6B/32B | HumanEval | 33 | 184.01 | 187.04 | +1.6% | 210.87 | SMART 本场 187.04 | +12.7% |
| Qwen2.5-0.5B/14B | MT-Bench | 41 | 214.59 | 217.21 | +1.2% | 253.64 | SMART 本场 217.21 | +16.8% |
| Qwen2.5-0.5B/14B | Alpaca | 40 | 196.96 | 202.83 | +3.0% | 236.29 | SMART 本场 202.83 | +16.5% |
| Qwen2.5-0.5B/14B | GSM8K | 39 | 261.92 | 257.28 | -1.8% | 291.12 | SMART 本场 257.28 | +13.2% |
| Qwen2.5-0.5B/14B | HumanEval | 42 | 303.71 | 310.39 | +2.2% | 351.44 | SMART 本场 310.39 | +13.2% |

### 论文回填：表 1 的 SMART 列（并发 1，Decode tok/s）

| 模型（Draft/Target） | 负载 | 轮次 | SMART 12-04-b | SMART 本场 | 相对变化 | ClearTree（14-f / 15-a） | 最快对照及其值 | ClearTree 相对最快对照 |
|---|---|---|---:|---:|---:|---:|---|---:|
| Qwen3-VL-2B/32B | MT-Bench | 26 | 62.95 | 64.02 | +1.7% | 73.34 | OPT-Tree 70.28 | +4.4% |
| Qwen3-VL-2B/32B | Alpaca | 25 | 60.09 | 61.85 | +2.9% | 69.81 | OPT-Tree 67.40 | +3.6% |
| Qwen3-VL-2B/32B | GSM8K | 24 | 82.85 | 84.92 | +2.5% | 96.33 | OPT-Tree 87.14 | +10.5% |
| Qwen3-VL-2B/32B | HumanEval | 27 | 84.91 | 85.85 | +1.1% | 98.15 | OPT-Tree 91.29 | +7.5% |
| Qwen3-VL-2B/32B | RSTeller | 28 | 52.26 | 53.03 | +1.5% | 61.37 | OPT-Tree 59.58 | +3.0% |
| Qwen3-VL-2B/32B | WaterCaption | 29 | 49.42 | 49.83 | +0.8% | 57.13 | OPT-Tree 55.95 | +2.1% |
| Qwen3-0.6B/32B | MT-Bench | 37 | 60.87 | 61.67 | +1.3% | 70.73 | OPT-Tree 69.02 | +2.5% |
| Qwen3-0.6B/32B | Alpaca | 36 | 59.08 | 59.67 | +1.0% | 68.86 | OPT-Tree 66.39 | +3.7% |
| Qwen3-0.6B/32B | GSM8K | 35 | 78.16 | 79.07 | +1.2% | 97.59 | OPT-Tree 90.56 | +7.8% |
| Qwen3-0.6B/32B | HumanEval | 38 | 65.69 | 67.41 | +2.6% | 80.58 | OPT-Tree 76.82 | +4.9% |
| Qwen2.5-0.5B/14B | MT-Bench | 46 | 80.06 | 82.21 | +2.7% | 97.56 | OPT-Tree 90.56 | +7.7% |
| Qwen2.5-0.5B/14B | Alpaca | 45 | 72.28 | 73.92 | +2.3% | 88.65 | OPT-Tree 82.43 | +7.5% |
| Qwen2.5-0.5B/14B | GSM8K | 44 | 106.82 | 109.32 | +2.3% | 127.72 | OPT-Tree 118.03 | +8.2% |
| Qwen2.5-0.5B/14B | HumanEval | 47 | 112.62 | 114.82 | +2.0% | 133.05 | OPT-Tree 124.36 | +7.0% |

### SMART 新旧两场的轮级对照

每个 S 格一行，旧场的数从 `2026-12-04-b/raw/` 重算。

| 轮次 | 段 | 负载 | 并发 | 接受量 旧 / 新 | 平均树深 旧 / 新 | 平均 K 旧 / 新 | 整轮耗时 旧 / 新（ms） |
|---|---|---|---:|---|---|---|---|

| 01 | vl | GSM8K | 4 | 14.28 / 14.22 | 4.25 / 4.25 | 8.15 / 8.28 | 81.27 / 81.92 |
| 02 | vl | Alpaca | 4 | 9.10 / 9.26 | 3.34 / 3.31 | 8.41 / 8.33 | 76.18 / 76.38 |
| 03 | vl | MT-Bench | 4 | 9.61 / 9.69 | 3.47 / 3.47 | 8.70 / 8.65 | 76.21 / 76.93 |
| 04 | vl | HumanEval | 4 | 14.21 / 14.18 | 4.19 / 4.16 | 8.43 / 8.50 | 79.83 / 79.35 |
| 05 | vl | RSTeller | 4 | 7.65 / 7.60 | 3.00 / 2.95 | 8.43 / 8.49 | 74.98 / 75.09 |
| 06 | vl | WaterCaption | 4 | 8.45 / 8.34 | 3.21 / 3.17 | 8.12 / 8.14 | 88.98 / 88.48 |
| 24 | vl | GSM8K | 1 | 5.44 / 5.44 | 6.50 / 6.50 | 16.00 / 16.00 | 76.26 / 74.46 |
| 25 | vl | Alpaca | 1 | 2.94 / 2.97 | 4.13 / 4.15 | 16.00 / 16.00 | 65.07 / 63.81 |
| 26 | vl | MT-Bench | 1 | 3.21 / 3.22 | 4.35 / 4.32 | 16.00 / 16.00 | 66.53 / 65.54 |
| 27 | vl | HumanEval | 1 | 5.34 / 5.32 | 6.21 / 6.19 | 16.00 / 16.00 | 74.19 / 73.12 |
| 28 | vl | RSTeller | 1 | 2.35 / 2.34 | 3.50 / 3.47 | 16.00 / 16.00 | 63.80 / 62.83 |
| 29 | vl | WaterCaption | 1 | 2.63 / 2.63 | 3.98 / 4.00 | 16.00 / 16.00 | 72.22 / 71.43 |
| 30 | q3 | GSM8K | 4 | 11.98 / 11.95 | 3.64 / 3.65 | 8.18 / 8.26 | 74.37 / 73.22 |
| 31 | q3 | Alpaca | 4 | 8.17 / 8.20 | 3.05 / 3.08 | 8.23 / 8.19 | 70.57 / 70.11 |
| 32 | q3 | MT-Bench | 4 | 8.53 / 8.48 | 3.16 / 3.15 | 8.44 / 8.47 | 71.92 / 70.50 |
| 33 | q3 | HumanEval | 4 | 9.62 / 9.68 | 3.23 / 3.23 | 8.48 / 8.45 | 72.37 / 71.65 |
| 35 | q3 | GSM8K | 1 | 4.08 / 4.09 | 4.93 / 4.95 | 16.00 / 16.00 | 64.74 / 64.04 |
| 36 | q3 | Alpaca | 1 | 2.54 / 2.52 | 3.56 / 3.55 | 16.00 / 16.00 | 59.73 / 58.88 |
| 37 | q3 | MT-Bench | 1 | 2.67 / 2.68 | 3.67 / 3.68 | 16.00 / 16.00 | 60.14 / 59.49 |
| 38 | q3 | HumanEval | 1 | 3.07 / 3.09 | 3.92 / 3.94 | 16.00 / 16.00 | 61.92 / 60.57 |
| 39 | q25 | GSM8K | 4 | 21.22 / 20.34 | 7.50 / 7.46 | 16.14 / 16.60 | 83.29 / 82.59 |
| 40 | q25 | Alpaca | 4 | 11.08 / 11.14 | 5.24 / 5.28 | 15.85 / 15.82 | 73.48 / 71.85 |
| 41 | q25 | MT-Bench | 4 | 12.45 / 12.55 | 5.56 / 5.63 | 15.91 / 15.99 | 74.28 / 73.72 |
| 42 | q25 | HumanEval | 4 | 21.40 / 21.55 | 7.45 / 7.47 | 16.36 / 16.38 | 79.04 / 77.55 |
| 44 | q25 | GSM8K | 1 | 6.22 / 6.26 | 8.23 / 8.24 | 28.33 / 28.52 | 66.54 / 65.38 |
| 45 | q25 | Alpaca | 1 | 3.32 / 3.34 | 6.01 / 6.06 | 27.77 / 28.08 | 58.74 / 57.67 |
| 46 | q25 | MT-Bench | 1 | 3.85 / 3.87 | 6.35 / 6.39 | 27.33 / 27.51 | 59.82 / 58.68 |
| 47 | q25 | HumanEval | 1 | 6.29 / 6.29 | 8.24 / 8.27 | 28.38 / 28.49 | 63.98 / 62.85 |

### 固定 (D, K) 用错负载的对照

固定组是在 RSTeller 上调出的参数：并发 1 为 $(5,32)$，并发 4 为 $(5,16)$。主指标并发 1 是 Decode tok/s，并发 4 是 Output tok/s (wall)。

| 并发 | 负载 | 固定组轮次 | 在线组轮次 | $T_F$ | $T_O$ | 固定组的损失 | $G$ | 判定 | 解码轮速率 固定 | 解码轮速率 在线 | 解码轮速率的损失 |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | HumanEval | 08、11 | 09、10 | 81.62 | 96.90 | 0.1577 | 0.0029 | 分得开 | 82.05 | 97.80 | 0.1610 |
| 1 | GSM8K | 12、15 | 13、14 | 81.06 | 95.16 | 0.1482 | 0.0041 | 分得开 | 82.47 | 97.29 | 0.1523 |
| 4 | HumanEval | 16、19 | 17、18 | 237.22 | 261.94 | 0.0944 | 0.0005 | 分得开 | 245.93 | 274.67 | 0.1046 |
| 4 | GSM8K | 20、23 | 21、22 | 209.65 | 221.50 | 0.0535 | 0.0233 | 分得开 | 241.96 | 261.48 | 0.0746 |

参照（14-f，RSTeller，参数对口，各 4 次）：并发 1 固定 60.52、在线 61.20；并发 4 固定 164.69、在线 166.43。

| 并发 | 负载 | 配置 | 平均树深 | 平均 K | 接受量 | 整轮耗时（ms） | 接受数等于 5 的占比（固定）/ 大于 5 的占比（在线） | 触到深度上限的占比（在线） | 输出 token |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | HumanEval | 固定 | 5.00 | 32.00 | 4.60 | 68.21 | 84.3% |  | 106398 |
| 1 | HumanEval | 在线 | 7.84 | 23.94 | 6.73 | 79.05 | 68.4% | 68.7% | 107323 |
| 1 | GSM8K | 固定 | 5.00 | 32.00 | 4.71 | 69.23 | 88.7% |  | 27082 |
| 1 | GSM8K | 在线 | 8.37 | 23.15 | 7.02 | 82.40 | 73.4% | 82.0% | 27035 |
| 4 | HumanEval | 固定 | 5.00 | 16.00 | 16.63 | 83.17 | 77.2% |  | 108340 |
| 4 | HumanEval | 在线 | 8.21 | 14.66 | 22.79 | 96.83 | 59.4% | 69.7% | 106777 |
| 4 | GSM8K | 固定 | 5.00 | 16.00 | 17.10 | 86.41 | 82.0% |  | 27184 |
| 4 | GSM8K | 在线 | 8.65 | 15.39 | 23.96 | 105.92 | 65.4% | 85.8% | 27438 |

### 出错与补跑记录

档位填 A、B 或 C。处理填停场、停段、作废并继续、保留并标注，以及是否重启了 Target。

| 段 | 轮次 | 档位 | 现象 | 日志位置 | 处理 | 补跑格 | 补跑结果 |
|---|---|---|---|---|---|---|---|

|  |  |  |  |  |  |  |  |

汇总表用到的 C 档格及失败项：

### 结论

- 锚点有没有漂移：vl 262.46（原 262.00，+0.2%）；q3 210.91（原 210.87，+0.0%）；q25 350.05（原 351.44，-0.4%）
- SMART 相对 12-04-b 的变化，以及来自哪里：主指标相对变化 -0.0177 到 0.0298。轮级接受量、树深和整轮耗时见上表。
- 表 2：ClearTree 相对最快对照的范围：+15.7%、+13.5%、+12.6%、+19.0%、+13.6%、+9.3%、+17.0%、+9.2%、+10.7%、+12.7%、+13.2%、+16.5%、+16.8%、+13.2%
- 表 1：ClearTree 相对最快对照的范围：+10.5%、+3.6%、+4.4%、+7.5%、+3.0%、+2.1%、+7.8%、+3.7%、+2.5%、+4.9%、+8.2%、+7.5%、+7.7%、+7.0%
- 固定 $(D_0,K_0)$ 用到 GSM8K：GSM8K 并发 1：分得开，主指标损失 0.1482；GSM8K 并发 4：分得开，主指标损失 0.0535
- 固定 $(D_0,K_0)$ 用到 HumanEval：HumanEval 并发 1：分得开，主指标损失 0.1577；HumanEval 并发 4：分得开，主指标损失 0.0944
- 未跑或停下的格及原因：无
