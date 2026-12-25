# 主表并发 1 最小两格的重复运行：ClearTree 与 OPT-Tree

## 事先

- 要回答的问题：主表并发 1 下 ClearTree 领先最少的两格，在同一场里交替重复之后，还能不能和 OPT-Tree 分开。

  | 段 | 模型 | 负载 | 条数 | 主表 ClearTree | 主表 OPT-Tree | 主表提升 |
  |---|---|---|---:|---:|---:|---:|
  | vl | Qwen3-VL-2B/32B | WaterCaption | 100 | 57.13（`2026-12-14-f` 的 42） | 55.95（`2026-12-02-e` 的 18） | 2.1% |
  | q3 | Qwen3-0.6B/32B | MT-Bench | 80 | 70.73（`2026-12-15-a` 的 03） | 69.02（`2026-12-02-e` 的 39） | 2.5% |

- 为什么要测：主表每格只跑一次，两种方法又隔了约两周。论文 4.2 写明重复运行的波动约 1%–2%，和这两格的提升接近，摘要却写「2.1–10.5%」。更早的 ClearTree 实现（`2026-12-05-b`）在这两格上是 55.31 和 68.90，和 OPT-Tree 差不多，所以分不开是可能的结果。
- 本场不覆盖：
  - 不重测主表其余各格，不测并发 4，不测其他基线。
  - 不重新选 OPT-Tree 的 $(N,\tau)$，也不改 ClearTree 的任何开关。
  - 不替换主表的数。主表保持每格一次，本场均值在正文另外报告。
- 顺序：每段 8 次，按 C、O、O、C、C、O、O、C 排（C 是 ClearTree，O 是 OPT-Tree）。前 4 次和后 4 次各含两次 C、两次 O，缓慢漂移对两种方法的影响大致抵消。先跑 vl，再跑 q3。

### 代码与拟合

- 两种方法都在当前代码上跑。`git rev-parse HEAD:python` 必须是 `4da8131b5e1d31142999144e16086df1d7e14ae8`，与 `2026-12-14-f` 的 `e05ade697a` 相同。`python/` 不能有未提交的改动。
- OPT-Tree 主表用的是 `5b1039a10`。从它到现在，`opt_tree_remote` 和 `standalone_remote` 两个包没有改动。共用文件改了五个：`triton_backend.py`、`vocab_parallel_embedding.py`、`cuda_graph_runner.py`、`scheduler.py`、`spec_info.py`。读代码看，新增分支只在 ClearTree 或 Draft 的 TP 大于 1 时生效，OPT-Tree 在本场走不到。这一点没有实测，所以本场的 OPT-Tree 均值也会和主表的 55.95、69.02 对照。
- NPU 上的代码：
  - ClearTree 包、`scheduler.py`、`spec_info.py`、`npu_graph_runner.py` 和 `sr_target_tree_fia.py` 由 `sync` 装入，做法同 `2026-12-16-c`。后四个文件在结束时恢复。
  - `opt_tree_remote`、`standalone_remote`、`server_args.py` 和 `ascend_backend.py` 只核对，不写入。与本机不同就停，差异写在 `raw/sync/npu-tree-*.json`。其他文件的差异只记录。
- ClearTree 复用主表的贪心拟合，不重新预拟合。OPT-Tree 不读这个文件，它整段留在 Draft 包目录里。

  | 段 | 来源 | sha256 |
  |---|---|---|
  | vl | `2026-12-14-f/raw/00/clear_tree_fit.json` | `6bfa7bd0f3ea59b9871cf7451562ce606d89b46b2e2e5d268bed12c7cb468a84` |
  | q3 | `2026-12-15-a/raw/q3/00/clear_tree_fit.json` | `c7bbd90600a913be7a5557e445ac13b52c4bef48eb6aaa3fc24777b3af7ad0db` |

- 脚本以 `2026-12-16-c/tools/` 为底。`server.sh` 只保留主表的 `main` 组；`server-opt.sh` 的参数和环境变量取自 `2026-12-02-e` 的 `start-draft.sh` 和 `start-target.sh`。

### 部署

- 两种方法相同：Draft 在 RTX 3090 卡 0，TP 1，page 1，`triton`，静态内存 0.6；Target 用 NPU 卡 2、3，TP 2，page 128，`ascend`，静态内存 0.8。`--max-running-requests 4`，捕图 batch 1、2、4。贪心验证。RPC 直接走 `localhost:30019`，不接时延代理。Target 打开 FIA、update overlap 和图预热，`BAKED_KV=0`。
- C：账本、KV reuse、bonus、Draft lookahead、`SGLANG_CLEAR_W_CPG=1`、接受比半衰期 1000，在线选宽和在线选 $K$ 都打开。Target 设 `SGLANG_CLEAR_AUTO_PREFIT=0`。
- O：$N=16$，深度上限 10，Draft 的 $\tau=0.6$，Target 的 `--opt-tree-tau` 保持 0.3（Target 不读它）。Draft 设 `SGLANG_OPT_DRAFT_LOOKAHEAD=1`、`SGLANG_OPT_TREE_KV_REUSE=1`。两段的取值相同，都是 `2026-12-02-e` 为该模型并发 1 选出的。
- 每次运行都重启 Draft。换方法时 Target 也重启，每段计划启动 5 次（C｜OO｜CC｜OO｜C）。主表的 OPT-Tree 同一组参数跑完六个或四个负载才重启 Draft，本场更严。
- 客户端与主表相同：在 NPU 容器里请求 Target，温度 0，速率 `inf`，并发 1，最多 1024 个 token。先预热第一条，再清缓存，两步都不计时。

### 放行与验收

- Target 每次启动：
  - 捕图出现 batch 1、2、4；`Target verify graph warmup complete` 恰好一行。O 必须是 `baked=0 tree=15`；C 的图数等于捕到的验证形状数乘以 5 个 KV 桶。
  - C 的两个 rank 都报 `fit_state` 为 ready，没有预拟合，也没有写拟合文件。
  - 从 `/server_info` 读回的算法、模型、TP、page 和投机参数与上文一致。
- Draft 每次启动：C 的开关行、宽度和 $K$ 候选、`ntpb_options` 与 `2026-12-16-c` 的 M 组相同，W-CPG 就绪行恰好一行。O 的就绪行是 `width=16 max_depth=10 tau=0.6`，并核对 `/server_info`。
- 每次运行：请求全部成功；fallback 为 0；没有 `spec_shape_mismatch`；清缓存有一次 HTTP 200，TP0 和 TP1 各一行成功。C 另做逐轮检查和 `check_wcpg_widths.py`。O 要求接受的草稿 token 数大于 0。

### 出错处理

- A 档，停本段：代码、拟合或启动参数对不上；C 出现预拟合；Target 启动失败或 1 小时不就绪；本段 Target 已启动 8 次；连续 3 次作废。服务能停干净就接着跑下一段，停不干净就全场停。
- B 档，本次作废：Draft 启动失败；客户端报错、条数不足、有 fallback 或清缓存没有确认；`spec_shape_mismatch`。作废后**立刻**原位补跑一次，编号写成 `NNr`，顺序不变。补跑也作废，该位置记「未跑」。
- C 档，数据保留：只有 C 的逐轮检查不通过。照常进入均值，并在结果里注明。
- 不因为数字难看而作废或补跑。

### 判定规则

开跑前定下，看到数字后不改。`tools/compare.py` 按它计算。主指标是客户端 CSV 的 Decode tok/s，与主表并发 1 相同。

1. $T_C$、$T_O$ 是各 4 次的等权平均，提升是 $T_C/T_O-1$。
2. 组内波动是每组的（最大值 − 最小值）/均值，两组取较大者。
3. 提升的绝对值大于组内波动，**并且**前 4 次和后 4 次各自算出的提升同号，才记分得开。否则记「分不开」。
4. 八次不齐就不判。

按独立正态噪声模拟（每种情形 4 万次）：

| 单次运行的标准差 | 实际没有差别时误判分得开 | 实际差 2.1% 时判出分得开 |
|---:|---:|---:|
| 0.3% | 1.1% | 100% |
| 0.5% | 1.0% | 93% |
| 0.8% | 1.1% | 54% |

以往并发 1 的重复运行，组内极差不超过约 1.1%，大致对应标准差 0.5%。

### 结果怎么写进论文

| 结果 | 4.2 | 摘要和引言 |
|---|---|---|
| 两格都是 ClearTree 更快 | 去掉「只略高于波动」一句，改写成两格各交替重复 4 次的均值和提升 | 保留「2.1–10.5%」 |
| 有一格分不开 | 写明该格与 OPT-Tree 持平，给出 4 次均值；其余组合更快 | 改用几何平均：并发 1 平均高 5.7%，并发 4 平均高 13.8%。去掉「每种组合都更快」 |
| 有一格是 OPT-Tree 更快 | 照实写该格 ClearTree 较慢和慢多少 | 同上 |

两个几何平均是主表 14 个组合相对各自最快跨机投机基线的提升。表 1 的数字不因本场改动。

### 估计耗时

约 7 小时，补跑不计入。

| 段 | 生成 | 启动 Target（5 次，每次约 15 分） | 重启 Draft（8 次，每次约 3 分） | 合计 |
|---|---:|---:|---:|---:|
| vl | 78 分 | 75 分 | 24 分 | 约 3.0 时 |
| q3 | 142 分 | 75 分 | 24 分 | 约 4.0 时 |

时间不够时可以只跑完 vl，中断后按下面的办法续跑 q3。

### 怎么跑

在 Draft 主机的仓库目录里执行，工作区要先有本场目录。根盘紧张。Draft 日志、Target 日志、flush 摘录和客户端 JSONL/CSV/stdout 放到 `/home_18T/liujg/tmp/ct-2026-12-24-b`，场次 `raw/` 里留超链接。客户端产物从工作区挪到溢出目录时用跨文件系统移动，不用 `rename`。本场接在 `2026-12-24-a` 之后；那场停在 vl/01，客户端输出不拼进本场。

1. 确认 `meta.json` 的 `commit` 等于 `git rev-parse HEAD`。如果先提交了本场脚本，HEAD 会变，要改成新值。冻结以后不能再改 `meta.json` 和 `tools/`。
2. 准备环境变量，值不写进仓库：
   - `CT_WORK`：两端都还不存在的绝对路径，例如 `/tmp/ct-2026-12-24-b`。
   - `CT_REMOTE`、`CT_SSH_SOCKET`：NPU 主机的登录名和已经认证的 SSH 控制 socket。脚本不新建连接。
   - `CT_RPC_ADDR=localhost`、`CT_RPC_PORT=30019`、`CT_HTTP_ADDR=127.0.0.1`。
   - `CT_DRAFT_*` 和 `CT_TARGET_*`：`CONTAINER`、`ROOT`、`MODEL`、`DEVICE`、`HTTP_PORT`、`TUNNEL`。`TUNNEL` 是本端已有 `ssh -N` 的宿主机 pid。`MODEL` 和 `DEVICE` 必须有值，运行时由 `meta.json` 覆盖。
3. 依次执行：

```bash
T=test_sglang_liujg/clear_tree/validate/e2e/2026-12-24-b/tools
python3 -B $T/staging_reuse.py freeze
python3 -B $T/execute.py setup
python3 -B $T/execute.py sync
nohup python3 -B $T/execute.py run > /home_18T/liujg/tmp/ct-2026-12-24-b-run.log 2>&1 &
```

4. `run` 正常结束时会停掉本场服务，恢复 NPU 上的四个共用文件，写 `summary.json`，并封存 `raw/`。
5. `run` 中途停下时，本场服务也会停掉，但 NPU 文件不恢复，`raw/` 不封存。
   - 续跑：排除原因后再执行一次 `run`。已完成的位置会跳过，没跑完的改名保留。续跑的位置和前面隔了一段时间，要在结果里注明。
   - 不续跑：执行 `python3 -B $T/execute.py restore`，再执行 `python3 -B $T/seal.py`。

不新建、不杀掉 `ssh -N`，不执行 `sudo tc`。只停本场启动的进程。

### 试验表

| 轮次 | 段 | 配置 | 负载 | 并发 | 条数 | 第几次 | 阶段 |
|---|---|---|---|---:|---:|---:|---|
| 01 | vl | ClearTree | WaterCaption | 1 | 100 | 1 | 正式 |
| 02 | vl | OPT-Tree | WaterCaption | 1 | 100 | 1 | 正式 |
| 03 | vl | OPT-Tree | WaterCaption | 1 | 100 | 2 | 正式 |
| 04 | vl | ClearTree | WaterCaption | 1 | 100 | 2 | 正式 |
| 05 | vl | ClearTree | WaterCaption | 1 | 100 | 3 | 正式 |
| 06 | vl | OPT-Tree | WaterCaption | 1 | 100 | 3 | 正式 |
| 07 | vl | OPT-Tree | WaterCaption | 1 | 100 | 4 | 正式 |
| 08 | vl | ClearTree | WaterCaption | 1 | 100 | 4 | 正式 |
| 09 | q3 | ClearTree | MT-Bench | 1 | 80 | 1 | 正式 |
| 10 | q3 | OPT-Tree | MT-Bench | 1 | 80 | 1 | 正式 |
| 11 | q3 | OPT-Tree | MT-Bench | 1 | 80 | 2 | 正式 |
| 12 | q3 | ClearTree | MT-Bench | 1 | 80 | 2 | 正式 |
| 13 | q3 | ClearTree | MT-Bench | 1 | 80 | 3 | 正式 |
| 14 | q3 | OPT-Tree | MT-Bench | 1 | 80 | 3 | 正式 |
| 15 | q3 | OPT-Tree | MT-Bench | 1 | 80 | 4 | 正式 |
| 16 | q3 | ClearTree | MT-Bench | 1 | 80 | 4 | 正式 |

## 结果

16 格都通过。`tools/compare.py` 打印如下。

| 轮次 | 段 | 配置 | Decode tok/s | Output tok/s (wall) | MAL | 输出 token | Target 第几次启动 | 验收 |
|---|---|---|---:|---:|---:|---:|---:|---|
| 01 | vl | C | 56.50 | 51.00 | 4.49 | 29635 | 1 | 通过 |
| 02 | vl | O | 56.08 | 50.71 | 4.01 | 29535 | 2 | 通过 |
| 03 | vl | O | 55.88 | 50.50 | 4.01 | 29535 | 2 | 通过 |
| 04 | vl | C | 56.75 | 51.15 | 4.50 | 29345 | 3 | 通过 |
| 05 | vl | C | 56.53 | 51.05 | 4.49 | 29706 | 3 | 通过 |
| 06 | vl | O | 55.76 | 50.43 | 4.01 | 29535 | 4 | 通过 |
| 07 | vl | O | 55.61 | 50.28 | 4.01 | 29535 | 4 | 通过 |
| 08 | vl | C | 56.78 | 51.22 | 4.48 | 29474 | 5 | 通过 |
| 09 | q3 | C | 71.71 | 71.38 | 4.74 | 72508 | 1 | 通过 |
| 10 | q3 | O | 68.63 | 68.35 | 4.10 | 73029 | 2 | 通过 |
| 11 | q3 | O | 68.47 | 68.19 | 4.10 | 73029 | 2 | 通过 |
| 12 | q3 | C | 71.47 | 71.14 | 4.72 | 71431 | 3 | 通过 |
| 13 | q3 | C | 70.87 | 70.55 | 4.68 | 72194 | 3 | 通过 |
| 14 | q3 | O | 68.89 | 68.58 | 4.10 | 73029 | 4 | 通过 |
| 15 | q3 | O | 68.40 | 68.11 | 4.10 | 73029 | 4 | 通过 |
| 16 | q3 | C | 71.16 | 70.83 | 4.68 | 72061 | 5 | 通过 |

| 段 | ClearTree 均值 | OPT-Tree 均值 | 相对提升 | 组内波动 | 前半 | 后半 | 判定 | C 档格 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| vl | 56.64 | 55.83 | +1.45% | 0.84% | +1.15% | +1.74% | ClearTree 更快 | 无 |
| q3 | 71.30 | 68.60 | +3.94% | 1.18% | +4.43% | +3.45% | ClearTree 更快 | 无 |

- 与主表的对照（两种方法各自的 4 次均值除以主表的数减 1）：vl 的 ClearTree 为 56.64/57.13−1 = −0.86%，OPT-Tree 为 55.83/55.95−1 = −0.21%；q3 的 ClearTree 为 71.30/70.73−1 = +0.81%，OPT-Tree 为 68.60/69.02−1 = −0.61%。
- 出错与补跑记录：无作废，无 `NNr`，无 C 档。`2026-12-24-a` 停在 vl/01，本场没有拼接那场的客户端输出。
- 写进论文的是上面哪一行：两格都是 ClearTree 更快。4.2 去掉「只略高于波动」一句，改写成两格各交替重复 4 次的均值和提升；摘要和引言保留「2.1–10.5%」。本场不改稿。表 1 的数字不因本场改动。
- 总结：同一场交替重复之后，主表并发 1 领先最少的两格仍然和 OPT-Tree 分得开，两段都是 ClearTree 更快。vl 的提升是 +1.45%，小于主表的 2.1%；q3 的提升是 +3.94%，大于主表的 2.5%。
