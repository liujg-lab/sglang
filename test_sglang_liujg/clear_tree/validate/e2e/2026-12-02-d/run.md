# ClearTree 消融 4

## 事先

- `2026-12-02-d` 在 `f47b9fe5b7fda50406f9af1243cee2dfb4107b30` 上跑消融 4。不改 ClearTree 实现，不改论文稿。脚本只从本场 `tools/` 执行。Target 整场启动一次。每一格都重新启动 Draft，冒烟通过后也停掉那个 Draft，01 不沿用它。
- Draft 是 RTX 3090 卡 0 上的 Qwen3-VL-2B-Instruct-W8A8-INT8，TP 1、page 1、`triton`/`triton_attn`、静态内存 0.6、容量 64。Target 是 NPU 卡 2 和 3 上的 Qwen3-VL-32B-Instruct，TP 2、page 128、`ascend`/`ascend_attn`、静态内存 0.8、容量 65。`--max-running-requests 4`，捕图 batch 1、2、4，`--clear-tree-width 8`。不传 `--clear-tree-widths` 和 `--clear-tree-ks`。两端都是 `--clear-tree-tau 0.5`、`--clear-tree-max-depth 8`、`--speculative-num-steps 8`。贪心，传 `--speculative-verify-mode greedy`。
- 两端打开账本、KV reuse，并设置 `SGLANG_CLEAR_AUTO_PREFIT=0`。Draft 另开 lookahead、`SGLANG_CLEAR_TARGET_BACKEND=npu`、接受比半衰期 1000、`SGLANG_CLEAR_FREEZE_W=1`、`SGLANG_CLEAR_FIXED_DEPTH=5`、`SGLANG_CLEAR_LOCK_K` 为本格 K，`SGLANG_CLEAR_BONUS_PREDICTION` 为该格的 0 或 1。并发 1 锁定 K=32，并发 4 锁定 K=16。Target 打开 FIA、update overlap 和图预热，`BAKED_KV=0`，lookahead 关闭，不设 bonus 和 `FIXED_DEPTH`。不设置 `INIT_W`、`STOP_PRESET_K`、`GROW_WHOLE_BATCH`、`PRICE_SCALE`、`WPAIR`、`PROBE_LAYER_WAIT`、`DEFER_CLOSE`、`FORK`，也不开 RPD。
- 同步代码后、启动 Target 前，在 Draft 机器上跑 `test_clear_tree_ledger.py` 和 `test_clear_tree_fit.py`。任何一个失败就停，不进冒烟。
- 拟合文件留在包目录，只记录 sha256，缺的记 `ABSENT`。不移动、不删除。全程不得出现 `prefit started` 或 `wrote fit file`，结束时 sha256 不变。`AUTO_PREFIT=0` 的就绪证据是参与 rank 的 `fit_state` 为 `failed`、`reason=auto_prefit_off`，加上捕图、图预热和 HTTP 200。tp 1 的未标注行算 rank 0。开关行必须是 `frozen=True init=flat stop=joint group=select rho=1.0 depth=5`。
- FIA、update overlap 和图预热的实现不在 ClearTree 包里。同步包之后，另把本提交的 `npu_graph_runner.py` 和 `sr_target_tree_fia.py` 装到 Target，结束时按备份恢复。上一场结束时这两份已经恢复成旧字节。
- 客户端在 NPU 容器里打 Target 的 HTTP。温度 0，速率 `inf`，超时 600 秒，`--flush-cache`，`--skip-metrics`。冒烟是调参集 `test_RSTeller_tune_101_150.json` 的第 1 条、预算 128。正式集是 `test_RSTeller_ar_qwen3-vl-32B.json` 的 100 条、预算 1024。flush 要看到 TP0 和 TP1 的 `Cache flushed successfully`，以及一次 HTTP 200。
- 冒烟没有 `spec_shape_mismatch`、接受 token 大于 0、未排除轮的 `k_mode` 为 `locked`、`k=32`、`b=1` 时 `w=8`、树深按下面的规则是 5，才继续。失败则停，不发正式流量。通过后停掉这个 Draft。正式按「完整重叠、关闭预计算、关闭预计算、完整重叠」先跑并发 1，再跑并发 4。
- 正式轮只计 `rids` 全部属于该格客户端 `response_meta_info.id`、未排除、且 `prefit` 不为真的 `d_round`。这些轮的 `k` 等于锁定值，`k_mode` 为 `locked`；`b=1` 时 `w=8`，`b>=2` 时 `w=4`。树深用 `e_rid.depth`：`depth_cap == 5` 的请求轮必须 `depth == 5`；`depth_cap < 5` 的单独列出，不记成停层失败。关闭组每轮 `bonus_ready_rids` 必须为空；`bonus_hit_rids` 若非空，只允许是该请求的首个 STEP。完整组至少有一轮 `bonus_ready_rids` 非空。`exclude_reason` 含 `target_fallback`，或日志出现 `spec_shape_mismatch`，停这一格。
- 按 12-01-d 的估算，预计算在并发 1 大约省 1.4%，在并发 4 接近 0。每组只跑两次，吞吐差多半落在两次运行的波动里。两组吞吐差小于同组两次之差时，记为「分不开」。结论主要看逐轮数据：发包后草稿端工作、命中和未命中时首次前向的中位数、`price_ms`。这几项每格有上千轮样本。
- 发包后草稿端工作取 `(t_post - t_send)` 的均值。`post_ms` 只覆盖回包后的记账收尾，不含末层等待和 bonus 前向，所以另记 `post_ms`、`close_ms` 和 `post_reply` 层耗时，不拿 `post_ms` 充当这一列。首次前向只用 `wall_us`。缺 `wall_us` 的轮不代入均值或中位数，轮数写进覆盖率。
- 完整重叠组的参数和 12-01-d 的 16、17 格相同（深度 5，K 分别为 32 和 16），只是固定深度的做法不同：那两格把 Draft 的深度参数设成 6，这一场用 `FIXED_DEPTH=5`。两者的主指标和平均接受量应当接近。如果明显偏离，先查固定深度这条路径，再解读消融结果。这条只当参照，不作为通过条件，因为两场隔了一天，机器状态不同。16 格是并发 1 的 Decode tok/s 59.290、每条请求接受 359.02 个 token；17 格是并发 4 的 Output tok/s (wall) 157.490、每条请求接受 345.80 个 token。
- 只停本场 session。清理后端口释放、卡 0 与卡 2/3 空闲、原隧道身份未变、拟合 sha256 未变。

| 轮次 | 阶段 | 并发 | 配置 | K | 条数 | 预算 | 第几次 |
|---|---|---:|---|---:|---:|---:|---:|
| 00 | 冒烟 | 1 | 完整重叠 | 32 | 1 | 128 | 1 |
| 01 | 正式 | 1 | 完整重叠 | 32 | 100 | 1024 | 1 |
| 02 | 正式 | 1 | 关闭预计算 | 32 | 100 | 1024 | 1 |
| 03 | 正式 | 1 | 关闭预计算 | 32 | 100 | 1024 | 2 |
| 04 | 正式 | 1 | 完整重叠 | 32 | 100 | 1024 | 2 |
| 05 | 正式 | 4 | 完整重叠 | 16 | 100 | 1024 | 1 |
| 06 | 正式 | 4 | 关闭预计算 | 16 | 100 | 1024 | 1 |
| 07 | 正式 | 4 | 关闭预计算 | 16 | 100 | 1024 | 2 |
| 08 | 正式 | 4 | 完整重叠 | 16 | 100 | 1024 | 2 |

第一次启动在 Target 图预热完成后、发出任何请求之前停下：`client()` 对已经建好的 `raw/00` 再次 `mkdir`，得到 `File exists`。该次没有客户端流量。驱动改为 `mkdir(exist_ok=True)` 后重新冻结清单，共享文件按同一提交重新装上，再从头跑 00–08。中止现场留在 `raw/00-aborted-before-request/`。

## 结果

**通过。** 预检单测通过。冒烟接受 token 大于 0。正式 8 格都是 100 条，每格冷启动 Draft。正式轮的 `k_mode` 为 `locked`，宽度按平表，`depth_cap == 5` 的请求轮深度是 5。
主指标：并发 1 是 Decode tok/s，并发 4 是 Output tok/s (wall)。发包后草稿端工作是 `(t_post - t_send)` 的均值。首次前向只用 `wall_us`。

| 轮次 | 并发 | 配置 | 主指标 | 发包后工作 ms | 未就绪 | 首次前向 ms | 覆盖 | 命中时中位 | 未命中时中位 | 命中率 | 跳过率 | price_ms | 行容量限深 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 01 | 1 | 完整重叠 第1次 | 59.50 | 12.94 | 0.1% | 3.51 | 100.0% | 2.17 | 4.29 | 45.7% | 45.3% | 70.97 | 无 |
| 02 | 1 | 关闭预计算 第1次 | 57.72 | 3.79 | 0.0% | 4.40 | 100.0% | — | — | 不适用 | 不适用 | 73.13 | 无 |
| 03 | 1 | 关闭预计算 第2次 | 57.66 | 3.80 | 0.0% | 4.40 | 100.0% | — | — | 不适用 | 不适用 | 73.21 | 无 |
| 04 | 1 | 完整重叠 第2次 | 59.02 | 13.46 | 0.3% | 3.58 | 100.0% | 2.25 | 4.32 | 45.7% | 45.3% | 71.54 | 无 |
| 05 | 4 | 完整重叠 第1次 | 158.75 | 17.71 | 0.7% | 4.99 | 100.0% | 3.63 | 4.76 | 42.1% | 3.8% | 88.23 | 无 |
| 06 | 4 | 关闭预计算 第1次 | 160.44 | 2.99 | 2.7% | 4.85 | 100.0% | — | — | 不适用 | 不适用 | 87.59 | 无 |
| 07 | 4 | 关闭预计算 第2次 | 160.05 | 2.97 | 2.5% | 4.83 | 100.0% | — | — | 不适用 | 不适用 | 87.64 | 无 |
| 08 | 4 | 完整重叠 第2次 | 159.10 | 17.46 | 0.8% | 4.91 | 100.0% | 3.84 | 4.73 | 42.1% | 3.8% | 88.02 | 无 |

两次的均值：

| 并发 | 配置 | 发包后工作 ms | 未就绪 | 首次前向 ms | 命中率 | 跳过率 | price_ms | 主指标 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 关闭预计算 | 3.80 | 0.0% | 4.40 | 不适用 | 不适用 | 73.17 | 57.69 |
| 1 | 完整重叠 | 13.20 | 0.2% | 3.55 | 45.7% | 45.3% | 71.25 | 59.26 |
| 4 | 关闭预计算 | 2.98 | 2.6% | 4.84 | 不适用 | 不适用 | 87.61 | 160.25 |
| 4 | 完整重叠 | 17.59 | 0.8% | 4.95 | 42.1% | 3.8% | 88.13 | 158.93 |

- 并发 1 的 Decode tok/s 差是 1.57，同组两次之差的较大值是 0.48，记为「分得开」。
- 并发 1 的完整重叠组主指标 59.26，12-01-d 参照是 59.29，相对差 -0.1%。每条请求接受 359.02 个 token，参照是 359.02。这只是参照，不是通过条件。
- 并发 4 的 Output tok/s (wall) 差是 1.32，同组两次之差的较大值是 0.39，记为「分得开」。
- 并发 4 的完整重叠组主指标 158.93，12-01-d 参照是 157.49，相对差 0.9%。每条请求接受 342.86 个 token，参照是 345.80。这只是参照，不是通过条件。

`post_ms` 和 `close_ms` 是正式轮均值，不拿来代替发包后工作。并发 1 关闭组是 0.36 ms 和 0.54 ms，完整组是 0.31 ms 和 0.47 ms。并发 4 关闭组是 0.42 ms 和 0.73 ms，完整组是 0.37 ms 和 0.63 ms。正式轮的 `d_layer` 里没有 `post_reply` 为真的样本，所以 post-reply 层耗时没有均值。

Draft 拟合 `clear_tree_fit.json` 的 sha256 是 `fbb8b8230685936021b4a720ddad5b56b105c677f63f65db86889558f53fdfa6`，Target 侧为 `ABSENT`。全程没有 `prefit started` 或 `wrote fit file`。
