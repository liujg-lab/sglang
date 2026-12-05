# ClearTree 整批同进同停

## 事先

- `2026-12-05-b` 在当前 ClearTree 上测三对模型。运行时锁定 `a63616003337569a9dce28004131760b9b128721`。只跑 Greedy。停层用当前默认的整批同进同停：不设 `SGLANG_CLEAR_GROUP_SELECT`，也不设已删除的 `SGLANG_CLEAR_GROW_WHOLE_BATCH`。放行摘录包含 `ablation switches`。放行前 Draft 必须有且只有一行 `group=whole_batch` 的消融开关记录，出现 `group=select` 则不发正式请求。在线选宽保持打开。一格一次，不是 ABAB，也不是同一条件的重复。
- 和 `2026-12-01-a` 的差别只在停层规则，以及 Qwen3-VL 多跑 RSTeller、WaterCaption。那场不设停层开关时是批内选组。本场按当前计划现算的拟合指纹是 `86bbf641`。
- 档宽保持默认 1.5，接受比半衰期 1000。不设置 `SGLANG_CLEAR_ACCEPT_BIN_WIDTH`、`SGLANG_CLEAR_ACCEPT_PER_REQUEST`、`SGLANG_CLEAR_GAIN_RATIO`、`SGLANG_CLEAR_AUTO_PREFIT`、`SGLANG_CLEAR_FREEZE_W`、`SGLANG_CLEAR_INIT_W`、`SGLANG_CLEAR_STOP_PRESET_K`、`SGLANG_CLEAR_LOCK_K` 或 `SGLANG_CLEAR_PRICE_SCALE`。账本、bonus、KV reuse 在两端打开。只有 Draft 打开 lookahead。
- Draft 都是 RTX 3090 卡 0、TP1、page 1、triton、静态内存 0.6。VL Draft 再加 `triton_attn`。Target 都是 page 128、ascend、ascend_attn、静态内存 0.8、最大请求数 4、捕图 batch 1/2/4。两个 32B 用卡 2 和 3、tp 2。Qwen2.5-14B-Instruct 只用卡 2、tp 1。宽度 8，τ=0.5，最大树深度 10，steps 10。容量仍是 Draft 64、Target 65。候选省略，用默认 2 4 8 16 32 64。
- 每对模型冷启动并重新预拟合一次。Qwen3-VL 随后十二格不重启，另外两对各八格不重启。换模型才停再起。每对启动前包里不能有 `clear_tree_fit*.json`。同步前已有的文件移到 `raw/sync/prior-fits/`，没有的记 `ABSENT`。放行条件是 Greedy 和 RPD 路径都打过一次 `no fit file`，Target 有一次 `prefit driver finished state=ready`，Draft 只写一次 `clear_tree_fit.json`，捕图 batch 1/2/4 都出现，并且整批开关行成立。预热键数按当场形状和 KV bucket 现算。一块结束后把这份拟合移出包目录，下一块才能重新预拟合。
- GSM8K、Alpaca、HumanEval 各 100 条，MT-bench 第一轮 80 条。Qwen3-VL 在每个并发的四个文本集之后再跑 RSTeller、WaterCaption，各 100 条，不另调参、不另预拟合。温度 0，预算 1024，速率 `inf`，超时 600 秒。文本集不加 `--skip-metrics`。RSTeller 和 WaterCaption 加 `--skip-metrics`，不跑 BLEU/ROUGE。GSM8K 准确率留在 CSV，不作为通过条件。每格客户端预热第一条，然后 `--flush-cache`。预热和 flush 不计入正式 wall。请求在 NPU 容器里发往 `127.0.0.1:30000`。图文数据用 NPU 路径：RSTeller 的 `test_RSTeller_ar_qwen3-vl-32B.json` 和 `/mnt/user/liujg/Downloads/test_RSTeller`，WaterCaption 的 `test_WaterCaption_ar_qwen3-vl-32B.json` 和 `/mnt/user/liujg/Downloads/test_WaterCaption`。

| 轮次 | 数据集 | 模型 | 并发 | 条数 | 第几次 | 阶段 |
|---|---|---|---:|---:|---:|---|
| 01 | GSM8K | Qwen3-VL-32B-Instruct | 1 | 100 | 1 | 正式 |
| 02 | Alpaca | Qwen3-VL-32B-Instruct | 1 | 100 | 1 | 正式 |
| 03 | MT-bench | Qwen3-VL-32B-Instruct | 1 | 80 | 1 | 正式 |
| 04 | HumanEval | Qwen3-VL-32B-Instruct | 1 | 100 | 1 | 正式 |
| 05 | RSTeller | Qwen3-VL-32B-Instruct | 1 | 100 | 1 | 正式 |
| 06 | WaterCaption | Qwen3-VL-32B-Instruct | 1 | 100 | 1 | 正式 |
| 07 | GSM8K | Qwen3-VL-32B-Instruct | 4 | 100 | 1 | 正式 |
| 08 | Alpaca | Qwen3-VL-32B-Instruct | 4 | 100 | 1 | 正式 |
| 09 | MT-bench | Qwen3-VL-32B-Instruct | 4 | 80 | 1 | 正式 |
| 10 | HumanEval | Qwen3-VL-32B-Instruct | 4 | 100 | 1 | 正式 |
| 11 | RSTeller | Qwen3-VL-32B-Instruct | 4 | 100 | 1 | 正式 |
| 12 | WaterCaption | Qwen3-VL-32B-Instruct | 4 | 100 | 1 | 正式 |
| 13 | GSM8K | Qwen3-32B | 1 | 100 | 1 | 正式 |
| 14 | Alpaca | Qwen3-32B | 1 | 100 | 1 | 正式 |
| 15 | MT-bench | Qwen3-32B | 1 | 80 | 1 | 正式 |
| 16 | HumanEval | Qwen3-32B | 1 | 100 | 1 | 正式 |
| 17 | GSM8K | Qwen3-32B | 4 | 100 | 1 | 正式 |
| 18 | Alpaca | Qwen3-32B | 4 | 100 | 1 | 正式 |
| 19 | MT-bench | Qwen3-32B | 4 | 80 | 1 | 正式 |
| 20 | HumanEval | Qwen3-32B | 4 | 100 | 1 | 正式 |
| 21 | GSM8K | Qwen2.5-14B-Instruct | 1 | 100 | 1 | 正式 |
| 22 | Alpaca | Qwen2.5-14B-Instruct | 1 | 100 | 1 | 正式 |
| 23 | MT-bench | Qwen2.5-14B-Instruct | 1 | 80 | 1 | 正式 |
| 24 | HumanEval | Qwen2.5-14B-Instruct | 1 | 100 | 1 | 正式 |
| 25 | GSM8K | Qwen2.5-14B-Instruct | 4 | 100 | 1 | 正式 |
| 26 | Alpaca | Qwen2.5-14B-Instruct | 4 | 100 | 1 | 正式 |
| 27 | MT-bench | Qwen2.5-14B-Instruct | 4 | 80 | 1 | 正式 |
| 28 | HumanEval | Qwen2.5-14B-Instruct | 4 | 100 | 1 | 正式 |

## 结果

**通过。** 28/28 格、2680/2680 请求成功，响应 ID 全部唯一，无 fallback。每格客户端预热后的 flush 都由当场门禁确认。三对模型各冷启动并重新预拟合一次。Qwen3-VL 十二格不重启，另外两对各八格不重启。GSM8K 准确率留在各格 CSV，不作为通过条件。吞吐是正式 wall 上的 Output tok/s。

| 轮次 | 数据集 | 模型 | 并发 | 成功 | 输出 token | 正式 wall (s) | 吞吐 (tok/s) | 接受 token / Draft token |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 01 | GSM8K | Qwen3-VL-32B-Instruct | 1 | 100/100 | 13,561 | 151.088 | 89.755 | 12,048 / 13,648 = 88.28% |
| 02 | Alpaca | Qwen3-VL-32B-Instruct | 1 | 100/100 | 33,271 | 489.402 | 67.983 | 26,900 / 52,280 = 51.45% |
| 03 | MT-bench | Qwen3-VL-32B-Instruct | 1 | 80/80 | 40,461 | 566.878 | 71.375 | 33,018 / 60,504 = 54.57% |
| 04 | HumanEval | Qwen3-VL-32B-Instruct | 1 | 100/100 | 53,388 | 564.907 | 94.508 | 46,763 / 54,984 = 85.05% |
| 05 | RSTeller | Qwen3-VL-32B-Instruct | 1 | 100/100 | 45,785 | 776.492 | 58.964 | 35,394 / 84,384 = 41.94% |
| 06 | WaterCaption | Qwen3-VL-32B-Instruct | 1 | 100/100 | 29,484 | 589.254 | 50.036 | 23,305 / 50,744 = 45.93% |
| 07 | GSM8K | Qwen3-VL-32B-Instruct | 4 | 100/100 | 13,439 | 60.706 | 221.379 | 11,681 / 15,504 = 75.34% |
| 08 | Alpaca | Qwen3-VL-32B-Instruct | 4 | 100/100 | 33,623 | 188.207 | 178.649 | 25,852 / 63,312 = 40.83% |
| 09 | MT-bench | Qwen3-VL-32B-Instruct | 4 | 80/80 | 39,736 | 209.775 | 189.422 | 30,829 / 71,928 = 42.86% |
| 10 | HumanEval | Qwen3-VL-32B-Instruct | 4 | 100/100 | 52,609 | 208.769 | 251.997 | 45,224 / 60,808 = 74.37% |
| 11 | RSTeller | Qwen3-VL-32B-Instruct | 4 | 100/100 | 46,285 | 285.363 | 162.197 | 33,579 / 102,624 = 32.72% |
| 12 | WaterCaption | Qwen3-VL-32B-Instruct | 4 | 100/100 | 30,117 | 269.276 | 111.844 | 22,244 / 64,032 = 34.74% |
| 13 | GSM8K | Qwen3-32B | 1 | 100/100 | 42,601 | 452.841 | 94.075 | 36,916 / 47,368 = 77.93% |
| 14 | Alpaca | Qwen3-32B | 1 | 100/100 | 77,743 | 1,177.336 | 66.033 | 60,720 / 137,920 = 44.03% |
| 15 | MT-bench | Qwen3-32B | 1 | 80/80 | 71,612 | 1,044.229 | 68.579 | 56,531 / 121,808 = 46.41% |
| 16 | HumanEval | Qwen3-32B | 1 | 100/100 | 100,320 | 1,278.011 | 78.497 | 82,652 / 142,808 = 57.88% |
| 17 | GSM8K | Qwen3-32B | 4 | 100/100 | 43,551 | 183.457 | 237.391 | 36,577 / 57,920 = 63.15% |
| 18 | Alpaca | Qwen3-32B | 4 | 100/100 | 78,206 | 435.457 | 179.595 | 57,558 / 166,688 = 34.53% |
| 19 | MT-bench | Qwen3-32B | 4 | 80/80 | 71,448 | 383.898 | 186.112 | 53,544 / 144,072 = 37.16% |
| 20 | HumanEval | Qwen3-32B | 4 | 100/100 | 100,869 | 499.104 | 202.100 | 79,393 / 172,960 = 45.90% |
| 21 | GSM8K | Qwen2.5-14B-Instruct | 1 | 100/100 | 15,059 | 126.223 | 119.305 | 13,288 / 15,208 = 87.38% |
| 22 | Alpaca | Qwen2.5-14B-Instruct | 1 | 100/100 | 22,221 | 254.677 | 87.252 | 17,818 / 35,904 = 49.63% |
| 23 | MT-bench | Qwen2.5-14B-Instruct | 1 | 80/80 | 28,205 | 300.808 | 93.764 | 23,041 / 42,064 = 54.78% |
| 24 | HumanEval | Qwen2.5-14B-Instruct | 1 | 100/100 | 40,236 | 312.010 | 128.957 | 35,303 / 39,808 = 88.68% |
| 25 | GSM8K | Qwen2.5-14B-Instruct | 4 | 100/100 | 15,187 | 54.156 | 280.431 | 12,990 / 18,496 = 70.23% |
| 26 | Alpaca | Qwen2.5-14B-Instruct | 4 | 100/100 | 22,636 | 100.480 | 225.279 | 17,281 / 43,504 = 39.72% |
| 27 | MT-bench | Qwen2.5-14B-Instruct | 4 | 80/80 | 28,007 | 115.421 | 242.651 | 22,025 / 48,624 = 45.30% |
| 28 | HumanEval | Qwen2.5-14B-Instruct | 4 | 100/100 | 40,129 | 119.891 | 334.712 | 34,435 / 45,904 = 75.02% |

- **停层：** 三块 Draft 各打一次 `[CLEAR] ablation switches frozen=False init=flat stop=joint group=whole_batch rho=1.0 depth=online`。没有 `group=select`。
- **预拟合：** 三块各写一次 `clear_tree_fit.json`，都是 schema 5、指纹 `86bbf641`、90 个 H 格、18 个层格，`max_depth` 为 10。VL 的 sha256 是 `48aec15af7968f7b1c8c28c0ae49d0c40d4f13170b75fe8b1d160c6778db90f5`，Qwen3-32B 是 `41e94bb4c96ac266655581c0143f6abae41d28ced2a14cbb90821bd087e493d6`，Qwen2.5-14B 是 `e34ad7b4415eae4032df73173ce5e581b5e1445f77777f035370d1e2f6b8e9cc`。每块 Target 都有一次 `prefit driver finished state=ready`。一块结束后该文件移出包目录，下一块才重新预拟合。
- **分档：** 每块 Draft 只打一次 `[CLEAR] accept ratio binned by tree mass, width 1.5`。VL 正式轮 86,158 条 `e_rid`，`c_key` 从 0.139 到 9.000，档号 0 到 6。Qwen3-32B 正式轮 123,978 条，`c_key` 从 0.093 到 9.000，档号 0 到 6。Qwen2.5-14B 正式轮 35,651 条，`c_key` 从 0.108 到 9.000，档号 0 到 5。
- **Bonus：** Draft rank 0 的窗口都收到 idle 收尾。VL 是 forwards=54,503、requests=90,955、graph=54,503、eager=0。Qwen3-32B 是 forwards=76,644、requests=128,706、graph=76,644、eager=0。Qwen2.5-14B 是 forwards=23,877、requests=39,798、graph=23,877、eager=0。
- **图预热：** 三块都是 `baked=0`、`tree=90`，与当场非解码验证形状乘 KV bucket 的现算键数一致。预热分别是 11.648 秒、10.913 秒和 2.888 秒。Draft/Target 捕图分别为 38/21 个形状，batch 1/2/4；Draft 的 batch 4 不含 ntpb 65。
- **Flush：** 两个 tp 2 的 Target，VL 是 TP0 与 TP1 各 12 次 `Cache flushed successfully`，HTTP 200 也是 12 次；Qwen3-32B 是各 8 次。Qwen2.5-14B 是 tp 1，八格 flush 都有未带 TP 前缀的 `Cache flushed successfully`，按 rank 0 计 8 次，HTTP 200 也是 8 次。
- **清理：** 三块结束时若干 `/proc` 已消失，按退出处理。端口、设备和原隧道身份回到预检基线。Target 两份共享文件已按备份恢复。包目录里不再有 `clear_tree_fit*.json`。

`2026-12-05-a` 在正式请求之前停住：放行摘录当时没有收录 `ablation switches`，那一场的预拟合不并进上表。本场把这一行纳入摘录后重跑。`review.py` 为 28/28，`accept.py` 三块都通过，`seal.py` 封存 310 个原始产物。详见 [验收](checks.json)、[汇总](summary.json) 与 [原始清单](raw/SHA256SUMS)。
