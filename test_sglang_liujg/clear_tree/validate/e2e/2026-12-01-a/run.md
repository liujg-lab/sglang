# ClearTree 文本集 Greedy

## 事先

- `2026-12-01-a` 在当前 ClearTree 上测三对模型的文本集吞吐。运行时锁定 `0fde84e05956ce1a53eb20f02e4710cc4a707d4f`。只跑 Greedy，每对模型冷启动并重新预拟合一次，八格不重启。换模型才停再起。一格一次，不是 ABAB，也不是同一条件的重复。
- 档宽保持默认 1.5，接受比半衰期 1000。不设置 `SGLANG_CLEAR_ACCEPT_BIN_WIDTH`、`SGLANG_CLEAR_ACCEPT_PER_REQUEST`、`SGLANG_CLEAR_GAIN_RATIO` 或 `SGLANG_CLEAR_AUTO_PREFIT`。账本、bonus、KV reuse 在两端打开。只有 Draft 打开 lookahead。
- Draft 都是 RTX 3090 卡 0、TP1、page 1、triton、静态内存 0.6。VL Draft 再加 `triton_attn`。Target 都是 page 128、ascend、ascend_attn、静态内存 0.8、最大请求数 4、捕图 batch 1/2/4。两个 32B 用卡 2 和 3、tp 2。Qwen2.5-14B-Instruct 只用卡 2、tp 1。宽度 8，τ=0.5，最大树深度 10，steps 10。容量仍是 Draft 64、Target 65。候选省略，用默认 2 4 8 16 32 64。
- 每对启动前包里不能有 `clear_tree_fit*.json`。同步前已有的文件移到 `raw/sync/prior-fits/`，没有的记 `ABSENT`。放行条件是 Greedy 和 RPD 路径都打过一次 `no fit file`，Target 有一次 `prefit driver finished state=ready`，Draft 只写一次 `clear_tree_fit.json`，捕图 batch 1/2/4 都出现。预热键数按当场形状和 KV bucket 现算。一块结束后把这份拟合移出包目录，下一块才能重新预拟合。
- GSM8K、Alpaca、HumanEval 各 100 条，MT-bench 第一轮 80 条。温度 0，预算 1024，速率 `inf`，超时 600 秒。不加 `--skip-metrics`。GSM8K 准确率留在 CSV，不作为通过条件。每格客户端预热第一条，然后 `--flush-cache`。预热和 flush 不计入正式 wall。请求在 NPU 容器里发往 `127.0.0.1:30000`。

| 轮次 | 数据集 | 模型 | 并发 | 条数 | 第几次 | 阶段 |
|---|---|---|---:|---:|---:|---|
| 01 | GSM8K | Qwen3-VL-32B-Instruct | 1 | 100 | 1 | 正式 |
| 02 | Alpaca | Qwen3-VL-32B-Instruct | 1 | 100 | 1 | 正式 |
| 03 | MT-bench | Qwen3-VL-32B-Instruct | 1 | 80 | 1 | 正式 |
| 04 | HumanEval | Qwen3-VL-32B-Instruct | 1 | 100 | 1 | 正式 |
| 05 | GSM8K | Qwen3-VL-32B-Instruct | 4 | 100 | 1 | 正式 |
| 06 | Alpaca | Qwen3-VL-32B-Instruct | 4 | 100 | 1 | 正式 |
| 07 | MT-bench | Qwen3-VL-32B-Instruct | 4 | 80 | 1 | 正式 |
| 08 | HumanEval | Qwen3-VL-32B-Instruct | 4 | 100 | 1 | 正式 |
| 09 | GSM8K | Qwen3-32B | 1 | 100 | 1 | 正式 |
| 10 | Alpaca | Qwen3-32B | 1 | 100 | 1 | 正式 |
| 11 | MT-bench | Qwen3-32B | 1 | 80 | 1 | 正式 |
| 12 | HumanEval | Qwen3-32B | 1 | 100 | 1 | 正式 |
| 13 | GSM8K | Qwen3-32B | 4 | 100 | 1 | 正式 |
| 14 | Alpaca | Qwen3-32B | 4 | 100 | 1 | 正式 |
| 15 | MT-bench | Qwen3-32B | 4 | 80 | 1 | 正式 |
| 16 | HumanEval | Qwen3-32B | 4 | 100 | 1 | 正式 |
| 17 | GSM8K | Qwen2.5-14B-Instruct | 1 | 100 | 1 | 正式 |
| 18 | Alpaca | Qwen2.5-14B-Instruct | 1 | 100 | 1 | 正式 |
| 19 | MT-bench | Qwen2.5-14B-Instruct | 1 | 80 | 1 | 正式 |
| 20 | HumanEval | Qwen2.5-14B-Instruct | 1 | 100 | 1 | 正式 |
| 21 | GSM8K | Qwen2.5-14B-Instruct | 4 | 100 | 1 | 正式 |
| 22 | Alpaca | Qwen2.5-14B-Instruct | 4 | 100 | 1 | 正式 |
| 23 | MT-bench | Qwen2.5-14B-Instruct | 4 | 80 | 1 | 正式 |
| 24 | HumanEval | Qwen2.5-14B-Instruct | 4 | 100 | 1 | 正式 |

## 结果

**通过。** 24/24 格、2280/2280 请求成功，响应 ID 全部唯一，无 fallback。每格客户端预热后的 flush 都由当场门禁确认。三对模型各冷启动并重新预拟合一次，八格不重启。GSM8K 准确率留在各格 CSV，不作为通过条件。

| 轮次 | 数据集 | 模型 | 并发 | 成功 | 输出 token | 正式 wall (s) | 吞吐 (tok/s) | 接受 token / Draft token |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 01 | GSM8K | Qwen3-VL-32B-Instruct | 1 | 100/100 | 13,925 | 159.377 | 87.371 | 12,338 / 14,248 = 86.59% |
| 02 | Alpaca | Qwen3-VL-32B-Instruct | 1 | 100/100 | 33,180 | 497.036 | 66.756 | 26,852 / 51,848 = 51.79% |
| 03 | MT-bench | Qwen3-VL-32B-Instruct | 1 | 80/80 | 39,569 | 566.853 | 69.805 | 32,317 / 58,928 = 54.84% |
| 04 | HumanEval | Qwen3-VL-32B-Instruct | 1 | 100/100 | 53,733 | 579.916 | 92.656 | 47,079 / 55,304 = 85.13% |
| 05 | GSM8K | Qwen3-VL-32B-Instruct | 4 | 100/100 | 13,603 | 63.766 | 213.325 | 11,777 / 16,080 = 73.24% |
| 06 | Alpaca | Qwen3-VL-32B-Instruct | 4 | 100/100 | 33,721 | 191.057 | 176.497 | 26,034 / 62,528 = 41.64% |
| 07 | MT-bench | Qwen3-VL-32B-Instruct | 4 | 80/80 | 40,113 | 215.619 | 186.036 | 31,071 / 73,064 = 42.53% |
| 08 | HumanEval | Qwen3-VL-32B-Instruct | 4 | 100/100 | 52,533 | 212.275 | 247.476 | 45,115 / 61,160 = 73.77% |
| 09 | GSM8K | Qwen3-32B | 1 | 100/100 | 42,626 | 464.017 | 91.863 | 36,951 / 47,312 = 78.10% |
| 10 | Alpaca | Qwen3-32B | 1 | 100/100 | 79,462 | 1,213.318 | 65.491 | 62,201 / 139,696 = 44.53% |
| 11 | MT-bench | Qwen3-32B | 1 | 80/80 | 72,616 | 1,065.638 | 68.143 | 57,596 / 121,656 = 47.34% |
| 12 | HumanEval | Qwen3-32B | 1 | 100/100 | 100,619 | 1,317.713 | 76.359 | 82,823 / 144,248 = 57.42% |
| 13 | GSM8K | Qwen3-32B | 4 | 100/100 | 44,318 | 192.698 | 229.987 | 37,147 / 59,416 = 62.52% |
| 14 | Alpaca | Qwen3-32B | 4 | 100/100 | 80,263 | 458.710 | 174.976 | 59,173 / 170,096 = 34.79% |
| 15 | MT-bench | Qwen3-32B | 4 | 80/80 | 72,449 | 400.694 | 180.809 | 54,255 / 146,448 = 37.05% |
| 16 | HumanEval | Qwen3-32B | 4 | 100/100 | 100,236 | 496.702 | 201.803 | 78,663 / 173,624 = 45.31% |
| 17 | GSM8K | Qwen2.5-14B-Instruct | 1 | 100/100 | 15,239 | 128.708 | 118.399 | 13,453 / 15,248 = 88.23% |
| 18 | Alpaca | Qwen2.5-14B-Instruct | 1 | 100/100 | 22,970 | 269.574 | 85.209 | 18,379 / 37,352 = 49.20% |
| 19 | MT-bench | Qwen2.5-14B-Instruct | 1 | 80/80 | 28,124 | 300.888 | 93.470 | 23,049 / 41,440 = 55.62% |
| 20 | HumanEval | Qwen2.5-14B-Instruct | 1 | 100/100 | 40,719 | 320.600 | 127.009 | 35,722 / 40,336 = 88.56% |
| 21 | GSM8K | Qwen2.5-14B-Instruct | 4 | 100/100 | 15,104 | 54.670 | 276.277 | 12,919 / 18,480 = 69.91% |
| 22 | Alpaca | Qwen2.5-14B-Instruct | 4 | 100/100 | 23,066 | 103.898 | 222.007 | 17,570 / 44,552 = 39.44% |
| 23 | MT-bench | Qwen2.5-14B-Instruct | 4 | 80/80 | 28,174 | 116.935 | 240.937 | 22,201 / 48,720 = 45.57% |
| 24 | HumanEval | Qwen2.5-14B-Instruct | 4 | 100/100 | 40,928 | 123.711 | 330.835 | 35,221 / 46,136 = 76.34% |

- **预拟合：** 三块各写一次 `clear_tree_fit.json`，都是 schema 5、指纹 `86bbf641`、90 个 H 格、18 个层格，`max_depth` 为 10。VL 的 sha256 是 `6e1341898e4356a0c78e77ab2901d74d37b5f293eb72d5fcd6c532f43e66af8b`，Qwen3-32B 是 `e67a9397677c0fcbe8c073eda6a1a1c3057c4803f137a23f2331ee1002148283`，Qwen2.5-14B 是 `adb51d6b8e1e16cf1cc5edc2c2efa941cb3896294bec871e1a7b119d180a59d9`。每块 Target 都有一次 `prefit driver finished state=ready`。一块结束后该文件移出包目录，下一块才重新预拟合。
- **分档：** 每块 Draft 只打一次 `[CLEAR] accept ratio binned by tree mass, width 1.5`。VL 正式轮 48,768 条 `e_rid`，`c_key` 从 0.093 到 9.000，档号 0 到 6。Qwen3-32B 正式轮 125,413 条，`c_key` 从 0.059 到 9.000，档号 0 到 6。Qwen2.5-14B 正式轮 35,920 条，`c_key` 从 0.088 到 9.000，档号 0 到 5。
- **Bonus：** Draft rank 0 的窗口都收到 idle 收尾。VL 是 forwards=31,896、requests=53,164、graph=31,896、eager=0。Qwen3-32B 是 forwards=77,348、requests=130,141、graph=77,348、eager=0。Qwen2.5-14B 是 forwards=23,993、requests=40,063、graph=23,993、eager=0。
- **图预热：** 三块都是 `baked=0`、`tree=90`，与当场非解码验证形状乘 KV bucket 的现算键数一致。预热分别是 11.183 秒、11.807 秒和 2.894 秒。Draft/Target 捕图分别为 38/21 个形状，batch 1/2/4；Draft 的 batch 4 不含 ntpb 65。
- **Flush：** 两个 tp 2 的 Target 都是 TP0 与 TP1 各 8 次 `Cache flushed successfully`，HTTP 200 也是 8 次。Qwen2.5-14B 是 tp 1，八格 flush 文件都有未带 TP 前缀的 `Cache flushed successfully` 和 HTTP 200；共享日志汇总只计带 TP 前缀的行，这一块因此写成 `cache=missing`、`http_200=8`。
- **清理：** 三块结束时若干 `/proc` 已消失，按退出处理。端口、设备和原隧道身份回到预检基线。Target 两份共享文件已按备份恢复。14B 在被接受的连续八格之前有过启动和拷贝重试，那些产物在 `raw/sync/qwen25-readiness-timeout/`，不计入上表。接受这八格之前，驱动补上了 tp 1 日志前缀和独立拉取目录，并更新了该脚本的清单行和 `setup-complete.txt`。

从仓库根目录使用本场工具，依次执行冻结并校验 `raw/sync/execution-script-hashes.txt`，然后 `execute.py setup`、`sync`、`vl`、`qwen3`、`qwen25`、`restore`。双端服务参数见 [`server.sh`](tools/server.sh)，客户端参数见 [`run-client.sh`](tools/run-client.sh)。`review.py` 为 24/24，`accept.py` 三块都通过，`seal.py` 封存 406 个原始产物。详见 [验收](checks.json)、[汇总](summary.json) 与 [原始清单](raw/SHA256SUMS)。
