# 运行

## 事先

- 运行号：`2026-11-30-a`
- 要回答的问题：STANDALONE_REMOTE 链式 topk=1 下，steps 4、5、6 哪一档的混合集正式 wall 吞吐更高，以及用该档去跑四套正式集时的客户端吞吐。每个模型、每个并发各自选档。一格一次，不是 ABAB，也不是同一条件的重复。
- 对照的上一次保留运行：无。这不是 ClearTree 对照。
- 相对那次运行改了什么：两端启用 STANDALONE_REMOTE，Draft 在本机，Target 在 NPU。不跑拟合、账本或 bonus。

温度 0，`--max-new-tokens 1024`，`--request-rate inf`。混合集 40 条一次打完。正式集 GSM8K、Alpaca、HumanEval 各 100 条，MT-bench 第一轮 80 条。每格客户端预热第一条，然后 `--flush-cache`。预热和 flush 不计入正式 wall。请求在 NPU 容器里发往 `127.0.0.1:30000`。

两个 32B Target 使用物理卡 2 和 3、`--tp 2`。Qwen2.5-14B-Instruct 只用物理卡 2、`--tp 1`。Target 是 `--device npu --attention-backend ascend --mm-attention-backend ascend_attn --page-size 128`。Draft 是 `--device cuda --attention-backend triton --page-size 1 --tp 1 --mem-fraction-static 0.6`，VL Draft 再加 `--mm-attention-backend triton_attn`。两端 `--speculative-eagle-topk 1`，`--speculative-num-draft-tokens` 为 steps+1，`--speculative-verify-mode auto`，`--max-running-requests 4`，`--cuda-graph-max-bs 4`。不传 `--disable-cuda-graph`，不传 `--skip-server-warmup`。同一模型、同一 steps 的并发 1 和 4 共用一对进程。换 steps 或换模型才重启。正式段先跑该模型并发 1 的四套，再跑并发 4 的四套；两段 steps 相同则不重启。

优胜规则：同一模型、同一并发的三档混合集里，正式 wall 吞吐最高的 steps。并列取较小 steps。优胜的数字不写在这一节。

| 试验名 | 负载 | 条件 | 第几次 | 阶段 |
|---|---|---|---|---|
| 01 | 混合集 40 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，steps 4，并发 1 | 1 | 正式 |
| 02 | 混合集 40 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，steps 4，并发 4 | 1 | 正式 |
| 03 | 混合集 40 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，steps 5，并发 1 | 1 | 正式 |
| 04 | 混合集 40 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，steps 5，并发 4 | 1 | 正式 |
| 05 | 混合集 40 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，steps 6，并发 1 | 1 | 正式 |
| 06 | 混合集 40 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，steps 6，并发 4 | 1 | 正式 |
| 07 | 混合集 40 | Qwen3-32B，卡 2 和 3，tp 2，steps 4，并发 1 | 1 | 正式 |
| 08 | 混合集 40 | Qwen3-32B，卡 2 和 3，tp 2，steps 4，并发 4 | 1 | 正式 |
| 09 | 混合集 40 | Qwen3-32B，卡 2 和 3，tp 2，steps 5，并发 1 | 1 | 正式 |
| 10 | 混合集 40 | Qwen3-32B，卡 2 和 3，tp 2，steps 5，并发 4 | 1 | 正式 |
| 11 | 混合集 40 | Qwen3-32B，卡 2 和 3，tp 2，steps 6，并发 1 | 1 | 正式 |
| 12 | 混合集 40 | Qwen3-32B，卡 2 和 3，tp 2，steps 6，并发 4 | 1 | 正式 |
| 13 | 混合集 40 | Qwen2.5-14B-Instruct，卡 2，tp 1，steps 4，并发 1 | 1 | 正式 |
| 14 | 混合集 40 | Qwen2.5-14B-Instruct，卡 2，tp 1，steps 4，并发 4 | 1 | 正式 |
| 15 | 混合集 40 | Qwen2.5-14B-Instruct，卡 2，tp 1，steps 5，并发 1 | 1 | 正式 |
| 16 | 混合集 40 | Qwen2.5-14B-Instruct，卡 2，tp 1，steps 5，并发 4 | 1 | 正式 |
| 17 | 混合集 40 | Qwen2.5-14B-Instruct，卡 2，tp 1，steps 6，并发 1 | 1 | 正式 |
| 18 | 混合集 40 | Qwen2.5-14B-Instruct，卡 2，tp 1，steps 6，并发 4 | 1 | 正式 |
| 19 | GSM8K 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 1，该模型该并发的优胜 steps | 1 | 正式 |
| 20 | Alpaca 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 1，该模型该并发的优胜 steps | 1 | 正式 |
| 21 | MT-bench 80 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 1，该模型该并发的优胜 steps | 1 | 正式 |
| 22 | HumanEval 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 1，该模型该并发的优胜 steps | 1 | 正式 |
| 23 | GSM8K 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 4，该模型该并发的优胜 steps | 1 | 正式 |
| 24 | Alpaca 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 4，该模型该并发的优胜 steps | 1 | 正式 |
| 25 | MT-bench 80 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 4，该模型该并发的优胜 steps | 1 | 正式 |
| 26 | HumanEval 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 4，该模型该并发的优胜 steps | 1 | 正式 |
| 27 | GSM8K 100 | Qwen3-32B，卡 2 和 3，tp 2，并发 1，该模型该并发的优胜 steps | 1 | 正式 |
| 28 | Alpaca 100 | Qwen3-32B，卡 2 和 3，tp 2，并发 1，该模型该并发的优胜 steps | 1 | 正式 |
| 29 | MT-bench 80 | Qwen3-32B，卡 2 和 3，tp 2，并发 1，该模型该并发的优胜 steps | 1 | 正式 |
| 30 | HumanEval 100 | Qwen3-32B，卡 2 和 3，tp 2，并发 1，该模型该并发的优胜 steps | 1 | 正式 |
| 31 | GSM8K 100 | Qwen3-32B，卡 2 和 3，tp 2，并发 4，该模型该并发的优胜 steps | 1 | 正式 |
| 32 | Alpaca 100 | Qwen3-32B，卡 2 和 3，tp 2，并发 4，该模型该并发的优胜 steps | 1 | 正式 |
| 33 | MT-bench 80 | Qwen3-32B，卡 2 和 3，tp 2，并发 4，该模型该并发的优胜 steps | 1 | 正式 |
| 34 | HumanEval 100 | Qwen3-32B，卡 2 和 3，tp 2，并发 4，该模型该并发的优胜 steps | 1 | 正式 |
| 35 | GSM8K 100 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 1，该模型该并发的优胜 steps | 1 | 正式 |
| 36 | Alpaca 100 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 1，该模型该并发的优胜 steps | 1 | 正式 |
| 37 | MT-bench 80 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 1，该模型该并发的优胜 steps | 1 | 正式 |
| 38 | HumanEval 100 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 1，该模型该并发的优胜 steps | 1 | 正式 |
| 39 | GSM8K 100 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 4，该模型该并发的优胜 steps | 1 | 正式 |
| 40 | Alpaca 100 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 4，该模型该并发的优胜 steps | 1 | 正式 |
| 41 | MT-bench 80 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 4，该模型该并发的优胜 steps | 1 | 正式 |
| 42 | HumanEval 100 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 4，该模型该并发的优胜 steps | 1 | 正式 |

## 结果

42 格都跑完。每格成功数等于该格条数，Algorithm 为 STANDALONE_REMOTE，topk 为 1，draft tokens 为 steps+1。预热后的 flush 有 HTTP 200 和 Cache flushed successfully。吞吐是总输出 token 除以正式 wall。捕图 batch 都有 1、2、3、4。

持续存在的隧道行在跑前和跑后相同。指纹里另有一行每次都是已经退出的扫描进程，身份读不到，所以自动比对记成变化；这不是隧道本身被替换。

混合集优胜：

- Qwen3-VL-32B-Instruct concurrency 1: steps 4 38.208, steps 5 40.077, steps 6 39.980; winner 5
- Qwen3-VL-32B-Instruct concurrency 4: steps 4 100.748, steps 5 107.293, steps 6 107.439; winner 6
- Qwen3-32B concurrency 1: steps 4 34.314, steps 5 35.143, steps 6 35.366; winner 6
- Qwen3-32B concurrency 4: steps 4 93.600, steps 5 95.184, steps 6 96.669; winner 6
- Qwen2.5-14B-Instruct concurrency 1: steps 4 52.448, steps 5 55.935, steps 6 56.997; winner 6
- Qwen2.5-14B-Instruct concurrency 4: steps 4 141.768, steps 5 150.588, steps 6 150.689; winner 6

| 试验 | 模型 | 阶段 | steps | 负载 | 并发 | 成功 | 输出 token | 正式 wall (s) | 吞吐 (tok/s) | flush |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---|
| 01 | Qwen3-VL-32B-Instruct | tune | 4 | mix | 1 | 40/40 | 17204.0 | 450.27 | 38.208 | 2/1 |
| 02 | Qwen3-VL-32B-Instruct | tune | 4 | mix | 4 | 40/40 | 17096.0 | 169.69 | 100.748 | 2/1 |
| 03 | Qwen3-VL-32B-Instruct | tune | 5 | mix | 1 | 40/40 | 17381.0 | 433.687 | 40.077 | 2/1 |
| 04 | Qwen3-VL-32B-Instruct | tune | 5 | mix | 4 | 40/40 | 17188.0 | 160.197 | 107.293 | 2/1 |
| 05 | Qwen3-VL-32B-Instruct | tune | 6 | mix | 1 | 40/40 | 17374.0 | 434.563 | 39.98 | 2/1 |
| 06 | Qwen3-VL-32B-Instruct | tune | 6 | mix | 4 | 40/40 | 16967.0 | 157.922 | 107.439 | 2/1 |
| 07 | Qwen3-32B | tune | 4 | mix | 1 | 40/40 | 31832.0 | 927.662 | 34.314 | 2/1 |
| 08 | Qwen3-32B | tune | 4 | mix | 4 | 40/40 | 31593.0 | 337.531 | 93.6 | 2/1 |
| 09 | Qwen3-32B | tune | 5 | mix | 1 | 40/40 | 32056.0 | 912.152 | 35.143 | 2/1 |
| 10 | Qwen3-32B | tune | 5 | mix | 4 | 40/40 | 32562.0 | 342.095 | 95.184 | 2/1 |
| 11 | Qwen3-32B | tune | 6 | mix | 1 | 40/40 | 31952.0 | 903.475 | 35.366 | 2/1 |
| 12 | Qwen3-32B | tune | 6 | mix | 4 | 40/40 | 31765.0 | 328.596 | 96.669 | 2/1 |
| 13 | Qwen2.5-14B-Instruct | tune | 4 | mix | 1 | 40/40 | 12051.0 | 229.773 | 52.448 | 1/1 |
| 14 | Qwen2.5-14B-Instruct | tune | 4 | mix | 4 | 40/40 | 12208.0 | 86.112 | 141.768 | 1/1 |
| 15 | Qwen2.5-14B-Instruct | tune | 5 | mix | 1 | 40/40 | 12078.0 | 215.927 | 55.935 | 1/1 |
| 16 | Qwen2.5-14B-Instruct | tune | 5 | mix | 4 | 40/40 | 12101.0 | 80.358 | 150.588 | 1/1 |
| 17 | Qwen2.5-14B-Instruct | tune | 6 | mix | 1 | 40/40 | 12080.0 | 211.942 | 56.997 | 1/1 |
| 18 | Qwen2.5-14B-Instruct | tune | 6 | mix | 4 | 40/40 | 12204.0 | 80.988 | 150.689 | 1/1 |
| 19 | Qwen3-VL-32B-Instruct | official | 5 | gsm8k | 1 | 100/100 | 13556.0 | 279.299 | 48.536 | 2/1 |
| 20 | Qwen3-VL-32B-Instruct | official | 5 | alpaca | 1 | 100/100 | 33975.0 | 1093.343 | 31.074 | 2/1 |
| 21 | Qwen3-VL-32B-Instruct | official | 5 | mtbench | 1 | 80/80 | 40349.0 | 1242.302 | 32.479 | 2/1 |
| 22 | Qwen3-VL-32B-Instruct | official | 5 | humaneval | 1 | 100/100 | 53180.0 | 1121.609 | 47.414 | 2/1 |
| 23 | Qwen3-VL-32B-Instruct | official | 6 | gsm8k | 4 | 100/100 | 13396.0 | 99.064 | 135.226 | 2/1 |
| 24 | Qwen3-VL-32B-Instruct | official | 6 | alpaca | 4 | 100/100 | 33426.0 | 391.095 | 85.468 | 2/1 |
| 25 | Qwen3-VL-32B-Instruct | official | 6 | mtbench | 4 | 80/80 | 40099.0 | 450.549 | 89.0 | 2/1 |
| 26 | Qwen3-VL-32B-Instruct | official | 6 | humaneval | 4 | 100/100 | 52836.0 | 402.375 | 131.31 | 2/1 |
| 27 | Qwen3-32B | official | 6 | gsm8k | 1 | 100/100 | 45064.0 | 977.936 | 46.081 | 2/1 |
| 28 | Qwen3-32B | official | 6 | alpaca | 1 | 100/100 | 79864.0 | 2565.072 | 31.135 | 2/1 |
| 29 | Qwen3-32B | official | 6 | mtbench | 1 | 80/80 | 72234.0 | 2223.18 | 32.491 | 2/1 |
| 30 | Qwen3-32B | official | 6 | humaneval | 1 | 100/100 | 100847.0 | 2766.03 | 36.459 | 2/1 |
| 31 | Qwen3-32B | official | 6 | gsm8k | 4 | 100/100 | 43910.0 | 342.618 | 128.16 | 2/1 |
| 32 | Qwen3-32B | official | 6 | alpaca | 4 | 100/100 | 77826.0 | 889.881 | 87.457 | 2/1 |
| 33 | Qwen3-32B | official | 6 | mtbench | 4 | 80/80 | 72563.0 | 818.731 | 88.629 | 2/1 |
| 34 | Qwen3-32B | official | 6 | humaneval | 4 | 100/100 | 101004.0 | 1029.206 | 98.138 | 2/1 |
| 35 | Qwen2.5-14B-Instruct | official | 6 | gsm8k | 1 | 100/100 | 15247.0 | 231.065 | 65.986 | 1/1 |
| 36 | Qwen2.5-14B-Instruct | official | 6 | alpaca | 1 | 100/100 | 22926.0 | 522.039 | 43.916 | 1/1 |
| 37 | Qwen2.5-14B-Instruct | official | 6 | mtbench | 1 | 80/80 | 28078.0 | 577.353 | 48.632 | 1/1 |
| 38 | Qwen2.5-14B-Instruct | official | 6 | humaneval | 1 | 100/100 | 40195.0 | 582.121 | 69.049 | 1/1 |
| 39 | Qwen2.5-14B-Instruct | official | 6 | gsm8k | 4 | 100/100 | 15205.0 | 85.231 | 178.397 | 1/1 |
| 40 | Qwen2.5-14B-Instruct | official | 6 | alpaca | 4 | 100/100 | 22700.0 | 173.678 | 130.701 | 1/1 |
| 41 | Qwen2.5-14B-Instruct | official | 6 | mtbench | 4 | 80/80 | 27555.0 | 197.85 | 139.272 | 1/1 |
| 42 | Qwen2.5-14B-Instruct | official | 6 | humaneval | 4 | 100/100 | 40675.0 | 207.39 | 196.128 | 1/1 |

清理和隧道核对见各 `raw/target-*/`、`raw/draft-*/` 与 `raw/sync/tunnels-after.txt`。
