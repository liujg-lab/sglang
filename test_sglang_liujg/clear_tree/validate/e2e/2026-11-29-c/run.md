# 运行

## 事先

- 运行号：`2026-11-29-c`
- 要回答的问题：三个自回归服务在 GSM8K、Alpaca、MT-bench、HumanEval 上的客户端吞吐。每个模型只启动一次，换数据集不重启。一格一次，不是 ABAB，也不是同一条件的重复。
- 对照的上一次保留运行：无。这不是 ClearTree 对照。
- 相对那次运行改了什么：不启动 Draft，不传投机参数，不同步 ClearTree 包。

温度 0，`--max-new-tokens 1024`，`--request-rate inf`，`--max-items 100`。数据集更短时测完该集。MT-bench 只用第一轮，预期 80 条。GSM8K 取 test 前 100 条，4-shot 从 train 取。每格客户端预热第一条，然后 `--flush-cache`。预热和 flush 不计入正式 wall。请求在 NPU 容器里发往 `127.0.0.1:30000`。

两个 32B 使用物理卡 2 和 3、`--tp 2`。Qwen2.5-14B-Instruct 只用物理卡 2、`--tp 1`。三份启动都是 `--device npu --attention-backend ascend --mm-attention-backend ascend_attn --page-size 128`，不传 `--disable-cuda-graph`、`--mem-fraction-static`、`--max-running-requests`。

| 试验名 | 负载 | 条件 | 第几次 | 阶段 |
|---|---|---|---|---|
| 01 | GSM8K 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 1 | 1 | 正式 |
| 02 | GSM8K 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 4 | 1 | 正式 |
| 03 | Alpaca 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 1 | 1 | 正式 |
| 04 | Alpaca 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 4 | 1 | 正式 |
| 05 | MT-bench 80 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 1 | 1 | 正式 |
| 06 | MT-bench 80 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 4 | 1 | 正式 |
| 07 | HumanEval 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 1 | 1 | 正式 |
| 08 | HumanEval 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 4 | 1 | 正式 |
| 09 | GSM8K 100 | Qwen3-32B，卡 2 和 3，tp 2，并发 1 | 1 | 正式 |
| 10 | GSM8K 100 | Qwen3-32B，卡 2 和 3，tp 2，并发 4 | 1 | 正式 |
| 11 | Alpaca 100 | Qwen3-32B，卡 2 和 3，tp 2，并发 1 | 1 | 正式 |
| 12 | Alpaca 100 | Qwen3-32B，卡 2 和 3，tp 2，并发 4 | 1 | 正式 |
| 13 | MT-bench 80 | Qwen3-32B，卡 2 和 3，tp 2，并发 1 | 1 | 正式 |
| 14 | MT-bench 80 | Qwen3-32B，卡 2 和 3，tp 2，并发 4 | 1 | 正式 |
| 15 | HumanEval 100 | Qwen3-32B，卡 2 和 3，tp 2，并发 1 | 1 | 正式 |
| 16 | HumanEval 100 | Qwen3-32B，卡 2 和 3，tp 2，并发 4 | 1 | 正式 |
| 17 | GSM8K 100 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 1 | 1 | 正式 |
| 18 | GSM8K 100 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 4 | 1 | 正式 |
| 19 | Alpaca 100 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 1 | 1 | 正式 |
| 20 | Alpaca 100 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 4 | 1 | 正式 |
| 21 | MT-bench 80 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 1 | 1 | 正式 |
| 22 | MT-bench 80 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 4 | 1 | 正式 |
| 23 | HumanEval 100 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 1 | 1 | 正式 |
| 24 | HumanEval 100 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 4 | 1 | 正式 |

## 结果

24 格都跑完。每格成功数等于该格条数，Algorithm 为 AR，预热后的 flush 有 HTTP 200 和 Cache flushed successfully。吞吐是总输出 token 除以正式 wall。

| 试验 | 模型 | 负载 | 并发 | 成功 | 输出 token | 正式 wall (s) | 吞吐 (tok/s) | flush |
|---|---|---|---:|---:|---:|---:|---:|---|
| 01 | Qwen3-VL-32B-Instruct | gsm8k | 1 | 100/100 | 13500.0 | 447.557 | 30.164 | 2/1 |
| 02 | Qwen3-VL-32B-Instruct | gsm8k | 4 | 100/100 | 13503.0 | 126.744 | 106.538 | 2/1 |
| 03 | Qwen3-VL-32B-Instruct | alpaca | 1 | 100/100 | 32904.0 | 1074.864 | 30.612 | 2/1 |
| 04 | Qwen3-VL-32B-Instruct | alpaca | 4 | 100/100 | 32934.0 | 292.379 | 112.642 | 2/1 |
| 05 | Qwen3-VL-32B-Instruct | mtbench | 1 | 80/80 | 40542.0 | 1323.309 | 30.637 | 2/1 |
| 06 | Qwen3-VL-32B-Instruct | mtbench | 4 | 80/80 | 40621.0 | 364.383 | 111.479 | 2/1 |
| 07 | Qwen3-VL-32B-Instruct | humaneval | 1 | 100/100 | 52579.0 | 1716.566 | 30.63 | 2/1 |
| 08 | Qwen3-VL-32B-Instruct | humaneval | 4 | 100/100 | 52443.0 | 476.612 | 110.033 | 2/1 |
| 09 | Qwen3-32B | gsm8k | 1 | 100/100 | 45721.0 | 1469.677 | 31.11 | 2/1 |
| 10 | Qwen3-32B | gsm8k | 4 | 100/100 | 45655.0 | 406.189 | 112.398 | 2/1 |
| 11 | Qwen3-32B | alpaca | 1 | 100/100 | 78817.0 | 2508.805 | 31.416 | 2/1 |
| 12 | Qwen3-32B | alpaca | 4 | 100/100 | 78963.0 | 673.565 | 117.231 | 2/1 |
| 13 | Qwen3-32B | mtbench | 1 | 80/80 | 72567.0 | 2311.374 | 31.396 | 2/1 |
| 14 | Qwen3-32B | mtbench | 4 | 80/80 | 72356.0 | 628.312 | 115.159 | 2/1 |
| 15 | Qwen3-32B | humaneval | 1 | 100/100 | 100918.0 | 3220.331 | 31.338 | 2/1 |
| 16 | Qwen3-32B | humaneval | 4 | 100/100 | 101030.0 | 873.962 | 115.6 | 2/1 |
| 17 | Qwen2.5-14B-Instruct | gsm8k | 1 | 100/100 | 15192.0 | 405.728 | 37.444 | 1/1 |
| 18 | Qwen2.5-14B-Instruct | gsm8k | 4 | 100/100 | 15199.0 | 114.671 | 132.545 | 1/1 |
| 19 | Qwen2.5-14B-Instruct | alpaca | 1 | 100/100 | 23052.0 | 608.068 | 37.91 | 1/1 |
| 20 | Qwen2.5-14B-Instruct | alpaca | 4 | 100/100 | 23062.0 | 169.446 | 136.102 | 1/1 |
| 21 | Qwen2.5-14B-Instruct | mtbench | 1 | 80/80 | 28438.0 | 748.985 | 37.969 | 1/1 |
| 22 | Qwen2.5-14B-Instruct | mtbench | 4 | 80/80 | 28437.0 | 212.504 | 133.818 | 1/1 |
| 23 | Qwen2.5-14B-Instruct | humaneval | 1 | 100/100 | 40314.0 | 1062.014 | 37.96 | 1/1 |
| 24 | Qwen2.5-14B-Instruct | humaneval | 4 | 100/100 | 40315.0 | 296.245 | 136.087 | 1/1 |

清理和隧道核对见各 `raw/server-*/` 与 `raw/sync/tunnels-after.txt`。
