# 运行

## 事先

- 运行号：`2026-12-03-b`
- 要回答的问题：Qwen3-VL-32B-Instruct 自回归服务在 RSTeller 和 WaterCaption 上，并发 1 和并发 4 的客户端吞吐。只启动一次，换数据集和并发都不重启。一格一次，不是 ABAB，也不是同一条件的重复。
- 对照的上一次保留运行：`2026-11-29-c` 的同一 Target 启动方式。那一场没有这两套图文集。
- 相对那次运行改了什么：只跑 Qwen3-VL，负载换成 RSTeller 和 WaterCaption。不启动 Draft，不传投机参数，不同步包。

温度 0，`--max-new-tokens 1024`，`--request-rate inf`。RSTeller 和 WaterCaption 各 100 条，文件顺序，不打乱，不加 BLEU/ROUGE。每格客户端预热第一条，然后 `--flush-cache`。预热和 flush 不计入正式 wall。请求在 NPU 容器里发往 `127.0.0.1:30000`。

Target 使用物理卡 2 和 3、`--tp 2`，`--device npu --attention-backend ascend --mm-attention-backend ascend_attn --page-size 128`。不传 `--disable-cuda-graph`、`--mem-fraction-static`、`--max-running-requests`，也不传任何投机参数。

| 试验名 | 负载 | 条件 | 第几次 | 阶段 |
|---|---|---|---|---|
| 01 | RSTeller 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 1 | 1 | 正式 |
| 02 | WaterCaption 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 1 | 1 | 正式 |
| 03 | RSTeller 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 4 | 1 | 正式 |
| 04 | WaterCaption 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，并发 4 | 1 | 正式 |

## 结果

4 格都跑完。每格成功数等于 100，Algorithm 为 AR。预热后的 flush 有 HTTP 200 和 Cache flushed successfully。Decode tok/s 是可测请求在首个流式块之后的 token 数除以各请求解码时长之和。wall tok/s 是总输出 token 除以正式 wall。

| 试验 | 模型 | 负载 | 并发 | 成功 | 输出 token | 正式 wall (s) | wall tok/s | Decode tok/s | flush |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 01 | Qwen3-VL-32B-Instruct | rsteller | 1 | 100/100 | 45850.0 | 1499.695 | 30.573 | 30.827 | 2/1 |
| 02 | Qwen3-VL-32B-Instruct | watercaption | 1 | 100/100 | 29847.0 | 1065.725 | 28.006 | 29.536 | 2/1 |
| 03 | Qwen3-VL-32B-Instruct | rsteller | 4 | 100/100 | 45787.0 | 414.807 | 110.381 | 28.612 | 2/1 |
| 04 | Qwen3-VL-32B-Instruct | watercaption | 4 | 100/100 | 29847.0 | 323.741 | 92.194 | 24.544 | 2/1 |

清理和隧道核对见 `raw/server-vl/` 与 `raw/sync/tunnels-after.txt`。
