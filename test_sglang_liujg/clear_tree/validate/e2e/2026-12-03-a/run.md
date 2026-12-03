# 运行

## 事先

- 运行号：`2026-12-03-a`
- 要回答的问题：STANDALONE_REMOTE 链式 topk=1 下，Qwen3-VL-32B-Instruct 在 RSTeller 和 WaterCaption 上，并发 1 用 steps 5、并发 4 用 steps 6 时的客户端吞吐。一格一次，不是 ABAB，也不是同一条件的重复。
- 对照的上一次保留运行：`2026-11-30-a` 的同一对模型和同一套链式参数。这次不重扫 steps。
- 相对那次运行改了什么：只跑 Qwen3-VL 的两套图文正式集。Target 增加 `--mem-fraction-static 0.8`。不跑拟合、账本或 bonus。

温度 0，`--max-new-tokens 1024`，`--request-rate inf`。RSTeller 和 WaterCaption 各 100 条，文件顺序，不打乱，不加 BLEU/ROUGE。每格客户端预热第一条，然后 `--flush-cache`。预热和 flush 不计入正式 wall。请求在 NPU 容器里发往 `127.0.0.1:30000`。

Target 使用物理卡 2 和 3、`--tp 2`，`--device npu --attention-backend ascend --mm-attention-backend ascend_attn --page-size 128 --mem-fraction-static 0.8`。Draft 是 `--device cuda --attention-backend triton --mm-attention-backend triton_attn --page-size 1 --tp 1 --mem-fraction-static 0.6`。两端 `--speculative-algorithm STANDALONE_REMOTE`，`--speculative-eagle-topk 1`，`--speculative-num-steps` 为该对的 steps，`--speculative-num-draft-tokens` 为 steps+1，`--speculative-verify-mode auto`，`--max-running-requests 4`，`--cuda-graph-max-bs 4`。地址 `localhost:30019`。不传 `--disable-cuda-graph`，不传 `--skip-server-warmup`，不传 RPD。同一 steps 的两个数据集共用一对进程。换 steps 才重启。

| 试验名 | 负载 | 条件 | 第几次 | 阶段 |
|---|---|---|---|---|
| 01 | RSTeller 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，steps 5，并发 1 | 1 | 正式 |
| 02 | WaterCaption 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，steps 5，并发 1 | 1 | 正式 |
| 03 | RSTeller 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，steps 6，并发 4 | 1 | 正式 |
| 04 | WaterCaption 100 | Qwen3-VL-32B-Instruct，卡 2 和 3，tp 2，steps 6，并发 4 | 1 | 正式 |

## 结果

4 格都跑完。每格成功数等于 100，Algorithm 为 STANDALONE_REMOTE，topk 为 1，draft tokens 为 steps+1，接受 token 大于 0。预热后的 flush 有 HTTP 200 和 Cache flushed successfully。捕图 batch 都有 1、2、3、4。Decode tok/s 是可测请求在首个流式块之后的 token 数除以各请求解码时长之和。wall tok/s 是总输出 token 除以正式 wall。

| 试验 | 模型 | steps | 负载 | 并发 | 成功 | 输出 token | 正式 wall (s) | wall tok/s | Decode tok/s | 接受 token | flush |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 01 | Qwen3-VL-32B-Instruct | 5 | rsteller | 1 | 100/100 | 45902.0 | 1785.647 | 25.706 | 25.851 | 28861.0 | 2/1 |
| 02 | Qwen3-VL-32B-Instruct | 5 | watercaption | 1 | 100/100 | 29863.0 | 1171.381 | 25.494 | 26.729 | 19566.0 | 2/1 |
| 03 | Qwen3-VL-32B-Instruct | 6 | rsteller | 4 | 100/100 | 46660.0 | 681.708 | 68.446 | 17.621 | 29885.0 | 2/1 |
| 04 | Qwen3-VL-32B-Instruct | 6 | watercaption | 4 | 100/100 | 30068.0 | 464.898 | 64.676 | 17.01 | 20035.0 | 2/1 |

清理和隧道核对见各 `raw/target-*/`、`raw/draft-*/` 与 `raw/sync/tunnels-after.txt`。
