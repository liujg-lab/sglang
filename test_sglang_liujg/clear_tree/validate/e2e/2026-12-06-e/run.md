# ClearTree 表 12：GSM8K 与 MATH-500 的 RPD

## 事先

- `2026-12-06-e` 在当前 HEAD 上跑 Qwen3-VL-2B/32B。只测并发 1。四块各一次，不冷启动每一格，不加冒烟或重复。同一块先 GSM8K，再 MATH-500。在线宽度和接受量校准会从上一格带到下一格。
- `2026-12-06-d` 的自回归进程曾经启动并捕到 batch 1、2、4，没有正式请求。自回归 NPU 的捕图行是 `Capturing batches (bs=`，本场自回归放行同时认这一行和 `Capturing: bs=`。不拼接上一场日志。
- 01–02 是目标模型贪心自回归：只起 NPU 上的 Qwen3-VL-32B-Instruct，不启 Draft，不传投机算法。客户端温度 0。这两格的准确率和主指标单独记录，并作为后面三块的分母和逐题参照。
- 03–04 是贪心 ClearTree。拟合用 `2026-12-06-b` 记录的 `2026-12-05-b/raw/vl/clear_tree_fit.json`，sha256 `48aec15af7968f7b1c8c28c0ae49d0c40d4f13170b75fe8b1d160c6778db90f5`，schema 5，指纹 `86bbf641`，`max_depth` 10。源路径只读。先复制到本场 `raw/sync/reused-fit/`，再装入 Draft。贪心块出现 `wrote fit file` 或 `prefit started` 就停。Target 设 `SGLANG_CLEAR_AUTO_PREFIT=0`。
- 05–06 是 RPD τ=0.2。贪心文件留在包里。没有 `clear_tree_fit.rpd.json` 时预拟合一次，只写这一份。放行要看到该路径的 `no fit file`、一次 `prefit driver finished state=ready`，以及只写一次 RPD 拟合。贪心文件的 sha256 不变。
- 07–08 是 RPD τ=0.4。两份拟合都留着，不再预拟合。换 τ 会清接受量、价格、服务宽度和回放。出现新的 `wrote fit file` 或 `prefit started` 就停。
- 不带 `2026-12-06-b` 的冻结宽度、固定深度、锁定 K 或延迟代理。ClearTree 是在线停层、选 K 和选宽：`frozen=False init=flat stop=joint group=whole_batch rho=1.0 depth=online`。账本、bonus、KV reuse、Draft lookahead 开，Target lookahead 关，半衰期 1000，深度 10，`--max-running-requests 4`，捕图 batch 1、2、4。
- Draft 是 RTX 3090 卡 0 上的 Qwen3-VL-2B-Instruct-W8A8-INT8，TP 1、page 1、`triton`/`triton_attn`、静态内存 0.6、容量 64。Target 是 NPU 卡 2 和 3 上的 Qwen3-VL-32B-Instruct，TP 2、page 128、`ascend`/`ascend_attn`、静态内存 0.8、容量 65。RPC 用 `localhost:30019`。自回归不占用这条 RPC。
- 请求在 NPU 容器里打 `127.0.0.1:30000`。温度 0，速率 `inf`，超时 600 秒，每格 500 题，并发 1。GSM8K 4-shot，生成上限 1024，取测试集前 500 题。MATH-500 零样本，生成上限 2048，全部 500 题。NPU 客户端加 `--skip-grading`。准确率、配对和接受量在本机算。主指标是 Decode tok/s。
- 每格客户端预热一条，然后 `--flush-cache`。预热和 flush 不计入正式 wall。flush 要有 HTTP 200，以及参与 rank 的 `Cache flushed successfully`。
- 已有 `ssh -N` 不新建、不杀掉。Draft 侧隧道 pid 2942535，NPU 侧隧道 pid 813660。启动前再核对身份。

| 轮次 | 数据集 | 并发 | 配置 | 条数 | 生成上限 | 第几次 |
|---|---|---:|---|---:|---:|---:|
| 01 | GSM8K | 1 | 自回归 | 500 | 1024 | 1 |
| 02 | MATH-500 | 1 | 自回归 | 500 | 2048 | 1 |
| 03 | GSM8K | 1 | ClearTree 贪心 | 500 | 1024 | 1 |
| 04 | MATH-500 | 1 | ClearTree 贪心 | 500 | 2048 | 1 |
| 05 | GSM8K | 1 | RPD 0.2 | 500 | 1024 | 1 |
| 06 | MATH-500 | 1 | RPD 0.2 | 500 | 2048 | 1 |
| 07 | GSM8K | 1 | RPD 0.4 | 500 | 1024 | 1 |
| 08 | MATH-500 | 1 | RPD 0.4 | 500 | 2048 | 1 |

## 结果

01 到 04 已跑完。自回归 GSM8K 的 Decode tok/s 是 30.65，MATH-500 是 30.56。贪心 GSM8K 是 92.21。贪心 MATH-500 的客户端结束，Decode tok/s 是 94.55，500 条都没有 error。其中 9 条因重复提前停止，`spec_fallback_ct` 为空，CSV 的 Total Fallback Steps 是 0。放行把空值当成回退，进程因此停下。没有 `spec_shape_mismatch`，贪心拟合 sha256 未变。RPD 两档改在 `2026-12-06-f`，不重跑这四格。
