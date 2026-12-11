# CUDA Target 完整 ClearTree

## 事先

- 运行号：`2026-12-08-b`
- 要回答的问题：在 CUDA Target 上，Qwen3-0.6B/14B 完整 ClearTree 的四个文本集，并发 1 的解码速率和并发 4 的端到端输出吞吐。
- 对照的上一次保留运行：`2026-12-07-a` 的完整 ClearTree 八格。这一场不重跑自回归，也不和 NPU 数字对比，不重算加速比。
- 代码：`74f05ed84`。CUDA Target 的验证耗时按捕获图的平均前缀定价。
- 范围：只测完整 ClearTree。贪心，重新预拟合一次。不测自回归，不测固定 ClearTree，不做深度或预算扫描，不测 RPD，不加冒烟或重复轮。
- 负载：MT-bench、Alpaca、GSM8K、HumanEval。`--max-items 100`。MT-bench 文件只有 80 条，客户端测完全部，不补样本。温度 0，`max-new-tokens` 1024，到达速率 `inf`，超时 600 秒。每格客户端预热第一条，然后 `--flush-cache`。预热和 flush 不计入正式 wall。文本脚本不加 `--skip-metrics`。GSM8K 准确率留在 CSV，不作为通过条件。不把输出和自回归逐条对照作为通过条件。
- 顺序：一次拉起，八格不重启。不是 ABAB，也不是同一条件的重复。
- Draft：本机空闲的 RTX 3090 卡 0，Qwen3-0.6B，`--tp 1`，triton，page 1，静态内存 0.6，HTTP `127.0.0.1:30001`。
- Target：162 上两块空闲的 RTX 3090，Qwen3-14B bf16，`--tp 2`，`CUDA_VISIBLE_DEVICES=0,1`，`--mem-fraction-static 0.8`，`--attention-backend triton`，`--page-size 1`，`--max-running-requests 4`，`--cuda-graph-bs 1 2 4`，HTTP `127.0.0.1:30000`。
- 两端 `--clear-tree-width 8`，`--clear-tree-tau 0.5`，验证 greedy。深度、steps、候选和容量用默认：深度 10，候选 2 4 8 16 32 64，Target 容量 65，Draft 容量 64。账本、bonus、KV reuse 打开，半衰期 1000。只有 Draft 打开 lookahead。不设 `SGLANG_CLEAR_TARGET_BACKEND`，不设 NPU 图预热，不设冻结宽度、锁 K、固定深度、批内选组或 SMART。RPC 地址由启动环境传入 Draft 主机的局域网地址，端口是空闲的 TCP `30029`。`127.0.0.1` 会变成 IPC，所以不用它。
- 请求在 162 的 `liujg_sglang` 容器里发往 `127.0.0.1:30000`。文本身份沿用 `2026-12-07-a` 的五份 sha256。Alpaca、MT-bench、HumanEval 优先用 162 上已有的对应目录；HumanEval 官方目录只有哈希相符才用。GSM8K 先按哈希查找，找不到再从本机原件拷到本场数据目录。
- 预热与 flush：Draft HTTP 200 之后才启动 Target。发正式请求前还要看到 Draft 对拟合路径打过 `no fit file`、Draft 只写一次 `clear_tree_fit.json`、Target 一行 `prefit driver finished state=ready`、两端 `Capturing: bs=` 含 1、2、4、Draft 的 `group=whole_batch`，以及 Draft 的 `hold axis=mean_prefix` 且图档含 1、2、4。Draft 的 `bs=4` 可以没有 ntpb 65，那是容量不足，单独记录。容量不够而没出现的其他形状也单独记。出现形状不一致、`group=select`、`largest_prefix`、NCCL/CUDA 非法访问或 `current_seed` 就不发正式请求。
- 解析：本场 `tools/parse_argv.py` 按 `--device` 决定 `on_npu`。这套 argv 不传 `--device npu`，所以两端都按 CUDA 检查 page 1。技能脚本把 Target 固定成 NPU、要求 page 128，不用于这场放行。

试验从 `01` 编号。看到结果后不改这一节。

| 试验 | 负载 | 条件 | 第几次 | 阶段 |
|---|---|---|---|---|
| 01 | MT-bench | 完整 ClearTree，并发 1，上限 100 | 1 | 正式 |
| 02 | Alpaca | 完整 ClearTree，并发 1，上限 100 | 1 | 正式 |
| 03 | GSM8K | 完整 ClearTree，并发 1，上限 100 | 1 | 正式 |
| 04 | HumanEval | 完整 ClearTree，并发 1，上限 100 | 1 | 正式 |
| 05 | MT-bench | 完整 ClearTree，并发 4，上限 100 | 1 | 正式 |
| 06 | Alpaca | 完整 ClearTree，并发 4，上限 100 | 1 | 正式 |
| 07 | GSM8K | 完整 ClearTree，并发 4，上限 100 | 1 | 正式 |
| 08 | HumanEval | 完整 ClearTree，并发 4，上限 100 | 1 | 正式 |

## 结果

**八格都完成。** 760/760 请求成功。输出 token 与正式 wall 和客户端 Output tok/s 一致。八格 `fallback=0`，`hold_invalid=0`。接受 token 466355，草稿 token 1084472，接受率 0.43003。并发 1 的主指标是 Decode tok/s，并发 4 的主指标是 Output tok/s。这一场没有自回归，不计算加速比。GSM8K 准确率不是通过条件。

| 试验 | 负载 | 条件 | 成功 | 输出 token | 正式 wall (s) | Decode tok/s | Output tok/s |
|---|---|---|---:|---:|---:|---:|---:|
| 01 | MT-bench | 完整 ClearTree，并发 1 | 80/80 | 70,766 | 970.722 | 73.477 | 72.900 |
| 02 | Alpaca | 完整 ClearTree，并发 1 | 100/100 | 75,954 | 1,082.805 | 70.724 | 70.146 |
| 03 | GSM8K | 完整 ClearTree，并发 1 | 100/100 | 52,328 | 587.648 | 90.573 | 89.046 |
| 04 | HumanEval | 完整 ClearTree，并发 1 | 100/100 | 101,126 | 1,199.556 | 85.030 | 84.303 |
| 05 | MT-bench | 完整 ClearTree，并发 4 | 80/80 | 71,758 | 409.219 | 45.189 | 175.354 |
| 06 | Alpaca | 完整 ClearTree，并发 4 | 100/100 | 74,952 | 433.936 | 44.215 | 172.726 |
| 07 | GSM8K | 完整 ClearTree，并发 4 | 100/100 | 52,538 | 257.742 | 52.855 | 203.840 |
| 08 | HumanEval | 完整 ClearTree，并发 4 | 100/100 | 101,169 | 497.089 | 52.169 | 203.523 |

- **GSM8K：** 并发 1 和并发 4 的准确率都是 0.9100（91/100，wrong 0，invalid 9，truncated 9）。
- **预拟合：** Draft 对 `clear_tree_fit.json` 打过一条 `no fit file`，并只写一次拟合文件。sha256 是 `e93d20302747dfa74d6c32902cf8a6b4f582cb5391b60d0b46697a8085c76e3a`。Target 一行 `prefit driver finished state=ready`。Draft 打出 `hold axis=mean_prefix graph_batches=[1, 2, 4]`。Rank 0 是 `group=whole_batch`。没有 `group=select`，没有形状不一致。
- **捕图：** Draft 38 行，`bs=1`、`bs=2`、`bs=4` 都有。`bs=4` 的 ntpb 到 64，没有 65，按容量不足记，不算捕图失败。Target 21 行，`bs=1`、`bs=2`、`bs=4` 的 ntpb 都含 65、33、17、9、5、3、1。TP0 和 TP1 都在日志里。
- **Flush：** 八格是 TP0、TP1 各 8 次 `Cache flushed successfully`，HTTP `POST /flush_cache` 200 也是 8 次。
- **日志位置：** 根分区在收回客户端产物时已满。`raw/draft.log` 指向 `/home_18T/liujg/tmp/ct-2026-12-08-b/draft.log`。八格客户端产物和 Target 日志在本场 `raw/`。

`accept_logs.py` 的输出在 [验收摘录](raw/sync/accept.txt)。详见 [验收](checks.json) 和 [汇总](summary.json)。

- **清理：** Draft 身份仍是 host pid 3156330、start ticks 94035693、sid 3156330、uid 0。对容器 nspid 251471、251533、251534、251535 发 SIGTERM 后 session 已空。Target 身份仍是 host pid 1674831、start ticks 537581505、sid 1674831、uid 0。对仍存活的容器 nspid 发 SIGTERM 后 session 已空；扫描和发信号之间已经退出的成员记为 gone。本机卡 0 仍是 316 MiB、无计算进程，162 两张卡是 1 MiB、无计算进程。30000、30001 与 30029 已释放。本机原有隧道仍是 pid 2942535、start ticks 6395800、uid 1008、boot `fce60926-19f1-4f77-809c-99f60f024b73`。162 上没有 `ssh -N`。
