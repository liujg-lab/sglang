# CUDA Target 跨平台验证

## 事先

- 运行号：`2026-12-07-a`
- 要回答的问题：在 CUDA Target 上，Qwen3-14B 自回归和 Qwen3-0.6B/14B 完整 ClearTree 的四个文本集，并发 1 的解码速率和并发 4 的端到端输出吞吐，以及同一格的加速比。
- 对照的上一次保留运行：无。这一场不和 NPU 数字对比。
- 范围：只测自回归和完整 ClearTree。贪心，重新预拟合一次。不测固定 ClearTree，不做深度或预算扫描，不测 RPD，不加冒烟或重复轮。
- 负载：MT-bench、Alpaca、GSM8K、HumanEval。`--max-items 100`。MT-bench 文件只有 80 条，客户端测完全部，不补样本。温度 0，`max-new-tokens` 1024，到达速率 `inf`，超时 600 秒。每格客户端预热第一条，然后 `--flush-cache`。预热和 flush 不计入正式 wall。文本脚本不加 `--skip-metrics`。GSM8K 准确率留在 CSV，不作为通过条件。不把输出和自回归逐条对照作为通过条件。
- 顺序：先自回归八格，停掉自回归后再起 ClearTree。每块一次拉起，块内不重启。不是 ABAB，也不是同一条件的重复。
- 自回归：不启 Draft，不传投机参数。Target 是 162 上两块空闲的 RTX 3090，`--tp 2`，`CUDA_VISIBLE_DEVICES=0,1`，`--mem-fraction-static 0.8`，`--attention-backend triton`，`--page-size 1`，`--max-running-requests 4`，`--cuda-graph-bs 1 2 4`。模型 `/home_16T/liujg/Hugging_Face/Qwen/Qwen3/Qwen3-14B`，bf16，约 28G，单卡 24G 放不下。HTTP 绑 `127.0.0.1:30000`。
- ClearTree：Draft 在本机空闲的 RTX 3090 卡 0，Qwen3-0.6B，`--tp 1`，triton，page 1，静态内存 0.6。Target 与自回归同一组卡和同一 14B。两端 `--clear-tree-width 8`，`--clear-tree-tau 0.5`。深度、steps、候选和容量用默认：深度 10，候选 2 4 8 16 32 64，Target 容量 65，Draft 容量 64。验证 greedy。账本、bonus、KV reuse 打开，半衰期 1000。只有 Draft 打开 lookahead。不设 `SGLANG_CLEAR_TARGET_BACKEND`，不设 NPU 图预热，不设冻结宽度、锁 K、固定深度、批内选组或 SMART。RPC 用本机 `172.22.14.164` 和空闲的 TCP `30029`。`127.0.0.1` 会变成 IPC，所以不用它。
- 请求在 162 的 `liujg_sglang` 容器里发往 `127.0.0.1:30000`。文本从本机拷到 162 的 `/home/ljg/ct-2026-12-07-a/`，核对 sha256 后使用。
- 预热与 flush：自回归看到 HTTP 200 再发请求。ClearTree 还要看到 Draft 对拟合路径打过 `no fit file`、Target 一行 `prefit driver finished state=ready`、Draft 只写一次 `clear_tree_fit.json`、两端 `Capturing: bs=` 含 1、2、4，以及 Draft 的 `group=whole_batch`。容量不够而没出现的形状单独记。出现形状不一致或 `group=select` 就不发正式请求。
- 解析：本场 `tools/parse_argv.py` 按 `--device` 决定 `on_npu`。这套 argv 不传 `--device npu`，所以两端都按 CUDA 检查 page 1。技能脚本把 Target 固定成 NPU、要求 page 128，不用于这场放行。

试验从 `01` 编号。看到结果后不改这一节。

| 试验 | 负载 | 条件 | 第几次 | 阶段 |
|---|---|---|---|---|
| 01 | MT-bench | 自回归，并发 1，上限 100 | 1 | 正式 |
| 02 | Alpaca | 自回归，并发 1，上限 100 | 1 | 正式 |
| 03 | GSM8K | 自回归，并发 1，上限 100 | 1 | 正式 |
| 04 | HumanEval | 自回归，并发 1，上限 100 | 1 | 正式 |
| 05 | MT-bench | 自回归，并发 4，上限 100 | 1 | 正式 |
| 06 | Alpaca | 自回归，并发 4，上限 100 | 1 | 正式 |
| 07 | GSM8K | 自回归，并发 4，上限 100 | 1 | 正式 |
| 08 | HumanEval | 自回归，并发 4，上限 100 | 1 | 正式 |
| 09 | MT-bench | 完整 ClearTree，并发 1，上限 100 | 1 | 正式 |
| 10 | Alpaca | 完整 ClearTree，并发 1，上限 100 | 1 | 正式 |
| 11 | GSM8K | 完整 ClearTree，并发 1，上限 100 | 1 | 正式 |
| 12 | HumanEval | 完整 ClearTree，并发 1，上限 100 | 1 | 正式 |
| 13 | MT-bench | 完整 ClearTree，并发 4，上限 100 | 1 | 正式 |
| 14 | Alpaca | 完整 ClearTree，并发 4，上限 100 | 1 | 正式 |
| 15 | GSM8K | 完整 ClearTree，并发 4，上限 100 | 1 | 正式 |
| 16 | HumanEval | 完整 ClearTree，并发 4，上限 100 | 1 | 正式 |

## 结果

**自回归八格和完整 ClearTree 八格都完成。** 自回归 760/760、ClearTree 760/760 请求成功。输出 token 与正式 wall 和客户端 Output tok/s 一致。ClearTree 八格 `fallback=0`。前四次 Target 捕图失败的记录仍留在下面。第五次同一对进程捕完图、预拟合 `ready` 后，按序发送了 09–16。

并发 1 的主指标是 Decode tok/s，并发 4 的主指标是 Output tok/s。加速比用该主指标除以同负载自回归格。GSM8K 准确率留在表里，不作为通过条件。

| 试验 | 负载 | 条件 | 成功 | 输出 token | 正式 wall (s) | Decode tok/s | Output tok/s | 加速比 |
|---|---|---|---:|---:|---:|---:|---:|---|
| 01 | MT-bench | 自回归，并发 1 | 80/80 | 70,171 | 2,197.567 | 32.015 | 31.931 | 未测 |
| 02 | Alpaca | 自回归，并发 1 | 100/100 | 73,446 | 2,296.096 | 32.054 | 31.987 | 未测 |
| 03 | GSM8K | 自回归，并发 1 | 100/100 | 52,615 | 1,651.427 | 31.992 | 31.860 | 未测 |
| 04 | HumanEval | 自回归，并发 1 | 100/100 | 101,395 | 3,166.493 | 32.114 | 32.021 | 未测 |
| 05 | MT-bench | 自回归，并发 4 | 80/80 | 71,044 | 591.190 | 30.625 | 120.171 | 未测 |
| 06 | Alpaca | 自回归，并发 4 | 100/100 | 73,550 | 592.729 | 31.462 | 124.087 | 未测 |
| 07 | GSM8K | 自回归，并发 4 | 100/100 | 51,341 | 444.240 | 30.056 | 115.570 | 未测 |
| 08 | HumanEval | 自回归，并发 4 | 100/100 | 101,063 | 849.744 | 30.281 | 118.933 | 未测 |
| 09 | MT-bench | 完整 ClearTree，并发 1 | 80/80 | 70,098 | 967.955 | 73.034 | 72.419 | 2.281 |
| 10 | Alpaca | 完整 ClearTree，并发 1 | 100/100 | 74,607 | 1,068.487 | 70.411 | 69.825 | 2.197 |
| 11 | GSM8K | 完整 ClearTree，并发 1 | 100/100 | 51,740 | 574.346 | 91.612 | 90.085 | 2.864 |
| 12 | HumanEval | 完整 ClearTree，并发 1 | 100/100 | 101,519 | 1,188.366 | 86.162 | 85.427 | 2.683 |
| 13 | MT-bench | 完整 ClearTree，并发 4 | 80/80 | 69,430 | 396.459 | 45.031 | 175.125 | 1.457 |
| 14 | Alpaca | 完整 ClearTree，并发 4 | 100/100 | 75,204 | 436.066 | 43.987 | 172.460 | 1.390 |
| 15 | GSM8K | 完整 ClearTree，并发 4 | 100/100 | 51,529 | 257.530 | 52.588 | 200.089 | 1.731 |
| 16 | HumanEval | 完整 ClearTree，并发 4 | 100/100 | 101,389 | 506.409 | 51.446 | 200.212 | 1.683 |

- **GSM8K：** 自回归并发 1 准确率 0.9200（92/100，wrong 0，invalid 8，truncated 8）。自回归并发 4 准确率 0.9200（92/100，wrong 1，invalid 7，truncated 9）。ClearTree 并发 1 和并发 4 都是 0.9200（92/100，wrong 0，invalid 8，truncated 8）。
- **自回归捕图：** TP0 打出 `Capture cuda graph bs [1, 2, 4]`。TP0 与 TP1 都有捕图开始和结束，耗时 9.75 秒，结束后可用内存约 4.41 GB。分段图也捕完，结束后可用内存 3.40 GB。八格 flush 是 TP0、TP1 各 8 次 `Cache flushed successfully`，HTTP `POST /flush_cache` 200 也是 8 次。
- **ClearTree Draft：** 本机卡 0 捕到 `bs=1`、`bs=2`、`bs=4`。`bs=4` 的 ntpb 到 64，没有 65；`4×65` 超过捕图 token 上限，按容量不足单独记，不算捕图失败。Rank 0 一行 `[CLEAR] ablation switches frozen=False init=flat stop=joint group=whole_batch rho=1.0 depth=online`。拟合路径打过 `no fit file`，没有 `wrote fit file`。
- **ClearTree Target：** 同一组卡、同一 0.8、同一 page 1，连续两次启动。两次都在 `bs=4` 记下 ntpb 65、33、17 后，NCCL allreduce 报 `unhandled cuda error`，进程退出。`bs=2` 和 `bs=1` 没有出现。内核在两张卡上都记下 Xid 31 MMU fault。没有 `prefit driver finished`。第一次日志在 `raw/sync/target-attempt1.log`，第二次在 `raw/sync/target-attempt2.log`。正式请求按放行条件没有发送，静态内存比例和 page size 保持事先约定。
- **ClearTree 补跑：** 162 上替换前的 `cuda_graph_runner.py` sha256 是 `f4781fc7fd9015baf4339bd0cdcbbe90f8de096c7e8a2ca2baa7408259f9e4e1`，与本机当时的 HEAD 版本一致。换上的工作区文件 sha256 是 `008a08d44924a20acbb7e5d2b31a964360f83221aa69cde1c4d5fe38de2909d5`，162 容器内核对过。备份在 `raw/sync/cuda_graph_runner.py.before-retry`。Draft 这次录制 38 张图，`Capture complete` 后 `bs=1`、`bs=2`、`bs=4` 都有；`bs=4` 的 ntpb 到 64，没有 65。Rank 0 仍是 `group=whole_batch`，拟合路径有两条 `no fit file`，没有 `wrote fit file`。Target 停在 `Warmup batches (bs=4 avail_mem=4.23 GB)`，没有 `Capturing: bs=`，也没有 `prefit driver finished`。`cuda_graph_runner.py` 第 1407 行的 `synchronize` 报 `CUDA error: an illegal memory access was encountered`。17:50:30 两张卡都记下 Xid 31，类型是 `FAULT_PDE ACCESS_TYPE_VIRT_WRITE`。日志在 `raw/sync/target-attempt3.log`。正式请求没有发送，静态内存比例、page size 和宽度列表保持事先约定。
- **ClearTree 只录制补跑：** 162 上替换前的 `cuda_graph_runner.py` sha256 是 `008a08d44924a20acbb7e5d2b31a964360f83221aa69cde1c4d5fe38de2909d5`。换上的工作区文件 sha256 是 `b0c6019a8030d6c51c5aacdf0d2db22e43526e4a3b12becac397f22e5b8e030a`，162 容器内核对过。备份在 `raw/sync/cuda_graph_runner.py.before-record`。Draft 仍录 38 张图，`bs=1`、`bs=2`、`bs=4` 都有；`bs=4` 的 ntpb 到 64，没有 65。Rank 0 是 `group=whole_batch`，两条 `no fit file`，没有 `wrote fit file`。Target 在 10:08:24 UTC 打下 `Capturing: bs=4, ntpb=65`，10:08:27 UTC 打下 `Capturing: bs=4, ntpb=33`。随后 `_capture_graph` 里的 `run_once` 走到 `get_masked_input_and_mask`，Dynamo 在 `cudaStreamCaptureStatusActive` 时调用 `CUDAGeneratorImpl::current_seed`，进程退出。`bs=2` 和 `bs=1` 没有出现，也没有 `prefit driver finished`。内核在 17:50:30 之后没有新的 Xid。日志在 `raw/sync/target-attempt4.log`。正式请求没有发送，静态内存比例、page size 和宽度列表保持事先约定。
- **ClearTree 第五次补跑：** 162 容器内 `cuda_graph_runner.py` sha256 是 `38a5f720f08cab0c5e60df56978f38a337ab8a3c60228efc4edb0744c34d3674`，`triton_backend.py` 是 `8451a20bf653deeff635f9224f3276d2b7f9c9142a7be49d9a679b36df96f2be`，`vocab_parallel_embedding.py` 是 `39319a6ca236fe36b81f544e9e7152c2bceb758a348206de26dbc0cb5d560e83`。Draft host pid 3819398，Target host pid 2201900。Draft 两条 `no fit file`，一次 `wrote fit file`，Rank 0 是 `group=whole_batch`。Draft 捕图 38 行，`bs=1`、`bs=2`、`bs=4` 都有；`bs=4` 的 ntpb 到 64，没有 65，按容量不足记。Target 捕图 21 行，`bs=1`、`bs=2`、`bs=4` 的 ntpb 都含 65、33、17、9、5、3、1，并有一行 `prefit driver finished state=ready`。没有形状不一致、`group=select`、NCCL/CUDA 非法访问或 `current_seed`。内核最新 Xid 仍是 17:50:30 的旧记录。拟合文件 sha256 是 `3f60594cee6cb7e245f2ca6bdcb51e19962cfe786cf4f76059e162a307c9979e`，副本在 `raw/sync/clear_tree_fit.attempt5.json`。正式八格在同一对进程上按序完成，每格 `fallback=0`。八格 flush 是 TP0、TP1 各 8 次 `Cache flushed successfully`，HTTP `POST /flush_cache` 200 也是 8 次。日志在 `raw/draft-attempt5.log` 和 `raw/sync/target-attempt5.log`。
- **清理：** 自回归按身份停掉 host pid 855340。前两份 Target 自行退出。第一份 Draft 按身份对容器 nspid 227719 发 SIGTERM 后退出。第三次补跑的 Target host pid 1745787 在捕图中退出，Draft host pid 3378966 对容器 nspid 228107、228169、228170、228171 发 SIGTERM 后 session 已空。这次 Target host pid 1799604 在第二档录制中退出。Draft 身份仍是 host pid 3432437、start ticks 85917570、sid 3432437、uid 0，对容器 nspid 228584、228654、228655、228656 发 SIGTERM 后 session 已空。停完本机卡 0 空闲、162 两张卡空闲，30000、30001 与 30029 已释放，原 `ssh -N` 隧道身份未变。拟合文件仍不存在。第五次补跑结束后，Draft 身份仍是 host pid 3819398、start ticks 86715696、sid 3819398、uid 0，对容器 nspid 229199、229261、229262、229263 发 SIGTERM 后 session 已空。Target 身份仍是 host pid 2201900、start ticks 530260252、sid 2201900、uid 0，对容器 nspid 17228、17337、17338、17339、17340 发 SIGTERM 后 session 已空。本机卡 0 仍是 316 MiB、无计算进程，162 两张卡是 1 MiB，30000、30001 与 30029 已释放。隧道仍是 pid 2942535、start ticks 6395800、uid 1008、boot `fce60926-19f1-4f77-809c-99f60f024b73`。内核没有新的 Xid。这次预拟合写下的 `clear_tree_fit.json` 还在 Draft 包目录，副本在 `raw/sync/clear_tree_fit.attempt5.json`。

`accept_logs.py` 核对了 01–16 的请求数、输出 token 和 wall 吞吐。ClearTree 八格 fallback 为 0，`hold_invalid` 为 0。Target 捕图 21 行，Draft 捕图 38 行，预拟合状态是 `ready`。详见 [验收](checks.json) 和 [汇总](summary.json)。
