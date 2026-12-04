# 运行

## 事先

- 运行号：`2026-12-03-c`
- 要回答的问题：STANDALONE_REMOTE 的 EAGLE-2 树在三对模型上，文本混合集为每个并发选出的 (K, D) 是什么，以及用这组参数跑正式集时的客户端吞吐。Qwen3-VL 的 RSTeller 和 WaterCaption 不另调参。一格一次，不是 ABAB，也不是同一条件的重复。
- 对照的上一次保留运行：`2026-12-02-e` 的选格方式。算法改成 STANDALONE_REMOTE。
- 相对那次运行改了什么：不跑 OPT。并发 1 的 topk 是 8，并发 4 的 topk 是 4。A 段固定 D=6 扫 K，B 段在优胜 K 上扫 D。`SGLANG_NPU_SR_FIXED_ACCEPT=0`。

温度 0，`--max-new-tokens 1024`，`--request-rate inf`。混合集 `sr_tune_mix10.jsonl` 40 条，文件顺序，不打乱。正式集 GSM8K、Alpaca、HumanEval 各 100 条，MT-bench 第一轮 80 条。Qwen3-VL 再跑 RSTeller 和 WaterCaption 各 100 条，不加 BLEU/ROUGE。每格客户端预热第一条，然后 `--flush-cache`。预热和 flush 不计入正式 wall。请求在 NPU 容器里发往 `127.0.0.1:30000`。

两个 32B Target 使用物理卡 2 和 3、`--tp 2`。Qwen2.5-14B-Instruct 只用物理卡 2、`--tp 1`。Target 是 `--device npu --attention-backend ascend --mm-attention-backend ascend_attn --page-size 128 --mem-fraction-static 0.8`。Draft 是 `--device cuda --attention-backend triton --page-size 1 --tp 1 --mem-fraction-static 0.6`，VL Draft 再加 `--mm-attention-backend triton_attn`。两端 `--speculative-algorithm STANDALONE_REMOTE`，`--speculative-verify-mode greedy`，`--speculative-eagle-topk` 为该并发的 topk，`--speculative-num-steps` 为 D，`--speculative-num-draft-tokens` 为 K+1。`--max-running-requests 4`，`--cuda-graph-bs 1 2 4`。不传 `--disable-cuda-graph`，不传 `--cuda-graph-max-bs`，不传 RPD。

RPC 用已经存在的 30019 隧道，地址写 `localhost`。先等 Draft 的 HTTP 就绪并在听 30019，再起 Target。换模型、topk、K 或 D 时两端都重启。同一组参数上的正式数据集不重启。每个模型先做完并发 1，再做并发 4。

Target 环境是 `SGLANG_NPU_SR_TARGET_TREE_FIA=1`、`SGLANG_NPU_SR_TARGET_UPDATE_OVERLAP=1`、`SGLANG_NPU_SR_TARGET_GRAPH_WARMUP=1`、`SGLANG_NPU_SR_TARGET_BAKED_KV=0`、`SGLANG_NPU_SR_FIXED_ACCEPT=0`。不设 KV 桶，不设 `SGLANG_NPU_SR_TREE_WARMUP`。Draft 不设 `SGLANG_NPU_*`、`SGLANG_OPT_*`、`SGLANG_CLEAR_*`。

验证图预热完成行要出现，且 `baked=0 tree=15`。15 来自 batch 1、2、4 乘以默认 KV 桶 256、512、1024、2048、4096；`ntpb=1` 的解码图不进这组。捕图日志要有 `Capturing: bs=` 的 1、2、4。启动日志要有 `fixed accept requested=False effective=False` 和 `reason=env off`。

选格只看混合集。每个来源用 Decode tok/s，相对本段该来源的最好格归一化，再取四源等权几何平均。整段 wall 吞吐写入结果，不参与选格。与最高分相差不足 3% 视为相同：扫 K 时取较小 K，扫 D 时取较小 D。各来源自己的最优格只记在 `raw/selection.json`。输出 token 总数只记录，不作为停止条件。

A 段都是 D=6。三个模型的并发 1 都是 topk 8、K 为 16、32、64，优胜 16 时补 8；64 胜不再外扩，因为 `--speculative-num-draft-tokens` 的捕图上限是 65。并发 4 都是 topk 4、K 为 4、8、16，优胜 16 时补 32，优胜 4 时补 2，这时 draft tokens 为 3。补档并进 A 段再排一次。B 段只在这个 K 上跑 D=5 和 D=7，D=6 用已有分数。7 胜补 8，5 胜补 4，再排一次。未触发的边界格记「未触发」，不回改这一节。

K 到 draft tokens 的对应是 2→3、4→5、8→9、16→17、32→33、64→65。

| 试验 | 负载 | 条件 | 第几次 | 阶段 |
|---|---|---|---|---|
| 01–03 | 混合集 40 | Qwen3-VL，卡 2,3，tp 2，topk 8，D=6，K=16、32、64，并发 1 | 1 | 正式 |
| 04 | 混合集 40 | 同上，K 为 01–03 优胜向外一档；只有 16 胜才跑，实际 K=8 | 1 | 正式 |
| 05–06 | 混合集 40 | 同上，A 段最终 K，D=5 和 D=7，并发 1 | 1 | 正式 |
| 07 | 混合集 40 | 同上，D 向外一档；7 胜为 8，5 胜为 4，6 胜未触发 | 1 | 正式 |
| 08–13 | 正式集 | 同上，并发 1 最终 (K, D)：gsm8k、alpaca、mtbench、humaneval、rsteller、watercaption | 1 | 正式 |
| 14–16 | 混合集 40 | Qwen3-VL，topk 4，D=6，K=4、8、16，并发 4 | 1 | 正式 |
| 17 | 混合集 40 | 同上，K 向外一档；16 胜为 32，4 胜为 2，8 胜未触发 | 1 | 正式 |
| 18–20 | 混合集 40 | 同上，D 扫描和边界，规则同 05–07，并发 4 | 1 | 正式 |
| 21–26 | 正式集 | 同上，并发 4 最终 (K, D)，六套数据集 | 1 | 正式 |
| 27–37 | 混合集与四个文本集 | Qwen3-32B，卡 2,3，tp 2；格子对应 01–11，没有图文集 | 1 | 正式 |
| 38–48 | 混合集与四个文本集 | Qwen3-32B，并发 4；格子对应 14–24 | 1 | 正式 |
| 49–59 | 混合集与四个文本集 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 1；格子对应 27–37 | 1 | 正式 |
| 60–70 | 混合集与四个文本集 | Qwen2.5-14B-Instruct，并发 4；格子对应 38–48 | 1 | 正式 |

## 结果

未完成。隧道身份变化。已跑各格的数字如下。
输出 token 总数的格间偏离只记在各格的 token_drift_ratio，不作为停止条件。

选格见 `raw/selection.json`。各来源自己的最优格只作描述。

| 试验 | 模型 | 阶段 | K | D | topk | 负载 | 并发 | 成功 | 输出 token | 正式 wall (s) | wall tok/s | Decode tok/s | 接受 token | flush |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 01 | Qwen3-VL-32B-Instruct | stage1 | 16 | 6 | 8 | mix | 1 | 40/40 | 17333.0 | 315.965 | 54.857 | 55.252 | 14214.0 | 2/1 |
| 02 | Qwen3-VL-32B-Instruct | stage1 | 32 | 6 | 8 | mix | 1 | 40/40 | 17901.0 | 315.252 | 56.783 | 57.198 | 14894.0 | 2/1 |
| 03 | Qwen3-VL-32B-Instruct | stage1 | 64 | 6 | 8 | mix | 1 | 40/40 | 16894.0 | 301.969 | 55.946 | 56.436 | 14177.0 | 2/1 |
| 04 | Qwen3-VL-32B-Instruct | boundary_k |  |  |  | mix | 1 | 未触发 |  |  |  |  |  |  |
| 05 | Qwen3-VL-32B-Instruct | stage2 | 32 | 5 | 8 | mix | 1 | 40/40 | 17207.0 | 327.03 | 52.616 | 52.997 | 13980.0 | 2/1 |
| 06 | Qwen3-VL-32B-Instruct | stage2 | 32 | 7 | 8 | mix | 1 | 40/40 | 17533.0 | 300.935 | 58.262 | 58.716 | 14795.0 | 2/1 |
| 07 | Qwen3-VL-32B-Instruct | boundary_d |  |  |  | mix | 1 | 未触发 |  |  |  |  |  |  |
| 08 | Qwen3-VL-32B-Instruct | official | 32 | 6 | 8 | gsm8k | 1 | 100/100 | 13368.0 | 225.954 | 59.163 | 61.107 | 11446.0 | 2/1 |
| 09 | Qwen3-VL-32B-Instruct | official | 32 | 6 | 8 | alpaca | 1 | 100/100 | 33642.0 | 696.413 | 48.308 | 48.645 | 26899.0 | 2/1 |
| 10 | Qwen3-VL-32B-Instruct | official | 32 | 6 | 8 | mtbench | 1 | 80/80 | 40385.0 | 820.635 | 49.212 | 49.472 | 32481.0 | 2/1 |
| 11 | Qwen3-VL-32B-Instruct | official | 32 | 6 | 8 | humaneval | 1 | 100/100 | 53583.0 | 873.326 | 61.355 | 61.77 | 45275.0 | 2/1 |
| 12 | Qwen3-VL-32B-Instruct | official | 32 | 6 | 8 | rsteller | 1 | 100/100 | 46366.0 | 1085.138 | 42.728 | 43.215 | 35994.0 | 2/1 |
| 13 | Qwen3-VL-32B-Instruct | official | 32 | 6 | 8 | watercaption | 1 | 100/100 | 29875.0 | 751.816 | 39.737 | 42.941 | 23797.0 | 2/1 |
| 14 | Qwen3-VL-32B-Instruct | stage1 | 4 | 6 | 4 | mix | 4 | 40/40 | 17177.0 | 135.155 | 127.091 | 33.88 | 12470.0 | 2/1 |
| 15 | Qwen3-VL-32B-Instruct | stage1 | 8 | 6 | 4 | mix | 4 | 40/40 | 17098.0 | 108.964 | 156.914 | 42.652 | 13518.0 | 2/1 |
| 16 | Qwen3-VL-32B-Instruct | stage1 | 16 | 6 | 4 | mix | 4 | 40/40 | 17182.0 | 99.652 | 172.42 | 47.02 | 14039.0 | 2/1 |
| 17 | Qwen3-VL-32B-Instruct | boundary_k | 32 | 6 | 4 | mix | 4 | 40/40 | 17016.0 | 109.484 | 155.42 | 41.129 | 14085.0 | 2/1 |
| 18 | Qwen3-VL-32B-Instruct | stage2 | 16 | 5 | 4 | mix | 4 | 40/40 | 17496.0 | 103.101 | 169.697 | 45.045 | 14011.0 | 2/1 |
| 19 | Qwen3-VL-32B-Instruct | stage2 | 16 | 7 | 4 | mix | 4 | 40/40 | 16637.0 | 96.495 | 172.414 | 46.357 | 13700.0 | 2/1 |
| 20 | Qwen3-VL-32B-Instruct | boundary_d |  |  |  | mix | 4 | 未触发 |  |  |  |  |  |  |
| 21 | Qwen3-VL-32B-Instruct | official | 16 | 6 | 4 | gsm8k | 4 | 100/100 | 13948.0 | 78.281 | 178.179 | 48.751 | 11698.0 | 2/1 |
| 22 | Qwen3-VL-32B-Instruct | official | 16 | 6 | 4 | alpaca | 4 | 100/100 | 33187.0 | 222.647 | 149.057 | 38.709 | 25626.0 | 2/1 |
| 23 | Qwen3-VL-32B-Instruct | official | 16 | 6 | 4 | mtbench | 4 | 80/80 | 40261.0 | 262.149 | 153.58 | 39.974 | 31381.0 | 2/1 |
| 24 | Qwen3-VL-32B-Instruct | official | 16 | 6 | 4 | humaneval | 4 | 100/100 | 52033.0 | 264.576 | 196.665 | 52.161 | 43421.0 | 2/1 |
| 25 | Qwen3-VL-32B-Instruct | official | 16 | 6 | 4 | rsteller | 4 | 100/100 | 45990.0 | 362.053 | 127.025 | 33.106 | 34168.0 | 2/1 |
| 26 | Qwen3-VL-32B-Instruct | official | 16 | 6 | 4 | watercaption | 4 | 100/100 | 30133.0 | 300.868 | 100.154 | 27.027 | 23009.0 | 2/1 |
| 27 | Qwen3-32B | stage1 | 16 | 6 | 8 | mix | 1 | 40/40 | 32375.0 | 647.854 | 49.973 | 50.144 | 25035.0 | 2/1 |
| 28 | Qwen3-32B | stage1 | 32 | 6 | 8 | mix | 1 | 40/40 | 32339.0 | 605.234 | 53.432 | 53.639 | 25778.0 | 2/1 |
| 29 | Qwen3-32B | stage1 | 64 | 6 | 8 | mix | 1 | 40/40 | 32387.0 | 596.966 | 54.253 | 54.464 | 26307.0 | 2/1 |
| 30 | Qwen3-32B | boundary_k |  |  |  | mix | 1 | 未触发 |  |  |  |  |  |  |
| 31 | Qwen3-32B | stage2 | 32 | 5 | 8 | mix | 1 | 40/40 | 32000.0 | 613.967 | 52.12 | 52.321 | 25093.0 | 2/1 |
| 32 | Qwen3-32B | stage2 | 32 | 7 | 8 | mix | 1 | 40/40 | 32321.0 | 609.056 | 53.067 | 53.272 | 25948.0 | 2/1 |
| 33 | Qwen3-32B | boundary_d |  |  |  | mix | 1 | 未触发 |  |  |  |  |  |  |
| 34 | Qwen3-32B | official | 32 | 6 | 8 | gsm8k | 1 | 100/100 | 43331.0 | 679.444 | 63.774 | 64.363 | 36256.0 | 2/1 |
| 35 | Qwen3-32B | official | 32 | 6 | 8 | alpaca | 1 | 100/100 | 78603.0 | 1618.633 | 48.561 | 48.715 | 60732.0 | 2/1 |
| 36 | Qwen3-32B | official | 32 | 6 | 8 | mtbench | 1 | 80/80 | 72416.0 | 1437.172 | 50.388 | 50.539 | 56500.0 | 2/1 |
| 37 | Qwen3-32B | official | 32 | 6 | 8 | humaneval | 1 | 100/100 | 101187.0 | 1788.814 | 56.567 | 56.749 | 81648.0 | 2/1 |
| 38 | Qwen3-32B | stage1 | 4 | 6 | 4 | mix | 4 | 40/40 | 31882.0 | 245.838 | 129.687 | 33.236 | 21456.0 | 2/1 |
| 39 | Qwen3-32B | stage1 | 8 | 6 | 4 | mix | 4 | 40/40 | 31758.0 | 208.775 | 152.116 | 39.112 | 23377.0 | 2/1 |
| 40 | Qwen3-32B | stage1 | 16 | 6 | 4 | mix | 4 | 40/40 | 32331.0 | 197.433 | 163.757 | 41.524 | 24884.0 | 2/1 |
| 41 | Qwen3-32B | boundary_k | 32 | 6 | 4 | mix | 4 | 40/40 | 32220.0 | 217.238 | 148.317 | 38.037 | 25574.0 | 2/1 |
| 42 | Qwen3-32B | stage2 | 16 | 5 | 4 | mix | 4 | 40/40 | 32061.0 | 193.268 | 165.888 | 42.508 | 24368.0 | 2/1 |
| 43 | Qwen3-32B | stage2 | 16 | 7 | 4 | mix | 4 | 40/40 | 31987.0 | 193.921 | 164.949 | 42.33 | 24909.0 | 2/1 |
| 44 | Qwen3-32B | boundary_d | 16 | 4 | 4 | mix | 4 | 40/40 | 32511.0 | 206.172 | 157.689 | 40.244 | 24120.0 | 2/1 |
| 45 | Qwen3-32B | official | 16 | 5 | 4 | gsm8k | 4 | 100/100 | 44171.0 | 231.512 | 190.794 | 49.284 | 35522.0 | 2/1 |
| 46 | Qwen3-32B | official | 16 | 5 | 4 | alpaca | 4 | 100/100 | 78199.0 | 506.862 | 154.281 | 39.111 | 57635.0 | 2/1 |
| 47 | Qwen3-32B | official | 16 | 5 | 4 | mtbench | 4 | 80/80 | 73061.0 | 475.987 | 153.494 | 39.709 | 54429.0 | 2/1 |
| 48 | Qwen3-32B | official | 16 | 5 | 4 | humaneval | 4 | 100/100 | 100612.0 | 588.188 | 171.054 | 43.988 | 77755.0 | 2/1 |
| 49 | Qwen2.5-14B-Instruct | stage1 | 16 | 6 | 8 | mix | 1 | 40/40 | 12408.0 | 170.897 | 72.605 | 73.188 | 10092.0 | 1/1 |
| 50 | Qwen2.5-14B-Instruct | stage1 | 32 | 6 | 8 | mix | 1 | 40/40 | 12156.0 | 158.747 | 76.574 | 77.24 | 10078.0 | 1/1 |
| 51 | Qwen2.5-14B-Instruct | stage1 | 64 | 6 | 8 | mix | 1 | 40/40 | 12146.0 | 161.924 | 75.011 | 75.647 | 10159.0 | 1/1 |
| 52 | Qwen2.5-14B-Instruct | boundary_k |  |  |  | mix | 1 | 未触发 |  |  |  |  |  |  |
| 53 | Qwen2.5-14B-Instruct | stage2 | 32 | 5 | 8 | mix | 1 | 40/40 | 12183.0 | 169.933 | 71.693 | 72.271 | 9891.0 | 1/1 |
| 54 | Qwen2.5-14B-Instruct | stage2 | 32 | 7 | 8 | mix | 1 | 40/40 | 12187.0 | 153.198 | 79.55 | 80.281 | 10259.0 | 1/1 |
| 55 | Qwen2.5-14B-Instruct | boundary_d | 32 | 8 | 8 | mix | 1 | 40/40 | 11904.0 | 147.491 | 80.71 | 81.483 | 10102.0 | 1/1 |
| 56 | Qwen2.5-14B-Instruct | official | 32 | 7 | 8 | gsm8k | 1 | 100/100 | 15167.0 | 172.944 | 87.699 | 90.119 | 13132.0 | 1/1 |
| 57 | Qwen2.5-14B-Instruct | official | 32 | 7 | 8 | alpaca | 1 | 100/100 | 22370.0 | 350.747 | 63.778 | 64.127 | 17881.0 | 1/1 |
| 58 | Qwen2.5-14B-Instruct | official | 32 | 7 | 8 | mtbench | 1 | 80/80 | 28528.0 | 407.481 | 70.011 | 70.379 | 23318.0 | 1/1 |
| 59 | Qwen2.5-14B-Instruct | official | 32 | 7 | 8 | humaneval | 1 | 100/100 | 40012.0 | 435.525 | 91.871 | 92.616 | 34438.0 | 1/1 |
| 60 | Qwen2.5-14B-Instruct | stage1 | 4 | 6 | 4 | mix | 4 | 40/40 | 12197.0 | 70.801 | 172.271 | 46.604 | 8843.0 | 1/1 |
| 61 | Qwen2.5-14B-Instruct | stage1 | 8 | 6 | 4 | mix | 4 | 40/40 | 12090.0 | 56.822 | 212.771 | 58.249 | 9525.0 | 1/1 |
| 62 | Qwen2.5-14B-Instruct | stage1 | 16 | 6 | 4 | mix | 4 | 40/40 | 12180.0 | 54.05 | 225.345 | 61.165 | 9876.0 | 1/1 |
| 63 | Qwen2.5-14B-Instruct | boundary_k | 32 | 6 | 4 | mix | 4 | 40/40 | 12432.0 | 56.59 | 219.686 | 58.134 | 10265.0 | 1/1 |
| 64 | Qwen2.5-14B-Instruct | stage2 | 16 | 5 | 4 | mix | 4 | 40/40 | 11876.0 | 53.542 | 221.808 | 59.186 | 9426.0 | 1/1 |
| 65 | Qwen2.5-14B-Instruct | stage2 | 16 | 7 | 4 | mix | 4 | 40/40 | 12178.0 | 49.258 | 247.23 | 65.025 | 10033.0 | 1/1 |
| 66 | Qwen2.5-14B-Instruct | boundary_d | 16 | 8 | 4 | mix | 4 | 40/40 | 12417.0 | 53.256 | 233.158 | 63.329 | 10268.0 | 1/1 |
| 67 | Qwen2.5-14B-Instruct | official | 16 | 7 | 4 | gsm8k | 4 | 100/100 | 15160.0 | 59.986 | 252.727 | 69.364 | 12913.0 | 1/1 |
| 68 | Qwen2.5-14B-Instruct | official | 16 | 7 | 4 | alpaca | 4 | 100/100 | 22550.0 | 115.742 | 194.83 | 50.555 | 17471.0 | 1/1 |
| 69 | Qwen2.5-14B-Instruct | official | 16 | 7 | 4 | mtbench | 4 | 80/80 | 28580.0 | 134.808 | 212.005 | 56.489 | 22642.0 | 1/1 |
| 70 | Qwen2.5-14B-Instruct | official | 16 | 7 | 4 | humaneval | 4 | 100/100 | 40122.0 | 140.883 | 284.79 | 74.833 | 34006.0 | 1/1 |

清理和隧道核对见各 `raw/target-*/`、`raw/draft-*/` 与 `raw/sync/tunnels-after.txt`。
