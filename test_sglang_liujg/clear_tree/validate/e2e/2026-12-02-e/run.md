# 运行

## 事先

- 运行号：`2026-12-02-e`
- 要回答的问题：OPT_TREE_REMOTE 在三对模型上，文本混合集选出的每个并发的 (N, τ) 是什么，以及用这组参数跑正式集时的客户端吞吐。Qwen3-VL 的 RSTeller 和 WaterCaption 不另调参，沿用同一组。一格一次，不是 ABAB，也不是同一条件的重复。
- 对照的上一次保留运行：无。这不是 ClearTree 对照。
- 相对那次运行改了什么：两端启用 OPT_TREE_REMOTE。不跑拟合、账本或 ClearTree 开关。

温度 0，`--max-new-tokens 1024`，`--request-rate inf`。混合集 `sr_tune_mix10.jsonl` 40 条，文件顺序，不打乱。正式集 GSM8K、Alpaca、HumanEval 各 100 条，MT-bench 第一轮 80 条。Qwen3-VL 再跑 RSTeller 和 WaterCaption 各 100 条，不加 BLEU/ROUGE。每格客户端预热第一条，然后 `--flush-cache`。预热和 flush 不计入正式 wall。请求在 NPU 容器里发往 `127.0.0.1:30000`。

两个 32B Target 使用物理卡 2 和 3、`--tp 2`。Qwen2.5-14B-Instruct 只用物理卡 2、`--tp 1`。Target 是 `--device npu --attention-backend ascend --mm-attention-backend ascend_attn --page-size 128 --mem-fraction-static 0.8`。Draft 是 `--device cuda --attention-backend triton --page-size 1 --tp 1 --mem-fraction-static 0.6`，VL Draft 再加 `--mm-attention-backend triton_attn`。两端 `--opt-tree-max-depth 10`，不手写 `--speculative-num-draft-tokens` 和 `--speculative-num-steps`。验证是 `--speculative-verify-mode greedy`。`--max-running-requests 4`，`--cuda-graph-bs 1 2 4`。不传 `--disable-cuda-graph`，不传 `--skip-server-warmup`，不传 RPD。

RPC 用已经存在的 30019 隧道，地址写 `localhost`。先等 Draft 的 HTTP 就绪并在听 30019，再起 Target。换模型或换 N 时两端都重启。只换 τ 时只重启 Draft，Target 的 `--opt-tree-tau` 保持 0.3。Target 运行时不读 τ，握手形状是 `(N, 10, N)`。换并发或换数据集不重启。

Target 环境是 `SGLANG_NPU_SR_TARGET_TREE_FIA=1`、`SGLANG_NPU_SR_TARGET_UPDATE_OVERLAP=1`、`SGLANG_NPU_SR_TARGET_GRAPH_WARMUP=1`、`SGLANG_NPU_SR_TARGET_BAKED_KV=0`。Draft 环境是 `SGLANG_OPT_DRAFT_LOOKAHEAD=1`、`SGLANG_OPT_TREE_KV_REUSE=1`。不设置 `SGLANG_OPT_PROBE_LAYER_WAIT`、`SGLANG_FORK_*`、`SGLANG_CLEAR_*`。层前瞻只在 batch 为 1 时生效，并发 4 走原来的按层扩树。

验证图预热完成行要出现，且 `baked=0 tree=15`。15 来自 batch 1、2、4 乘以默认 KV 桶 256、512、1024、2048、4096；`ntpb=1` 的解码图不进这组。捕图日志要有 `Capturing: bs=` 的 1、2、4。

选格只看混合集。每个来源用 Decode tok/s，相对本段该来源的最好格归一化，再取四源等权几何平均。整段 wall 吞吐写入结果，不参与选格。与最高分相差不足 3% 视为相同：扫 N 时取较小 N，扫 τ 时取较大 τ。各来源自己的最优格只记在 `raw/selection.json`。同一请求清单上，输出 token 总数相对已完成同清单各格的中位数偏离超过 2% 就停下。

第一段都在 τ=0.3。Qwen3-VL 并发 1 的 N 是 8、16、32，优胜 32 时补 64，优胜 8 时补 4；并发 4 的 N 是 4、8、16，优胜 16 时补 32。Qwen3-32B 和 Qwen2.5-14B 并发 1 的 N 是 16、32、64，优胜 16 时补 8；并发 4 的 N 是 4、8、16，优胜 16 时补 32。补档只向外一档，仍用 τ=0.3，并进第一段再排一次。第二段只在这个 N 上跑 τ=0.15 和 0.6。未触发的边界格记「未触发」，不回改这一节。

混合集里的 MT-Bench 与正式集的重叠清单在开跑时写入 `raw/sync/mix-overlap.txt`。文件本身不改。

| 试验 | 负载 | 条件 | 第几次 | 阶段 |
|---|---|---|---|---|
| 01 | 混合集 40 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，N=8，τ=0.3，并发 1 | 1 | 正式 |
| 02 | 混合集 40 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，N=8，τ=0.3，并发 4 | 1 | 正式 |
| 03 | 混合集 40 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，N=16，τ=0.3，并发 1 | 1 | 正式 |
| 04 | 混合集 40 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，N=16，τ=0.3，并发 4 | 1 | 正式 |
| 05 | 混合集 40 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，N=32，τ=0.3，并发 1 | 1 | 正式 |
| 06 | 混合集 40 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，N=4，τ=0.3，并发 4 | 1 | 正式 |
| 07 | 混合集 40 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，并发 1，τ=0.3，N 为该并发第一段优胜值向外一档 | 1 | 正式 |
| 08 | 混合集 40 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，并发 4，τ=0.3，N 为该并发第一段优胜值向外一档 | 1 | 正式 |
| 09 | 混合集 40 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，并发 1，τ=0.15，N 为该并发优胜宽度 | 1 | 正式 |
| 10 | 混合集 40 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，并发 1，τ=0.6，N 为该并发优胜宽度 | 1 | 正式 |
| 11 | 混合集 40 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，并发 4，τ=0.15，N 为该并发优胜宽度 | 1 | 正式 |
| 12 | 混合集 40 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，并发 4，τ=0.6，N 为该并发优胜宽度 | 1 | 正式 |
| 13 | gsm8k 100 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，并发 1，该并发最终 (N, τ) | 1 | 正式 |
| 14 | alpaca 100 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，并发 1，该并发最终 (N, τ) | 1 | 正式 |
| 15 | mtbench 80 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，并发 1，该并发最终 (N, τ) | 1 | 正式 |
| 16 | humaneval 100 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，并发 1，该并发最终 (N, τ) | 1 | 正式 |
| 17 | rsteller 100 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，并发 1，该并发最终 (N, τ) | 1 | 正式 |
| 18 | watercaption 100 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，并发 1，该并发最终 (N, τ) | 1 | 正式 |
| 19 | gsm8k 100 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，并发 4，该并发最终 (N, τ) | 1 | 正式 |
| 20 | alpaca 100 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，并发 4，该并发最终 (N, τ) | 1 | 正式 |
| 21 | mtbench 80 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，并发 4，该并发最终 (N, τ) | 1 | 正式 |
| 22 | humaneval 100 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，并发 4，该并发最终 (N, τ) | 1 | 正式 |
| 23 | rsteller 100 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，并发 4，该并发最终 (N, τ) | 1 | 正式 |
| 24 | watercaption 100 | Qwen3-VL-32B-Instruct，卡 2,3，tp 2，并发 4，该并发最终 (N, τ) | 1 | 正式 |
| 25 | 混合集 40 | Qwen3-32B，卡 2,3，tp 2，N=16，τ=0.3，并发 1 | 1 | 正式 |
| 26 | 混合集 40 | Qwen3-32B，卡 2,3，tp 2，N=16，τ=0.3，并发 4 | 1 | 正式 |
| 27 | 混合集 40 | Qwen3-32B，卡 2,3，tp 2，N=32，τ=0.3，并发 1 | 1 | 正式 |
| 28 | 混合集 40 | Qwen3-32B，卡 2,3，tp 2，N=64，τ=0.3，并发 1 | 1 | 正式 |
| 29 | 混合集 40 | Qwen3-32B，卡 2,3，tp 2，N=4，τ=0.3，并发 4 | 1 | 正式 |
| 30 | 混合集 40 | Qwen3-32B，卡 2,3，tp 2，N=8，τ=0.3，并发 4 | 1 | 正式 |
| 31 | 混合集 40 | Qwen3-32B，卡 2,3，tp 2，并发 1，τ=0.3，N 为该并发第一段优胜值向外一档 | 1 | 正式 |
| 32 | 混合集 40 | Qwen3-32B，卡 2,3，tp 2，并发 4，τ=0.3，N 为该并发第一段优胜值向外一档 | 1 | 正式 |
| 33 | 混合集 40 | Qwen3-32B，卡 2,3，tp 2，并发 1，τ=0.15，N 为该并发优胜宽度 | 1 | 正式 |
| 34 | 混合集 40 | Qwen3-32B，卡 2,3，tp 2，并发 1，τ=0.6，N 为该并发优胜宽度 | 1 | 正式 |
| 35 | 混合集 40 | Qwen3-32B，卡 2,3，tp 2，并发 4，τ=0.15，N 为该并发优胜宽度 | 1 | 正式 |
| 36 | 混合集 40 | Qwen3-32B，卡 2,3，tp 2，并发 4，τ=0.6，N 为该并发优胜宽度 | 1 | 正式 |
| 37 | gsm8k 100 | Qwen3-32B，卡 2,3，tp 2，并发 1，该并发最终 (N, τ) | 1 | 正式 |
| 38 | alpaca 100 | Qwen3-32B，卡 2,3，tp 2，并发 1，该并发最终 (N, τ) | 1 | 正式 |
| 39 | mtbench 80 | Qwen3-32B，卡 2,3，tp 2，并发 1，该并发最终 (N, τ) | 1 | 正式 |
| 40 | humaneval 100 | Qwen3-32B，卡 2,3，tp 2，并发 1，该并发最终 (N, τ) | 1 | 正式 |
| 41 | gsm8k 100 | Qwen3-32B，卡 2,3，tp 2，并发 4，该并发最终 (N, τ) | 1 | 正式 |
| 42 | alpaca 100 | Qwen3-32B，卡 2,3，tp 2，并发 4，该并发最终 (N, τ) | 1 | 正式 |
| 43 | mtbench 80 | Qwen3-32B，卡 2,3，tp 2，并发 4，该并发最终 (N, τ) | 1 | 正式 |
| 44 | humaneval 100 | Qwen3-32B，卡 2,3，tp 2，并发 4，该并发最终 (N, τ) | 1 | 正式 |
| 45 | 混合集 40 | Qwen2.5-14B-Instruct，卡 2，tp 1，N=16，τ=0.3，并发 1 | 1 | 正式 |
| 46 | 混合集 40 | Qwen2.5-14B-Instruct，卡 2，tp 1，N=16，τ=0.3，并发 4 | 1 | 正式 |
| 47 | 混合集 40 | Qwen2.5-14B-Instruct，卡 2，tp 1，N=32，τ=0.3，并发 1 | 1 | 正式 |
| 48 | 混合集 40 | Qwen2.5-14B-Instruct，卡 2，tp 1，N=64，τ=0.3，并发 1 | 1 | 正式 |
| 49 | 混合集 40 | Qwen2.5-14B-Instruct，卡 2，tp 1，N=4，τ=0.3，并发 4 | 1 | 正式 |
| 50 | 混合集 40 | Qwen2.5-14B-Instruct，卡 2，tp 1，N=8，τ=0.3，并发 4 | 1 | 正式 |
| 51 | 混合集 40 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 1，τ=0.3，N 为该并发第一段优胜值向外一档 | 1 | 正式 |
| 52 | 混合集 40 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 4，τ=0.3，N 为该并发第一段优胜值向外一档 | 1 | 正式 |
| 53 | 混合集 40 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 1，τ=0.15，N 为该并发优胜宽度 | 1 | 正式 |
| 54 | 混合集 40 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 1，τ=0.6，N 为该并发优胜宽度 | 1 | 正式 |
| 55 | 混合集 40 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 4，τ=0.15，N 为该并发优胜宽度 | 1 | 正式 |
| 56 | 混合集 40 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 4，τ=0.6，N 为该并发优胜宽度 | 1 | 正式 |
| 57 | gsm8k 100 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 1，该并发最终 (N, τ) | 1 | 正式 |
| 58 | alpaca 100 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 1，该并发最终 (N, τ) | 1 | 正式 |
| 59 | mtbench 80 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 1，该并发最终 (N, τ) | 1 | 正式 |
| 60 | humaneval 100 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 1，该并发最终 (N, τ) | 1 | 正式 |
| 61 | gsm8k 100 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 4，该并发最终 (N, τ) | 1 | 正式 |
| 62 | alpaca 100 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 4，该并发最终 (N, τ) | 1 | 正式 |
| 63 | mtbench 80 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 4，该并发最终 (N, τ) | 1 | 正式 |
| 64 | humaneval 100 | Qwen2.5-14B-Instruct，卡 2，tp 1，并发 4，该并发最终 (N, τ) | 1 | 正式 |

## 结果

61 格有正式请求，其余边界格未触发。每格成功数等于该格条数。Algorithm 为 OPT_TREE_REMOTE，验证是 greedy，steps 为 10。Target 的 --opt-tree-tau 保持 0.3。预热后的 flush 有 HTTP 200 和 Cache flushed successfully。选格用四源 Decode tok/s 的等权几何平均，wall 吞吐不参与选格。27 次 Target 启动的预热完成行都是 baked=0 tree=15，捕图都包含 batch 1、2、4。原有 ssh -N 的 pid、启动时刻、UID、boot ID 和命令摘要在开跑与收尾时相同。指纹里另有一条已经退出的进程，前后 pid 不同，不作为隧道变化。
输出 token 总数的格间偏离只记在各格的 token_drift_ratio，不作为停止条件。

选格见 `raw/selection.json`。各来源自己的最优格只作描述。

| 试验 | 模型 | 阶段 | N | τ | 负载 | 并发 | 成功 | 输出 token | 正式 wall (s) | wall tok/s | 接受 token | flush |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| 01 | Qwen3-VL-32B-Instruct | stage1 | 8 | 0.3 | mix | 1 | 40/40 | 17288.0 | 230.609 | 74.967 | 14000.0 | 2/1 |
| 02 | Qwen3-VL-32B-Instruct | stage1 | 8 | 0.3 | mix | 4 | 40/40 | 17486.0 | 114.83 | 152.277 | 14137.0 | 2/1 |
| 03 | Qwen3-VL-32B-Instruct | stage1 | 16 | 0.3 | mix | 1 | 40/40 | 16930.0 | 217.034 | 78.006 | 14199.0 | 2/1 |
| 04 | Qwen3-VL-32B-Instruct | stage1 | 16 | 0.3 | mix | 4 | 40/40 | 16789.0 | 103.997 | 161.437 | 14095.0 | 2/1 |
| 05 | Qwen3-VL-32B-Instruct | stage1 | 32 | 0.3 | mix | 1 | 40/40 | 17091.0 | 228.413 | 74.825 | 14692.0 | 2/1 |
| 06 | Qwen3-VL-32B-Instruct | stage1 | 4 | 0.3 | mix | 4 | 40/40 | 17124.0 | 109.907 | 155.804 | 12428.0 | 2/1 |
| 07 | Qwen3-VL-32B-Instruct | boundary |  |  | mix | 1 | 未触发 |  |  |  |  |  |
| 08 | Qwen3-VL-32B-Instruct | boundary | 32 | 0.3 | mix | 4 | 40/40 | 16941.0 | 126.589 | 133.826 | 14561.0 | 2/1 |
| 09 | Qwen3-VL-32B-Instruct | stage2 | 16 | 0.15 | mix | 1 | 40/40 | 17500.0 | 228.483 | 76.592 | 14738.0 | 2/1 |
| 10 | Qwen3-VL-32B-Instruct | stage2 | 16 | 0.6 | mix | 1 | 40/40 | 16991.0 | 210.805 | 80.601 | 14249.0 | 2/1 |
| 11 | Qwen3-VL-32B-Instruct | stage2 | 16 | 0.15 | mix | 4 | 40/40 | 16960.0 | 112.802 | 150.352 | 14233.0 | 2/1 |
| 12 | Qwen3-VL-32B-Instruct | stage2 | 16 | 0.6 | mix | 4 | 40/40 | 16991.0 | 104.409 | 162.735 | 14236.0 | 2/1 |
| 13 | Qwen3-VL-32B-Instruct | official | 16 | 0.6 | gsm8k | 1 | 100/100 | 13726.0 | 164.007 | 83.692 | 12027.0 | 2/1 |
| 14 | Qwen3-VL-32B-Instruct | official | 16 | 0.6 | alpaca | 1 | 100/100 | 33792.0 | 506.737 | 66.685 | 26240.0 | 2/1 |
| 15 | Qwen3-VL-32B-Instruct | official | 16 | 0.6 | mtbench | 1 | 80/80 | 39359.0 | 564.799 | 69.687 | 31092.0 | 2/1 |
| 16 | Qwen3-VL-32B-Instruct | official | 16 | 0.6 | humaneval | 1 | 100/100 | 53067.0 | 587.341 | 90.351 | 45894.0 | 2/1 |
| 17 | Qwen3-VL-32B-Instruct | official | 16 | 0.6 | rsteller | 1 | 100/100 | 45453.0 | 774.974 | 58.651 | 33230.0 | 2/1 |
| 18 | Qwen3-VL-32B-Instruct | official | 16 | 0.6 | watercaption | 1 | 100/100 | 29535.0 | 584.045 | 50.57 | 22327.0 | 2/1 |
| 19 | Qwen3-VL-32B-Instruct | official | 16 | 0.6 | gsm8k | 4 | 100/100 | 13487.0 | 82.243 | 163.99 | 11793.0 | 2/1 |
| 20 | Qwen3-VL-32B-Instruct | official | 16 | 0.6 | alpaca | 4 | 100/100 | 33398.0 | 232.987 | 143.347 | 25944.0 | 2/1 |
| 21 | Qwen3-VL-32B-Instruct | official | 16 | 0.6 | mtbench | 4 | 80/80 | 40061.0 | 271.771 | 147.407 | 31457.0 | 2/1 |
| 22 | Qwen3-VL-32B-Instruct | official | 16 | 0.6 | humaneval | 4 | 100/100 | 52569.0 | 287.42 | 182.9 | 45375.0 | 2/1 |
| 23 | Qwen3-VL-32B-Instruct | official | 16 | 0.6 | rsteller | 4 | 100/100 | 45543.0 | 340.055 | 133.928 | 33295.0 | 2/1 |
| 24 | Qwen3-VL-32B-Instruct | official | 16 | 0.6 | watercaption | 4 | 100/100 | 29829.0 | 337.468 | 88.391 | 22433.0 | 2/1 |
| 25 | Qwen3-32B | stage1 | 16 | 0.3 | mix | 1 | 40/40 | 32365.0 | 459.879 | 70.377 | 25324.0 | 2/1 |
| 26 | Qwen3-32B | stage1 | 16 | 0.3 | mix | 4 | 40/40 | 31716.0 | 220.88 | 143.589 | 24840.0 | 2/1 |
| 27 | Qwen3-32B | stage1 | 32 | 0.3 | mix | 1 | 40/40 | 31792.0 | 497.379 | 63.919 | 25775.0 | 2/1 |
| 28 | Qwen3-32B | stage1 | 64 | 0.3 | mix | 1 | 40/40 | 32190.0 | 581.219 | 55.384 | 26847.0 | 2/1 |
| 29 | Qwen3-32B | stage1 | 4 | 0.3 | mix | 4 | 40/40 | 32332.0 | 220.362 | 146.723 | 21673.0 | 2/1 |
| 30 | Qwen3-32B | stage1 | 8 | 0.3 | mix | 4 | 40/40 | 31982.0 | 218.817 | 146.159 | 23740.0 | 2/1 |
| 31 | Qwen3-32B | boundary | 8 | 0.3 | mix | 1 | 40/40 | 32287.0 | 484.455 | 66.646 | 24005.0 | 2/1 |
| 32 | Qwen3-32B | boundary |  |  | mix | 4 | 未触发 |  |  |  |  |  |
| 33 | Qwen3-32B | stage2 | 16 | 0.15 | mix | 1 | 40/40 | 32592.0 | 470.529 | 69.267 | 25628.0 | 2/1 |
| 34 | Qwen3-32B | stage2 | 16 | 0.6 | mix | 1 | 40/40 | 32057.0 | 443.449 | 72.29 | 24849.0 | 2/1 |
| 35 | Qwen3-32B | stage2 | 4 | 0.15 | mix | 4 | 40/40 | 31725.0 | 223.108 | 142.196 | 21239.0 | 2/1 |
| 36 | Qwen3-32B | stage2 | 4 | 0.6 | mix | 4 | 40/40 | 32264.0 | 211.463 | 152.575 | 21459.0 | 2/1 |
| 37 | Qwen3-32B | official | 16 | 0.6 | gsm8k | 1 | 100/100 | 44278.0 | 495.613 | 89.34 | 37296.0 | 2/1 |
| 38 | Qwen3-32B | official | 16 | 0.6 | alpaca | 1 | 100/100 | 77993.0 | 1180.291 | 66.079 | 58187.0 | 2/1 |
| 39 | Qwen3-32B | official | 16 | 0.6 | mtbench | 1 | 80/80 | 73029.0 | 1062.738 | 68.718 | 55351.0 | 2/1 |
| 40 | Qwen3-32B | official | 16 | 0.6 | humaneval | 1 | 100/100 | 100639.0 | 1316.068 | 76.469 | 79540.0 | 2/1 |
| 41 | Qwen3-32B | official | 4 | 0.6 | gsm8k | 4 | 100/100 | 43911.0 | 269.516 | 162.925 | 31699.0 | 2/1 |
| 42 | Qwen3-32B | official | 4 | 0.6 | alpaca | 4 | 100/100 | 78948.0 | 536.222 | 147.23 | 50241.0 | 2/1 |
| 43 | Qwen3-32B | official | 4 | 0.6 | mtbench | 4 | 80/80 | 72962.0 | 492.427 | 148.168 | 47195.0 | 2/1 |
| 44 | Qwen3-32B | official | 4 | 0.6 | humaneval | 4 | 100/100 | 100865.0 | 656.796 | 153.571 | 67951.0 | 2/1 |
| 45 | Qwen2.5-14B-Instruct | stage1 | 16 | 0.3 | mix | 1 | 40/40 | 12168.0 | 115.505 | 105.346 | 10144.0 | 1/1 |
| 46 | Qwen2.5-14B-Instruct | stage1 | 16 | 0.3 | mix | 4 | 40/40 | 12102.0 | 60.795 | 199.063 | 10043.0 | 1/1 |
| 47 | Qwen2.5-14B-Instruct | stage1 | 32 | 0.3 | mix | 1 | 40/40 | 12097.0 | 121.421 | 99.629 | 10311.0 | 1/1 |
| 48 | Qwen2.5-14B-Instruct | stage1 | 64 | 0.3 | mix | 1 | 40/40 | 12072.0 | 132.501 | 91.109 | 10432.0 | 1/1 |
| 49 | Qwen2.5-14B-Instruct | stage1 | 4 | 0.3 | mix | 4 | 40/40 | 12257.0 | 63.749 | 192.271 | 8824.0 | 1/1 |
| 50 | Qwen2.5-14B-Instruct | stage1 | 8 | 0.3 | mix | 4 | 40/40 | 12006.0 | 59.281 | 202.526 | 9611.0 | 1/1 |
| 51 | Qwen2.5-14B-Instruct | boundary | 8 | 0.3 | mix | 1 | 40/40 | 12317.0 | 127.122 | 96.891 | 9882.0 | 1/1 |
| 52 | Qwen2.5-14B-Instruct | boundary |  |  | mix | 4 | 未触发 |  |  |  |  |  |
| 53 | Qwen2.5-14B-Instruct | stage2 | 16 | 0.15 | mix | 1 | 40/40 | 12244.0 | 118.247 | 103.546 | 10236.0 | 1/1 |
| 54 | Qwen2.5-14B-Instruct | stage2 | 16 | 0.6 | mix | 1 | 40/40 | 12432.0 | 119.756 | 103.811 | 10218.0 | 1/1 |
| 55 | Qwen2.5-14B-Instruct | stage2 | 8 | 0.15 | mix | 4 | 40/40 | 12362.0 | 65.304 | 189.298 | 9862.0 | 1/1 |
| 56 | Qwen2.5-14B-Instruct | stage2 | 8 | 0.6 | mix | 4 | 40/40 | 12153.0 | 58.822 | 206.605 | 9607.0 | 1/1 |
| 57 | Qwen2.5-14B-Instruct | official | 16 | 0.6 | gsm8k | 1 | 100/100 | 14888.0 | 131.036 | 113.617 | 12798.0 | 1/1 |
| 58 | Qwen2.5-14B-Instruct | official | 16 | 0.6 | alpaca | 1 | 100/100 | 22114.0 | 270.509 | 81.75 | 16749.0 | 1/1 |
| 59 | Qwen2.5-14B-Instruct | official | 16 | 0.6 | mtbench | 1 | 80/80 | 28538.0 | 317.506 | 89.882 | 22353.0 | 1/1 |
| 60 | Qwen2.5-14B-Instruct | official | 16 | 0.6 | humaneval | 1 | 100/100 | 39978.0 | 325.242 | 122.918 | 34176.0 | 1/1 |
| 61 | Qwen2.5-14B-Instruct | official | 8 | 0.6 | gsm8k | 4 | 100/100 | 15121.0 | 73.937 | 204.511 | 12455.0 | 1/1 |
| 62 | Qwen2.5-14B-Instruct | official | 8 | 0.6 | alpaca | 4 | 100/100 | 22606.0 | 119.982 | 188.412 | 16183.0 | 1/1 |
| 63 | Qwen2.5-14B-Instruct | official | 8 | 0.6 | mtbench | 4 | 80/80 | 27967.0 | 141.302 | 197.924 | 20896.0 | 1/1 |
| 64 | Qwen2.5-14B-Instruct | official | 8 | 0.6 | humaneval | 4 | 100/100 | 40248.0 | 172.268 | 233.636 | 33112.0 | 1/1 |

层前瞻只在 batch 为 1 时生效。并发 4 走原来的按层扩树。清理和隧道核对见各 `raw/target-*/`、`raw/draft-*/` 与 `raw/sync/tunnels-after.txt`。
