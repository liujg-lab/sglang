# SMART 端到端选参与正式集

## 事先

- 运行号 `2026-12-04-b`。当前提交 `09accf6d4e9c9589261e6722d13c6359ec67d349`。三对模型各预拟合一次，然后该对的 Target 以 `SGLANG_CLEAR_AUTO_PREFIT=0` 常驻，Draft 每一格重启。换模型停掉两端，用新的空 `FIT_PATH` 重新预拟合。一格一次，不是 ABAB，也不是同一条件的重复。
- 启动与 2026-12-01-a 相同：宽度 8、τ=0.5、最大树深度 10、steps 10、Draft 容量 64、Target 容量 65、最大请求数 4、捕图 batch 1/2/4、候选用默认 2 4 8 16 32 64。验证图预热按 batch {1,2,4} × 验证 ntpb {3,5,9,17,33,65} × 5 个 KV bucket 现算，预期 `baked=0`、`tree=90`。
- Draft：`LEDGER=1`、`TREE_KV_REUSE=1`、`BONUS_PREDICTION=0`、`DRAFT_LOOKAHEAD=1`、`TARGET_BACKEND=npu`、`ACCEPT_HALF_LIFE=1000`、`FREEZE_W=1`、`SMART=1`、`SMART_BUDGET` 为该格的 `B_verify`、`FIT_PATH` 为本场 `raw/fits/<model>/clear_tree_fit.json`。不设 `SMART_ALPHA`。
- Target 与 2026-12-01-a 相同，常驻进程另加 `AUTO_PREFIT=0`：`LEDGER=1`、`TREE_KV_REUSE=1`、`BONUS_PREDICTION=1`、`DRAFT_LOOKAHEAD=0`、`ACCEPT_HALF_LIFE=1000`、FIA、update overlap、图预热、`BAKED_KV=0`、greedy。Target 环境里的 `BONUS_PREDICTION=1` 不起作用。这个开关只控制 ClearTree Draft，Target 不读它。12-01-a 的启动脚本在分角色之前统一导出了 1，本场只把 Draft 改成 0，不是两端策略不一致。
- 两端都不设 `LOCK_K`、`FIXED_DEPTH`、`STOP_PRESET_K`、`GROUP_SELECT`、`PRICE_SCALE`、`GROW_WHOLE_BATCH`、`INIT_W`、`ACCEPT_PER_REQUEST`、`GAIN_RATIO`、`WPAIR_*`、`H_CURVE`、`LAYER_*`、`DEFER_CLOSE`、`TREE_DUMP`、`FORK`。不关 CUDA graph。
- 不移动两端包目录里的 `clear_tree_fit*.json`。设了 `FIT_PATH` 之后 Draft 只读写本场路径。开跑前把两端包目录里这些文件的 sha256 记到 `raw/sync/package-fits.sha256`，收尾核对字节不变。
- 设备照旧。Draft 是 RTX 3090 卡 0、tp 1、page 1、triton、静态内存 0.6；VL Draft 再加 `triton_attn`。两个 32B Target 是卡 2 和 3、tp 2。Qwen2.5-14B 是卡 2、tp 1。page 128、ascend、`ascend_attn`、静态内存 0.8。
- 温度 0，`--max-new-tokens 1024`，`--request-rate inf`。混合集 `sr_tune_mix10.jsonl` 40 条，文件顺序。正式集 GSM8K、Alpaca、HumanEval 各 100 条，MT-bench 第一轮 80 条。Qwen3-VL 再跑 RSTeller 和 WaterCaption 各 100 条，不加 BLEU/ROUGE。每格客户端预热第一条，然后 `--flush-cache`。预热和 flush 不计入正式 wall。请求在 NPU 容器里发往 `127.0.0.1:30000`。
- 选格只看混合集。每个来源用 Decode tok/s，相对本段该来源的最好格归一化，再取四源等权几何平均。与最高分相差不足 3% 视为相同，取较小的 `B_verify`。wall 吞吐写入结果，不参与选格。并发 1 的优胜是 16 才跑 8；并发 4 的优胜是 32 才跑 16。不向上加格。同一模型同一清单的输出 token 总数相对已完成各格中位数偏离超过 2% 就停下。
- 深度 10 时一棵满树最多 8×9=72 或 4×9=36 个草稿节点，验证档最大是 64。并发 1 的 64 会被档位截断；并发 4 的 128 折成每树 32。

| 轮次 | 数据集 | 模型 | 并发 | B_verify | 条数 | 第几次 | 阶段 |
|---|---|---|---:|---:|---:|---:|---|
| 01 | mix | Qwen3-VL-32B-Instruct | 1 | 16 | 40 | 1 | 正式 |
| 02 | mix | Qwen3-VL-32B-Instruct | 1 | 32 | 40 | 1 | 正式 |
| 03 | mix | Qwen3-VL-32B-Instruct | 1 | 64 | 40 | 1 | 正式 |
| 04 | mix | Qwen3-VL-32B-Instruct | 1 | 8 | 40 | 1 | 条件 |
| 05 | gsm8k | Qwen3-VL-32B-Instruct | 1 | 该并发优胜 | 100 | 1 | 正式 |
| 06 | alpaca | Qwen3-VL-32B-Instruct | 1 | 该并发优胜 | 100 | 1 | 正式 |
| 07 | mtbench | Qwen3-VL-32B-Instruct | 1 | 该并发优胜 | 80 | 1 | 正式 |
| 08 | humaneval | Qwen3-VL-32B-Instruct | 1 | 该并发优胜 | 100 | 1 | 正式 |
| 09 | rsteller | Qwen3-VL-32B-Instruct | 1 | 该并发优胜 | 100 | 1 | 正式 |
| 10 | watercaption | Qwen3-VL-32B-Instruct | 1 | 该并发优胜 | 100 | 1 | 正式 |
| 11 | mix | Qwen3-VL-32B-Instruct | 4 | 32 | 40 | 1 | 正式 |
| 12 | mix | Qwen3-VL-32B-Instruct | 4 | 64 | 40 | 1 | 正式 |
| 13 | mix | Qwen3-VL-32B-Instruct | 4 | 128 | 40 | 1 | 正式 |
| 14 | mix | Qwen3-VL-32B-Instruct | 4 | 16 | 40 | 1 | 条件 |
| 15 | gsm8k | Qwen3-VL-32B-Instruct | 4 | 该并发优胜 | 100 | 1 | 正式 |
| 16 | alpaca | Qwen3-VL-32B-Instruct | 4 | 该并发优胜 | 100 | 1 | 正式 |
| 17 | mtbench | Qwen3-VL-32B-Instruct | 4 | 该并发优胜 | 80 | 1 | 正式 |
| 18 | humaneval | Qwen3-VL-32B-Instruct | 4 | 该并发优胜 | 100 | 1 | 正式 |
| 19 | rsteller | Qwen3-VL-32B-Instruct | 4 | 该并发优胜 | 100 | 1 | 正式 |
| 20 | watercaption | Qwen3-VL-32B-Instruct | 4 | 该并发优胜 | 100 | 1 | 正式 |
| 21 | mix | Qwen3-32B | 1 | 16 | 40 | 1 | 正式 |
| 22 | mix | Qwen3-32B | 1 | 32 | 40 | 1 | 正式 |
| 23 | mix | Qwen3-32B | 1 | 64 | 40 | 1 | 正式 |
| 24 | mix | Qwen3-32B | 1 | 8 | 40 | 1 | 条件 |
| 25 | gsm8k | Qwen3-32B | 1 | 该并发优胜 | 100 | 1 | 正式 |
| 26 | alpaca | Qwen3-32B | 1 | 该并发优胜 | 100 | 1 | 正式 |
| 27 | mtbench | Qwen3-32B | 1 | 该并发优胜 | 80 | 1 | 正式 |
| 28 | humaneval | Qwen3-32B | 1 | 该并发优胜 | 100 | 1 | 正式 |
| 29 | mix | Qwen3-32B | 4 | 32 | 40 | 1 | 正式 |
| 30 | mix | Qwen3-32B | 4 | 64 | 40 | 1 | 正式 |
| 31 | mix | Qwen3-32B | 4 | 128 | 40 | 1 | 正式 |
| 32 | mix | Qwen3-32B | 4 | 16 | 40 | 1 | 条件 |
| 33 | gsm8k | Qwen3-32B | 4 | 该并发优胜 | 100 | 1 | 正式 |
| 34 | alpaca | Qwen3-32B | 4 | 该并发优胜 | 100 | 1 | 正式 |
| 35 | mtbench | Qwen3-32B | 4 | 该并发优胜 | 80 | 1 | 正式 |
| 36 | humaneval | Qwen3-32B | 4 | 该并发优胜 | 100 | 1 | 正式 |
| 37 | mix | Qwen2.5-14B-Instruct | 1 | 16 | 40 | 1 | 正式 |
| 38 | mix | Qwen2.5-14B-Instruct | 1 | 32 | 40 | 1 | 正式 |
| 39 | mix | Qwen2.5-14B-Instruct | 1 | 64 | 40 | 1 | 正式 |
| 40 | mix | Qwen2.5-14B-Instruct | 1 | 8 | 40 | 1 | 条件 |
| 41 | gsm8k | Qwen2.5-14B-Instruct | 1 | 该并发优胜 | 100 | 1 | 正式 |
| 42 | alpaca | Qwen2.5-14B-Instruct | 1 | 该并发优胜 | 100 | 1 | 正式 |
| 43 | mtbench | Qwen2.5-14B-Instruct | 1 | 该并发优胜 | 80 | 1 | 正式 |
| 44 | humaneval | Qwen2.5-14B-Instruct | 1 | 该并发优胜 | 100 | 1 | 正式 |
| 45 | mix | Qwen2.5-14B-Instruct | 4 | 32 | 40 | 1 | 正式 |
| 46 | mix | Qwen2.5-14B-Instruct | 4 | 64 | 40 | 1 | 正式 |
| 47 | mix | Qwen2.5-14B-Instruct | 4 | 128 | 40 | 1 | 正式 |
| 48 | mix | Qwen2.5-14B-Instruct | 4 | 16 | 40 | 1 | 条件 |
| 49 | gsm8k | Qwen2.5-14B-Instruct | 4 | 该并发优胜 | 100 | 1 | 正式 |
| 50 | alpaca | Qwen2.5-14B-Instruct | 4 | 该并发优胜 | 100 | 1 | 正式 |
| 51 | mtbench | Qwen2.5-14B-Instruct | 4 | 该并发优胜 | 80 | 1 | 正式 |
| 52 | humaneval | Qwen2.5-14B-Instruct | 4 | 该并发优胜 | 100 | 1 | 正式 |

## 结果

52 格都已记入下表。边界格 40 和 48 未触发，其余每格成功数等于该格条数。收尾指纹里多了一条读不到 `/proc` 的 missing 进程（开跑前 2077263，结束时 748784）。三条常驻 `ssh -N` 的 pid、启动时刻、uid、boot 和命令哈希没有变化。
输出 token 偏离只记在各格的 token_drift_ratio 里，不作为停止条件。最终 `B_verify`：VL 并发 1 为 16、并发 4 为 32；Qwen3-32B 并发 1 为 16、并发 4 为 32；Qwen2.5-14B 并发 1 为 32、并发 4 为 64。拟合 sha256：VL `0359f17f06240b8420c58567f366c21d5c0439df15b89abc6af1d150994ca34d`，Qwen3 `b014746e0a73cde606afab7c169e21e6087826511d0311afd5af1f2f39b20e3a`，Qwen2.5 `ffc51975ee1eea1f9e23f5cbd9740272ca803efe1d0b9796b600b2186060aa8c`。

选格见 `raw/selection.json`。各来源自己的最优格只作描述。

| 试验 | 模型 | 阶段 | B_verify | 负载 | 并发 | 成功 | 输出 token | 正式 wall (s) | wall tok/s | 接受 token | flush |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| 01 | Qwen3-VL-32B-Instruct | stage1 | 16 | mix | 1 | 40/40 | 17176.0 | 231.432 | 74.216 | 14022.0 | 2/1 |
| 02 | Qwen3-VL-32B-Instruct | stage1 | 32 | mix | 1 | 40/40 | 16991.0 | 238.211 | 71.328 | 14242.0 | 2/1 |
| 03 | Qwen3-VL-32B-Instruct | stage1 | 64 | mix | 1 | 40/40 | 16897.0 | 234.623 | 72.018 | 14198.0 | 2/1 |
| 11 | Qwen3-VL-32B-Instruct | stage1 | 32 | mix | 4 | 40/40 | 17364.0 | 89.753 | 193.464 | 13228.0 | 2/1 |
| 12 | Qwen3-VL-32B-Instruct | stage1 | 64 | mix | 4 | 40/40 | 17329.0 | 91.144 | 190.127 | 14171.0 | 2/1 |
| 13 | Qwen3-VL-32B-Instruct | stage1 | 128 | mix | 4 | 40/40 | 17386.0 | 96.387 | 180.377 | 14261.0 | 2/1 |
| 04 | Qwen3-VL-32B-Instruct | boundary | 8 | mix | 1 | 40/40 | 17498.0 | 459.051 | 38.118 | 8657.0 | 2/1 |
| 14 | Qwen3-VL-32B-Instruct | boundary | 16 | mix | 4 | 40/40 | 16874.0 | 130.968 | 128.84 | 8356.0 | 2/1 |
| 05 | Qwen3-VL-32B-Instruct | official | 16 | gsm8k | 1 | 100/100 | 13630.0 | 171.016 | 79.7 | 11701.0 | 2/1 |
| 06 | Qwen3-VL-32B-Instruct | official | 16 | alpaca | 1 | 100/100 | 33342.0 | 559.9 | 59.55 | 25014.0 | 2/1 |
| 07 | Qwen3-VL-32B-Instruct | official | 16 | mtbench | 1 | 80/80 | 40008.0 | 639.817 | 62.53 | 30599.0 | 2/1 |
| 08 | Qwen3-VL-32B-Instruct | official | 16 | humaneval | 1 | 100/100 | 53438.0 | 635.178 | 84.131 | 45128.0 | 2/1 |
| 09 | Qwen3-VL-32B-Instruct | official | 16 | rsteller | 1 | 100/100 | 46159.0 | 895.08 | 51.57 | 32490.0 | 2/1 |
| 10 | Qwen3-VL-32B-Instruct | official | 16 | watercaption | 1 | 100/100 | 29599.0 | 655.157 | 45.179 | 21586.0 | 2/1 |
| 15 | Qwen3-VL-32B-Instruct | official | 32 | gsm8k | 4 | 100/100 | 13945.0 | 71.045 | 196.283 | 11166.0 | 2/1 |
| 16 | Qwen3-VL-32B-Instruct | official | 32 | alpaca | 4 | 100/100 | 33582.0 | 204.508 | 164.209 | 23638.0 | 2/1 |
| 17 | Qwen3-VL-32B-Instruct | official | 32 | mtbench | 4 | 80/80 | 39995.0 | 232.857 | 171.758 | 28703.0 | 2/1 |
| 18 | Qwen3-VL-32B-Instruct | official | 32 | humaneval | 4 | 100/100 | 52729.0 | 240.992 | 218.8 | 41639.0 | 2/1 |
| 19 | Qwen3-VL-32B-Instruct | official | 32 | rsteller | 4 | 100/100 | 46185.0 | 313.08 | 147.518 | 30674.0 | 2/1 |
| 20 | Qwen3-VL-32B-Instruct | official | 32 | watercaption | 4 | 100/100 | 30259.0 | 282.827 | 106.987 | 20763.0 | 2/1 |
| 21 | Qwen3-32B | stage1 | 16 | mix | 1 | 40/40 | 32102.0 | 501.209 | 64.049 | 23943.0 | 2/1 |
| 22 | Qwen3-32B | stage1 | 32 | mix | 1 | 40/40 | 31606.0 | 501.129 | 63.07 | 24790.0 | 2/1 |
| 23 | Qwen3-32B | stage1 | 64 | mix | 1 | 40/40 | 31992.0 | 507.345 | 63.058 | 25146.0 | 2/1 |
| 29 | Qwen3-32B | stage1 | 32 | mix | 4 | 40/40 | 31882.0 | 174.126 | 183.098 | 22486.0 | 2/1 |
| 30 | Qwen3-32B | stage1 | 64 | mix | 4 | 40/40 | 32693.0 | 189.419 | 172.596 | 24789.0 | 2/1 |
| 31 | Qwen3-32B | stage1 | 128 | mix | 4 | 40/40 | 31904.0 | 197.669 | 161.401 | 24029.0 | 2/1 |
| 24 | Qwen3-32B | boundary | 8 | mix | 1 | 40/40 | 32055.0 | 812.622 | 39.446 | 15713.0 | 2/1 |
| 32 | Qwen3-32B | boundary | 16 | mix | 4 | 40/40 | 32133.0 | 241.087 | 133.284 | 15625.0 | 2/1 |
| 25 | Qwen3-32B | official | 16 | gsm8k | 1 | 100/100 | 43780.0 | 566.51 | 77.28 | 35442.0 | 2/1 |
| 26 | Qwen3-32B | official | 16 | alpaca | 1 | 100/100 | 78883.0 | 1340.539 | 58.844 | 56726.0 | 2/1 |
| 27 | Qwen3-32B | official | 16 | mtbench | 1 | 80/80 | 71383.0 | 1177.22 | 60.637 | 52039.0 | 2/1 |
| 28 | Qwen3-32B | official | 16 | humaneval | 1 | 100/100 | 100955.0 | 1542.477 | 65.45 | 76276.0 | 2/1 |
| 33 | Qwen3-32B | official | 32 | gsm8k | 4 | 100/100 | 43864.0 | 213.278 | 205.666 | 33141.0 | 2/1 |
| 34 | Qwen3-32B | official | 32 | alpaca | 4 | 100/100 | 79820.0 | 472.384 | 168.973 | 53923.0 | 2/1 |
| 35 | Qwen3-32B | official | 32 | mtbench | 4 | 80/80 | 72938.0 | 429.021 | 170.01 | 50135.0 | 2/1 |
| 36 | Qwen3-32B | official | 32 | humaneval | 4 | 100/100 | 100000.0 | 543.453 | 184.009 | 71157.0 | 2/1 |
| 37 | Qwen2.5-14B-Instruct | stage1 | 16 | mix | 1 | 40/40 | 12056.0 | 135.619 | 88.896 | 9594.0 | 1/1 |
| 38 | Qwen2.5-14B-Instruct | stage1 | 32 | mix | 1 | 40/40 | 12329.0 | 132.377 | 93.135 | 10287.0 | 1/1 |
| 39 | Qwen2.5-14B-Instruct | stage1 | 64 | mix | 1 | 40/40 | 12130.0 | 131.847 | 92.0 | 10106.0 | 1/1 |
| 45 | Qwen2.5-14B-Instruct | stage1 | 32 | mix | 4 | 40/40 | 12464.0 | 56.735 | 219.688 | 9366.0 | 1/1 |
| 46 | Qwen2.5-14B-Instruct | stage1 | 64 | mix | 4 | 40/40 | 12182.0 | 49.96 | 243.835 | 9914.0 | 1/1 |
| 47 | Qwen2.5-14B-Instruct | stage1 | 128 | mix | 4 | 40/40 | 11945.0 | 52.687 | 226.715 | 9681.0 | 1/1 |
| 40 | Qwen2.5-14B-Instruct | boundary |  | mix | 1 | 未触发 |  |  |  |  |  |
| 48 | Qwen2.5-14B-Instruct | boundary |  | mix | 4 | 未触发 |  |  |  |  |  |
| 41 | Qwen2.5-14B-Instruct | official | 32 | gsm8k | 1 | 100/100 | 15140.0 | 146.464 | 103.37 | 13177.0 | 1/1 |
| 42 | Qwen2.5-14B-Instruct | official | 32 | alpaca | 1 | 100/100 | 22572.0 | 314.36 | 71.803 | 17441.0 | 1/1 |
| 43 | Qwen2.5-14B-Instruct | official | 32 | mtbench | 1 | 80/80 | 28255.0 | 355.161 | 79.556 | 22552.0 | 1/1 |
| 44 | Qwen2.5-14B-Instruct | official | 32 | humaneval | 1 | 100/100 | 40161.0 | 360.259 | 111.478 | 34674.0 | 1/1 |
| 49 | Qwen2.5-14B-Instruct | official | 64 | gsm8k | 4 | 100/100 | 15337.0 | 58.556 | 261.922 | 13008.0 | 1/1 |
| 50 | Qwen2.5-14B-Instruct | official | 64 | alpaca | 4 | 100/100 | 22816.0 | 115.842 | 196.958 | 16883.0 | 1/1 |
| 51 | Qwen2.5-14B-Instruct | official | 64 | mtbench | 4 | 80/80 | 28391.0 | 132.304 | 214.59 | 21838.0 | 1/1 |
| 52 | Qwen2.5-14B-Instruct | official | 64 | humaneval | 4 | 100/100 | 40599.0 | 133.679 | 303.706 | 34378.0 | 1/1 |

Draft 每格重启，Target 在一对模型内常驻且 `AUTO_PREFIT=0`。换模型重新预拟合。清理和隧道核对见 `raw/sync/tunnels-after.txt`。包目录拟合与开跑前的核对见 `raw/sync/package-fits-after.txt`。
