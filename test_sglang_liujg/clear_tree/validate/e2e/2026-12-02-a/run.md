# ClearTree 价格缩放

## 事先

- `2026-12-02-a` 在 `2b9fc9cd75ca645dff32bd3fd1d6a3f5b1674b2c` 上先做一次贪心预拟合，再跑消融 2 的十格价格缩放。每格一次，不是 ABAB，也不是同条件重复。不改 ClearTree 实现。脚本只从本场 `tools/` 执行。
- Draft 是 RTX 3090 卡 0 上的 Qwen3-VL-2B-Instruct-W8A8-INT8，TP 1、page 1、`triton`/`triton_attn`、静态内存 0.6、容量 64。Target 是 NPU 卡 2 和 3 上的 Qwen3-VL-32B-Instruct，TP 2、page 128、`ascend`/`ascend_attn`、静态内存 0.8、容量 65。`--max-running-requests 4`，捕图 batch 1、2、4，`--clear-tree-width 8`。两端都是 `--clear-tree-tau 0.5`、`--clear-tree-max-depth 10`、`--speculative-num-steps 10`。不传 `--clear-tree-widths` 和 `--clear-tree-ks`。贪心，传 `--speculative-verify-mode greedy`，不传 RPD。
- 两端打开账本、KV reuse、bonus。Draft 另开 lookahead、`SGLANG_CLEAR_TARGET_BACKEND=npu`、接受比半衰期 1000、`SGLANG_CLEAR_FREEZE_W=1`，以及本格的 `SGLANG_CLEAR_PRICE_SCALE`。Target 打开 FIA、update overlap 和图预热，`BAKED_KV=0`，lookahead 关闭。不设置 `LOCK_K`、`STOP_PRESET_K`、`GROW_WHOLE_BATCH`、`INIT_W`、接受率分档、`ACCEPT_PER_REQUEST`、`GAIN_RATIO`、`WPAIR`、`H_CURVE`、`LAYER_*`、`DEFER_CLOSE`、`FORK`。
- 00 不设 `SGLANG_CLEAR_AUTO_PREFIT`。Draft 用 ρ=1。同步前把两端包目录里的 `clear_tree_fit*.json` 和 `.tmp` 挪到本场 `raw/sync/prior-fits/`，记下 sha256，不删除。放行条件是贪心路径打过 `no fit file`，Target 一次 `prefit driver finished state=ready`，Draft 只写一次 `clear_tree_fit.json` 且 `cells=90`，捕图 batch 1、2、4 都出现，验证图预热完成。不发正式客户端。写完后停掉这对进程。
- 01–10 的 Target 设 `SGLANG_CLEAR_AUTO_PREFIT=0`，装入 00 写下的那份文件。放行要看到参与 rank 的 `fit_state` 为 ready，且没有 `prefit started`、没有 `wrote fit file`。十格结束时 sha256 必须与 00 写完后相同。Draft 每格重启，Target 保持这一次启动。`spec_shape_mismatch` 停止，不把该格并进结果。`exclude_reason` 含 `target_fallback` 也停这一格。
- 十格都是联合在线。日志是 `frozen=True init=flat stop=joint group=select rho=<本格 ρ>`。ρ 依次为 0.5、0.75、1、1.5、2，先并发 1 再并发 4。`w_kind` 必须全部是 `ordinary`。宽度按平表：`b=1` 为 8，`b>=2` 为 4。
- 客户端在 NPU 容器里打 Target 的 HTTP，用 RSTeller 正式集 `test_RSTeller_ar_qwen3-vl-32B.json`。温度 0，速率 `inf`，超时 600 秒，预算 1024，100 条，`--flush-cache`，`--skip-metrics`。客户端内部预热和 flush 不计正式吞吐。flush 要看到 TP0 和 TP1 的 `Cache flushed successfully`，以及一次 HTTP 200。
- 01–10 不用「最后一次 `wrote fit file` 之后」切正式轮。这些日志里没有这条记录。正式请求的 id 是服务端 `meta_info.id`，jsonl 里在 `response_meta_info.id`。一条 `d_round` 只有在 `rids` 非空、且每一个都属于该格正式 id 时才计入。并发 4 若同一轮混有预热请求和正式请求，整轮丢弃。不用时间戳对齐。归属切完后，指标只使用未排除、且 `prefit` 不为真的轮。排除轮即使 rid 都属于正式请求，也不进速率和均值。
- 平均树深用 `e_rid.depth` 按请求取均值，每个计入轮的每条 `e_rid` 是一个样本。不用 `d_round.tree_depth`。平均 K 是这些轮的均值。触到 `depth_cap` 的占比按请求×轮计算，只记，不作为通过条件。
- 主指标：并发 1 用客户端 Decode tok/s，并发 4 用 Output tok/s (wall)。解码轮速率是上述轮的 `price_tokens` 之和除以 `price_ms` 之和，再换算成 token/s。接受量是这些轮 `d_round.accepted` 的均值，已经是整批之和。`accepted` 不含额外 token；`price_tokens` 含额外 token。
- `d_round.theta` 是决策价 ρθ，单位是 token/ms。并发 1 取全部计入轮的中位数 `theta/ρ`，除以该格 `price_tokens/price_ms`。并发 4 按该轮批大小分开比。比值离开 0.5–2 则该格不通过。样本少于 10 的批不单列，但整格没有任何可核对的组也不通过。
- 只停本场 session。清理后端口释放、卡 0 与卡 2/3 空闲、原隧道身份未变。

| 轮次 | 阶段 | ρ | 并发 | 条数 | 预算 | 第几次 |
|---|---|---:|---:|---:|---:|---:|
| 00 | 预拟合 | 1 | 不发正式请求 | 0 | — | 1 |
| 01 | 正式 | 0.5 | 1 | 100 | 1024 | 1 |
| 02 | 正式 | 0.75 | 1 | 100 | 1024 | 1 |
| 03 | 正式 | 1 | 1 | 100 | 1024 | 1 |
| 04 | 正式 | 1.5 | 1 | 100 | 1024 | 1 |
| 05 | 正式 | 2 | 1 | 100 | 1024 | 1 |
| 06 | 正式 | 0.5 | 4 | 100 | 1024 | 1 |
| 07 | 正式 | 0.75 | 4 | 100 | 1024 | 1 |
| 08 | 正式 | 1 | 4 | 100 | 1024 | 1 |
| 09 | 正式 | 1.5 | 4 | 100 | 1024 | 1 |
| 10 | 正式 | 2 | 4 | 100 | 1024 | 1 |

## 结果

**通过。** 十格都是正式 100 条各一次。正式轮只计 rid 全部属于客户端 `response_meta_info.id` 的未排除 `d_round`；混有预热请求的轮整轮不计。
接受量是 `d_round.accepted` 的轮均值，不含额外 token。解码轮速率的分子是 `price_tokens`，含额外 token。
`theta/ρ` 比是计入轮里 `d_round.theta/ρ` 的中位数，除以同组 `price_tokens/price_ms`。并发 4 按批大小分开。

| 轮次 | 并发 | ρ | 主指标（token/s） | 解码轮速率（token/s） | 接受量（token/轮） | 平均树深 | 平均 K |
|---|---:|---:|---:|---:|---:|---:|---:|
| 01 | 1 | 0.5 | 56.64 | 56.80 | 3.76 | 6.95 | 49.07 |
| 02 | 1 | 0.75 | 58.75 | 58.95 | 3.51 | 5.91 | 37.32 |
| 03 | 1 | 1 | 59.60 | 59.80 | 3.30 | 5.21 | 30.20 |
| 04 | 1 | 1.5 | 59.30 | 59.52 | 2.84 | 4.09 | 19.20 |
| 05 | 1 | 2 | 57.65 | 57.79 | 2.43 | 3.29 | 12.50 |
| 06 | 4 | 0.5 | 155.26 | 161.45 | 11.28 | 5.91 | 17.30 |
| 07 | 4 | 0.75 | 158.88 | 165.65 | 10.93 | 5.24 | 16.04 |
| 08 | 4 | 1 | 158.76 | 166.75 | 10.23 | 4.62 | 13.80 |
| 09 | 4 | 1.5 | 159.54 | 166.82 | 8.41 | 3.41 | 8.54 |
| 10 | 4 | 2 | 155.07 | 161.55 | 7.18 | 2.74 | 6.31 |

- 01：测得轮 9493，混轮丢弃 0，`k_mode` {"value": 9493}，`w_kind` ['ordinary']，触顶 3114/9493（32.803%），`theta/ρ` 比 {"all": 1.003}。
- 02：测得轮 9929，混轮丢弃 0，`k_mode` {"value": 9929}，`w_kind` ['ordinary']，触顶 1619/9929（16.306%），`theta/ρ` 比 {"all": 0.997}。
- 03：测得轮 10658，混轮丢弃 0，`k_mode` {"value": 10658}，`w_kind` ['ordinary']，触顶 758/10658（7.112%），`theta/ρ` 比 {"all": 1.003}。
- 04：测得轮 11600，混轮丢弃 0，`k_mode` {"value": 11600}，`w_kind` ['ordinary']，触顶 156/11600（1.345%），`theta/ρ` 比 {"all": 1.001}。
- 05：测得轮 13396，混轮丢弃 0，`k_mode` {"value": 13396}，`w_kind` ['ordinary']，触顶 26/13396（0.194%），`theta/ρ` 比 {"all": 0.999}。
- 06：测得轮 2894，混轮丢弃 0，`k_mode` {"tau": 1, "value": 2893}，`w_kind` ['ordinary']，触顶 492/11246（4.375%），`theta/ρ` 比 {"1": 0.989, "2": 1.037, "4": 1.006}。
- 07：测得轮 2918，混轮丢弃 0，`k_mode` {"probe": 20, "tau": 3, "value": 2895}，`w_kind` ['ordinary']，触顶 43/11352（0.379%），`theta/ρ` 比 {"1": 1.01, "3": 1.113, "4": 1.01}。
- 08：测得轮 3056，混轮丢弃 0，`k_mode` {"probe": 19, "tau": 3, "value": 3034}，`w_kind` ['ordinary']，触顶 6/11875（0.051%），`theta/ρ` 比 {"1": 1.025, "2": 0.946, "3": 1.071, "4": 0.999}。
- 09：测得轮 3535，混轮丢弃 0，`k_mode` {"probe": 20, "tau": 3, "value": 3512}，`w_kind` ['ordinary']，触顶 1/13742（0.007%），`theta/ρ` 比 {"1": 1.018, "2": 1.026, "3": 1.014, "4": 1.005}。
- 10：测得轮 3959，混轮丢弃 0，`k_mode` {"probe": 19, "tau": 3, "value": 3937}，`w_kind` ['ordinary']，触顶 0/15433（0.000%），`theta/ρ` 比 {"1": 1.006, "2": 0.997, "3": 1.243, "4": 1.001}。
