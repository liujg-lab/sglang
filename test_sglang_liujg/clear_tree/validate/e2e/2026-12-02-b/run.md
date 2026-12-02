# ClearTree 价格缩放补测

## 事先

- `2026-12-02-b` 在 `3c729c248f12c41467c1cd23d25a1dfacf0ba9d0` 上复用 `2026-12-02-a` 写下的贪心拟合，不重新预拟合。并发 4 按 ρ=1、1.5、1.5、1 各跑一次，场末再跑并发 1 的 ρ=1。每格一次。不改 ClearTree 实现，不改论文表 5。脚本只从本场 `tools/` 执行。
- 保留的拟合 sha256 是 `bd0c972fda2fea14b5a400e02b536bfa7d3b48fe07ecdf34e1078d5be5c81a55`，schema 5，`max_depth` 10。其他 `clear_tree_fit*.json` 和 `.tmp` 仍挪到本场 `raw/sync/prior-fits/`。这份贪心文件留在 Draft。同步前后 sha256 必须相同，对不上就停止，不另写一份。Target 不要求持有这份文件。
- Draft 是 RTX 3090 卡 0 上的 Qwen3-VL-2B-Instruct-W8A8-INT8，TP 1、page 1、`triton`/`triton_attn`、静态内存 0.6、容量 64。Target 是 NPU 卡 2 和 3 上的 Qwen3-VL-32B-Instruct，TP 2、page 128、`ascend`/`ascend_attn`、静态内存 0.8、容量 65。`--max-running-requests 4`，捕图 batch 1、2、4，`--clear-tree-width 8`。两端都是 `--clear-tree-tau 0.5`、`--clear-tree-max-depth 10`、`--speculative-num-steps 10`。不传 `--clear-tree-widths` 和 `--clear-tree-ks`。贪心，传 `--speculative-verify-mode greedy`，不传 RPD。
- 两端打开账本、KV reuse、bonus。Draft 另开 lookahead、`SGLANG_CLEAR_TARGET_BACKEND=npu`、接受比半衰期 1000、`SGLANG_CLEAR_FREEZE_W=1`，以及本格的 `SGLANG_CLEAR_PRICE_SCALE`。Target 从第一格起设 `SGLANG_CLEAR_AUTO_PREFIT=0`，打开 FIA、update overlap 和图预热，`BAKED_KV=0`，lookahead 关闭。不设置 `LOCK_K`、`STOP_PRESET_K`、`GROW_WHOLE_BATCH`、`INIT_W`、接受率分档、`ACCEPT_PER_REQUEST`、`GAIN_RATIO`、`WPAIR`、`H_CURVE`、`LAYER_*`、`DEFER_CLOSE`、`FORK`。
- 五格都是联合在线。日志是 `frozen=True init=flat stop=joint group=select rho=<本格 ρ>`。放行要看到 `fit_state` 为 ready，且没有 `prefit started`、没有 `wrote fit file`。`w_kind` 必须全部是 `ordinary`。宽度按平表：`b=1` 为 8，`b>=2` 为 4。`spec_shape_mismatch` 停止。`exclude_reason` 含 `target_fallback` 也停这一格。
- Target 只启动一次。每格只重启 Draft。拟合 sha256 在每格前后都必须与保留值相同。
- 客户端在 NPU 容器里打 Target 的 HTTP，用 RSTeller 正式集 `test_RSTeller_ar_qwen3-vl-32B.json`。温度 0，速率 `inf`，超时 600 秒，预算 1024，100 条，`--flush-cache`，`--skip-metrics`。flush 要看到 TP0 和 TP1 的 `Cache flushed successfully`，以及一次 HTTP 200。
- 正式轮只计 `rids` 全部属于该格客户端 `response_meta_info.id`、未排除、且 `prefit` 不为真的 `d_round`。混有预热请求的轮整轮丢弃。主指标：并发 1 用 Decode tok/s，并发 4 用 Output tok/s (wall)。解码轮速率是 `price_tokens / price_ms`。接受量是 `d_round.accepted` 的轮均值。平均树深用 `e_rid.depth`。平均 K 是这些轮的均值。
- `d_round.theta` 是决策价 ρθ，单位是 token/ms。并发 1 取全部计入轮的中位数 `theta/ρ`，除以该格 `price_tokens/price_ms`。并发 4 按批大小分开。比值离开 0.5–2 则该格不通过。
- 只停本场 session。清理后端口释放、卡 0 与卡 2/3 空闲、原隧道身份未变。

| 轮次 | 阶段 | ρ | 并发 | 条数 | 预算 | 第几次 |
|---|---|---:|---:|---:|---:|---:|
| 01 | 正式 | 1 | 4 | 100 | 1024 | 1 |
| 02 | 正式 | 1.5 | 4 | 100 | 1024 | 1 |
| 03 | 正式 | 1.5 | 4 | 100 | 1024 | 2 |
| 04 | 正式 | 1 | 4 | 100 | 1024 | 2 |
| 05 | 正式 | 1 | 1 | 100 | 1024 | 1 |

## 结果

**通过。** 五格都是正式 100 条各一次，复用同一份拟合，没有重新预拟合。正式轮只计 rid 全部属于客户端 `response_meta_info.id` 的未排除 `d_round`；混有预热请求的轮整轮不计。
接受量是 `d_round.accepted` 的轮均值，不含额外 token。解码轮速率的分子是 `price_tokens`，含额外 token。
`theta/ρ` 比是计入轮里 `d_round.theta/ρ` 的中位数，除以同组 `price_tokens/price_ms`。并发 4 按批大小分开。

| 轮次 | 并发 | ρ | 主指标（token/s） | 解码轮速率（token/s） | 接受量（token/轮） | 平均树深 | 平均 K |
|---|---:|---:|---:|---:|---:|---:|---:|
| 01 | 4 | 1 | 159.85 | 167.23 | 10.10 | 4.58 | 13.73 |
| 02 | 4 | 1.5 | 160.64 | 167.85 | 8.45 | 3.42 | 8.47 |
| 03 | 4 | 1.5 | 160.94 | 168.37 | 8.50 | 3.45 | 8.67 |
| 04 | 4 | 1 | 159.65 | 166.79 | 10.20 | 4.60 | 13.55 |
| 05 | 1 | 1 | 59.73 | 59.94 | 3.32 | 5.23 | 30.39 |

- 01：测得轮 3118，混轮丢弃 0，`k_mode` {"probe": 16, "tau": 3, "value": 3099}，`w_kind` ['ordinary']，触顶 10/12081（0.083%），`theta/ρ` 比 {"1": 1.016, "2": 1.018, "3": 1.151, "4": 1.004}。
- 02：测得轮 3536，混轮丢弃 0，`k_mode` {"probe": 20, "tau": 1, "value": 3515}，`w_kind` ['ordinary']，触顶 0/13751（0.000%），`theta/ρ` 比 {"1": 0.984, "2": 1.042, "3": 1.035, "4": 1.005}。
- 03：测得轮 3513，混轮丢弃 0，`k_mode` {"probe": 5, "tau": 3, "value": 3505}，`w_kind` ['ordinary']，触顶 4/13590（0.029%），`theta/ρ` 比 {"1": 0.965, "2": 1.013, "4": 1.004}。
- 04：测得轮 3135，混轮丢弃 0，`k_mode` {"probe": 20, "tau": 3, "value": 3112}，`w_kind` ['ordinary']，触顶 15/12164（0.123%），`theta/ρ` 比 {"1": 0.994, "2": 0.984, "3": 1.174, "4": 1.007}。
- 05：测得轮 10562，混轮丢弃 0，`k_mode` {"value": 10562}，`w_kind` ['ordinary']，触顶 777/10562（7.357%），`theta/ρ` 比 {"all": 1.0}。

- 并发 4 主指标：ρ=1 为 159.85、159.65；ρ=1.5 为 160.64、160.94。
