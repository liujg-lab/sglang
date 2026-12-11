# 从 W=16 起步的 RSTeller 跨并发错配

## 事先

- `2026-12-10-g` 在 `a173cf8e6c748c94784b553cc1110edddc445d3b` 上跑。`2026-12-10-f` 在第 1 轮记账时退出，本场不使用它的客户端输出。部署和开关沿用 `2026-12-09-a`。脚本只从本场 `tools/` 执行。不重新预拟合，不补拟合。不装入阶段计时。
- Draft 是 RTX 3090 卡 0 上的 Qwen3-VL-2B-Instruct-W8A8-INT8，TP 1、page 1、`triton`/`triton_attn`、静态内存 0.6、容量 16。Target 是 NPU 卡 2 和 3 上的 Qwen3-VL-32B-Instruct，TP 2、page 128、`ascend`/`ascend_attn`、静态内存 0.8、容量 65。`--max-running-requests 4`，捕图 batch 1、2、4，`--clear-tree-width 8`。两端都传 `--clear-tree-widths 2 4 8 16`，不传 `--clear-tree-ks`。两端都是 `--clear-tree-tau 0.5`、`--clear-tree-max-depth 10`、`--speculative-num-steps 10`。贪心，传 `--speculative-verify-mode greedy`。
- 两端打开账本、KV reuse、bonus。Draft 另开 lookahead、`SGLANG_CLEAR_TARGET_BACKEND=npu`、接受比半衰期 1000。Target 打开 FIA、update overlap 和图预热，`BAKED_KV=0`，lookahead 关闭，`SGLANG_CLEAR_AUTO_PREFIT=0`。不设置 `LOCK_K`、`FIXED_DEPTH`、`STOP_PRESET_K`、`GROUP_SELECT`、`PRICE_SCALE`、`WPAIR_RULE`、`WPAIR_METRIC`、`SMART`。不设置 `SGLANG_CLEAR_GROUP_SELECT`，停层是整批同进同停。放行开关行是 `stop=joint group=whole_batch rho=1.0 depth=online`。
- 同步前把两端包目录里已有的 `clear_tree_fit*.json` 和 `.tmp` 挪到本场 `raw/sync/prior-fits/`，记下 sha256，不删除。然后把 `2026-12-07-b/raw/00/clear_tree_fit.json` 放回 Draft 包目录，并另存本场 `raw/sync/clear_tree_fit.json`。sha256 必须是 `80f84c73cf22dfbfbcdd048545ee75c4d76ca9c32c062f4344cecb412b515243`。NPU 上不另放一份。放行要看到参与 rank 的 `fit_state` 为 ready，Draft 打出 stash 这一个文件，没有 `prefit started`，没有 `wrote fit file`，没有 `need_prefit`，sha256 全程不变。若 Draft 因覆盖不到而要求补拟合，停下来，不自动补。
- Target 的 `scheduler.py`、`spec_info.py` 只允许多出 `prepare_scheduler_process` 这一处。差集超出就停，不启动。结束时按收据还原。
- Draft 的 `ntpb_options` 必须是 `[65, 33, 17, 16, 9, 8, 5, 4, 3, 2, 1]`。64 和 32 不能出现。
- Target 只启动一次，每轮都重启 Draft。固定组 `SGLANG_CLEAR_FREEZE_W=1`，`SGLANG_CLEAR_INIT_W` 为该宽度。在线组不设 `FREEZE_W`，`INIT_W=16`。
- 客户端在 NPU 容器里打 Target 的 HTTP，用 RSTeller 正式集 100 条。温度 0，速率 `inf`，超时 600 秒，预算 1024，并发 4，`--flush-cache`，`--skip-metrics`。数据文件是 `/mnt/user/liujg/Downloads/test_RSTeller/json/test/test_RSTeller_ar_qwen3-vl-32B.json`，图片目录是 `/mnt/user/liujg/Downloads/test_RSTeller`。身份检查同时核对调参集 50 条和两边图片不重叠；正式请求只读这 100 条。flush 要看到 TP0 和 TP1 的 `Cache flushed successfully`，以及一次 HTTP 200。共用的 Target 日志按字节偏移切。
- 任何一项放行不过就停这一轮并停下后续轮次，不把重跑拼进同一格。长出窗口的正式轮，`w` 只能是 2、4、8、16。`w_kind` 为 null 的轮没有长出窗口，计入 quiet，不因 `w` 仍是 8 停轮。`w_kind` 有值而 `w` 缺失则停。固定组没有 `d_wpair`；窗口轮的 `w_kind` 必须是 `ordinary`，且 `w` 等于该轮宽度。在线组要有 `d_wpair`，`rule=simple`、`metric=ratio`，并出现 `probe_w` 或 `superset`；`w=16` 的 `n_up` 为 0。`width_kv` 字段必须存在，值可以为 null。null 行数，以及非 null 但与按本行 `max_ell` 重算不一致的行数，写入该轮 `metrics.json`，不拦截。没有 `batch tree expand failed`、`group lookahead fell back`、`spec_shape_mismatch`，`exclude_reason` 里没有 `target_fallback`。
- 主指标是 Output tok/s (wall)。三组各 4 次等权平均，记为 \(T_{16}\)、\(T_4\)、\(T_{on}\)。\(G\) 是这三组里，组内最高与最低之差除以该组均值后的最大值。门槛是 2%。\(D=(T_4-T_{16})/((T_4+T_{16})/2)\)。
- 只有 \(D>0\) 并且 \(D>\max(G,2\%)\)，才记「形成错配」。这时挽回比例 \(R=(T_{on}-T_{16})/(T_4-T_{16})\)，并按块 01–06、07–12 各报一次。\(D<0\) 并且 \(-D>\max(G,2\%)\) 时，结论是「固定 W=4 比固定 W=16 更慢」，不计算挽回比例。其余记「本场未形成错配」，不计算挽回比例。数字仍照实报告。
- 只有形成错配之后才回答和固定 W=4 分不分得开。\(\delta=(T_{on}-T_4)/((T_{on}+T_4)/2)\)。\(|\delta|>\max(G,2\%)\) 并且两块的 \(T_{on}-T_4\) 同号，才记分得开，并写明更高或更低。否则记分不开。
- 另记录、不另设通过线：在线正式轮里 `w_kind` 不是 `ordinary` 的占比；某一格第一次 `w_kind` 为 `ordinary` 且 `w` 离开 16 之前，服务宽度仍为 16 的正式轮占比。探测轮不算这次换宽。`w_kind` 为 null 的轮不进入窗口轮，也不当成换宽。
- 只停本场 session。清理后端口释放、卡 0 与卡 2/3 空闲、原隧道身份未变。

| 轮次 | 阶段 | 块 | 组 | INIT_W | 数据集 | 条数 | 预算 | 第几次 |
|---|---|---:|---|---:|---|---:|---:|---:|
| 01 | 正式 | 1 | 固定 W=16 | 16 | RSTeller | 100 | 1024 | 1 |
| 02 | 正式 | 1 | 固定 W=4 | 4 | RSTeller | 100 | 1024 | 1 |
| 03 | 正式 | 1 | 在线，从 16 起步 | 16 | RSTeller | 100 | 1024 | 1 |
| 04 | 正式 | 1 | 在线，从 16 起步 | 16 | RSTeller | 100 | 1024 | 2 |
| 05 | 正式 | 1 | 固定 W=4 | 4 | RSTeller | 100 | 1024 | 2 |
| 06 | 正式 | 1 | 固定 W=16 | 16 | RSTeller | 100 | 1024 | 2 |
| 07 | 正式 | 2 | 固定 W=16 | 16 | RSTeller | 100 | 1024 | 3 |
| 08 | 正式 | 2 | 固定 W=4 | 4 | RSTeller | 100 | 1024 | 3 |
| 09 | 正式 | 2 | 在线，从 16 起步 | 16 | RSTeller | 100 | 1024 | 3 |
| 10 | 正式 | 2 | 在线，从 16 起步 | 16 | RSTeller | 100 | 1024 | 4 |
| 11 | 正式 | 2 | 固定 W=4 | 4 | RSTeller | 100 | 1024 | 4 |
| 12 | 正式 | 2 | 固定 W=16 | 16 | RSTeller | 100 | 1024 | 4 |

## 结果

| 轮次 | 块 | 组 | 主指标 | Decode tok/s | Output tok/s (wall) | 解码轮速率 | 计入轮 |
|---|---:|---|---:|---:|---:|---:|---:|
| 01 | 1 | 固定 W=16 | 159.49 | 41.37 | 159.49 | 166.99 | 3060 |
| 02 | 1 | 固定 W=4 | 166.21 | 43.16 | 166.21 | 174.32 | 3114 |
| 03 | 1 | 在线，从 16 起步 | 163.98 | 42.52 | 163.98 | 171.80 | 3046 |
| 04 | 1 | 在线，从 16 起步 | 163.10 | 42.12 | 163.10 | 170.62 | 3058 |
| 05 | 1 | 固定 W=4 | 165.75 | 42.73 | 165.75 | 173.66 | 3148 |
| 06 | 1 | 固定 W=16 | 157.12 | 40.67 | 157.12 | 164.75 | 3053 |
| 07 | 2 | 固定 W=16 | 157.14 | 40.84 | 157.14 | 164.08 | 3100 |
| 08 | 2 | 固定 W=4 | 166.08 | 43.14 | 166.08 | 173.95 | 3114 |
| 09 | 2 | 在线，从 16 起步 | 163.12 | 42.44 | 163.12 | 170.44 | 3062 |
| 10 | 2 | 在线，从 16 起步 | 163.25 | 42.37 | 163.25 | 170.70 | 3040 |
| 11 | 2 | 固定 W=4 | 166.85 | 43.14 | 166.85 | 174.83 | 3103 |
| 12 | 2 | 固定 W=16 | 156.36 | 40.54 | 156.36 | 163.57 | 3079 |

形成错配。D=+5.37%，G=1.99%，门槛 2%。固定 W=16 157.53，固定 W=4 166.22，在线 163.36。挽回比例 67.1%，与固定 W=4 的相对差 -1.74%，分不开。
分块挽回比例：块 1 68.2%，块 2 66.2%。
探测轮占比 7.72%，换宽前按 W=16 服务的正式轮占比 11.71%。
