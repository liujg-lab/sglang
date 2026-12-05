# SMART 端到端正确性

## 事先

- 运行号 `2026-12-04-a`。Draft 是本机容器 `liujg_sglang` 里的当前工作区。Target 沿用 NPU 上已有的 ClearTree 包，没有为 SMART 同步代码。
- `B_verify=64`，`SGLANG_CLEAR_SMART_ALPHA` 不设。Draft 关闭 bonus，打开账本、KV reuse、lookahead、`TARGET_BACKEND=npu`、接受比半衰期 1000、`FREEZE_W=1`、`SMART=1`。Target 与 `2026-12-01-e` 相同：账本、KV reuse、bonus 开、lookahead 关、FIA、update overlap、图预热、`BAKED_KV=0`。不设 `AUTO_PREFIT`，也不设 `LOCK_K`、`INIT_W`、`PRICE_SCALE`、`FIXED_DEPTH`、`STOP_PRESET_K`、`GROUP_SELECT`、`GROW_WHOLE_BATCH`、`ACCEPT_PER_REQUEST`、`GAIN_RATIO`、`WPAIR_*`、`H_CURVE`、`LAYER_*`、`DEFER_CLOSE`、`TREE_DUMP`、`FORK`。
- 启动前 Draft 包里的 `clear_tree_fit.json` 挪到 `raw/prior-fits/draft/`，sha256 `fbb8b8230685936021b4a720ddad5b56b105c677f63f65db86889558f53fdfa6`。NPU 包里没有 `clear_tree_fit*.json` 或 `.tmp`。
- 两端进程从预拟合一直留到并发 4 结束。并发 4 沿用并发 1 的接受比和层价格。这是正确性检查，不和 `2026-12-01-e` 的 100 条在线组比高低。
- 客户端在 NPU 容器里打 `127.0.0.1:30000`，RSTeller 正式集前 20 条，温度 0，速率 `inf`，超时 600 秒，`--max-new-tokens 1024`，`--flush-cache`，`--skip-metrics`。

## 结果

**通过。** 两格都是 20/20。拟合文件只写了一次，两格之间 sha256 仍是 `3bd54b828d063de7c62254faed0e412e3fb7404e35d4b93809e312666d6e7a9b`。没有 `spec_shape_mismatch`，没有 `target_fallback`。拟合就绪之后没有 `smart rule waits`。计入的正式轮 `k_mode` 全是 `smart`。

Draft 就绪行是 `stop=smart group=per_tree rho=1.0 depth=online`，下一行 `smart rule budget=64 alpha=0.8 costs=prefit_greedy q=excluded`，并打过 `no fit file`。Target 捕图出现 batch 1、2、4。验证图预热是 `baked=0 tree=90`。预拟合 `prefit driver finished state=ready elapsed_s=168.065`。

每格 flush 后，Target 的 TP0 和 TP1 各有一条 `Cache flushed successfully`。客户端没有打印 `flush_cache failed`。

正式轮只计 `rids` 全部属于该格 `response_meta_info.id`、且不是 `prefit`、也没有 `exclude_reason` 的 `d_round`。平均树深和平均保留节点按这些轮的 `e_rid` 计算。保留节点是 `e_rid.smart.kept`，上限是 `max(B_verify // b, 1)`。`last.kept` 是最后一层新留下的个数，不是整棵树。

| 格 | 并发 | 成功 | Decode tok/s | Output tok/s (wall) | 正式轮 | `k_mode` | 平均保留节点 | 最大保留节点 | 平均树深 |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|
| 01 | 1 | 20/20 | 50.234 | 49.632 | 2564 | smart 2564 | 19.041 | b=1 为 40，上限 64 | 5.657 |
| 04 | 4 | 20/20 | 35.432 | 134.186 | 734 | smart 734 | 9.733 | b=4 为 16，上限 16；b=3 为 18，上限 21；b=2 为 16，上限 32；b=1 为 24，上限 64 | 4.919 |

- 01 的 2564 轮全是 b=1。另有 20 轮因 `prefill`、`finish` 或 `new_rid` 排除，不进上表。
- 04 的 734 轮里 b=4 有 652，b=3 有 51，b=2 有 25，b=1 有 6。另有 33 轮因 `finish`、`prefill` 或 `new_rid` 排除。
- 两格正式轮的 `bonus_ready_rids` 都是空的。`smart_wait` 没有出现。没有任何一轮的 `smart.kept` 超过该轮批大小对应的上限。

Draft 进程环境只有计划里的 9 个 `SGLANG_CLEAR_*`。Target 由启动脚本先清掉 `SGLANG_CLEAR_*`、`SGLANG_FORK_*`、`SGLANG_NPU_TREE_GRAPH_*` 再导出 12-01-e 那一组；正在跑的命令行与这份脚本一致。

结束后 30000 和 30001 已释放，卡 0 没有计算进程，NPU id 1 的 chip 0 和 1 没有进程。两条 `ssh -N` 的 pid 和 cmdline sha256 与开跑前相同：本机 `2942535` / `d65c3d646ae5149a50e4d3bd3e6465db6915f1599a90ccc4f90983e21109eb36`，NPU `813660` / `2af10206eabc7c6848f6281032d9e1f3dc9fed573a479bc0f9bab50173925d0a`。
