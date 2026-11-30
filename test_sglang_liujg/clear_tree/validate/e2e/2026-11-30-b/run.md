# ClearTree 接受率分档

## 事先

- `2026-11-30-b` 验证当前 Draft 的接受率校准。运行时锁定 `0fde84e05956ce1a53eb20f02e4710cc4a707d4f`；接受率按树质量分档的提交是 `78b4c18909326a845b2ebb8b8a7934e646ae378c`，其后到 HEAD 没有 ClearTree 包或两份 Target 共享文件的差异。不纳入未提交的运行时修改。场次脚本复制后只从本场入口执行。设备和顺序沿用 [2026-11-29-a](../2026-11-29-a/run.md)，但两份拟合都重新预拟合，一格一次，不是 ABAB 或同条件重复。
- 档宽保持默认 1.5。档键是这棵树分数最高的前 `max(VERIFY_KS)` 个节点的路径质量之和，第 `floor(键 / 1.5)` 档的接受比是 `(ΣA_b + 3P) / (ΣE_b + 3)`。停层、选 K、宽度回放和 `e_pred` 都查这个档。不设置 `SGLANG_CLEAR_ACCEPT_BIN_WIDTH`、`SGLANG_CLEAR_ACCEPT_PER_REQUEST`、`SGLANG_CLEAR_GAIN_RATIO` 或 `SGLANG_CLEAR_AUTO_PREFIT`。分档状态在线学习，不进拟合文件。
- RTX 3090 卡 0 Draft：2B W8A8 INT8、TP1、page 1、`triton`/`triton_attn`、静态内存 0.6、容量 64；910c 卡 2/3 Target：32B、TP2、page 128、`ascend`/`ascend_attn`、静态内存 0.8、容量 65。最大请求数 4、捕图 batch 1/2/4、W/深度/steps 为 8，ClearTree τ=0.5，默认 W/K 候选；账本、bonus、KV reuse 开，Draft 独开 lookahead，接受比半衰期 1000。
- 同步前把 Draft 和 Target 包里的 `clear_tree_fit.json`、`clear_tree_fit.rpd.json`、bak 和 `.tmp` 移到本场 `raw/sync/prior-fits/`，记下 sha256；没有的记 `ABSENT`。残留检查只匹配 `clear_tree_fit*.json` 和 `clear_tree_fit*.json.tmp`。Greedy 只写 `clear_tree_fit.json`，RPD 只写 `clear_tree_fit.rpd.json`。Greedy 块结束不挪走新文件。每块先 Draft 后 Target。放行条件是本模式路径打过 `no fit file`，Target 有 `prefit driver finished state=ready`，Draft 只写一次本模式文件，捕图 batch 1/2/4 都出现，启动验证图预热完成。预热键数按当场捕图形状和 KV bucket 现算。
- 每轮 100 条、温度 0、预算 1024、速率 `inf`、超时 600 秒、`--skip-metrics`。客户端预热和 flush 不计正式用时。正式 `d_round` 从本模式最后一次 `wrote fit file` 之后、且 `prefit` 不为真的记录算。吞吐和接受率相对 29-a 只记录，每格一次，不写成稳定收益。

| 轮次 | 数据集 | 验证 | 并发 | 第几次 | 阶段 |
|---|---|---|---:|---:|---|
| 01 | RSTeller | Greedy | 1 | 1 | 正式 |
| 02 | RSTeller | Greedy | 4 | 1 | 正式 |
| 03 | WaterCaption | Greedy | 1 | 1 | 正式 |
| 04 | WaterCaption | Greedy | 4 | 1 | 正式 |
| 05 | RSTeller | RPD τ=0.4 | 1 | 1 | 正式 |
| 06 | RSTeller | RPD τ=0.4 | 4 | 1 | 正式 |
| 07 | WaterCaption | RPD τ=0.4 | 1 | 1 | 正式 |
| 08 | WaterCaption | RPD τ=0.4 | 4 | 1 | 正式 |

## 结果

**通过。** 8/8 轮、800/800 请求成功，响应 ID 全部唯一，无 fallback。每轮客户端预热后都有双 rank flush 确认和 HTTP 200。两块各重新预拟合一次。正式流量里带 `e_rid` 的行，`c` 是有限正数，`c_key` 是有限数；每块都进入 `floor(c_key / 1.5)` 的 0 到 4 档。吞吐和接受率相对 29-a 只记这一次，不写成稳定收益。

| 轮次 | 负载 | 验证 | 并发 | 成功 | 输出 token | 正式 wall (s) | 吞吐 (tok/s) | 接受 token / Draft token | 吞吐较 29-a |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 01 | RSTeller | Greedy | 1 | 100/100 | 46,257 | 788.673 | 58.652 | 35,563 / 86,904 = 40.92% | −0.78% |
| 02 | RSTeller | Greedy | 4 | 100/100 | 45,499 | 283.951 | 160.235 | 33,070 / 100,472 = 32.91% | +0.33% |
| 03 | WaterCaption | Greedy | 1 | 100/100 | 29,640 | 589.791 | 50.255 | 23,358 / 51,488 = 45.37% | −0.02% |
| 04 | WaterCaption | Greedy | 4 | 100/100 | 29,676 | 266.354 | 111.416 | 21,938 / 63,048 = 34.80% | −1.72% |
| 05 | RSTeller | RPD τ=0.4 | 1 | 100/100 | 43,743 | 683.627 | 63.987 | 34,649 / 73,896 = 46.89% | −0.44% |
| 06 | RSTeller | RPD τ=0.4 | 4 | 100/100 | 44,486 | 257.007 | 173.093 | 33,474 / 89,144 = 37.55% | +1.00% |
| 07 | WaterCaption | RPD τ=0.4 | 1 | 100/100 | 29,011 | 538.127 | 53.911 | 23,474 / 45,368 = 51.74% | −0.44% |
| 08 | WaterCaption | RPD τ=0.4 | 4 | 100/100 | 28,781 | 249.687 | 115.268 | 22,084 / 54,720 = 40.36% | −2.55% |

- **预拟合：** 同步前两端都没有 `clear_tree_fit*.json`，六份规范名都记为 `ABSENT`。Greedy 写 `clear_tree_fit.json` 一次，sha256 `40b3c21d556ce089ed2ffa96569a2f495aab3c77c2659a59c0fd7000ad2a2a7b`。RPD 写 `clear_tree_fit.rpd.json` 一次，sha256 `ea1596c29eac3f70261efe55fc4699f91c63c9d10f989ff797fcfedd09e881ae`，没有改写 Greedy 文件。两份都是 schema 5、指纹 `babb423d`、90 个 H 格、18 个层格。每块 Target 都是一次 `prefit driver finished state=ready`。
- **分档：** 每块 Draft 只打一次 `[CLEAR] accept ratio binned by tree mass, width 1.5`。Greedy 正式轮 37,448 条 `e_rid`，`c_key` 从 0.076 到 6.982；RPD 正式轮 32,553 条，`c_key` 从 0.098 到 6.993。两块的档号都是 0、1、2、3、4。
- **图预热：** 两块都是 `baked=0`、`tree=90`，与当场非解码验证形状乘 KV bucket 的现算键数一致。预热分别是 11.129 秒和 11.856 秒。Draft/Target 捕图分别为 38/21 个形状，batch 1/2/4；Draft 不捕获 `(4, 65)`。
- **清理与中途记录：** 停止时若干 `/proc` 已消失，按退出处理，不是停失败。两块结束后端口和设备回到预检基线，原隧道身份未变。Target 两份共享文件已按备份恢复。Greedy 进行中 HEAD 变成只改论文稿的 `1d2cc8eca`，冻结的 56 项运行时字节没有变化；第一次 RPD 命令因此在启动前停下。随后 `verify_synced` 仍要求 Draft 包为空，和留下新 Greedy 文件冲突，RPD 仍未启动。修正只放行这份已记录的 Greedy 文件后，更新了该驱动脚本的清单行和 `setup-complete.txt`，然后只启动一次 RPD。见 [拦截](raw/sync/rpd-prelaunch-head.txt) 和 [恢复](raw/sync/rpd-prelaunch-recovery.txt)。

从仓库根目录使用本场工具，依次执行冻结并校验 `raw/sync/execution-script-hashes.txt`，然后 `execute.py setup`、`sync`、`greedy`、`rpd`、`restore`。双端服务参数见 [`server.sh`](tools/server.sh)，客户端参数见 [`run-client.sh`](tools/run-client.sh)。`review.py` 为 8/8，`accept.py` 两块都通过，`seal.py` 封存 145 个原始产物。详见 [验收](checks.json)、[汇总](summary.json) 与 [原始清单](raw/SHA256SUMS)。
