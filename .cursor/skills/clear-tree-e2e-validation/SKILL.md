---
name: clear-tree-e2e-validation
description: Runs a real ClearTree remote end-to-end experiment from the user's current matrix. Use when the user explicitly asks to run or prepare ClearTree E2E on CUDA Draft and Ascend NPU Target. Concurrency, batch capture, request count, and switches come from that request.
disable-model-invocation: true
---

# ClearTree 真实端到端验证

流程是「建档 → 空闲保护与窄同步 → 按用户矩阵运行 → 离线验收 → 清理」。只跑用户指定的并发、负载和轮数。不另加冒烟、重复轮、A/B、并发扫描或在线策略验证。不运行 CPU、mock、unittest 或 pytest，也不把它们写入通过线或交付。本 skill 不替代当前实现和 ClearTree README。

## 先读

1. `AGENTS.md` 的真实实验环境、设备、同步方式和隧道限制。设备、卡号、地址和隧道以该文件和用户当次指定为准。不把其中的地址、账户或口令写入脚本、日志或归档。
2. `python/sglang/srt/speculative/clear_tree_remote/README.md` 和这次行为的直接控制点。指标名以当前实现为准，不用历史字段。
3. 固定用户给出的角色、模型、设备、TP、page、注意力后端、静态内存、最大请求数、候选、容量、捕图 batch、bonus、ledger、lookahead、KV reuse、并发、条数、`max-new-tokens` 和轮数。

索引里最近一场已经跑完的 ClearTree 目录只说明文件和脚本怎么放。当前可看 `test_sglang_liujg/clear_tree/validate/e2e/2026-11-29-b/`。不复制它的并发、条数、捕图 batch、开关、数字，也不复制它里面过宽的拟合文件名。`2026-11-29-c` 是自回归，没有 Draft，也不跑 `parse_argv.py`，不是 ClearTree 启动模板。历史 `raw/` 缺失时直接说明，不为取旧脚本重跑旧实验。

## 1. 建档

- 新建 `test_sglang_liujg/clear_tree/validate/e2e/<YYYY-MM-DD-后缀>/`，不覆盖既有场次。同时在 `test_sglang_liujg/clear_tree/validate/e2e/README.md` 的场次索引补一行：运行号、测什么、结果先写「未跑」。「测什么」写明条件和是 ABAB 还是同一条件的重复。跑完只改结果这一格，不把数字抄进索引。
- 开跑前写 `run.md` 的「事先」一节：范围、预热与 flush。每次试验用两位序号 `01`、`02`，负载、条件、第几次和阶段写在表内。看到结果后不回改这一节。跑完把数字和总结写进「结果」。`meta.json` 保留运行号和实验格；`voided` 只在你决定跳过这场汇总时设置。其余只记整场共用的开关，按这场实际因素增减。
- 在新场的 `tools/` 里写这次的启动脚本。模板的 `tools/` 是空目录，没有可直接执行的起步脚本。并发、条数、温度和 `max-new-tokens` 写在这场脚本里，并与试验表一致。计时客户端按数据集选：ShareGPT 用 `test_sglang_liujg/evaluation/eval_spectre_text_serving.py`，未要求 BLEU/ROUGE 时加 `--skip-metrics`；Alpaca、HumanEval、MT-bench 用 `eval_spectre_textbench_serving.py`，每个数据集单独调用，不用 `--dataset all`，不加 `--skip-metrics`；GSM8K 用 `eval_spectre_gsm8k_serving.py`，不加 `--skip-metrics`，它自带的准确率留在 CSV，不作为通过条件；RSTeller 用 `eval_spectre_rsteller_serving.py`，WaterCaption 用 `eval_spectre_watercaption_serving.py`，这两个未要求 BLEU/ROUGE 时加 `--skip-metrics`。不回改其他场次的脚本。
- 复用历史脚本时，把入口和间接导入的实验工具一并复制到本场 `tools/`，将导入和输出路径指向本场。旧场次只读，可作为复制来源或数据与日志参考，不直接执行旧目录中的脚本。复制来源选服务和数据集相同的那场，不选最新一场。阶段计时文件和 `SGLANG_CLEAR_DRAFT_PHASE_TIMING` 只属于打开了阶段计时的消融，宽度实验不要装上。
- 复制之后、第一次冻结之前，把上一场写死的身份改到本场。`execute.py` 和 `seal.py` 的 `SPILL` 必须是本场自己的目录，两处相同，例如 `/home_18T/liujg/tmp/ct-<本场运行号>`；沿用旧路径会覆盖上一场的原始日志。`supervisor_base.py` 的 `RUN_ID` 必须等于本场目录名，否则启动即报错。`meta.json` 的 `commit` 必须等于 `git rev-parse HEAD`，`checked_head()` 不等就拒绝冻结。`data_identity.py` 和 `staging_reuse.py` 的 `data_check` 必须是本场要读的文件，两边的键和行数一致。`table_metrics.py` 里的预期轮数、分组宽度和索引行号改成这场的矩阵。驱动从每一轮读的字段都要在 `meta.json` 里；缺字段会在客户端已经成功之后、写下 `metrics.json` 之前退出。
- 每个试验使用和序号相同的新容器临时目录，日志放在 `raw/<序号>/`。保留失败记录、原始日志和脚本哈希。已有正式流量的试验如需重跑，另开场次，不拼接多次客户端输出；启动前被拦截的情况见下方故障排查。
- `raw/` 放双端日志、客户端 JSONL/CSV/manifest、包与数据 hash、同步前备份和清理证据。不创建 commit 或 branch，不改已有启动脚本和已批准计划。

## 2. 预检与窄同步

- 确认本机 Docker 和远端 SSH 可用。沙箱看不到 Docker socket 时，用相应权限在宿主机重试。
- 确认所有编辑任务（含后台任务）已结束，再为 `meta.json`、启动、计时、验收脚本及其实际执行依赖生成 SHA-256 清单，冻结在本场 `raw/sync/`。冻结只收普通文件，排除 `__pycache__` 和 `.pyc`。冻结后用 `python3 -B`，不再在 `tools/` 里编译。同步前及每个模式启动前复核原清单：同步前核对本地输入和已就位的执行副本，副本就位后核对双端实际执行的文件（含容器挂载路径），未全部通过不启动。
- 同步前和每次启动前确认：没有他人的非僵尸服务、HTTP 端口空闲、所选设备空闲、既有 `ssh -N` 的 PID、启动时间、UID、命令和 boot ID 不变。观测不完整或有冲突任务就停止，不结束他人任务。不新建、不杀掉 `ssh -N`，不运行 `sudo tc`。
- 本地和 NPU 是两份代码。先备份远端 ClearTree 包，再只同步本次授权包：NPU `/tmp` 中转、`docker cp`、容器内解包、属主改回。禁止直接写入无权限的包目录或覆盖整仓。
- 包摘要用 `.cursor/skills/clear-tree-e2e-validation/scripts/package_manifest.py`。本机和 NPU 容器各跑一次，再 diff 两份输出。需要把同一组文件打包时加 `--tar`。脚本排除 `__pycache__`、`.pyc`、`clear_tree_fit.json` 和 `.tmp`。核对数据身份。经 pty 抄回来的清单带 CR，diff 之前去掉。核对 tar 时只认拟合文件名；`clear_tree_fit.py` 是源码，不是拟合文件。
- 现行拟合有两份：greedy 的 `clear_tree_fit.json`，RPD 的 `clear_tree_fit.rpd.json`。打包只排除前者，所以 `.rpd.json`、`.bak.json`、`.bak2.json` 会进 tar。重新预拟合时，打包前把这些文件从 Draft 包目录移到本场 `raw/sync/`，记下 sha256，不删除。NPU 上的同名文件同样移走。Draft 才写现行拟合，NPU 上经常只有 bak；缺文件记 `ABSENT`，scp 找不到路径时不要让后续步骤退出。这些文件经常属主是 root，用挂载该目录的容器执行移动。移走后的残留检查只匹配 `clear_tree_fit*.json` 和 `clear_tree_fit*.json.tmp`；`clear_tree_fit*` 还会命中源码 `clear_tree_fit.py`。
- 解包不会删掉目标目录里多出来的文件。复用拟合时，同步的保留集留下这两份现行文件。重新预拟合时，保留集不要包含它们，否则旧的 `.rpd.json` 会让 FIT 握手跳过 `need_prefit`。
- 没有控制终端时，口令 SSH 用 `SSH_ASKPASS_REQUIRE=force`，askpass 只从环境变量打印口令，口令不写入脚本或归档。有真实 tty 才走 pty；pty 不会把调用方的标准输入送到远端。远端脚本放进 ssh 命令行，用 base64 传过去再解码执行，不用 `bash -s` 加本地 heredoc。`docker exec` 外面的 `< file` 重定向发生在宿主机；要读容器里的文件，把重定向放进 `bash -lc`。
- 启动前用 `PYTHONPATH=python python3 .cursor/skills/clear-tree-e2e-validation/scripts/parse_argv.py --role draft -- <Draft argv>`，Target 把 `--role` 换成 `target`。它调用 `prepare_server_args` 和 `apply_clear_tree_settings`，Draft 的 `on_npu` 为假，Target 为真，不启动服务。解析失败就不要启动。候选与该端包的默认列表相同时，省略 `--clear-tree-widths` 和 `--clear-tree-ks`。实验凭据不写入脚本或产物。

## 3. 运行

- 先建好该试验的容器临时目录，再把 stdout 重定向进去。目录不存在时重定向会让进程立刻退出。
- 先启动 Draft 并等到 HTTP 就绪，再启动 Target。Target 的内置预热会访问 Draft；Draft 未就绪时单独启动 Target 会形成 RPC 超时，向它发的 FIT 查询也会落空，等待不会放行。这种启动不作为端到端结果。用户没有要求每轮冷启动时，一次拉起的服务可以连续跑该场的多个试验。要求冷启动时，每轮都重新走这一顺序。
- 要求重新预拟合时，`/health` 返回 200 还不够。发客户端前要看到：Draft 对将用的拟合路径打过 `no fit file`，Target 的 `prefit driver finished state=ready`，Draft 只写了一次本模式的拟合文件。捕图期间健康检查可以一直不是 200，这不是挂死。
- 启动参数核对角色、设备、TP、page、注意力后端、静态内存、最大请求数、候选、容量和捕图 batch。NPU 容器设置 `PYTHONPATH`。客户端在 NPU 上请求 Target HTTP。按试验表把图文或纯文本计时脚本及其同目录依赖拷到 NPU 的独立目录。输出文件名会带唯一 run id。`--skip-metrics` 只加在有这个参数的脚本上：ShareGPT、RSTeller、WaterCaption。Alpaca、HumanEval、MT-bench 和 GSM8K 不加。
- 正式客户端内部的一次预热和 flush 不计入吞吐。flush 是否成功看 Target 日志里的 `Cache flushed successfully` 和 HTTP 200。`Cache flushed successfully` 按参与的 scheduler 各记一行，tp 2 通常是两行，且带 `TP0]`、`TP1]`。tp 1 不带 `TP0]`，未标注的那一行就是 rank 0；要求行内有 `TP0]` 会把已经 flush 的 tp 1 看成失败。`POST /flush_cache` 的 HTTP 200 通常只有一行。本场打开了 flush 时，两者都要至少 1，不必相等。没开 flush 的试验不按缺 flush 失败。客户端在 flush 失败时仍会进入正式计时。`max-new-tokens` 是预算。
- 捕图和预热可以持续数十分钟。只根据日志是否继续推进、进程是否存活判断；静默本身不是挂死。用宿主机 PID 做 `ps -p`，不用容器里 `echo $$` 的值。对容器内 uid 0 的进程执行 `kill -0` 会因权限失败，看起来像进程已经退出。设备、形状、捕图或正式请求失败时停止并留证。
- 若本场要求验证 Target 启动图预热，在线门禁通过后才发正式请求。在线放行和离线验收使用同一套日志事件规则：预热事件锚定当前实现的消息前缀（如 `[SR CudaGraph] Target verify graph warmup`），缺图、图更新/回放失败和启动异常按具体错误消息识别。排除 `server_args=ServerArgs(...)` 配置行，不用 `warmup` 与 `fail` 的关键词组合匹配整条日志。按当前实现和本场捕图形状、KV bucket 计算预期预热键数，不把历史场次的数字当默认值。核对完成记录的唯一性及参与 rank 的几何一致性。tp 1 的 `fit_state` 和启动图预热完成行同样不带 `TP0]`，未标注行是 rank 0；要求该前缀会把已经 ready 的服务看成未就绪。
- 修改预热门禁后，启动前用完整、未预筛选的历史日志回放实际筛选链（如容器 `awk` 筛选和 Python 判定），核对在线与离线的结论一致。确认成功日志可放行，真实跳过或图更新/回放失败即使与成功记录同时出现也会拦截；完成记录缺失或重复、TP 几何不一致也应拦截。回放只验证日志解析，不计为实机验收。见 [预热门禁回放记录](../../../test_sglang_liujg/clear_tree/validate/e2e/2026-11-29-a/raw/warmup-gate-replay.txt)。
- 性能用客户端自身计时。日志按完整行判断。可选模型导入提示，以及已证明为本场停止造成的停机输出，不是运行失败。

## 4. 验收

- 捕图证据是日志里的 `Capturing: bs=` 行。用户指定的 batch 都出现才算捕到。容量不够而没有出现的形状单独写出，不算捕图失败。捕获完成不等于运行时命中。
- 只记录当次矩阵打开的开关。Bonus 开启时，核对 Draft 的 `SGLANG_CLEAR_BONUS_PREDICTION`、lookahead、page size 和 KV reuse 是否与矩阵一致，并记录当前实现的 bonus 计数。周期计数是每个已刷窗口的增量，只加 Draft rank 0。窗口原因是 `idle` 表示该窗已刷出。没有指标窗口，或窗末尾没刷出的尾数，记为 missing，不记成 0。
- 指标名以当前 README 和实现为准。历史的 `opt_bonus_batch_*`、`skipped_graph`，以及 `is_bonus=False` 的普通层图复用，不当作批量 bonus 证据。客户端并发不等于每轮 batch。
- 日志收回 `raw/` 后运行 `python3 .cursor/skills/clear-tree-e2e-validation/scripts/accept_logs.py --raw <场次>/raw`。它按试验目录汇总 JSONL 的成功数、输出 token、正式 wall 和吞吐，以及总 `spec_accept_token_num / spec_draft_token_num`。Target 日志列出 `Capturing: bs=` 的 batch 与 ntpb、各 TP 的 `Cache flushed successfully` 和 `POST /flush_cache` 的 HTTP 200。没有 `TP<n>]` 前缀的 `Cache flushed successfully` 计成 rank 0。Draft 日志加 rank 0 的 `[SR Draft round]`：`full`、`idle`、四个 `opt_bonus_*`；末窗不是 `idle` 时尾数记 `tail=missing`。正式 `d_round` 给出 `hold_ms`、`q_ms`、`hold_invalid` 和排除轮。脚本只打印数字，不判定通过。客户端产物名是 `client.<时间>-<id>.jsonl`。`accept_logs.py` 丢掉最后一次 `wrote fit file` 之前那一代 `d_round`。
- 正式阶段的 Target `t_verify` 从 Target 日志自己的 `prefit driver finished` 那一行之后算。不要用 Draft 或客户端的墙钟去切，NPU 时钟和 Draft 主机不是同一套。晚到 RPD 掩码在 `d_rpd`，按 `(session_id, rpc_seq)` 对打分轮。没对上的轮可以散在整段里，不只有进程结束时的尾数。
- 请求数、成功数、输出 token 和正式 wall time 要互相符合。吞吐是总输出 token 除以正式 wall，也就是客户端的 `output_tok_s`（Output tok/s (wall)）。客户端另外还有 Decode tok/s（`decode_tok_s`）：可测请求在首个流式块之后的 token 数，除以各请求解码时长之和，不含首 token 等待。它不是正式吞吐，两者不要互相替代。接受率是总 `spec_accept_token_num` 除以总 `spec_draft_token_num`，不用按请求平均的接受率。把上述数字写入 `run.md` 的「结果」、`summary.json` 和 `checks.json`，并保留 `meta.json` 和产物 hashes。客户端结束不等于验收通过。

## 5. 清理

- 启动时用 `python3 .cursor/skills/clear-tree-e2e-validation/scripts/process_identity.py <宿主机 PID>` 记录 NSpid、session、start ticks、UID 和 boot ID。发信号前再跑一次，这些字段一致才在容器内对 `container_nspid` 发信号。容器进程常常是 uid 0，宿主机用户发信号会被拒绝。只停止本场 owned session。本场 session 里还有 scheduler、detokenizer 和 inductor worker。sid 与 boot ID 一致后，对每个仍存活成员的 `container_nspid` 发信号。禁止 `pkill -f clear-tree-role`、按命令行广杀 Python，或停止 SSH 隧道。
- 容器里 `echo $$` 得到的是 `container_nspid`，不是宿主机 PID。用这个数字做宿主机 `ps -p` 会以为服务已退出。`process_identity.py` 读的是它所在环境的 `/proc`，所以对宿主机 PID 要在 NPU 宿主机上跑；`docker exec` 配宿主机 PID 会报 `missing /proc`。由容器 pid 找宿主机 pid 时，扫宿主机 `/proc/*/status` 里 `NSpid` 的最后一列。
- 列出进程和读 `/proc` 之间，成员可能已经退出。`missing /proc` 不是停止失败。这个循环不要用 `set -e`，否则后面的成员会被丢掉。
- 已经存在的交互式 `docker exec` 和 `tail` 不属于本场，不停止。清理证据要能看出 owned session 没有存活成员、HTTP 端口已释放、所选设备空闲、隧道身份未变。停完以后 session 里可以只剩僵尸，僵尸不是正在运行的服务。端口已释放是 `ss` 没有该端口的监听行；`awk` 退出码 0 不能当成端口仍被占用。
- 交付结果目录、实际命令、每轮请求与吞吐、图捕获、失败与重试、清理状态和未验证项。缺必要证据时写明阻塞。

## 常见故障排查

以下只在遇到对应症状时参考，不改变上面的测试流程或验收条件。

- **启动前脚本哈希不符**：停止并保留拦截记录，不重算清单放行。只有确认该模式两端均未启动服务、未发正式流量，并恢复原始文件字节、通过原清单校验和双端空闲预检后，才可在同场重试启动。必须改变冻结输入或已有正式流量时，另开场次，不拼接结果。门禁失败也要完成本场应做的清理和恢复。见 [RPD 拦截和恢复记录](../../../test_sglang_liujg/clear_tree/validate/e2e/2026-11-29-a/raw/sync/rpd-prelaunch-recovery.txt)。
- **远端 `bash -s` 卡住**：口令辅助 SSH 走 PTY，不会转发本地 heredoc。只中止卡住的那次命令，不动既有隧道；可用 `scp` 把独立脚本传到远端，再按路径执行。
- **客户端报 `CLIENT_BUSY`**：先核对进程身份和输出目录。确认本轮客户端已在运行，就等它结束并检查产物，不重复提交；身份不明时不要停进程或重发请求。
- **`scp -r` 报 `unexpected filename: .`**：去掉远端目录末尾的 `/.`，按目录名取回整个目录。
- **tp 1 被误判为未就绪或未 flush**：日志里已有 `prefit driver finished state=ready`、HTTP 已就绪，或 flush 返回 HTTP 200，但检查仍超时或失败。tp 1 的 `fit_state`、图预热完成和 `Cache flushed successfully` 不带 `TP0]`。按未标注行认 rank 0，不要要求该前缀。见 [14B 就绪恢复记录](../../../test_sglang_liujg/clear_tree/validate/e2e/2026-12-01-a/raw/sync/qwen25-readiness-recovery.txt)。
- **重试尚未接受的块时出现两份 JSONL**：容器和 NPU 宿主机上的旧试验目录还在。`docker cp` 进已有宿主机目录会把上一次的 `client.*.jsonl` 并进来。拉到新的宿主机目录，再按目录名 `scp`，不要在远端路径末尾加 `/.`。旧产物挪到本场 `raw/sync/` 归档，不并进被接受的试验目录。已经有被接受的正式流量仍另开场次，不拼接。
- **离线验收找不到日志或漏掉前一对进程的轮次**：临时目录中的相对软链按链接所在位置解析；指错时改用绝对路径。`accept_logs.py` 每个角色只选一份日志，拼接重启前后的 Draft 日志会让最后一次 `wrote fit file` 之前的 `d_round` 被过滤；排查时把两代日志分开读。
- **统计 `e_rid` 报 `'str' object has no attribute 'get'`**：`d_round` 和晚到的 `d_rpd` 中，`e_rid` 是按请求 ID 索引的字典，也可能是 `null`。有字典时遍历其值以读取记录，直接遍历字典拿到的是请求 ID。
- **重启前误报服务忙**：如果匹配到的进程只有 `<defunct>`，用进程状态确认并排除 `Z`。僵尸不是活服务，也不能据此断定端口已释放或设备已空闲，仍分别查看这两项。
- **移走拟合后残留检查仍失败**：`find -name 'clear_tree_fit*'` 会命中 `clear_tree_fit.py`，同步以非 0 退出。本场 `tools/` 在第一次冻结前就把残留检查写成 `clear_tree_fit*.json` 和 `clear_tree_fit*.json.tmp`。从 2026-11-29-b 复制后先改这一处，再冻结；不在容器里临时改检查，也不改 2026-11-29-b 本身。文件在容器的归档目录里，不在包目录里。先按收据把它们拷回包目录并核对 sha256，再重试。重试若先 `rm -rf` 归档目录，会删掉唯一副本。本场 `raw/sync/prior-fits` 已存在时，不带 `exist_ok` 的 `mkdir` 也会挡住重试；`sync-failure.txt` 是独占创建，不改名就写不出下一次失败记录。不改冻结字节，不重算清单。
- **`docker exec -d` 或 `timeout` 之后端口仍占用**：`docker exec -d` 会向尚在 import 的进程送 SIGHUP，日志为空。用前台 `docker exec bash -lc 'nohup setsid … &'` 脱离。对 docker 客户端的 `timeout` 不会杀掉已经脱离的服务。重试前先看谁在听端口：命令行是本场的、而且还没有正式请求时，沿用该进程并补记宿主机 pid，不要再起一份。已经有正式流量就另开场次。
- **预检把 awk 自己当成服务**：`ps | awk` 的程序文本里若含有 `sglang.launch_server`，会把 awk 自己当成服务。排除状态以 `Z` 开头的行，并排除命令名是 awk 的行。不要把整份僵尸名单写进「有活服务」的证据。
- **`pexpect` 建控制连接报 `PermissionError: [Errno 1]`**：`pty.openpty()` 能成功，但 `preexec_fn` 里的 `os.setsid()` 让 `PtyProcess.spawn` 失败。本机 `python3` 没有 `pexpect`，`python3.10` 有。去掉 `setsid`，让该 Python 进程留在后台托住 ControlMaster。这不是 `ssh -N`，不新建、不杀掉既有隧道。口令 SSH 没有真实 tty 时，会在密钥交换阶段失败。可以用 `SSH_ASKPASS_REQUIRE=force`，askpass 只从环境变量打印口令；口令不写入 skill、脚本或归档。ControlMaster 不是 `ssh -N`。解析远端输出时跳过登录横幅和空行，只认已知字段。
- **形状不一致会关掉这一进程的投机**：日志出现 `[CLEAR] spec_shape_mismatch target=(W, D_t, W) draft=(W, D_d, W)` 后，该进程不再投机。三元组是 `(width, max_depth, width)`，中间一项是该端的 `--clear-tree-max-depth`，并与 `--speculative-num-steps` 相同。客户端可以返回成功，但整段是 fallback，接受 token 为 0。还没有正式流量时，在本场把两端深度参数改成一致后重启再继续。已经有正式流量就另开场次，不把这次 fallback 请求并进吞吐。
- **`auto_prefit_off` 之后出现 breaker**：关闭自动预拟合时，就绪证据是参与 rank 上早先的 `[CLEAR fit_state]` 为 `state=failed`、`reason=auto_prefit_off`，再加上预热、捕图和 HTTP 200。形状不一致会把最新状态打成 `breaker`。早先那条 `auto_prefit_off` 仍然算数；这条 JSON 里的 `failed` 不是图启动错误。tp 2 要看到 TP0 和 TP1；tp 1 没有 `TP0]` 的那一行就是 rank 0。日志里的 `tau=-1.0` 含有子串 `tau=-1`，按这个子串匹配即可，保留行内空格，不要求 `-1` 后面立刻结束。
- **排除轮的 `k_mode` 为 null**：`excluded` 为真的 `d_round` 可以没有树行，这时 `k_mode` 为 null。正式核对只看未排除的轮，核对锁定的 `k`、`k_mode`、宽度和树深。`accept_logs.py` 已经把排除轮分开计数。和客户端对不上的 `d_round` 先按排除轮和预热轮看。
- **允许 fallback 的试验没有 `metrics.json`**：场内脚本若在 `spec_fallback_ct == 0` 之后才写 `metrics.json`，约定允许 fallback 的试验就只有 JSONL、CSV 和 stdout。`--skip-metrics` 仍会留下 CSV。缺 `metrics.json` 不表示整场缺客户端产物。`accept_logs.py` 不读这个文件。
- **客户端已成功但驱动在写 `metrics.json` 时退出**：症状是 `ClearTree run: 'scenario'` 或同类 `KeyError`。这一轮已有正式流量。另开场次，不把该轮 JSONL 拼进下一场。先补上 `meta.json` 里缺的字段再冻结。
- **换宽把探测轮算进去**：`switch_rows` 只认 `w_kind == "ordinary"` 且 `w` 离开本场起始宽度的轮。探测轮不算换宽。换宽前占比里的起始宽度用本场的值；从旧脚本留下的 `8` 会把从 16 起步的运行算错。
- **没长出窗口的轮把整场停掉**：这种轮可以是 `w=8` 且 `w_kind` 为 null。只看 `w_kind is None` 就计入 quiet。`w_kind` 有值而 `w` 缺失仍然停该轮。
- **删掉作废场次后索引仍指向它**：`raw/` 在仓库里被忽略，大日志在溢出目录。删场次时连 `/home_18T/liujg/tmp/ct-<运行号>` 一起删，并去掉索引里的那一行。后一场事先里点到这场名字的句子不改。
