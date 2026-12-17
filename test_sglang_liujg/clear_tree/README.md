# ClearTree 实验材料

ClearTree 的设计文档在 `python/sglang/srt/speculative/clear_tree_remote/design/README.md`，进展、结果和计划在同目录的 `progress/` 下。这里放实验用的脚本：

| 目录 | 内容 |
|---|---|
| [paper/](paper/manuscript/template.tex) | 以现行服务为准的文稿。主文件是 `manuscript/template.tex`，各章在 `manuscript/sections/`，主张、运行号和写法都在这里：英文正文，中文写在对应段落上方的注释里；第 4.4–4.7、5、6 节目前只有中文。图在 `manuscript/figures/`，旧稿在 `versions/` |
| [validate/](validate/README.md) | 在线实验。一次运行一个目录，先写问题，跑完写结果和总结 |
| [theory/](theory/README.md) | 引理、命题和设计选择的数值检验（合成实验），作为论文附录的可复现材料 |
| [sim/](sim/README.md) | 端到端的合成模拟器：收益来源、模块消融、规划器耗时；结果在 `sim/results/` |
| [tools/](tools/README.md) | 在线验证实验用的代理、客户端和分析脚本 |

这些脚本不属于 SGLang 的 Python 包，也不进 CI。
