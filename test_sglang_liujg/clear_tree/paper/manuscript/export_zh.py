#!/usr/bin/env python3
"""从 template.tex 的中文注释导出 draft_zh.md，供快速阅读。

用法：
    python3 export_zh.py            导出一次
    python3 export_zh.py --watch    持续监视，保存 template.tex 或 ref.bib 后自动导出

template.tex 的写法约定：
    % 中文        论文的中文原文，内容是 Markdown（标题、表格、图片都可以）
    %% 注：……    阅读笔记，导出为引用块；不属于论文原文
    \\[ ... \\]     中英文共用的公式，导出为 $$ ... $$

只从 template.tex 导出，不会反向修改。draft_zh.md 每次都会被整个覆盖。
"""

import argparse
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEX = HERE / "template.tex"
BIB = HERE / "ref.bib"
OUT = HERE / "draft_zh.md"

HEADER = "<!-- 由 export_zh.py 从 template.tex 自动生成，请勿手改。 -->"
HAN = re.compile(r"[\u4e00-\u9fff]")
CITE = re.compile(r"\s*\\cite\{([^}]*)\}")
IMAGE = re.compile(r"(!\[[^\]]*\]\()([^)/]+)(\))")
BIB_ENTRY = re.compile(r"^% (\[\d+\] .+)$", re.M)
OTHER_MATH = re.compile(r"\\begin\{(equation|align|gather|multline|eqnarray)\*?\}")


def format_cite(match):
    """\\cite{3,4,5,6} -> [3–6]；\\cite{1,2} -> [1, 2]。"""
    keys = [k.strip() for k in match[1].split(",")]
    if not all(k.isdigit() for k in keys):
        return " [" + ", ".join(keys) + "]"
    runs = []
    for n in map(int, keys):
        if runs and n == runs[-1][-1] + 1:
            runs[-1].append(n)
        else:
            runs.append([n])
    parts = []
    for run in runs:
        if len(run) >= 3:
            parts.append(f"{run[0]}–{run[-1]}")
        else:
            parts.extend(map(str, run))
    return " [" + ", ".join(parts) + "]"


def convert(tex, bib):
    """返回 (Markdown 文本, 提醒列表)。"""
    out, warnings = [HEADER, ""], []
    started = in_body = in_math = False

    def image(match):
        path = f"figures/{match[2]}"
        if not (HERE / path).is_file():
            warnings.append(f"第 {number} 行：找不到图片 {path}")
        return match[1] + path + match[3]

    for number, line in enumerate(tex.split("\n"), 1):
        # 论文标题（% # ...）之前是模板说明。
        started = started or line.startswith("% # ")
        if not started:
            continue
        text = line.strip()
        if text == r"\end{document}":
            break
        in_body = in_body or text == r"\begin{document}"

        if in_math:
            if text == r"\]":
                in_math = False
                out += ["$$", ""]
            elif not text.startswith("%"):
                out.append(line)
        elif text == r"\[":
            in_math = True
            out += ["", "$$"]
        elif text == r"\begin{abstract}":
            out += ["", "## 摘要", ""]
        elif line.startswith("%%"):
            out.append(("> " + line[2:].strip()).rstrip())
        elif line.startswith("% "):
            text = line[2:].rstrip()
            if HAN.search(text) or text.startswith(("|", "#")):
                text = CITE.sub(format_cite, text)
                out.append(IMAGE.sub(image, text))
            elif in_body:
                warnings.append(f"第 {number} 行：注释里没有中文，已跳过：{text[:40]}")
        else:
            if line.startswith("%") and HAN.search(line):
                warnings.append(f"第 {number} 行：% 后面缺少空格，已跳过：{line[:40]}")
            elif OTHER_MATH.match(text):
                warnings.append(f"第 {number} 行：只支持 \\[ \\] 公式，已跳过：{text[:40]}")
            out.append("")

    if in_math:
        warnings.append(r"有 \[ 没有对应的 \]")
    for entry in BIB_ENTRY.findall(bib):
        out += ["", entry]

    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n", warnings


def export():
    text, warnings = convert(
        TEX.read_text(encoding="utf-8"), BIB.read_text(encoding="utf-8")
    )
    OUT.write_text(text, encoding="utf-8")
    print(f"{time.strftime('%H:%M:%S')} 已导出 {OUT.name}（{text.count(chr(10))} 行）")
    for warning in warnings:
        print("  提醒：" + warning, file=sys.stderr)


def modified():
    return [p.stat().st_mtime_ns if p.exists() else None for p in (TEX, BIB)]


def watch():
    print("正在监视 template.tex 和 ref.bib，按 Ctrl+C 结束。")
    last = None
    while True:
        now = modified()
        # 有的编辑器保存时先删后建，文件暂时不在就等下一次。
        if now != last and None not in now:
            export()
            last = now
        time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description="从 template.tex 导出中文阅读稿")
    parser.add_argument("--watch", action="store_true", help="保存后自动重新导出")
    if parser.parse_args().watch:
        try:
            watch()
        except KeyboardInterrupt:
            print()
    else:
        export()


if __name__ == "__main__":
    main()
