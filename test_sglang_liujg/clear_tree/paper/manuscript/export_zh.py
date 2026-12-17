#!/usr/bin/env python3
"""从 template.tex 和 sections/ 的中文注释导出 draft_zh.md，供快速阅读。

用法：
    python3 export_zh.py            导出一次
    python3 export_zh.py --watch    持续监视，保存 .tex 或 ref.bib 后自动导出

各章按 template.tex 里 \\input{...} 的顺序读入，\\input 要单独占一行。

.tex 的写法约定：
    % 中文        论文的中文原文，内容是 Markdown（标题、表格、图片都可以）
    %% 注：……    阅读笔记，导出为引用块；不属于论文原文
    \\[ ... \\]     中英文共用的公式，导出为 $$ ... $$

只从 .tex 导出，不会反向修改。draft_zh.md 每次都会被整个覆盖。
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

HEADER = "<!-- 由 export_zh.py 从 template.tex 和 sections/ 自动生成，请勿手改。 -->"
HAN = re.compile(r"[\u4e00-\u9fff]")
CITE = re.compile(r"\s*\\cite\{([^}]*)\}")
IMAGE = re.compile(r"(!\[[^\]]*\]\()([^)/]+)(\))")
BIB_ENTRY = re.compile(r"^% (\[\d+\] .+)$", re.M)
INPUT = re.compile(r"\s*\\input\{([^}]+)\}\s*(?:%.*)?")
ROOT_HINT = re.compile(r"%\s*!TEX\b", re.I)
OTHER_MATH = re.compile(r"\\begin\{(equation|align|gather|multline|eqnarray)\*?\}")


def input_path(line):
    """\\input{sections/x} 指向的文件；其他行返回 None。"""
    match = INPUT.fullmatch(line)
    return (HERE / match[1].strip()).with_suffix(".tex") if match else None


def read_lines(path):
    """依次返回 (位置, 一行内容)，遇到 \\input 就换成那个文件的内容。"""
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        where = f"{path.relative_to(HERE)} 第 {number} 行"
        child = input_path(line)
        if child is None:
            yield where, line
        elif child.is_file():
            yield from read_lines(child)
        else:
            sys.exit(f"{where}：找不到 {child.relative_to(HERE)}，没有导出。")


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


def convert(lines, bib):
    """lines 来自 read_lines()；返回 (Markdown 文本, 提醒列表)。"""
    out, warnings = [HEADER, ""], []
    started = in_body = in_math = False

    def image(match):
        path = f"figures/{match[2]}"
        if not (HERE / path).is_file():
            warnings.append(f"{where}：找不到图片 {path}")
        return match[1] + path + match[3]

    for where, line in lines:
        # 论文标题（% # ...）之前是模板说明。
        started = started or line.startswith("% # ")
        if not started:
            continue
        text = line.strip()
        if text == r"\end{document}":
            break
        in_body = in_body or text == r"\begin{document}"
        if ROOT_HINT.match(text):
            continue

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
                warnings.append(f"{where}：注释里没有中文，已跳过：{text[:40]}")
        else:
            if line.startswith("%") and HAN.search(line):
                warnings.append(f"{where}：% 后面缺少空格，已跳过：{line[:40]}")
            elif OTHER_MATH.match(text):
                warnings.append(f"{where}：只支持 \\[ \\] 公式，已跳过：{text[:40]}")
            out.append("")

    if in_math:
        warnings.append(r"有 \[ 没有对应的 \]")
    for entry in BIB_ENTRY.findall(bib):
        out += ["", entry]

    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n", warnings


def export():
    text, warnings = convert(read_lines(TEX), BIB.read_text(encoding="utf-8"))
    OUT.write_text(text, encoding="utf-8")
    print(f"{time.strftime('%H:%M:%S')} 已导出 {OUT.name}（{text.count(chr(10))} 行）")
    for warning in warnings:
        print("  提醒：" + warning, file=sys.stderr)


def modified():
    """返回 {文件: 修改时间}，文件不存在时为 None。"""
    files = [TEX, BIB]
    if TEX.exists():
        lines = TEX.read_text(encoding="utf-8").split("\n")
        files += [path for path in map(input_path, lines) if path]
    return {p: p.stat().st_mtime_ns if p.exists() else None for p in files}


def watch():
    print("正在监视 template.tex、sections/ 和 ref.bib，按 Ctrl+C 结束。")
    last = None
    while True:
        now = modified()
        if now != last:
            missing = [str(p.relative_to(HERE)) for p, t in now.items() if t is None]
            # 有的编辑器保存时先删后建，文件暂时不在就等它出现。
            if missing:
                print("等待文件出现：" + "、".join(missing), file=sys.stderr)
            else:
                export()
            last = now
        time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description="从 template.tex 和 sections/ 导出中文阅读稿")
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
