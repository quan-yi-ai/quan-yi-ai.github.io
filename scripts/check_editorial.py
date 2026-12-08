#!/usr/bin/env python3
"""Check changed blog posts. Editorial warnings require human review."""
import re
import sys
from pathlib import Path

KNOWN_TAGS = {
    "inference", "hardware-communication", "operators", "agentic",
    "training", "model-architecture", "robotic",
}
PRIVATE = re.compile(
    r'(?:library-file:|sandbox:/|https://chatgpt\.com/(?:space/|dots(?:\?|/))'
    r'|https://[\w.-]+\.feishu\.cn/(?:wiki|docx|docs)/'
    r'|[?&](?:X-Amz-Signature|X-Goog-Signature|access_token)=)', re.I,
)
LINK = re.compile(r'(?:\[[^]]+\]\(|href=["\x27])https?://', re.I)
GUIDE = re.compile(r'(?:视频|原片|PDF)[^。\n]{0,16}(?:第\s*\d+\s*(?:集|分|秒|页)|\d{1,2}:\d{2})')
FENCE = re.compile(r'^\s*(\x60{3,}|~{3,})')
SOURCES = re.compile(r'^#{2,6}\s*(?:[一二三四五六七八九十\d]+[、.]\s*)?(?:参考资料|参考来源|延伸阅读|References)(?:\s|$)', re.I)

def prose_lines(text):
    marker = None
    for line in text.splitlines():
        f = FENCE.match(line)
        if f:
            tok = f.group(1)
            if marker is None:
                marker = tok
            elif tok[0] == marker[0] and len(tok) >= len(marker):
                marker = None
            continue
        if marker is None:
            yield line

def check(path):
    if not path.is_file():
        return [], []
    text = path.read_text(encoding="utf-8")
    errors, warnings = [], []
    if PRIVATE.search(text):
        errors.append("含私有引用或疑似带凭证链接；只在可公开的来源确认后再发布")
    if path.name not in {"index.md", "tags.md"}:
        fm = re.match(r'\A---\r?\n(.*?)\r?\n---(?:\r?\n|$)', text, re.S)
        if not fm:
            warnings.append("未发现文章 frontmatter，确认标题和标签")
        else:
            m = re.search(r'^tags:\s*\[(.*?)\]\s*$', fm.group(1), re.M)
            if m:
                tags = [s.strip().strip("\"'") for s in m.group(1).split(",") if s.strip()]
                unknown = set(tags) - KNOWN_TAGS
                if unknown:
                    errors.append("未知标签：" + ", ".join(sorted(unknown)))
                if not tags:
                    warnings.append("文章未分类")
            else:
                warnings.append("未发现行内 tags；若使用其他 YAML 写法，核对实际站点分类")
        lines = []
        end = False
        for line in prose_lines(text[fm.end():] if fm else text):
            if SOURCES.match(line):
                end = True
            if not end:
                lines.append(line)
        prose = "\n".join(lines)
        for n, para in enumerate(re.split(r'\n\s*\n', prose), 1):
            if len(LINK.findall(para)) > 2:
                warnings.append(f"正文第 {n} 段外链超过 2 个，检查是否可移入文末")
        if GUIDE.search(prose):
            warnings.append("可能有视频集数、时间点或 PDF 页码式导读，确认正文可以独立理解")
    return errors, warnings

def main(paths):
    status = 0
    for path in paths:
        p = Path(path)
        if p.suffix.lower() != ".md":
            continue
        errors, warnings = check(p)
        for msg in errors:
            print(f"ERROR {p}: {msg}", file=sys.stderr)
        for msg in warnings:
            print(f"WARN  {p}: {msg}", file=sys.stderr)
        status |= bool(errors)
    return status

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.exit("用法：python scripts/check_editorial.py docs/posts/<文章>.md [...]")
    sys.exit(main(sys.argv[1:]))
