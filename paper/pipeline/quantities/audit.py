#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from _q import SECTIONS

ALLOWED = Path(__file__).resolve().parent / "allowed.txt"

OPAQUE = re.compile(
    r"\\(?:label|ref|eqref|cite|citep|citet|input|include|includegraphics|"
    r"bibliography|bibliographystyle|externaldocument|newcommand|renewcommand|"
    r"usepackage|documentclass|hypersetup|pagestyle|color|definecolor)"
    r"\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}")
DIMEN = re.compile(r"-?\d+(?:\.\d+)?\s*(?:pt|em|ex|mm|cm|in|bp|sp|dd|pc|\\baselineskip)\b")
FONTSIZE = re.compile(r"\\fontsize\s*\{[^{}]*\}\s*\{[^{}]*\}")
SPACING = re.compile(
    r"\\(?:v|h)space\*?\s*\{[^{}]*\}|\\setlength\s*\{[^{}]*\}\s*\{[^{}]*\}|"
    r"\\(?:scalebox|resizebox|arraystretch|tabcolsep|extracolsep|addlinespace|"
    r"cmidrule|rule|multicolumn|multirow|fcolorbox|colorbox)\s*(?:\[[^\]]*\])?"
    r"(?:\s*\{[^{}]*\})*")
RELATIVE = re.compile(r"\d*\.?\d+\s*\\(?:line|text|column|page)width")
NAMES: list[str] = ["RTX PRO 6000 Blackwell"]
COMMENT = re.compile(r"(?<!\\)%.*$")
ENUM = re.compile(r"\((?:1?\d)\)")
RANKWORD = re.compile(r"\brank[-~ ]\d\b|\b\d-D\b|\brank-\{?\d", re.I)
MATHIDX = re.compile(r"[_^]\s*\{[^{}]*\}|[_^]\s*\\?\w+|[a-zA-Z}]\s*[-+]\s*\d+")
CLASSPARAM = re.compile(r"\\(?:re|provide)?newcommand\s*\{[^{}]*\}(?:\s*\[[^\]]*\])*")
NUMBER = re.compile(r"(?<![\\A-Za-z0-9._#])\d[\d,]*(?:\.\d+)?")


def strip(line: str) -> str:
    line = COMMENT.sub("", line)
    for name in NAMES:
        line = line.replace(name, " " * len(name))
    for pat in (FONTSIZE, CLASSPARAM, SPACING, OPAQUE, RELATIVE, DIMEN,
                MATHIDX, RANKWORD, ENUM):
        line = pat.sub(lambda m: " " * len(m.group(0)), line)
    return line


def key(path: Path, number: str) -> str:
    return f"{path.relative_to(SECTIONS)}:{number}"


def read_allowed() -> dict[str, str]:
    out: dict[str, str] = {}
    if not ALLOWED.exists():
        return out
    for raw in ALLOWED.read_text().splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        assert "  " in raw or "#" in raw, f"allowed.txt entry has no reason: {raw}"
        why = raw.split("#", 1)[1].strip() if "#" in raw else ""
        assert why, f"allowed.txt entry has no reason: {raw}"
        out[line] = why
    return out


def scan():
    found = []
    for path in sorted(SECTIONS.rglob("*.tex")):
        if "_generated" in path.parts:
            continue
        for n, raw in enumerate(path.read_text().splitlines(), 1):
            text = strip(raw)
            for m in NUMBER.finditer(text):
                found.append((path, n, m.group(0), raw.strip()))
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true",
                    help="print every literal found, declared or not")
    args = ap.parse_args()

    allowed = read_allowed()
    found = scan()
    undeclared = [f for f in found if key(f[0], f[2]) not in allowed]

    if args.list:
        for path, n, num, raw in found:
            k = key(path, num)
            tag = "declared" if k in allowed else "UNDECLARED"
            print(f"[{tag:>10}] {path.relative_to(SECTIONS)}:{n}  {num!r}")
            print(f"             {raw[:110]}")
        print()

    files = len({f[0] for f in found})
    live = {key(p, num) for p, _, num, _ in found}
    stale = sorted(set(allowed) - live)

    if not undeclared and not stale:
        print(f"audit: {len(found)} literal(s) across {files} prose file(s), "
              f"all {len(allowed)} declared in allowed.txt; "
              "every other number in the paper is a macro")
        return

    print(f"audit: {len(undeclared)} undeclared literal(s), "
          f"{len(stale)} stale declaration(s).\n"
          "An undeclared literal is either a quantity that needs a generator "
          "under pipeline/quantities, or a line in allowed.txt saying why it "
          "answers to nothing.\n")
    for path, n, num, raw in undeclared:
        print(f"  {path.relative_to(SECTIONS)}:{n}  {num}")
        print(f"      {raw[:110]}")
    for k in stale:
        print(f"  stale allowed.txt entry, no longer in the prose: {k}")
    sys.exit(1)


if __name__ == "__main__":
    main()
