#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _common import (
    EXPERIMENTS, PAPER, RAW, ROOT, SECTIONS, SRC,
    banner, constant, emit, emit_defs, generated, median, number, rows, sci,
    tex_int, word,
)


def fmt_ms(v: float | None) -> str:
    if v is None:
        return "--"
    return f"{v:,.2f}" if v < 1000 else f"{v:,.0f}"


def fmt_x(v: float | None) -> str:
    return "--" if v is None else f"{v:,.1f}x"


def fmt_pct(v: float | None) -> str:
    if v is None:
        return "--"
    if 0 < v < 0.01:
        return "$<$0.01"
    return f"{v:,.2f}" if v < 10 else f"{v:,.0f}"


def notes(lines: list[str], pt: float = 6, lead: float = 6.8) -> list[str]:
    return ["", "\\vspace{1.5pt}",
            "\\parbox{\\linewidth}{\\fontsize{%g}{%g}\\selectfont\\raggedright %s}"
            % (pt, lead, " ".join(lines))]


def emit_table(path: Path, src: str, note: str, body: list[str]) -> None:
    emit(path, banner(src, note) + body)
