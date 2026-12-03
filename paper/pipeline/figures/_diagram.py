#!/usr/bin/env python3
"""Shared TikZ vocabulary for the method diagrams.

The look follows the ICS'27 Smart Contiguous figures: one thick rounded outer
frame, light-cyan inner panels with a bold "(a) Title" heading, white or blue
cells with crisp black outlines, and red reserved for the one thing a figure
is about. Type is the document's own serif at 7-8pt so it reads at print size
in a single 240pt column.
"""
from __future__ import annotations

INK = "1A1A1A"
PANEL = "DDF5FC"
BLUE = "74B9F2"
BLUEPALE = "C9E6FB"
RED = "D33A3A"
REDPALE = "F8C9CC"
GREY = "9AA4AD"
NEUTRAL = "EEF1F3"

PREAMBLE = [
    f"\\definecolor{{fink}}{{HTML}}{{{INK}}}",
    f"\\definecolor{{fpanel}}{{HTML}}{{{PANEL}}}",
    f"\\definecolor{{fblue}}{{HTML}}{{{BLUE}}}",
    f"\\definecolor{{fbluepale}}{{HTML}}{{{BLUEPALE}}}",
    f"\\definecolor{{fred}}{{HTML}}{{{RED}}}",
    f"\\definecolor{{fredpale}}{{HTML}}{{{REDPALE}}}",
    f"\\definecolor{{fgrey}}{{HTML}}{{{GREY}}}",
    f"\\definecolor{{fneutral}}{{HTML}}{{{NEUTRAL}}}",
]

SMALL = "\\fontsize{6.6}{7.8}\\selectfont"
BODY = "\\fontsize{7.4}{8.8}\\selectfont"
TITLE = "\\fontsize{7.8}{9.2}\\selectfont\\bfseries"


def label(x, y, s, font=BODY, anchor="center", color="fink", fill=None):
    opt = f"anchor={anchor},text={color},align=center,font={font},inner sep=0.8pt"
    if fill:
        opt += f",fill={fill},inner sep=1.4pt,rounded corners=1pt"
    return [f"\\node[{opt}] at ({x:.2f},{y:.2f}) {{{s}}};"]


def box(x, y, w, h, fill="white", text=None, font=BODY, lw=0.6, radius=0.0,
        color="fink", draw="fink"):
    rc = f",rounded corners={radius}pt" if radius else ""
    out = [f"\\draw[fill={fill},draw={draw},line width={lw}pt{rc}] "
           f"({x:.2f},{y:.2f}) rectangle ({x + w:.2f},{y + h:.2f});"]
    if text is not None:
        out += label(x + w / 2, y + h / 2, text, font=font, color=color)
    return out


def panel(x, y, w, h, title):
    """Light-cyan panel with a bold heading in its top-left corner."""
    out = box(x, y, w, h, fill="fpanel", lw=0.6, radius=2.5)
    out += label(x + 4.5, y + h - 3.5, title, font=TITLE, anchor="north west")
    return out


def arrow(x1, y1, x2, y2, lw=0.9, color="fink", bend=None):
    opt = f"-{{Stealth[length=4pt,width=3.4pt]}},line width={lw}pt,draw={color}"
    if bend is None:
        path = f"({x1:.2f},{y1:.2f}) -- ({x2:.2f},{y2:.2f})"
    else:
        side = "left" if bend > 0 else "right"
        path = f"({x1:.2f},{y1:.2f}) to[bend {side}={abs(bend)}] ({x2:.2f},{y2:.2f})"
    return [f"\\draw[{opt}] {path};"]


def line(x1, y1, x2, y2, lw=0.5, color="fgrey"):
    return [f"\\draw[line width={lw}pt,draw={color},line cap=round] "
            f"({x1:.2f},{y1:.2f}) -- ({x2:.2f},{y2:.2f});"]


def emit_figure(path, src, note, body, width, height):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from _common import banner, emit
    emit(path, banner(src, note) + [
        "\\begin{tikzpicture}[x=1pt,y=1pt]",
        *PREAMBLE,
        f"\\useasboundingbox (0,0) rectangle ({width:.1f},{height:.1f});",
        f"\\draw[draw=fink,line width=1.0pt,rounded corners=4pt] "
        f"(0.5,0.5) rectangle ({width - 0.5:.1f},{height - 0.5:.1f});",
        *body,
        "\\end{tikzpicture}",
    ])
