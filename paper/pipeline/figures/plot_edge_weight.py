#!/usr/bin/env python3
from __future__ import annotations

import sys
from math import gcd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _common import generated
from _diagram import BODY, SMALL, box, emit_figure, label, panel

SRC = "figures/plot_edge_weight.py"
NOTE = "Fixed-cell counts recomputed from gcd(rows-1, cols-1)+1; matches src/_plan.py."

PAIR = [(2, 2), (4, 4)]


def nxt(p, rows, cols):
    return (p % cols) * rows + p // cols


def main() -> None:
    W, H = 240.0, 112.0
    pad, sep = 5.0, 4.0
    pw = (W - 2 * pad - sep) / 2
    ph = H - 2 * pad
    grid_top = pad + ph - 16.0
    grid_h = 60.0
    body = []

    for n, (rows, cols) in enumerate(PAIR):
        px = pad + n * (pw + sep)
        body += panel(px, pad, pw, ph,
                      f"({'ab'[n]}) ${rows}\\!\\times\\!{cols}$ block")

        cs = grid_h / max(rows, cols)
        gw, gh = cols * cs, rows * cs
        gx = px + (pw - gw) / 2
        gy = grid_top - (grid_h + gh) / 2

        fixed = 0
        for rr in range(rows):
            for cc in range(cols):
                p = rr * cols + cc
                stays = nxt(p, rows, cols) == p
                fixed += stays
                body += box(gx + cc * cs, gy + (rows - 1 - rr) * cs, cs, cs,
                            fill="fblue" if stays else "white",
                            text=f"\\textbf{{{p}}}" if stays else f"{p}",
                            lw=0.55)

        assert fixed == gcd(rows - 1, cols - 1) + 1, \
            f"{rows}x{cols}: drew {fixed} fixed cells, formula says " \
            f"{gcd(rows - 1, cols - 1) + 1}"

        moved = 1 - fixed / (rows * cols)
        body += label(px + pw / 2, pad + 19.0,
                      f"$\\gcd({rows - 1},{cols - 1})+1 = {fixed}$ cells stay",
                      font=SMALL)
        body += label(px + pw / 2, pad + 8.0,
                      f"$\\mathit{{moved}} = 1-\\tfrac{{{fixed}}}{{{rows * cols}}}"
                      f" = \\mathbf{{{moved:.2f}}}$", font=BODY)

    emit_figure(generated("method") / "weight-fig.tex", SRC, NOTE, body, W, H)


if __name__ == "__main__":
    main()
