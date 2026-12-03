#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _common import generated
from _diagram import BODY, SMALL, arrow, box, emit_figure, label, panel

SRC = "figures/plot_box_split.py"
NOTE = "Worked rank-6 example; every extent is a product of SHAPE computed here."

SHAPE = (2, 3, 4, 5, 6, 7)
SPLIT = (1, 2, 4)
PERM = (0, 2, 3, 1, 4, 5)

# fill per box role: the two boxes that trade places carry the colour
FILL = {"pre": "fneutral", "left": "fblue", "right": "fredpale", "post": "fneutral"}


def prod(xs):
    out = 1
    for x in xs:
        out *= x
    return out


def draw_row(body, py, groups, cw, x0, gap, inset):
    """One row of axis cells, grouped into framed boxes. Returns box centres."""
    centres = {}
    x = x0
    for role, axes, name, ext in groups:
        fw = len(axes) * cw + 2 * inset
        body += box(x, py + 17.0, fw, 22.0, fill=FILL[role], lw=0.7, radius=2.0)
        for n, a in enumerate(axes):
            body += box(x + inset + n * cw + 1.0, py + 20.5, cw - 2.0, 15.0,
                        fill="white", text=f"$a_{{{a}}}{{=}}{SHAPE[a]}$", lw=0.5)
        body += label(x + fw / 2, py + 9.5, f"${name}={ext:,}$", font=SMALL)
        centres[role] = x + fw / 2
        x += fw + gap
    return centres


def main() -> None:
    W = 240.0
    pad, ph, between = 5.0, 50.0, 24.0
    H = 2 * pad + 2 * ph + between
    i, j, k = SPLIT
    r = len(SHAPE)

    d_pre, rows = prod(SHAPE[:i]), prod(SHAPE[i:j])
    cols, d_post = prod(SHAPE[j:k]), prod(SHAPE[k:])

    order = list(range(r))
    order = order[:i] + order[j:k] + order[i:j] + order[k:]
    assert tuple(order) == PERM, "SPLIT does not produce PERM"

    gap, inset = 4.0, 2.5
    x0 = pad + 7.0
    usable = W - 2 * x0 - 3 * gap - 4 * 2 * inset
    cw = usable / r

    before = [("pre", list(range(0, i)), "D_{pre}", d_pre),
              ("left", list(range(i, j)), "R", rows),
              ("right", list(range(j, k)), "C", cols),
              ("post", list(range(k, r)), "D_{post}", d_post)]
    after = [before[0], before[2], before[1], before[3]]

    body = []
    top_y = pad + ph + between
    body += panel(pad, top_y, W - 2 * pad, ph, "(a) Before the swap")
    c_before = draw_row(body, top_y - 2.5, before, cw, x0, gap, inset)

    body += panel(pad, pad, W - 2 * pad, ph, "(b) After the swap")
    c_after = draw_row(body, pad - 2.5, after, cw, x0, gap, inset)

    y_from, y_to = top_y - 1.5, pad + ph + 1.5
    body += arrow(c_before["left"], y_from, c_after["left"], y_to, lw=1.1, color="fred")
    body += arrow(c_before["right"], y_from, c_after["right"], y_to, lw=1.1, color="fred")
    body += label(c_after["left"] + 22.0, (y_from + y_to) / 2,
                  f"{d_pre} batched transposes\\\\of a "
                  f"${rows}\\!\\times\\!{cols}$ matrix",
                  font=SMALL, anchor="west", color="fred")

    emit_figure(generated("method") / "boxes-fig.tex", SRC, NOTE, body, W, H)


if __name__ == "__main__":
    main()
