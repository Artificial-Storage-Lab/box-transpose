#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _common import ROOT, generated
from _diagram import BODY, SMALL, arrow, box, emit_figure, label, line, panel

SRC = "figures/plot_search_graph.py"
NOTE = "Weights from src/_plan.py; layout mirrors docs/dijkstra-animation.html."

_spec = importlib.util.spec_from_file_location("_bt_plan_fig", ROOT / "src" / "_plan.py")
_plan = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _plan
_spec.loader.exec_module(_plan)

SHAPE = (2, 3, 4)
TARGET = (2, 1, 0)
NAMES = "ABC"

ORDERINGS = [(0, 1, 2), (1, 0, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0)]
# node centres in pt: start left, target right, two rows of intermediates
POS = [(28, 82), (88, 128), (152, 128), (88, 36), (152, 36), (212, 82)]


def trim(fx, fy, tx, ty, hw, hh, pad):
    dx, dy = tx - fx, ty - fy
    hw, hh = hw + pad, hh + pad
    t = min(hw / abs(dx) if dx else 1e9, hh / abs(dy) if dy else 1e9)
    return tx - dx * t, ty - dy * t


def anim_moved(rows, cols):
    total = rows * cols
    seen = [0] * total
    moved = 0
    for s in range(total):
        if seen[s]:
            continue
        cur, ln = s, 0
        while not seen[cur]:
            seen[cur] = 1
            ln += 1
            cur = (cur % cols) * rows + cur // cols
        if ln > 1:
            moved += ln
    return moved


def main() -> None:
    W, H = 240.0, 170.0
    bw, bh = 44.0, 16.0
    pos = POS
    idx = {o: n for n, o in enumerate(ORDERINGS)}

    cache, edges = {}, {}
    r = len(SHAPE)
    for order in ORDERINGS:
        for i in range(r - 1):
            for j in range(i + 1, r):
                for k in range(j + 1, r + 1):
                    st = _plan.make_step(order, SHAPE, i, j, k, cache, 4)
                    if st is None:
                        continue
                    assert st.bytes_moved == (st.d_pre * anim_moved(st.rows, st.cols)
                                              * st.d_post * 4 * 2), \
                        "the figure's cost model and src/_plan.py disagree"
                    e = (idx[order], idx[st.axes_after])
                    edges[e] = min(edges.get(e, st.bytes_moved), st.bytes_moved)

    plan = _plan.decompose_block_swaps(SHAPE, TARGET, materialize=False)
    route, cur = [], tuple(range(r))
    for st in plan.steps:
        route.append(((idx[cur], idx[st.axes_after]), st.bytes_moved))
        cur = st.axes_after
    on_route = {frozenset(e) for e, _ in route}

    def ends(u, v, pad=1.5):
        ux, uy = pos[u]
        vx, vy = pos[v]
        sx_, sy_ = trim(vx, vy, ux, uy, bw / 2, bh / 2, pad)
        ex_, ey_ = trim(ux, uy, vx, vy, bw / 2, bh / 2, pad)
        return sx_, sy_, ex_, ey_

    body = panel(5.0, 5.0, W - 10.0, H - 10.0,
                 f"Shape $({','.join(str(d) for d in SHAPE)})$, target "
                 f"({',\\,'.join(NAMES[a] for a in TARGET)})")
    for pair in sorted({frozenset(e) for e in edges}, key=sorted):
        if pair in on_route:
            continue
        u, v = sorted(pair)
        body += line(*ends(u, v, pad=0.0), lw=0.55, color="fgrey")

    for (u, v), cost in route:
        sx_, sy_, ex_, ey_ = ends(u, v)
        body += arrow(sx_, sy_, ex_, ey_, lw=1.4, color="fred")
        dx, dy = ex_ - sx_, ey_ - sy_
        n = max((dx * dx + dy * dy) ** 0.5, 1e-6)
        off = 8.0
        body += label(sx_ + dx * 0.5 - dy / n * off, sy_ + dy * 0.5 + dx / n * off,
                      f"{cost:,}\\,B", font=SMALL, color="fred", fill="white")

    start_n, target_n = idx[tuple(range(r))], idx[TARGET]
    for n, order in enumerate(ORDERINGS):
        ends_ = n in (start_n, target_n)
        nm = ",\\,".join(NAMES[a] for a in order)
        body += box(pos[n][0] - bw / 2, pos[n][1] - bh / 2, bw, bh,
                    fill="fblue" if ends_ else "fbluepale",
                    text=f"\\textbf{{({nm})}}" if ends_ else f"({nm})",
                    lw=0.7 if ends_ else 0.55, radius=2.0)
        if ends_:
            body += label(pos[n][0], pos[n][1] + bh / 2 + 2.5,
                          "\\textit{start}" if n == start_n else "\\textit{target}",
                          font=SMALL, anchor="south")

    ky = 12.0
    body += line(18.0, ky, 34.0, ky, lw=0.55, color="fgrey")
    body += label(37.0, ky, "legal swap", font=SMALL, anchor="west")
    body += arrow(92.0, ky, 108.0, ky, lw=1.4, color="fred")
    body += label(111.0, ky,
                  f"cheapest route, {plan.total_bytes_moved:,}\\,B in total",
                  font=SMALL, anchor="west")

    emit_figure(generated("method") / "graph-fig.tex", SRC, NOTE, body, W, H)


if __name__ == "__main__":
    main()
