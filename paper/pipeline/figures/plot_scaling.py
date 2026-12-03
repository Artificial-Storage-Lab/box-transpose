#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _common import RAW, generated
from _diagram import BODY, SMALL, emit_figure, label, line, panel

SRC = "figures/plot_scaling.py"
NOTE = "Regenerate after any change to raw_data/scaling/."
RUN = RAW / "scaling" / "results_nvidia_rtx_pro_6000_blackwell_workstation_edition.jsonl"
BASELINE, OURS = "fink", "fred"


class Axes:

    def __init__(self, x0, y0, w, h, xlim, ylim, logx):
        self.x0, self.y0, self.w, self.h, self.logx = x0, y0, w, h, logx
        self.xlim = tuple(math.log10(v) for v in xlim) if logx else xlim
        self.ylim = tuple(math.log10(v) for v in ylim)

    def px(self, v):
        v = math.log10(v) if self.logx else v
        return self.x0 + self.w * (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0])

    def py(self, v):
        return self.y0 + self.h * (math.log10(v) - self.ylim[0]) / (self.ylim[1] - self.ylim[0])

    def frame(self, xticks, yticks, xfmt, yfmt, xtitle, ytitle):
        out = []
        for v in yticks:
            out += line(self.x0, self.py(v), self.x0 + self.w, self.py(v), lw=0.35, color="fgrey!45")
            out += label(self.x0 - 2.5, self.py(v), yfmt(v), font=SMALL, anchor="east")
        for v in xticks:
            out += label(self.px(v), self.y0 - 2.5, xfmt(v), font=SMALL, anchor="north")
        out += line(self.x0, self.y0, self.x0 + self.w, self.y0, lw=0.6, color="fink")
        out += line(self.x0, self.y0, self.x0, self.y0 + self.h, lw=0.6, color="fink")
        out += label(self.x0 + self.w / 2, self.y0 - 13.5, xtitle, font=SMALL, anchor="north")
        out += [f"\\node[rotate=90,anchor=south,font={SMALL},text=fink] at "
                f"({self.x0 - 21:.2f},{self.y0 + self.h / 2:.2f}) {{{ytitle}}};"]
        return out

    def series(self, points, color, dashed=False, filled=True):
        pts = [(self.px(x), self.py(y)) for x, y in points]
        dash = ",dash pattern=on 2.4pt off 1.6pt" if dashed else ""
        out = [f"\\draw[{color},line width=1.0pt{dash},line join=round] "
               + " -- ".join(f"({x:.2f},{y:.2f})" for x, y in pts) + ";"]
        for x, y in pts:
            fill = color if filled else "white"
            out.append(f"\\draw[{color},fill={fill},line width=0.7pt] ({x:.2f},{y:.2f}) circle (1.7pt);")
        return out


def pow10(v):
    e = round(math.log10(v))
    return f"$10^{{{e}}}$"


def ms(v):
    return f"{v:g}"


def main() -> None:
    data = [json.loads(l) for l in RUN.read_text().splitlines() if l.strip()]
    assert all(r.get("box_correct") is True for r in data), "a scaling run gave a wrong answer"

    def pick(sweep):
        return sorted((r for r in data if r["sweep"] == sweep), key=lambda r: (r["rank"], r["N"]))

    W, H = 504.0, 150.0
    pad, sep = 5.0, 5.0
    pw = (W - 2 * pad - 2 * sep) / 3
    ph = H - 2 * pad - 14.0
    py0 = pad + 14.0
    titles = [f"(a) Growing $N$, rank {pick('size')[0]['rank']}",
              f"(b) Growing rank, $N \\approx {pick('rank')[0]['N'] / 1e6:.0f}$M",
              "(c) One-time planning, same tensors as (b)"]
    size, rank = pick("size"), pick("rank")
    repeats = size[0]["repeats"]
    assert all(r["repeats"] == repeats for r in data), "one repeat count is stated for every point"
    notes = [f"{len(size)} shapes, $N$ from {size[0]['N']:,} to {size[-1]['N'] / 1e9:.2f}B",
             f"{len(rank)} shapes, $N = {rank[0]['N']:,}$".replace(",", "{,}"),
             f"{len(rank)} shapes, planning timed once each"]
    body = []
    axes = []
    for n, (title, note) in enumerate(zip(titles, notes)):
        px = pad + n * (pw + sep)
        body += panel(px, py0, pw, ph, title)
        body += label(px + 4.5, py0 + ph - 14.5, note, font=SMALL, anchor="north west", color="fgrey!80!black")
        axes.append((px + 34.0, py0 + 25.0, pw - 42.0, ph - 52.0))

    a = Axes(*axes[0], xlim=(10**2, 10**10), ylim=(0.003, 1000), logx=True)
    body += a.frame([10**k for k in (2, 4, 6, 8, 10)], [0.01, 1, 100], pow10, ms,
                    "elements $N$", f"time, median of {repeats} runs (ms)")
    body += a.series([(r["N"], r["box_ms"]) for r in pick("size")], OURS)
    body += a.series([(r["N"], r["contiguous_ms"]) for r in pick("size")], BASELINE)

    b = Axes(*axes[1], xlim=(2.7, 6.3), ylim=(0.8, 60), logx=False)
    ranks = [r["rank"] for r in pick("rank")]
    body += b.frame(ranks, [1, 10], str, ms, "tensor rank", f"time, median of {repeats} runs (ms)")
    body += b.series([(r["rank"], r["box_ms"]) for r in pick("rank")], OURS)
    body += b.series([(r["rank"], r["contiguous_ms"]) for r in pick("rank")], BASELINE)

    c = Axes(*axes[2], xlim=(2.7, 6.3), ylim=(0.01, 300), logx=False)
    body += c.frame(ranks, [0.01, 1, 100], str, ms, "tensor rank", "planning time, one run (ms)")
    body += c.series([(r["rank"], r["box_plan_ms"]) for r in pick("rank")], OURS)

    ky, kx = 7.5, 175.0
    body += line(kx, ky, kx + 16, ky, lw=1.0, color=OURS)
    body += [f"\\draw[{OURS},fill={OURS}] ({kx + 8:.2f},{ky:.2f}) circle (1.7pt);"]
    body += label(kx + 19, ky, "Box (ours)", font=SMALL, anchor="west")
    kx += 75.0
    body += line(kx, ky, kx + 16, ky, lw=1.0, color=BASELINE)
    body += [f"\\draw[{BASELINE},fill={BASELINE}] ({kx + 8:.2f},{ky:.2f}) circle (1.7pt);"]
    body += label(kx + 19, ky, "PyTorch \\texttt{.contiguous()}", font=SMALL, anchor="west")

    emit_figure(generated("evaluation") / "scaling-fig.tex", SRC, NOTE, body, W, H)


if __name__ == "__main__":
    main()
