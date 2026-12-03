#!/usr/bin/env python3
from __future__ import annotations

from _table import (emit_defs, emit_table, fmt_ms, generated, median, notes,
                    rows, tex_int)

SRC = "tables/gen_table_methods.py"
NOTE = "Regenerate after any change to raw_data/dpost_sweep/."

METHODS = [
    ("PyTorch \\texttt{.contiguous()}", "contiguous_ms", "contiguous_aux_bytes", False),
    ("Box transpose (ours)",            "box_ms",        "box_aux_bytes",        None),
    ("ITTPD~\\cite{cheng2025ittpd}",    "ittpd_ms",      "ittpd_aux_planned",    True),
    ("Gomez-Luna~\\cite{gomezluna2016inplace}", "gl_apply_ms", "gl_aux_bytes",   True),
    ("Gustavson~\\cite{gustavson2012cycleleader}", "gv_apply_ms", "gv_aux_bytes", True),
]


def fmt_bytes(b: float) -> str:
    if b == 0:
        return "0"
    if b < 1024:
        return f"{b:,.0f}\\,B"
    if b < 1024 ** 2:
        return f"{b / 1024:,.1f}\\,KB"
    return f"{b / 1024 ** 2:,.0f}\\,MB"


def main() -> None:
    r = [x for x in rows("dpost_sweep/results_nvidia_geforce_rtx_2070")
         if x.get("box_correct")]

    body_rows = []
    for label, ms_key, aux_key, compare in METHODS:
        times = [x[ms_key] for x in r if x.get(ms_key) is not None]
        auxes = [x[aux_key] for x in r if x.get(aux_key) is not None]
        if compare is None:
            head = "--"
        else:
            both = [x for x in r if x.get(ms_key) is not None]
            head = f"{sum(1 for x in both if x['box_ms'] < x[ms_key])}/{len(both)}"
        emph = "\\textbf{%s}" if compare is None else "%s"
        body_rows.append(" & ".join([
            label,
            emph % fmt_ms(median(times)),
            emph % fmt_bytes(median(auxes)),
            emph % fmt_bytes(max(auxes)),
            head,
        ]) + " \\\\")

    body = [
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Method & \\makecell[r]{Median\\\\time (ms)} & \\makecell[r]{Median extra\\\\memory} & \\makecell[r]{Peak extra\\\\memory} & \\makecell[r]{Box faster\\\\on} \\\\",
        "\\midrule",
        *body_rows,
        "\\bottomrule",
        "\\end{tabular}",
        *notes([
            "\\textbf{Median time} is the median running time over all cases. "
            "\\textbf{Extra memory} is the memory a method needs beyond the "
            "tensor itself: the median over all cases, and the largest single "
            "case (peak). Our method runs on every case.",
            "\\textbf{Box faster on} counts the cases where our method is "
            "faster than that method. Against \\texttt{.contiguous()} the "
            "count is low because every case is included; "
            "Section~\\ref{sec:gate} separates the cases where we win.",
            "ITTPD's memory figure comes from its own planner, not from "
            "watching the allocator. On these shapes every block fits in fast "
            "on-chip memory, so it never asks for anything global.",
        ]),
    ]
    emit_table(generated("evaluation") / "methods-table.tex", SRC, NOTE, body)

    box = median([x["box_ms"] for x in r])
    emit_defs(generated("evaluation") / "methods-table.defs.tex", SRC, NOTE, {
        "methTabCases": tex_int(len(r)),
        "methTabIttpdX": f"{median([x['ittpd_ms'] for x in r if x.get('ittpd_ms')]) / box:.1f}",
        "methTabGvX": f"{median([x['gv_apply_ms'] for x in r if x.get('gv_apply_ms')]) / box:.1f}",
        "methTabGlX": f"{median([x['gl_apply_ms'] for x in r if x.get('gl_apply_ms')]) / box:.1f}",
    })


if __name__ == "__main__":
    main()
