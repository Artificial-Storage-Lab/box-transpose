#!/usr/bin/env python3
from __future__ import annotations

import json

from _table import (RAW, emit_defs, emit_table, fmt_ms, generated, median,
                    notes, rows, tex_int, word)

SRC = "tables/gen_table_shapes.py"
NOTE = "Regenerate after any change to raw_data/shape_samples/."
RESULTS = "shape_samples/results_nvidia_geforce_rtx_2070"

CLASSES = ("none", "short", "medium", "long")
CLASS_LABEL = {"none": "None", "short": "Short", "medium": "Medium", "long": "Long"}
METHODS = [
    ("copy", "\\texttt{.contiguous()}", "contiguous_ms", None),
    ("box", "Box (ours)", "box_ms", "box_correct"),
    ("ittpd", "ITTPD", "ittpd_ms", "ittpd_correct"),
    ("gv", "Gustavson", "gv_apply_ms", "gv_correct"),
    ("gl", "Gomez-Luna", "gl_apply_ms", "gl_correct"),
]
INPLACE = [m for m in METHODS if m[0] != "copy"]
NAME = {k: label for k, label, _, _ in METHODS}

EXPECT_BEST_INPLACE = {"none": "ittpd", "short": "ittpd", "medium": "box", "long": "box"}


def mean(xs: list[float]) -> float:
    assert xs, "mean of nothing"
    return sum(xs) / len(xs)


def range_tex(lo: int, hi: int | None) -> str:
    if hi is None:
        return f"$\\ge$\\,{tex_int(lo)}"
    if lo == hi:
        return f"${tex_int(lo)}$"
    return f"{tex_int(lo)}--{tex_int(hi)}"


def main() -> None:
    spec = json.loads((RAW / "shape_samples" / "shapes.json").read_text())
    data = rows(RESULTS)
    assert len(data) == spec["total"], f"{len(data)} rows for {spec['total']} cases"

    stats = {}
    for cls in CLASSES:
        rs = [r for r in data if r["d_post_class"] == cls]
        assert len(rs) == spec["classes"][cls]["count"], cls
        stats[cls] = {}
        for key, _, ms, ok in METHODS:
            bad = [r["id"] for r in rs
                   if not isinstance(r.get(ms), (int, float)) or (ok and r.get(ok) is not True)]
            assert not bad, f"{key} has no correct result for {cls} cases {bad[:5]}"
            v = [r[ms] for r in rs]
            stats[cls][key] = {"mean": mean(v), "median": median(v), "max": max(v)}
        best = min(INPLACE, key=lambda m: stats[cls][m[0]]["mean"])[0]
        assert best == EXPECT_BEST_INPLACE[cls], \
            f"{cls}: lowest in-place mean is now {best}, the prose says {EXPECT_BEST_INPLACE[cls]}"
        stats[cls]["best"] = best

    def cell(cls, key):
        s = stats[cls][key]
        txt = f"{fmt_ms(s['mean'])} ({fmt_ms(s['median'])})"
        return f"\\textbf{{{txt}}}" if key == stats[cls]["best"] else txt

    body_rows = []
    for cls in CLASSES:
        c = spec["classes"][cls]
        body_rows.append(" & ".join(
            [CLASS_LABEL[cls], range_tex(c["d_post_lo"], c["d_post_hi"]), tex_int(c["count"])]
            + [cell(cls, k) for k, *_ in METHODS]) + " \\\\")

    body = [
        "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}llrrrrrr@{}}",
        "\\toprule",
        " & & & \\multicolumn{5}{c}{Mean ms (median ms)} \\\\",
        "\\cmidrule(lr){4-8}",
        "Class & $D_{post}$ & Cases & "
        + " & ".join(label for _, label, _, _ in METHODS) + " \\\\",
        "\\midrule",
        *body_rows,
        "\\bottomrule",
        "\\end{tabular*}",
        *notes([
            "\\textbf{Bold} is the lowest mean among the in-place methods. "
            "\\texttt{.contiguous()} is the PyTorch baseline, which is not in "
            "place and is shown as the baseline.",
            "Every method gave the right answer on every case. Each method is "
            "timed once with CUDA events after one warmup run. Our method runs "
            "on the leader kernel, which needs no cycle table.",
            "Classes hold equal numbers of cases by design, so they are "
            "reported separately and never pooled.",
        ]),
    ]
    out = generated("evaluation")
    emit_table(out / "shapes-table.tex", SRC, NOTE, body)

    med, lng = stats["medium"], stats["long"]

    def runner_up(cls):
        return min((m for m in INPLACE if m[0] != "box"), key=lambda m: stats[cls][m[0]]["mean"])[0]

    med_next, lng_next = runner_up("medium"), runner_up("long")
    med_tail = max((m for m in INPLACE if m[0] != "box"), key=lambda m: med[m[0]]["max"])[0]
    assert med["box"]["max"] < med[med_tail]["max"]
    assert med["gv"]["median"] < med["box"]["median"], \
        "medium: box now has the lower median; update the prose that concedes it"

    emit_defs(out / "shapes-table.defs.tex", SRC, NOTE, {
        "shapeCases": tex_int(spec["total"]),
        "shapePerClass": tex_int(spec["classes"]["none"]["count"]),
        "shapeClasses": word(len(CLASSES)),
        "shapeSizes": word(len(spec["sizes"])),
        "shapeRankLo": str(min(spec["ranks"])),
        "shapeRankHi": str(max(spec["ranks"])),
        "shapeMedLo": tex_int(spec["classes"]["medium"]["d_post_lo"]),
        "shapeLongLo": tex_int(spec["classes"]["long"]["d_post_lo"]),
        "shapeMedBoxMean": fmt_ms(med["box"]["mean"]),
        "shapeMedNextName": NAME[med_next],
        "shapeMedNextMean": fmt_ms(med[med_next]["mean"]),
        "shapeMedX": f"{med[med_next]['mean'] / med['box']['mean']:.1f}",
        "shapeLongBoxMean": fmt_ms(lng["box"]["mean"]),
        "shapeLongNextName": NAME[lng_next],
        "shapeLongNextMean": fmt_ms(lng[lng_next]["mean"]),
        "shapeLongX": f"{lng[lng_next]['mean'] / lng['box']['mean']:.1f}",
        "shapeMedBoxMax": f"{med['box']['max']:,.0f}",
        "shapeMedTailName": NAME[med_tail],
        "shapeMedTailMax": tex_int(round(med[med_tail]["max"])),
        "shapeMedBoxMedian": fmt_ms(med["box"]["median"]),
        "shapeMedGvMedian": fmt_ms(med["gv"]["median"]),
    })


if __name__ == "__main__":
    main()
