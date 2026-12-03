#!/usr/bin/env python3
from __future__ import annotations

import json

from _table import (RAW, ROOT, emit_defs, emit_table, fmt_ms, generated,
                    median, notes, tex_int, word)

SRC = "tables/gen_table_hw.py"
NOTE = "Regenerate after adding a run folder to raw_data/hw_sample/."
CASES = RAW / "hw_sample" / "cases.json"

CLASSES = ("none", "short", "medium", "long")
CLASS_LABEL = {"none": "None", "short": "Short", "medium": "Medium", "long": "Long"}
METHODS = [
    ("copy", "Copy", "contiguous_ms", None),
    ("box", "Box (ours)", "box_ms", "box_correct"),
    ("ittpd", "ITTPD", "ittpd_ms", "ittpd_correct"),
    ("gv", "Gustavson", "gv_apply_ms", "gv_correct"),
    ("gl", "Gomez-Luna", "gl_apply_ms", "gl_correct"),
]
INPLACE = [m[0] for m in METHODS if m[0] != "copy"]

EXPECT_BEST_INPLACE: dict[str, str] = {"medium": "box", "long": "box"}
NEWEST_CC = 12.0


def mean(xs):
    return sum(xs) / len(xs)


def load_runs(total: int) -> list[tuple[dict, list[dict]]]:
    runs = []
    for d in sorted((RAW / "hw_sample").glob("*/")):
        hw_f, res_f = d / "hardware.json", d / "results.jsonl"
        if not (hw_f.exists() and res_f.exists()):
            continue
        rows = [json.loads(l) for l in res_f.read_text().splitlines() if l.strip()]
        if len({r["id"] for r in rows}) < total:
            print(f"skip {d.name}: {len(rows)}/{total} cases, not finished")
            continue
        runs.append((json.loads(hw_f.read_text()), rows))
    assert runs, "no finished run under raw_data/hw_sample/"
    return runs


def class_stats(rows: list[dict]) -> dict:
    out = {}
    for cls in CLASSES:
        rs = [r for r in rows if r["d_post_class"] == cls]
        out[cls] = {"n": len(rs)}
        for key, _, ms, ok in METHODS:
            v = [r[ms] for r in rs
                 if r.get("status") == "ok" and isinstance(r.get(ms), (int, float))
                 and (ok is None or r.get(ok) is True)]
            out[cls][key] = ({"mean": mean(v), "median": median(v), "max": max(v), "n": len(v)} if v else None)
        have = [k for k in INPLACE if out[cls][k]]
        out[cls]["best"] = min(have, key=lambda k: out[cls][k]["mean"]) if have else None
        out[cls]["best_median"] = min(have, key=lambda k: out[cls][k]["median"]) if have else None
        out[cls]["best_max"] = min(have, key=lambda k: out[cls][k]["max"]) if have else None
    return out


def gpu_line(hw: dict) -> str:
    g, s = hw["gpu"], hw["software"]
    name = g["name"].replace("NVIDIA ", "")
    if hw.get("label"):
        name += f" ({hw['label']})"
    return (f"\\textbf{{{name}}}: {g['memory_gb']:.0f}\\,GB, {g['sm_count']} SMs, "
            f"compute {g['compute_capability']}, CUDA {s['torch_cuda']}")


def main() -> None:
    spec = json.loads(CASES.read_text())
    runs = load_runs(spec["total"])
    ncol = 2 + len(METHODS)

    body = [
        "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lr" + "r" * len(METHODS) + "@{}}",
        "\\toprule",
        " & & \\multicolumn{%d}{c}{Mean ms (median ms)} \\\\" % len(METHODS),
        "\\cmidrule(lr){3-%d}" % ncol,
        "$D_{post}$ class & Cases & " + " & ".join(m[1] for m in METHODS) + " \\\\",
    ]
    any_partial = False
    per_run = []
    for hw, rows in runs:
        st = class_stats(rows)
        per_run.append((hw, st))
        body += ["\\midrule", f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{{gpu_line(hw)}}} \\\\"]
        for cls in CLASSES:
            cells = []
            for key, *_ in METHODS:
                s = st[cls][key]
                if s is None:
                    cells.append("--")
                    continue
                txt = f"{fmt_ms(s['mean'])} ({fmt_ms(s['median'])})"
                if s["n"] < st[cls]["n"]:
                    txt += "$^*$"
                    any_partial = True
                cells.append(f"\\textbf{{{txt}}}" if key == st[cls]["best"] else txt)
            body.append(" & ".join([CLASS_LABEL[cls], tex_int(st[cls]["n"])] + cells) + " \\\\")
        newest = float(hw["gpu"]["compute_capability"]) >= NEWEST_CC
        for cls, want in EXPECT_BEST_INPLACE.items():
            assert st[cls]["best"] == want, \
                f"{hw['gpu']['name']}: lowest in-place mean in {cls} is {st[cls]['best']}, the prose says {want}"
            assert st[cls]["best_max"] == want, \
                f"{hw['gpu']['name']}: lowest in-place worst case in {cls} is {st[cls]['best_max']}, the prose says {want}"
        assert st["medium"]["best_median"] != "box", \
            f"{hw['gpu']['name']}: our median is lowest in medium, the prose says it never is"
        assert (st["long"]["best_median"] == "box") != newest, \
            f"{hw['gpu']['name']}: lowest long median is {st['long']['best_median']}, the prose says ours only on older GPUs"
        if newest:
            assert st["long"]["best_median"] == "ittpd", \
                f"{hw['gpu']['name']}: lowest long median is {st['long']['best_median']}, the prose says ITTPD"

    body += ["\\bottomrule", "\\end{tabular*}"]
    body += notes([
        "\\textbf{Bold} is the lowest mean among the in-place methods. "
        "\\textbf{Copy} is PyTorch \\texttt{.contiguous()}, shown as the baseline.",
        "The same cases on every GPU, measured by the same code as "
        "Table~\\ref{tab:shapes}. A wrong answer never counts."
        + (" $^*$Averaged over the cases this method finished correctly." if any_partial else ""),
    ])
    out = generated("evaluation")
    emit_table(out / "hw-table.tex", SRC, NOTE, body)

    n_gpus = len({hw["gpu"]["name"] for hw, _ in runs})
    emit_defs(out / "hw-table.defs.tex", SRC, NOTE, {
        "hwCases": tex_int(spec["total"]),
        "hwGPUs": word(n_gpus) if n_gpus <= 10 else tex_int(n_gpus),
        "hwGPUsPhrase": (f"{word(n_gpus)} GPU" if n_gpus == 1 else
                         f"{word(n_gpus) if n_gpus <= 10 else tex_int(n_gpus)} GPUs"),
        "hwRuns": word(len(runs)) if len(runs) <= 10 else tex_int(len(runs)),
        "hwNone": tex_int(spec["per_class"]["none"]),
        "hwShort": tex_int(spec["per_class"]["short"]),
        "hwMedium": tex_int(spec["per_class"]["medium"]),
        "hwLong": tex_int(spec["per_class"]["long"]),
    })


if __name__ == "__main__":
    main()
