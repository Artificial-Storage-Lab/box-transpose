#!/usr/bin/env python3
from __future__ import annotations

from _q import emit_defs, generated, rows, tex_int, word

SRC = "quantities/gen_scaling_defs.py"
NOTE = "Regenerate after any change to raw_data/scaling/."
RUN = "scaling/results_nvidia_rtx_pro_6000_blackwell_workstation_edition"
LARGE_N = 10**8


def ratio(r):
    return r["box_ms"] / r["contiguous_ms"]


def main() -> None:
    data = rows(RUN)
    assert all(r.get("box_correct") is True for r in data), "a scaling run gave a wrong answer"
    repeats = {r["repeats"] for r in data}
    assert len(repeats) == 1, "the prose states one repeat count for every point"

    def pick(sweep):
        return sorted((r for r in data if r["sweep"] == sweep), key=lambda r: (r["rank"], r["N"]))

    size, rank = pick("size"), pick("rank")
    big = [ratio(r) for r in size if r["N"] >= LARGE_N]
    assert max(big) / min(big) < 1.2, "the prose says the ratio is flat at large N"
    plan_size = [r["box_plan_ms"] for r in size]
    assert max(plan_size) < 1, "the prose says planning stays under a millisecond at every size"
    assert max(plan_size) / min(plan_size) < 2, "the prose says planning time does not grow with N"
    plan_rank = [r["box_plan_ms"] for r in rank]
    assert plan_rank == sorted(plan_rank), "the prose says planning time grows with rank"
    steps = [later / earlier for earlier, later in zip(plan_rank, plan_rank[1:])]
    assert all(5 < step < 20 for step in steps), "the prose says about an order of magnitude per added axis"
    assert all(r["last_dim"] % 2 == 1 for r in data), "the prose says every trailing run is odd"

    emit_defs(generated("evaluation") / "scaling.defs.tex", SRC, NOTE, {
        "scDevice": data[0]["device"],
        "scRepeats": word(repeats.pop()),
        "scSizePoints": word(len(size)),
        "scRankPoints": word(len(rank)),
        "scSizeLo": tex_int(size[0]["N"]),
        "scSizeHiB": f"{size[-1]['N'] / 1e9:.2f}",
        "scSizeRank": str(size[0]["rank"]),
        "scRankN": tex_int(rank[0]["N"]),
        "scRankLo": str(rank[0]["rank"]),
        "scRankHi": str(rank[-1]["rank"]),
        "scTrailing": tex_int(rank[0]["last_dim"]),
        "scBigLo": f"{min(big):.1f}",
        "scBigHi": f"{max(big):.1f}",
        "scPlanSizeMin": f"{min(plan_size):.2f}",
        "scPlanSizeMax": f"{max(plan_size):.2f}",
        "scPlanRankLo": f"{min(plan_rank):.2f}",
        "scPlanRankHi": f"{max(plan_rank):.0f}",
        "scRankLoX": f"{min(map(ratio, rank)):.0f}",
        "scRankHiX": f"{max(map(ratio, rank)):.0f}",
        "scSwapsLo": str(min(r["box_steps"] for r in rank)),
        "scSwapsHi": str(max(r["box_steps"] for r in rank)),
    })


if __name__ == "__main__":
    main()
