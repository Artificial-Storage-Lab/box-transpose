#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import json
import sys

from _q import ROOT, emit_defs, generated, median, rows, tex_int, word

SRC = "quantities/gen_results_defs.py"
NOTE = "Regenerate after any change to raw_data/dpost_sweep/ or raw_data/hard_perms/."

_spec = importlib.util.spec_from_file_location("_bt_plan", ROOT / "src" / "_plan.py")
_plan = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _plan
_spec.loader.exec_module(_plan)

GATE_MAX_SIDE = 4
GATE_MIN_DPOST = 1024


def gated(r: dict) -> bool:
    plan = _plan.plan_permute(tuple(r["shape"]), tuple(r["perm"]), materialize=False)
    if plan is None or len(plan.steps) != 1:
        return False
    s = plan.steps[0]
    return s.rows == s.cols and s.rows <= GATE_MAX_SIDE and s.d_post >= GATE_MIN_DPOST


def main() -> None:
    sweep = [r for r in rows("dpost_sweep/results_nvidia_geforce_rtx_2070")
             if r.get("box_correct")]
    hard = rows("hard_perms/results_nvidia_geforce_rtx_2070")

    timed = lambda r, k: isinstance(r.get(k), (int, float))
    for run in sorted((ROOT / "raw_data").rglob("*.jsonl")):
        for r in (json.loads(l) for l in run.read_text().splitlines() if l.strip()):
            if timed(r, "box_ms") and timed(r, "contiguous_ms") and r["box_ms"] < r["contiguous_ms"]:
                assert r.get("box_steps") == 1, \
                    f"{run.name} id {r.get('id')}: beat the copy with {r.get('box_steps')} swaps, " \
                    "the discussion says only single swaps do"

    from math import gcd, prod

    def single_swap(shape, perm):
        r = len(perm)
        for i in range(r - 1):
            for j in range(i + 1, r):
                for k in range(j + 1, r + 1):
                    axes = list(range(r))
                    if axes[:i] + axes[j:k] + axes[i:j] + axes[k:] == list(perm):
                        return prod(shape[i:j]), prod(shape[j:k]), prod(shape[k:])
        return None

    def small_block(r):
        s = single_swap(r["shape"], r["perm"])
        return s is not None and max(s[0], s[1]) <= GATE_MAX_SIDE and s[2] >= GATE_MIN_DPOST

    all_wins, low_fixed = 0, []
    for run in sorted((ROOT / "raw_data").rglob("*.jsonl")):
        for r in (json.loads(l) for l in run.read_text().splitlines() if l.strip()):
            if timed(r, "box_ms") and timed(r, "contiguous_ms") and r["box_ms"] < r["contiguous_ms"]:
                all_wins += 1
                R, C, d = single_swap(r["shape"], r["perm"])
                if (gcd(R - 1, C - 1) + 1) / (R * C) < 0.05:
                    low_fixed.append((r["contiguous_ms"] / r["box_ms"], d, r["contiguous_ms"]))
    for speedup, d_post, contiguous_ms in low_fixed:
        assert speedup < 1.01 or d_post <= 4 or contiguous_ms < 0.1, \
            "the discussion explains every win with almost no fixed cells as a tie, a tiny trailing run, or a tiny time"

    wide = [r for r in sweep if small_block(r)]
    assert all(r["box_ms"] < r["contiguous_ms"] for r in wide), \
        "the prose says widening the rule still wins every main-experiment case"
    sampled = [r for r in rows("shape_samples/results_nvidia_geforce_rtx_2070")
               if timed(r, "box_ms") and r.get("box_correct") is True and small_block(r)]
    sampled_wins = [r for r in sampled if r["box_ms"] < r["contiguous_ms"]]
    worst_loss = max(r["box_ms"] / r["contiguous_ms"] for r in sampled if r not in sampled_wins)

    elements = {r["elements"] for r in sweep}
    assert len(elements) == 1, "the sweep no longer holds tensor size constant"
    n = elements.pop()
    ranks = sorted({r["rank"] for r in sweep})

    def med(key, src=sweep):
        return median([r[key] for r in src if r.get(key) is not None])

    def wins(key, src=sweep, mine="box_ms"):
        both = [r for r in src if r.get(key) is not None and r.get(mine) is not None]
        return sum(1 for r in both if r[mine] < r[key]), len(both)

    w_ittpd = wins("ittpd_ms")
    w_gl = wins("gl_apply_ms")
    w_gv = wins("gv_apply_ms")

    g = [r for r in sweep if gated(r)]
    g_win = [r for r in g if r["box_ms"] < r["contiguous_ms"]]
    speedups = sorted(r["contiguous_ms"] / r["box_ms"] for r in g)

    def min_dpost(r):
        plan = _plan.plan_permute(tuple(r["shape"]), tuple(r["perm"]), materialize=False)
        return min(s.d_post for s in plan.steps) if plan else 0

    def best_inplace(r):
        c = {k: r.get(v) for k, v in
             (("box", "box_ms"), ("ittpd", "ittpd_ms"),
              ("gv", "gv_apply_ms"), ("gl", "gl_apply_ms"))}
        c = {k: v for k, v in c.items() if v}
        return min(c, key=c.get) if c else None

    big = [r for r in hard if min_dpost(r) >= GATE_MIN_DPOST]
    small = [r for r in hard if min_dpost(r) < GATE_MIN_DPOST]
    big_win = [r for r in big if best_inplace(r) == "box"]
    small_win = [r for r in small if best_inplace(r) == "box"]
    small_box = [r["box_ms"] for r in small if r.get("box_ms")]
    small_cont = [r["contiguous_ms"] for r in small if r.get("contiguous_ms")]

    import re
    sweep_script = (ROOT / "experiments" / "dpost_sweep" / "run.py").read_text()
    shapes_per_rank = int(re.search(r"^SHAPES_PER_RANK = (\d+)", sweep_script, re.M).group(1))
    min_dpost = 1 << int(re.search(r"^D_POST_MIN = 1 << (\d+)", sweep_script, re.M).group(1))
    assert all(r["d_post"] >= min_dpost for r in sweep), "a main-sweep case is below the stated trailing run"
    square = [r for r in sweep if r.get("stratum", "").startswith("square")]
    sides = sorted({r["shape"][0] for r in square})
    assert all(r["shape"][0] == r["shape"][1] for r in square)
    per_rank = {k: sum(1 for r in sweep if r["rank"] == k) for k in ranks}

    emit_defs(generated("evaluation") / "results.defs.tex", SRC, NOTE, {
        "resCases": tex_int(len(sweep)),
        "resShapesPerRank": word(shapes_per_rank),
        "resMinDpost": tex_int(min_dpost),
        "resSquareSides": ", ".join(f"${s}\\!\\times\\!{s}$" for s in sides[:-1]) + f" and ${sides[-1]}\\!\\times\\!{sides[-1]}$",
        "resSampledCases": tex_int(len(sweep) - len(square)),
        "resSquareCases": tex_int(len(square)),
        "resPerRankLo": tex_int(min(per_rank.values())),
        "resPerRankHi": tex_int(max(per_rank.values())),
        "resRankLo": str(min(ranks)),
        "resRankHi": str(max(ranks)),
        "resElements": tex_int(n),
        "resTensorMB": tex_int(n * 4 // (1024 * 1024)),
        "resDevice": sweep[0]["device"],
        "resBoxMs": f"{med('box_ms'):.2f}",
        "resContMs": f"{med('contiguous_ms'):.2f}",
        "resIttpdMs": f"{med('ittpd_ms'):.2f}",
        "resGlMs": f"{med('gl_apply_ms'):.2f}",
        "resGvMs": f"{med('gv_apply_ms'):.2f}",
        "resBoxAux": tex_int(int(med("box_aux_bytes"))),
        "resGvAuxMB": f"{med('gv_aux_bytes') / (1024 * 1024):.0f}",
        "resWinIttpd": tex_int(w_ittpd[0]), "resWinIttpdOf": tex_int(w_ittpd[1]),
        "resWinGl": tex_int(w_gl[0]), "resWinGlOf": tex_int(w_gl[1]),
        "resWinGv": tex_int(w_gv[0]), "resWinGvOf": tex_int(w_gv[1]),
        "gateCases": tex_int(len(g)),
        "gateWins": tex_int(len(g_win)),
        "gateShare": f"{100 * len(g) / len(sweep):.0f}",
        "gateMedianX": f"{median(speedups):.2f}",
        "gateBestX": f"{max(speedups):.2f}",
        "gateMinDpost": tex_int(GATE_MIN_DPOST),
        "gateMaxSide": str(GATE_MAX_SIDE),
        "gateWideCases": tex_int(len(wide)),
        "gateSampledCases": tex_int(len(sampled)),
        "gateSampledWins": tex_int(len(sampled_wins)),
        "gateSampledLossPct": f"{(worst_loss - 1) * 100:.0f}",
        "winsAll": tex_int(all_wins),
        "winsLowFixed": tex_int(len(low_fixed)),
        "hardCases": tex_int(len(hard)),
        "hardBigCases": tex_int(len(big)), "hardBigWins": tex_int(len(big_win)),
        "hardSmallCases": tex_int(len(small)), "hardSmallWins": tex_int(len(small_win)),
        "hardSmallBoxLo": f"{min(small_box):.0f}", "hardSmallBoxHi": f"{max(small_box):.0f}",
        "hardSmallContLo": f"{min(small_cont):.0f}", "hardSmallContHi": f"{max(small_cont):.0f}",
        "hardSmallSlowdown": f"{median(small_box) / median(small_cont):.0f}",
    })


if __name__ == "__main__":
    main()
