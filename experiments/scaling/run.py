#!/usr/bin/env python3
from __future__ import annotations

import json
import statistics
import sys
import time
from math import prod
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "raw_data" / "scaling"
sys.path.insert(0, str(ROOT))

import box_following as bf

REPEATS = 5
PROJECTED_LIMIT_S = 120.0

SIZE_PRIMES = (11, 13, 17, 19, 23, 29)
SIZE_START = (2, 3, 5, 7)
TRAILING = 96577
RANK_SHAPES = {
    3: (66, 35, TRAILING),
    4: (6, 35, 11, TRAILING),
    5: (6, 5, 7, 11, TRAILING),
    6: (2, 3, 5, 7, 11, TRAILING),
}
RANK_N = 223_092_870


def size_shapes():
    shape = list(SIZE_START)
    shapes = [tuple(shape)]
    for p in SIZE_PRIMES:
        shape[-1] *= p
        shapes.append(tuple(shape))
    return shapes


def keep_last(rank):
    return tuple(reversed(range(rank - 1))) + (rank - 1,)


def timed_ms(fn, repeats):
    out = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); fn(); e1.record()
        torch.cuda.synchronize()
        out.append(e0.elapsed_time(e1))
    return statistics.median(out)


def measure(shape, perm, skip_box):
    n = prod(shape)
    row = {"shape": list(shape), "perm": list(perm), "N": n, "rank": len(shape),
           "last_dim": shape[-1], "device": torch.cuda.get_device_name(0)}
    a = torch.randn(shape, dtype=torch.float32, device="cuda")
    src = a.permute(*perm)
    expected = src.contiguous()
    row["contiguous_ms"] = round(timed_ms(src.contiguous, REPEATS), 5)
    torch.cuda.empty_cache()

    t0 = time.perf_counter()
    plan = bf.plan_permute(shape, perm, materialize=False)
    row["box_plan_ms"] = round((time.perf_counter() - t0) * 1e3, 4)
    row["box_steps"] = None if plan is None else len(plan.steps)
    row["box_moved_ratio"] = None if plan is None else round(plan.moved_ratio, 4)
    if plan is None:
        row["box_status"] = "no plan"
    elif skip_box:
        row["box_status"] = f"skipped: projected over {PROJECTED_LIMIT_S:.0f} s"
    else:
        bf.apply_leaderless(a, plan)
        torch.cuda.synchronize()
        row["box_correct"] = bool(torch.equal(a.view(-1), expected.view(-1)))
        row["box_ms"] = round(timed_ms(lambda: bf.apply_leaderless(a, plan), REPEATS), 5)
        row["box_status"] = "ok"
    del a, src, expected
    torch.cuda.empty_cache()
    return row


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0)
    out = RAW / f"results_{gpu.lower().replace(' ', '_')}.jsonl"
    rows = []
    last_box = {}
    measure((8, 4, 4, 1024), (0, 2, 1, 3), False)
    sweeps = [("size", s) for s in size_shapes()] + [("rank", RANK_SHAPES[r]) for r in sorted(RANK_SHAPES)]
    assert all(sweep == "size" or prod(shape) == RANK_N for sweep, shape in sweeps)
    for sweep, shape in sweeps:
        perm = keep_last(len(shape))
        key = sweep
        skip = False
        if key in last_box:
            prev_n, prev_ms = last_box[key]
            skip = prev_ms / 1e3 * prod(shape) / prev_n > PROJECTED_LIMIT_S
        row = measure(shape, perm, skip) | {"sweep": sweep, "repeats": REPEATS}
        if row.get("box_ms") is not None:
            last_box[key] = (row["N"], row["box_ms"])
        rows.append(row)
        print(f"{sweep:>4} r={row['rank']} N={row['N']:>13,} last={row['last_dim']:>11,} "
              f"contig {row['contiguous_ms']:>10.4f} ms  box {row.get('box_ms', float('nan')):>10.4f} ms  "
              f"plan {row['box_plan_ms']:>7.3f} ms  swaps {row['box_steps']}  {row['box_status']}", flush=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
