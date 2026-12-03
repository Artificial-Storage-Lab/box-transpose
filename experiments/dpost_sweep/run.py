#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "raw_data" / "dpost_sweep"
sys.path.insert(0, str(ROOT / "src"))

ELEM_BYTES = 4
ELEMENTS = 1 << 28
RANKS = range(2, 11)
D_POST_MIN = 1 << 16
SHAPES_PER_RANK = 6
SEED = 0
ALPHA = 0.05


def factorise(n: int) -> list[tuple[int, int]]:
    out, d = [], 2
    while d * d <= n:
        e = 0
        while n % d == 0:
            n //= d
            e += 1
        if e:
            out.append((d, e))
        d += 1
    if n > 1:
        out.append((n, 1))
    return out


def n_compositions(total: int, parts: int) -> int:
    return math.comb(total + parts - 1, parts - 1)


def random_composition(total: int, parts: int, rng: random.Random) -> tuple[int, ...]:
    if parts == 1:
        return (total,)
    bars = sorted(rng.sample(range(total + parts - 1), parts - 1))
    out, prev = [], -1
    for b in bars:
        out.append(b - prev - 1)
        prev = b
    out.append(total + parts - 2 - prev)
    return tuple(out)


def shape_space(n: int, rank: int):
    fac = factorise(n)
    return fac, math.prod(n_compositions(e, rank) for _, e in fac)


def random_shape(fac, rank: int, rng: random.Random) -> tuple[int, ...]:
    dims = [1] * rank
    for prime, exp in fac:
        for j, b in enumerate(random_composition(exp, rank, rng)):
            dims[j] *= prime ** b
    return tuple(dims)


def sample_cases(rank: int, rng: random.Random):
    fac, omega = shape_space(ELEMENTS, rank)
    seen, cases, tried, qualified = set(), [], 0, 0
    while qualified < SHAPES_PER_RANK and tried < 200000:
        tried += 1
        shape = random_shape(fac, rank, rng)
        if 1 in shape or shape in seen:
            continue
        seen.add(shape)
        before = len(cases)
        perms = [(1, 0) + tuple(range(2, rank))]
        if rank >= 3:
            perms.append((2, 0, 1) + tuple(range(3, rank)))
        for perm in perms:
            j = 2 if perm[0] == 1 else 3
            d_post = math.prod(shape[j:]) if j < rank else 1
            if d_post < D_POST_MIN:
                continue
            cases.append({"rank": rank, "shape": list(shape), "perm": list(perm),
                          "d_post": d_post, "shape_space": omega})
        if len(cases) > before:
            qualified += 1
    acceptance = qualified / max(len(seen), 1)
    for c in cases:
        c["shape_acceptance"] = round(acceptance, 4)
        c["stratum"] = "sampled"

    for n in (2, 4, 8):
        if rank < 3:
            break
        e = n.bit_length() - 1
        rest = 28 - 2 * e
        if rest < rank - 2:
            continue
        tail = random_composition(rest, rank - 2, rng)
        if any(b == 0 for b in tail):
            tail = tuple(b + 1 for b in tail)
            over = sum(tail) - rest
            tail = (tail[0] - over,) + tail[1:]
            if tail[0] < 1:
                continue
        shape = (n, n) + tuple(1 << b for b in tail)
        if math.prod(shape) != ELEMENTS or 1 in shape:
            continue
        d_post = math.prod(shape[2:])
        if d_post < D_POST_MIN:
            continue
        cases.append({"rank": rank, "shape": list(shape),
                      "perm": [1, 0] + list(range(2, rank)),
                      "d_post": d_post, "shape_space": omega,
                      "shape_acceptance": round(acceptance, 4),
                      "stratum": f"square{n}"})
    return cases, omega


def run_sub(which: str, shape, perm, timeout=1200) -> dict:
    d = ROOT / "n_dims" / which
    try:
        out = subprocess.run(
            [sys.executable, str(d / "benchmark.py"),
             json.dumps(list(shape)), json.dumps(list(perm))],
            capture_output=True, text=True, timeout=timeout, cwd=str(d))
    except subprocess.TimeoutExpired:
        return {f"{which}_error": "timeout"}
    for line in reversed(out.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    tail = (out.stderr.strip().splitlines() or ["no json"])[-1]
    return {f"{which}_error": tail[:200]}


def load_ittpd():
    d = ROOT / "n_dims" / "ittpd"
    sys.path.insert(0, str(d))
    spec = importlib.util.spec_from_file_location("ittpd_transpose", d / "transpose.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="print the sampled cases and stop, no GPU needed")
    ap.add_argument("--ranks", type=str, default=None, help="e.g. 2,3,4")
    args = ap.parse_args()

    ranks = [int(x) for x in args.ranks.split(",")] if args.ranks else list(RANKS)
    rng = random.Random(SEED)
    all_cases, coverage = [], {}
    for rank in ranks:
        cases, omega = sample_cases(rank, rng)
        all_cases += cases
        coverage[rank] = (len(cases), omega)
        if not cases:
            print(f"rank {rank}: NO CASES -- precondition unsatisfiable "
                  f"(no trailing axis group to fix)")
            continue
        acc = cases[0]["shape_acceptance"]
        print(f"rank {rank}: {len(cases)} cases from a space of {omega:,} shapes "
              f"({100*acc:.0f}% of sampled shapes met D_post >= {D_POST_MIN:,})")

    if args.dry_run:
        print(f"\n{'rank':>4} {'shape':>44} {'perm':>24} {'D_post':>14}")
        for c in all_cases:
            print(f"{c['rank']:>4} {str(c['shape']):>44} {str(c['perm']):>24} {c['d_post']:>14,}")
        return 0

    import torch
    import box_following as bf
    ittpd = load_ittpd()
    DEV = torch.device("cuda")
    gpu = torch.cuda.get_device_name(0)
    print(f"\ndevice: {gpu}   N = {ELEMENTS:,} ({ELEMENTS*ELEM_BYTES/1e9:.2f} GB)\n")

    def timed(fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(DEV)
        base = torch.cuda.memory_allocated(DEV)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); fn(); e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1), torch.cuda.max_memory_allocated(DEV) - base

    rows = []
    for i, c in enumerate(all_cases, 1):
        shape, perm = tuple(c["shape"]), tuple(c["perm"])
        row = dict(c, device=gpu, elements=ELEMENTS)
        print(f"[{i}/{len(all_cases)}] rank {c['rank']} {c['shape']} {c['perm']}", flush=True)
        try:
            a = torch.randn(shape, dtype=torch.float32, device=DEV)
            src = a.permute(*perm)
            expected = src.contiguous()

            src.contiguous()
            ms, aux = timed(lambda: src.contiguous())
            row["contiguous_ms"], row["contiguous_aux_bytes"] = round(ms, 4), aux

            plan = bf.plan_permute(shape, perm)
            prof = bf.profile(plan)
            row["box_steps"] = len(plan.steps)
            row["box_aux_bytes"] = prof.aux_bytes
            row["moved_frac"] = plan.total_bytes_moved / (2 * ELEMENTS * ELEM_BYTES)
            row["box_min_d_post"] = min(s.d_post for s in plan.steps)
            w = a.clone(); bf.apply(w, prof); torch.cuda.synchronize(); del w
            torch.cuda.empty_cache()
            b = a.clone()
            ms, aux = timed(lambda: bf.apply(b, prof))
            row["box_ms"] = round(ms, 4)
            row["box_correct"] = bool(torch.equal(
                b.view(-1).reshape(tuple(shape[p] for p in perm)), expected))
            del b; torch.cuda.empty_cache()

            cap = ALPHA * ELEMENTS * ELEM_BYTES
            try:
                w = a.clone()
                ittpd.transpose_inplace(w, shape, perm, max_aux_bytes=cap)
                torch.cuda.synchronize(); del w; torch.cuda.empty_cache()
                d = a.clone()
                ms, aux = timed(lambda: ittpd.transpose_inplace(
                    d, shape, perm, max_aux_bytes=cap))
                row["ittpd_ms"], row["ittpd_aux_bytes"] = round(ms, 4), aux
                row["ittpd_correct"] = bool(torch.equal(
                    d.view(-1).reshape(tuple(shape[p] for p in perm)), expected))
                del d
            except Exception as exc:
                row["ittpd_error"] = f"{type(exc).__name__}: {exc}"[:200]
            torch.cuda.empty_cache()

            del a, expected, src
            torch.cuda.empty_cache()
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:200]
            torch.cuda.empty_cache()

        for which, pre in (("gustavson", "gv"), ("gomezluna", "gl")):
            res = run_sub(which, shape, perm)
            for k, v in res.items():
                if k.startswith((pre + "_", which + "_")):
                    row[k] = v

        print(f"    cont {row.get('contiguous_ms', float('nan')):>8.2f} | "
              f"box {row.get('box_ms', float('nan')):>8.2f} "
              f"({'ok' if row.get('box_correct') else 'x'}) | "
              f"ittpd {row.get('ittpd_ms', float('nan')):>8.2f} | "
              f"gv {row.get('gv_apply_ms', float('nan')):>8.2f} | "
              f"gl {row.get('gl_apply_ms', float('nan')):>8.2f}", flush=True)
        rows.append(row)

    RAW.mkdir(parents=True, exist_ok=True)
    tag = gpu.lower().replace(" ", "_").replace("/", "_")
    out = RAW / f"results_{tag}.jsonl"
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"\nwrote {len(rows)} rows to {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
