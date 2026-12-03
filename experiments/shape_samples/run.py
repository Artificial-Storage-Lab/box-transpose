#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "raw_data" / "shape_samples" / "shapes.json"

_spec = importlib.util.spec_from_file_location("dpost_sweep", ROOT / "dpost_sweep" / "run.py")
eq1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eq1)

SIZES = {
    "2^24": 1 << 24,
    "2^26": 1 << 26,
    "2^28": 1 << 28,
    "2^12*3^4*5^2*7": 2**12 * 3**4 * 5**2 * 7,
    "2^18*3^3*5^2": 2**18 * 3**3 * 5**2,
}
RANKS = range(2, 11)
CLASSES = {
    "none":   (1, 1),
    "short":  (2, 1023),
    "medium": (1024, 65535),
    "long":   (65536, None),
}
TOTAL = 1000
PER_CLASS = TOTAL // len(CLASSES)
MAX_TRIES = 1_000_000
SEED = 0


def dpost_class(d_post: int) -> str:
    for name, (lo, hi) in CLASSES.items():
        if d_post >= lo and (hi is None or d_post <= hi):
            return name
    raise ValueError(d_post)


def trailing_fixed(perm: tuple[int, ...]) -> int:
    k = 0
    for i in range(len(perm) - 1, -1, -1):
        if perm[i] != i:
            break
        k += 1
    return k


def random_perm(rank: int, rng: random.Random) -> tuple[int, ...]:
    ident = tuple(range(rank))
    while True:
        p = list(ident)
        rng.shuffle(p)
        if tuple(p) != ident:
            return tuple(p)


def leading_perm(rank: int, rng: random.Random) -> tuple[int, ...]:
    j = rng.randint(2, rank - 1)
    while True:
        head = list(range(j))
        rng.shuffle(head)
        if head[-1] != j - 1:
            return tuple(head) + tuple(range(j, rank))


def main() -> int:
    rng = random.Random(SEED)
    factored = {label: {r: eq1.shape_space(n, r) for r in RANKS} for label, n in SIZES.items()}
    filled = {name: [] for name in CLASSES}
    seen, tries = set(), 0

    while any(len(v) < PER_CLASS for v in filled.values()) and tries < MAX_TRIES:
        tries += 1
        label = rng.choice(list(SIZES))
        rank = rng.choice(list(RANKS))
        fac, omega = factored[label][rank]
        shape = eq1.random_shape(fac, rank, rng)
        if 1 in shape:
            continue
        perm = random_perm(rank, rng) if rank == 2 or rng.random() < 0.5 else leading_perm(rank, rng)
        if (label, shape, perm) in seen:
            continue
        k = trailing_fixed(perm)
        d_post = math.prod(shape[rank - k:])
        cls = dpost_class(d_post)
        if len(filled[cls]) >= PER_CLASS:
            continue
        seen.add((label, shape, perm))
        filled[cls].append({
            "N_label": label, "N": SIZES[label], "rank": rank,
            "shape": list(shape), "perm": list(perm),
            "d_post": d_post, "d_post_class": cls,
            "shape_space": omega,
        })

    cases = [c for name in CLASSES for c in filled[name]]
    for i, c in enumerate(cases):
        c["id"] = i

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "seed": SEED,
        "total": len(cases),
        "classes": {name: {"d_post_lo": lo, "d_post_hi": hi, "count": len(filled[name])}
                    for name, (lo, hi) in CLASSES.items()},
        "sizes": SIZES,
        "ranks": list(RANKS),
        "cases": cases,
    }, indent=1) + "\n")

    print(f"{len(cases)} cases -> {OUT.relative_to(ROOT.parent)}")
    for name in CLASSES:
        print(f"  {name:>6}: {len(filled[name])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
