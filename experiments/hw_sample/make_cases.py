#!/usr/bin/env python3
from __future__ import annotations

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "raw_data" / "shape_samples" / "shapes.json"
OUT = ROOT / "raw_data" / "hw_sample" / "cases.json"

PER_CLASS = {"none": 13, "short": 13, "medium": 12, "long": 12}
SEED = 0


def main() -> int:
    src = json.loads(SOURCE.read_text())
    rng = random.Random(SEED)
    cases = []
    for cls, k in PER_CLASS.items():
        pool = [c for c in src["cases"] if c["d_post_class"] == cls]
        pick = sorted(rng.sample(pool, k), key=lambda c: c["id"])
        cases += pick
    OUT.write_text(json.dumps({
        "source": str(SOURCE.relative_to(ROOT)), "seed": SEED,
        "per_class": PER_CLASS, "total": len(cases),
        "cases": cases,
    }, indent=1) + "\n")
    print(f"{len(cases)} cases -> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
