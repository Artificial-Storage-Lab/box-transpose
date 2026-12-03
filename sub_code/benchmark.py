from __future__ import annotations

import importlib.util
import json
import statistics
import subprocess
import sys
from math import prod
from pathlib import Path

import torch

import box

ROOT = Path(__file__).resolve().parent
COMPETITORS = ROOT / "competitors"
ITTPD_BUDGET = 0.05
METHODS = {
    ".contiguous()": ("contiguous_ms", None),
    "Box (ours)": ("box_ms", "box_correct"),
    "ITTPD": ("ittpd_ms", "ittpd_correct"),
    "Gustavson": ("gv_apply_ms", "gv_correct"),
    "Gómez-Luna": ("gl_apply_ms", "gl_correct"),
}
CLASSES = ("none", "short", "medium", "long")


def load_ittpd():
    folder = COMPETITORS / "ittpd"
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location("ittpd_transpose", folder / "transpose.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ittpd = load_ittpd()


def timed_ms(run) -> float:
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    run()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)


def run_competitor(name, prefix, shape, perm) -> dict:
    folder = COMPETITORS / name
    finished = subprocess.run([sys.executable, str(folder / "benchmark.py"), json.dumps(list(shape)),
                               json.dumps(list(perm))], capture_output=True, text=True, cwd=folder, timeout=600)
    for line in reversed(finished.stdout.splitlines()):
        if line.strip().startswith("{"):
            return {key: value for key, value in json.loads(line).items() if key.startswith(prefix)}
    return {f"{prefix}error": (finished.stderr.strip().splitlines() or ["no output"])[-1]}


def measure(shape, perm) -> dict:
    shape, perm = list(shape), list(perm)
    out_shape = [shape[axis] for axis in perm]
    original = torch.randn(shape, dtype=torch.float32, device="cuda")
    permuted = original.permute(*perm)
    expected = permuted.contiguous()
    result = {"shape": shape, "perm": perm, "contiguous_ms": round(timed_ms(permuted.contiguous), 4)}

    plan = box.plan_permute(shape, perm)
    warmup = original.clone()
    box.apply_plan(warmup, plan)
    del warmup
    working = original.clone()
    result["box_ms"] = round(timed_ms(lambda: box.apply_plan(working, plan)), 4)
    result["box_correct"] = torch.equal(working.view(-1).reshape(out_shape), expected)
    result["box_swaps"] = len(plan.swaps)
    result["box_moved_ratio"] = round(plan.moved_ratio, 4)
    del working

    budget = ITTPD_BUDGET * prod(shape) * 4
    warmup = original.clone()
    ittpd.transpose_inplace(warmup, shape, perm, max_aux_bytes=budget)
    del warmup
    working = original.clone()
    result["ittpd_ms"] = round(timed_ms(lambda: ittpd.transpose_inplace(working, shape, perm,
                                                                         max_aux_bytes=budget)), 4)
    result["ittpd_correct"] = torch.equal(working.view(-1).reshape(out_shape), expected)
    del working, original, permuted, expected
    torch.cuda.empty_cache()

    result |= run_competitor("gustavson", "gv_", shape, perm)
    result |= run_competitor("gomezluna", "gl_", shape, perm)
    return result


def main() -> None:
    cases = json.loads((ROOT / "cases.json").read_text())
    gpu = torch.cuda.get_device_name(0)
    output = ROOT / f"results_{gpu.lower().replace(' ', '_')}.jsonl"
    rows = []
    with output.open("w") as sink:
        for number, case in enumerate(cases, 1):
            row = case | measure(case["shape"], case["perm"])
            rows.append(row)
            sink.write(json.dumps(row) + "\n")
            print(f"[{number:2}/{len(cases)}] {case['d_post_class']:>6}  " +
                  "  ".join(f"{name} {row.get(key, float('nan')):9.2f}" for name, (key, _) in METHODS.items()),
                  flush=True)
    print(f"\n{gpu}: mean ms (median ms), correct results only\n")
    print(f"{'class':>7} " + "".join(f"{name:>21}" for name in METHODS))
    for d_post_class in CLASSES:
        cells = []
        for time_key, correct_key in METHODS.values():
            times = [row[time_key] for row in rows if row["d_post_class"] == d_post_class
                     and isinstance(row.get(time_key), (int, float))
                     and (correct_key is None or row.get(correct_key) is True)]
            cells.append(f"{statistics.mean(times):.2f} ({statistics.median(times):.2f})" if times else "-")
        print(f"{d_post_class:>7} " + "".join(f"{cell:>21}" for cell in cells))
    print(f"\nrows written to {output.name}")


if __name__ == "__main__":
    main()
