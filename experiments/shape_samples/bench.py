#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHAPES = ROOT / "raw_data" / "shape_samples" / "shapes.json"
RAW = ROOT / "raw_data" / "shape_samples"
sys.path.insert(0, str(ROOT / "src"))

ALPHA = 0.05
SUB_TIMEOUT = 600
METHODS = {"contiguous": "contiguous_ms", "box": "box_ms", "ittpd": "ittpd_ms",
           "gustavson": "gv_apply_ms", "gomezluna": "gl_apply_ms"}
CORRECT = {"box": "box_correct", "ittpd": "ittpd_correct",
           "gustavson": "gv_correct", "gomezluna": "gl_correct", "contiguous": None}
CLASSES = ("none", "short", "medium", "long")


NDIMS = Path(os.environ.get("BT_NDIMS", ROOT / "n_dims"))


def run_sub(which: str, shape, perm) -> dict:
    d = NDIMS / which
    if not (d / "benchmark.py").exists():
        return {f"{which}_error": "not installed"}
    try:
        out = subprocess.run(
            [sys.executable, str(d / "benchmark.py"), json.dumps(list(shape)), json.dumps(list(perm))],
            capture_output=True, text=True, timeout=SUB_TIMEOUT, cwd=str(d))
    except subprocess.TimeoutExpired:
        return {f"{which}_error": "timeout"}
    for line in reversed(out.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return {f"{which}_error": (out.stderr.strip().splitlines() or ["no json"])[-1][:200]}


def load_ittpd():
    d = NDIMS / "ittpd"
    if not (d / "transpose.py").exists():
        return None
    sys.path.insert(0, str(d))
    spec = importlib.util.spec_from_file_location("ittpd_transpose", d / "transpose.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def out_path(gpu: str) -> Path:
    return RAW / f"results_{gpu.lower().replace(' ', '_').replace('/', '_')}.jsonl"


class Measurer:

    def __init__(self):
        import torch
        import box_following as bf
        self.torch, self.bf = torch, bf
        self.ittpd = load_ittpd()
        self.dev = torch.device("cuda")
        self.gpu = torch.cuda.get_device_name(0)

    def timed(self, fn):
        torch = self.torch
        torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); fn(); e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1)

    def case(self, c: dict) -> dict:
        torch, bf, ittpd, DEV, timed = self.torch, self.bf, self.ittpd, self.dev, self.timed
        shape, perm = tuple(c["shape"]), tuple(c["perm"])
        out_shape = tuple(shape[p] for p in perm)
        n = c["N"]
        row = dict(c, device=self.gpu)
        row.pop("shape_space", None)
        try:
            a = torch.randn(shape, dtype=torch.float32, device=DEV)
            src = a.permute(*perm)
            expected = src.contiguous()
            src.contiguous()
            row["contiguous_ms"] = round(timed(lambda: src.contiguous()), 4)
            torch.cuda.empty_cache()

            t0 = time.perf_counter()
            plan = bf.plan_permute(shape, perm, materialize=False)
            row["box_plan_ms"] = round((time.perf_counter() - t0) * 1e3, 3)
            if plan is None:
                row["box_error"] = "no plan within max_steps"
            else:
                row["box_steps"] = len(plan.steps)
                row["box_moved_ratio"] = round(plan.moved_ratio, 4)
                w = a.clone(); bf.apply_leaderless(w, plan); torch.cuda.synchronize(); del w
                torch.cuda.empty_cache()
                b = a.clone()
                row["box_ms"] = round(timed(lambda: bf.apply_leaderless(b, plan)), 4)
                row["box_correct"] = bool(torch.equal(b.view(-1).reshape(out_shape), expected))
                del b; torch.cuda.empty_cache()

            if ittpd is None:
                row["ittpd_error"] = "not installed"
            else:
                cap = ALPHA * n * 4
                try:
                    w = a.clone(); ittpd.transpose_inplace(w, shape, perm, max_aux_bytes=cap)
                    torch.cuda.synchronize(); del w; torch.cuda.empty_cache()
                    d = a.clone()
                    row["ittpd_ms"] = round(timed(lambda: ittpd.transpose_inplace(
                        d, shape, perm, max_aux_bytes=cap)), 4)
                    row["ittpd_correct"] = bool(torch.equal(d.view(-1).reshape(out_shape), expected))
                    del d
                except Exception as exc:
                    row["ittpd_error"] = f"{type(exc).__name__}: {exc}"[:200]
            del a, expected, src
            torch.cuda.empty_cache()
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:200]
            torch.cuda.empty_cache()

        for which, pre in (("gustavson", "gv"), ("gomezluna", "gl")):
            for k, v in run_sub(which, shape, perm).items():
                if k.startswith((pre + "_", which + "_")) and k not in (f"{pre}_sweep",):
                    row[k] = v

        row["status"] = "error" if "error" in row else "ok"
        return row


def bench(args) -> int:
    m = Measurer()
    gpu = m.gpu
    out = out_path(gpu)

    cases = json.loads(SHAPES.read_text())["cases"]
    if args.ids:
        want = {int(x) for x in args.ids.split(",")}
        cases = [c for c in cases if c["id"] in want]
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()}
    todo = [c for c in cases if c["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"device: {gpu}   {len(done)} done, {len(todo)} to run -> {out.relative_to(ROOT)}", flush=True)

    RAW.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    for i, c in enumerate(todo, 1):
        row = m.case(c)
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        el = time.time() - t_start
        print(f"[{i}/{len(todo)} id {c['id']} {c['d_post_class']:>6} r{c['rank']}] "
              f"cont {row.get('contiguous_ms', float('nan')):8.2f} | "
              f"box {row.get('box_ms', float('nan')):8.2f} ({row.get('box_steps', '-')}st) | "
              f"ittpd {row.get('ittpd_ms', float('nan')):8.2f} | "
              f"gv {row.get('gv_apply_ms', float('nan')):8.2f} | "
              f"gl {row.get('gl_apply_ms', float('nan')):8.2f}   "
              f"eta {el / i * (len(todo) - i) / 60:.0f} min", flush=True)
    return 0


PREFIX = {"gustavson": "gv", "gomezluna": "gl"}


def redo(args) -> int:
    global SUB_TIMEOUT
    SUB_TIMEOUT = args.timeout
    methods = args.redo.split(",")
    paths = sorted(RAW.glob("results_*.jsonl"))
    if len(paths) != 1:
        print(f"expected one results file, found {len(paths)}"); return 1
    path = paths[0]
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    want = {int(x) for x in args.ids.split(",")} if args.ids else None

    def selected(r, m):
        if want is not None:
            return r["id"] in want
        if args.redo_filter == "all":
            return True
        return r["rank"] >= 8 or r.get(f"{m}_error") == "timeout"

    jobs = [(i, m) for i, r in enumerate(rows) for m in methods if selected(r, m)]
    print(f"{len(jobs)} (case, method) reruns, timeout {SUB_TIMEOUT}s -> {path.relative_to(ROOT)}", flush=True)
    t_start = time.time()
    for j, (i, m) in enumerate(jobs, 1):
        r = rows[i]
        pre = PREFIX[m]
        for k in [k for k in r if k.startswith((pre + "_", m + "_"))]:
            del r[k]
        for k, v in run_sub(m, r["shape"], r["perm"]).items():
            if k.startswith((pre + "_", m + "_")) and k != f"{pre}_sweep":
                r[k] = v
        r[f"{pre}_rerun"] = args.tag
        el = time.time() - t_start
        print(f"[{j}/{len(jobs)} id {r['id']} {m}] {r.get(METHODS[m], r.get(m + '_error'))} "
              f"correct={r.get(CORRECT[m])}   eta {el / j * (len(jobs) - j) / 60:.0f} min", flush=True)
        if j % 20 == 0 or j == len(jobs):
            tmp = path.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(x) + "\n" for x in rows))
            tmp.replace(path)
    return 0


def valid_ms(row, m):
    ms = row.get(METHODS[m])
    if not isinstance(ms, (int, float)) or ms <= 0:
        return None
    ck = CORRECT[m]
    if ck and row.get(ck) is not True:
        return None
    return ms


def report(path: Path) -> int:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    print(f"{len(rows)} rows from {path.relative_to(ROOT)}\n")
    by = defaultdict(list)
    for r in rows:
        by[r["d_post_class"]].append(r)
    hdr = f"{'class':>7} {'n':>4} | " + " ".join(f"{m:>10}" for m in METHODS) + " | box>cont  box best in-place  med box/cont"
    print("wins (fastest correct method per case)")
    print(hdr)
    for cls in CLASSES + ("ALL",):
        rs = rows if cls == "ALL" else by[cls]
        wins, beat_cont, best_inplace, ratios = Counter(), 0, 0, []
        for r in rs:
            t = {m: valid_ms(r, m) for m in METHODS}
            t = {m: v for m, v in t.items() if v is not None}
            if not t:
                wins["(none)"] += 1
                continue
            wins[min(t, key=t.get)] += 1
            if "box" in t and "contiguous" in t:
                ratios.append(t["box"] / t["contiguous"])
                beat_cont += t["box"] < t["contiguous"]
            ip = {m: v for m, v in t.items() if m != "contiguous"}
            if ip and min(ip, key=ip.get) == "box":
                best_inplace += 1
        ratios.sort()
        med = ratios[len(ratios) // 2] if ratios else float("nan")
        print(f"{cls:>7} {len(rs):>4} | " + " ".join(f"{wins[m]:>10}" for m in METHODS)
              + f" | {beat_cont:>8} {best_inplace:>16} {med:>13.3f}")
    print("\nfailures (missing, error, or incorrect)")
    for m in METHODS:
        bad = sum(valid_ms(r, m) is None for r in rows)
        print(f"  {m:>10}: {bad}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", type=str, default="")
    ap.add_argument("--report", nargs="?", const="auto", default=None)
    ap.add_argument("--redo", type=str, default="", help="gustavson,gomezluna: re-measure in place")
    ap.add_argument("--redo-filter", choices=("all", "gustavson-fix"), default="all")
    ap.add_argument("--timeout", type=int, default=SUB_TIMEOUT)
    ap.add_argument("--tag", type=str, default="fix-2026-11-30")
    args = ap.parse_args()
    if args.redo:
        return redo(args)
    if args.report:
        if args.report == "auto":
            cands = sorted(RAW.glob("results_*.jsonl"))
            if not cands:
                print("no results yet"); return 1
            return report(cands[0])
        return report(Path(args.report))
    return bench(args)


if __name__ == "__main__":
    raise SystemExit(main())
