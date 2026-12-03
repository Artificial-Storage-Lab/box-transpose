#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CASES = ROOT / "raw_data" / "hw_sample" / "cases.json"
RAW = ROOT / "raw_data" / "hw_sample"
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location("bench", ROOT / "experiments" / "shape_samples" / "bench.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


def sh(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def code_fingerprint(d: Path) -> str | None:
    if not d.exists():
        return None
    h = hashlib.sha256()
    for f in sorted(d.rglob("*")):
        if f.suffix in (".py", ".cu", ".cpp", ".cuh") and "_build" not in f.parts and "__pycache__" not in f.parts:
            h.update(str(f.relative_to(d)).encode())
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


def hardware(label: str | None) -> dict:
    import torch
    p = torch.cuda.get_device_properties(0)
    smi_fields = ["name", "driver_version", "memory.total", "clocks.max.sm", "clocks.max.memory",
                  "power.limit", "pcie.link.gen.max", "pcie.link.width.max"]
    smi = sh(["nvidia-smi", "--query-gpu=" + ",".join(smi_fields), "--format=csv,noheader,nounits", "-i", "0"])
    smi_d = dict(zip(smi_fields, [x.strip() for x in smi.split(",")])) if smi else None

    cpu = None
    try:
        m = re.search(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(), re.M)
        cpu = m.group(1).strip() if m else None
    except OSError:
        pass
    ram_gb = None
    try:
        m = re.search(r"^MemTotal:\s*(\d+) kB", Path("/proc/meminfo").read_text(), re.M)
        ram_gb = round(int(m.group(1)) / 2**20, 1) if m else None
    except OSError:
        pass
    os_name = None
    try:
        m = re.search(r'^PRETTY_NAME="?(.+?)"?$', Path("/etc/os-release").read_text(), re.M)
        os_name = m.group(1) if m else None
    except OSError:
        pass
    nvcc = sh(["nvcc", "--version"])
    commit = sh(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"])
    dirty = bool(sh(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"]))
    bundle = ROOT / "BUNDLE_INFO.json"
    if commit is None and bundle.exists():
        info = json.loads(bundle.read_text())
        commit, dirty = info.get("repo_commit"), info.get("repo_dirty", False)

    return {
        "label": label,
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gpu": {
            "name": p.name,
            "compute_capability": f"{p.major}.{p.minor}",
            "memory_gb": round(p.total_memory / 2**30, 2),
            "sm_count": p.multi_processor_count,
            "shared_mem_per_block_optin_kb": getattr(p, "shared_memory_per_block_optin", 0) // 1024,
            "l2_cache_mb": round(getattr(p, "L2_cache_size", 0) / 2**20, 2),
            "nvidia_smi": smi_d,
            "visible_gpus": torch.cuda.device_count(),
        },
        "software": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "nvcc": (re.search(r"release ([\d.]+)", nvcc).group(1) if nvcc and "release" in nvcc else None),
            "python": platform.python_version(),
        },
        "host": {"cpu": cpu, "cpu_threads": os.cpu_count(), "ram_gb": ram_gb,
                 "os": os_name, "kernel": platform.release(), "arch": platform.machine()},
        "code": {"repo_commit": commit, "repo_dirty": dirty,
                 "box_src": code_fingerprint(ROOT / "src"),
                 "n_dims": code_fingerprint(bench.NDIMS),
                 "methods_missing": [m for m in ("ittpd", "gustavson", "gomezluna")
                                     if not (bench.NDIMS / m).exists()]},
    }


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", help="optional tag stored with the run, e.g. lab-a")
    ap.add_argument("--resume", help="run folder name under raw_data/hw_sample/ to continue")
    ap.add_argument("--timeout", type=int, default=3600, help="per competitor process, seconds")
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke test: stop after N cases (the paper skips unfinished runs)")
    args = ap.parse_args()
    bench.SUB_TIMEOUT = args.timeout

    import torch
    if not torch.cuda.is_available():
        print("no CUDA GPU visible to torch; nothing to run"); return 1

    cases = json.loads(CASES.read_text())["cases"]
    if args.resume:
        run_dir = RAW / args.resume
        assert (run_dir / "hardware.json").exists(), f"{run_dir} is not a run folder"
        hw = json.loads((run_dir / "hardware.json").read_text())
        assert hw["gpu"]["name"] == torch.cuda.get_device_name(0), "resuming on a different GPU"
    else:
        hw = hardware(args.label)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        name = "_".join(x for x in (slug(hw["gpu"]["name"]), slug(args.label or ""), stamp) if x)
        run_dir = RAW / name
        run_dir.mkdir(parents=True)
        (run_dir / "hardware.json").write_text(json.dumps(hw, indent=1) + "\n")

    out = run_dir / "results.jsonl"
    done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    todo = [c for c in cases if c["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    g = hw["gpu"]
    print(f"{g['name']}  cc {g['compute_capability']}  {g['memory_gb']} GB  {g['sm_count']} SMs  "
          f"torch {hw['software']['torch']}  CUDA {hw['software']['torch_cuda']}")
    if hw["code"]["methods_missing"]:
        print(f"WARNING: not found under {bench.NDIMS}: {', '.join(hw['code']['methods_missing'])}"
              " -- those methods are recorded as 'not installed'")
    print(f"{len(done)} done, {len(todo)} to run -> {out.relative_to(ROOT)}\n", flush=True)

    m = bench.Measurer()
    t0 = time.time()
    for i, c in enumerate(todo, 1):
        row = m.case(c)
        row["run"] = run_dir.name
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        el = time.time() - t0
        fmt = lambda k: f"{row[k]:9.2f}" if isinstance(row.get(k), (int, float)) else "        -"
        bad = [k.split("_")[0] for k in ("box_correct", "ittpd_correct", "gv_correct", "gl_correct")
               if row.get(k) is False]
        print(f"[{i:>2}/{len(todo)} id {c['id']:>3} {c['d_post_class']:>6}] copy {fmt('contiguous_ms')} "
              f"box {fmt('box_ms')} ittpd {fmt('ittpd_ms')} gv {fmt('gv_apply_ms')} gl {fmt('gl_apply_ms')}"
              f"{'  WRONG: ' + ','.join(bad) if bad else ''}   eta {el / i * (len(todo) - i) / 60:.0f} min",
              flush=True)

    rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    print(f"\ndone: {len(rows)} rows in {run_dir.relative_to(ROOT)}")
    bench.report(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
