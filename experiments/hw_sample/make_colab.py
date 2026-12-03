#!/usr/bin/env python3
from __future__ import annotations

import base64
import io
import json
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "colab.ipynb"

FILES = [
    "pyproject.toml",
    "experiments/shape_samples/bench.py",
    "experiments/hw_sample/run.py",
    "experiments/hw_sample/run.sh",
    "raw_data/hw_sample/cases.json",
]
TREES = [("src", (".py", ".cu", ".cpp", ".cuh")),
         ("n_dims", (".py", ".cu", ".cpp", ".cuh"))]


def git(*args: str) -> str | None:
    out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else None


def bundle() -> tuple[str, int]:
    paths = [ROOT / f for f in FILES]
    for tree, exts in TREES:
        d = ROOT / tree
        assert d.exists(), f"{tree}/ not found -- the notebook cannot run without it"
        paths += [f for f in sorted(d.rglob("*"))
                  if f.is_file() and f.suffix in exts
                  and "_build" not in f.parts and "__pycache__" not in f.parts]
    info = json.dumps({"repo_commit": git("rev-parse", "--short", "HEAD"),
                       "repo_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
                       "bundled_by": "experiments/hw_sample/make_colab.py"}).encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in paths:
            tar.add(p, arcname=str(p.relative_to(ROOT)))
        ti = tarfile.TarInfo("BUNDLE_INFO.json"); ti.size = len(info)
        tar.addfile(ti, io.BytesIO(info))
    return base64.b64encode(buf.getvalue()).decode(), len(paths)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def main() -> int:
    b64, n_files = bundle()
    chunks = [b64[i:i + 4000] for i in range(0, len(b64), 4000)]

    cells = [
        code("""
import base64, io, json, os, subprocess, sys, sysconfig, tarfile, threading, time, traceback
from pathlib import Path
import pandas as pd
ERR = None
B = "".join([
""" + "".join(f'    "{c}",\n' for c in chunks) + """])
try:
    W = Path("/content/box-transpose")
    tarfile.open(fileobj=io.BytesIO(base64.b64decode(B)), mode="r:gz").extractall(W, filter="data")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ninja"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(W)], check=True)
    os.environ["PATH"] = os.pathsep.join(["/usr/local/cuda/bin", sysconfig.get_path("scripts"), os.environ["PATH"]])
    from torch.utils.cpp_extension import verify_ninja_availability
    verify_ninja_availability()
    print("ninja", subprocess.run(["ninja", "--version"], capture_output=True, text=True).stdout.strip())
except Exception:
    ERR = traceback.format_exc(); print(ERR)
"""),
        code("""
if ERR is None:
    try:
        R = W / "raw_data/hw_sample"
        before = {p.name for p in R.iterdir() if p.is_dir()}
        p = subprocess.Popen(["bash", "experiments/hw_sample/run.sh", "--label", "colab"], cwd=W,
                             env=dict(os.environ, PYTHON=sys.executable, PYTHONWARNINGS="ignore"),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            if line.startswith("[") or line.startswith("done") or "Error" in line:
                print(line, end="", flush=True)
        assert p.wait() == 0, f"run.sh exited with {p.returncode}"
        RUN = R / sorted({p.name for p in R.iterdir() if p.is_dir()} - before)[-1]
    except Exception:
        ERR = traceback.format_exc(); print(ERR)
"""),
        code("""
if ERR is None:
    try:
        rows = [json.loads(l) for l in (RUN / "results.jsonl").read_text().splitlines() if l.strip()]
        M = {"Copy": ("contiguous_ms", None), "Box": ("box_ms", "box_correct"), "ITTPD": ("ittpd_ms", "ittpd_correct"),
             "Gustavson": ("gv_apply_ms", "gv_correct"), "Gomez-Luna": ("gl_apply_ms", "gl_correct")}
        t = {}
        for c in ("none", "short", "medium", "long"):
            rs = [r for r in rows if r["d_post_class"] == c]
            t[c] = {}
            for n, (k, ok) in M.items():
                v = pd.Series([r[k] for r in rs if isinstance(r.get(k), (int, float)) and (ok is None or r.get(ok) is True)], dtype=float)
                t[c][n] = f"{v.mean():.2f} ({v.median():.2f}) n={len(v)}"
        print(json.loads((RUN / "hardware.json").read_text())["gpu"]["name"])
        display(pd.DataFrame(t).T)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            tar.add(RUN, arcname=RUN.name)
        print("BT_RUN_ARCHIVE", RUN.name, base64.b64encode(buf.getvalue()).decode())
    except Exception:
        ERR = traceback.format_exc(); print(ERR)
"""),
        code("""
print("FAILED, see above" if ERR else "OK", "| releasing the runtime in 60 s", flush=True)
time.sleep(60)
def _unassign():
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception as e:
        print("unassign failed:", e, flush=True)
th = threading.Thread(target=_unassign, daemon=True); th.start(); th.join(120)
print("runtime still here after unassign; killing the kernel so it idles out", flush=True)
os.kill(os.getpid(), 9)
"""),
    ]
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}},
          "cells": [dict(c, id=f"cell-{i}") for i, c in enumerate(cells)]}
    OUT.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {n_files} files embedded, "
          f"{len(b64) / 1024:.0f} KB of bundle")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
