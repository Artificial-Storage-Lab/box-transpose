#!/usr/bin/env python3
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
ROOT = PAPER.parent
SECTIONS = PAPER / "sections"

OK, FAIL = "  ok  ", " FAIL "
results: list[bool] = []


def report(name: str, passed: bool, detail: str = "") -> None:
    print(f"[{OK if passed else FAIL}] {name}" + (f"  --  {detail}" if detail else ""))
    results.append(passed)


def check_regenerate() -> None:
    with tempfile.TemporaryDirectory() as td:
        scratch = Path(td)
        for name in ("raw_data", "src", "paper"):
            src = ROOT / name
            if src.is_dir():
                shutil.copytree(src, scratch / name)
        pipeline = scratch / "paper" / "pipeline"
        gens = (sorted((pipeline / "quantities").glob("gen_*.py"))
                + sorted((pipeline / "tables").glob("gen_*.py"))
                + sorted((pipeline / "figures").glob("plot_*.py")))
        ok = True
        for g in gens:
            p = subprocess.run([sys.executable, g.name], cwd=g.parent,
                                capture_output=True, text=True)
            if p.returncode != 0:
                ok = False
                report(f"A  {g.name} runs", False, p.stderr.strip().splitlines()[-1])
        diffs = _diffs(SECTIONS, scratch / "paper" / "sections")
        report("A  _generated/ matches what raw_data/ and src/ produce now",
               ok and not diffs, "; ".join(diffs) if diffs else "")


def _diffs(committed: Path, regenerated: Path) -> list[str]:
    out = []
    for path in sorted(committed.glob("*/_generated/*")):
        other = regenerated / path.relative_to(committed)
        if not other.exists() or path.read_text() != other.read_text():
            out.append(str(path.relative_to(committed)))
    return out


def check_audit() -> None:
    p = subprocess.run([sys.executable, "audit.py"], cwd=HERE / "quantities",
                        capture_output=True, text=True)
    tail = [l for l in p.stdout.splitlines() if l.strip()][-1:]
    report("B  audit: every prose number ties to raw data", p.returncode == 0,
           tail[0].strip() if tail else p.stderr.strip())


def check_build() -> None:
    p = subprocess.run(["make", "all"], cwd=PAPER, capture_output=True, text=True)
    report("C  paper builds", p.returncode == 0,
           "no pdflatex/make in this environment" if p.returncode == 127 else "")


def main() -> None:
    check_regenerate()
    check_audit()
    check_build()
    print()
    if all(results):
        print(f"verify: {len(results)}/{len(results)} checks passed")
    else:
        print(f"verify: {sum(results)}/{len(results)} checks passed")
        sys.exit(1)


if __name__ == "__main__":
    main()
