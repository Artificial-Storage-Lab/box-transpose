#!/usr/bin/env python3
from __future__ import annotations

import base64
import io
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "raw_data" / "hw_sample"


def archive_from_notebook(path: Path) -> bytes:
    nb = json.loads(path.read_text())
    for cell in nb["cells"]:
        for out in cell.get("outputs", []):
            text = out.get("text") or out.get("data", {}).get("text/plain") or []
            for line in ("".join(text) if isinstance(text, list) else text).splitlines():
                if line.startswith("BT_RUN_ARCHIVE "):
                    return base64.b64decode(line.split(" ", 2)[2])
    raise SystemExit(f"{path}: no BT_RUN_ARCHIVE line -- did the notebook finish, and was it saved with outputs?")


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: import_colab.py <colab.ipynb or run.tar.gz>"); return 2
    src = Path(sys.argv[1])
    data = archive_from_notebook(src) if src.suffix == ".ipynb" else src.read_bytes()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        names = tar.getnames()
        top = {n.split("/")[0] for n in names}
        assert len(top) == 1, f"expected one run folder, found {sorted(top)}"
        run = top.pop()
        for need in ("hardware.json", "results.jsonl"):
            assert f"{run}/{need}" in names, f"{run}/{need} missing from the archive"
        if (DEST / run).exists():
            raise SystemExit(f"{(DEST / run).relative_to(ROOT)} already exists; not overwriting")
        tar.extractall(DEST, filter="data")
    hw = json.loads((DEST / run / "hardware.json").read_text())
    n = sum(1 for l in (DEST / run / "results.jsonl").read_text().splitlines() if l.strip())
    print(f"imported {run}: {hw['gpu']['name']}, {n} cases -> {(DEST / run).relative_to(ROOT)}")
    print("next: cd paper && make verify")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
