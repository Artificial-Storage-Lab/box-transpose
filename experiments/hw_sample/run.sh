#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PY="${PYTHON:-python3}"

fail() { echo "run.sh: $*" >&2; exit 1; }

[ "$(uname -s)" = Linux ] || fail "Linux only"
command -v nvidia-smi >/dev/null || fail "nvidia-smi not found: no NVIDIA driver on this machine?"
command -v "$PY" >/dev/null || fail "$PY not found (set PYTHON=/path/to/python)"
"$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null \
  || fail "PyTorch with CUDA is not importable by $PY"
command -v nvcc >/dev/null || fail "nvcc not found: the kernels compile on first use and need the CUDA toolkit (the repo's Dockerfile has it)"

if ! "$PY" -c "import box_following" 2>/dev/null; then
  echo "run.sh: installing box_following from $ROOT (pip install -e)"
  "$PY" -m pip install -q -e "$ROOT"
fi

NDIMS="${BT_NDIMS:-$ROOT/n_dims}"
for m in ittpd gustavson gomezluna; do
  [ -d "$NDIMS/$m" ] || echo "run.sh: WARNING: $NDIMS/$m missing -- $m will be recorded as not installed (see README: pack.sh)"
done

cd "$ROOT"
exec "$PY" "$HERE/run.py" "$@"
