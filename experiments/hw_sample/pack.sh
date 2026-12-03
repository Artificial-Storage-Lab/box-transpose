#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$(realpath -m "${1:-box-transpose-hw-sample.tar.gz}")"
cd "$ROOT"
[ -d n_dims ] || { echo "pack.sh: n_dims/ not found, nothing to bundle the competitors from" >&2; exit 1; }
LIST="$(mktemp)"; trap 'rm -f "$LIST"' EXIT
git ls-files > "$LIST"
for f in experiments/hw_sample/*.py experiments/hw_sample/*.sh raw_data/hw_sample/cases.json raw_data/hw_sample/*/hardware.json raw_data/hw_sample/*/results.jsonl \
         experiments/hw_sample/README.md experiments/shape_samples/bench.py; do
  [ -e "$f" ] && echo "$f"; done >> "$LIST"
find n_dims -type f \( -name '*.py' -o -name '*.cu' -o -name '*.cpp' -o -name '*.cuh' -o -name '*.md' \) \
  -not -path '*/_build/*' -not -path '*/__pycache__/*' >> "$LIST"
sort -u "$LIST" | grep -v '\.pdf$' | grep -v '\.docx$' \
  | tar czf "$OUT" --transform 's,^,box-transpose/,' -T -
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
