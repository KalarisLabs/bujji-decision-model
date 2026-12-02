#!/usr/bin/env bash
set -euo pipefail

UPSTREAM_REF="${1:-origin/competition}"
MAX_FILE_BYTES=$((10 * 1024 * 1024))      # 10 MB hard cap per file
MAX_DIFF_BYTES=$((100 * 1024 * 1024))     # 100 MB hard cap total diff

echo "[1/3] Checking for forbidden weight / checkpoint / secret files..."
FORBIDDEN=$(git ls-files | grep -E '\.(safetensors|bin|pt|pth|ckpt|gguf|onnx|h5|pkl|env)$|optimizer|scheduler|rng_state|global_step|checkpoint-' || true)
if [[ -n "$FORBIDDEN" ]]; then
  echo "FAIL: Forbidden weight/state/secret files tracked in git:"
  echo "$FORBIDDEN"
  exit 1
fi

echo "[2/3] Checking individual file size <= 10 MB..."
OVERSIZED=0
while IFS= read -r -d '' f; do
  SIZE=$(wc -c < "$f")
  if (( SIZE > MAX_FILE_BYTES )); then
    echo "FAIL: $f is $((SIZE / 1024 / 1024)) MB (> 10 MB limit)"
    OVERSIZED=1
  fi
done < <(git ls-files -z)
(( OVERSIZED == 0 )) || exit 1

echo "[3/3] Checking total tracked/diff footprint <= 100 MB..."
TOTAL_BYTES=0
if git rev-parse --verify "$UPSTREAM_REF" >/dev/null 2>&1; then
  FILE_LIST=$(git diff --name-only --diff-filter=AM "$UPSTREAM_REF"...HEAD)
else
  FILE_LIST=$(git ls-files)
fi
while IFS= read -r f; do
  [[ -f "$f" ]] || continue
  SIZE=$(wc -c < "$f")
  TOTAL_BYTES=$((TOTAL_BYTES + SIZE))
done <<< "$FILE_LIST"

echo "Total footprint: $((TOTAL_BYTES / 1024 / 1024)) MB / 100 MB limit"
if (( TOTAL_BYTES > MAX_DIFF_BYTES )); then
  echo "FAIL: Total diff exceeds 100 MB Halo limit!"
  exit 1
fi
echo "PASS: Repository hygiene verified."
