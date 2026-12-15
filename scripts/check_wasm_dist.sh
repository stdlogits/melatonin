#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

"$ROOT/scripts/build_wasm.sh" >/dev/null
if [[ ! -s "$ROOT/dist/NOTICE" ]]; then
  echo "ERROR: dist/NOTICE is missing or empty. Run ./scripts/build_wasm.sh and commit dist/." >&2
  exit 1
fi
if ! git diff --quiet -- dist/ || [[ -n "$(git ls-files --others --exclude-standard -- dist/)" ]]; then
  echo "ERROR: committed dist/ is out of date. Run ./scripts/build_wasm.sh and commit dist/." >&2
  git status --short -- dist/ >&2
  exit 1
fi
echo "dist/ is up to date."
