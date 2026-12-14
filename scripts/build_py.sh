#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export CARGO_HOME="${CARGO_HOME:-$ROOT/.cargo-home}"
export PYO3_PYTHON="${PYO3_PYTHON:-/Users/a9lim/.venv/bin/python}"

cargo build --release -p melatonin-py

mkdir -p "$ROOT/python/build"
if [[ -f "$ROOT/target/release/libmelatonin_native.dylib" ]]; then
    cp "$ROOT/target/release/libmelatonin_native.dylib" "$ROOT/python/build/melatonin_native.so"
elif [[ -f "$ROOT/target/release/libmelatonin_native.so" ]]; then
    cp "$ROOT/target/release/libmelatonin_native.so" "$ROOT/python/build/melatonin_native.so"
else
    echo "error: compiled melatonin_native library not found in target/release/" >&2
    exit 1
fi
echo "Built $ROOT/python/build/melatonin_native.so"
