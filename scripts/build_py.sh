#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export CARGO_HOME="${CARGO_HOME:-$ROOT/.cargo-home}"
export PYO3_PYTHON="${PYO3_PYTHON:-/Users/a9lim/.venv/bin/python}"

cargo build --release -p loupe-py

mkdir -p "$ROOT/python/build"
if [[ -f "$ROOT/target/release/libloupe_native.dylib" ]]; then
    cp "$ROOT/target/release/libloupe_native.dylib" "$ROOT/python/build/loupe_native.so"
elif [[ -f "$ROOT/target/release/libloupe_native.so" ]]; then
    cp "$ROOT/target/release/libloupe_native.so" "$ROOT/python/build/loupe_native.so"
else
    echo "error: compiled loupe_native library not found in target/release/" >&2
    exit 1
fi
echo "Built $ROOT/python/build/loupe_native.so"
