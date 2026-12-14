#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export CARGO_HOME="${CARGO_HOME:-$ROOT/.cargo-home}"
export npm_config_cache="${npm_config_cache:-$ROOT/.npm-cache}"

WASM_BINDGEN="$ROOT/.tools/bin/wasm-bindgen"
if [[ ! -x "$WASM_BINDGEN" ]]; then
  if command -v wasm-bindgen >/dev/null 2>&1; then
    WASM_BINDGEN="$(command -v wasm-bindgen)"
  else
    echo "Installing wasm-bindgen-cli 0.2.130 into .tools..." >&2
    cargo install --root "$ROOT/.tools" wasm-bindgen-cli --version 0.2.130 --locked
  fi
fi

cargo build -p melatonin-wasm --target wasm32-unknown-unknown --release
rm -rf "$ROOT/dist"
mkdir -p "$ROOT/dist/wasm"
"$WASM_BINDGEN" --target web --remove-producers-section --out-dir "$ROOT/dist/wasm" \
  "$ROOT/target/wasm32-unknown-unknown/release/melatonin_wasm.wasm"
rm -f "$ROOT/dist/wasm/.gitignore" "$ROOT/dist/wasm/package.json"

"$ROOT/node_modules/.bin/tsc" -p "$ROOT/tsconfig.json"
echo "Built @stdlogits/melatonin into $ROOT/dist"
