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

# Panic locations embed source paths. Map the host-specific ones (the cargo
# registry, a local rust-src, this checkout) to fixed prefixes, so the committed
# build is the same byte for byte on any machine.
RUST_COMMIT="$(rustc -vV | sed -n 's/^commit-hash: //p')"
REMAP=(
  "--remap-path-prefix=$(rustc --print sysroot)/lib/rustlib/src/rust=/rustc/$RUST_COMMIT"
  "--remap-path-prefix=$ROOT=/melatonin"
)
for index in "$CARGO_HOME"/registry/src/*/; do
  REMAP+=("--remap-path-prefix=${index%/}=/cargo/registry/src/crates.io")
done
RUSTFLAGS="${REMAP[*]} -C target-feature=+simd128" cargo build -p melatonin-wasm --target wasm32-unknown-unknown --release
rm -rf "$ROOT/dist"
mkdir -p "$ROOT/dist/wasm"
"$WASM_BINDGEN" --target web --remove-producers-section --remove-name-section --out-dir "$ROOT/dist/wasm" \
  "$ROOT/target/wasm32-unknown-unknown/release/melatonin_wasm.wasm"
rm -f "$ROOT/dist/wasm/.gitignore" "$ROOT/dist/wasm/package.json"

"$ROOT/node_modules/.bin/tsc" -p "$ROOT/tsconfig.json"
"${PYTHON:-python3}" "$ROOT/scripts/gen_third_party_notice.py" "$ROOT/dist/NOTICE"
echo "Built @stdlogits/melatonin into $ROOT/dist"
