#!/bin/sh
# Build the threaded wasm module and its JS glue into www/pkg (README.md).
set -eu
cd "$(dirname "$0")"
want=$(sed -n 's/^wasm-bindgen = "=\(.*\)"$/\1/p' Cargo.toml)
have=$(wasm-bindgen --version 2>/dev/null | cut -d' ' -f2 || true)
if [ "$have" != "$want" ]; then
    echo "wasm-bindgen CLI $have, the crate pins $want: cargo install wasm-bindgen-cli --version $want --locked" >&2
    exit 1
fi
cargo build --release
rm -rf www/pkg
# The function-name section is for debugging only, not shipped.
wasm-bindgen --target web --remove-name-section --out-dir www/pkg target/wasm32-unknown-unknown/release/morps_bench_wasm.wasm
echo "built www/pkg; serve with: python3 serve.py 8766"
