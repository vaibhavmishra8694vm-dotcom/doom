#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
cargo build --release --target wasm32-unknown-unknown --lib --no-default-features --features wasm
cp target/wasm32-unknown-unknown/release/doom.wasm web/doom.wasm
ls -lh web/doom.wasm
