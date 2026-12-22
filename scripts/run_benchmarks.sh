#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== 1. Verify original Python reproduction archive ==="
(cd repro && sh verify-all.sh)

echo "=== 2. Build & test Rust prototype ==="
cargo check --all-targets
cargo test --release

echo "=== 3. Run isolated per-config benchmark suite (6 core configs, 3 reps median, 32T + 1T prover, 1T + 32T verifier, SHA3-256 + BLAKE3) ==="
cargo run --release --bin bench_runner -- --plans repro/data/plans.json suite --out-dir results --reps 3

echo "=== 4. Run Criterion micro + end-to-end benchmarks ==="
cargo bench --bench pcs_bench
