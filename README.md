<h1 align="center">Sift</h1>

A Rust implementation of **Sift**, a Reed–Solomon multilinear polynomial commitment scheme with local-intersection list-decoding schedules, native Rust schedule derivation, and direct terminal verification.

## Table of Contents

- [Background](#background)
- [Install](#install)
- [Usage](#usage)
  - [Library](#library)
  - [Command line](#command-line)
- [Crate layout](#crate-layout)
- [Benchmarks](#benchmarks)
- [Contributing](#contributing)

## Background

Sift is an interactive oracle reduction (IOR) for Reed–Solomon multilinear polynomial commitments compiled with deduplicated binary Merkle commitments and predecessor-linked Fiat–Shamir transcripts.

Key design points:

- **Fields**: Plonky3 Goldilocks base field $\mathbb{F}_p$ (`p3-goldilocks`, $p = 2^{64} - 2^{32} + 1$, 8 B canonical LE) with Plonky3 quadratic ($K_2 = \mathbb{F}_p[u]/(u^2 - 7)$, 16 B) and cubic trinomial ($K_3 = \mathbb{F}_p[u]/(u^3 - u - 1)$, 24 B) extensions and `PackedField` / `PackedFieldExtension` SIMD vectorization. Non-canonical limbs $\ge p$ are rejected on parse.
- **Native schedule derivation**: `ProtocolConfig::derive` synthesizes optimal folding schedules directly in Rust via dynamic programming over 408 verified finite-length local-intersection certificates and closed-form Johnson bounds, proving exact interactive RBRKS soundness ($\sum \varepsilon_i \le 2^{-\lambda}$, PoW = 0) with `BigUint` arithmetic.
- **Two rate schedules**:
  - `RateSchedule::Stepping`: bounded rate growth ($r < r' \le r + b - \text{min\_shrink}$), low memory footprint.
  - `RateSchedule::Mem`: free rate jumps subject to a per-table raw memory budget (e.g., `RateSchedule::MEM_128G` / `mem:128g` for a 128 GiB single-table budget), minimizing proof size.
- **Direct terminal verification**: verifies retained OOD MLEs, final shift Horner equations, and deferred running constraints directly against an explicit terminal vector $g \in E^{2^z}$ (no terminal sumcheck, no MCA tail).
- **Three-profile authenticated-shift support**: supports frozen schedules from [`data/parameters.json`](data/parameters.json) for `Sift`, `Sift*`, and `Sift* with Canopy` (truncated subtree-root forest commitment, early $Z$ OOD evaluations, dual-tree block-1 openings, and authenticated shift openings absorbed into Fiat–Shamir before batching).
- **Streaming rate-switching**: fuses extension-field coset-NTT and Merkle tree construction (`encode_and_build_merkle_k`) with on-demand column openings (`eval_columns_k`) to avoid materializing large intermediate extension tables.

## Install

```toml
[dependencies]
sift = { git = "https://github.com/jjllzhang/sift" }
```

Cargo features:

- `parallel` *(default)*: multithreaded prover and parameter derivation via `rayon` (the verifier is single-threaded with SIMD vectorization, matching WHIR). Build with `--no-default-features` for a pure single-threaded build without `rayon`.

## Usage

### Library

Derive a schedule, commit to a witness over Goldilocks $\mathbb{F}_p$, open a multilinear evaluation over its quadratic extension $K_2$, and verify it:

```rust
use sift::{
    DecodingRegime, Params, ProtocolConfig, RateSchedule,
    algebra::{Goldilocks, K2, mle_f},
    hash::Blake3Backend,
};

let config = ProtocolConfig::<Blake3Backend, K2>::derive(Params {
    security_bits: 100,
    num_variables: 16,
    rate: 1, // log2 inverse starting rate (R_0 = 1/2)
    regime: DecodingRegime::Sift,
    schedule: RateSchedule::STEPPING,
    weights: [0, 0],
})
.expect("valid parameters");

let witness: Vec<Goldilocks> = (0..1u64 << 16).map(Goldilocks::new).collect();
let point = vec![K2::from(Goldilocks::new(7)); 16];
let value = mle_f(&witness, &point);

// Commit & Open
let (commitment, state) = config.commit(witness).expect("commit");
let commitment_bytes = commitment.to_bytes();
let (_proof, proof_bytes) = config.open(&commitment, &state, &point, value).expect("open");

// Verify
config
    .verify(&commitment_bytes, &point, value, &proof_bytes)
    .expect("verify");
```

Switch to `K3` for cubic extension schedules, `Sha3Backend` for SHA3-256, or `RateSchedule::MEM_128G` for 128 GiB memory-budgeted schedules.

### Command line

`main` derives the optimal folding schedule, commits, opens, and verifies `--reps` times, then prints prover time, proof size, average verifier time, and hash count:

```text
cargo run --release -- --help

Sift polynomial commitment scheme CLI

Usage: main [OPTIONS]

Options:
  -l, --security-level <SECURITY_LEVEL>
          Target pure interactive RBRKS security in bits (summed local error <= 2^-l, PoW = 0) [default: 100]
  -d, --num-variables <NUM_VARIABLES>
          Number of multilinear variables (witness has 2^d entries) [default: 20]
  -r, --rate <RATE>
          Log2 inverse of the starting rate (initial rate R_0 = 2^-r) [default: 1]
      --reps <VERIFIER_REPETITIONS>
          Number of verifier repetitions to average timings over [default: 100]
      --decoding-regime <DECODING_REGIME>
          Reed-Solomon decoding regime: `Sift` (certified local-intersection + Johnson) or `Johnson` [default: Sift]
  -f, --field <FIELD>
          Extension field: `Auto` (minimum proof size across Goldilocks2/3), `Goldilocks2`, or `Goldilocks3` [default: Auto]
      --hash <HASH>
          Merkle tree and Fiat-Shamir hash backend: `Blake3` or `Sha3` [default: Blake3]
      --schedule <SCHEDULE>
          Rate schedule: `stepping`, `stepping:<min_shrink>`, `mem:<GiB>g`, or `mem:<MiB>m` [default: stepping]
      --prover-weight <PROVER_WEIGHT>
          Optional prover-work weight in bytes per GiB-equivalent of prover RS table work (0.0 = pure minimum proof size; e.g., 10.0-16.0 eliminates K2/K3 prover cliffs with <=1.7 KiB delta) [default: 0]
      --plan <PLAN_FILE>
          Optional path to an explicit JSON schedule file (overrides schedule derivation)
      --profiles <PROFILES_FILE>
          Optional path to a three-profile JSON parameter table (e.g., `data/parameters.json`)
      --variant <VARIANT>
          Profile variant to select from `--profiles`: `sift`, `sift-star`, or `canopy`
      --threads <THREADS>
          Optional Rayon worker thread count (effective when built with the `parallel` feature)
      --seed <SEED>
          Deterministic seed (decimal or 0x hex) used to generate the witness and evaluation point [default: 0x51f7]
      --out-json <OUT_JSON>
          Optional path to write structured JSON metrics (timings, proof sizes, RSS, and verifier hashes)
  -h, --help
          Print help
  -V, --version
          Print version
```

Example runs:

```sh
# Default stepping schedule (d=20, R_0=1/2, BLAKE3, Sift certificates)
cargo run --release -- -d 20 -r 1

# 128 GiB single-table memory budget with automatic K2/K3 selection
cargo run --release -- -d 20 -r 1 --schedule mem:128g

# Johnson-only comparison with SHA3-256
cargo run --release -- -d 20 -r 2 --decoding-regime Johnson --hash Sha3

# Export structured JSON metrics (can be looped from shell for batch sweeps)
cargo run --release -- -d 20 -r 1 --schedule mem:128g --threads 32 --out-json target/m20_r2.json

# Run frozen three-profile schedules (Sift, Sift*, Sift* with Canopy) over Goldilocks2 + BLAKE3
cargo run --release -- --profiles data/parameters.json --variant sift -d 20 -r 1 -f Goldilocks2 --hash Blake3 --reps 100 --out-json target/sift_m20_r1.json
cargo run --release -- --profiles data/parameters.json --variant sift-star -d 20 -r 1 -f Goldilocks2 --hash Blake3 --reps 100 --out-json target/sift_star_m20_r1.json
cargo run --release -- --profiles data/parameters.json --variant canopy -d 20 -r 1 -f Goldilocks2 --hash Blake3 --reps 100 --out-json target/canopy_m20_r1.json
```

When `--out-json` is passed, the CLI records per-block `unique_leaves_per_block` and `siblings_per_block` alongside Linux `/proc/self/status` `VmHWM` checkpoints (`peak_rss_after_commit_mib`, `peak_rss_after_open_mib` before dropping prover state, and `peak_rss_after_verify_mib`). `peak_rss_total_mib` reports the maximum of those three `VmHWM` readings rather than an exact instantaneous RSS measurement.

## Crate layout

The crate documentation (`cargo doc --open`) contains full API docs. In short:

| Path | Contents |
| --- | --- |
| `src/sift/params/` | `Params` → `Plan`: 408 certificates, exact `BigUint` RBRKS soundness, DP schedule derivation, and frozen three-profile loader |
| `data/parameters.json` | Frozen 66-entry three-profile parameter table (`Sift`, `Sift*`, `Sift* with Canopy`) |
| `src/sift/` | `ProtocolConfig`, commit, prover (folding & streaming rate-switching), verifier, proof serialization |
| `src/algebra/` | Plonky3 Goldilocks fields (`Goldilocks`, `K2`, `K3`), SIMD radix-2/4 NTT encoders, multilinear & sumcheck kernels |
| `src/merkle.rs` | Deduplicated binary Merkle trees and 16-way SIMD batched multiproof verification |
| `src/hash.rs` | Domain-separated BLAKE3 (with 16-way AVX-512 multi-buffer hashing) and SHA3-256 backends |
| `src/transcript.rs` | Predecessor-linked Fiat–Shamir transcript with unbiased per-limb rejection sampling |
| `src/bin/main.rs` | Command-line demo |

## Benchmarks

- Criterion kernel micro-benchmarks live in [`benches/kernels.rs`](benches/kernels.rs) (field arithmetic, RS NTT & streaming Merkle build, Merkle trees, and multilinear/sumcheck folding):
  ```sh
  cargo bench --bench kernels
  ```
- For end-to-end PCS timings and structured JSON output, run the CLI with `--out-json`:
  ```sh
  cargo run --release -- -d 20 -r 1 --reps 100 --out-json target/bench.json
  ```
- Committed 22-point `cap128` (`mem:128g`) BLAKE3 benchmark tables, CSV, and full per-repetition summary JSON are archived in [`results/cap128/`](results/cap128/) (see [`results/cap128/report.md`](results/cap128/report.md)).

## Contributing

Before opening a pull request, run:

```sh
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo clippy --all-targets --no-default-features -- -D warnings
cargo test --release --all-targets
cargo test --release --no-default-features --all-targets
cargo test --release --doc
```
