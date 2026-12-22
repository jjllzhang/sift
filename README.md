# `sift-code` — Sift Research Prototype & Benchmark Suite

Research prototype and reproducible benchmark harness for Sift, a Reed–Solomon multilinear polynomial commitment scheme with local-intersection list-decoding schedules and direct terminal verification.

## Cap128 Benchmark Scope & Parameters

Committed results in [`results/`](results/) cover all **20** `policy = "cap128"` schedules loaded verbatim from [`repro/data/cap128.json`](repro/data/cap128.json) (`m in {20, 22, 24, 26, 28}` × 4 initial rates `R_0 in {1/2, 1/4, 1/8, 1/16}`, i.e., `r in {1, 2, 3, 4}`), measured with **BLAKE3** (Merkle trees and Fiat–Shamir) across **3** sequential isolated processes per point (**60** raw runs total).

- **Fields**: Goldilocks base field $\mathbb{F}_p$ ($p = 2^{64} - 2^{32} + 1$, 8 B canonical LE) with static-dispatch extensions $K_2 = \mathbb{F}_p[u]/(u^2 - 7)$ (16 B, 7 plans) and $K_3 = \mathbb{F}_p[u]/(u^3 - 7)$ (24 B, 13 plans). Non-canonical limbs $\ge p$ are rejected on parse.
- **Security model**: Pure interactive RBRKS ($\ge 100$-bit summed local error minimum), **0 PoW**, no MCA tail, direct terminal verification against explicit $g \in E^{2^z}$ (no terminal sumcheck). Large threshold parameters ($Q = p^{\mathrm{ext}}$, $T = \lfloor Q / 2^{g+1} \rfloor$) are recomputed in Rust via `BigUint`. No measured soundness is claimed.
- **Execution & aggregation**: 32-thread `Commit`/`Open`, 1-thread `Verify` (with 32-thread `Verify` cross-check), medians across 3 sequential isolated processes using 3 distinct fixed seeds per point (combined Prover time is the median of per-repetition `Commit + Open` sums). Reported communication size is `commitment + opening proof`.
- **Memory warning**: The `cap128` policy caps each *single* raw RS table at $\le 128\text{ GiB}$ (up to $96\text{ GiB}$ for $K_3$), **not** total process memory. Because rate-switching holds old and next tables and Merkle trees concurrently alongside the base commitment table/tree, measured process Peak RSS (`VmHWM`) reaches **~247 GiB** (`246.19 GiB` on `cap128_m28_r16_e3`). Plan for $\ge 256\text{ GiB}$ free RAM when running $K_3$ points (`m >= 22`, except `m=22, R_0 in {1/4, 1/8, 1/16}`).

## Committed Results

- [`results/benchmark_report.md`](results/benchmark_report.md) — 20-point summary, prover breakdown, and verifier breakdown tables (ordered by `m` and rate denominator ascending).
- [`results/benchmark_cap128.csv`](results/benchmark_cap128.csv) — Machine-readable 20-row CSV of analytic expectations and measured medians.
- [`results/benchmark_summary.json`](results/benchmark_summary.json) — Full JSON report including recorded git commit/tree provenance, hardware metadata, medians, and all per-repetition raw arrays.
- [`results/raw/`](results/raw/) — All 60 raw single-repetition JSON outputs (`<config>_blake3_32t_rep{0,1,2}.json`).

## Reproduce From a Clean Checkout

```sh
# 1. Populate local Cargo cache once (required before using --offline --locked)
cargo fetch --locked

# 2. Verify formatting, compilation, and release test suite (including committed results integrity)
cargo fmt --check
cargo check --all-targets --offline --locked
cargo test --release --offline --locked -- --test-threads=1

# 3. Inspect the 20-point x 3-rep execution plan without running benchmarks
./scripts/run_benchmarks.sh --dry-run

# 4. Reproduce a single raw repetition (explicit seed, fresh output path, never overwrites)
cargo build --release --offline --locked --bin bench_runner
./target/release/bench_runner \
  --cap128 repro/data/cap128.json \
  single \
  --config cap128_m20_r2_e2 \
  --hash blake3 \
  --prover-threads 32 \
  --reps 1 \
  --seed 0x51f7000014010201 \
  --out-json target/single-check/cap128_m20_r2_e2_blake3_32t_rep0.json

# 5. Reproduce the full 20-point cap128 benchmark suite into a fresh output directory
#    (--taskset is optional and topology-specific; committed EPYC runs used 0-7,32-39,64-71,96-103)
./scripts/run_benchmarks.sh \
  --out-dir target/cap128-repro \
  --taskset 0-7,32-39,64-71,96-103

# Resume an interrupted run without overwriting verified successful raw repetitions:
./scripts/run_benchmarks.sh \
  --out-dir target/cap128-repro \
  --taskset 0-7,32-39,64-71,96-103 \
  --resume
```

Pass `--max-r 2` to run only the 10 `R_0 in {1/2, 1/4}` points, or `--configs <name>...` for a subset.

## Measurement Caveats

- **Analytic vs. measured hash permutations**: `analytic_tree_perms` in `AnalyticSummary` / JSON uses the SHA3-256 136-byte rate formula `(16 + elem_bytes * B) / 136`, whereas measured BLAKE3 counts (`verify_merkle_perms_median`, `verify_total_perms_median`) reflect BLAKE3's 64-byte compression and chunk-chaining model.
- **Multiproof timing boundary**: `open_multiproof_ms` includes releasing the final owned extension table (`drop(cur_table)`) and proof serialization (`proof.to_bytes()`), accounting for the ~4–9 s multiproof component on 48–96 GiB $K_3$ schedules.
- **PoW caveat**: All measurements use `PoW = 0` (unlike published WHIR benchmarks that enable proof-of-work).

## Historical Archive & Legacy Quadratic Suite

The original Python verification archive and 240 legacy $\mathbb{F}_{p^2}$ schedules in [`repro/data/plans.json`](repro/data/plans.json) are preserved unchanged and kept separate from the `cap128` results above:

```sh
# Verify historical Python certificates and schedules
(cd repro && sh verify-all.sh)

# Optional legacy F_{p^2} benchmark suite (defaults outside tracked results/)
cargo run --release --offline --locked --bin bench_runner -- \
  --plans repro/data/plans.json suite --out-dir target/bench-legacy-out --reps 3
```
