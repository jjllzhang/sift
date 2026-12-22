# `sift-code` — Sift Research Prototype & Benchmark Suite

Research prototype and reproducible benchmark harness for Sift, a Reed–Solomon multilinear polynomial commitment scheme using local-intersection list-decoding schedules and direct terminal verification.

## Scope & Parameters

- **Field**: Goldilocks prime $p = 2^{64} - 2^{32} + 1$, quadratic extension $\mathbb{K} = \mathbb{F}_p[u]/(u^2 - 7) \cong \mathbb{F}_{p^2}$ ($Q = p^2 \approx 2^{128}$, verified at startup: $2 \mid p - 1$ and $7^{(p-1)/2} \equiv p - 1 \not\equiv 1 \pmod p$).
- **Encodings**: Canonical little-endian (`8` bytes for $\mathbb{F}$, `16` bytes for $\mathbb{K}$); non-canonical values $\ge p$ are rejected during parsing.
- **Security model**: Pure interactive RBRKS (`mode = RBRKS`, `target = 106`, `g = 106`, summed local error $\sum \varepsilon_j \le 2^{-100}$, no MCA tail), `PoW = 0`, `weights = [0, 0]` (minimizing serialized proof size with verifier work reported separately). Direct terminal verification sends explicit $g \in \mathbb{K}^{2^{z_f}}$ and directly verifies all terminal MLE, Horner, and deferred equations with zero terminal sumcheck messages, zero terminal $2/Q$ error terms, and zero terminal sumcheck cost. No ZK, QROM, or defensive hardening. No measured soundness is claimed.
- **Hash backend**: Default **SHA3-256** (136-byte Keccak-f[1600] absorption rate, canonical 16-byte Merkle node header), with optional **BLAKE3** comparison.
- **Schedules**: Loaded verbatim from [`repro/data/plans.json`](repro/data/plans.json) preserving every field (`steps`, `kind`/`order`/`A`/`Lbits`/`h`/`c`/`t`/`groups`, `z`/`tail = 0`).

## Core Configurations ($d = 24$, `mode=RBRKS`, `weights=[0,0]`, direct terminal)

1. `m24_r2_s1_local` — $R_0 = 1/2$, `shrink=1`, Local (analytic 154.56 KiB, init table 256 MiB, peak ext table 256 MiB, 102.16 bits)
2. `m24_r4_s1_local` — $R_0 = 1/4$, `shrink=1`, Local (analytic 114.99 KiB, init table 512 MiB, peak ext table 512 MiB, 102.03 bits)
3. `m24_r16_s1_local` — $R_0 = 1/16$, `shrink=1`, Local (analytic 102.51 KiB, init table 2048 MiB, peak ext table 1024 MiB, 102.26 bits)
4. `m24_r2_s1_johnson` — $R_0 = 1/2$, `shrink=1`, Johnson (analytic 185.54 KiB, 102.09 bits)
5. `m24_r16_s1_johnson` — $R_0 = 1/16$, `shrink=1`, Johnson (analytic 120.43 KiB, 102.27 bits)
6. `m24_r16_s0_local` — $R_0 = 1/16$, `shrink=0`, Local relaxed no-halving (analytic 102.51 KiB; coincides with `shrink=1` because $T > e + 1$ constrains block 0 to $b = 7$)

Optional schedules (`m24_r4_s1_johnson`, `m24_r8_s1_local`, `m24_r8_s1_johnson`, `m24_r2_s0_local`, `m24_r4_s0_local`, `m24_r8_s0_local`, `m20_*`, `m28_r2_*`) are supported via `bench_runner single --config <name>`. Note that under $Q = p^2$, $g = 106$, and fold cap $b \le 8$, $T = \lfloor Q / 2^{107} \rfloor = 2{,}097{,}151$ renders $m = 28$ with $R_0 \le 1/4$ infeasible ($T \le e + 1$).

## Reproduce

```sh
# 1. Verify official Python certificate & schedule archive
(cd repro && sh verify-all.sh)

# 2. Format, typecheck & run unit + correctness tests (matches_naive, 108-plan check, tamper/direct-terminal rejection, m=20/m=24 completeness)
cargo fmt --check
cargo check --all-targets
cargo test --release

# 3. Run full isolated-subprocess benchmark suite (3 reps median, 32T & 1T prover, 1T & 32T verifier, SHA3-256 & BLAKE3)
cargo run --release --bin bench_runner -- --plans repro/data/plans.json suite --out-dir results --reps 3

# 4. Run Criterion micro + end-to-end benchmarks
cargo bench --bench pcs_bench
```

## Outputs

- [`results/benchmark_report.md`](results/benchmark_report.md) — Markdown comparison tables separating analytic expectations from measured sizes, timings, and per-process Peak RSS.
- [`results/benchmark_core.csv`](results/benchmark_core.csv) — Machine-readable CSV across all core runs.
- [`results/benchmark_summary.json`](results/benchmark_summary.json) — Full JSON record including per-repetition raw timings and hardware metadata.
- [`results/criterion_output.txt`](results/criterion_output.txt) — Captured Criterion output (HTML reports in `target/criterion/`).
- **WHIR comparison caveat**: Published WHIR benchmarks enable $m - \log_2 \rho - 3$ bits of proof-of-work and use BLAKE3 Merkle trees with Keccak/SHA3 transcripts, whereas all measurements here use `PoW = 0`.
