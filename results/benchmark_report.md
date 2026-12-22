# Sift — Prototype Benchmark Report

- **Benchmark run branch / commit / tree**: `rust-prototype-benchmarks` / `6afe8a8c0a1970e90be535f1a41e7006704d9a0d` / `1293ec19ab295af01f940c5d7a532a2489474154`
- **Provenance note**: Benchmark records were generated from the recorded benchmark-run branch, commit, and tree; subsequent documentation, comment, or metadata-only updates leave protocol code and numeric records unchanged.
- **Toolchain**: `rustc 1.95.0 (59807616e 2026-04-14)`
- **CPU**: `AMD EPYC 9754 128-Core Processor`
- **Parameters**: `mode=RBRKS`, `weights=[0, 0]`, Goldilocks `p = 2^64 - 2^32 + 1`, `K = F_p[u]/(u^2 - 7)` (8B F / 16B K canonical LE, `Q = p^2`), `PoW = 0`, pure interactive RBRKS (`target = 106`, `g = 106`, `sum(local errors) <= 2^-100`, no MCA tail, direct terminal verification against explicit `g in K^{2^{z_f}}` with no terminal sumcheck), default SHA3-256 (136B rate, 16B node header).
- **Scope note**: Published WHIR benchmarks (ACFY24b Sec. 6) enable m - log2(rho) - 3 bits of proof-of-work and use BLAKE3 Merkle trees with Keccak/SHA3 transcripts, whereas all measurements in this experiment use PoW=0 (with default SHA3-256 136B rate / 16B header and optional BLAKE3 comparison). No measured soundness is claimed.

> **Important**: Analytic expected communication (from `repro/data/plans.json`) and analytic table footprints are listed separately from measured serialized proof sizes, measured timings (median of 3 repetitions; combined Prover total is the median of per-repetition Commit+Open sums), and measured per-process Peak RSS. No measured soundness is claimed.

## 1. Core Comparison Summary — SHA3-256 (Median of 3 Reps, PoW = 0)

| Config | Analytic KiB | Measured KiB | Analytic Init / Peak K (MiB) | Peak RSS Commit / Total (MiB) | Prover 1T (ms) | Prover 32T (ms) | Commit 32T (ms) | Open 32T (ms) | Verify 1T (ms) | Verify 32T (ms) | Verifier Hashes (x10^3) | Completeness / Sync / Parse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `m24_r2_s1_local` | 154.56 | 154.42 | 256 / 256 | 778.0 / 1222.0 | 23242.8 | 2630.7 | 826.5 | 1804.1 | 3.54 | 3.76 | 4.04 (tree 3.70) | PASS / PASS / PASS |
| `m24_r4_s1_local` | 114.99 | 115.27 | 512 / 512 | 1028.0 / 1995.5 | 29550.5 | 3502.5 | 1049.1 | 2465.0 | 4.25 | 4.27 | 3.10 (tree 2.49) | PASS / PASS / PASS |
| `m24_r16_s1_local` | 102.51 | 102.36 | 2048 / 1024 | 2536.0 / 4240.9 | 43610.8 | 5282.3 | 2245.3 | 2907.8 | 2.96 | 2.46 | 1.82 (tree 1.36) | PASS / PASS / PASS |
| `m24_r2_s1_johnson` | 185.54 | 185.75 | 256 / 256 | 778.0 / 1197.2 | 14256.9 | 2297.5 | 713.6 | 1573.3 | 3.40 | 2.81 | 4.82 (tree 4.66) | PASS / PASS / PASS |
| `m24_r16_s1_johnson` | 120.43 | 120.64 | 2048 / 1024 | 2550.0 / 4216.3 | 38436.7 | 4803.3 | 2198.3 | 2605.0 | 1.52 | 2.06 | 1.71 (tree 1.60) | PASS / PASS / PASS |
| `m24_r16_s0_local` | 102.51 | 102.70 | 2048 / 1024 | 2540.0 / 4229.9 | 43497.9 | 4916.0 | 2222.7 | 2716.1 | 3.00 | 4.26 | 1.83 (tree 1.37) | PASS / PASS / PASS |

## 2. Detailed Prover Breakdown — SHA3-256 (32T, ms)

| Config | Commit Total | Enc | Merkle | InitEval | Open Total | Folds | Sumcheck | Re-enc (NTT / Merkle / Eval) | Multiproof |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `m24_r2_s1_local` | 826.5 | 574.5 | 134.4 | 117.6 | 1804.1 | 895.1 | 18.2 | 827.8 (655.4 / 161.4 / 12.5) | 8.2 |
| `m24_r4_s1_local` | 1049.1 | 746.9 | 170.4 | 129.8 | 2465.0 | 893.4 | 19.5 | 1439.7 (1118.5 / 314.8 / 2.4) | 14.1 |
| `m24_r16_s1_local` | 2245.3 | 1874.0 | 289.1 | 82.6 | 2907.8 | 841.3 | 19.8 | 1872.4 (1527.4 / 360.2 / 0.9) | 63.4 |
| `m24_r2_s1_johnson` | 713.6 | 558.7 | 130.7 | 20.7 | 1573.3 | 670.9 | 21.1 | 841.6 (666.2 / 171.3 / 3.9) | 8.4 |
| `m24_r16_s1_johnson` | 2198.3 | 1879.8 | 290.9 | 27.5 | 2605.0 | 635.7 | 21.3 | 1801.7 (1448.3 / 352.6 / 0.8) | 48.2 |
| `m24_r16_s0_local` | 2222.7 | 1853.1 | 288.8 | 82.4 | 2716.1 | 806.5 | 19.0 | 1744.1 (1395.5 / 347.8 / 0.8) | 47.8 |

## 3. Detailed Verifier Breakdown — SHA3-256 (1T vs 32T, ms & Keccak-f perms)

| Config | V 1T Total | 1T Parse+FS | 1T Merkle | 1T Domain | V 32T Total | 32T Merkle | Tree Nodes (Analytic / Meas) | Tree Perms (Analytic / Meas) | Total V Perms (x10^3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `m24_r2_s1_local` | 3.540 | 0.828 | 1.738 | 0.951 | 3.759 | 1.641 | 3706 / 3702 | 4044 / 4040 | 4.48 |
| `m24_r4_s1_local` | 4.250 | 2.649 | 1.197 | 0.379 | 4.266 | 1.151 | 2483 / 2492 | 2789 / 2798 | 3.47 |
| `m24_r16_s1_local` | 2.960 | 1.738 | 0.748 | 0.454 | 2.459 | 0.462 | 1367 / 1362 | 1739 / 1734 | 2.27 |
| `m24_r2_s1_johnson` | 3.396 | 0.376 | 2.195 | 0.795 | 2.807 | 1.592 | 4655 / 4662 | 5079 / 5086 | 5.30 |
| `m24_r16_s1_johnson` | 1.525 | 0.281 | 0.888 | 0.335 | 2.056 | 1.092 | 1594 / 1601 | 2071 / 2078 | 2.25 |
| `m24_r16_s0_local` | 3.000 | 1.774 | 0.748 | 0.454 | 4.260 | 0.797 | 1367 / 1373 | 1739 / 1745 | 2.29 |

## 4. Prover Scaling — 1T vs 32T (SHA3-256, ms)

| Config | Commit 1T | Open 1T | Total 1T | Commit 32T | Open 32T | Total 32T | Speedup (1T/32T) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `m24_r2_s1_local` | 7934.7 | 15312.5 | 23242.8 | 826.5 | 1804.1 | 2630.7 | 8.84x |
| `m24_r4_s1_local` | 10347.4 | 19128.1 | 29550.5 | 1049.1 | 2465.0 | 3502.5 | 8.44x |
| `m24_r16_s1_local` | 22425.0 | 21218.3 | 43610.8 | 2245.3 | 2907.8 | 5282.3 | 8.26x |
| `m24_r2_s1_johnson` | 5272.6 | 8984.3 | 14256.9 | 713.6 | 1573.3 | 2297.5 | 6.21x |
| `m24_r16_s1_johnson` | 21071.1 | 16885.3 | 38436.7 | 2198.3 | 2605.0 | 4803.3 | 8.00x |
| `m24_r16_s0_local` | 22313.9 | 21184.0 | 43497.9 | 2222.7 | 2716.1 | 4916.0 | 8.85x |

## 5. Optional Hash Comparison — BLAKE3 vs SHA3-256 (32T Prover, 1T/32T Verifier)

| Config | Measured KiB (BLAKE3) | Commit 32T (SHA3 -> BLAKE3 ms) | Open 32T (SHA3 -> BLAKE3 ms) | Verify 1T (SHA3 -> BLAKE3 ms) | Verify 32T (BLAKE3 ms) | Peak RSS Total (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `m24_r2_s1_local` | 154.92 | 826.5 -> 764.6 | 1804.1 -> 1796.9 | 3.54 -> 2.48 | 3.17 | 1217.4 |
| `m24_r4_s1_local` | 114.86 | 1049.1 -> 983.9 | 2465.0 -> 2341.1 | 4.25 -> 3.39 | 6.11 | 1962.0 |
| `m24_r16_s1_local` | 102.48 | 2245.3 -> 2153.2 | 2907.8 -> 2781.0 | 2.96 -> 2.41 | 4.21 | 4237.7 |
| `m24_r2_s1_johnson` | 184.50 | 713.6 -> 689.9 | 1573.3 -> 1601.2 | 3.40 -> 2.12 | 2.67 | 1218.6 |
| `m24_r16_s1_johnson` | 120.61 | 2198.3 -> 2020.9 | 2605.0 -> 2408.2 | 1.52 -> 1.00 | 1.48 | 4228.3 |
| `m24_r16_s0_local` | 102.39 | 2222.7 -> 2125.5 | 2716.1 -> 2610.9 | 3.00 -> 2.39 | 4.21 | 4233.3 |
