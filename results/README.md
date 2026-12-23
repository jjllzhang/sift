# Benchmark Results

Committed benchmark artifacts are grouped by schedule policy:

- [`cap128/`](cap128/) — 22-point `cap128` (`mem:128g`) BLAKE3 benchmark set with Plonky3 0.8 + `RUSTFLAGS="-C target-cpu=native"` AVX-512 (16-way AVX-512 BLAKE3 + AVX-512 canonicalization, L3-aware Regime A/B cap `<= 256 MiB`, exact per-limb rejection-sampling transcript, single-threaded cross-term SIMD verifier matching WHIR, and `Plan::derive_auto` with tight `prover_weight=10` keeping 21/22 points at exact minimum proof size and `m=22, R_0=1/2` within `+1.67 KiB`; `m in {20, 22, 24, 26, 28}` × initial rates `R_0 in {1/2, 1/4, 1/8, 1/16}`, plus `m = 30` × `R_0 in {1/2, 1/4}` bounded by Goldilocks 2-adicity `d + r <= 32`; 32-thread prover pinned to `taskset -c 0-31`, 1-thread verifier, 3 isolated repetitions per point):
  - [`cap128/report.md`](cap128/report.md) — Human-readable summary, prover breakdown, and verifier breakdown tables.
  - [`cap128/summary.csv`](cap128/summary.csv) — Machine-readable 22-row CSV of analytic expectations and measured medians.
  - [`cap128/summary.json`](cap128/summary.json) — Full JSON report including git provenance, hardware metadata, medians, and all 66 per-repetition `raw_*` arrays.
