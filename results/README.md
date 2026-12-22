# Benchmark Results

Committed benchmark artifacts are grouped by schedule policy:

- [`cap128/`](cap128/) — 20-point `cap128` BLAKE3 benchmark set (`m in {20, 22, 24, 26, 28}` × initial rates `R_0 in {1/2, 1/4, 1/8, 1/16}`, 32-thread prover, 1-thread & 32-thread verifier, 3 isolated repetitions per point):
  - [`cap128/report.md`](cap128/report.md) — Human-readable summary, prover breakdown, and verifier breakdown tables.
  - [`cap128/summary.csv`](cap128/summary.csv) — Machine-readable 20-row CSV of analytic expectations and measured medians.
  - [`cap128/summary.json`](cap128/summary.json) — Full JSON report including git provenance, hardware metadata, medians, and all 60 per-repetition `raw_*` arrays.
