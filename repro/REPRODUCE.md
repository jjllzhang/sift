# Sift Reproducibility Archive

This directory contains self-contained Python standard-library scripts and saved certificate data for Sift's local-intersection list-decoding bounds, schedule search, and exact rational cost comparisons under pure interactive RBRKS ($Q = p^2$, 16-byte extension elements, `target = 106`, `g = 106`, summed local error $\le 2^{-100}$, no MCA tail) with direct terminal verification (`tail = 0`, explicit $g \in \mathbb{K}^{2^{z_f}}$, no terminal sumcheck). The scripts in `repro/` perform analytic parameter and certificate checks (no measured proving or verification timings); measured benchmarks live in the Rust prototype at the repository root.

## Verify Certificates and Analytic Comparisons

Run from this directory (`repro/`) with CPython 3.10 or newer (standard library only, with assertions enabled; tested on CPython 3.12):

~~~sh
sh verify-all.sh
~~~

The verification script checks both sets of finite-length local-intersection certificates (`data/short/` and `data/half/`), runs 112 toy-field direct-terminal algebra checks (`data/test185.py`), validates all 240 feasible RBRKS schedules and Merkle sibling expectations in `data/plans.json` (`data/check.py`), checks the first-order support inequalities (`bench/floor.py`) and 48 higher-order profiles (`bench/higher.py`), and asserts all 5 feasible $\mathbb{F}_{p^2}$ strict separations and 10 exact relaxed integer optima (`bench/minimum.py`, `bench/compare.py`, `bench/dkt.py`, `bench/examples.py`, `bench/recheck.py`). Reference output is recorded in `runs.txt`.

## Optional: Rebuild Searches From Scratch

To regenerate the full schedule search, tree hash-work counts, and higher-order profile grid before running `verify-all.sh`:

~~~sh
python3 -B data/search.py > data/results.txt
python3 -B data/hashwork.py
python3 -B bench/higher.py --search
~~~

Rebuilding searches is optional: the 408 interpolation rows are checked directly from the saved supports and stopping parameters.

## Data Files and Scripts

| Topic | Inputs and verification |
| --- | --- |
| Saved schedules and worked examples | `data/plans.json`, `bench/examples.py`, `bench/examples.txt` |
| Communication comparisons and exact rational rechecks | `bench/table.csv`, `bench/recheck.py`, `data/cost.csv`, `bench/matched.json`, `bench/dkt.json` |
| Fresh-sampling ablation and two-word DEEP checks | `bench/compare.py`, `bench/examples.py` |
| Schedule search, plan checks, algebra checks, and tree hash work | `data/search.py`, `data/check.py`, `data/test185.py`, `data/hashwork.py` |
| First-order support bounds and relaxed lower-bound comparator | `bench/floor.py`, `bench/dkt.py`, `bench/minimum.py`, `bench/minimum.csv` |
| Higher-order list-decoding grid | `bench/higher.py`, `bench/higher.csv` |
| Finite-length certificates (rate 1/2 and lower rates) | `data/half/` and `data/short/` (`verify.py`, `table.csv`, certificate parameters) |

For the main comparison, select `mode = RBRKS`, `min_shrink_log = 1`, and `weights = [0, 0]` (pure serialized proof-size minimization, with verifier work reported separately) in `data/cost.csv`. The initial rate is `1 / den`. Set `allow_large_lists = 0` for Johnson-only schedules and `1` for local-intersection certificates. All plans use `tail = 0` (direct terminal verification against explicit $g \in \mathbb{K}^{2^{z_f}}$, with no terminal sumcheck) and `kind in {'D', 'S'}` (no MCA tail). In the JSON files, `d`, `r`, and `b` denote the current variable count, log reciprocal rate, and folding width of each block, and `order` denotes the derivative order (negative values for the DKT comparison). Use `bench/table.csv` to compare communication directly.

## Rust Prototype and Benchmark Reproduction

From the repository root (`..`), run the Rust prototype checks and benchmark suite:

~~~sh
cargo fmt --check
cargo check --all-targets
cargo test --release
cargo run --release --bin bench_runner -- --plans repro/data/plans.json suite --out-dir results --reps 3
cargo bench --bench pcs_bench
~~~

Or run the combined verification and benchmark script from the repository root:

~~~sh
sh scripts/run_benchmarks.sh
~~~
