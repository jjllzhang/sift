#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CAP128_JSON="${CAP128_JSON:-repro/data/cap128.json}"
HASH="${HASH:-blake3}"
PROVER_THREADS="${PROVER_THREADS:-32}"
MAX_R="${MAX_R:-2}"
REPS="${REPS:-3}"
OUT_DIR=""
TASKSET_CPUS="${TASKSET_CPUS:-}"
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: scripts/run_cap128_batch.sh --out-dir <DIR> [OPTIONS] [-- EXTRA_RUNNER_ARGS...]

Run Sift cap128 benchmarks sequentially with every repetition in its own isolated
process, distinct fixed seeds per point, strict no-overwrite protection, and optional
resume from verified successful repetitions.

Options:
  --out-dir <DIR>          Output directory for raw/ and aggregated JSON/CSV/MD (required)
  --cap128 <PATH>          Path to cap128.json (default: repro/data/cap128.json)
  --hash <blake3|sha3>     Hash backend (default: blake3)
  --prover-threads <N>     Prover worker threads (default: 32)
  --max-r <N>              Max initial rate exponent r (default: 2 => 10 first-batch plans)
  --reps <N>               Sequential repetitions per point (default: 3)
  --taskset <CPULIST>      Optional CPU affinity passed to taskset -c (e.g. 0-31)
  --resume                 Resume from verified successful per-rep JSON files
  --dry-run                Print selected points, seeds, and output paths without running
  --configs <NAME>...      Explicit subset of config names (e.g. cap128_m20_r2_e2)
  --seeds <S0,S1,...>      Explicit distinct fixed seeds (decimal or 0x hex)
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --cap128)
      CAP128_JSON="$2"
      shift 2
      ;;
    --hash)
      HASH="$2"
      shift 2
      ;;
    --prover-threads)
      PROVER_THREADS="$2"
      shift 2
      ;;
    --max-r)
      MAX_R="$2"
      shift 2
      ;;
    --reps)
      REPS="$2"
      shift 2
      ;;
    --taskset)
      TASKSET_CPUS="$2"
      shift 2
      ;;
    --resume|--dry-run)
      EXTRA_ARGS+=("$1")
      shift
      ;;
    --seeds)
      EXTRA_ARGS+=("$1" "$2")
      shift 2
      ;;
    --configs)
      shift
      while [[ $# -gt 0 && "$1" != --* ]]; do
        EXTRA_ARGS+=("--configs" "$1")
        shift
      done
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$OUT_DIR" ]]; then
  echo "Error: --out-dir <DIR> is required." >&2
  usage >&2
  exit 2
fi

BIN="$ROOT/target/release/bench_runner"
if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  cargo build --release --offline --locked --bin bench_runner
fi

CMD=(
  "$BIN"
  --cap128 "$CAP128_JSON"
  cap128-batch
  --out-dir "$OUT_DIR"
  --hash "$HASH"
  --prover-threads "$PROVER_THREADS"
  --max-r "$MAX_R"
  --reps "$REPS"
)
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

if [[ -n "$TASKSET_CPUS" ]]; then
  exec taskset -c "$TASKSET_CPUS" "${CMD[@]}"
else
  exec "${CMD[@]}"
fi
