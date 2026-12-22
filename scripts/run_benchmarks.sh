#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUT_DIR="${OUT_DIR:-}"
MAX_R="${MAX_R:-4}"
REPS="${REPS:-3}"
HASH="${HASH:-blake3}"
PROVER_THREADS="${PROVER_THREADS:-32}"
CAP128_JSON="${CAP128_JSON:-repro/data/cap128.json}"
PASS_ARGS=()
HAS_OUT_DIR=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      OUT_DIR="$2"
      HAS_OUT_DIR=1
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
    --hash)
      HASH="$2"
      shift 2
      ;;
    --prover-threads)
      PROVER_THREADS="$2"
      shift 2
      ;;
    --cap128)
      CAP128_JSON="$2"
      shift 2
      ;;
    -h|--help)
      cat <<'EOF'
Usage: scripts/run_benchmarks.sh [OPTIONS]

Reproduce the full 20-point Sift cap128 benchmark run (m in {20,22,24,26,28},
R0 in {1/2,1/4,1/8,1/16}, BLAKE3, 32T Commit/Open, 1T Verify, 3 isolated
repetitions per point) into a fresh output directory outside tracked results/.

Defaults:
  --cap128 repro/data/cap128.json
  --hash blake3
  --prover-threads 32
  --max-r 4
  --reps 3
  --out-dir target/cap128-run-<UTC-timestamp>

All additional options (such as --taskset, --resume, --dry-run, --configs,
--seeds) are forwarded directly to scripts/run_cap128_batch.sh. Existing files
are never overwritten unless --resume is used to continue an incomplete run.

For the separate legacy F_{p^2} suite (repro/data/plans.json), invoke:
  cargo run --release --offline --locked --bin bench_runner -- \
    --plans repro/data/plans.json suite --out-dir <FRESH_DIR> --reps 3
EOF
      exit 0
      ;;
    *)
      PASS_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ "$HAS_OUT_DIR" -eq 0 && -z "$OUT_DIR" ]]; then
  OUT_DIR="target/cap128-run-$(date -u +%Y%m%dT%H%M%SZ)"
fi

CMD=(
  "$ROOT/scripts/run_cap128_batch.sh"
  --out-dir "$OUT_DIR"
  --cap128 "$CAP128_JSON"
  --hash "$HASH"
  --prover-threads "$PROVER_THREADS"
  --max-r "$MAX_R"
  --reps "$REPS"
)
if [[ ${#PASS_ARGS[@]} -gt 0 ]]; then
  CMD+=("${PASS_ARGS[@]}")
fi

exec "${CMD[@]}"
