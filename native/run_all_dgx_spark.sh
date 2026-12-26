#!/usr/bin/env bash
set -euo pipefail

# Master one-shot DGX Spark (GB10 sm_121) benchmark runner for all 11 CUDA repos.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "================================================================"
echo "  DGX Spark Portfolio Master Bench Runner"
echo "  Root: $ROOT | Host: $(uname -m) | $(uname -sr)"
echo "================================================================"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader
fi
echo ""

SUITES=(
    "xeno-osfs/cuda/dgx_spark_bench.sh"
    "xeno-arch/native/dgx_spark_bench.sh"
    "xeno-db/suite/dgx_spark_bench.sh"
    "xeno-lang/tools/dgx_spark_bench.sh"
    "xeno-llamacpp/cuda/dgx_spark_bench.sh"
    "omega-inference/cuda/dgx_spark_bench.sh"
    "xpv4-quantum-d128/cuda/dgx_spark_bench.sh"
    "Vaektor/cuda/dgx_spark_bench.sh"
    "xeno-jepa/cuda/dgx_spark_bench.sh"
    "kernel-forge/cuda/dgx_spark_bench.sh"
    "superspear/cuda/dgx_spark_bench.sh"
)

PASSED=0
FAILED=0
SKIPPED=0
declare -a SUMMARY=()

for rel in "${SUITES[@]}"; do
    path="$ROOT/$rel"
    if [ ! -f "$path" ]; then
        echo "[SKIP] $rel (missing)"
        SUMMARY+=("SKIP | $rel")
        SKIPPED=$((SKIPPED + 1))
        continue
    fi
    echo "----------------------------------------------------------------"
    echo "[RUN]  $rel"
    echo "----------------------------------------------------------------"
    if bash "$path"; then
        SUMMARY+=("PASS | $rel")
        PASSED=$((PASSED + 1))
    else
        SUMMARY+=("FAIL | $rel")
        FAILED=$((FAILED + 1))
    fi
    echo ""
done

echo "================================================================"
echo "  SUMMARY: PASS=$PASSED  FAIL=$FAILED  SKIP=$SKIPPED"
echo "================================================================"
for line in "${SUMMARY[@]}"; do
    echo "  $line"
done

[ "$FAILED" -eq 0 ]
